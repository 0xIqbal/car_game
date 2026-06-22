"""
Top-down lap racing game built with pygame.

Drive around a closed circuit for TOTAL_LAPS laps. Your best lap time is tracked.
The car has arcade-style momentum physics and gets slowed on the grass.

Controls
--------
    Up / W     : Accelerate
    Down / S   : Brake / Reverse
    Left / A   : Steer left
    Right / D  : Steer right
    Space      : Start race (from menu)
    P          : Pause
    R          : Restart
    M          : Mute / unmute sound
    Esc        : Quit

Sounds (engine, skid, countdown, lap & checkpoint beeps) are synthesised at
startup with NumPy -- no external audio files needed.

Run:  python car_game.py
"""

import math
import sys
import random
import struct
import pygame

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

# --------------------------------------------------------------------- #
#  Config (tweak freely)                                                #
# --------------------------------------------------------------------- #
WIDTH, HEIGHT = 1280, 720
FPS = 60
TOTAL_LAPS = 3

TRACK_WIDTH = 112            # visual width of the asphalt
HALF_W = TRACK_WIDTH / 2     # half width (used for on-track detection)

# Physics (units are pixels & seconds)
ACCEL          = 250.0
BRAKE          = 470.0
MAX_SPEED      = 322.0
MAX_SPEED_GRASS = 135.0
REVERSE_MAX    = 95.0
COAST_DECEL    = 120.0       # rolling resistance when coasting on track
GRASS_DECEL    = 280.0       # extra drag when off-track
TURN_RATE      = 2.75        # max yaw rate (rad/s) at full lock

# Sound (synthesised with numpy at startup; toggle with M)
SOUND_ENABLED  = True        # master on/off; can be toggled at runtime with M
ENGINE_IDLE    = 70.0        # engine pitch (Hz) at standstill
ENGINE_MAX     = 340.0       # engine pitch (Hz) at top speed
ENGINE_VOL     = 0.18
SKID_VOL       = 0.22
COUNTDOWN_VOL  = 0.35

# Palette
GRASS       = (44, 122, 70)
GRASS_DARK  = (36, 102, 58)
EDGE        = (238, 238, 238)
ASPHALT     = (54, 58, 66)
HUD_BG      = (12, 14, 20)
WHITE       = (245, 245, 245)
YELLOW      = (250, 214, 80)
RED         = (224, 70, 70)
BLUE        = (90, 170, 250)

# Centerline control points -- a closed loop, listed in racing direction.
# Index 0 is the start/finish line.
WAYPOINTS = [
    (560, 615),   # 0  start / finish  (bottom straight)
    (300, 600),   # 1
    (224, 400),   # 2  <- checkpoint A
    (300, 170),   # 3
    (560, 118),   # 4
    (820, 130),   # 5  <- checkpoint B
    (1040, 232),  # 6
    (1052, 472),  # 7  <- checkpoint C
    (940, 600),   # 8
    (760, 616),   # 9
]
CHECKPOINT_WP = [2, 5, 7]     # waypoint indices used as intermediate checkpoints
SAMPLES = 24                  # spline subdivisions per segment


# --------------------------------------------------------------------- #
#  Geometry helpers                                                     #
# --------------------------------------------------------------------- #
def catmull(p0, p1, p2, p3, t):
    """Catmull-Rom interpolation. Passes exactly through p1 (at t=0) and p2 (t=1)."""
    t2 = t * t
    t3 = t2 * t
    x = 0.5 * ((2 * p1[0])
               + (-p0[0] + p2[0]) * t
               + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
               + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
    y = 0.5 * ((2 * p1[1])
               + (-p0[1] + p2[1]) * t
               + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
               + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
    return (x, y)


def smooth_loop(pts, samples):
    """Return a finely sampled closed loop through the control points."""
    n = len(pts)
    out = []
    for i in range(n):
        p0 = pts[(i - 1) % n]
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        p3 = pts[(i + 2) % n]
        for s in range(samples):
            out.append(catmull(p0, p1, p2, p3, s / samples))
    return out


def dist_point_seg(px, py, ax, ay, bx, by):
    """Shortest distance from point (px,py) to segment a-b."""
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 == 0.0:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / l2
    t = max(0.0, min(1.0, t))
    cx, cy = ax + t * dx, ay + t * dy
    return math.hypot(px - cx, py - cy)


def dist_to_centerline(pos, line):
    """Minimum distance from pos to the closed centerline polyline."""
    px, py = pos
    best = float("inf")
    n = len(line)
    for i in range(n):
        ax, ay = line[i]
        bx, by = line[(i + 1) % n]
        d = dist_point_seg(px, py, ax, ay, bx, by)
        if d < best:
            best = d
    return best


# --------------------------------------------------------------------- #
#  Sound -- all effects synthesised at runtime with numpy               #
# --------------------------------------------------------------------- #
class SoundManager:
    """
    Generates every sound effect procedurally (no asset files needed) and
    manages playback. The engine is a looping tone whose pitch tracks the
    car's speed; everything else is a one-shot Sound.

    Degrades gracefully: if pygame.mixer or numpy is unavailable, every
    method become a no-op so the game still runs silently.
    """

    def __init__(self):
        self.ok = SOUND_ENABLED and HAS_NUMPY
        self.muted = False
        self.mixer_ok = False
        self.engine_channel = None
        # Continuously-updated engine state.
        self.engine_target_freq = ENGINE_IDLE
        self.engine_cur_freq = ENGINE_IDLE
        # Reusable buffers so we don't recompute samples every frame.
        self._engine_buf = None
        self._engine_samples = None

        if not self.ok:
            return
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
            self.mixer_ok = True
        except pygame.error:
            self.ok = False
            return

        # Pre-bake the one-shot effects.
        self.snd_skid       = self._make_skid(0.45)
        self.snd_checkpoint = self._make_beep(880.0, 0.12, 6, decay=9.0)
        self.snd_lap        = self._make_beep(1320.0, 0.30, 8, decay=4.0)
        self.snd_finish     = self._make_beep(1760.0, 0.60, 10, decay=2.5)
        self.snd_countdown  = self._make_beep(660.0, 0.15, 10, decay=6.0)
        self.snd_go         = self._make_beep(1320.0, 0.40, 12, decay=3.0)

        # Reserve channel 0 for the looping engine sound.
        self.engine_channel = pygame.mixer.Channel(0)

    # ---- low-level synth helpers ----------------------------------
    def _to_sound(self, samples):
        """Convert a float mono array in [-1,1] to a 16-bit pygame.Sound,
        matching whatever channel count the mixer was initialised with."""
        info = pygame.mixer.get_init()       # (frequency, size, channels) or None
        channels = info[2] if info else 1
        if channels == 2:
            data = np.column_stack([samples, samples])         # (n, 2)
        else:
            data = samples                                      # (n,)
        pcm = np.ascontiguousarray((data * 32767).astype('<i2'))
        return pygame.sndarray.make_sound(pcm)

    def _make_beep(self, freq, dur, harmonics, decay):
        sr = 22050
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        wave = np.zeros_like(t)
        for h in range(1, harmonics + 1):
            wave += (1.0 / h) * np.sin(2 * np.pi * freq * h * t)
        wave /= wave.max() if wave.max() > 0 else 1
        env = np.exp(-t * decay)
        return self._to_sound(wave * env * 0.6)

    def _make_skid(self, dur):
        sr = 22050
        n = int(sr * dur)
        rng = np.random.default_rng(42)
        noise = rng.standard_normal(n)
        # Simple one-pole low-pass -> muffled tire scrub.
        filt = np.zeros_like(noise)
        a = 0.12
        for i in range(1, n):
            filt[i] = a * noise[i] + (1 - a) * filt[i - 1]
        env = np.minimum(1.0, t_env(n, sr, attack=0.05)) * np.linspace(1, 0.3, n)
        return self._to_sound(np.clip(filt * env * 1.6, -1, 1))

    def _rebuild_engine(self, freq):
        """Render a short looping engine buffer at the given fundamental freq."""
        if self._engine_samples is None:
            sr = 22050
            self._engine_samples = sr
            self._engine_buf = np.zeros(self._engine_samples, dtype=np.float64)
        sr = 22050
        n = self._engine_samples
        t = np.arange(n) / sr
        # Two octaves down for a throaty idle + a little high-end sizzle.
        wave = (0.6 * np.sin(2 * np.pi * freq * t)
                + 0.3 * np.sin(2 * np.pi * 2 * freq * t)
                + 0.1 * np.sin(2 * np.pi * 4 * freq * t))
        # Light saw-ish colour from a phase warp.
        wave += 0.15 * np.sin(2 * np.pi * freq * t + np.sin(2 * np.pi * 3 * freq * t))
        wave /= np.max(np.abs(wave)) + 1e-9
        self._engine_buf[:] = wave * ENGINE_VOL
        return self._to_sound(self._engine_buf)

    # ---- public API ----------------------------------------------
    def toggle_mute(self):
        self.muted = not self.muted
        if self.muted and self.engine_channel is not None:
            self.engine_channel.stop()

    def start_engine(self):
        if not self.ok or self.muted:
            return
        self.engine_cur_freq = ENGINE_IDLE
        snd = self._rebuild_engine(ENGINE_IDLE)
        if self.engine_channel is not None and not self.engine_channel.get_busy():
            self.engine_channel.play(snd, loops=-1)

    def stop_engine(self):
        if self.ok and self.engine_channel is not None:
            self.engine_channel.stop()

    def update_engine(self, speed_ratio, dt):
        """Smoothly retune the engine toward the speed-dependent target pitch."""
        if not self.ok or self.muted or self.engine_channel is None:
            return
        if not self.engine_channel.get_busy():
            self.start_engine()
            return
        target = ENGINE_IDLE + (ENGINE_MAX - ENGINE_IDLE) * max(0.0, min(1.0, speed_ratio))
        # Exponential smoothing -- avoids zipper noise on big jumps.
        self.engine_cur_freq += (target - self.engine_cur_freq) * min(1.0, dt * 6.0)
        if abs(self.engine_cur_freq - self.engine_target_freq) > 4.0:
            self.engine_target_freq = self.engine_cur_freq
            snd = self._rebuild_engine(self.engine_cur_freq)
            # Restart the loop seamlessly at the new pitch.
            self.engine_channel.play(snd, loops=-1)

    def play(self, snd, volume=1.0):
        if not self.ok or self.muted or snd is None:
            return
        snd.set_volume(volume)
        snd.play()

    def skid(self):
        self.play(self.snd_skid, SKID_VOL)

    def checkpoint(self):
        self.play(self.snd_checkpoint, 0.7)

    def lap(self):
        self.play(self.snd_lap, 0.8)

    def finish(self):
        self.play(self.snd_finish, 0.9)

    def countdown_tick(self):
        self.play(self.snd_countdown, COUNTDOWN_VOL)

    def countdown_go(self):
        self.play(self.snd_go, COUNTDOWN_VOL)


def t_env(n, sr, attack=0.01):
    """Tiny helper: an attack/decay-style envelope over n samples."""
    out = np.ones(n)
    a = max(1, int(sr * attack))
    out[:a] = np.linspace(0, 1, a)
    return out


# --------------------------------------------------------------------- #
#  Track                                                                #
# --------------------------------------------------------------------- #
class Track:
    def __init__(self):
        self.center = smooth_loop(WAYPOINTS, SAMPLES)   # smooth centerline
        self.start = WAYPOINTS[0]                        # start/finish point
        # Forward (racing) tangent and normal at the start line.
        sx, sy = self.center[0]
        nx, ny = self.center[1]
        tx, ty = nx - sx, ny - sy
        lt = math.hypot(tx, ty)
        self.tangent = (tx / lt, ty / lt)                # direction of travel
        self.normal = (-self.tangent[1], self.tangent[0])  # across the track
        # Checkpoint beacon centres.
        self.checkpoints = [WAYPOINTS[i] for i in CHECKPOINT_WP]
        # Pre-render the static track artwork once.
        self.surface = self._build_surface()

    def _build_surface(self):
        surf = pygame.Surface((WIDTH, HEIGHT)).convert()
        # Grass with a faint mowing-stripe pattern.
        surf.fill(GRASS)
        for y in range(0, HEIGHT, 40):
            pygame.draw.rect(surf, GRASS_DARK, (0, y, WIDTH, 20))

        pts = self.center
        # White kerb edges (slightly wider than the asphalt).
        pygame.draw.lines(surf, EDGE, True, pts, TRACK_WIDTH + 14)
        # Asphalt surface.
        pygame.draw.lines(surf, ASPHALT, True, pts, TRACK_WIDTH)

        # Start / finish: a checkered band across the track.
        self._draw_start_line(surf)
        # Faint checkpoint markers.
        for cp in self.checkpoints:
            pygame.draw.circle(surf, (80, 86, 96), (int(cp[0]), int(cp[1])), 6, 2)
        return surf

    def _draw_start_line(self, surf):
        cx, cy = self.start
        tx, ty = self.tangent
        nx, ny = self.normal
        band = 16  # thickness along the direction of travel
        rows = 2
        cols = 10
        cell_h = TRACK_WIDTH / cols
        # Build a small checkered surface, then rotate it to the gate angle.
        w = int(TRACK_WIDTH)
        h = int(band * rows)
        checker = pygame.Surface((w, h)).convert()
        checker.fill(WHITE)
        for r in range(rows):
            for c in range(cols):
                if (r + c) % 2 == 1:
                    pygame.draw.rect(checker, HUD_BG,
                                     (int(c * cell_h), int(r * (band / 2)),
                                      int(cell_h), int(band / 2)))
        # The band's long axis should run along the track normal (across track).
        angle_deg = -math.degrees(math.atan2(ty, tx)) - 90
        rotated = pygame.transform.rotate(checker, angle_deg)
        rect = rotated.get_rect(center=(int(cx), int(cy)))
        surf.blit(rotated, rect)

    def on_track(self, pos):
        return dist_to_centerline(pos, self.center) <= HALF_W

    def draw(self, screen):
        screen.blit(self.surface, (0, 0))


# --------------------------------------------------------------------- #
#  Car                                                                  #
# --------------------------------------------------------------------- #
class Car:
    def __init__(self, track):
        self.track = track
        self.size = (38, 20)        # length, width
        self.reset()

    def reset(self):
        sx, sy = self.track.start
        tx, ty = self.track.tangent
        # Spawn a little behind the line, facing forward.
        self.x = sx - tx * 34
        self.y = sy - ty * 34
        self.angle = math.atan2(ty, tx)
        self.speed = 0.0
        self.on_grass = False
        self.skidding = False
        # Finish-line crossing bookkeeping.
        self.prev_f = self._proj_f()

    def _proj_f(self):
        """Forward projection of car position relative to the start line."""
        sx, sy = self.track.start
        tx, ty = self.track.tangent
        return (self.x - sx) * tx + (self.y - sy) * ty

    def _proj_lateral(self):
        sx, sy = self.track.start
        nx, ny = self.track.normal
        return (self.x - sx) * nx + (self.y - sy) * ny

    def update(self, dt, throttle, brake, steer):
        # --- speed ---
        max_spd = MAX_SPEED_GRASS if self.on_grass else MAX_SPEED
        if throttle:
            self.speed += ACCEL * dt
        elif brake:
            # Brake if moving forward, otherwise reverse.
            if self.speed > 0:
                self.speed -= BRAKE * dt
            else:
                self.speed -= ACCEL * 0.6 * dt
        else:
            # Coast: apply rolling resistance.
            decel = COAST_DECEL + (GRASS_DECEL if self.on_grass else 0.0)
            if self.speed > 0:
                self.speed = max(0.0, self.speed - decel * dt)
            elif self.speed < 0:
                self.speed = min(0.0, self.speed + decel * dt)

        # Clamp to allowed speed range.
        self.speed = max(-REVERSE_MAX, min(max_spd, self.speed))

        # --- steering (scaled by speed, inverted when reversing) ---
        turned = 0.0
        if abs(self.speed) > 1.0:
            grip = min(1.0, abs(self.speed) / 120.0)
            sign = 1.0 if self.speed >= 0 else -1.0
            turned = steer * TURN_RATE * grip * sign
            self.angle += turned * dt

        # Skidding = hard steering input while going fast (used for tire sound).
        self.skidding = abs(steer) > 0 and abs(self.speed) > MAX_SPEED * 0.55

        # --- integrate position along the heading ---
        self.x += math.cos(self.angle) * self.speed * dt
        self.y += math.sin(self.angle) * self.speed * dt

        # Keep on screen (soft wall at the edges).
        self.x = max(10, min(WIDTH - 10, self.x))
        self.y = max(10, min(HEIGHT - 10, self.y))

        self.on_grass = not self.track.on_track((self.x, self.y))

    def crossed_finish_forward(self):
        """Return True exactly on the frame the car drives forward across the line."""
        f = self._proj_f()
        crossed = self.prev_f < 0.0 <= f
        near = abs(self._proj_lateral()) < HALF_W + 30
        self.prev_f = f
        return crossed and near

    def draw(self, screen):
        # Build the car sprite pointing +x, then rotate to the heading.
        body = pygame.Surface(self.size, pygame.SRCALPHA).convert_alpha()
        body.fill(RED)
        # Windshield + cockpit for a bit of detail.
        pygame.draw.rect(body, (30, 34, 42), (self.size[0] - 16, 4, 9, self.size[1] - 8))
        pygame.draw.rect(body, (170, 40, 40), (3, 3, self.size[0] - 6, self.size[1] - 6), border_radius=4)
        pygame.draw.rect(body, (255, 255, 255), (self.size[0] - 6, 6, 3, self.size[1] - 12))  # headlight

        angle_deg = -math.degrees(self.angle)
        rotated = pygame.transform.rotate(body, angle_deg)
        # Soft shadow.
        shadow = pygame.transform.rotate(body, angle_deg)
        shadow = pygame.transform.rotozoom(body, angle_deg, 1.0)
        shadow.fill((0, 0, 0, 90), special_flags=pygame.BLEND_RGBA_MULT)
        screen.blit(shadow, shadow.get_rect(center=(int(self.x) + 3, int(self.y) + 4)))
        screen.blit(rotated, rotated.get_rect(center=(int(self.x), int(self.y))))


# --------------------------------------------------------------------- #
#  Game                                                                 #
# --------------------------------------------------------------------- #
STATE_MENU = "menu"
STATE_COUNTDOWN = "countdown"
STATE_RACE = "race"
STATE_PAUSED = "paused"
STATE_DONE = "done"

# Countdown timings (seconds per number).
COUNTDOWN_STEP = 1.0   # gap between 3, 2, 1, GO


class Game:
    def __init__(self):
        # Request the mixer format our synthesised samples are built in.
        if HAS_NUMPY and SOUND_ENABLED:
            try:
                pygame.mixer.pre_init(frequency=22050, size=-16, channels=2, buffer=512)
            except pygame.error:
                pass
        pygame.init()
        pygame.display.set_caption("PyRace — Lap Racing")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()

        self.font_big = pygame.font.SysFont("consolas,dejavusans,arial", 56, bold=True)
        self.font_mid = pygame.font.SysFont("consolas,dejavusans,arial", 30, bold=True)
        self.font_sm = pygame.font.SysFont("consolas,dejavusans,arial", 20)

        self.track = Track()
        self.car = Car(self.track)
        self.sound = SoundManager()

        self.state = STATE_MENU
        self.best_lap = None
        self.reset_race()

    # ---- race state -------------------------------------------------
    def reset_race(self):
        self.car.reset()
        self.laps_done = 0
        self.lap_time = 0.0
        self.total_time = 0.0
        self.lap_times = []
        self.next_cp = 0           # index into track.checkpoints
        self.cps_hit = [False] * len(self.track.checkpoints)
        self.finish_note_timer = 0.0
        # Countdown state.
        self.countdown_t = 0.0
        self.countdown_step = 3    # 3 -> 2 -> 1 -> GO
        self.countdown_beeped = False
        self._was_skidding = False

    def _all_checkpoints_hit(self):
        return all(self.cps_hit)

    def _check_checkpoints(self):
        """Advance through checkpoints in order (beacon style)."""
        if self.next_cp >= len(self.track.checkpoints):
            return
        cx, cy = self.track.checkpoints[self.next_cp]
        if math.hypot(self.car.x - cx, self.car.y - cy) < HALF_W + 28:
            self.cps_hit[self.next_cp] = True
            self.next_cp += 1
            self.sound.checkpoint()

    def _on_finish_crossed(self):
        if self._all_checkpoints_hit():
            self.laps_done += 1
            self.lap_times.append(self.lap_time)
            if self.best_lap is None or self.lap_time < self.best_lap:
                self.best_lap = self.lap_time
            self.lap_time = 0.0
            self.cps_hit = [False] * len(self.track.checkpoints)
            self.next_cp = 0
            self.finish_note_timer = 1.6
            if self.laps_done >= TOTAL_LAPS:
                self.state = STATE_DONE
                self.sound.finish()
                self.sound.stop_engine()
            else:
                self.sound.lap()

    # ---- main loop --------------------------------------------------
    def run(self):
        running = True
        while running:
            dt = min(self.clock.tick(FPS) / 1000.0, 1 / 30)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        if self.state == STATE_RACE:
                            self.state = STATE_PAUSED
                            self.sound.stop_engine()
                        else:
                            running = False
                    elif event.key == pygame.K_SPACE and self.state == STATE_MENU:
                        self.reset_race()
                        self.state = STATE_COUNTDOWN
                    elif event.key == pygame.K_p and self.state in (STATE_RACE, STATE_PAUSED):
                        if self.state == STATE_RACE:
                            self.state = STATE_PAUSED
                            self.sound.stop_engine()
                        else:
                            self.state = STATE_RACE
                            self.sound.start_engine()
                    elif event.key == pygame.K_r:
                        self.reset_race()
                        self.state = STATE_COUNTDOWN
                    elif event.key == pygame.K_m:
                        self.sound.toggle_mute()

            keys = pygame.key.get_pressed()
            throttle = keys[pygame.K_UP] or keys[pygame.K_w]
            brake = keys[pygame.K_DOWN] or keys[pygame.K_s]
            steer = (keys[pygame.K_LEFT] or keys[pygame.K_a]) * -1 + \
                    (keys[pygame.K_RIGHT] or keys[pygame.K_d]) * 1

            if self.state == STATE_COUNTDOWN:
                self._update_countdown(dt)
            elif self.state == STATE_RACE:
                self.update(dt, throttle, brake, steer)

            # Always render so the paused / finished screens show the world.
            self.draw()

        pygame.quit()
        sys.exit()

    def _update_countdown(self, dt):
        """Drive the 3-2-1-GO sequence, then hand off to STATE_RACE."""
        # Play the beep for the current number once when we enter it.
        if not self.countdown_beeped:
            self.countdown_beeped = True
            if self.countdown_step > 0:
                self.sound.countdown_tick()
            else:
                self.sound.countdown_go()

        self.countdown_t += dt
        if self.countdown_t >= COUNTDOWN_STEP:
            self.countdown_t = 0.0
            self.countdown_step -= 1
            self.countdown_beeped = False
            if self.countdown_step < 0:
                # GO! -> start racing.
                self.state = STATE_RACE
                self.sound.start_engine()

    def update(self, dt, throttle, brake, steer):
        self.car.update(dt, throttle, brake, steer)
        self.lap_time += dt
        self.total_time += dt
        if self.finish_note_timer > 0:
            self.finish_note_timer -= dt

        # Engine pitch tracks speed; skid noise fires on hard turns at speed.
        speed_ratio = abs(self.car.speed) / MAX_SPEED
        self.sound.update_engine(speed_ratio, dt)
        if self.car.skidding and not self._was_skidding:
            self.sound.skid()
        self._was_skidding = self.car.skidding

        self._check_checkpoints()
        if self.car.crossed_finish_forward():
            self._on_finish_crossed()

    # ---- rendering --------------------------------------------------
    def draw(self):
        self.track.draw(self.screen)
        # Highlight the next checkpoint subtly.
        if self.state in (STATE_RACE, STATE_PAUSED, STATE_DONE) and self.next_cp < len(self.track.checkpoints):
            cx, cy = self.track.checkpoints[self.next_cp]
            pulse = 6 + int(3 * math.sin(pygame.time.get_ticks() * 0.01))
            pygame.draw.circle(self.screen, YELLOW, (int(cx), int(cy)), pulse + 6, 3)

        self.car.draw(self.screen)

        if self.state in (STATE_RACE, STATE_PAUSED, STATE_DONE):
            self._draw_hud()

        if self.state == STATE_MENU:
            self._draw_menu()
        elif self.state == STATE_COUNTDOWN:
            self._draw_countdown()
        elif self.state == STATE_PAUSED:
            self._overlay("PAUSED", "P to resume   |   R restart   |   Esc quit")
        elif self.state == STATE_DONE:
            self._draw_results()

        pygame.display.flip()

    def _draw_countdown(self):
        """Big 3 / 2 / 1 / GO! in the screen centre, scaling up as it shows."""
        label = "GO!" if self.countdown_step <= 0 else str(self.countdown_step)
        # Scale grows over the step so the number "pops" in.
        frac = min(1.0, self.countdown_t / 0.25)
        size = int(140 + 120 * frac)
        font = pygame.font.SysFont("consolas,dejavusans,arial", size, bold=True)
        color = YELLOW if label == "GO!" else WHITE
        # Fade out near the end of each step.
        alpha = 255 if self.countdown_t < COUNTDOWN_STEP * 0.7 else \
            int(255 * max(0.0, 1.0 - (self.countdown_t - COUNTDOWN_STEP * 0.7)
                          / (COUNTDOWN_STEP * 0.3)))
        msg = font.render(label, True, color)
        msg.set_alpha(alpha)
        self.screen.blit(msg, msg.get_rect(center=(WIDTH // 2, HEIGHT // 2)))
        hint = self.font_sm.render("Get ready!", True, WHITE)
        self.screen.blit(hint, hint.get_rect(center=(WIDTH // 2, HEIGHT // 2 + size // 2 + 24)))

    def _draw_hud(self):
        panel = pygame.Surface((360, 116), pygame.SRCALPHA)
        panel.fill((0, 0, 0, 150))
        self.screen.blit(panel, (16, 16))

        lap_display = min(self.laps_done + 1, TOTAL_LAPS)
        lines = [
            (f"Lap  {lap_display}/{TOTAL_LAPS}", self.font_mid, YELLOW),
            (f"Time  {fmt(self.lap_time)}", self.font_sm, WHITE),
            (f"Best  {fmt(self.best_lap) if self.best_lap else '--:--.---'}", self.font_sm, WHITE),
        ]
        y = 22
        for text, font, color in lines:
            self.screen.blit(font.render(text, True, color), (28, y))
            y += font.get_height() + 2

        # Speedometer (bottom-right).
        spd = abs(self.car.speed)
        pct = min(1.0, spd / MAX_SPEED)
        bw, bh = 220, 16
        bx, by = WIDTH - bw - 24, HEIGHT - 40
        pygame.draw.rect(self.screen, (0, 0, 0, 160), (bx - 4, by - 22, bw + 8, 44), border_radius=6)
        pygame.draw.rect(self.screen, HUD_BG, (bx, by, bw, bh), border_radius=6)
        bar_color = BLUE if not self.car.on_grass else (210, 140, 60)
        pygame.draw.rect(self.screen, bar_color, (bx, by, int(bw * pct), bh), border_radius=6)
        self.screen.blit(self.font_sm.render(f"{int(spd)} px/s", True, WHITE), (bx, by - 22))

        # Transient "Lap!" popup.
        if self.finish_note_timer > 0:
            t = self.finish_note_timer
            alpha = min(255, int(t * 255))
            msg = self.font_big.render("LAP!", True, YELLOW)
            msg.set_alpha(alpha)
            self.screen.blit(msg, msg.get_rect(center=(WIDTH // 2, 120)))

    def _draw_menu(self):
        self._dim()
        title = self.font_big.render("PyRace", True, YELLOW)
        self.screen.blit(title, title.get_rect(center=(WIDTH // 2, 220)))
        sub = self.font_mid.render("Lap Racing", True, WHITE)
        self.screen.blit(sub, sub.get_rect(center=(WIDTH // 2, 280)))

        rows = [
            "Up / W     Accelerate",
            "Down / S   Brake / Reverse",
            "Left / A   Steer left",
            "Right / D  Steer right",
            "P pause   R restart   M mute   Esc quit",
        ]
        y = 360
        for r in rows:
            txt = self.font_sm.render(r, True, WHITE)
            self.screen.blit(txt, txt.get_rect(center=(WIDTH // 2, y)))
            y += 30
        prompt = self.font_mid.render("Press SPACE to start", True, YELLOW)
        # Blink the prompt.
        if int(pygame.time.get_ticks() / 500) % 2 == 0:
            self.screen.blit(prompt, prompt.get_rect(center=(WIDTH // 2, y + 30)))

    def _draw_results(self):
        self._dim()
        title = self.font_big.render("FINISH!", True, YELLOW)
        self.screen.blit(title, title.get_rect(center=(WIDTH // 2, 200)))

        y = 290
        for i, t in enumerate(self.lap_times, start=1):
            star = "  < best" if self.best_lap is not None and abs(t - self.best_lap) < 1e-6 else ""
            color = YELLOW if star else WHITE
            txt = self.font_mid.render(f"Lap {i}:  {fmt(t)}{star}", True, color)
            self.screen.blit(txt, txt.get_rect(center=(WIDTH // 2, y)))
            y += 42
        total = self.font_mid.render(f"Total:  {fmt(self.total_time)}", True, WHITE)
        self.screen.blit(total, total.get_rect(center=(WIDTH // 2, y + 16)))

        prompt = self.font_sm.render("R to race again   |   Esc to quit", True, WHITE)
        if int(pygame.time.get_ticks() / 500) % 2 == 0:
            self.screen.blit(prompt, prompt.get_rect(center=(WIDTH // 2, y + 70)))

    def _dim(self):
        veil = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        veil.fill((0, 0, 0, 120))
        self.screen.blit(veil, (0, 0))

    def _overlay(self, title, subtitle):
        self._dim()
        t = self.font_big.render(title, True, YELLOW)
        self.screen.blit(t, t.get_rect(center=(WIDTH // 2, HEIGHT // 2 - 30)))
        s = self.font_sm.render(subtitle, True, WHITE)
        self.screen.blit(s, s.get_rect(center=(WIDTH // 2, HEIGHT // 2 + 30)))


def fmt(seconds):
    """Format seconds as M:SS.mmm."""
    if seconds is None:
        return "--:--.---"
    m = int(seconds // 60)
    s = seconds % 60
    return f"{m}:{s:06.3f}"


def main():
    Game().run()


if __name__ == "__main__":
    main()
