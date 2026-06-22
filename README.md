# PyRace — Top-Down Lap Racing

A simple single-player top-down lap-racing game built with **pygame**.

![state](https://img.shields.io/badge/python-3.13%2B-blue)

## Run

```bash
pip install -r requirements.txt
python car_game.py
```

## How to play

| Key          | Action              |
|--------------|---------------------|
| `Up` / `W`   | Accelerate          |
| `Down` / `S` | Brake / Reverse     |
| `Left` / `A` | Steer left          |
| `Right` / `D`| Steer right         |
| `Space`      | Start race          |
| `P`          | Pause               |
| `R`          | Restart             |
| `M`          | Mute / unmute       |
| `Esc`        | Quit / unpause back |

Complete **3 laps** in the lowest total time. Your best single lap is tracked.
Cross the start/finish line in the racing direction to register a lap — you must
pass every checkpoint (pulsing yellow beacons) in order before the lap counts.

Stay on the asphalt! Running onto the grass caps your top speed and slows you down.

## Sound

All sound effects are **synthesised at startup with NumPy** — there are no audio
files to download or manage:

- **Engine** — a looping tone whose pitch rises with your speed (idles low, howls
  at top speed).
- **Tire skid** — a filtered noise burst when you crank the wheel at high speed.
- **Countdown** — a 3-2-1-GO sequence with beeps before each race.
- **Checkpoints / laps / finish** — distinct confirmation beeps.

Press **M** to mute or unmute at any time. If NumPy or the audio device isn't
available, the game runs silently with no errors.

## How it works

- `Track` generates the circuit as a smooth closed spline (Catmull-Rom) through a
  set of control points in `WAYPOINTS`, then pre-renders the asphalt, kerbs,
  checkered start line, and grass to a single `Surface` for speed.
- `Car` is arcade physics: acceleration, braking, reverse, speed-dependent
  steering, rolling resistance, and grass drag. Lap detection uses vector
  projection across the start line plus an ordered checkpoint gate to prevent
  shortcutting.
- `Game` runs the menu / countdown / race / paused / finished state machine and
  HUD (current lap, lap time, best lap, speedometer).
- `SoundManager` synthesises every effect with NumPy at startup and manages the
  looping engine (re-pitched each frame to track speed) plus one-shot beeps and
  the tire-skid noise. Degrades to a silent no-op if audio/NumPy is unavailable.

Tweak `WAYPOINTS`, `TOTAL_LAPS`, or the physics constants near the top of
`car_game.py` to redesign the track or change the car's feel.
