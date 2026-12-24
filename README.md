<div align="center">

# Self-driving car

**A Raspberry Pi car that follows a white line on its own, and the console that shows what it sees.**
Team project, group 7, EURECOM, 2026.

![Raspberry Pi](https://img.shields.io/badge/Raspberry%20Pi-Camera%20Module%203-b0123b)
![Python](https://img.shields.io/badge/Python-FastAPI%20%2B%20OpenCV-1f5fbf)
[![Licence](https://img.shields.io/badge/licence-CC%20BY--NC--SA%203.0-417e38)](NOTICE.md)

<img src="docs/images/console.gif" width="720" alt="The console following a line: camera view, detected line, speed and steering">

[What it does](#what-it-does) · [Run it](#run-it) · [How it works](#how-it-works) · [Who did what](#who-did-what) · [Versions](#versions) · [Full manual](docs/GUIDE.md)

</div>

The hard part is not turning. It is telling white tape from the reflection of a window, which is often brighter.

## What it does

- **Follows the line** with the camera, slows down before bends, stops when the line really ends
- **Drives by hand** too: keyboard, phone or gamepad
- **Shows every step of the detection**: camera, grey, threshold, cleaned image, chosen line, result
- **Records each run**, video and measurements, and writes a report
- **Stops by itself** if the connection drops, the camera freezes or the line is lost

| On a phone | Calibrating the camera |
|---|---|
| <img src="docs/images/phone.webp" width="180" alt="The console on a phone"> | ![Calibration](docs/images/calibration.webp) |
| **Comparing recorded runs** | **3D-printed head** |
| ![Run reports](docs/images/report.webp) | ![Head for the camera and the ultrasonic sensor](hardware/head_final/head.png) |

## Run it

**Without a car**, on any PC, on a simulated track:

```bash
git clone https://github.com/mohamedaminehmida/smart-car.git
cd smart-car/pi
pip install -r requirements.txt opencv-python-headless
python server.py --sim          # then open http://localhost:8000
```

**On the Raspberry Pi**:

```bash
bash scripts/setup_pi.sh        # once
bash scripts/run.sh
```

## How it works

```mermaid
flowchart LR
  C["Camera"] --> D["Line detector<br/>tape or reflection?"]
  D --> P["Pilot<br/>aims ahead, plans the speed"]
  P --> S["Safety<br/>may stop everything"]
  S --> M["Motors and steering"]
  D -. "live views" .-> K["Console<br/>PC or phone"]
  K -- "orders" --> S
```

Each bright shape is scored on what separates tape from a reflection: sharp edges, a width that shrinks with distance, no burnt-out pixels, continuity with the previous picture. The pilot then aims at a point ahead on the line, and slows down when it sees less of it.

## Project layout

```
pi/car/       driving, line tracking, safety, simulation
pi/web/       the console
pi/tools/     calibration, training and run reports
pi/tests/     automated tests
hardware/     3D-printed head: final design and earlier study
scripts/      installation on the Raspberry Pi
docs/         full manual and pictures
```

| Document | |
|---|---|
| [Manual](docs/GUIDE.md) | Installation, calibration, driving, autopilot models, safety |
| [Printed head](hardware/head_final/README.md) | Final design: drawings, CAD and files to print |
| [Head study](hardware/head_mount/README.md) | The two options compared before the choice |
| [Tools](pi/tools/README.md) | Labelling, training and replaying runs |

## Who did what

- **Mohamed Amine Hmida**: assembly, system on the Raspberry Pi, console and its link with the car, tests of the line-following algorithms and new ideas to make them more reliable
- **Aymen KHECHINE**: perception (line detectors, geometry, obstacles, ranging and the tools in `pi/tools`)

Claude Code assisted us with the code: see the [manual](docs/GUIDE.md#use-of-ai-tools).

## Versions

Each version is a tag: click it to read the code as it was.

| Version | Date | What changed |
|---|---|---|
| [`v1`](../../tree/v1) | 17 November 2026, 14:16 | First console, line following |
| [`v2`](../../tree/v2) | 17 November 2026, 17:12 | Run reports, same day |
| [`v3`](../../tree/v3) | 18 November 2026 | Printed head, tests on real runs |
| [`v4`](../../tree/v4) | 24 November 2026 | Presets, simulated car |
| [`v5`](../../tree/v5) | 9 December 2026 | Trained tape model |

The dates are those of the files. The recordings and photos of our runs are not here, because people appear in them; the tests that need them cannot run from this repository.

## Licence

[CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/), like the [Freenove kit](https://github.com/Freenove/Freenove_Three-wheeled_Smart_Car_Kit_for_Raspberry_Pi) it is built on. Details in [NOTICE.md](NOTICE.md).
