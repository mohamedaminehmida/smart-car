# Rear camera: guard the guided person (round 7, [R])

The car guides a blind person who walks behind it. The rear camera watches **that** person and tells, at every
frame, whether he is fine:

| State | When | What the car should do | Sound now |
|---|---|---|---|
| `FALLEN` | his head dropped fast and stays low (or dropped and vanished) | stop (latched until he stands 2 s) | **very loud** siren |
| `TOO_CLOSE` | nearer than 0.65 m for 0.25 s (feet under the picture = too close) | **keep going** (stopping would make him trip on the car) | **loud** fast beeps |
| `LOST` | not seen for 1 s | stop | notify |
| `TOO_FAR` | farther than 2.0 m for 1 s, until he is back under 1.5 m | stop and wait | notify |
| `OFF_LINE` | more than 0.40 m off the tape for 2 s (or 0.60 m for 0.5 s) | stop, guide him back | notify (guidance sound: later) |
| `DRIFTING` | more than 0.25 m off for 1.5 s | slow down (speed x 0.5), hint | none |
| `OK` | on the line (a walking person sways: up to 0.15 m is "on the line") | go | none |
| `WAITING` | nobody enrolled yet | stop | none |

Every report also gives `guide_side` (`left` / `right`, **from the person's point of view**: he faces the car,
so the picture's right is his left) and `guide_m` (how far to step), for the guidance sound that comes later.
Back on the line = within 0.15 m for 1 s.

**Not connected to the autopilot yet** (as asked: "à part, sans sync"). `report.action` / `report.speed_cap` are what
the autopilot will apply once both are joined; `pipeline.guard.add_listener(fn)` gives every report to later
feedback algorithms (guidance sound, blind race, logging).

## Hardware

The Pi 4 has **one** camera connector (CSI), used by the head camera. The rear camera is therefore a **USB webcam**,
wide angle (about 100 degrees horizontal, 640x480 is plenty: the guard works at 320x240).

Mounting assumed by the defaults (`rear/config.py`, change them if yours differs):
* at the back of the car, centred, lens **12 cm** above the floor;
* tilted **22 degrees up**: the nearest floor seen is 0.34 m behind the lens, a 1.75 m person at 1.2 m is seen
  whole, at 0.5 m only his legs (that is enough, see below).

Measure the real height and tilt and put them in a JSON file (`--config rear.json`): the distances come from them.

## How it works (course methods)

1. **Who** (`person.py`): the person is learned once (*enrolment*) as a colour model in HSV (hue 16 x saturation 8
   x value 8 bins). Each frame: **histogram back-projection** with a **ratio histogram** (Swain & Ballard: share of
   that colour's pixels that belong to the person, so wall and floor colours score ~0), threshold, **opening /
   closing**, **connected components** grouped into one body, **Bhattacharyya distance** to the learned histogram
   to keep only THE person (another person crossing is rejected), plus the distance to where a **Kalman filter**
   expects him.
   Enrolment: `motion` (the car stands still, he makes a few steps behind it: accumulated frame differences =
   motion history), `box` (a box around him), or `hog` (OpenCV people detector, full body needed).
   A neural detector is not used: from 12 cm above the floor a near person is only legs, and the Pi has no CPU left.
2. **Where** (`person.py`, `geometry.py`): the ground contact of his shoes (scan down from the colour silhouette
   while the pixels differ from the floor beside them on the same row; the tape under his feet is masked) gives his
   distance through the **floor plane**; the **bearing** (column) gives his side. A constant-velocity **Kalman
   filter** on the floor (x, z) smooths the stride; one bad reading is down-weighted (robust update).
3. **The line behind the car** (`rear_line.py`): **homography** to a bird's-eye view of the floor, white **top-hat**
   to keep the thin bright tape, **RANSAC** fit of x(z) = a + b z + c z^2. No tape seen: the car's own axis.
4. **Fall** (`fall.py`): head height above the floor = top of the silhouette at his distance; fast drop (> 0.8 m/s)
   to under 0.65 m that lasts 0.8 s, shortly after he was seen standing. Sitting down is slow or not low enough.
5. **Guard** (`guard.py`): the state machine above, with confirmation times and hysteresis.
6. **Sounds** (`sounds.py`): patterns for the car's buzzer (a piezo cannot change volume: "loud" = its resonance
   ~2.7 kHz, fast; "very loud" = continuous two-tone siren).

## Run it

```bash
cd pi
python tools/run_rear.py --source sim:all                        # every simulator scenario, one line each
python tools/run_rear.py --source sim:fall --out fall.mp4        # annotated video of one scenario
python tools/run_rear.py --source usb:0 --enrol motion --buzzer  # ON THE CAR: USB webcam, alarms on the buzzer
python tools/run_rear.py --source video:rear.mp4 --enrol box:100,40,220,230 --out annotated.mp4
python -m pytest -q tests/test_rear.py                           # 30 tests, ~35 s
```

Simulator scenarios (`rear/sim.py`, glossy floor with reflections, 3 cm tape, walking person):
`follow`, `drift` / `drift_right` (33 cm), `off_line` / `off_line_right` (65 cm), `close`, `far`, `fall` (sideways),
`fall_back`, `sit`, `distractor` (a second person crosses), `leave` (walks out of the picture), `curve`.

Results in the simulator (320x240, ~12 ms per frame in the dev container, so ~50 ms on a Pi 4): every scenario
gives the expected states; position error ~2-5 cm sideways, 5-9 cm in distance at 1.2 m; falls detected 0.8-1.5 s
after the body reaches the floor; sitting down and a second person are not mistaken.

## Limits (to check on the real car)

* **Colour identity**: two people dressed alike, or clothes the colour of the floor/wall, will confuse it. Ask the
  guided person for a coloured top (or a coloured vest) for the demo.
* **Light changes**: the colour model is not updated while running (`adapt_rate` = 0; turning it on let the wall
  leak into the model in tests). Re-enrol if the light changes a lot.
* **Reflections** on the glossy floor: tested in the simulator only (faint mirror image); strong lamps may give
  bright spots on the floor that look like tape - RANSAC rejects most of them.
* **Distance** comes from the floor plane: wrong camera height or tilt = wrong distance. Measure them.
* HOG enrolment was not testable in the simulator (blocky synthetic people); motion or box enrolment work.
* All numbers above come from the simulator: the thresholds are defaults to tune on the real floor.
