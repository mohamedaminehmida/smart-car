# Teaching the car (pillar 1)

Each task learns in its own way, chosen for what it has to recognise and for the Raspberry Pi
(1-4 GB of RAM shared with the camera, the web server and the 50 Hz control loop).

| Task | How it learns | When / where | Size on the Pi |
|---|---|---|---|
| **Our tape vs anything else** (reflections, shoe soles, other lines) | Logistic regression on ~20 numbers per candidate blob (sharpness, perspective, width in cm, colour against the floor, texture, glare ...), trained on *your* floor | Once, on a PC: `tape_label.py` then `tape_train.py` | `models/tape_model.json`, ~1.6 kB; microseconds per candidate |
| **Small colour changes of the tape** (another roll, dirt, shadow) | Colour memory: running mean / spread of the tape colour *relative to the floor beside it*, updated only from unambiguous detections | Continuously while driving; **Learn tape** in the console resets it | 6 numbers |
| **Following, turns, holes, speed** | No learning: geometry and physics (pure pursuit, speed from curvature and braking distance). What is "learned" is the car itself: measure *Car speed at 100 %*, *wheelbase*, then tune *Max sideways acceleration* and *Planned braking* on the track | Calibration by the team | nothing |
| **Obstacles** (boxes, bins) | Colour classifier (Bayes rule on hue x saturation histograms of obstacle and floor pixels), then geometry (an obstacle has height), then the distance sensor confirms | Once, on a PC: `obstacle_colour.py` | `models/obstacle_colour.npz`, ~8 kB |
| **Object types** (low priority, not active) | A pre-trained detector (NanoDet-Plus, COCO classes) run *only* on a confirmed obstacle, or a k-nearest-neighbour on colour / shape features with ~20 photos per object of the course | Later | NanoDet: 3.8 MB file + ~60 MB while running, 0.2-0.4 s per run on a Pi 4; k-NN: a few kB |

Why not one neural network for everything? It would need thousands of labelled images of *our* floor, would not fit
comfortably next to everything else on the Pi, and when it is wrong nobody can say why. The small models above
learn from a few hundred examples, and their weights can be read (`tape_train.py` prints which cue matters).

## 1. Record

On the car: open the console, point the camera as for line following, press **Rec**, drive slowly by hand over the
track (bends, holes in the tape, reflections, people's shoes near the tape, other lines on the floor), press **Rec**
again. The video is in `pi/recordings/`. Also record a few clips of the floor **without our tape** (reflections,
shoes, other lines, stickers): they are the most useful examples of "not tape".

Copy `pi/recordings/*.mp4` and `pi/car_config.json` (camera geometry and detector settings) to your PC.

## 2. Label (PC, needs a screen)

```bash
cd pi
python tools/tape_label.py --source recordings/rec-20261120-101500.mp4 --out data/tape/run1.csv
python tools/tape_label.py --source recordings/no_tape.mp4 --out data/tape/neg1.csv --all-negative
```

One frame in 5 is shown with the candidates numbered; the detector's choice is green. `Enter` = it is right,
`1`-`9` = that one is the tape, `0` = none is, `s` = skip, `u` = undo, `q` = save and quit.
Aim for 300+ labelled frames from several recordings and lighting conditions (morning sun, evening, lights on).

## 3. Train

```bash
python tools/tape_train.py data/tape/*.csv
```

It tests on each recording with a model trained on the others, prints how often the hand-made score and the
trained model pick the tape, and saves `models/tape_model.json`. Copy that file to `pi/models/` on the car.
In the console (Tuning, Vision): *use the trained model* (on by default when the file exists) and *trust in the
trained model* (0.7: a blend with the hand-made score; 1 = model only).

Check: in the Tracking view the green outline must stay on the tape; if the model makes things worse on your
floor, untick it - the car goes back to the hand-made score.

## Obstacle colour

```bash
python tools/obstacle_colour.py --source recordings/rec-....mp4
```

Box the obstacles with the mouse in a few frames (Enter after each box, Esc for the next frame), then copy
`models/obstacle_colour.npz` to the Pi.

## Reports of recorded autopilot runs

The car records every autopilot run (see the main README, "Recorded runs"). Download the zip from the console's
**Sessions** card, then on a PC:

```bash
python tools/session_report.py ~/Downloads/sessions-20261120-101500.zip
python tools/session_report.py recordings/sessions/20261120-101500_pursuit_s50 --svg
```

It writes `report.html` in each run's folder (and `index.html` comparing the runs when there are several). Plots use
matplotlib when it is installed, else plain SVG; the pictures of the key moments need OpenCV. Every recorded
`raw.avi` / `raw.mp4` is also good training material for `tape_label.py` (it is the plain camera, like the Rec button).

## Replaying recorded runs through the current code (`replay.py`)

```bash
python tools/replay.py tests/data/real/sessions/20261118-104325_hybrid_s90            # the run's own detector
python tools/replay.py SESSION --detector tape --set check_tape_width=false --video /tmp/s2.mp4
python tools/replay.py SESSION --detector tape --pilot hybrid       # + what the hybrid model would have commanded
python tools/replay.py --all                                        # all real sessions + screenshots: summary table
python tools/replay.py --all --detector tape --json before.json     # save the numbers, change the code, compare
```

Each frame is replayed at its recorded time with the run's own settings (`meta.json`, `--set key=value` to try a
change) and the head pose recorded in the telemetry, so the result is what the car would see today. Against the hand
labels (`tests/data/real/labels.json`, format in `tests/data/real/README.md`) it reports: tape recall (on frames where
the tape is clearly visible), precision, false lines by cause (reflection, window, wall, object, floor), centre-line
error in pixels and in cm (with the run's camera model), jumps between frames, vision time. `--video` writes a
side-by-side video (recorded on the left - overlay video, or raw + telemetry + the recorded line from detector.jsonl -
new detector on the right, labels drawn on both), `--out DIR` one JSONL per run with every frame's detection,
candidates, alternatives and verdict. `tests/test_real_replay.py` runs the same metrics in the test suite with
minimum thresholds: raise them when a detector gets better. `tools/label_real.py` rebuilds the labels from their
source (`tests/data/real/label_source.py`) and draws check sheets.

## CPU benchmark on the Pi (`bench_cpu.py`, round 5b)

```bash
python tools/bench_cpu.py                 # on the Pi: real videos + simulator, prints a "BENCH ..." line to paste back
python tools/bench_cpu.py --quick         # 2 videos, 8 s of simulator
python tools/bench_cpu.py --compare       # also with Param vision_fast off (the full slow path)
python tools/bench_cpu.py --cpu-clock     # dev PC shared with other programs: per-thread CPU time, 1 OpenCV thread
```

Per stage (mean / 95th percentile, ms): capture copy, visual odometry, floor limit, every tape detector stage
(`perception.tape.*`), obstacles (one frame in 3), the console's overlay drawing and JPEG; then, in the simulator,
the vision step and the 50 Hz control tick stage by stage, and the console's state message. `--set KEY=VALUE`
tries a setting (e.g. `tape_proc_height=240`), `--json FILE` keeps all the numbers.

## Comparing the following models in the simulator

```bash
python tools/bench_models.py                     # every model x 7 tracks x safety 20/50/80 (~25 min on 2 cores)
python tools/bench_models.py --quick             # bird's-eye detector, safety 50 (a couple of minutes)
python tools/bench_models.py --models hybrid,pursuit --tracks corner_r03,zigzag_90 --safety 50 --video videos/
```

It prints, per run, whether the car finished correctly (stopped at the real end of the line), the largest and rms
sideways error, the mean speed, the time and the pilot's CPU time per tick, then a summary per model and safety level.
`--video DIR` writes one mp4 per run (camera + detected / expected / predicted line, and a top view of the map) to
compare the models by eye; `--json FILE` saves the numbers. Needs only numpy + OpenCV.

## Camera calibration tools ([G], round 4)

* `calib_target.py`: writes a printable A4 chessboard (`calib_target_A4.pdf` / `.png`, 8 x 5 squares of 30 mm with a
  100 mm check bar). Optional extra for the Smart calibration ("Printed target on the floor"): print at 100 %, lay it
  flat beside the tape, in view of the camera.
* `calib_from_video.py <session folder | video>`: what a recorded run says about the camera. On frames with a
  confident straight tape, the tape's known width gives the camera angle and the lens height for a few candidate
  fields of view, next to what the run's saved calibration measured for the tape's width. Example (first real run):
  saved calibration -> the 5 cm tape measures 9.3 cm; with a 52 deg field of view the camera looks 34 deg down from 9.3 cm.
* `calib_replay.py <calibration log folder | its zip>` ([C], round 5): re-runs the smart calibration's solver
  (`car/calib_solve.py`, the same code as on the car) on a log the car saved (`pi/recordings/calibration/`, "Download
  calibration log" in the dialog), and prints the logged result next to the replayed one with every attempt and why
  it was refused. `--remeasure` measures the tape again in the saved pictures (to test a change of `car/tapecal.py`),
  `--tape` / `--ruler` / `--fov DEG SIGMA` / `--no-relaxed` answer "what if", `--json` writes the reports.
