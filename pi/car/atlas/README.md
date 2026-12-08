# ATLAS (experimental, December 2026)

One lean pipeline meant to replace the stack of detectors / trackers / models:

    frame -> tape likeness per pixel (vision.py, a 300-weight neural network trained on our recordings)
          -> evidence map of the floor around the car, every view of every head pose fused (memory.py),
             registered against odometry drift (engine.py)
          -> the line as a persistent path with a short prediction (path.py)
          -> where to look next (gaze.py) + pure pursuit and a speed plan (pilot.py)

User settings: Safety (`auto_safety`), Top speed (`atlas_max_speed`), Slowest speed (`atlas_min_speed`),
`atlas_head`, `atlas_look_up_s`. Select it with `auto_model = atlas` (console: Settings > Driving brain).

## Status: NOT reliable yet - do not use it for a demo

Simulator (tools/atlas_bench.py, USB camera 60 deg / 9 cm, 2 seeds x 2 frame rates, commit 2bd269f):

| setting (safety / top %) | passes | fails |
|---|---|---|
| 50 / 40 | corner, loop | straight (wanders after the end), s_curve 3/4, zigzag90 2/4, zigzag120 1/4, holes 3/4 |
| 80 / 30 | corner, loop | zigzag90 0/4, zigzag120 1/4, holes 1/4 |
| 20 / 70 | (none within limits) | most tracks |

Main remaining causes: reflections on the floor that look like tape get followed (zigzag corners, past the end);
results flip between seeds. Engine cost 11.5 ms per frame on the dev machine (target 9; Pi 4 about 4x slower).
Real recordings (tools/atlas_replay.py, 20 sessions of 8 Dec 2026, open loop): tape found on 63 % of labelled tape
frames (the old detector: 91 %), 1 false new line (old detector had a line on 55 % of no-tape frames); a 3 deg
error of the camera pitch costs up to 15 points.

What works and is reusable now: the tape-likeness vision (about 4 ms, half the false alarms of the hand-made
formula on no-tape frames; `tools/atlas_train.py` retrains it on new recordings), the floor-map view in the
console ("pipeline" tab), the replay and bench tools, tests/test_atlas.py.

Next steps (in order): steer on the tape seen in the CURRENT frame and use the map only for what the frame does not
show; add simulator frames (exact labels) and the reflection frames of the recordings to the vision training;
bring the engine under 9 ms. Lab notes of the hardening work: see the commit messages of branch `atlas`.
