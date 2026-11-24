# G7 Smart Car Console

A guide-dog-inspired Raspberry Pi smart car (EURECOM multidisciplinary project S5, group 7).
Drive it by hand, or switch on the **autopilot** and let it follow a white tape line while you watch,
in real time, exactly what the camera sees and how the image is processed.

Built on the [Freenove Three-wheeled Smart Car Kit](https://github.com/Freenove/Freenove_Three-wheeled_Smart_Car_Kit_for_Raspberry_Pi).
The original Freenove code is kept untouched in `Server/`, `Client/` and `mjpg-streamer/`; everything new lives in [`pi/`](../pi).

## Features

| | |
|---|---|
| **Autopilot toggle** | One switch (or `P` / Triangle). Follows a white line on the full frame, no cropping. |
| **Live vision** | Four views: raw camera, tracking overlay (with 25-100 cm distance rings), top-view mask, and a 6-stage pipeline (camera, bird's-eye floor, top-hat, mask, path in metres, result). |
| **Smart line following** | Aymen's tape detector (default) finds the tape on glossy floors by its shape, rejecting reflections even when they are brighter than the tape, and measures it in cm and degrees; a latency-compensated pure-pursuit pilot turns it into wheel speeds, plans the speed from the curvature and from how much line is visible, and rejects detections that jump. |
| **Speed control** | Separate manual and autopilot speed sliders, adjustable while driving. **Nitro** (`Shift` / R1 / button) = full speed in both modes. The autopilot brakes *before* the bends it sees coming, speeds up gently afterwards, and slows down when the line is unsure. |
| **Holes and corners** | Short holes in the tape (worn or missing pieces, up to 20 cm) are jumped; sharp corners are followed round; the car stops only where the tape really ends inside the picture. |
| **Obstacles** | The kit's ultrasonic sensor ("radar") plus camera box detection, fused: the autopilot slows down, waits in front of an obstacle, and drives on when it is gone. A head-mounted sensor that looks at the floor raises the head to check what only the camera saw. |
| **Recorded runs** | Every autopilot run is saved on the car (camera video, tracking view with a HUD, ~20 lines of data per second, events), from a second before it engages until it stops for any reason. Download the zip from the **Sessions** card; `pi/tools/session_report.py` turns it into a report with plots and pictures of the key moments. |
| **Learns the tape** | A classifier trained on your own floor (record with **Rec**, label, train: `pi/tools/`), and a colour memory of the tape learned while driving (**Learn tape** re-learns it). |
| **Camera orientation** | Pan/tilt servos from a 2-D pad, sliders, arrow keys or the right stick. Saves a "line view" preset. |
| **Active camera (gaze)** | Optional (*Autopilot moves the camera*, camera card; off by default until tried on the car): in autopilot the head turns towards where the line is expected (bends seen coming, line memory), tilts down to look closer and slows the car when reflections clutter the picture (scattered bright blobs, burnt-out floor: `clutter` / `glare` shown under the toggle), and looks left and right when the line is lost. A manual camera move pauses it for 4 s. Needs the pose-aware camera geometry (`pi/car/gaze.py`, `pi/car/image_quality.py`). |
| **Fail-safes** | Big STOP (`Space` / Circle) latches the motors off until re-armed; the car also stops if the browser connection drops, the tab freezes, the line is lost for too long, or the camera stalls. |
| **PS4 controller** | Bluetooth DualShock 4 on your PC: analog triggers, stick steering, rumble on alarms. |
| **Kart mode** | One checkbox turns the car into an arcade racer: 3-2-1-GO countdown with traffic-light LEDs, looping music that speeds up with the car, gear-shift blips, turbo jingle, an "item box" roulette when the autopilot starts, a spin-out when the line is lost and a finish fanfare with a chequered-flag LED at the end of the line. **Drift** (hold `X`): tyre screech, then blue and orange sparks that charge, and a boost fanfare when you release. `Space` or unticking switches it all off. |
| **Buzzer and LED** | Startup / autopilot / alarm / stop sounds, four songs, a horn, and status-coloured RGB LED patterns. |

## How it works

```mermaid
flowchart LR
  subgraph PC["PC browser"]
    UI["Console UI<br/>keyboard + PS4 pad"]
  end
  subgraph Pi["Raspberry Pi"]
    CAM["Camera Module 3<br/>picamera2"] --> TRK["Line detector<br/>bird's-eye + top-hat"]
    TRK --> CTL["Path follower<br/>pure pursuit + speed plan"]
    CTL --> SAFE["Safety layer<br/>E-stop, watchdog, line-lost"]
    SAFE --> HW["Shield over I2C<br/>motors, steering, camera servos,<br/>buzzer, LED"]
    TRK -. "MJPEG views" .-> UI
  end
  UI -- "WebSocket: drive / commands" --> SAFE
  SAFE -- "telemetry 20 Hz" --> UI
```

**Perception** (by Aymen KHECHINE, `pi/car/tape_detector.py`, `line_detector.py`, `geometry.py`, `preprocess.py`). Three line detectors can be
chosen live in Tuning, Vision, "Line detector":

* **tape** (default, November 2026 version, tuned on real frames of our track): the tape is grey-beige, not white, and the glossy floor
  reflects windows and chairs, often *brighter* than the tape, so "the brightest thin thing" follows reflections. This detector finds
  everything brighter than the local floor, cuts it along sharp edges, and then **scores** each candidate on what distinguishes a physical
  tape from a reflection: crisp edges (reflections are blurred), perspective (the tape narrows towards the horizon, a streak does not), no
  burnt-out pixels inside, lying on the floor, long, starting near the bottom, and continuity from the previous frame. Merged "tape + glow"
  blobs are split and traced row by row. In the Camera and Tracking views every candidate is outlined with its score (green = the tape, red = rejected).
* **birdseye**: the floor is warped into a metric top view and a white top-hat keeps what is thin and brighter than its surroundings. Very
  clean on matte floors, but it can follow a thin reflection; it also reports junctions.
* **simple**: a plain brightness threshold, needs no camera geometry.

The two metric detectors give the same measurements (offset in cm, angle, curvature, how far the line is seen) once the camera geometry is set.
**Pilot** (`pi/car/controller.py`, class `PathFollower`), once per 20 ms:

1. *Latency compensation*: the measurement is 100-200 ms old when it arrives. The car's motion since then is dead-reckoned from the
   wheel speeds it actually ran, and the line is moved into the car's current frame.
2. *Pure pursuit*: it aims at a point on the line a look-ahead distance away (grows with speed, is shortened in tight curves so the
   car cuts them by less than a set number of cm, and is limited to what is visible) and drives the circle through it.
3. *Curvature to steering*: with the steering **servo** (default) the bicycle model gives the angle, `tan(delta) = curvature x wheelbase`,
   turning about the rear wheel, so the path is tracked in a frame centred on the rear wheel. Because the camera cannot see the 19 cm of floor
   just in front of the car, the pilot keeps a **memory of the line it has already seen**, moved by odometry, and keeps following it for a moment
   if the line leaves the camera view in a bend. With *differential* steering (wheel speeds, `pi/car/drive.py`) the exact inverse of the wheel mix is used instead.
4. *Speed plan*: slower in curves (sideways acceleration limit), never faster than it can stop within the visible line, slower at
   junctions, and a stop at the end of the line. **Nitro** bypasses the plan.
5. *Safety*: it never starts, or drives, without a line: with no line seen yet it stays put, and with a line seen before it follows its memory for a moment, then stops.
   Also: a detection that jumps away from where the line should be is ignored, a short bright spot is not a line, and when the
   line is lost the car searches towards the side it was last seen, then stops.

The **Path planner** card shows all of it live: the line ahead, the look-ahead circle, the target, the arc being driven, and what limits the speed.
## Quick start

On the Pi (Raspberry Pi OS Bookworm), stop Freenove's own server first so only one program owns the I2C shield and the camera:

```bash
git clone https://github.com/mohamedaminehmida/Projet-S5-G7.git
cd Projet-S5-G7
bash scripts/setup_pi.sh        # once: apt packages, I2C, virtualenv
bash scripts/run.sh             # start the console
```

Then open `http://<pi-address>:8000` on your PC (find it with `hostname -I` on the Pi, or try `http://raspberrypi.local:8000`).

**Gamepad not detected?** Browsers only expose controllers to secure pages. Either run `bash scripts/gen_cert.sh` once and
start with `bash scripts/run.sh --https` (accept the one-time certificate warning), or in Chrome open
`chrome://flags/#unsafely-treat-insecure-origin-as-secure`, add `http://<pi-address>:8000` and relaunch. Pair the PS4 pad
over Bluetooth in Windows (hold **Share + PS** until the light bar flashes), then press any button on the page.

### First-run calibration (5 minutes, wheels off the ground)

1. **Motor direction**: tap `W` at low speed. The car must go towards the two-wheel end (the camera side). If it goes backwards, tick *Reverse motor direction*.
2. **Steering**: the servo turns the front wheels. Press `D` with the car on blocks: the wheels must turn to the right. If they turn left, tick *Reverse steering*; adjust *Straight-ahead trim* until they point dead straight at rest, and *Max steering angle* to the real lock. Then drive slowly: `W` + `D` must curve right. **Hold `X`** (✕ on the PS4 pad) for differential steering on top of the servo: the two wheels also run at different speeds, for a tight turn, or a spin on the spot when stopped, like a handbrake turn in a game. Release it and you are back to servo steering. If you ever need steering with wheel speeds only (no servo), set *Steering method* to *differential*.
3. **Straight-line balance**: drive straight at moderate speed. If the car drifts right, move *Straight-line balance* to the right (+); if it drifts left, to the left. Motors are never identical, and the autopilot works much better once a straight line is straight.
4. **Camera directions**: move the pad. If up/left is mirrored, tick *Reverse pan* / *Reverse tilt*.
5. **Line view**: after the camera calibration (next point) press **Auto view** in the camera card: the car computes
   the best line view itself and explains it in numbers (see *Smart camera* below). By hand: tilt the camera down until
   it sees the floor in front of the car (no horizon), then press *Save as Line view* (and switch *Auto view* off in Tuning, Camera).
6. **Camera geometry: Smart calibration** (automatic, about 30 seconds). The detector measures in centimetres and the
   head moves, so the car must know its camera (angle, roll, lens height, field of view) and its head (how the two
   servos turn it, its lever arms). It measures all of it by itself from the **tape**:
   1. Put the car on a **straight, flat piece of tape** (60 cm or more of straight tape ahead), pointing **exactly
      along it**, tape under the middle of the car. This defines "straight ahead".
   2. Press **Calibrate camera**, check in the live picture that the tape is visible, type the **tape width**
      (measure it: 5.0 or 4.8 cm matters). Optional: the lens height measured with a ruler (a cross-check), or tick
      *Printed target on the floor* after laying the chessboard of `pi/tools/calib_target.py` flat beside the tape.
   3. Press **Start** and do not touch the car. It finds the tape, moves the head to about 15 positions, reads the
      tape's two edges in each picture (drawn in colour on the live view), fits everything by least squares,
      measures the servo lag, sets the Auto view and measures the tape once more.
   4. Read the result: a **quality score** (0-100; below 50 nothing is saved) and a list of checks, each with what
      to fix when it fails (tape not straight, wrong tape width, camera crooked, servo not turning ...), and the
      values before -> after with their uncertainty.

   **Recalibrate (camera remounted)**: the camera is held on its bracket by a pin. When it was taken off and put
   back (or knocked), press **Recalibrate** with the car on a straight tape: about 10 seconds, only how the camera
   sits on the bracket (angle, roll, yaw, lens height) is measured again; the servo model is kept.
   While driving, the car keeps checking the tape's width on straight pieces (**self-check**): if it stays wrong,
   a chip says *calibration looks wrong* and the tape is no longer rejected for its width until you recalibrate.

   *Manual steps* (third tab of the window) is the older procedure with two strips at measured distances; each step
   can be skipped (the default stays) or run again:
   1. *Lens height*: head at Line view, measure floor -> middle of the lens, **Save** (optionally the head's lever arms).
   2. *Tilt + view*: two tape strips across the floor at D1 ~ 30 cm and D2 ~ 60 cm from the point under the lens,
      **Run**: the head turns straight ahead, the car finds the strips and solves tilt + field of view (or click them).
   3. *Tilt gain* (strips still there), **Run**: the head tilts +/-12 deg and the strips are measured again.
   4. *Straight ahead*: strips away, car on a straight tape pointing along it, **Run**: finds the pan that looks along the car.
   5. *Pan gain* (same tape), **Run**: the head pans +/-20 deg; the tape's turn gives the gain (sign included).
   6. *Servo lag* (optional), **Run**: the head steps four times and the car times when the picture moves.
   7. *Check*, **Run**: five head poses; the tape must stay within 1.5 cm / 3 deg (and its measured width match).
   Move the head with the buttons and watch: the blue distance lines and the tape's numbers stay put. Ticking
   *Reverse pan / tilt* later converts the calibration automatically. A red chip warns only if the camera was never
   calibrated, or the head moved along an axis whose gain was not measured.
7. **Speed of the car**: drive 1 m at 100 % and time it, then enter it as *Car speed at 100 % power* (Tuning, Autopilot). Also check *Distance between the two front wheels*. These turn the pilot's plans into real speeds (latency compensation, sideways-acceleration limit).
8. **Focus** (Camera Module 3): sharpness is fixed at start-up from *Focus*; 5 dioptres is about 20 cm. Lower *Exposure compensation* (EV) if reflections are burnt out.
9. **Test the vision first**, car on blocks: put the tape under it and open the *Pipeline* view. Panel 4 (mask) must show only the tape, panel 5 the line in metres. If the tape is missed, lower *Tape contrast needed*; if reflections get in, check the tape width setting.
10. **Then autopilot**, at low speed on a clear floor. Raise *Autopilot speed* in steps. The autopilot **only starts when it sees a steady line under the car** (within 15 cm of its axis, roughly along it, at least 20 cm long, for 0.4 s): the switch says "Put the car on the tape to start" until then, and "Ready: line under the car" when it may start. The line chip reads **LINE LOCKED** (usable), **LINE WEAK** (something bright was found but it is too short or too uncertain to follow) or **LINE LOST**.

**November 2026 additions** (pillar 1 going further, Aymen KHECHINE):

* *Bug fixed*: with the default **tape** detector the car was driven by the old PID (`core.py` chose the path follower only for
  `birdseye`), so none of the above (speed plan, line memory, latency compensation) was used. Both metric detectors now use the path follower.
* *Traced line*: the tape detector walks along the tape on the floor, 3 cm at a time (`TapeDetector._trace_path`), so the line is an
  ordered polyline that can turn a sharp corner (a polynomial X(Z) cannot: the second leg of a corner runs sideways). Where the tape stops,
  it looks for another piece of tape straight ahead within **Tape detector: jump holes up to** (20 cm) that has the same width, colour and
  perspective (reflections of chair legs line up with the tape but keep a constant width) and jumps to it. It also reports whether the tape
  ends *inside* the picture (a real end) or *leaves* it (a corner, a bend wider than the view): only the first can stop the car.
* *Corners*: a line leaving the picture is extended along its last direction for aiming, so the car keeps turning into the corner until the
  next leg comes into view; a short stub of the next leg is accepted when it lies exactly where the remembered line goes.
* *Speed plan over the whole visible line*: at each point ahead, the curvature allows `v = sqrt(a_lat / k)`; to reach it in time the car may go
  at most `sqrt(v^2 + 2 a_dec s)` now (**Planned braking**). It then speeds up at **Speeding up**. Slower when the detection is unsure, when the
  car is off the line, and near an obstacle.

Simulated comparison (servo steering, tape detector, `tests/sim_world.py`, before -> after):

| Track | before | after |
|---|---|---|
| straight with a 6 cm and a 12 cm hole | stops at the first hole | reaches the real end |
| 16 cm hole | stops at it | reaches the real end |
| bend of radius 30 cm | line lost | followed (max 5 cm off) |
| sharp 90 degree corner | line lost | followed (max 7.5 cm off: the car's turning circle) |
| bend of radius 30 cm at 0.72 m/s | line lost (15 cm off) | brakes before it, max 3.8 cm off |

### Smart camera (round 4, November 2026)

What the first real tests showed: the saved geometry was wrong by a factor 2 (the 5 cm tape measured 9-19 cm, so the
tape detector rejected it), and the hand-made line view looked at walls and windows. Since then:

* **Head chain** (`pi/car/camera_pose.py`): chassis -> pan servo (vertical axis) -> tilt servo (horizontal axis, *Tilt
  axis in front of the pan axis*) -> bracket -> lens (*Lens in front of / above the tilt axis*, *Lens to the right of
  the pan axis*) -> camera with its small **mount angles** (*Camera roll / yaw on its bracket*, the pitch offset is
  in *Camera angle below horizontal*). The servo model (gains, straight-ahead pan, arms, lag) is fixed once measured;
  only the mount changes when the camera is remounted. The printed head (`hardware/head_mount`) only needs its arm
  lengths typed in Tuning, Geometry - or nothing: the calibration fits them too.
* **Calibration from the tape** (`pi/car/tapecal.py`, `pi/car/calibration.py`): the two edges of a straight tape meet
  on the horizon (-> camera angle), the tape's width in pixels grows with the distance below the horizon at the rate
  `W cos(pitch) / H` (-> lens height from the known width `W`), and the head's own motion ties ~15 views together
  (-> servo gains with their signs, roll, field of view, lever arms). Simulation: gains to 1 %, angles to 0.3 deg,
  height to 1 mm, field of view to 0.6 deg; with real, wrinkled tape expect 2-3x that (the dialog shows +- values).
* **Self-check** (`pi/car/calib_watch.py`, *Check the calibration while driving*): tape width on confident straight
  frames; *Correct small calibration drift from the tape* (off by default) nudges angle and height slowly.
* **Auto view** (`pi/car/viewpoint.py`, *Auto view* in Tuning, Camera): looking steeper is better for everything (no
  walls, smaller blind zone, bigger tape, fewer reflections) except seeing far, and how far the car must see follows
  from its speed: `look = 1.25 x (reaction time x speed + speed^2 / (2 x braking)) + 15 cm`, at least *see at least
  this far ahead*. So the car takes the **steepest view whose top still reaches that distance**, keeps the top of the
  picture below *the floor ends about here* (or the perception's own floor limit), and reports blind zone, far edge,
  tape size in pixels and the speed the view is good for. Example for the team's car (lens 9.3 cm, 52 deg lens):
  0.17 m/s with the old 45 cm minimum -> camera 29 deg down, floor seen from 8 to 60 cm, tape 75 px wide at the 45 cm
  look-ahead (round 5b: the minimum is 70 cm, see *Driving on the simulated car* below); 0.5 m/s -> 26 deg,
  9 to 93 cm; 0.8 m/s -> 24 deg, 10 to 141 cm (limited by the floor limit: "good up to 0.69 m/s"). The team's hand-made
  view (tilt 62, 23 deg down) had the top of the picture 1.9 m away: walls and windows.
  With *Autopilot moves the camera* on, the tilt follows the speed while driving (slowly, with a dead band).
* **Head hardware** (Tuning, Geometry): `freenove` (the kit's head, as today), `printed_A`, `printed_B` (the printed
  head of `hardware/head_mount`, sensor on the tilt bracket / on the pan stage). Switching fills the lever arms, the
  lens height, the sensor mount and height and the steepest useful view (option B: 50 deg, beyond it the bracket is in
  the picture), and asks for a new Smart calibration (which also finds the tilt servo's direction on the new head).
* **Head requests**: the recovery logic may ask the gaze for a direction (`core.head_request`); see `pi/car/gaze.py`.
* **Distance sensor mounts** (*Where the sensor is mounted*): `head` (tilts with the camera: the head is raised to
  check a camera-only obstacle), `pan` (printed head option B: turns with the camera but stays horizontal - no head
  raise, echoes count as "on the path" within 20 cm of the car's axis, and a waiting car sweeps the head once like a
  radar to see how wide the obstacle is), `fixed`.
* Tools: `pi/tools/calib_target.py` (printable A4 chessboard, PNG + PDF), `pi/tools/calib_from_video.py <session>`
  (what a recorded run says about the camera: pitch and lens height from a straight tape).
* **What the first real videos say** (session 104144 starts on a straight tape; `calib_from_video.py`): the camera
  looked about **34 deg down** at tilt 73 (the saved calibration said 23), from **9.3 cm** (the team's ruler: 9.0),
  with a field of view of about **52 deg**: the Camera Module 3 is a 16:9 sensor (66 deg wide), and a 640 x 480
  picture keeps only its middle 4:3 part. One view cannot separate the field of view from the angle; the 52 deg is
  the one that agrees with the ruler. With that geometry the 5 cm tape measures 5.0 cm (+-0.35) in every frame,
  against 8.5-9.3 cm with the saved one. That camera saw the floor only from 7 to 37 cm ahead.

### Robust calibration and "Check my setup" (round 5, [C])

The team reported that the smart calibration "does not work as intended". Simulated with the real tape (3 cm,
wrinkled, glossy floor: `tests/sim_world.py` `RealTape`), the round-4 flow passed on a clean straight tape but
saved or refused wrongly when: a reflection lay beside the tape (fit garbage: roll 20 deg, view 124 deg), the camera
was cropped (22 deg: the fixed head poses lost the tape in 11 of 15), the tape was very wrinkled (fit 1.5 px limit),
or the lens height was measured to the top of the camera (flagged, but saved anyway without saying why). Now:

* **Pre-check** (in the dialog, live, before Start): *I see the tape*, *straight*, *centred*, its width in pixels
  (and in cm once calibrated), edge *sharpness*, *glare*, *light*, with a green / amber / red light and ONE
  instruction (`pi/car/calib_guide.py`).
* **Adaptive head sweep** (*Calibration: head sweep*): the head steps outwards along each axis with steps scaled to
  the field of view and stops a direction as soon as the tape leaves the picture (one half step is tried first).
* Every pose is measured twice: the round-4 band and a **robust** one (`measure_band(robust=True)`: rows traced
  through crease lines, tolerance relative to the tape's width, soft-edged bands = reflections score lower).
* **Fallbacks, in order** (`pi/car/calib_solve.py`): the whole head -> *fewer unknowns* (field of view FIXED to the
  sensor's value from `camera.info`, lever arms within 1 cm) -> *one view* (angle and lens height from the tape's
  width) -> *manual numbers* (nothing saved; the numbers measured per view and the best guess). Each level is tried
  with strict limits, then (*Calibration: retry with relaxed limits*) relaxed ones; views that disagree (a reflection,
  the end of the tape) are left out. The result says which level was used and why the others were refused.
* **Inconsistent inputs** are explained: the ruler higher than the tape says by 0.6-2.2 cm = measured to the TOP of
  the camera (the ruler is then ignored); otherwise "with your ruler the tape would be X cm wide": nothing saved.
* **Never a bad result**: a final check from the line view (the tape must measure its width with the new geometry,
  within 15 %; else one automatic re-solve on the robust bands, then refused). From the console the result then
  **waits**: the live picture shows distance rings before (red) and after (green) and the tape's edges as the new
  calibration sees them; **Accept** saves, **Reject** (or closing the dialog) keeps the old calibration.
* **Calibration log**: every run (and every self-test) leaves `pi/recordings/calibration/<date>_<kind>/` (pictures
  of each head pose, the bands, the solver's inputs and every attempt, checks, camera info, decision). **Download
  calibration log** in the dialog zips the last one; `python pi/tools/calib_replay.py <zip>` re-runs the same solver
  at a desk (`--remeasure`, `--tape`, `--ruler`, `--fov`, `--no-relaxed`).
* **Check my setup** (button in the vision card, message `{"t": "self_test"}`, `pi/car/selftest.py`): camera model,
  field of view and crop (warns when cropped), brightness, glare, exposure, the tape and its width with the current
  calibration, the calibration's state / quality / age / self-check, the servo directions (the head moves 5-6 deg and
  the picture must move the way the calibration predicts: reversed horn, swapped cables, dead servo), and, only
  after confirming that the wheels are off the ground, a half-second motor kick. The result is a checklist with what
  to fix, an event, and it is saved into the next session's `meta.json` (`self_test`).
* **Presets** (`pi/presets/calibration.json`, group *Calibration*): what to expect (Camera Module 3 / 2, lens 8 or
  18 cm, 3 cm tape) and the round-4 behaviour for comparison. They never overwrite a measurement.

### The whole head on a glossy floor (round 5b, [C2])

The end-to-end simulator showed that on the glossy floor the Smart calibration fell back to *one view* (quality
60): when the head looked up a little, the best straight bright band of the picture was a **window** (on the wall,
or its mirror image in the floor), not the tape; those wrong views were a large share of the sweep, so the
whole-head fit bent to half-fit them (edges 52 px off, roll 20 deg) and the servo gains, the straight-ahead pan,
the lever arms and the servo lag were never measured. Now:

* **Only floor-shaped bands** (`tapecal.floor_shape`): a band on the floor always gets narrower upwards (its edges
  meet on the horizon, above it). A window (parallel sides) or a mirror image (wider upwards) scores 12x lower. The
  floor's brightness is taken from the lower half of the picture when a bright wall fills the top.
* **Every band is kept** (`tapecal.measure_bands`, the `cands` of each view in the calibration log) and the tape is
  **tracked through the sweep** (`calib_solve.select_tape`): one band of a view near the start gives a first model
  (camera angle, lens height, where it looks); the head moves by known, commanded angles, so the tape must appear
  exactly where that model puts it in every other view - for both possible directions of each servo (RANSAC over
  anchors and signs, tolerance growing with the head's move). The largest consensus wins, the head is refitted on
  it, and each view keeps the band nearest the refined prediction (or is left out). A reflection does not stay at
  one place on the floor when the head moves, so it cannot win. The dialog says how many poses needed it.
* **Final check where the tape must be**: the band within 15 px of where the new calibration puts the tape, from
  the line view, else from the start pose, else from the clearest sweep pose.
* **Servo lag** by normalised correlation (the camera's repeating noise pattern fooled the phase correlation: 0.3-0.5 s
  instead of 0.15 s); the step is a fifth of the field of view.

Simulated car, straight 3 cm tape, fresh settings (truth: 15.0 deg at tilt 120, 8.0 cm, 54 deg, gains -1 / +1,
lag 0.146 s as the frames see it): glossy floor before -> one view, quality 60, gains / lag not measured; after ->
whole head, quality 96-100 on two seeds and two window layouts (pitch 15.38-15.42: the simulator draws the tape about
1.5 px wide, which alone reads 0.4 deg; height 8.01-8.03 cm, fov 53.9-54.0, gains -0.995..-0.999 / 0.994..0.998, lag
0.145-0.153 s). Matte floor: quality 100 (was 96). The driving self-check then reads the tape at 3.0 cm (ratio 1.00).

### Tuning the autopilot

The pilot has far fewer knobs than a PID because the geometry does most of the work:

| Symptom | Change (Tuning, Autopilot unless noted) |
|---|---|
| Cuts corners | Lower **Corner cutting allowed**, or lower **Look-ahead growth** |
| Understeers and loses the line in a tight bend (servo) | Raise **Steering aggressiveness** (1.6 by default; too high makes it weave); check **Steering wheels to rear wheel** (wheelbase) |
| Weaves on straights | Raise **Look-ahead growth** or **Look-ahead at standstill** |
| Twitchy steering | Raise **Command smoothing** towards 0.3, lower **Steering rate limit** (Steering) |
| Too slow in curves | Raise **Max sideways acceleration** |
| Always the same drift on a straight | **Straight-line balance** (Speed) |
| Follows a reflection streak | Calibrate the camera (the car then rejects bands whose real width is not the tape's: *Reject bands that are not tape-wide*, *Width tolerance*), and use the **tape** detector |
| Follows a bright spot | Raise **Shortest line segment accepted**; with the tape detector raise **Tape detector: minimum score**; if it keeps locking onto a reflection, try the *birdseye* detector |
| Tape missed (tape detector) | Lower **Tape detector: brighter than the floor by**, lower **minimum score**; check the Pipeline view, panel 3 and 4 |
| Stops at curves ("end of line") | Lower **Stop when the line ends within** |
| Stops at a hole in the tape | Raise **Tape detector: jump holes in the tape up to** (Vision); check in the Tracking view that the dots continue past the hole |
| Brakes too late / too hard for bends | Lower **Planned braking**; lower **Max sideways acceleration** |
| Too slow to get back to speed | Raise **Speeding up** |
| Stops for a stain on the floor | Check the sensor is enabled; with a fixed sensor set **Where the sensor is mounted** = fixed |
| Metric values look wrong (distances, angles) | Run **Calibrate camera**, step 7 *Check*: if the tape moves when the head moves, redo the gain steps; check *Lens height* and *Field of view* |

With the *simple* detector the old PID gains (Kp, Kd, Kh...) apply instead.

### Autopilot models and the safety knob (autopilot v3, November 2026)

Several ways of following the same line can be chosen live in the Drive card (**Following model**, Param `auto_model`),
even while driving, so they can be compared on the track and in the simulator. All of them share **one map of the
line** (`pi/car/linemap.py`), so the camera's small view is not the only thing the car knows:

* every detection is placed in the odometry frame (wheel commands, or the visual odometry's measured speed when it
  has one) and **fused** with what was seen before: where they overlap, the map's position is averaged with the new
  one and its confidence grows; the far, less precise part of a detection and points inside a jumped hole count less;
* a detection far from the map (a reflection) is **rejected**; after several in a row a long line may take over; the
  tail of a detection that wanders off the map (the tracer jumped onto a glare streak) is cut off;
* the line under the car (the ~19 cm blind zone) and behind is **remembered**, and slowly forgotten;
* beyond what was seen, the line is **predicted** along its last direction and curvature (orange dashes in the Path
  planner card): a bend seen starting far away is expected, and the camera head ([C2] gaze) looks there;
* a short piece of tape before a hole that "ends in the picture" no longer stops the car when the map has already
  seen the tape going on beyond the hole.

| Model | How it steers | Speed | Best for |
|---|---|---|---|
| **hybrid** (default) | predictive steering on smooth line; pure pursuit takes over (smoothly) in a bend tighter than 40 cm radius, when the tape leaves the view with little seen ahead, or when the plan is poor | from the plan | everything: the best of the benchmark below |
| **predictive** | light sampling MPC: ~100 two-piece steering profiles (then 3 speeds for the best 3) simulated over at least 40 cm of travel with the bicycle model and the servo rate, scored against the map (sideways error of the rear wheel, front axle and bottom of the camera view, heading, staying on the known line, keeping the line in view, smoothness, sideways acceleration, progress) | chosen jointly with the steering | smooth tracks |
| **stanley** | front-axle cross-track + heading error (Stanley), curvature feed-forward, 0.2 s preview | slows when off the line | precise on straights and holes |
| **pursuit** | the previous autopilot (pure pursuit + speed plan), unchanged at 50 % safety | speed plan | reference |
| **cautious** | pure pursuit on the map, safety at least 80 %; **stops and looks** when unsure (rejected detections, low confidence, glare), and drives on after 3 confident detections | slow | very bad lighting |

**Safety / speed** (Param `auto_safety`, slider "Safe ... Fast" in the Drive card, which also shows the resulting
cruise speed): one knob for how carefully every model drives. 50 % = exactly the values tuned above; the effective
values are in `plan["safety"]` and the session logs. `pi/car/safety.py`, `safety_profile()`:

| Effective value | from Param | 0 % (fast) | 50 % | 100 % (safe) |
|---|---|---|---|---|
| cruise speed | Autopilot speed | x 1.30 | x 1 | x 0.45 |
| sideways acceleration in bends | Max sideways acceleration | x 1.35 | x 1 | x 0.55 |
| planned braking for bends | Planned braking | x 1.30 | x 1 | x 0.60 |
| speeding up | Speeding up | x 1.30 | x 1 | x 0.60 |
| braking to stop within the seen line | - | 1.3 m/s2 | 1.0 | 0.6 m/s2 |
| look-ahead growth | Look-ahead growth | x 1.10 | x 1 | x 0.85 |
| corner cutting allowed | Corner cutting allowed | x 1.40 | x 1 | x 0.60 |
| min. detection confidence | Min. line confidence | - 0.10 | + 0 | + 0.20 |
| shortest line accepted | Shortest line segment accepted | x 0.85 | x 1 | x 1.40 |
| plausibility gate (map vs detection) | - | 11 cm + 40 cm/s | 8 + 30 | 5 cm + 20 cm/s |
| rejections before a new line takes over | - | 3 | 4 | 6 |
| how long to drive on memory | Stop if line lost for | x 1.30 | x 1 | x 0.50 |
| how fast on memory | - | x 0.85 | x 0.70 | x 0.45 |
| speed factor at the lowest confidence | - | x 0.80 | x 0.65 | x 0.40 |
| line predicted beyond what was seen | - | 40 cm | 30 cm | 20 cm |
| map memory fades over | - | 4 s | 3 s | 2 s |
| "stop and look" below confidence (cautious) | - | 0.25 | 0.35 | 0.50 |

**Compare them**: `cd pi && python tools/bench_models.py` drives every model over simulated tracks (straight with
holes, S-bend, 30 cm radius bend, two 90 degree corners, glare, a second whiter line beside the tape, faster cruise) at
safety 20 / 50 / 80 and prints the table below; `--video DIR` writes one mp4 per run (camera image with the detected
tape and the expected / predicted line, plus a top view of the true tape, the map, the prediction and the target).
`--quick` is a one-minute check. On the car, the session recorder keeps `auto_model` / `auto_safety` with each run.

Simulator results (`tools/bench_models.py`, tape detector, servo steering, `car_speed_mps` 0.5 = cruise 0.17 m/s at 50 %, 1.0 m/s and 60 % on *fast*). Per track at 50 % safety: finished?, max / rms sideways error of the front axle, mean speed, time to the end:

| track (safety 50) | hybrid | predictive | stanley | pursuit | cautious |
|---|---|---|---|---|---|
| straight_holes | ok 3.0/0.9 cm, 0.17 m/s, 16.6 s | ok 3.0/1.3 cm, 0.17 m/s, 16.7 s | ok 3.0/0.6 cm, 0.17 m/s, 16.7 s | ok 3.0/0.8 cm, 0.17 m/s, 17.0 s | ok 3.0/0.7 cm, 0.12 m/s, 24.5 s |
| s_curve | ok 3.2/1.8 cm, 0.17 m/s, 15.4 s | ok 4.5/2.8 cm, 0.14 m/s, 18.3 s | ok 3.1/1.9 cm, 0.10 m/s, 26.8 s | ok 3.2/2.0 cm, 0.15 m/s, 16.7 s | ok 3.0/1.9 cm, 0.09 m/s, 27.6 s |
| corner_r03 | ok 4.8/1.8 cm, 0.17 m/s, 11.9 s | ok 5.8/2.4 cm, 0.16 m/s, 13.0 s | ok 7.0/3.7 cm, 0.14 m/s, 13.9 s | ok 4.9/2.0 cm, 0.16 m/s, 12.8 s | ok 4.7/1.9 cm, 0.11 m/s, 18.7 s |
| zigzag_90 | ok 9.2/3.3 cm, 0.15 m/s, 10.2 s | ok 13.9/5.8 cm, 0.14 m/s, 10.6 s | ok 9.1/3.4 cm, 0.13 m/s, 11.8 s | ok 9.7/3.5 cm, 0.14 m/s, 11.1 s | ok 8.6/3.0 cm, 0.10 m/s, 14.5 s |
| glare | ok 1.9/1.1 cm, 0.15 m/s, 12.8 s | ok 3.6/2.1 cm, 0.15 m/s, 13.1 s | ok 3.5/1.5 cm, 0.12 m/s, 16.1 s | ok 2.1/1.4 cm, 0.17 m/s, 11.9 s | ok 2.0/1.3 cm, 0.07 m/s, 27.0 s |
| distractor | ok 1.3/0.8 cm, 0.14 m/s, 15.3 s | ok 2.2/1.5 cm, 0.14 m/s, 15.5 s | ok 2.7/1.1 cm, 0.13 m/s, 17.2 s | ok 1.5/1.0 cm, 0.17 m/s, 12.8 s | ok 1.4/0.9 cm, 0.10 m/s, 21.8 s |
| fast | ok 3.4/1.8 cm, 0.55 m/s, 6.9 s | ok 3.5/2.2 cm, 0.54 m/s, 7.0 s | ok 9.7/5.5 cm, 0.45 m/s, 8.6 s | ok 1.5/1.0 cm, 0.54 m/s, 7.3 s | ok 1.6/1.0 cm, 0.40 m/s, 9.7 s |

All tracks, per model and safety level (105 runs, every one finished correctly):

| model | safety | finished | worst max err (cm) | mean rms err (cm) | mean speed (m/s) | total time (s) |
|---|---|---|---|---|---|---|
| hybrid | 20 | 7/7 | 9.4 | 1.66 | 0.256 | 73.2 |
| hybrid | 50 | 7/7 | 9.2 | 1.64 | 0.216 | 89.1 |
| hybrid | 80 | 7/7 | 9.3 | 1.64 | 0.144 | 138.0 |
| predictive | 20 | 7/7 | 13.9 | 2.54 | 0.250 | 74.6 |
| predictive | 50 | 7/7 | 13.9 | 2.59 | 0.205 | 94.2 |
| predictive | 80 | 7/7 | 13.7 | 2.63 | 0.142 | 137.5 |
| stanley | 20 | 7/7 | 8.5 | 2.71 | 0.224 | 83.9 |
| stanley | 50 | 7/7 | 9.7 | 2.53 | 0.177 | 111.1 |
| stanley | 80 | 7/7 | 9.3 | 2.04 | 0.127 | 143.8 |
| pursuit | 20 | 7/7 | 9.6 | 1.61 | 0.248 | 75.9 |
| pursuit | 50 | 7/7 | 9.7 | 1.67 | 0.213 | 89.6 |
| pursuit | 80 | 7/7 | 8.9 | 1.69 | 0.142 | 138.4 |
| cautious | 20 | 7/7 | 8.6 | 1.53 | 0.141 | 143.8 |
| cautious | 50 | 7/7 | 8.6 | 1.53 | 0.141 | 143.8 |
| cautious | 80 | 7/7 | 8.6 | 1.53 | 0.141 | 143.8 |

Reading it: **hybrid** is the default because it has the smallest worst-case error and the shortest total time; it is the most precise in S-bends, glare and next to a distractor line, and as good as pursuit in the sharp corners (where it hands over to pursuit; the slow cautious model is a little closer there). **pursuit** is a close second and stays the most precise at high speed (*fast*); **stanley** is the most precise on straights with holes but weaves at high speed; the standalone **predictive** cuts sharp corners the most; **cautious** is ~40 % slower and never fails. The safety knob lowers the speed of every model monotonically (cautious always runs at 80 % or more); in the simulator the errors change little with it, the real gain is on the real floor (stricter acceptance of detections, shorter driving on memory). Cost per 20 ms tick on the dev PC: hybrid 2.4 ms mean / 4.4 ms on re-plan ticks, predictive 2.1 / 4.0, pursuit 0.9, stanley and cautious 0.7 (Pi 4: about 3x).

Settings are saved automatically to `pi/car_config.json` (not committed: it is specific to your car).

### Perception on the real floor (round 4, after the first runs of the car)

The first real runs (silver wrinkled duct tape, camera 9 cm above a glossy floor, 55-65 % power) showed three things:
the tape detector found the tape but threw it away ("a 12-19 cm band is not the 5 cm tape": the calibration was wrong
by 2-3x), the simple detector followed window reflections and a white wall, and the picture was smeared by motion blur.
What the perception does about it (`pi/car/tape_detector.py`, `floor_model.py`, `ground_motion.py`, `perception.py`):

* **Width is evidence, not a veto.** While the calibration wizard has not run, a strong band is followed whatever its
  metric width; `evidence.width_ok` / `width_m` report the disagreement (and `vanish_px`, where the borders of a
  straight tape meet = a point of the horizon), so the calibration can correct itself. Once calibrated, the check is
  strict again.
* **Reflections and walls are rejected by shape, not width**: is the band really brighter than what surrounds it
  (`step`), does it have a flat top like an object or is it a soft bump (`flat`), is it burnt out without a crisp
  border, does it live on the wall/floor edge. Motion blur softens the tape too: only a band that continues the tape
  of the last frames gets the benefit of the doubt, in proportion to the measured blur.
* **Where the floor ends** (`TrackResult.floor_limit_v`) is estimated every frame from the camera angle AND the picture
  (a long straight edge across most of the width whose top differs from the floor in front of the car; clutter above a
  calm floor), remembered relative to the head angle. Above it nothing can be the line - in the simple detector too.
  The camera angle alone is never trusted: if the picture looks like floor right to the top, nothing is cut.
* **"A line that starts at the top"** (not reaching the car's end of the picture, not the line being followed) is only
  a hypothesis: it goes to `TrackResult.alternatives` (up to 3 other plausible lines, car frame) with the reason.
* **Does it move like the floor?** (`evidence.ground_motion`, 1 = yes, 0 = it stayed put while the car moved = a
  reflection, None = cannot tell.) Needs the measured speed (visual odometry) to change the decision.
* **Blur** (`TrackResult.blur`, 0..1) and the Camera setting *Exposure against motion blur* (normal / short / sport,
  default normal: not yet tried on the car).

Measured on the six recorded runs with the car's own (wrong) settings, against the hand labels
(`python tools/replay.py --all --detector tape`): tape found in 97 % of the frames where it is clearly visible (was
55 %), precision 0.97 (the rest: path beside the tape on a few heavily blurred frames), no line on a reflection,
window or wall (15 with the width check simply switched off), centre error 11 px (was 16-18), 20-25 ms per frame on
the dev PC.

### Speed of the perception, and how to measure it on the Pi (round 5b, [P3])

At 0.3 m/s every 100 ms of vision is 3 cm driven without a new look at the line. The vision step took ~47 ms on the
dev PC in the simulator (tape detector 41 ms); the Pi 4 is about 3x slower: ~6 frames a second. **Measure it on the
car** (the Pi, console stopped or not):

```bash
cd pi && python tools/bench_cpu.py            # ~1-2 min; --quick for 2 videos + 8 s of simulator
```

It replays the recorded real videos through everything the vision thread does (capture copy, visual odometry,
floor limit, each tape detector stage, ground motion, obstacles, the console's overlay + JPEG) and drives the
simulator to time the 50 Hz control tick stage by stage, and prints mean / 95th percentile per stage and ONE line
starting with `BENCH`: paste it back. Every frame also carries its stage timings in `TrackResult.debug["ms"]`.

What changed (`car/tape_detector.py`, `perception.py`, `floor_model.py`, `ground_motion.py`, `obstacles.py`):
only the floor rows are processed; the same numbers computed with far fewer operations (floor level from block
histograms, thickness profiles with partial sorts, the row-by-row trace on run lists, the tracing walk on a grid,
projections with the camera rotation computed once per frame); and with **Fast perception** (Param `vision_fast`,
on; off = the full path) only the blobs near a line followed without doubt are analysed, with a full search at
least every 3rd frame and as soon as anything is doubtful (a rival, a hole, an end in view, a turn). Dev PC (CPU
time, `--cpu-clock`): simulator vision step 47 -> 30 ms (detector 41 -> 26 ms), real videos 31 -> 20 ms (~1.55x, not
the 2.5x aimed at: what is left is spread over the per-blob analysis of the big tape blob, the tracing walk and the
resize); replay recall / precision unchanged (0.993 / 0.994).
The 50 Hz tick is 3-4 ms mean, 6-7 ms at p95 on the dev PC: 90 % of it is the following model's optimisation
(`pilots.py`), see the round report.

Robustness: **reflection-proof floor level** (Param `tape_floor_jump`; 0 = off, the default for now; try 35): the
floor brightness is estimated in blocks; a block much brighter than a neighbouring block is covered by a reflection
and takes the neighbour's level, so a tape running between two window reflections stays "brighter than the floor"
(before, it was lost there; on the real recordings the centre error goes from 1.9 to 1.6 cm). Off by default because
with the round-5b driving the simulator's holes track then turns off the line. **Camera speed** (Param
`vodo_floor_patch`, off for the same reason): the visual odometry read ~0 m/s at 0.3 m/s in the simulator (a 6 x 9 cm
patch that moves by a third between two frames, matched on the unmoving edges of a curved tape or a reflection); on,
it uses a bigger patch and fades out the tape and the reflections (median error 7-13 mm/s). The **camera obstacle detector** now sees a box cut by the top of the picture (the steep Auto view sees
~45 cm of floor): its height is then only a lower bound, and an upright face is told from a flat patch by its sides,
which point at the vertical vanishing point; a box filling the whole width is the upright obstacle seen a moment
before at that distance.
### Obstacle on the line: go around it; Join a line (round 6, [M])

Two manoeuvres on top of the autopilot (`pi/car/maneuvers.py`, `pi/car/arrows.py`). Both are **off until asked for**:
the line following itself is unchanged, and the default at an obstacle is still to wait.

**Obstacle on the line** (Drive card > *Obstacle on the line* > **Go around**, Param `obstacle_action` = `bypass`;
test presets group *Obstacles*). When the autopilot has stopped in front of something standing ON the tape:

1. **check**: the head looks level at it; 3 separate observations (distance sensor echo or camera, 0.25 s apart,
   `bypass_confirm_n`) -> message + horn *"Obstacle on the line, NN cm ahead (checked 3 times)"*. Five misses in a
   row = false alarm, it drives on;
2. **arrow**: the head looks at the obstacle low / middle / high (about 3 s) and searches a LEFT / RIGHT block arrow
   (dark on light or light on dark; a square, a bar, a triangle, a cross, text are rejected; at least 2 frames must
   agree and outvote the other side 2 to 1). Arrow -> that side. No arrow -> `bypass_default_side` (**right**);
3. **room**: the way out is planned for the whole body (the rear is dragged behind the front like a trailer). If
   the car stands too close it **backs up** first (truck beep, at most `bypass_reverse_max_cm` = 20 cm). If even
   that is not enough it says *"Not enough room to go around"* and waits: no blind attempt;
4. **swing out and pass** at `maneuver_speed_mps` (0.15 m/s) on a lane `bypass_margin_cm` (10 cm) beside the
   obstacle. The head looks where the car goes, then towards the tape's side, and straight ahead again every 2 s:
   something new within 17 cm (sensor or camera) stops the car, 4 s of that ends the manoeuvre;
5. **find the tape again** beyond the obstacle (`bypass_depth_cm` = 25 cm assumed deep, rear of the car past it):
   the car comes back at a shallow angle towards where the tape was, the camera picks the tape up (it sees a 3 cm
   tape from about 40 cm), and
6. **merge**: ONE curve onto the tape, no back-and-forth: the steered front wheel is aimed at a point of the tape
   18-30 cm ahead, so the front axle closes in without crossing it. The following model takes over only when the
   camera itself sees a usable tape under the car (within 5 cm, 12 deg) that is the tape the car came for.

**Tape or reflection?** On the glossy floor a window reflection can look like a line. While the car closes in, tape
comes nearer exactly as fast as the car moves; a reflection keeps its place in the picture. A "tape" that fails this
is dropped (*"That was a reflection..."*) and never chosen again. If the tape is lost on the way the car stops and
looks around again; after an obstacle it never turns blindly: it stops with an alert.

**Join a line** (button *Join a line*, key `J`, message `{"t": "join_line"}`): the car is NOT on a tape. It looks
ahead, left and right with the head (5 positions, about 4 s), drives to the tape it finds and merges onto it as
above. Nothing in sight: it turns 120 deg on the spot-ish and looks again (one tight round, then one wider), then
gives up with a message. It works well when the tape is within about 40 cm (what the camera sees); further away it
depends on the rounds passing near the tape. `J` again or `P` stops it.

For later feedback algorithms: `core.maneuvers.listeners` (append a callable: it receives every phase change and
decision as a dict: `obstacle_confirmed`, `side_decided`, `swing_planned`, `line_locked`, `line_verified`,
`phantom_dropped`, `line_lost`, `finished`...), `core.maneuvers.snapshot()` (also `state["maneuver"]` in the console
message and every telemetry row of the recorded run) and `core.maneuvers.history`. The side decision is one method
(`_decide_side`): a cone colour or a spoken order can replace the arrow there.

Found on the way (fixed, they also help the plain *wait* mode):
* the head-raise check of an obstacle pointed the sensor 15 deg UP once the camera is calibrated (servo centre):
  a 15 cm box 38 cm away was "not there". It now looks level;
* an obstacle confirmed by the sensor is remembered while the car stands there (re-checked every 3 s): before, with
  the steep Auto view, the car said *"End of the line"* in front of the box;
* dead reckoning: the pilots' odometry moves the car's reference point along the heading (true for the rear axle,
  13 cm wrong for the front axle on a 50 deg swing) and takes its speed from the camera, which reads "standing
  still" in a tight turn (169 deg counted as 120). The manoeuvres use their own odometry (`AxleOdometry`, from the
  commands). The pilots' odometry was NOT changed (it is tuned with the following models).

Limits (simulator results, nothing of this has run on the real car yet):
* straight tape, calibrated camera, box 12-35 cm wide, glossy and matte floor, with and without arrow: 30 of 30
  runs passed and merged within 1-2 cm, closest approach 3-13 cm (median 6) for 10 cm asked: the rear cuts in.
  Use *Go around, wider berth* if it is too close;
* **uncalibrated camera: the car touched the box** (its distances are up to 1.5 x off). *Go around* therefore
  refuses to start until the camera is calibrated and waits instead (it says so);
* *Join a line*: 18 of 18 starts within 40 cm of the tape (any heading, glossy and matte) ended on the tape within
  2.3 cm; from 50-80 cm away 3 of 6; on a tape that bends where the car meets it, not reliable yet;
* an obstacle **in a bend** is seen late (the car may already touch it) and the tape beyond it is not where the
  straight guess puts it: not reliable yet;
* the real turning circle, the wheel-speed calibration (`car_speed_mps`, `axle_yaw_share`) and your arrow signs
  are unknown to us: the dead-reckoned swing is only as good as those two Params;
* the obstacle detector knows cardboard (or the colour learned with `tools/obstacle_colour.py`); other things are
  only seen by the distance sensor (then the width is `bypass_obstacle_width_cm`).

Simulator: preset group *Simulator: obstacles* (box without / with LEFT / RIGHT arrow, car beside the tape, car
turned away) or the Params `sim_obstacle_cm`, `sim_obstacle_arrow`, `sim_start_side_cm`, `sim_start_yaw_deg`.
Tests: `pi/tests/test_maneuvers.py`.

## Recorded runs (sessions)

Each time the autopilot engages, the car records the run in `pi/recordings/sessions/<date-time>_<model>_s<safety>/`
until the autopilot stops (by you, end of the line, line lost, emergency stop or lost connection):

| File | What |
|---|---|
| `meta.json` | start time, every setting and those that differ from the defaults, the camera calibration state, model, safety, software versions (git commit), `state` recording / finished / unfinished |
| `telemetry.jsonl` | ~20 lines per second: state, speed, steering, wheels, the plan (target, speed, what limits it, delay), the detection (found, confidence, offset, angle, line length, holes, clutter, glare, camera angles), camera head, obstacle, odometry and gaze when present, control-loop timing (`loop`: longest gap between ticks, longest tick) |
| `detector.jsonl` | one line per camera frame: the candidate lines with their scores and key features, the chosen line (pixels and floor path), alternatives / evidence / floor limit / blur when the detector gives them, camera pose, exposure / gain / light level, vision time (*Record what the detector saw*, on by default) |
| `system.jsonl` | every 2 s: CPU temperature, throttling / under-voltage, load, memory, recorder queues and drops |
| `events.jsonl` | engaged, state changes (follow, search ...), obstacles, line lost, marks (`N` key or *Mark moment*), Pi throttling, end |
| `raw.avi`, `overlay.avi` | the camera, and the Tracking view with a HUD (time, state, model, speed, steering, speed limit), 10 fps (MPEG-4 in AVI: still readable after a crash; runs before 18 Nov: `.mp4`) |
| `summary.json` | duration, how it ended, mean / max speed, mean / max offset, time searching, steering reversals, frames dropped, Pi health (max CPU temperature, throttling, longest loop gap, slowest vision frame) |

A run cut by a crash, a kill or a power cut keeps what was recorded until then (files are flushed several times a
second and synced every 2 s); the next start of the car marks it *unfinished* and rebuilds its summary.

The recording never slows the driving: the control loop and the vision only hand frames to a background writer, and
frames are dropped (and counted) when the SD card is too slow. Videos stop when less than 300 MB are free, and only
the newest 20 runs are kept (Tuning, Sessions). In the **Sessions** card: download one run or the last five as a zip,
delete runs, switch the recording off. To analyse, on a PC:

```bash
python pi/tools/session_report.py sessions-20261120-101500.zip      # -> sessions-..._report/index.html
```

The report has plots against time (speed and planned speed, steering, line offset, confidence / clutter / glare, state),
pictures of the key moments (start, each time the line was lost, obstacles, marks, end), the events, and the settings
that differ from the defaults. With several runs, `index.html` compares them (model, safety, speed, offset).
Runs recorded since 18 Nov also show what the detector saw (candidates, scores, margin, alternatives, evidence, blur,
exposure), the Pi's health and loop timing, the calibration state, and how to replay the run.

To re-run a recorded run through the CURRENT detector (and see what a model would have commanded), see
`pi/tools/replay.py` (below, in pi/tools/README.md): same frames, same settings, same head pose, measured against the
hand labels of the real test data (`pi/tests/data/real/`).

### Test presets and test plans (round 5)

The **Test presets** card (under Drive) has one button per ready-made set of settings, in groups: *Tape detection*
(default, looser, stricter / anti-reflection, short and sport exposure, no trained model, no floor-motion check, simple
fallback), *Autopilot model* (the five models at the same safe 0.30 m/s), *Speed* (guide 0.25 / 0.30 / 0.35, normal 30 % /
42 %, race), *Start from rest* (kick, stronger, softer, shimmy, off), *Steering* (calmer, sharper, corner pivot or
creep, no torque vectoring), *Camera* (auto view off, gaze, look closer / further / 70 cm, old flat view), *Recovery* (reverse off, arc off,
look only, old behaviour). Hover a button for what it tests and what to watch. One preset per group is active;
groups stack (e.g. *Guide 0.25* + *Looser*). The card lists every setting changed (your value -> preset) and
**Back to my settings** puts your own values back exactly. Presets wait until the autopilot is off; each recorded run
is tagged with them (`..._p-tape-loose.g025`, `meta.json["preset"]`), the Sessions list shows them and
`session_report.py`'s index compares runs **by test preset** (runs, how they ended, mean speed, max / mean offset,
time following / searching / without a line).

**Test plan**: press *Test plan...*, tap the presets in the order to compare (any groups, each 1-3 times), *Start*.
The console applies the first one; start the autopilot; when the run ends (any reason) the next preset is applied
and the checklist shows the result. A run you stop within 3 s is not counted. At the end your settings come back.
**Save current settings** stores your own tuning as a preset (*My presets*, `pi/presets/user.json`; calibration and
wiring are never part of a preset). Preset files: `pi/presets/*.json` (format in `car/presets.py`); invalid entries
are skipped and listed in the card. Browser check: `node pi/tools/ui_check_presets.js`.

## Test protocol v3 (what to do and send back, round 5)

Every autopilot run is recorded automatically (Sessions card). Try everything first without the car if you like:
`python pi/server.py --sim` (add `--track` to pick a track; the *Simulator* preset group switches tracks and floors).

1. **Update the car** and restart the console. Send us the server log line
   `camera: <model> ... -> horizontal field of view NN deg`.
2. **CPU speed on the Pi** (car still): `cd pi && python tools/bench_cpu.py` (1-2 minutes) and send the line starting with
   `BENCH`. It tells us the real frame rate; the autopilot now caps its speed from the measured frame rate.
3. **Measure with a ruler**: tape width (3 cm) and floor -> centre of the lens in the line view (8 cm).
4. **Check my setup** (vision card); fix what it lists. Then **Calibrate camera > Smart calibration** on a straight
   tape (60 cm or more), pre-check green, Start (~25 s, the head moves by itself), compare the rings, **Accept** or
   **Reject**. Whatever happens, **Download calibration log** and send the zip. The servo delay is now measured with
   6 steps spread over the frame clock (expected ~0.15 s, not 0.08 s); note the value shown.
5. **Start the autopilot from anywhere**: with the head looking elsewhere, press Autopilot. The head now goes to the
   Line view by itself and the car starts as soon as the line is steady (within 4 s, else it says why). Tell us if
   it ever starts on something that is not the tape.
6. **Test plans** (Test presets card > *Test plan...*), at least 2 runs per preset, from the same start point:
   * *Speed*: **Guide 0.30 m/s** is the reference for everything below;
   * *Autopilot model*: Hybrid, Pure pursuit, Predictive, Stanley, Cautious;
   * *Tape detection*: Default, Stricter (anti-reflection), Short exposure, Simple detector;
   * *Steering*: Default, Corners: stop and pivot, No torque vectoring (on a sharp 90 deg corner);
   * *Camera*: Default, Look 70 cm ahead, Gaze on;
   * then *Speed* Normal 30 % / 42 % and Race on a free track (nobody near the car).
   One run where you take the line away (lift the car / cover the camera) to see the recovery (reverse at most 8 cm).
7. **Obstacle on the line** (preset group *Obstacles*, guide speed, a cardboard box about 20 cm wide ON the tape,
   60 cm of free floor on both sides, nobody near): *Wait (default)* first, then *Go around (arrow, else right)*
   without a sign, with an arrow sheet pointing left, then right (print a black block arrow about 10 cm long on
   white paper; send us a photo of it on the box). Tell us the side it took, how close it passed, and where it
   met the tape again. Then **Join a line**: car 20-30 cm beside the tape, press `J`.
8. In each run press `N` when something goes wrong (marks the moment).
9. Sessions card > **Download last 5** (repeat until all are saved) and send us the zips, with the calibration log
   and the `BENCH` and `camera:` lines.

## Controls

| Action | Keyboard | PS4 |
|---|---|---|
| Throttle / reverse | `W` / `S` | R2 / L2 (analog) |
| Steer | `A` / `D` | Left stick |
| **Nitro** (hold) | `Shift` | R1 |
| **Emergency stop** | `Space` | Circle |
| Re-arm | `R` | Options |
| Autopilot on/off | `P` | Triangle |
| Join a line (look for the tape, drive onto it) | `J` | |
| Camera pan / tilt | Arrow keys | Right stick |
| Camera centre / line view | `C` / `L` | R3 / Share |
| Speed − / + (current mode) | `[` / `]` | D-pad down / up |
| **Differential steering** (hold); in kart mode this is the **drift** | `X` | ✕ Cross |
| Horn / stop music | `H` / `M` | L1 / Square |
| Mark this moment in the recorded run | `N` | |
| Switch vision view | `1` `2` `3` `4`, `F` fullscreen | D-pad left / right |

## Repository layout

```
pi/
  server.py            FastAPI app: WebSocket control, MJPEG streams, static UI
  car/
    perception.py      picks the detector, renders the live views, camera-angle calibration
    line_detector.py   Aymen's metric detector (bird's-eye + top-hat)
    geometry.py        camera model: pixel <-> floor position in metres
    tracker.py         simple threshold tracker (fallback)
    tape_detector.py   Aymen's tape detector: candidates, scores, tracing along the tape, holes
    tape_model.py      what the tape detector learns: trained classifier + colour memory
    obstacles.py       camera obstacle detector (boxes / learned colour), size in cm
    ranging.py         ultrasonic sensor thread, sensor coverage, sensor + camera fusion
    controller.py      PathFollower (pure pursuit + speed plan) and the simple PID
    linemap.py         shared map of the line: odometry, fusion of detections, outliers, memory, prediction
    pilots.py          the following models (hybrid, predictive, stanley, pursuit, cautious) + ModelBank
    safety.py          the safety / speed knob: auto_safety -> effective autopilot parameters
    core.py            vision thread, 50 Hz control loop, safety rules, UI messages
    hardware.py        I2C shield (motors, servos, buzzer, LED)
    camera.py          Picamera2 / OpenCV frame source
    sound.py lights.py buzzer songs, effects and mixer; RGB LED patterns
    kart.py            kart mode: countdown, drift sparks, boost, themed lights
    config.py          all tunables, persisted as JSON
    session_log.py     records every autopilot run (video, telemetry, events, summary) in the background
  web/                 the console (plain HTML / CSS / JS, no build step)
  tools/               run on a PC: label + train the tape detector, learn the obstacle colour, session reports (see tools/README.md)
  models/              trained models copied to the Pi (tape_model.json, obstacle_colour.npz); optional
  recordings/          camera recordings made with the Rec button; sessions/ = the recorded autopilot runs
  tests/               pytest: tracker, closed-loop steering, holes, corners, obstacles, learning, sound
scripts/               Pi setup, run, HTTPS certificate, optional systemd unit
docs/                  extra documentation
Server/ Client/ ...    original Freenove kit code, unchanged
```

## Development on a PC

```bash
pip install fastapi uvicorn websockets opencv-python-headless numpy pytest
cd pi
python -m pytest tests            # ~80 tests, ~90 s
python server.py --dev            # fake shield + synthetic camera, UI at http://localhost:8000
```

`--dev` exists only so the interface can be worked on without the car.

**Simulated car** (round 5): `python server.py --sim [--track corner]` runs the WHOLE car software (control loop,
vision, start assist, models, tracking, gaze, obstacles, session recording, calibration) on a simulated car
(`pi/car/simcar.py`): motors with static friction (nothing below ~30 % from rest without the kick), the steering
servo, the pan / tilt head, and a camera 8 cm above a glossy grey-green floor with a 3 cm silver tape, window and
ceiling reflections, motion blur and a 50 ms camera delay. Every button works in the browser; choose the track in
Tuning > Simulator (or the "sim" test presets): straight, s_curve, corner (30 cm radius), zigzag90, zigzag120,
holes, loop; put a box on the line with *Simulated obstacle ahead*. Settings go to `pi/car_config_sim.json`, so the
car's own file is not touched. `tests/test_end_to_end.py` drives the same simulation faster than real time
(`simcar.SimStepper`).

**Driving on the simulated car** (round 5b, [T2]): `python pi/tools/bench_models.py --e2e` prints the end-to-end matrix
(every track x calibrated / fresh set-up x guide / normal / race x gaze off / on; `tests/test_end_to_end_driving.py`,
`--runslow`). What it changed: the Auto view looks at least **70 cm** ahead (45 cm lost the 30 cm bend, a 16 cm hole and
a box: with the 8 cm camera the blind zone only grows from 6.5 to 7.6 cm); the sharp-corner manoeuvre starts only where
driving the corner at full lock would leave the line by more than 3 cm (not on S-bends or the loop), on a corner seen
in 3 frames with the car on its first leg, and its plan is kept in the odometry frame (corner point, legs): it is
driven to and turned by dead reckoning, a 120 deg corner with one small reverse (beep first, at most
`recover_reverse_cm`, never more than 10 cm), then along the planned exit until the camera has the line again; the
head looks along the route seen (never along the prediction) and in steps, not continuously; an end of the line seen
with the head turned or at the side of the picture is not believed, and before stopping at an end the car looks left
and right once; frames taken while the head turned are left out of the line memory (`cam_servo_lag_s` default
0.13 s = servo + camera delay); a rolling car is not believed to stand still when the camera's speed says 0 (still
window reflections); guide mode cruises at 0.30 m/s.

**Lag-aware head, speed from what the camera sees** (round 5b, [T3]). Between a head command and the picture there
are ~0.15 s (servo + camera delay). (1) Every head move of the tracking is commanded *ahead of time* (the car's own
turn during that delay is subtracted) and *between frames*: it starts just after the instant the last frame "saw"
and is either small enough to end before the next frame looks, or one saccade, at least 0.25 s apart; the frames are
taken with a still head whose angle is known (Param *Head moves timed between frames*). While turning in a corner
the head never looks to the other side: the car's own rotation sweeps the camera into the exit; the turn ends on the
exit as the camera sees it (not on the heading the dead reckoning accumulated while pivoting, 4 deg off after 50 deg).
Engaging the autopilot ends the 4 s pause a camera preset gives the gaze, whose own aim (*Autopilot moves the
camera*) now also moves the head in ~6 deg steps instead of continuously. A 90 deg zigzag at 0.15 s lag is now driven as at 0.08 s:
the "lag" degradation was a bug in the line memory (a repeated end point dropped the remembered corner).
(2) In every mode, race included, the car never drives faster than it can stop within the line the camera CONFIRMS
ahead (seen in two frames, still in the picture), with the measured frame rate and delay (Param *Speed from what the
camera sees*): a bend leaving the picture, a short detection or a slow Pi (6 fps) slow it down. (3) A sharp-corner
manoeuvre needs the corner seen in two detections (a single bad frame kept by the memory made "corners" in S-bends),
and with a guessed camera geometry (fresh set-up) in the current detection itself.
(4) The driving model re-plans on new frames only (it used ~90 % of the control tick every other tick).
The test suite includes a small closed-loop
check (tracker + controller driving a differential-drive car with camera latency); it catches wrong signs and gross overshoot,
but real gains must still be tuned on the car.

## Kart mode

Tick **KART MODE** in the *Lights & sound* card. Everything is original music and sound effects in the style of arcade kart racers (the tunes of the commercial games are protected, so they are not copied).

| Moment | Sound | LED |
|---|---|---|
| Switch on | start-up jingle, then **3 - 2 - 1 - GO!** (big numbers on the camera view) | rainbow flash, then red, yellow, green |
| Driving | *Kart Circuit* loops; it plays up to 40 % faster and about a semitone higher as the car speeds up; gear-shift blips at 33 / 66 / 92 % speed | rainbow that cycles faster with speed |
| Nitro | turbo jingle | fast rainbow with white flashes ("star") |
| Drift (hold `X`, moving) | tyre screech; **blue sparks** after 0.7 s, **orange sparks** after 1.6 s; release a charged drift for a **boost** fanfare | red/yellow flicker, then blue, then orange; boost flash |
| Autopilot on / line lost / end of line | item-box roulette / spin-out / finish fanfare and *Victory Lap* | steady / red-yellow flash / chequered flag |
| Horn | "pa-pa-pa-paaa" | |

The buzzer plays one note at a time, so an effect briefly takes over from the music, which then carries on from the same note.
Kart mode ends when you untick it, on the **emergency stop** (`Space`), or if the connection to the console is lost; then the normal sounds and LED status come back.
The new tunes (*Kart Circuit*, *Boost Lane*, *Victory Lap*) are also in the music list; picking a song in kart mode loops it and makes it follow the speed.

## Safety

Test at low speed in a clear area, wheels off the ground for the first run. The emergency stop is software: keep the
power switch within reach. Nitro removes the autopilot speed limit; the car can leave the line at full speed.

## Roadmap

- [x] Phase 1-4: console, line-following autopilot, camera control, PS4 support, sound and lights
- [x] Ultrasonic + camera obstacle detection: slow down, wait, drive on
- [ ] Avoid-and-return-to-line around an obstacle
- [ ] Rear camera: follow the user (to be redone)
- [ ] Colour cone detection for the slalom challenge
- [x] Run logging (recorded autopilot sessions + PC report), mobile layout
- [ ] Auto-calibration of the threshold

## Use of AI tools

Claude Code (Anthropic) was used to design and write the console, the line tracker and the tests. Output was reviewed,
run against the unit tests, and exercised in a browser; behaviour on the physical car has to be verified and tuned by the team.

## Credits and licence

The line detector and the camera geometry (`pi/car/line_detector.py`, `pi/car/geometry.py`) were written by **Aymen KHECHINE**
(pillar 1, perception) and integrated here. The November 2026 tape detector and its preprocessing (`pi/car/tape_detector.py`, `pi/car/preprocess.py`) are also his,
as are the later additions: tracing along the tape and jumping holes, the trainable tape classifier and colour memory
(`pi/car/tape_model.py`, `pi/tools/`), the camera obstacle detector and the sensor fusion (`pi/car/obstacles.py`, `pi/car/ranging.py`),
and the speed plan / corner handling in `PathFollower`. His package also contains arrow, person and parallax modules that are not used yet.

Hardware layer and register map derived from Freenove's kit (CC BY-NC-SA 3.0). This project is shared under the same licence:
see [NOTICE.md](../NOTICE.md). The original Freenove README is in [docs/Freenove_Readme.md](Freenove_Readme.md).
