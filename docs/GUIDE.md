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
| **Learns the tape** | A classifier trained on your own floor (record with **Rec**, label, train: `pi/tools/`), and a colour memory of the tape learned while driving (**Learn tape** re-learns it). |
| **Camera orientation** | Pan/tilt servos from a 2-D pad, sliders, arrow keys or the right stick. Saves a "line view" preset. |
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
5. **Line view**: tilt the camera down until it sees the floor in front of the car (about 15-70 cm ahead, no horizon), then press *Save as Line view*.
6. **Camera geometry** (Tuning, Geometry), needed because the detector measures in centimetres. Press **Calibrate angle** in the vision card: a window shows a side-view diagram of what to measure and a **live camera** with two **orange lines** at D1 and D2 (they move as you type the distances; the "Show D1 / D2 on the camera" box, or the **D1 · D2** button above the camera view, switches them on and off). Measure the *lens height* H with a ruler, lay two strips of tape across the floor at D1 (about 30 cm) and D2 (about 60 cm) from the point on the floor right under the lens, press **Start**, and click the middle of strip 1 then strip 2 in the camera view. The car solves its tilt and field of view from them. The orange lines are where the car *thinks* D1 and D2 are: before the calibration they can be off (a line outside the picture is reported with an arrow); afterwards they sit on the tape strips, and so do the blue 25 / 50 / 75 / 100 cm lines on the real distances. Redo it whenever the camera tilt moves: a red "camera moved" chip warns you.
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
| Metric values look wrong (distances, angles) | Redo **Calibrate angle**, check *Lens height* and *Field of view* |

With the *simple* detector the old PID gains (Kp, Kd, Kh...) apply instead.

Settings are saved automatically to `pi/car_config.json` (not committed: it is specific to your car).
## Controls

| Action | Keyboard | PS4 |
|---|---|---|
| Throttle / reverse | `W` / `S` | R2 / L2 (analog) |
| Steer | `A` / `D` | Left stick |
| **Nitro** (hold) | `Shift` | R1 |
| **Emergency stop** | `Space` | Circle |
| Re-arm | `R` | Options |
| Autopilot on/off | `P` | Triangle |
| Camera pan / tilt | Arrow keys | Right stick |
| Camera centre / line view | `C` / `L` | R3 / Share |
| Speed − / + (current mode) | `[` / `]` | D-pad down / up |
| **Differential steering** (hold); in kart mode this is the **drift** | `X` | ✕ Cross |
| Horn / stop music | `H` / `M` | L1 / Square |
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
    core.py            vision thread, 50 Hz control loop, safety rules, UI messages
    hardware.py        I2C shield (motors, servos, buzzer, LED)
    camera.py          Picamera2 / OpenCV frame source
    sound.py lights.py buzzer songs, effects and mixer; RGB LED patterns
    kart.py            kart mode: countdown, drift sparks, boost, themed lights
    config.py          all tunables, persisted as JSON
  web/                 the console (plain HTML / CSS / JS, no build step)
  tools/               run on a PC: label + train the tape detector, learn the obstacle colour (see tools/README.md)
  models/              trained models copied to the Pi (tape_model.json, obstacle_colour.npz); optional
  recordings/          camera recordings made with the Rec button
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

`--dev` exists only so the interface can be worked on without the car. The test suite includes a small closed-loop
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
- [ ] Run logging, auto-calibration of the threshold, mobile layout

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
