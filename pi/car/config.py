"""Tunable settings, persisted to car_config.json and editable live from the UI."""
import json
import os
import threading
from dataclasses import dataclass


@dataclass(frozen=True)
class Param:
    key: str
    default: object
    group: str
    label: str
    lo: float = 0
    hi: float = 1
    step: float = 0.01
    kind: str = "float"  # float | int | bool | choice
    choices: tuple = ()
    hint: str = ""


# Order here is the order shown in the UI.
PARAMS = [
    # --- speed -----------------------------------------------------------
    Param("manual_speed", 60, "Speed", "Manual top speed (%)", 10, 100, 1, "int"),
    Param("auto_speed", 35, "Speed", "Autopilot cruise (%)", 10, 100, 1, "int"),
    Param("min_drive", 18, "Speed", "Min. motor power (%)", 0, 50, 1, "int",
          hint="Lowest power that keeps the car ROLLING once it moves: any non-zero command is lifted to it. Starting from standstill needs more (static friction): that is the start kick below, not this. The drive calibration (visual odometry) shows the real value."),
    Param("accel", 400, "Speed", "Acceleration (%/s)", 50, 2000, 10, "int"),
    # === [A] start-up assist (static friction) & visual odometry: new Params go below this line ===
    Param("start_mode", "kick", "Speed", "Start-up assist", kind="choice", choices=("kick", "shimmy", "off"),
          hint="A standing car needs more power to start than to keep rolling. kick = a short burst of power when a wheel starts from standstill. shimmy = the same burst while the steering wiggles (servo) or the wheels alternate (differential): less lurch forward. off = no help."),
    Param("start_kick_pct", 45, "Speed", "Start kick power (%)", 0, 100, 1, "int",
          hint="Power of the burst that unsticks the car. Raise it if the car still does not start; lower it if it jumps forward. Commands above it are not changed."),
    Param("start_kick_ms", 200, "Speed", "Start kick duration (ms)", 0, 600, 10, "int",
          hint="How long the burst lasts, before the power glides down to the command (about 0.1 s more)."),
    Param("start_shimmy_deg", 12, "Speed", "Shimmy steering wiggle (deg)", 0, 25, 1, "int",
          hint="Shimmy mode with the steering servo: how far the front wheels wiggle left and right during the burst."),
    Param("stall_s", 0.35, "Speed", "Stuck detection (s)", 0.1, 2.0, 0.05,
          hint="Needs the camera speed measurement: when the wheels are powered but the floor has not moved for this long, the car is kicked again, a little harder."),
    Param("stall_retries", 3, "Speed", "Stuck: kicks before giving up", 0, 10, 1, "int",
          hint="After this many extra kicks without moving, a warning is shown (battery low, or minimum power too low)."),
    Param("vodo_enabled", True, "Speed", "Measure the speed with the camera", kind="bool",
          hint="Visual odometry: the floor sliding under the camera gives the real speed (no wheel sensors on this car). Used to detect a stuck car and to calibrate 'Car speed at 100%'. About 1-2 ms per frame on the Pi."),
    # === [A] end ===
    Param("turn_slowdown", 0.5, "Speed", "Slow down in turns (simple mode)", 0, 1, 0.05),
    Param("min_speed_ratio", 0.45, "Speed", "Min. speed in turns (simple mode)", 0.1, 1, 0.05),
    Param("diff_assist", 0.0, "Speed", "Wheel assist (servo mode only)", 0, 0.6, 0.05,
          hint="Servo mode: slows the inner wheel in turns. 0 = both wheels equal."),
    Param("balance", 0.0, "Speed", "Straight-line balance (+ = more right wheel)", -0.3, 0.3, 0.01,
          hint="Motors are never identical. If the car drifts right on a straight line, move this to the right (+), and the other way round."),
    Param("motor_reversed", False, "Speed", "Reverse motor direction", kind="bool"),
    # --- steering --------------------------------------------------------
    Param("steer_mode", "servo", "Steering", "Steering method", kind="choice",
          choices=("servo", "differential"),
          hint="servo = the steering servo turns the front wheels (this car). differential = steer with wheel speeds, no servo."),
    Param("turn_ratio", 0.9, "Steering", "Turn strength (differential mode)", 0.2, 2.0, 0.05,
          hint="Wheel-speed difference at full steering, as a multiple of the speed. 1 = inner wheel stops, 2 = it reverses."),
    Param("turn_floor", 30, "Steering", "Spin-on-the-spot power (differential mode, %)", 0, 60, 1, "int",
          hint="Wheel power used to turn when the car is stopped, and added to all turns."),
    Param("steer_reversed", False, "Steering", "Reverse steering", kind="bool",
          hint="Tick if pressing D (or steering right) makes the car turn left."),
    Param("steer_max_deg", 35, "Steering", "Max steering angle (servo mode, deg)", 10, 45, 1, "int",
          hint="How far the wheels turn at full steering. Also the limit the autopilot respects."),
    Param("steer_trim", 0.0, "Steering", "Straight-ahead trim (servo mode, deg)", -15, 15, 0.5,
          hint="Adjust until the wheels point dead straight when steering = 0."),
    Param("kp", 1.0, "Steering", "Kp  (simple mode)", 0, 4, 0.05),
    Param("ki", 0.0, "Steering", "Ki  (simple mode)", 0, 1, 0.01),
    Param("kd", 0.30, "Steering", "Kd  (damping, simple mode)", 0, 2, 0.01),
    Param("kh", 0.45, "Steering", "Kh  (line heading, simple mode)", 0, 2, 0.05),
    Param("lookahead", 0.35, "Steering", "Look-ahead (simple mode)", 0, 1, 0.05,
          hint="0 = react to the line right in front, 1 = aim at the far end of the line."),
    Param("steer_smooth", 0.55, "Steering", "Command smoothing", 0.05, 1, 0.05),
    Param("steer_slew", 8.0, "Steering", "Steering rate limit (full turn/s)", 1, 30, 0.5),
    Param("gain_speed_comp", 4.0, "Steering", "Gain reduction at speed (simple mode)", 0, 12, 0.25,
          hint="Higher = gentler steering at high speed (prevents weaving when going fast)."),
    # --- vision ----------------------------------------------------------
    Param("vision_mode", "tape", "Vision", "Line detector", kind="choice",
          choices=("tape", "birdseye", "simple"),
          hint="tape = Aymen's detector for real glossy floors: scores shape, sharp edges and perspective, so reflections that are brighter than the tape are rejected. birdseye = metric top view + top-hat (cleaner on matte floors). Both need the camera geometry. simple = plain threshold, no geometry."),
    Param("tape_proc_height", 300, "Vision", "Tape detector: image rows processed", 160, 480, 20, "int",
          hint="Fewer rows = faster on the Pi, less precise."),
    Param("tape_contrast", 22, "Vision", "Tape detector: brighter than the floor by", 8, 70, 1, "int",
          hint="The tape must be at least this much brighter than the local floor (0-255). Lower if the tape is missed."),
    Param("tape_min_score", 0.9, "Vision", "Tape detector: minimum score", 0.2, 3.0, 0.05,
          hint="How shape-like a candidate must be to count as the tape. Higher = fewer false detections, more misses."),
    Param("tape_gap_cm", 20, "Vision", "Tape detector: jump holes in the tape up to (cm)", 0, 40, 1, "int",
          hint="A worn or missing piece of tape shorter than this is bridged when more tape lies straight ahead, so the car does not stop there. 0 = never jump."),
    Param("tape_learned", True, "Vision", "Tape detector: use the trained model (pi/models/tape_model.json)", kind="bool",
          hint="Train it on your own floor with tools/tape_label.py and tools/tape_train.py. Without the file, the hand-made score is used."),
    Param("tape_model_weight", 0.7, "Vision", "Tape detector: trust in the trained model", 0.0, 1.0, 0.05,
          hint="0 = hand-made score only, 1 = trained model only."),
    Param("tape_colour_memory", True, "Vision", "Tape detector: remember the tape colour while driving", kind="bool",
          hint="Learns the colour of the tape being followed (compared with the floor) and slowly follows small changes; blobs of another colour (shoe soles, other lines) lose points."),
    # === [P] robust perception on the real floor (round 4): new Params go below this line ===
    Param("floor_limit_auto", True, "Vision", "Estimate where the floor ends (walls, windows above it are ignored)",
          kind="bool",
          hint="Every frame, the end of the floor in the picture is estimated from the camera angle AND from the picture itself (wall/floor edge, clutter above the floor), smoothed over time. Whatever is above it cannot be the line - in every detector, also 'simple'. Off = only the camera angle (the old behaviour)."),
    Param("tape_top_start", True, "Vision", "Tape detector: a line that starts at the top is only a hypothesis", kind="bool",
          hint="A bright band that lives only in the upper part of the floor, not connected to the car's end of the picture, is usually a wall or a reflection. It is not followed (it is passed to the tracking as an alternative), unless it continues the line of the last frames."),
    Param("tape_ground_motion", True, "Vision", "Tape detector: check that the line moves like the floor", kind="bool",
          hint="While the car moves, a real line slides through the picture exactly as the floor does; the reflection of a window or a lamp hardly moves. Candidates that stay put are rejected. Needs the car's speed (camera speed measurement, else wheel power x 'Car speed at 100%')."),
    Param("tape_floor_jump", 0, "Vision", "Tape detector: reflection-proof floor level (grey levels, 0 = off)",
          0, 80, 1, "int",
          hint="Round 5b: the floor brightness is estimated in blocks of the picture. A block more than this many grey levels brighter than a neighbouring block is covered by a reflection (a window, a lamp): it takes its neighbour's floor level. Without it, a tape running between two window reflections was no longer 'brighter than the floor' and was lost (35 fixes that case in the simulator and on the real recordings: centre error 1.9 -> 1.6 cm, fewer jumps). 0 = as before = the default for now: with the driving of round 5b the simulator's holes track then turns off the line - try 35 with the integrator."),
    Param("vodo_floor_patch", False, "Speed", "Camera speed: bigger floor patch, tape and reflections masked",
          kind="bool",
          hint="Round 5b [P3]: the camera speed measurement read ~0 m/s at 0.3 m/s in the simulator (its 6 x 9 cm floor patch moved by a third between two frames at 10 fps, and the edges of a curved tape or of a window reflection - which do not move - won the match). On: the patch uses the lower 3/4 of the picture and fades out what is clearly brighter than the floor. Simulator: median error 7 mm/s instead of mostly 0. Off by default: the driving was tuned with the old measurement (the end-to-end runs change); try it with the integrator."),
    Param("vision_fast", True, "Vision", "Fast perception (only the floor, search around the line)", kind="bool",
          hint="Round 5b: the tape detector processes only the rows below the floor limit; while the line is followed without doubt it analyses only the bright blobs near it (the whole floor is searched again every 3rd frame and as soon as anything is doubtful); the image quality is measured on those full searches. With the rest of round 5b the vision is ~1.5x faster (the Pi saw the line ~6 times a second). Off = the full slow path of round 5, to compare."),
    # === [P] end ===
    Param("thr_mode", "auto", "Vision", "Threshold mode (simple)", kind="choice",
          choices=("auto", "manual")),
    Param("thr_value", 170, "Vision", "Manual threshold (simple)", 0, 255, 1, "int"),
    Param("thr_floor", 140, "Vision", "Auto threshold floor (simple)", 0, 255, 1, "int",
          hint="Auto mode never goes below this, so a grey floor is not mistaken for the line."),
    Param("thr_max", 255, "Vision", "Ignore glare brighter than", 0, 255, 1, "int",
          hint="Shiny floors reflect lights brighter than the tape. Set below the glare level, or use 'Learn tape'."),
    Param("roi_top", 0, "Vision", "Ignore top of image (%)", 0, 70, 1, "int",
          hint="Hides the far field (horizon, ceiling reflections). Tilting the camera down is usually better."),
    Param("sat_max", 70, "Vision", "Max colour saturation", 0, 255, 1, "int",
          hint="White tape is unsaturated; this rejects bright coloured objects."),
    Param("min_area", 0.004, "Vision", "Min. line area (frame fraction)", 0.0005, 0.05, 0.0005),
    Param("morph_open", 3, "Vision", "Noise removal (px)", 1, 9, 2, "int"),
    Param("morph_close", 7, "Vision", "Gap filling (px)", 1, 15, 2, "int"),
    Param("bands", 6, "Vision", "Scan bands", 3, 10, 1, "int"),
    Param("lost_search_s", 0.8, "Vision", "Search before stopping (s)", 0.1, 3, 0.1),
    Param("lost_stop_s", 2.0, "Vision", "Stop if line lost for (s)", 0.3, 6, 0.1),
    # --- camera geometry (bird's-eye detector) ----------------------------
    Param("cam_height_cm", 12.0, "Geometry", "Lens height above the floor (cm)", 3, 40, 0.5,
          hint="Measure it with a ruler."),
    Param("cam_pitch_deg", 20.0, "Geometry", "Camera angle below horizontal (deg)", 0, 80, 0.5,
          hint="Use 'Calibrate camera angle' in the vision card instead of guessing."),
    Param("cam_hfov_deg", 66.0, "Geometry", "Horizontal field of view (deg)", 25, 120, 1,
          hint="Camera Module 3 standard lens is about 66, the Wide version about 102. Most USB webcams: 60-78."),
    Param("cam_full_fov", True, "Camera", "Pi camera: use the whole sensor (no zoom)", kind="bool",
          hint="Asks the Pi camera for a sensor mode that sees the whole sensor. Off = let picamera2 choose, which on some cameras gives a cropped, zoomed-in 640x480 picture (about 22 deg wide instead of 52 on the first tests). Takes effect when the camera restarts."),
    Param("tape_width_cm", 3.0, "Geometry", "Tape width (cm)", 1, 15, 0.5,
          hint="Measure it with a ruler on the track. Every distance the car computes scales with it (the calibration uses it)."),
    Param("check_tape_width", True, "Geometry", "Reject bands that are not tape-wide (once calibrated)", kind="bool",
          hint="After the camera is calibrated, a bright band much wider or thinner than the real tape is a reflection, not the tape."),
    Param("tape_width_tol", 2.2, "Geometry", "Width tolerance (x)", 1.4, 4.0, 0.1,
          hint="A band is accepted if its width is between tape width / tolerance and tape width x tolerance."),
    Param("cam_calibrated", False, "Geometry", "Camera geometry has been calibrated", kind="bool",
          hint="Set by the calibration. Distances (and the width check) are only trustworthy when it is on."),
    Param("show_rings", True, "Geometry", "Show distance rings on the camera views", kind="bool",
          hint="Lines at 25, 50, 75 and 100 cm from the point under the lens, using the current calibration."),
    Param("view_far_cm", 70, "Geometry", "How far ahead the line is measured (cm)", 40, 120, 5, "int",
          hint="Shorter = tight curves are fitted better; longer = earlier warning of what is coming."),
    Param("tophat_min", 25, "Geometry", "Tape contrast needed (0-255)", 5, 80, 1, "int",
          hint="How much brighter than its surroundings the tape must be. Lower if the tape is not found."),
    Param("cam_calib_tilt", 120, "Geometry", "Tilt servo angle when calibrated", 0, 180, 1, "int",
          hint="Tilt angle at which the camera angle (cam_pitch_deg) was measured. Set by the calibration; other tilts are converted with the tilt gain."),
    # === [B] camera pose & calibration: new Params go below this line ===
    Param("cam_calib_pan", 90.0, "Geometry", "Pan servo angle that looks straight ahead", 0, 180, 0.5,
          hint="Pan angle at which the camera looks along the car's axis (yaw 0). Found by the calibration "
               "('Straight ahead' step); every other pan angle is measured from it."),
    Param("cam_tilt_gain", 1.0, "Geometry", "Camera pitch per tilt-servo degree", -2.0, 2.0, 0.01,
          hint="+1: one servo degree more = one degree more towards the floor; negative if the servo is mounted the "
               "other way round. Measured by the calibration ('Tilt gain' step), so distances stay right when the head tilts."),
    Param("cam_pan_gain", -1.0, "Geometry", "Camera yaw per pan-servo degree", -2.0, 2.0, 0.01,
          hint="-1: one servo degree more = one degree more to the LEFT. Measured by the calibration ('Pan gain' "
               "step), so positions stay right when the head pans."),
    Param("cam_servo_lag_s", 0.15, "Geometry", "Head servo lag (s)", 0.0, 0.5, 0.01,
          hint="Time between a head command and the picture moving (servo + camera delay). Each frame is measured "
               "with the angles the head had this long before it was received. Measured by the calibration ('Servo lag' step). "
               "The real chain is ~0.13 s (~0.08 s of servo plus ~0.05 s of camera delay: the frames are stamped when they "
               "arrive); until it is measured, frames taken while the head turns count less in the line memory."),
    Param("cam_lens_arm_cm", 2.0, "Geometry", "Lens in front of the tilt axis (cm)", 0.0, 6.0, 0.1,
          hint="Lever arm of the head: distance from the tilt servo's axis to the lens, along the viewing direction. "
               "The lens moves on it when the head tilts (2 cm lowers it by 0.6 cm between 20 and 40 deg). "
               "About 2 cm on the Freenove head; measure yours with a ruler."),
    Param("cam_pan_arm_cm", 0.0, "Geometry", "Tilt axis in front of the pan axis (cm)", -3.0, 5.0, 0.1,
          hint="Horizontal distance from the pan servo's axis to the tilt servo's axis (0 when the tilt axis is right "
               "above the pan axis, as on the Freenove bracket). Moves the lens sideways when the head pans."),
    Param("cam_calib_done", 0, "Geometry", "Calibration steps done (set by the calibration)", 0, 127, 1, "int",
          hint="1 lens height, 2 tilt + field of view, 4 straight ahead, 8 tilt gain, 16 pan gain, 32 servo lag, "
               "64 checked. Set by the calibration dialog; 0 = not calibrated."),
    # === [B] end ===
    # === [G] smart camera (round 4): head chain, automatic calibration, self-check, Auto view ===
    Param("head_hardware", "freenove", "Geometry", "Head hardware (fills the lever arms and the sensor mount)", kind="choice",
          choices=("freenove", "printed_A", "printed_B"),
          hint="Switching fills the known dimensions of that head and asks for a new Smart calibration. freenove = "
               "the kit's acrylic head (lens about 9 cm high). printed_A = the printed head on its mast (lens 18 cm), "
               "distance sensor on the tilt bracket with the camera. printed_B = the same head with the sensor on "
               "the pan stage (always horizontal; recommended). See hardware/head_mount/README.md. Choosing the "
               "value already selected changes nothing."),
    Param("cam_roll_deg", 0.0, "Geometry", "Camera roll on its bracket (deg)", -20, 20, 0.1,
          hint="How crooked the camera sits on the tilt bracket, about its viewing axis (+ = its right side lower). "
               "Found by the smart calibration; it changes when the camera is taken off and put back (it is held by "
               "a pin): press 'Recalibrate (camera remounted)'."),
    Param("cam_mount_yaw_deg", 0.0, "Geometry", "Camera yaw on its bracket (deg)", -25, 25, 0.1,
          hint="Small left / right angle of the camera on the bracket (+ = looks right). 0 after a full "
               "calibration (it is part of 'straight ahead'); set by 'Recalibrate (camera remounted)'."),
    Param("cam_lens_up_cm", 0.0, "Geometry", "Lens above the tilt axis (cm)", -5.0, 8.0, 0.1,
          hint="Head lever arm, perpendicular to the viewing direction: how far the lens sits above the tilt "
               "servo's axis when the bracket looks horizontally. 0 on the Freenove bracket; the printed head "
               "(hardware/head_mount) gives its own value."),
    Param("cam_lens_side_cm", 0.0, "Geometry", "Lens to the right of the pan axis (cm)", -5.0, 5.0, 0.1,
          hint="Head lever arm: sideways distance from the pan servo's axis to the lens (+ = right). 0 when the "
               "lens is centred on the head."),
    Param("cam_calib_quality", 0, "Geometry", "Calibration quality (0-100, set by the calibration)", 0, 100, 1, "int",
          hint="Score of the last smart calibration: 100 = many head poses, sub-pixel fit, the tape's width right "
               "in every view. Below 50 the calibration is refused. 0 = never run."),
    Param("calib_watch", True, "Geometry", "Check the calibration while driving (tape width)", kind="bool",
          hint="A few times per second, when a straight piece of tape is clearly in view, its width is measured "
               "with the calibrated geometry. If it stays far from the real tape width the console says "
               "'calibration looks wrong' (camera knocked or remounted) and the width test stops rejecting the "
               "tape. About 1 ms per frame on average."),
    Param("calib_auto_refine", False, "Geometry", "Correct small calibration drift from the tape (slowly)", kind="bool",
          hint="When the self-check sees a steady drift, nudge the camera angle and height (at most 0.5 deg and "
               "2 mm every few seconds, at most 6 deg in total) so that the tape measures its real width again. "
               "Off by default: prefer 'Recalibrate (camera remounted)'."),
    Param("auto_view", True, "Camera", "Auto view: choose the line view from the geometry", kind="bool",
          hint="The default line view (pan, tilt) is computed instead of saved by hand: the steepest view that "
               "still sees far enough for the cruise speed (reaction + braking distance), with no walls in the "
               "picture and the smallest blind zone. Recomputed when the autopilot starts and by the 'Auto view' "
               "button; with the active camera on, it also follows the speed while driving. Needs a calibrated camera."),
    Param("view_look_min_cm", 70, "Camera", "Auto view: see at least this far ahead (cm)", 20, 100, 1, "int",
          hint="Even when slow the camera keeps this much floor in view: enough tape to measure its direction and "
               "to see a bend coming. With a low camera (8 cm) looking further costs almost no blind zone (6.5 cm "
               "at 45 cm, 7.6 cm at 70 cm) but shows a whole 30 cm bend, a 16 cm hole and a box on the line."),
    Param("view_far_limit_cm", 150, "Camera", "Auto view: the floor ends about here (cm)", 60, 400, 5, "int",
          hint="Beyond this distance the picture is taken to be walls, furniture and window reflections: the top "
               "of the picture is kept below it. The perception's own floor-limit estimate replaces it when known."),
    Param("view_max_pitch_deg", 80, "Camera", "Auto view: never look down more than (deg)", 30, 88, 1, "int",
          hint="Beyond this angle the camera sees the car itself or its own bracket (printed head option B: about "
               "50 deg, 39 with the Wide lens). Set by 'Head hardware'."),
    Param("view_react_s", 0.35, "Camera", "Auto view: reaction time (s)", 0.1, 1.0, 0.05,
          hint="Time between something appearing in the picture and the car acting on it (camera, vision, "
               "control, motors). With the braking deceleration it gives the distance the car must see ahead."),
    Param("view_min_tape_px", 12, "Camera", "Auto view: tape at least this wide in the picture (px)", 4, 60, 1, "int",
          hint="At the look-ahead distance the tape should still be this many pixels wide (of 640) to be measured "
               "reliably; the explanation warns when it is not."),
    # === [G] end ===
    # === [C] calibration robustness, guidance & self-test (round 5): new Params go below this line ===
    Param("calib_expect_camera", "auto", "Geometry", "Calibration: camera to expect", kind="choice",
          choices=("auto", "cm3", "cm2", "cm3_wide", "cm1"),
          hint="Used only when the camera does not report its sensor (auto = the sensor's field of view, else the "
               "configured one). cm3 = Camera Module 3 (54 deg in the 640 x 480 picture), cm2 = Camera Module 2 "
               "(62 deg), cm3_wide = Module 3 Wide (83 deg), cm1 = Module 1 (54 deg). The calibration starts there."),
    Param("calib_expect_height_cm", 0.0, "Geometry", "Calibration: expected lens height (cm, 0 = unknown)", 0, 40, 0.5,
          hint="A starting guess for the solver (not a measurement: type your ruler measurement in the calibration "
               "dialog). About 8 cm on the kit's head, 18 cm on the printed head."),
    Param("calib_expect_tape_cm", 0.0, "Geometry", "Calibration: tape width to suggest (cm, 0 = the saved one)", 0, 15, 0.1,
          hint="Pre-fills the tape width in the calibration dialog (measure it with a ruler anyway)."),
    Param("calib_sweep", "adaptive", "Geometry", "Calibration: head sweep", kind="choice", choices=("adaptive", "fixed"),
          hint="adaptive = the head steps outwards in each direction (steps scaled to the field of view) and stops "
               "a direction as soon as the tape leaves the picture. fixed = the 15 poses of round 4 (a narrow or "
               "cropped camera loses the tape in most of them)."),
    Param("calib_fov_prior", "sensor", "Geometry", "Calibration: field of view from the camera sensor", kind="choice",
          choices=("sensor", "free"),
          hint="sensor = the field of view the Pi camera reports (sensor crop + lens) is the starting point and, when "
               "too few head poses see the tape, it is used as fixed. free = round-4 behaviour: the configured value "
               "as a loose guess only."),
    Param("calib_relaxed_retry", True, "Geometry", "Calibration: retry with relaxed limits", kind="bool",
          hint="When a fit is refused (rough, wrinkled tape edges; a view that disagrees), try again with the robust "
               "tape measurement and looser limits (fit 2.5 px, width 12 %, quality 40) and say so in the result. "
               "Off = round-4 strictness."),
    Param("calib_log", True, "Geometry", "Calibration: save a log of every run", kind="bool",
          hint="One picture per head pose, the measurements, the solver's inputs and outputs and the checks, in "
               "pi/recordings/calibration/ (the 20 newest are kept, ~1 MB each). 'Download calibration log' in the "
               "dialog zips the last one: send it to the team."),
    Param("cam_calib_time", 0, "Geometry", "Time of the last camera calibration (set by the calibration)", 0, 4e9, 1,
          "int", hint="Unix time when the camera calibration was last saved; the self-test reports its age. 0 = unknown."),
    # === [C] end ===
    # --- autopilot (path follower) ----------------------------------------
    Param("car_speed_mps", 0.5, "Autopilot", "Car speed at 100% power (m/s)", 0.1, 2.0, 0.05,
          hint="Measure: drive 1 m at 100% and time it. It sets sideways-acceleration limits and the latency compensation."),
    Param("wheelbase_cm", 17.0, "Autopilot", "Steering wheels to rear wheel (cm)", 8, 40, 0.5,
          hint="Servo mode: distance between the front axle (where the camera is) and the rear wheel. Sets how sharply the car turns."),
    Param("track_width_cm", 15.0, "Autopilot", "Distance between the two front wheels (differential mode, cm)", 8, 30, 0.5),
    Param("look_min_cm", 20, "Autopilot", "Look-ahead at standstill (cm)", 10, 60, 1, "int"),
    Param("look_gain_s", 0.5, "Autopilot", "Look-ahead growth (s of travel)", 0, 1.5, 0.05,
          hint="Look-ahead = minimum + speed x this. Higher = smoother and safer at speed, but cuts corners."),
    Param("look_max_cm", 60, "Autopilot", "Max look-ahead (cm)", 30, 120, 1, "int"),
    Param("corner_tol_cm", 2.0, "Autopilot", "Corner cutting allowed (cm)", 0.5, 8.0, 0.5,
          hint="In tight curves the look-ahead is shortened so the car cuts the corner by less than this."),
    Param("pursuit_gain", 1.6, "Autopilot", "Steering aggressiveness (servo mode)", 0.5, 2.5, 0.05,
          hint="Multiplies the curvature the pilot asks for. Higher = turns harder towards the line; too high makes it weave."),
    Param("curv_ff", 0.0, "Autopilot", "Curve anticipation", 0.0, 1.5, 0.05,
          hint="How much of the line's own curvature is added to the steering. Higher = turns in earlier, lower = calmer."),
    Param("lat_accel", 0.8, "Autopilot", "Max sideways acceleration (m/s2)", 0.2, 3.0, 0.05,
          hint="Speed in curves is limited so the car never needs more than this."),
    Param("auto_accel", 0.6, "Autopilot", "Speeding up (m/s2)", 0.1, 3.0, 0.05,
          hint="How gently the autopilot gets back to cruise speed after a bend, a hole in the tape or an obstacle."),
    Param("auto_decel", 0.8, "Autopilot", "Planned braking (m/s2)", 0.2, 3.0, 0.05,
          hint="The car slows down for a bend it sees ahead so that it reaches the bend's speed with this deceleration: lower = brakes earlier and more gently."),
    Param("min_conf", 0.3, "Autopilot", "Min. line confidence", 0.05, 0.9, 0.05),
    Param("min_line_cm", 12, "Autopilot", "Shortest line segment accepted (cm)", 8, 40, 1, "int",
          hint="A short bright spot (a reflection) is not a line. Raise it if the car follows spots."),
    Param("end_of_line_cm", 40, "Autopilot", "Stop when the line ends within (cm)", 15, 80, 1, "int"),
    # === [C1] autopilot models & safety/speed knob: new Params go below this line ===
    Param("auto_model", "hybrid", "Autopilot", "Following model", kind="choice",
          choices=("atlas", "hybrid", "predictive", "stanley", "pursuit", "cautious"),
          hint="How the autopilot follows the line. atlas = EXPERIMENTAL December 2026 model (not reliable yet in the "
               "simulator, see pi/car/atlas/README.md): its own fast tape vision, a "
               "floor map that fuses every view (camera looking near, far, into bends), it moves the camera itself; "
               "only needs Safety, Top speed and Slowest speed (see pi/car/atlas/README.md). The others are the "
               "earlier models (they use the 'Line detector' setting and can be switched while driving): hybrid = predictive steering, pure pursuit in sharp corners (best in the simulator). "
               "predictive = tries ~100 steering plans (and 3 speeds) over the next 40 cm and drives the best. "
               "stanley = corrects the front axle's distance and angle to the line. pursuit = the previous autopilot. "
               "cautious = slow, stops and looks when unsure (very bad lighting)."),
    Param("auto_safety", 50, "Autopilot", "Safety / speed (%)", 0, 100, 1, "int",
          hint="One knob for how carefully the autopilot drives. 50 = as tuned (the values above). Towards 100: slower "
               "cruise and bends, earlier braking, stricter about what counts as the line, shorter driving on memory. "
               "Towards 0: faster (up to 1.3 x the cruise speed) and more trusting. See README for the full table."),
    # === [C1] end ===
    # === [ATLAS] the consolidated model (December 2026, car/atlas/): new Params go below this line ===
    Param("atlas_max_speed", 40, "Atlas", "Top speed (% of motor power)", 15, 100, 1, "int",
          hint="The fastest the ATLAS autopilot may drive, on a straight it knows well. Bends, a line it is not sure "
               "of and the Safety knob make it drive slower."),
    Param("atlas_min_speed", 22, "Atlas", "Slowest speed (% of motor power)", 12, 60, 1, "int",
          hint="Below this the motors stall on our floor. When ATLAS would need to go slower than this to stay safe, "
               "it stops for a moment, looks, and goes on."),
    Param("atlas_head", True, "Atlas", "ATLAS moves the camera by itself", kind="bool",
          hint="On: the autopilot points the camera where its floor map needs it (near for precision, far to see "
               "bends early, sideways into bends, a sweep when the line is lost). Off: the camera stays where it is."),
    Param("atlas_look_up_s", 0.0, "Atlas", "Look up every (s, 0 = never)", 0.0, 30.0, 0.5,
          hint="Every so many seconds ATLAS raises the camera for a moment (obstacles, signs), when the line ahead "
               "is known well enough to drive on memory meanwhile. 0 = never (the obstacle / sign logic is not "
               "linked yet)."),
    Param("atlas_views", True, "Atlas", "Show the floor map in the 'pipeline' view", kind="bool",
          hint="The 'pipeline' view shows ATLAS's memory of the floor (top view): bright = tape evidence, green = the "
               "line it follows, red = predicted beyond what was seen."),
    # === [ATLAS] end ===
    # === [T] smart tracking (round 4): speed modes, line hypotheses, lost-line recovery, sharp turns ===
    Param("drive_profile", "normal", "Autopilot", "Speed mode", kind="choice", choices=("guide", "normal", "race"),
          hint="guide = guiding a person on foot: the recommended walking pace below, gentle acceleration and braking, smooth stops. normal = Autopilot cruise with the Safety / speed knob. race = as fast as the physics allows (bends, braking distance, what the camera sees, detection confidence); the Safety / speed knob still scales it."),
    Param("guide_speed_mps", 0.30, "Autopilot", "Guide mode: walking pace (m/s)", 0.10, 0.80, 0.01,
          hint="Top speed in guide mode. Recommended 0.30-0.50 m/s for a person walking slowly behind the car (0.30 by default: the calm, predictable pace; the bends, the braking and the start are gentler than in the other modes). Needs a correct 'Car speed at 100% power'."),
    Param("speed_override_mps", 0.0, "Autopilot", "Speed override (m/s, 0 = off)", 0.0, 2.0, 0.01,
          hint="Your own top speed, in any speed mode: replaces the mode's cruise speed (0 = use the mode's speed). The bends, the braking distance and the obstacles still slow the car down."),
    Param("track_smart", True, "Autopilot", "Smart route memory (competing line hypotheses)", kind="bool",
          hint="When a detection suddenly disagrees with the remembered route (a reflection? a real turn?), the car keeps both as hypotheses, gathers evidence over the next frames (does it stay put on the floor while the car moves, is it seen again, what the detector says about it), slows down and looks at it, and switches only when the new one clearly wins. Off = the earlier counter rule (4 rejected frames)."),
    Param("recover_enabled", True, "Autopilot", "Lost line: stop, look and recover", kind="bool",
          hint="When the line is lost the car stops smoothly instead of creeping blind. If it remembers the line turning to one side, it looks there with the head, steers there, may reverse a few cm (after a beep) and rejoins slowly. With no memory it stops, scans left and right, and waits with an alert. Off = the earlier behaviour (creep and search, then autopilot off)."),
    Param("recover_reverse_cm", 8, "Autopilot", "Lost line: reverse at most (cm)", 0, 15, 1, "int",
          hint="How far the car may back up to find the line again, once per loss, slowly and after a beep. Keep it small: the car has no rear sensor and a person may walk behind it. 0 = never reverse."),
    Param("recover_arc_cm", 30, "Autopilot", "Lost line: arc towards it at most (cm)", 0, 60, 1, "int",
          hint="When the car remembers which way the line went and looking (and the small reverse) did not find it, it creeps forward on an arc towards where the line should be, the head looking there, for at most this distance, and stops as soon as the line is seen or an obstacle is near. 0 = never: it waits with an alert instead."),
    Param("recover_wait_s", 15, "Autopilot", "Lost line: wait with an alert for (s)", 2, 120, 1, "int",
          hint="After the search the car stays stopped, beeps and keeps looking for this long; it drives on by itself if the line is seen again where the route says, otherwise the autopilot switches off."),
    Param("recover_head", True, "Autopilot", "Tracking may turn the camera head", kind="bool",
          hint="Lets the tracking ask the head to look towards an ambiguous line, into the exit of a sharp corner, and around when the line is lost (head requests; the gaze controller obeys them when it is on). Needs the calibrated camera geometry."),
    Param("torque_vector", 1.0, "Autopilot", "Rear-wheel torque vectoring (servo mode)", 0.0, 2.0, 0.05,
          hint="Autopilot only (manual driving keeps equal wheel speeds). In a bend the inner rear wheel must turn slower than the outer one. 1 = exactly the difference the bend needs (an electronic differential: the two motors no longer push the car straight on, less understeer). Above 1 = the wheels help the turn (tighter). 0 = same power on both wheels (as before)."),
    Param("corner_mode", "auto", "Autopilot", "Sharp corners", kind="choice", choices=("auto", "slow", "off"),
          hint="What to do at a corner tighter than the car can turn (about 24 cm at the rear wheels). auto = creep, look into the exit with the head, then full steering lock started at the best place (arc fitted on the remembered line) with extra torque vectoring. slow = only creep and look. off = as before."),
    Param("corner_vector", 0.6, "Autopilot", "Sharp corners: extra torque vectoring", 0.0, 1.0, 0.05,
          hint="During a sharp-corner manoeuvre the inner rear wheel is slowed further (1 = stopped: the car pivots around it). Makes the turn tighter than the steering lock alone. 0 = steering lock only."),
    Param("axle_yaw_share", 0.3, "Autopilot", "How much the rear wheels turn the car (0-1)", 0.0, 0.8, 0.05,
          hint="When the rear wheels are driven with a bigger speed difference than the bend needs, this share of the extra difference turns the car (the rest is tyre slip). Used by the dead reckoning and the corner planning. Tune it so that a full-lock corner with extra vectoring ends up where the Path planner card says."),
    Param("vis_speed", True, "Autopilot", "Speed from what the camera sees", kind="bool",
          hint="[T3] In every speed mode (race too) the car never drives faster than it can stop within the line the "
               "camera CONFIRMS ahead (seen in two frames, still in the picture), with the measured frame rate and "
               "delay: a bend leaving the picture by its side, a short detection or a slow Pi (6 fps) slow it down."),
    Param("head_timing", True, "Autopilot", "Head moves timed between frames (lag-aware)", kind="bool",
          hint="[T3] The tracking's head moves are commanded ahead of time (the car's own turn during the servo + "
               "camera delay is taken into account) and made in steps between two frames, so that the frames are "
               "taken with a still head whose angle is known. Off = the head goes straight to each new direction."),
    # === [T] end ===
    # --- obstacles: distance sensor ("radar") + camera -----------------------
    Param("sonic_enabled", True, "Obstacles", "Use the distance sensor (ultrasonic)", kind="bool",
          hint="The kit's ultrasonic module, read through the shield. Without a sensor fitted it simply never reports anything."),
    Param("sonic_mount", "head", "Obstacles", "Where the sensor is mounted", kind="choice", choices=("head", "pan", "fixed"),
          hint="head = on the camera's pan-tilt head, tilting with the camera (Freenove kit, printed head option A): when the camera looks down at the line the sensor sees the floor beyond a short distance, and the car raises the head to check. pan = on the pan stage only (printed head option B): it turns left / right with the camera but always looks horizontally, so no head raise is needed and it can sweep like a radar. fixed = on the chassis, looking straight ahead."),
    Param("sonic_height_cm", 10.0, "Obstacles", "Sensor height above the floor (cm)", 2, 30, 0.5),
    Param("obstacle_camera", True, "Obstacles", "Look for obstacles with the camera too", kind="bool",
          hint="Cardboard boxes (or the colour learned with tools/obstacle_colour.py). Sees further than the sensor; the sensor confirms."),
    Param("obstacle_learned", True, "Obstacles", "Use the learned obstacle colour (pi/models/obstacle_colour.npz)", kind="bool"),
    Param("obstacle_stop_cm", 18, "Obstacles", "Stop this far before an obstacle (cm)", 5, 60, 1, "int",
          hint="The autopilot slows down so it can stop here, waits while the obstacle is there, and drives on once it is gone."),
    # === [M] obstacle on the line: wait (as before) or go around it; "Join a line" (car/maneuvers.py) ===
    Param("obstacle_action", "wait", "Obstacles", "Obstacle on the line", kind="choice", choices=("wait", "bypass"),
          hint="wait = stop in front of it until it goes (the behaviour so far). bypass = go around it: check it several times, look for an arrow sign on it (head up and down), pass on the arrow's side (else the default side), find the tape again beyond it and merge back onto it in one smooth curve."),
    Param("bypass_default_side", "right", "Obstacles", "Go around: side without an arrow", kind="choice",
          choices=("right", "left"), hint="The side the car passes on when no arrow is found on the obstacle."),
    Param("bypass_arrow_scan", True, "Obstacles", "Go around: look for an arrow on the obstacle", kind="bool",
          hint="The head looks at the obstacle low, middle and high (about 3 s) and searches a LEFT / RIGHT block arrow (dark on light or light on dark). Off = always the default side, at once."),
    Param("bypass_confirm_n", 3, "Obstacles", "Go around: checks before deciding", 2, 6, 1, "int",
          hint="The car stops, looks level at the obstacle and needs this many separate observations of it (an echo of the distance sensor or the camera's obstacle detector, 0.25 s apart) before it announces it and goes around. Five misses in a row = false alarm: it drives on."),
    Param("bypass_gap_cm", 40, "Obstacles", "Go around: stop this far before the obstacle (cm)", 10, 60, 1, "int",
          hint="In go-around mode the car stops at least this far away (when it sees the obstacle early enough), so it can swing out without backing up."),
    Param("bypass_margin_cm", 10, "Obstacles", "Go around: side clearance (cm)", 3, 30, 1, "int",
          hint="Free space kept between the car's side and the obstacle while passing it."),
    Param("bypass_reverse_max_cm", 20, "Obstacles", "Go around: back up at most (cm)", 0, 40, 1, "int",
          hint="If the car stands too close to swing out it backs up straight (after a truck beep), at most this far. 0 = never backs up."),
    Param("bypass_obstacle_width_cm", 20, "Obstacles", "Go around: assumed obstacle width (cm)", 5, 60, 1, "int",
          hint="Used when only the distance sensor sees the obstacle (the camera measures the width when it sees it; the larger of the two is used)."),
    Param("bypass_depth_cm", 25, "Obstacles", "Go around: assumed obstacle depth (cm)", 5, 100, 1, "int",
          hint="The camera cannot see how deep the obstacle is: the car comes back to the tape only this far beyond its front face (and only if the camera sees no obstacle on the way back)."),
    Param("bypass_search_max_cm", 100, "Obstacles", "Go around: look for the tape for at most (cm)", 30, 300, 5, "int",
          hint="Beyond the obstacle the car drives along its lane looking for the tape. After this distance without tape it stops and looks around (as 'Join a line')."),
    Param("maneuver_speed_mps", 0.15, "Obstacles", "Manoeuvre speed (m/s)", 0.08, 0.40, 0.01,
          hint="Speed while going around an obstacle and while joining a line (slow: the car drives where there is no tape)."),
    # === [M] end ===
    # === [D] autopilot session recording & interface: new Params go below this line ===
    Param("session_record", True, "Sessions", "Record every autopilot run", kind="bool",
          hint="Each time the autopilot engages, the camera video, the tracking view and ~20 lines per second of data "
               "(speed, steering, plan, detection) are saved in pi/recordings/sessions/ until it stops. Download the zip "
               "from the Sessions card and analyse it with tools/session_report.py. Never slows the driving: frames are "
               "dropped if the SD card is too slow."),
    Param("session_video", "raw+overlay", "Sessions", "Videos saved with each run", kind="choice",
          choices=("raw+overlay", "overlay", "raw", "none"),
          hint="raw = the plain camera (also training data for the tape detector), overlay = the Tracking view with a "
               "HUD (state, speed, steering, speed limit). Fewer videos = less CPU and SD card space (~10 MB per minute each)."),
    Param("session_fps", 10, "Sessions", "Video frames per second", 2, 20, 1, "int",
          hint="10 is enough to see what happened; more costs CPU on the Pi (the encoding runs beside the driving)."),
    Param("session_preroll_s", 1.5, "Sessions", "Also keep the seconds before engaging (s)", 0, 4, 0.5,
          hint="The video and data then start a little before the autopilot, to see how the car was placed on the "
               "line. Costs ~20 MB of memory per second kept at 10 fps; 0 = off."),
    Param("session_keep", 20, "Sessions", "Runs kept on the car", 1, 200, 1, "int",
          hint="The oldest runs are deleted beyond this number, so the SD card never fills up."),
    Param("session_max_min", 15, "Sessions", "Stop the videos after (min)", 1, 60, 1, "int",
          hint="A forgotten autopilot does not fill the card: the data continue, the videos stop."),
    Param("session_min_free_mb", 300, "Sessions", "Keep this much SD card free (MB)", 100, 4000, 50, "int",
          hint="Videos stop when the SD card has less free space than this (the data continue until 60 MB)."),
    # === [D] end ===
    # === [R] replay & richer session recording: new Params go below this line ===
    Param("session_detector_log", True, "Sessions", "Record what the detector saw (detector.jsonl)", kind="bool",
          hint="For every camera frame: the candidate lines with their scores, the chosen line, its alternatives and "
               "evidence, the camera pose, exposure / gain, blur and the vision time (~20 kB/s). Answers 'why did it "
               "follow that?' afterwards; tools/replay.py re-runs a newer detector on the same frames."),
    # === [R] end ===
    # --- camera servos ---------------------------------------------------
    Param("cam_pan_min", 20, "Camera", "Pan min (deg)", 0, 90, 1, "int"),
    Param("cam_pan_max", 160, "Camera", "Pan max (deg)", 90, 180, 1, "int"),
    Param("cam_tilt_min", 30, "Camera", "Tilt min (deg)", 0, 90, 1, "int"),
    Param("cam_tilt_max", 150, "Camera", "Tilt max (deg)", 90, 180, 1, "int"),
    Param("cam_pan_reversed", False, "Camera", "Reverse pan", kind="bool"),
    Param("cam_tilt_reversed", False, "Camera", "Reverse tilt", kind="bool"),
    Param("cam_center_pan", 90, "Camera", "Centre pan (deg)", 0, 180, 1, "int",
          hint="Servo rest position (90). Change it with the 'Set current as centre' button."),
    Param("cam_center_tilt", 90, "Camera", "Centre tilt (deg)", 0, 180, 1, "int"),
    Param("line_pan", 90, "Camera", "Line-view pan (deg)", 0, 180, 1, "int"),
    Param("line_tilt", 120, "Camera", "Line-view tilt (deg)", 0, 180, 1, "int"),
    # === [C2] active camera (gaze) & glare handling: new Params go below this line ===
    Param("auto_gaze", False, "Camera", "Autopilot moves the camera (look into bends, closer in glare)", kind="bool",
          hint="The autopilot turns the camera towards where the line is expected (bends, corners), tilts it down to "
               "look closer and slows down when reflections clutter the picture, and looks left and right when the "
               "line is lost. Off by default: not yet tested on the car. Calibrate the camera first (pan and tilt "
               "gains), try it at low speed, and switch it off if the head jitters. A manual camera move pauses it."),
    Param("gaze_max_deg", 25, "Camera", "Gaze: max head turn into a bend (deg)", 5, 45, 1, "int",
          hint="The camera turns at most this much left or right of the line view. Larger sees tighter corners "
               "earlier, but the near line can leave the picture."),
    Param("gaze_gain", 0.6, "Camera", "Gaze: how far towards the bend to look", 0.2, 1.0, 0.05,
          hint="1 = the middle of the picture aims at the line ahead; less keeps more of the near line in view."),
    Param("gaze_look_cm", 50, "Camera", "Gaze: aim at the line this far ahead (cm, at standstill)", 30, 90, 1, "int",
          hint="Grows by half a second of travel at speed. Farther = turns towards a bend earlier."),
    Param("gaze_closeup_deg", 10, "Camera", "Close-up: tilt down in glare by (deg)", 0, 25, 1, "int",
          hint="When reflections clutter the picture the camera looks closer (the tape is bigger, the far "
               "reflections leave the picture). 0 = never tilt."),
    Param("gaze_clutter_on", 0.5, "Camera", "Close-up when clutter is above", 0.2, 0.95, 0.05,
          hint="Clutter (0-1, shown in the camera card) = many scattered bright blobs and streaks besides the tape. "
               "Clean floor about 0-0.1, soft ceiling reflections about 0.3-0.4, scattered reflections 0.5+. "
               "The view must stay well below this for a while before the camera comes back up."),
    Param("gaze_glare_on", 0.08, "Camera", "Close-up when this much of the floor is burnt out", 0.01, 0.4, 0.01,
          hint="Fraction of the floor in the picture that is burnt-out white (windows, lamps), tape not counted."),
    Param("gaze_glare_speed", 0.6, "Camera", "Speed in the close-up view (x cruise)", 0.3, 1.0, 0.05,
          hint="Looking closer means seeing less far ahead: the autopilot slows down to this fraction of its cruise "
               "speed, and speeds up again when the view is clean."),
    # === [C2] end ===
    Param("cam_hflip", False, "Camera", "Mirror image (needs restart)", kind="bool"),
    Param("cam_vflip", False, "Camera", "Flip image upside-down (needs restart)", kind="bool"),
    Param("cam_yuv", "YUYV", "Camera", "USB camera colour decoding", kind="choice",
          choices=("YUYV", "UYVY", "grey-auto"),
          hint="YUYV is right for the group's USB camera. If colours look wrong (green / magenta) try UYVY, or grey-auto for a black and white picture that is always correct."),
    Param("cam_ev", -1.0, "Camera", "Exposure compensation (EV)", -3, 2, 0.25,
          hint="Darker image = fewer burnt-out reflections. Applied live on the Pi camera."),
    # === [P] motion blur: exposure (round 4) ===
    Param("cam_exposure", "normal", "Camera", "Exposure against motion blur", kind="choice",
          choices=("normal", "short", "sport"),
          hint="At speed the tape was smeared over 15-30 pixels (long automatic exposure indoors). normal = the camera decides (as before). short = automatic exposure that prefers short times and more gain (less blur, a little noise): try this first. sport = exposure time fixed to the value below, gain automatic (race; the picture gets darker in a dim room). Pi camera only, applied live. NOT yet tried on the car: check the picture after switching."),
    Param("cam_exposure_max_ms", 5.0, "Camera", "Sport mode: exposure time (ms)", 0.5, 33, 0.5,
          hint="3 pixels of blur on the floor 20 cm ahead allow about 5 ms at 0.5 m/s and 2.5 ms at 1 m/s (camera 9 cm high). The perception measures the blur of every frame (TrackResult.blur, 0 = sharp .. 1)."),
    # === [P] end ===
    Param("lens_position", 5.0, "Camera", "Focus (dioptres, 0 = far)", 0, 10, 0.5,
          hint="Camera Module 3 only. 5 = sharp at about 20 cm. Applied at start-up."),
    # === [E] simulator (server.py --sim, car/simcar.py): new Params go below this line ===
    Param("sim_track", "s_curve", "Simulator", "Simulated track", kind="choice",
          choices=("straight", "s_curve", "corner", "zigzag90", "zigzag120", "holes", "loop"),
          hint="Simulator only (python server.py --sim): the tape the simulated car drives on. Changing it puts the car back at the start of the new track. corner = 30 cm radius bend, zigzag90 / zigzag120 = sharp corners, holes = 6, 12 and 16 cm missing pieces, loop = closed circuit with a chicane. No effect on the real car."),
    Param("sim_reflections", True, "Simulator", "Simulated glossy floor reflections", kind="bool",
          hint="Simulator only: windows and ceiling lights reflected by the glossy floor (soft bright patches that move with the camera, not with the floor), and the walls / windows above the floor. Off = a matte floor in an endless room."),
    Param("sim_obstacle_cm", 0, "Simulator", "Simulated obstacle ahead (cm, 0 = none)", 0, 150, 5, "int",
          hint="Simulator only: puts a cardboard box on the track this far ahead of the car (seen by the camera and the distance sensor). Back to 0 removes it - the autopilot should then drive on."),
    Param("sim_obstacle_arrow", "none", "Simulator", "Arrow sign on the simulated obstacle", kind="choice",
          choices=("none", "left", "right"),
          hint="Simulator only: a white sheet with a black arrow on the box, telling on which side to pass it (the 'go around' obstacle mode reads it)."),
    Param("sim_start_side_cm", 0, "Simulator", "Start beside the tape (cm, + = right)", -120, 120, 5, "int",
          hint="Simulator only: puts the car this far beside the start of the tape (0 = on it), to try 'Join a line'."),
    Param("sim_start_yaw_deg", 0, "Simulator", "Start turned away from the tape (deg, + = right)", -180, 180, 5, "int",
          hint="Simulator only: the car starts turned by this angle from the tape's direction, to try 'Join a line'."),
    # === [E] end ===
]

SPEC = {p.key: p for p in PARAMS}

# Settings are saved with every key, so a new default would never reach a car that already saved the old one.
# When a default changes meaning, add its key here: it is dropped from files saved by an older version.
CONFIG_VERSION = 8
MIGRATIONS = {
    4: ("cam_center_pan", "cam_center_tilt"),               # camera rest position is the servos' own 90/90 again
    2: ("vision_mode", "steer_slew", "gain_speed_comp"),   # tape detector became the default; steering rework
    3: ("vision_mode",),                                    # the saved value was still the old detector
}


def _coerce(p: Param, value):
    if p.kind == "bool":
        return bool(value)
    if p.kind == "choice":
        return value if value in p.choices else p.default
    v = float(value)
    v = min(max(v, p.lo), p.hi)
    return int(round(v)) if p.kind == "int" else round(v, 4)


class Config:
    """Thread-safe key/value store with defaults, clamping and JSON persistence."""

    def __init__(self, path):
        self.path = path
        self._lock = threading.Lock()
        self._v = {p.key: p.default for p in PARAMS}
        self.version = 0
        self.dirty = False
        self.load()

    def __getitem__(self, key):
        return self._v[key]

    def get(self, key):
        return self._v[key]

    def set(self, key, value):
        p = SPEC.get(key)
        if p is None:
            return False
        with self._lock:
            self._v[key] = _coerce(p, value)
            self.version += 1
            self.dirty = True
        return True

    def reset(self):
        with self._lock:
            self._v = {p.key: p.default for p in PARAMS}
            self.version += 1
            self.dirty = True

    def as_dict(self):
        with self._lock:
            return dict(self._v)

    def load(self):
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return
        saved_version = int(data.pop("_version", 1))
        for version, keys in MIGRATIONS.items():
            if saved_version < version:
                for key in keys:
                    data.pop(key, None)
        if saved_version < 5 and not data.get("cam_calibrated"):
            # The geometry now follows the head (pitch = cam_pitch_deg at cam_calib_tilt, + gain x tilt change).
            # An uncalibrated car's 20 deg default describes the LINE VIEW (tilt 120), as before: forget the old 90.
            data.pop("cam_calib_tilt", None)
        if saved_version < 6 and float(data.get("tape_width_cm", 3.0)) == 5.0:
            # 5 cm was the old default, never measured: the team's tape is 3 cm (18 Nov 2026).
            data.pop("tape_width_cm", None)
        if saved_version < 7:
            # Round 5 (end-to-end simulator): old defaults that were never chosen by the team move to the new ones.
            for key, old in (("view_look_min_cm", 45), ("guide_speed_mps", 0.35)):
                if key in data and abs(float(data[key]) - old) < 1e-6:
                    data.pop(key)
            if not data.get("cam_calib_done") and abs(float(data.get("cam_servo_lag_s", 0.08)) - 0.08) < 1e-6:
                data.pop("cam_servo_lag_s", None)   # 0.08 s left out the camera delay; measured 0.145-0.155 s
        for k, v in data.items():
            if k in SPEC:
                self._v[k] = _coerce(SPEC[k], v)

    def save(self):
        with self._lock:
            data = dict(self._v)
            data["_version"] = CONFIG_VERSION
            self.dirty = False
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp, self.path)
        except OSError as e:
            print("config save failed:", e)


def params_for_ui():
    return [
        {"key": p.key, "group": p.group, "label": p.label, "lo": p.lo, "hi": p.hi, "default": p.default,
         "step": p.step, "kind": p.kind, "choices": list(p.choices), "hint": p.hint}
        for p in PARAMS
    ]
