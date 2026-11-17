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
    Param("cam_hfov_deg", 66.0, "Geometry", "Horizontal field of view (deg)", 40, 120, 1,
          hint="Camera Module 3 standard lens is about 66, the Wide version about 102. Most USB webcams: 60-78."),
    Param("tape_width_cm", 5.0, "Geometry", "Tape width (cm)", 1, 15, 0.5),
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
    Param("cam_servo_lag_s", 0.08, "Geometry", "Head servo lag (s)", 0.0, 0.5, 0.01,
          hint="Time between a head command and the picture moving (servo + camera delay). Each frame is measured "
               "with the angles the head had this long before it was received. Measured by the calibration ('Servo lag' step)."),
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
          choices=("hybrid", "predictive", "stanley", "pursuit", "cautious"),
          hint="How the autopilot follows the line (all share the same memory of the line, and can be switched while "
               "driving). hybrid = predictive steering, pure pursuit in sharp corners (best in the simulator). "
               "predictive = tries ~100 steering plans (and 3 speeds) over the next 40 cm and drives the best. "
               "stanley = corrects the front axle's distance and angle to the line. pursuit = the previous autopilot. "
               "cautious = slow, stops and looks when unsure (very bad lighting)."),
    Param("auto_safety", 50, "Autopilot", "Safety / speed (%)", 0, 100, 1, "int",
          hint="One knob for how carefully the autopilot drives. 50 = as tuned (the values above). Towards 100: slower "
               "cruise and bends, earlier braking, stricter about what counts as the line, shorter driving on memory. "
               "Towards 0: faster (up to 1.3 x the cruise speed) and more trusting. See README for the full table."),
    # === [C1] end ===
    # --- obstacles: distance sensor ("radar") + camera -----------------------
    Param("sonic_enabled", True, "Obstacles", "Use the distance sensor (ultrasonic)", kind="bool",
          hint="The kit's ultrasonic module, read through the shield. Without a sensor fitted it simply never reports anything."),
    Param("sonic_mount", "head", "Obstacles", "Where the sensor is mounted", kind="choice", choices=("head", "fixed"),
          hint="head = on the camera's pan-tilt head (Freenove kit): when the camera looks down at the line the sensor sees the floor beyond a short distance, and the car takes that into account. fixed = on the chassis, looking straight ahead."),
    Param("sonic_height_cm", 10.0, "Obstacles", "Sensor height above the floor (cm)", 2, 30, 0.5),
    Param("obstacle_camera", True, "Obstacles", "Look for obstacles with the camera too", kind="bool",
          hint="Cardboard boxes (or the colour learned with tools/obstacle_colour.py). Sees further than the sensor; the sensor confirms."),
    Param("obstacle_learned", True, "Obstacles", "Use the learned obstacle colour (pi/models/obstacle_colour.npz)", kind="bool"),
    Param("obstacle_stop_cm", 18, "Obstacles", "Stop this far before an obstacle (cm)", 5, 60, 1, "int",
          hint="The autopilot slows down so it can stop here, waits while the obstacle is there, and drives on once it is gone."),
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
    Param("lens_position", 5.0, "Camera", "Focus (dioptres, 0 = far)", 0, 10, 0.5,
          hint="Camera Module 3 only. 5 = sharp at about 20 cm. Applied at start-up."),
]

SPEC = {p.key: p for p in PARAMS}

# Settings are saved with every key, so a new default would never reach a car that already saved the old one.
# When a default changes meaning, add its key here: it is dropped from files saved by an older version.
CONFIG_VERSION = 5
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
