# 3D-printed head: camera + ultrasonic sensor on a raised mast (options A and B)

Engineer [M], round 4 (18 Nov 2026). CAD only: nothing in `pi/` is touched.

**Recommendation: option B, lens 18 cm above the floor** (mast `mast_lens180.stl`), printed in PETG (PLA is fine too).
Both options share the mast and the pan yoke, so the team can print everything (about 75 g of filament) and swap
A and B in ten minutes. The present Freenove head stays intact as the backup: the mast uses its two M3 holes,
nothing is drilled or glued.

![option B](renders/assembly_B.png)
![option A](renders/assembly_A.png)

More pictures in `renders/`: every part as it lies on the printer (`part_*.png`), the head in several positions
(`motion_A.png`, `motion_B.png`), the three heights (`heights_B.png`).

## Read this first: what is measured and what is estimated

I had no car and no caliper, only the Freenove tutorial (`Tutorial.pdf`, pages 52-55 and the acrylic drawing on
page 1), the pictures and the two Thingiverse models in `hardware/reference_models/`.

* **Measured on the reference STL files:** SG90 window 24 x 13 mm with tab holes 27.5 mm apart (thing 4064501),
  HC-SR04 corner holes 42.5 x 17 mm (thing 2316563).
* **Measured on the tutorial's acrylic drawing** (scaled on the 23 mm servo window, so +-1 mm): the old pan-servo
  frame is held by two M3 holes 29 mm apart, on a left-right line that passes through the pan shaft; the LED and
  buzzer modules start about 11 mm in front of that line.
* **Usual datasheet values, not checked on your parts:** SG90 body, horn, Camera Module 3 hole pattern (21 x 12.5),
  HC-SR04 cans (16 mm, 26 mm apart).
* **Pure estimates:** height of the acrylic plate above the floor (50 mm), car mass (780 g) and centre of gravity
  (45 mm), servo torque (1.6 kg cm), stiffness of the printed plastic, the optical centre of the lens (5.5 mm
  above the camera board).

So: **print `fit_test.stl` first** (20 minutes) and do the measurements of the section "Measure before printing".
Every number is a named parameter in `params.py`.

## Files

| file | what |
|---|---|
| `params.py` | every dimension, with comments. The only file to edit. |
| `build.py` | builds the parts from `params.py` and writes `stl/` (needs `pip install manifold3d trimesh numpy`) |
| `check.py` | 113 automatic checks (STL quality, fits, collisions over the whole pan/tilt range, camera view, software lever arms). About 3 minutes. |
| `analysis.py` | the engineering tables of this README (loads, tipping, stiffness, camera and sensor geometry) |
| `render.py` | the pictures in `renders/` (needs `pillow`) |
| `stl/fit_test.stl` | fit coupon, print first |
| `stl/mast_lens180.stl` | mast, **recommended** (also `mast_lens150.stl`, `mast_lens200.stl`) |
| `stl/pan_yoke.stl` | pan stage, options A and B |
| `stl/A_tilt_cradle_cam_sonar.stl` | option A: tilting cradle for camera + sensor |
| `stl/B_tilt_cradle_cam.stl`, `stl/B_sonar_bracket.stl` | option B: tilting cradle for the camera, fixed bracket for the sensor |
| `stl/view_only_assembly_*.stl` | the whole head, to look at in any STL viewer. Not for printing. |
| `stl/manifest.json`, `check_report.json` | sizes, volumes, masses; results of the checks |

The source is a Python generator, not OpenSCAD: OpenSCAD is not installed on the machine I worked on, and I did
not want to hand over a `.scad` I could not run. To change something: edit `params.py`, then
`python3 build.py && python3 check.py && python3 render.py`. Another height: `python3 build.py --lens-height 165`.

## The design

Four printed parts, all printed without supports.

1. **Mast** (fixed). A closed box column, 37 x 19 mm, 2.4 mm walls, on a 42 mm wide foot with two gussets. It bolts on
   the two M3 holes of the old pan-servo frame (slotted holes: spacing 26 to 32 mm accepted). The pan servo drops
   into a pocket at the top, so the height is carried by the chassis and the servos carry only the head. The servo
   wire runs inside the column and leaves through a hole at the foot.
2. **Pan yoke** (on the pan servo's horn). The horn sits in a pocket under the base. One cheek holds the tilt servo
   (pushed in from outside, shaft first), the other cheek holds an M3 screw that is the second pivot of the cradle.
   The cradle is held on both sides, not hung on the servo shaft alone as on the Freenove head.
3. **Tilt cradle**. The camera board sits behind a plate and looks through a window. Two printed pegs enter two of
   the board's holes and two M2 screws clamp it: taking the camera off and on puts it back in the same place
   (set `cam_fix = "screws"` for four screw holes and no pegs). The lens is on the tilt axis line and on the
   car's centre line, which is exactly the geometry the software models. Option A adds a plate for the HC-SR04
   above the camera.
4. **Sonar bracket** (option B only). Screwed under the yoke base, it holds the HC-SR04 in front of the mast,
   6.6 cm below the lens. It pans with the head and never tilts.

In both options the HC-SR04 is pushed in from behind (its two cans through two holes) and held by the kit's
M1.4 self-tapping screws.

## Option A or B

| | A: sensor on the tilt cradle | B: sensor on the pan stage |
|---|---|---|
| sensor direction | follows the camera, so it looks at the floor when the camera does | always horizontal |
| sensor height (lens 18 cm) | 20.7 cm | 11.4 cm (the stock radar head is about 10 cm) |
| camera 30 deg down: beam axis / beam edge reach the floor at | 34 cm / 20 cm | never / 43 cm |
| lowest obstacle top still inside the beam at 30 cm | 12.7 cm (head raised) | 3.4 cm |
| mass on the tilt servo | 19 g | 8 g |
| tilt inertia | 106 g cm2 | 9 g cm2 |
| camera sees no part of the robot down to (standard / wide lens) | 58 / 47 deg | 50 / 39 deg, then the bracket |
| printed parts | 3 | 4 |
| software `sonic_mount` | `"head"` | `"pan"` |

B is recommended because the sensor stays useful while the camera looks down at the line. With A, at the driving
tilt the sensor measures the floor, so the car must raise its head to check for obstacles and loses the line
meanwhile. B also puts the sensor at about the stock height, where it still sees low objects; at 20.7 cm a 10 cm
box is invisible to the sensor from 40 cm inwards. A's advantages are one part fewer and a sensor that looks
exactly where the camera looks once the head is raised.

Limit of B: beyond 50 deg of pitch (39 deg with the Wide lens) the bracket enters the bottom of the picture.

## Which height

Camera Module 3 standard lens (66 x 41 deg), 640 px wide, picture centre on the floor 50 cm ahead:

| lens height | pitch | floor mm/px along the track at 50 cm | nearest floor seen | picture above the horizon | mirror reflection of the floor at 50 cm |
|---|---|---|---|---|---|
| 9 cm (today) | 10 deg | 5.8 | 15 cm | 25 % | 38 % |
| 15 cm | 17 deg | 3.7 | 20 cm | 9 % | 22 % |
| **18 cm** | 20 deg | 3.2 | 21 cm | 2 % | 17 % |
| 20 cm | 22 deg | 2.9 | 22 cm | 0 % | 15 % |

"Mirror reflection" is the share of light a glossy floor (refractive index 1.5) reflects like a mirror at that
viewing angle: it is what makes windows appear on the floor. Going from 9 to 18 cm halves it and removes the
walls and windows from the top of the picture.

Two points differ from what the software team expected, so please check them:

* my resolution at 18 cm is 3.2 mm/px, not 2.3 (the team's 5 mm/px at 9 cm matches my 5.8);
* for the same look-ahead the blind zone in front of the car gets slightly **longer** with height (15 to 21 cm),
  not shorter. To see closer, tilt more: at 18 cm and 35 deg the picture covers 12 to 70 cm, at 45 deg 8 to 39 cm.

18 cm is where the horizon just leaves the picture at a 50 cm look-ahead. 20 cm gains little more and costs
stiffness and stability (tables below); 15 cm is the careful alternative if the car turns out to be tippy.

## Loads, stability, stiffness (PETG, lens 18 cm)

**Servos.** SG90 stall torque taken as 1.6 kg cm; the target was a static load under 30 %.

| | A | B |
|---|---|---|
| worst static torque on the tilt servo (pitch -20 to +60 deg) | 0.034 kg cm = 2.1 % | 0.005 kg cm = 0.3 % |
| mass on the pan servo | 40 g | 46 g |
| its centre of gravity from the pan axis | 19 mm | 17 mm |
| pan torque in a 0.5 g turn | 0.038 kg cm = 2.4 % | 0.040 kg cm = 2.5 % |
| bending moment on the pan shaft | 0.077 kg cm | 0.080 kg cm |
| time for the servo to bring the head to full speed | under 3 ms | under 3 ms |

The servos are loaded at a few percent: torque and speed are not the limit. The stiffness of the cable and the
play of the SG90 shaft are (see risks).

**Mass and tipping.** New head + mast + both servos: 81 g (A) or 87 g (B), against an estimated 40 g today.

| lens height | car centre of gravity (B) | sideways acceleration that tips the car |
|---|---|---|
| today (estimate) | 45 mm | 1.00 g |
| 15 cm | 49 mm (+4) | 0.92 g |
| **18 cm** | 52 mm (+7) | 0.87 g |
| 20 cm | 54 mm (+9) | 0.84 g |

A turn of 30 cm radius needs 0.08 g at 0.5 m/s (the configured top speed), 0.22 g at 0.8 m/s and 0.34 g at
1.0 m/s. Even at 1 m/s the margin is 2.5 times, and the tyres should slide before the car tips. These numbers
rest on the estimated car mass and centre of gravity: weigh the car and balance it on a ruler to confirm.
Tipping forward under braking needs 1.3 g, which the car cannot reach.

**Stiffness** (first natural frequencies of the mast with the head on top, mast clamped at its foot):

| lens height | sideways | fore-aft | twisting |
|---|---|---|---|
| 15 cm | 289 Hz | 512 Hz | 493 Hz |
| **18 cm** | 165 Hz | 292 Hz | 398 Hz |
| 20 cm | 124 Hz | 219 Hz | 359 Hz |

Values for option B in PETG; option A is about 20 % lower in bending, PLA about 30 % higher. The closed box is
the reason for the twisting figure: the same walls as an open U would give 47 Hz. The real figures will be
lower, because the 3 mm acrylic plate and its two screws are softer than the mast. For scale: at 640 px one
pixel is 0.1 deg, so a 0.1 deg wobble of the head is one pixel of blur.

## Parameters for the software

Lens 18 cm, both options. For the other masts replace 18.0 by 15.0 or 20.0; everything else is the same.

| Param | value | meaning in the model |
|---|---|---|
| `cam_pan_arm_cm` | **1.0** | tilt axis 10.0 mm in front of the pan axis |
| `cam_lens_arm_cm` | **1.2** | lens 11.9 mm in front of the tilt axis along the optical axis (the 5.5 mm from board to optical centre is an estimate, so +-0.2) |
| `cam_height_cm` | **18.0** at pitch 0 | at the calibration pitch p0 it is 18.0 - 1.19 sin(p0): 17.4 at 30 deg. Assumes the plate is 50 mm above the floor: measure with a ruler. |
| lens sideways offset | 0 | the lens is on the pan axis plane and on the tilt axis line |
| `cam_hfov_deg` | unchanged | same camera |
| `sonic_mount` | A: `"head"`, B: `"pan"` | |
| `sonic_height_cm` | A: 20.7 at pitch 0, B: **11.4** always | A, at pitch p: 18.0 + 2.7 cos(p) - 1.96 sin(p) |

Sensor position, for G's kinematic model:

| | A | B |
|---|---|---|
| front of the cans | 19.6 mm in front of the tilt axis, 27.0 mm above the optical axis, tilts with the camera | 34.6 mm in front of the pan axis, 66 mm below the lens, never tilts |
| direction | parallel to the optical axis | horizontal, along the pan direction |
| sideways | centred | centred |

`check.py` verifies that `lens_offset()` of `pi/car/camera_pose.py` with these two arms reproduces the lens
position of the 3D model (error under 0.01 mm).

Other facts the software may need:

* The pan axis is where it is today (on the line of the two M3 holes), if my reading of the drawing is right.
* The tilt servo is on the left with its shaft pointing right, so the sign of `cam_tilt_gain` may differ from
  today: the calibration finds it.
* Mechanical freedom: tilt -120 to +110 deg, pan limited by the cables (plan +-90).
* Lens 21.9 mm in front of the pan axis at pitch 0.

## Fit test

`fit_test.stl` has, from one end to the other: the servo window with its two screw holes; one hole for a sensor
can; the horn pocket with its slot; a row of holes (3.4, 3.3, 2.8, 2.3, 1.8, 1.3 mm); two camera pegs 21 mm
apart.

![fit test](renders/part_fit_test.png)

Try: servo body in the window (slides in, no rattle), horn in the pocket, a can of the HC-SR04 in the round hole
(light push), the camera board on the two pegs, an M3 screw free in 3.4 and 3.3 and cutting a thread in 2.8, an
M2 free in 2.3 and cutting in 1.8, an M1.4 cutting in 1.3. If something is tight or loose, change `clearance`,
`sonar_can_clear`, `cam_peg_d` or the hole diameter in `params.py` and rebuild.

## Measure before printing

| what | parameter | value assumed |
|---|---|---|
| floor to the top of the acrylic plate under the head | `plate_top_z` | 50 mm |
| distance between the two M3 holes of the pan-servo frame | `base_hole_spacing` | 29 mm (26 to 32 fits) |
| is the pan shaft on the line of those two holes | - | yes |
| free plate around the holes: 26 mm behind the line, 12 mm in front, 21 mm each side | foot size | free |
| top of the LED and buzzer modules above the plate | `module_top_z` | 17 mm |
| servo body, tab underside to bottom, tab holes, shaft offset | `servo_*` | 22.8 x 12.2, 15.9, 27.8, 5.5 |
| horn pushed on the shaft: tab underside to the horn's top face | `servo_horn_top_above_tab` | 15.4 mm |
| horn: centre diameter, arm width at the tip, centre to tip, thickness | `horn_*` | 7.2, 4.2, 16.5, 1.6 |
| camera: lens block size, lens level with the lower holes, lens type | `cam_window`, `cam_lens_above_lower_holes` | 13.5 window, level, standard |
| HC-SR04: can diameter and spacing, corner holes, pins straight or angled | `sonar_*` | 16, 26, 42.5 x 17 |
| car mass and where it balances | `car_mass`, `car_cg_h`, `cg_from_rear_frac` | 780 g, 45 mm, 60 % |
| screws left in the kit | - | see the list below |

`servo_horn_top_above_tab` matters most: it sets where the tilt cheek stands. One millimetre off and the cradle
either rubs or does not reach the horn.

## Printing

| | |
|---|---|
| material | PETG if available (tougher: pegs, thin cheeks, a crash), PLA otherwise (stiffer, easier) |
| nozzle / layer | 0.4 mm / 0.2 mm |
| walls | 4 perimeters (most walls are 2.4 mm and come out solid) |
| top and bottom | 5 layers |
| infill | 30 %, gyroid or grid |
| supports | none |
| orientation | as exported: do not rotate the STL files |
| adhesion | brim of 5 mm on the two cradles and on the yoke |
| first layer | turn on "elephant foot compensation" (0.1 to 0.2 mm): the horn pocket of the yoke is on the bed |

The mast lies on its back, so its layers run along its length and bending does not split them. The widest bridge
is 14 mm (the front wall of the column). The largest part is 106 x 42 x 37 mm, far inside a 220 mm bed. Rough
times: mast 1 h 45, yoke 45 min, each cradle 30 min, bracket 40 min, fit test 20 min.

## Assembly

Screws (all from the kit or packed with the servos):

| where | screws |
|---|---|
| mast on the acrylic plate | 2 x M3x12 from below + 2 M3 nuts on the foot |
| pan servo in the mast | 2 x M2x10 cutting their thread in the seat (an M2 nut below is optional) |
| pan horn under the yoke | 2 of the servo's own screws from above through the slots, then the small centre screw |
| tilt servo in the yoke | 2 x M2x10 from outside + 2 M2 nuts inside |
| tilt horn on the cradle | 1 or 2 of the servo's own screws from inside the cradle through the slot |
| pivot | 1 x M3x8 |
| camera | 2 x M2 screws + nuts (M2x10 works) |
| HC-SR04 | 2 to 4 x M1.4x6 self-tapping |
| bracket (B) | 2 x M3x8 from above through the yoke base |

That is 6 M2x10 and 4 M2 nuts; the kit used 4 and 4, so check the spares. If short, use the servo's own screws
for the pan servo.

1. Take off the present head with its two standoffs and keep it complete: it is the backup.
2. Set both servos to 90 degrees with the car's software **before** fitting any horn.
3. Pan servo: feed its wire and plug down through the pocket at the top of the mast and out of the hole at the
   foot, push the servo in with its shaft towards the front of the car, two M2x10.
4. Mast: two M3x12 from under the plate, nuts on the foot. Square it to the car before tightening.
5. Yoke: lay a double (or single) horn in the pocket under the base, two servo screws from above through the
   slots into the horn's holes. Option B: screw the bracket under the base now (two M3x8 from above).
6. Tilt horn: lay a single horn in the pocket on the outside of the cradle's long arm, arm pointing backwards, one
   or two servo screws from inside. Reach them with the screwdriver from the other side, behind the short arm.
7. Put the cradle between the cheeks. Push the tilt servo in from outside, shaft first and shaft end **up** (the
   body hangs below the shaft), into the horn, with the cradle about 30 deg nose-down. Two M2x10 with nuts.
8. Pivot: M3x8 through the round cheek into the cradle. Turn until it stops, then back a quarter turn; the cradle
   must swing freely. A drop of nail varnish on the thread keeps it there.
9. Push the yoke on the pan servo facing forward, centre screw from above.
10. Camera: board on the two pegs from behind, lens through the window, connector downwards, two M2 screws.
11. HC-SR04: from behind, cans through the holes. Option A: pins up. Option B: pins down with the 18 and 20 cm
    masts, pins **up** with the 15 cm mast (otherwise the plug hits the LED and buzzer modules).
12. Cables: leave a free loop of about 8 cm of camera ribbon between the cradle and the mast for the pan and tilt
    movement, then hold the ribbon and the wires on the back of the mast with two cable ties. Turn the head by
    hand from stop to stop and check nothing pulls.
13. Software: set the parameters of the table above, then run the full camera calibration.

The centre screw of the tilt horn cannot be reached once the cradle is in. It is not needed: the cradle is
trapped between the servo and the pivot and cannot slide off the shaft.

Cables to check before the day: the camera ribbon must reach about 13 cm higher than today plus the loop (a
30 cm ribbon is likely needed); the two servo leads must reach the mast top (servo extension leads if not);
option A needs sensor wires longer than the kit's 20 cm jumpers.

## Risks

1. **Hole pattern and free space on the plate are read from a drawing.** Mitigation: slotted holes, the fit test,
   the measurement list. If the pan shaft is not on the hole line the head only sits a few mm further forward or
   back.
2. **Play of the SG90 output shaft.** The yoke sits on the pan horn alone, with no second bearing, so the head
   can rock a little on bumps. The centre of gravity is kept 17 to 19 mm from the pan axis to limit it. If the
   video shows it, the next step would be a low-friction ring between the yoke and the mast top; it is not
   designed.
3. **The acrylic plate and its two M3 screws are the soft link.** A hard frontal hit levers the mast on the plate
   and could crack the acrylic. Use washers under the screw heads if you have some, and do not overtighten.
4. **Camera pegs are 1.9 mm thick** and can snap when the board is forced. If one breaks, switch to
   `cam_fix = "screws"` and reprint the cradle (30 minutes).
5. **Pivot screw** threads into plastic and turns in the cheek: it can work loose or tight. Varnish, and check
   it after the first runs.
6. **Higher centre of gravity**: about 13 % less tipping margin at 18 cm, on estimated numbers.
7. **Cables**: the ribbon twists by +-90 deg in pan; too short a loop pulls on the camera and adds load to the
   tilt servo that the torque table does not count.
8. **Option A**: the sensor wires move with the tilt, and the sensor sees the floor when the camera looks down.
9. **Option B**: the bracket appears in the picture beyond 50 deg of pitch (39 deg with the Wide lens).
10. **Not modelled**: the wheels in the camera's view, the wires, the small second bump on top of the SG90 (the
    bracket of option B passes 3 mm above the servo body). The LED and buzzer modules are boxes placed from the
    tutorial picture.
11. **Unknown printer**: tolerances are for a typical FDM machine. Holes usually come out 0.1 to 0.2 mm small:
    run a 1.8, 2.3 or 3.3 mm drill through them if needed.
12. Only the Camera Module 3 fits the cradle. The kit's USB camera does not.

## Possible next step, not done

For option A, mounting the sensor tilted upwards by about 25 deg relative to the camera would make it look
horizontal at the driving tilt. It needs a wedge-shaped plate (two parts or supports) and a new software
parameter for the offset, so I left it out; option B gets the same result without either.
