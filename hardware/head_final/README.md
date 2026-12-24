# Camera + ultrasonic head, option A: final design v2.1

![The final head](head.png)

This is the head that holds the Raspberry Pi **Camera Module 3** and the **HC-SR04** together on one tilting cradle,
on top of a printed mast. With it the lens sits **180 mm above the floor**. It replaces the Freenove pan-tilt head
(keep the old head: it is the backup).

* Drawing set (11 A3 sheets, true scale: print at 100 %): `drawings/G7_head_A_v2.1_drawings.pdf`.
* Exact CAD: `cad/*.step`.
* Files to slice: `cad/*.stl` or `cad/*.3mf`.

**Status: for review.** The geometry is checked, but the servo horn, the Freenove plate and the camera lens position
still use datasheet values. These must be confirmed with a caliper (sheet 11). Print the 20-minute fit-test coupon
`cad/P0_fit_test.*` first.

## Parts

| # | Part | File | PETG |
|---|---|---|---|
| P1 | Tilt cradle: camera + HC-SR04 | `P1_tilt_cradle_cam_sonar` | 5.9 g |
| P2 | Pan yoke: tilt servo + M3 pivot | `P2_pan_yoke` | 9.5 g |
| P3 | Mast, lens 180 mm | `P3_mast_lens180` | 28.7 g |
| P0 | Fit-test coupon | `P0_fit_test` | 6.9 g |

Each part comes in two forms:

* `*.step` / `*.stl` / `*.3mf`: in **printing orientation**, already lying on the bed. Do not rotate them; they
  print without supports.
* `*_working_position.step`: in the car frame (origin on the pan axis, on top of the acrylic plate; x forward,
  y left, z up).

`cad/G7_head_A_v2.1_assembly_pitch30.step` is the whole head with colours, camera tilted 30° down.

The head also uses:

* the kit's 2 SG90 servos and their horns;
* 6× M2×10 and 4 M2 nuts;
* 2× M3×12 and 2 M3 nuts;
* 1× M3×8;
* 2–4× M1.4×6 self-tapping screws.

These are all in the Freenove kit. Sheet 3 has the full bill of materials, with the screw standards and where each
screw goes.

## The drawing set

| Sheet | Content |
|---|---|
| 1 | Cover, contents, revisions, status |
| 2 | General arrangement: heights from the floor, axes, key figures |
| 3 | Exploded view, bill of materials, screws and how tight |
| 4–5 | P1 cradle: 6 views, section A-A, camera and sensor hole patterns |
| 6 | P2 yoke: 5 views |
| 7 | P3 mast: 3 views at 1:1, seat and foot details at 2:1 |
| 8 | Camera field of view and sensor beam at tilt −20 / 0 / 30 / 60°; software parameters |
| 9 | Printing: orientation, PETG and PLA settings, after-print steps |
| 10 | Assembly procedure (13 steps) |
| 11 | Measurements to confirm, fit-test coupon, inspection checklist |

The drawings use first-angle (ISO E) projection, mm, and general tolerance ISO 2768-m. FDM holes are discussed on
the sheets.

## How the files are made (and how to change a dimension)

Every dimension lives in `params.py`. After changing one:

```bash
pip install manifold3d trimesh numpy pillow cadquery matplotlib
python3 build.py        # mesh model (manifold3d) -> stl/ (legacy names, used by check.py)
python3 check.py        # 113 checks: fits, no collision over pan ±90 / tilt -20..+60, camera view, software arms
python3 cad.py          # exact B-rep (CadQuery) -> cad/*.step|stl|3mf, and compares it with the checked mesh model
python3 drawings.py     # -> drawings/G7_head_A_v2.1_drawings.pdf  (--png: one picture per sheet)
```

`cad.py` builds the same parts as `build.py` from the same parameters. It stops with an error if the two differ by
more than 1 % in volume; today they differ by 0.00–0.04 %, which is the 64-segment circles of the mesh. Every
dimension on the drawings is computed from the parameters, none is typed in by hand.

## What changed from v1 (round 4, `../head_mount/`)

* **Option A only:** the team chose the sensor on the cradle. Option B (sensor on the pan stage) stays in
  `../head_mount/`.
* **Exact CAD** (STEP) instead of meshes only, plus a full drawing set, bill of materials, printing and assembly
  procedures, and an inspection list.
* **No change to the checked geometry.** I tried screw bosses for the HC-SR04 on the front face, but they broke
  the flat printing face of the cradle, so I removed them. The M1.4×6 screw bites 2.4 mm into the plate and its
  tip comes out about 2 mm at the front. That is normal and enough for an 8.7 g sensor.

## v2.1 (2026-11-27)

The lens window is now 13.5 wide × 15.75 high: it reaches 9.0 mm above the optical axis instead of 6.75. The real
lens centre is probably 1 to 1.5 mm above the camera hole row nearest the ribbon (estimated from the team's photo,
C11 ≈ 10.5-11 mm instead of 9.5 mm). With the larger window, a 12 mm lens block fits for any offset from 0 to 3 mm,
checked in the model. All other values are unchanged; the 113 checks still pass.

## Things to know (limits)

* **Option A puts the sensor where the camera looks.** At the driving tilt (20–30° down) its beam hits the floor
  (sheet 8). The software raises the head to level to measure an obstacle (the "level head" check, round 6).
* **Mounted 20.7 cm high, the sensor misses low objects.** A box lower than about 10 cm is not in its beam within
  40 cm; the camera's obstacle detector covers that case.
* **The lens optical centre (5.5 mm above the board) is an estimate.** Its error, about ±0.2 mm, goes into
  `cam_lens_arm_cm`. Smart calibration measures the rest.
* **Three values are still guesses:** the height of the acrylic plate (50 mm), the horn height above the servo
  tabs (15.4 mm) and the M3 hole spacing (29 mm). The horn height matters most. Until they are measured, the lens
  can be a few mm off 180 mm and the tilt cheek can rub. The fit test and the measurement list (sheet 11) exist
  for this.
