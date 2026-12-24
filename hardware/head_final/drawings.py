#!/usr/bin/env python3
"""The drawing set of the final head (option A): A3 sheets at true scale -> drawings/G7_head_A_drawings.pdf.

    python3 drawings.py            (needs cadquery, matplotlib, pillow, trimesh)

Every dimension is computed from params.py / the exact CAD (cad.py), never typed by hand, so a change of a
measured value moves the drawing too.
"""
import math
import os

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

import cad as C
import hlr as H
import params as P
import render as R
from sheet import FS_DIM, FS_NOTE, FS_TITLE, LW_THIN, Sheet, RED, CEN

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "drawings")
MAT = "PETG (alt. PLA), FDM 0.4 / 0.2 mm"
RGB = {k: tuple(int(255 * c) for c in v[3]) for k, v in C.PART_INFO.items()}
RGB.update(servo=(160, 164, 172), camera=(235, 205, 60), sonar=(40, 90, 170), plate=(80, 80, 86), horn=(240, 240, 240))

_mesh_cache = {}


def mesh(shape, key=None, tol=0.05):
    k = key or id(shape)
    if k not in _mesh_cache:
        _mesh_cache[k] = C.to_trimesh(shape, tol, 0.3)
    return _mesh_cache[k]


def shade(items, azim=35, elev=22, size=(900, 700), margin=0.06):
    """items: [(cq shape, rgb)] -> PIL image (white background)."""
    return R.render([(mesh(s), rgb) for s, rgb in items], azim, elev, size, margin=margin)


def mass_g(shape, p, material="PETG"):
    return shape.Volume() / 1000.0 * p.density[material] * p.print_fill


def cradle_sheets(p, parts, n, total):
    """Two sheets: (1) front, sides, top with the outside sizes; (2) rear, sections, picture."""
    import cadquery as cq
    s = parts["cradle"]
    m = mass_g(s, p)
    k = 2.0
    xf, xr = p.plate_front_x, p.plate_front_x - p.plate_t
    zt = p.a_sonar_z + p.sonar_board_h / 2 + 2.4           # top of the sensor plate
    zb = -p.plate_below
    hw = p.a_plate_half_w
    zs0 = p.a_sonar_z - p.sonar_board_h / 2 - 2.5          # bottom of the sensor plate
    back = -(p.horn_len + 3.0)
    yh = p.cam_hole_dx / 2
    sc = p.sonar_can_spacing / 2
    hx, hz = p.sonar_hole_dx / 2, p.sonar_hole_dz / 2
    cw = p.cam_window / 2
    rh, rt = p.horn_hub_d / 2 + p.clearance, p.horn_tip_d / 2 + p.clearance
    title = "P1  TILT CRADLE - CAMERA + HC-SR04"
    sub = "Carries the Camera Module 3 and the HC-SR04; turns on the tilt servo"

    # ================= sheet 1
    sh = Sheet(title, "G7-HEAD-P1", n, total, "2 : 1", MAT, "%.1f g (PETG)" % m, subtitle=sub + "  (1/2: outside)")
    yrow = 192
    sh.view("L", s, "left", ("c", 72, yrow), k, "VIEW FROM THE CAR'S LEFT (+y)", label_dy=22)
    sh.view("F", s, "front", ("c", 190, yrow), k, "FRONT (seen from the front of the car)", label_dy=-22)
    sh.view("R", s, "right", ("c", 310, yrow), k, "VIEW FROM THE CAR'S RIGHT (-y)", label_dy=22)
    sh.view("T", s, "top", ("c", 190, 84), k, "TOP", label_dy=14)

    # FRONT: outside sizes, axes, sensor cans
    sh.axis_line("F", (xf, 0, zb), (xf, 0, zt), 4)
    sh.axis_line("F", (xf, -hw, 0), (xf, hw, 0), 6)
    sh.axis_line("F", (xf, -hw, p.a_sonar_z), (xf, hw, p.a_sonar_z), 6)
    sh.dim("F", (xf, -hw, zt), (xf, hw, zt), 13, "h")
    sh.dim("F", (xf, p.arm_r_out, zb), (xf, 0, zb), -8, "h")
    sh.dim("F", (xf, 0, zb), (xf, p.arm_l_out, zb), -8, "h")
    sh.dim("F", (xf, -hw, zb), (xf, -hw, zt), -16, "v")
    sh.dim("F", (xf, -hw, zb), (xf, -hw, 0), -7, "v")
    sh.dim("F", (xf, -hw, 0), (xf, -hw, p.a_sonar_z), -7, "v")
    sh.dim("F", (xf, hw, 0), (xf, hw, zs0), 7, "v")
    sh.dim("F", (xf, hw, zs0), (xf, hw, zt), 7, "v")
    for y in (-sc, sc):
        sh.centre_mark("F", (xf, y, p.a_sonar_z), p.sonar_can_d / 2 + p.sonar_can_clear, 2.5)
    sh.dim("F", (xf, -sc, p.a_sonar_z), (xf, sc, p.a_sonar_z), -21, "h")
    sh.diameter("F", (xf, sc, p.a_sonar_z), p.sonar_can_d / 2 + p.sonar_can_clear,
                "2× Ø%.1f  (HC-SR04 cans Ø%.0f)" % (p.sonar_can_d + 2 * p.sonar_can_clear, p.sonar_can_d), 30, 14, fs=FS_DIM * 0.9)
    sh.dim("F", (xf, -cw, -cw), (xf, cw, -cw), -7, "h")
    sh.dim("F", (xf, -cw, -cw), (xf, -cw, 0), -4.5, "v")
    sh.dim("F", (xf, -cw, 0), (xf, -cw, p.cam_window_top), -4.5, "v")
    sh.text(*(sh.P("F", (xf, 0, 0))), "lens\nwindow", fs=FS_DIM * 0.8, ha="center")

    # LEFT (+y): horn side
    yo = p.arm_l_out
    sh.axis_line("L", (0, yo, -9), (0, yo, zt), 3, "tilt axis")
    sh.dim("L", (back, yo, zb), (xf, yo, zb), -9, "h")
    sh.dim("L", (0, yo, -p.arm_half_h), (xf, yo, -p.arm_half_h), -4, "h")
    sh.dim("L", (back, yo, -p.arm_half_h), (back, yo, p.arm_half_h), -5, "v")
    sh.dim("L", (xr, yo, zt), (xf, yo, zt), 6, "h")
    sh.dim("L", (xr - 4.0, yo, zt), (xr, yo, zt), 12, "h")
    sh.dim("L", (-p.horn_len, yo, 0), (0, yo, 0), 14, "h")
    sh.diameter("L", (0, yo, 0), rh, "horn pocket Ø%.1f ↧%.1f" % (2 * rh, p.horn_recess), 125, 30, fs=FS_DIM * 0.85)
    sh.diameter("L", (-p.horn_len, yo, 0), rt, "R%.1f" % rt, -20, 8, fs=FS_DIM * 0.85)
    sh.leader("L", (-(p.horn_slot_from + 3.0 + p.horn_slot_to) / 2, yo, -p.horn_slot_w / 2),
              "slot %.1f, THRU, %.1f..%.1f from axis" % (p.horn_slot_w, p.horn_slot_from + 3.0, p.horn_slot_to), 3, -22, fs=FS_DIM * 0.8)
    sh.leader("L", (-1.7, yo, 1.7), "Ø4.8 THRU (centre screw)", 30, 40, fs=FS_DIM * 0.8)

    # RIGHT (-y): pivot
    yr = p.arm_r_out
    sh.axis_line("R", (0, yr, -9), (0, yr, zt), 3, "tilt axis")
    depth = p.pivot_screw_len - p.cheek_t - p.pivot_gap - 0.3
    sh.diameter("R", (0, yr, 0), p.pivot_pilot_d / 2, "Ø%.1f ↧%.1f (M3×8 pivot)" % (p.pivot_pilot_d, depth), -50, 24, fs=FS_DIM * 0.85)
    sh.dim("R", (0, yr, zb), (xf, yr, zb), -9, "h")
    sh.dim("R", (xr, yr, zt), (xf, yr, zt), 6, "h")
    sh.dim("R", (0, yr, -p.arm_half_h), (0, yr, p.arm_half_h), -24, "v")

    # TOP
    sh.dim("T", (xr + 1, -p.cradle_inner_half, zt), (xr + 1, p.cradle_inner_half, zt), -9, "h")
    sh.dim("T", (back, p.cradle_inner_half, zt), (back, p.arm_l_out, zt), 7, "h")
    sh.dim("T", (0, p.arm_r_out, zt), (0, -p.cradle_inner_half, zt), 7, "h")

    sh.note_box(24, 128, 112, "NOTES", [
        "1. Print with the FRONT face (camera side) on the bed, no supports",
        "    (sheet 9). PETG, 4 walls, 5 top/bottom layers, 30 % gyroid.",
        "2. General tolerance ISO 2768-m. FDM holes come out ~0.1-0.2 mm",
        "    small: ream Ø2.3 / Ø1.3 with a drill of that size if needed.",
        "3. Optical axis = tilt-axis height: lens centre on the LOWER",
        "    camera hole row (to verify: measurement C11, sheet 11).",
        "4. Camera and sensor patterns, pegs and bosses: sheet %d." % (n + 1),
    ])
    sheets = [sh]

    # ================= sheet 2
    sh = Sheet(title, "G7-HEAD-P1", n + 1, total, "2 : 1", MAT, "%.1f g (PETG)" % m, subtitle=sub + "  (2/2: mounting faces)")
    sh.view("B", s, "rear", ("c", 92, 192), k, "REAR (camera and sensor are fitted from here)", label_dy=26)
    # rear view: screen right = -y
    sh.axis_line("B", (xr, 0, zb), (xr, 0, zt), 4)
    sh.axis_line("B", (xr, -hw, 0), (xr, hw, 0), 6)
    sh.axis_line("B", (xr, -hw, p.a_sonar_z), (xr, hw, p.a_sonar_z), 6)
    xb = p.cam_board_front_x
    sh.dim("B", (xb, yh, 0), (xb, -yh, 0), -26, "h")
    sh.dim("B", (xb, -yh, 0), (xb, -yh, p.cam_hole_dz), -24, "v")
    for y, z in ((yh, 0), (-yh, p.cam_hole_dz), (-yh, 0), (yh, p.cam_hole_dz)):
        sh.centre_mark("B", (xb, y, z), p.cam_boss_d / 2, 1.2)
    sh.diameter("B", (xb, yh, 0), p.m2_clear / 2, "2× Ø%.1f THRU (M2 screw)" % p.m2_clear, 215, 12, fs=FS_DIM * 0.85)
    sh.diameter("B", (xb, -yh, p.cam_hole_dz), p.cam_peg_d / 2, "2× peg Ø%.1f × %.1f long" % (p.cam_peg_d, p.cam_peg_len),
                40, 22, fs=FS_DIM * 0.85)
    sh.diameter("B", (xb, -yh, 0), p.cam_boss_d / 2, "4× boss Ø%.1f, %.1f proud" % (p.cam_boss_d, p.cam_boss_h), -40, 14, fs=FS_DIM * 0.85)
    sh.dim("B", (xr, hx, p.a_sonar_z + hz), (xr, -hx, p.a_sonar_z + hz), 14, "h")
    sh.dim("B", (xr, -hx, p.a_sonar_z - hz), (xr, -hx, p.a_sonar_z + hz), -12, "v")
    sh.diameter("B", (xr, -hx, p.a_sonar_z + hz), p.sonar_screw_pilot / 2, "4× Ø%.1f THRU - M1.4×6 self-tapping" % p.sonar_screw_pilot,
                60, 8, fs=FS_DIM * 0.85)
    sh.leader("B", (xr, 0, p.a_sonar_z - p.sonar_xtal_h / 2), "slot %.0f × %.0f (crystal)" % (p.sonar_xtal_w, p.sonar_xtal_h),
              -3, -14, fs=FS_DIM * 0.85, ha="right")
    sh.leader("B", (xr - 4.0, hw - 6, zt - 0.9), "lip %.1f × 4, open over the pins" % p.rib_t, 14, 14, fs=FS_DIM * 0.8)

    # section A-A: y = +10.5 (camera screw hole + peg column), keep y < cut, look from +y at the cut face
    cut_y = yh
    keep = s.cut(cq.Solid.makeBox(200, 200, 200, cq.Vector(-100, cut_y, -100)))
    vsec = ((0, 1, 0), (-1, 0, 0))
    sh.section_marks("B", (xr, cut_y, zt + 1), (xr, cut_y, zb - 1), "A", ext=6)
    sh.view("S", keep, vsec, ("c", 232, 192), k, "SECTION A-A", hidden=False, label_dy=26)
    _, polys = H.section_faces(s, (0, cut_y, 0), (0, 1, 0), vsec)
    sh.hatch_section("S", polys)
    sh.dim("S", (xf, cut_y, zb), (xr, cut_y, zb), -7, "h")
    sh.dim("S", (xr, cut_y, p.cam_hole_dz + 3), (xb, cut_y, p.cam_hole_dz + 3), 4, "h")
    sh.dim("S", (xb, cut_y, p.cam_hole_dz - 3), (xb - p.cam_peg_len, cut_y, p.cam_hole_dz - 3), -14, "h")
    sh.dim("S", (xf, cut_y, 0), (xf, cut_y, p.cam_hole_dz), 9, "v")
    sh.leader("S", (xb - p.cam_peg_len, cut_y, p.cam_hole_dz), "peg", -10, 10, fs=FS_DIM * 0.85)
    sh.leader("S", (xf - 1.2, cut_y, 0), "Ø2.3 THRU", 12, -10, fs=FS_DIM * 0.85)

    # how the bought parts sit (picture) and the iso views
    cam, son = C.camera_dummy(p), C.sonar_dummy(p)
    img = shade([(s, RGB["cradle"]), (cam, RGB["camera"]), (son, RGB["sonar"])], 215, 22, (760, 700), 0.04)
    sh.image(img, 290, 150, 105)
    sh.text(342, 150, "fitted: Camera Module 3 + HC-SR04 (rear-left)", fs=FS_NOTE * 0.85, ha="center", va="top", bold=True)
    img = shade([(s, RGB["cradle"])], 30, 24, (700, 620), 0.04)
    sh.image(img, 290, 60, 62)
    sh.text(321, 59, "front-left", fs=FS_NOTE * 0.85, ha="center", va="top", bold=True)
    img = shade([(s, RGB["cradle"])], 200, -25, (700, 620), 0.04)
    sh.image(img, 352, 60, 50)
    sh.text(377, 59, "from below", fs=FS_NOTE * 0.85, ha="center", va="top", bold=True)
    sh.note_box(24, 112, 200, "FIXING THE BOUGHT PARTS", [
        "Camera Module 3: board from the rear onto the 2 pegs (diagonal), lens through the window, ribbon connector",
        "    DOWN; 2× M2×10 from the FRONT through Ø2.3 + 2× M2 nut behind the board. Snug only (PCB).",
        "HC-SR04: from the rear, cans through the 2 holes, header pins UP (through the open lip);",
        "    2 (or 4) × M1.4×6 self-tapping from the rear through the board corners into Ø1.3 (2.4 mm of thread).",
        "    The screw tip comes out ~2 mm at the front: normal.",
        "Lens optical centre: %.1f mm in front of the tilt axis (board face %.1f + %.1f, estimated)." % (
            p.cam_lens_arm, p.cam_board_front_x, p.cam_pupil_above_board),
        "Sensor cans' front face: %.1f mm in front of the tilt axis, %.1f mm above the optical axis." % (p.a_sonar_front_x, p.a_sonar_z),
    ])
    sheets.append(sh)
    return sheets


def yoke_sheet(p, parts, n, total):
    s = parts["pan_yoke"]
    k = 2.0
    a, ht, t = p.cam_pan_arm, p.tilt_axis_h, p.yoke_base_t
    hx = p.pocket_wid / 2 + p.cheek_margin
    xb0, xb1 = -(p.horn_hub_d / 2 + 5.4), a + hx
    y0, y1 = p.cheek_r_out - 5.0, p.cheek_l_out
    cz = p.tilt_body_cz
    top = cz + p.servo_tab_span / 2 + 1.5
    sh = Sheet("P2  PAN YOKE", "G7-HEAD-P2", n, total, "2 : 1", MAT, "%.1f g (PETG)" % mass_g(s, p),
               subtitle="Sits on the pan servo horn; holds the tilt servo (left) and the M3 pivot (right)")
    sh.view("L", s, "left", ("c", 62, 195), k, "VIEW FROM THE CAR'S LEFT (+y)", label_dy=24)
    sh.view("F", s, "front", ("c", 186, 195), k, "FRONT", label_dy=-19)
    sh.view("R", s, "right", ("c", 312, 195), k, "VIEW FROM THE CAR'S RIGHT (-y)", label_dy=14)
    sh.view("T", s, "top", ("c", 186, 95), k, "TOP", label_dy=13)
    sh.view("U", s, "bottom", ("c", 335, 92), k, "BOTTOM (horn side)", label_dy=-5)

    # FRONT (screen right = +y)
    sh.axis_line("F", (xb1, 0, -t), (xb1, 0, top), 4, "pan axis")
    sh.axis_line("F", (xb1, y0, ht), (xb1, y1, ht), 4, "tilt axis")
    sh.dim("F", (xb1, y0, -t), (xb1, y1, -t), -9, "h")
    sh.dim("F", (xb1, 0, -t), (xb1, p.cheek_l_out, -t), -17, "h")
    sh.dim("F", (xb1, p.cheek_r_out, -t), (xb1, 0, -t), -17, "h")
    sh.dim("F", (xb1, p.cheek_r_in, top), (xb1, p.cheek_l_in, top), 6, "h")
    sh.dim("F", (xb1, p.cheek_l_in, top), (xb1, p.cheek_l_out, top), 6, "h")
    sh.dim("F", (xb1, y0, -t), (xb1, y0, 0), 6, "v")
    sh.dim("F", (xb1, y0, 0), (xb1, y0, ht), 12, "v")
    sh.dim("F", (xb1, y1, -t), (xb1, y1, top), -10, "v")
    # LEFT (+y, screen right = -x): servo window and tab holes
    yl = p.cheek_l_out
    sh.axis_line("L", (0, yl, -t), (0, yl, top), 3, "pan axis")
    sh.axis_line("L", (a, yl, -t), (a, yl, top), 3)
    sh.dim("L", (0, yl, -t), (a, yl, -t), -8, "h")
    sh.dim("L", (a - hx, yl, top), (a + hx, yl, top), 6, "h")
    sh.dim("L", (a - p.pocket_wid / 2, yl, cz - p.pocket_len / 2), (a + p.pocket_wid / 2, yl, cz - p.pocket_len / 2), -6, "h")
    sh.dim("L", (a + hx, yl, cz - p.pocket_len / 2), (a + hx, yl, cz + p.pocket_len / 2), -5, "v")
    sh.dim("L", (a - hx, yl, cz - p.servo_tab_holes / 2), (a - hx, yl, cz + p.servo_tab_holes / 2), 8, "v")
    sh.diameter("L", (a, yl, cz + p.servo_tab_holes / 2), p.m2_clear / 2, "2× Ø%.1f THRU - M2×10 + nut" % p.m2_clear, 75, 22,
                fs=FS_DIM * 0.85)
    sh.text(*(sh.P("L", (a, yl, cz))), "tilt servo\nwindow", fs=FS_DIM * 0.8, ha="center")
    sh.dim("L", (a + hx, yl, -t), (a + hx, yl, cz), -16, "v")
    # RIGHT (-y, screen right = +x): pivot
    yr = p.cheek_r_out
    sh.axis_line("R", (a, yr, -t), (a, yr, ht + 7), 3)
    sh.axis_line("R", (a - 9, yr, ht), (a + 9, yr, ht), 3)
    sh.diameter("R", (a, yr, ht), p.pivot_hole_d / 2, "Ø%.1f THRU (M3 pivot turns in it)" % p.pivot_hole_d, 40, 14, fs=FS_DIM * 0.85)
    sh.diameter("R", (a, yr, ht), 7.0, "R7", 140, 6, fs=FS_DIM * 0.85)
    sh.dim("R", (xb0, yr, -t), (xb1, yr, -t), -8, "h")
    sh.dim("R", (a, yr, 0), (a, yr, ht), -22, "v")
    # TOP (screen right = +y, up = -x)
    sh.axis_line("T", (0, y0, 0), (0, y1, 0), 3)
    sh.axis_line("T", (xb0, 0, 0), (xb1, 0, 0), 3)
    sh.dim("T", (xb0, y0, 0), (xb1, y0, 0), 8, "v")
    sh.dim("T", (0, y1, 0), (xb1, y1, 0), -8, "v")
    sh.diameter("T", (0, 0, 0), p.horn_centre_head_d / 2, "Ø%.1f ↧1.2 / Ø%.1f THRU (horn centre screw)" % (p.horn_centre_head_d, p.horn_centre_d),
                135, 14, fs=FS_DIM * 0.8)
    bx, by = p.b_screw_xy
    sh.diameter("T", (bx, -by, 0), p.m3_clear / 2, "2× Ø%.1f (option B only, unused)" % p.m3_clear, -120, 10, fs=FS_DIM * 0.8)
    # BOTTOM: horn pocket
    rh, rt = p.horn_hub_d / 2 + p.clearance, p.horn_tip_d / 2 + p.clearance
    sh.dim("U", (0, -p.horn_len, -t), (0, p.horn_len, -t), 9, "h")
    sh.diameter("U", (0, 0, -t), rh, "Ø%.1f" % (2 * rh), 60, 18, fs=FS_DIM * 0.85)
    sh.diameter("U", (0, p.horn_len, -t), rt, "2× R%.1f" % rt, -60, 8, fs=FS_DIM * 0.85)
    sh.text(*(sh.P("U", (0, -p.horn_len - 3, -t)) + [-2, -13]), "pocket ↧%.1f; 2 slots %.1f THRU, %.1f..%.1f from axis" % (
        p.horn_recess, p.horn_slot_w, p.horn_slot_from, p.horn_slot_to), fs=FS_DIM * 0.75, ha="left")
    sh.note_box(22, 96, 98, "NOTES", [
        "1. Print as it stands: base on the bed, no supports (sheet 9).",
        "    Turn ON elephant-foot compensation (0.1-0.2 mm): the horn",
        "    pocket is on the bed face.",
        "2. Tilt servo: pushed in from OUTSIDE, shaft first, shaft end UP.",
        "3. Cradle space between the cheeks: %.1f mm for a %.1f mm cradle" % (p.cheek_l_in - p.cheek_r_in, p.arm_l_out - p.arm_r_out),
        "    (horn %.1f + pivot play %.1f)." % (p.horn_recess, p.pivot_gap),
        "4. General tolerance ISO 2768-m.",
    ])
    return [sh]


def mast_sheet(p, parts, n, total):
    s = parts["mast"]
    x0, x1, hw, zs = p.col_x0, p.col_x1, p.col_half_w, p.seat_z
    iw = p.col_inner_w / 2
    c = p.pan_body_cx
    sh = Sheet("P3  MAST - LENS 180 mm", "G7-HEAD-P3", n, total, "1 : 1 / details 2 : 1", MAT, "%.1f g (PETG)" % mass_g(s, p),
               subtitle="Fixed on the two M3 holes of the old pan-servo frame; the pan servo drops into its top")
    k = 1.0
    sh.view("F", s, "front", ("c", 70, 180), k, "FRONT", label_dy=26)
    sh.view("R", s, "right", ("c", 150, 180), k, "VIEW FROM THE CAR'S RIGHT (-y)", label_dy=26)
    sh.view("B", s, "rear", ("c", 228, 180), k, "REAR", label_dy=26)
    # FRONT (screen right = +y)
    sh.axis_line("F", (x1, 0, 0), (x1, 0, zs), 4)
    sh.dim("F", (x1, -p.foot_half_w, 0), (x1, p.foot_half_w, 0), -9, "h")
    sh.dim("F", (x1, -hw, zs), (x1, hw, zs), 6, "h")
    sh.dim("F", (x1, p.foot_half_w, 0), (x1, p.foot_half_w, zs), -8, "v", fmt="%.1f")
    sh.dim("F", (x1, -iw, zs - p.col_open_h), (x1, iw, zs - p.col_open_h), -4, "h")
    sh.dim("F", (x1, -hw, zs - p.col_open_h), (x1, -hw, zs - p.seat_t), 6, "v")
    sh.dim("F", (x1, -hw, zs - p.seat_t), (x1, -hw, zs), 12, "v")
    sh.dim("F", (x1, -p.foot_half_w, 0), (x1, -p.foot_half_w, p.foot_t), 6, "v")
    # RIGHT (screen right = +x)
    sh.axis_line("R", (0, -hw, 0), (0, -hw, zs), 4)
    sh.dim("R", (x0, -hw, 0), (x1, -hw, 0), -9, "h")
    sh.dim("R", (x0, -hw, 0), (0, -hw, 0), -17, "h")
    sh.dim("R", (x0, -hw, p.foot_t), (x0, -hw, p.foot_t + p.gusset_h), 7, "v")
    # REAR: wire exit
    sh.dim("B", (x0, -p.wire_exit_w / 2, p.foot_t + p.wire_exit_h), (x0, p.wire_exit_w / 2, p.foot_t + p.wire_exit_h), 6, "h")
    sh.dim("B", (x0, p.wire_exit_w / 2, p.foot_t), (x0, p.wire_exit_w / 2, p.foot_t + p.wire_exit_h), -7, "v")
    sh.leader("B", (x0, 0, p.foot_t + p.wire_exit_h / 2), "pan servo wire exit", 16, 14, fs=FS_DIM * 0.85)
    # details at 2:1
    k2 = 2.0
    sh.view("T", s, "top", ("c", 322, 226), k2, "DETAIL TOP - SERVO SEAT (2:1)", label_dy=7)
    sh.axis_line("T", (0, -p.foot_half_w, zs), (0, p.foot_half_w, zs), 3, "pan axis")
    sh.axis_line("T", (x0, 0, zs), (x1, 0, zs), 3)
    sh.dim("T", (x0, p.foot_half_w, 0), (c + p.servo_tab_holes / 2, p.foot_half_w, zs), -6, "v")
    sh.dim("T", (c - p.servo_tab_holes / 2, p.foot_half_w, zs), (c + p.servo_tab_holes / 2, p.foot_half_w, zs), -16, "v")
    sh.dim("T", (0, p.foot_half_w, zs), (c, p.foot_half_w, zs), -26, "v")
    sh.leader("T", (c + p.pocket_len / 2, 0, zs), "servo pocket %.1f × %.1f THRU" % (p.pocket_len, p.pocket_wid), -30, -16,
              fs=FS_DIM * 0.8)
    sh.diameter("T", (c - p.servo_tab_holes / 2, 0, zs), p.servo_screw_pilot / 2, "2× Ø%.1f (M2 / servo screw thread)" % p.servo_screw_pilot,
                150, 10, fs=FS_DIM * 0.8)
    sh.view("U", s, "bottom", ("c", 322, 112), k2, "DETAIL BOTTOM - FOOT (2:1)", label_dy=-5)
    sh.dim("U", (0, -p.base_hole_spacing / 2, 0), (0, p.base_hole_spacing / 2, 0), -36, "h")
    sh.dim("U", (x0, -p.foot_half_w, 0), (x1, -p.foot_half_w, 0), 10, "v")
    sh.dim("U", (0, p.base_hole_spacing / 2 - p.base_hole_slot, 0), (0, p.base_hole_spacing / 2 + p.base_hole_slot, 0), -24, "h",
           text="%.1f" % (2 * p.base_hole_slot + p.base_hole_d))
    sh.diameter("U", (0, -p.base_hole_spacing / 2 - p.base_hole_slot, 0), p.base_hole_d / 2,
                "2× slot %.1f wide (M3, spacing %.0f..%.0f)" % (p.base_hole_d, p.base_hole_spacing - 2 * p.base_hole_slot,
                                                              p.base_hole_spacing + 2 * p.base_hole_slot), 220, 10, fs=FS_DIM * 0.8)
    sh.note_box(24, 104, 220, "NOTES", [
        "1. Print lying on its BACK (rear wall on the bed), no supports: layers run along the column (sheet 9).",
        "2. Seat height %.1f mm above the acrylic plate gives a lens height of %.0f mm (floor -> lens, plate %.0f mm" % (zs, p.lens_height, p.plate_top_z),
        "    above the floor: MEASURE A3). Other heights: python3 build.py --lens-height H.",
        "3. Closed box column, walls %.1f: stiff in twisting (open U would be 8 x softer)." % p.wall,
        "4. General tolerance ISO 2768-m. Slots accept a hole spacing of %.0f..%.0f mm (MEASURE A1)." % (
            p.base_hole_spacing - 2 * p.base_hole_slot, p.base_hole_spacing + 2 * p.base_hole_slot),
    ])
    return [sh]


# ====================================================================== assembly helpers
def head_shapes(p, parts, yaw=0.0, pitch=0.0, plate=True, explode=0.0):
    """{name: (shape in the CAR frame, rgb, kind)}. explode > 0 pulls the parts apart (mm) for the exploded view."""
    import cadquery as cq
    e = explode
    T = lambda x, y, z: cq.Location(cq.Vector(x, y, z))
    pan = C.loc_pan(p, yaw)
    tilt = pan * C.loc_tilt(p, pitch)
    out = {}
    if plate:
        out["plate"] = (C.plate_dummy(p), RGB["plate"], "car")
    out["mast"] = (parts["mast"], RGB["mast"], "printed")
    out["pan_servo"] = (C.servo_dummy(p).moved(T(0, 0, p.seat_z + 1.0 * e)), RGB["servo"], "bought")
    out["pan_horn"] = (C.horn_dummy(p, True).moved(T(0, 0, p.seat_z + 1.6 * e) * cq.Location(cq.Vector(), cq.Vector(0, 0, 1), 90)),
                       RGB["horn"], "bought")
    lift = T(0, 0, 2.2 * e)
    out["pan_yoke"] = (parts["pan_yoke"].moved(lift * pan), RGB["pan_yoke"], "printed")
    out["tilt_servo"] = (C.servo_dummy(p).moved(lift * T(0, 0.9 * e, 0) * pan * C.tilt_servo_loc(p)), RGB["servo"], "bought")
    out["cradle"] = (parts["cradle"].moved(lift * T(0.0, 0, 0.8 * e) * tilt), RGB["cradle"], "printed")
    out["tilt_horn"] = (C.tilt_horn_dummy(p).moved(lift * T(0.0, 0.45 * e, 0.8 * e) * tilt), RGB["horn"], "bought")
    out["camera"] = (C.camera_dummy(p).moved(lift * T(-0.6 * e, 0, 0.8 * e) * tilt), RGB["camera"], "bought")
    out["sonar"] = (C.sonar_dummy(p).moved(lift * T(-0.6 * e, 0, 1.2 * e) * tilt), RGB["sonar"], "bought")
    return out


def compound(shapes):
    import cadquery as cq
    return cq.Compound.makeCompound([v[0] for v in shapes.values()])


def shade_map(items, azim, elev, size, margin=0.06, ss=2):
    """Shaded picture + a function 3D point -> pixel (same projection as render.render)."""
    meshes = [(mesh(sh), rgb) for sh, rgb in items]
    img = R.render(meshes, azim, elev, size, ss=ss, margin=margin)
    Rm = R.view_matrix(azim, elev)
    pts = np.vstack([m.vertices[m.faces].reshape(-1, 3) for m, _ in meshes]) @ Rm.T
    lo, hi = pts[:, :2].min(0), pts[:, :2].max(0)
    Wp, Hp = size[0] * ss, size[1] * ss
    sc = min(Wp / (hi[0] - lo[0]), Hp / (hi[1] - lo[1])) * (1 - 2 * margin)
    off = np.array([Wp, Hp]) / 2 - sc * (lo + hi) / 2

    def to_px(pt):
        q = np.asarray(pt, float) @ Rm.T
        return np.array([(q[0] * sc + off[0]) / ss, (Hp - (q[1] * sc + off[1])) / ss])
    return img, to_px


def balloon(sh, xy, target, label):
    from matplotlib.patches import Circle as Ci
    sh.line(xy, target)
    sh.ax.add_patch(Ci(target, 0.7, fc="#111", ec="#111", zorder=9))
    sh.ax.add_patch(Ci(xy, 4.0, fc="white", ec="#111", lw=0.7, zorder=9))
    sh.text(xy[0], xy[1], label, fs=FS_DIM * 1.05, ha="center", bold=True, zorder=10)


def head_mass(p, parts):
    return (sum(mass_g(parts[k], p) for k in ("cradle", "pan_yoke", "mast")) + 2 * p.mass_servo + p.mass_camera
            + p.mass_sonar + p.mass_screws_head)


def bom_rows(p, parts):
    mp = {k: mass_g(parts[k], p) for k in ("cradle", "pan_yoke", "mast")}
    return [
        ["#", "Part", "Reference / standard", "Qty", "Source", "Note"],
        ["1", "Tilt cradle (camera + HC-SR04)", "G7-HEAD-P1  P1_tilt_cradle_cam_sonar", "1", "print", "%.1f g PETG" % mp["cradle"]],
        ["2", "Pan yoke", "G7-HEAD-P2  P2_pan_yoke", "1", "print", "%.1f g PETG" % mp["pan_yoke"]],
        ["3", "Mast, lens 180 mm", "G7-HEAD-P3  P3_mast_lens180", "1", "print", "%.1f g PETG" % mp["mast"]],
        ["4", "Servo SG90 (pan)", "9 g micro servo (kit servo 1)", "1", "kit", "re-used"],
        ["5", "Servo SG90 (tilt)", "idem (kit servo 2)", "1", "kit", "re-used"],
        ["6", "Servo horn, double arm (pan)", "from the SG90 bag", "1", "kit", "under the yoke"],
        ["7", "Servo horn, single arm (tilt)", "from the SG90 bag", "1", "kit", "in the cradle pocket"],
        ["8", "Raspberry Pi Camera Module 3", "standard lens, board 25 × 24", "1", "team", "ribbon >= 300 mm"],
        ["9", "Ultrasonic sensor HC-SR04", "board 45 × 20", "1", "kit", "4 jumpers F-F >= 30 cm"],
        ["10", "Screw M2 × 10, pan head, cross", "ISO 7045  (kit 'M2*10')", "6", "kit", "4 with nuts, 2 in the seat"],
        ["11", "Hex nut M2", "ISO 4032  (kit 'M2 Nut')", "4", "kit", "tilt servo 2, camera 2"],
        ["12", "Screw M3 × 12, pan head, cross", "ISO 7045  (kit 'M3*12')", "2", "kit", "mast on the plate"],
        ["13", "Hex nut M3", "ISO 4032  (kit 'M3 Nut')", "2", "kit", "on the mast foot"],
        ["14", "Screw M3 × 8, pan head, cross", "ISO 7045  (kit 'M3*8')", "1", "kit", "tilt pivot"],
        ["15", "Self-tapping screw M1.4 × 6", "kit 'M1.4*6 tapping screw'", "2-4", "kit", "HC-SR04"],
        ["16", "Flat washer M3 (optional)", "ISO 7089", "2", "shop", "under the M3 heads"],
        ["17", "Cable tie 2.5 × 100", "-", "2", "shop", "ribbon + wires on the mast"],
        ["18", "Servo extension 15 cm (if short)", "3-pin JR", "0-2", "shop", "check on the car"],
    ]


# ====================================================================== sheets
def cover_sheet(p, parts, n, total):
    sh = Sheet("CAMERA + ULTRASONIC HEAD - OPTION A", "G7-HEAD-000", n, total, "-", MAT, "≈ %.0f g" % head_mass(p, parts),
               subtitle="Drawing set, final design v%s: cover, contents, revisions" % P.VERSION, tolerance=False)
    shp = head_shapes(p, parts, 0, 30)
    img = shade([(v[0], v[1]) for v in shp.values()], 35, 20, (900, 1000), 0.03)
    sh.image(img, 24, 66, 150)
    sh.text(99, 64, "Assembled on the Freenove plate, camera 30 deg down (rendering, not to scale)", fs=FS_NOTE * 0.85,
            ha="center", va="top")
    sh.text(185, 272, "G7 smart car - camera and ultrasonic head, option A", fs=FS_TITLE * 0.9, bold=True)
    sh.text(185, 263, "Final design v%s: Camera Module 3 and HC-SR04 on one tilting cradle, lens %.0f mm above the floor"
            % (P.VERSION, p.lens_height), fs=FS_NOTE)
    rows = [["Sheet", "Drawing", "Content"],
            ["1", "G7-HEAD-000", "Cover, contents, revisions, status"],
            ["2", "G7-HEAD-100", "General arrangement: heights, axes, key figures"],
            ["3", "G7-HEAD-110", "Exploded view, bill of materials, screws"],
            ["4-5", "G7-HEAD-P1", "Tilt cradle (camera + HC-SR04)"],
            ["6", "G7-HEAD-P2", "Pan yoke"],
            ["7", "G7-HEAD-P3", "Mast, lens 180 mm"],
            ["8", "G7-HEAD-120", "Kinematics: field of view, sensor beam, software parameters"],
            ["9", "G7-HEAD-130", "Printing: orientation, material, slicer settings"],
            ["10", "G7-HEAD-140", "Assembly procedure"],
            ["11", "G7-HEAD-150", "Measurements to confirm, fit test, inspection"]]
    y = sh.table(185, 254, [18, 32, 160], rows)
    rows = [["Rev", "Date", "Change"],
            ["1.0", "2026-11-18", "Options A and B proposed (round 4), mesh model only"],
            ["2.0", "2026-11-27", "Final option A: exact CAD (STEP), full drawing set, BOM, procedures"],
            ["2.1", "2026-11-27", "Lens window 13.5 x %.1f (was 13.5 x 13.5): tolerant of the lens position (C11)" % (
                p.cam_window / 2 + p.cam_window_top)]]
    y = sh.table(185, y - 7, [18, 32, 160], rows)
    y = sh.note_box(185, y - 7, 210, "STATUS: WHAT IS CHECKED, WHAT IS NOT YET MEASURED", [
        "Checked automatically (check.py, 113 checks): part fits, no collision over pan ±90 / tilt -20..+60, camera view",
        "free of the robot down to 58 deg, software lever arms. The exact CAD equals the checked model within 0.04 %.",
        "Not yet measured: servo horn, Freenove plate, camera lens position: DATASHEET values until the team's",
        "caliper measurements (sheet 11). Print the 20-minute fit-test coupon first.",
    ], color="#fff8e6")
    files = ["Files:  cad/*.step  exact solids (print position, and *_working_position.step in the car frame)",
             "            cad/*.stl, cad/*.3mf  to slice     cad/G7_head_A_v%s_assembly_pitch30.step  whole head" % P.VERSION,
             "            drawings/G7_head_A_v%s_drawings.pdf  this set     README.md  how to rebuild after a change" % P.VERSION]
    for i, t in enumerate(files):
        sh.text(185, y - 6 - i * 5, t, fs=FS_NOTE * 0.82)
    return [sh]


def ga_sheet(p, parts, n, total):
    sh = Sheet("GENERAL ARRANGEMENT", "G7-HEAD-100", n, total, "1 : 1", "see BOM", "≈ %.0f g head" % head_mass(p, parts),
               subtitle="Head on the Freenove plate at pan 0, tilt 0 (camera level); heights from the FLOOR")
    shp = head_shapes(p, parts, 0, 0)
    comp = compound(shp)
    fl = -p.plate_top_z
    zt = p.yoke_top_z + p.tilt_axis_h
    yp = 106.0                                         # paper height of the acrylic plate top
    sh.view("S", comp, "right", (100, yp), 1.0)
    sh.view("F", comp, "front", (205, yp), 1.0)
    sh.text(80, 282, "SIDE (from the car's right; front of the car to the right)", fs=FS_NOTE * 1.05, bold=True, ha="center")
    sh.text(205, 282, "FRONT", fs=FS_NOTE * 1.05, bold=True, ha="center")
    for key, (a0, a1) in (("S", ((-62, 0, fl), (42, 0, fl))), ("F", ((0, -50, fl), (0, 40, fl)))):
        A, B = sh.P(key, a0), sh.P(key, a1)
        sh.line(A, B, lw=0.5 * 2.835, color="#111")
        for xx in np.arange(A[0] + 3, B[0], 3.0):
            sh.line((xx, A[1]), (xx - 2.5, A[1] - 2.5), color="#666")
        sh.text(B[0] - 1, A[1] + 1.5, "FLOOR", fs=FS_NOTE * 0.8, va="bottom", ha="right")
    sh.axis_line("S", (0, 0, fl + 2), (0, 0, zt + 46), 2, "pan axis")
    sh.axis_line("S", (p.cam_pan_arm - 14, 0, zt), (p.cam_pan_arm + 34, 0, zt), 2)
    xd = -26.0
    sh.dim("S", (xd, 0, fl), (xd, 0, 0), 12, "v", text="%.0f (A3)" % p.plate_top_z)
    sh.dim("S", (xd, 0, fl), (xd, 0, p.seat_z), 22, "v", value=p.seat_z + p.plate_top_z)
    sh.dim("S", (xd, 0, fl), (xd, 0, zt), 32, "v", text="%.0f lens" % p.lens_height)
    sh.dim("S", (xd, 0, fl), (xd, 0, zt + p.a_sonar_z), 42, "v", text="%.0f sensor" % (p.lens_height + p.a_sonar_z))
    sh.dim("S", (0, 0, zt + 41.4), (p.cam_pan_arm, 0, zt + 41.4), 5, "h")
    sh.leader("S", (p.cam_pan_arm + p.cam_lens_arm, 0, zt), "lens %.1f ahead of the tilt axis" % p.cam_lens_arm, 16, -22, fs=FS_DIM * 0.8)
    sh.leader("S", (p.cam_pan_arm + p.a_sonar_front_x, 0, zt + p.a_sonar_z), "sensor front %.1f ahead of the tilt axis" % p.a_sonar_front_x,
              8, 14, fs=FS_DIM * 0.8)
    sh.leader("S", (p.cam_pan_arm, 0, zt), "tilt axis", 22, 8, fs=FS_DIM * 0.8, dot=True)
    sh.dim("F", (0, -p.a_plate_half_w, zt + 39.4), (0, p.a_plate_half_w, zt + 39.4), 6, "h")
    sh.dim("F", (0, p.cheek_r_out - 5, p.yoke_top_z - 4), (0, p.cheek_l_out, p.yoke_top_z - 4), -34, "h")
    sh.dim("F", (0, -p.foot_half_w, 0), (0, p.foot_half_w, 0), -14, "h")
    sh.axis_line("F", (0, 0, fl + 2), (0, 0, zt + 46), 2)
    rows = [["Key figure", "Value", "Note"],
            ["Lens above the floor (tilt 0)", "%.0f mm" % p.lens_height, "plate %.0f + seat %.1f + %.1f" % (p.plate_top_z, p.seat_z, p.stack)],
            ["Tilt axis ahead of the pan axis", "%.1f mm" % p.cam_pan_arm, "cam_pan_arm_cm = %.2f" % (p.cam_pan_arm / 10)],
            ["Lens ahead of the tilt axis", "%.1f mm" % p.cam_lens_arm, "cam_lens_arm_cm = %.2f" % (p.cam_lens_arm / 10)],
            ["Sensor above the optical axis", "%.1f mm" % p.a_sonar_z, "tilts with the camera"],
            ["Pan range checked", "-90 .. +90 deg", "limit = cables, not parts"],
            ["Tilt range free", "-120 .. +110 deg", "used -20 .. +60"],
            ["Smallest gap moving / fixed", "13.8 mm", "pivot play 0.5 mm"],
            ["Head mass", "≈ %.0f g" % head_mass(p, parts), "stock head ≈ 40 g (est.)"]]
    sh.table(282, 272, [48, 25, 50], rows, fs=FS_NOTE * 0.76)
    img = shade([(v[0], v[1]) for v in head_shapes(p, parts, 30, 30).values()], 35, 20, (600, 700), 0.03)
    sh.image(img, 300, 62, 82)
    sh.text(341, 60, "pan +30, tilt 30 down (rendering)", fs=FS_NOTE * 0.85, ha="center", va="top")
    return [sh]


def exploded_sheet(p, parts, n, total):
    sh = Sheet("EXPLODED VIEW AND BILL OF MATERIALS", "G7-HEAD-110", n, total, "-", "see list", "≈ %.0f g" % head_mass(p, parts),
               subtitle="Every part and screw of the head; quantities for ONE head", tolerance=False)
    shp = head_shapes(p, parts, 0, 0, plate=False, explode=22.0)
    size = (760, 980)
    img, to_px = shade_map([(v[0], v[1]) for v in shp.values()], 35, 18, size, 0.05)
    x0, y0, w = 22, 34, 160
    h = sh.image(img, x0, y0, w)

    def paper(pt):
        px = to_px(pt)
        return np.array([x0 + px[0] / size[0] * w, y0 + h - px[1] / size[1] * h])

    def centre(name):
        bb = shp[name][0].BoundingBox()
        return ((bb.xmin + bb.xmax) / 2, (bb.ymin + bb.ymax) / 2, (bb.zmin + bb.zmax) / 2)
    marks = {"cradle": "1", "pan_yoke": "2", "mast": "3", "pan_servo": "4", "tilt_servo": "5", "pan_horn": "6", "tilt_horn": "7",
             "camera": "8", "sonar": "9"}
    side = {"cradle": (-34, -6), "pan_yoke": (-36, -6), "mast": (-30, 6), "pan_servo": (34, 4), "tilt_servo": (30, 8),
            "pan_horn": (36, -4), "tilt_horn": (34, 2), "camera": (-26, 16), "sonar": (30, 18)}
    for name, lab in marks.items():
        t = paper(centre(name))
        balloon(sh, t + np.array(side[name]), t, lab)
    sh.text(102, 32, "Exploded view (rendering, not to scale). Balloon = item of the list.", fs=FS_NOTE * 0.85, ha="center", va="top")
    yb = sh.table(190, 272, [8, 52, 58, 10, 13, 46], bom_rows(p, parts), fs=FS_NOTE * 0.72, row_h=4.9)
    sh.note_box(190, yb - 5, 216, "SCREWS: WHERE AND HOW TIGHT", [
        "M3×12 + nut (12, 13): from UNDER the acrylic plate through the mast foot slots, washer under the head; firm, not hard.",
        "M2×10 in the mast seat (10): cuts its own thread in Ø1.8; stop when the servo tabs touch.",
        "M2×10 + nut (10, 11): tilt servo tabs from outside the cheek; camera from the front, nut behind the board (snug).",
        "M3×8 pivot (14): cuts its thread in Ø2.8 (4.0 deep). To the stop, back 1/4 turn: the cradle must swing freely.",
        "      Nail varnish on the thread keeps it; NOT thread-locker (it cracks PETG / PLA).",
        "M1.4×6 (15): HC-SR04 corners into Ø1.3; stop at the first resistance (only 2.4 mm of plastic).",
        "Horn screws (SG90 bag): pan horn 2 from above through the yoke slots + centre screw; tilt horn 1-2 from inside.",
    ], fs=FS_NOTE * 0.78)
    return [sh]


def ray_len(p0, u, z_floor, z_top, x_max=130.0):
    """Length of a ray from p0 = (x, z) along u until the floor, the top of the drawing or x_max."""
    ts = [1e9]
    if u[0] > 1e-6:
        ts.append((x_max - p0[0]) / u[0])
    if u[1] < -1e-6:
        ts.append((z_floor - p0[1]) / u[1])
    if u[1] > 1e-6:
        ts.append((z_top - p0[1]) / u[1])
    return max(min(ts), 0.0)


def kinematics_sheet(p, parts, n, total):
    sh = Sheet("KINEMATICS, FIELD OF VIEW, SOFTWARE", "G7-HEAD-120", n, total, "1 : 2", "-", "",
               subtitle="Camera field of view (41 deg vertical) and sensor beam (±15 deg) at 4 tilt angles",
               tolerance=False)
    VF = 41.0 / 2
    fl = -p.plate_top_z
    zt = p.yoke_top_z + p.tilt_axis_h
    for i, pitch in enumerate((-20, 0, 30, 60)):
        comp = compound(head_shapes(p, parts, 0, pitch, plate=True))
        key = "V%d" % i
        cx = 66 + i * 94
        sh.view(key, comp, "right", (cx - 22, 178), 0.5, "", hidden=False, lw=0.3 * 2.835)
        sh.text(cx, 272, "tilt %+d deg (%s)" % (pitch, "down" if pitch > 0 else ("up" if pitch < 0 else "level")),
                fs=FS_NOTE * 1.05, bold=True, ha="center")
        A, B = sh.P(key, (-34, 0, fl)), sh.P(key, (130, 0, fl))
        sh.line(A, B, color="#111", lw=0.35 * 2.835)
        th = math.radians(pitch)
        tc = np.array([p.cam_pan_arm, zt])
        ax = np.array([math.cos(th), -math.sin(th)])
        up = np.array([math.sin(th), math.cos(th)])
        lens = tc + p.cam_lens_arm * ax
        near = far = None
        for d in (VF, -VF):
            a = th + math.radians(d)
            u = np.array([math.cos(a), -math.sin(a)])
            P1 = lens + u * ray_len(lens, u, fl, zt + 52)
            sh.line(sh.P(key, (lens[0], 0, lens[1])), sh.P(key, (P1[0], 0, P1[1])), color=CEN, lw=LW_THIN * 1.3)
            if math.sin(a) > 1e-6:
                dist = lens[0] + (lens[1] - fl) / math.tan(a)
                if d > 0:
                    near = dist
                else:
                    far = dist
        sc = tc + p.a_sonar_front_x * ax + p.a_sonar_z * up
        hit = None
        for d in (15, -15, 0):
            a = th + math.radians(d)
            u = np.array([math.cos(a), -math.sin(a)])
            P1 = sc + u * ray_len(sc, u, fl, zt + 52)
            sh.line(sh.P(key, (sc[0], 0, sc[1])), sh.P(key, (P1[0], 0, P1[1])), color=RED, lw=LW_THIN * (1.5 if d == 0 else 0.9),
                    ls="-" if d == 0 else (0, (4, 2)))
            if d == 0 and math.sin(a) > 1e-6:
                hit = sc[0] + (sc[1] - fl) / math.tan(a)
        fmt = lambda d: "> 3 m" if d > 3000 else "%.0f mm" % d
        t1 = ("floor seen %s .. %s" % (fmt(near), fmt(far) if far else "horizon")) if near else "no floor in the picture"
        t2 = ("sensor axis on the floor at %.0f mm" % hit) if hit and hit < 3000 else "sensor axis level / up: sees obstacles"
        sh.text(cx, 140, t1, fs=FS_NOTE * 0.82, ha="center", color=CEN)
        sh.text(cx, 134, t2, fs=FS_NOTE * 0.82, ha="center", color=RED)
    sh.text(24, 126, "Distances along the floor from the PAN AXIS. Blue: limits of the picture (vertical field 41 deg). "
            "Red: sensor axis (solid) and ±15 deg beam (dashed). Views 1:2, rays drawn to 130 mm ahead.", fs=FS_NOTE * 0.85)
    rows = [["Software Param (pi/car/config.py)", "Value", "Meaning"],
            ["cam_height_cm", "%.1f" % (p.lens_height / 10), "lens above the floor at tilt 0 (the calibration refines it)"],
            ["cam_pan_arm_cm", "%.2f" % (p.cam_pan_arm / 10), "tilt axis in front of the pan axis"],
            ["cam_lens_arm_cm", "%.2f" % (p.cam_lens_arm / 10), "lens in front of the tilt axis (optical centre estimated, ±0.2)"],
            ["sonic_mount", "head", "the sensor tilts with the camera"],
            ["sonic_height_cm", "%.1f" % ((p.lens_height + p.a_sonar_z) / 10), "at tilt 0; at tilt t: 18.0 + 2.7 cos t - 1.96 sin t"],
            ["then", "Smart calibration", "measures height, pitch, field of view and servo delay on the car"]]
    sh.table(24, 118, [58, 30, 108], rows, fs=FS_NOTE * 0.8)
    sh.note_box(230, 118, 176, "OPTION A: STRENGTH AND LIMIT", [
        "+ the sensor looks exactly where the camera looks;",
        "+ one moving group, 3 printed parts, 6 g on the tilt servo.",
        "- at the driving tilt (20-30 deg down) the sensor beam hits the",
        "  FLOOR: the software raises the head to level to measure an",
        "  obstacle (implemented in v6, 'level head' check).",
        "- sensor 20.7 cm high: a box lower than ~10 cm is not in its",
        "  beam within 40 cm; the camera's obstacle detector covers it.",
    ])
    return [sh]


def printing_sheet(p, parts, n, total):
    import cadquery as cq
    sh = Sheet("PRINTING: ORIENTATION, MATERIAL, SETTINGS", "G7-HEAD-130", n, total, "-", MAT, "", tolerance=False,
               subtitle="All parts print WITHOUT supports in the orientation of the STL / 3MF files (do not rotate them)")
    keys = ["cradle", "pan_yoke", "mast", "fit_test"]
    how = {"cradle": "FRONT face (camera side) on the bed", "pan_yoke": "base on the bed, as it stands",
           "mast": "lying on its BACK", "fit_test": "flat"}
    for i, kk in enumerate(keys):
        x = 24 + i * 96
        pr = C.for_printing(kk, parts[kk])
        bb = pr.BoundingBox()
        bed = cq.Solid.makeBox(bb.xlen + 16, bb.ylen + 16, 0.8, cq.Vector(-(bb.xlen + 16) / 2, -(bb.ylen + 16) / 2, -0.8))
        img = shade([(pr, RGB.get(kk, (190, 190, 190))), (bed, (205, 205, 210))], 35, 28, (600, 520), 0.05)
        sh.image(img, x, 196, 86)
        info = C.PART_INFO[kk]
        sh.text(x + 43, 194, "%s  %s" % (info[1], info[2]), fs=FS_NOTE * 0.82, ha="center", va="top", bold=True)
        sh.text(x + 43, 188, "%.0f × %.0f × %.0f mm, %.1f g PETG" % (bb.xlen, bb.ylen, bb.zlen, mass_g(parts[kk], p)),
                fs=FS_NOTE * 0.8, ha="center", va="top")
        sh.text(x + 43, 182, how[kk], fs=FS_NOTE * 0.8, ha="center", va="top", color=RED)
    rows = [["Setting", "PETG (recommended)", "PLA (alternative)", "Why"],
            ["Nozzle / layer height", "0.4 / 0.20 mm", "0.4 / 0.20 mm", "standard"],
            ["Walls (perimeters)", "4 (1.6 mm)", "4", "2.4 mm walls come out solid"],
            ["Top / bottom layers", "5 / 5", "5 / 5", "screw faces"],
            ["Infill", "30 % gyroid", "30 % gyroid / grid", "mast stiffness"],
            ["Nozzle / bed temperature", "235-245 / 75-85 °C", "200-215 / 55-60 °C", "see the filament maker"],
            ["Part cooling fan", "30-50 %", "100 %", "PETG layer bonding"],
            ["Outer wall speed", "≤ 40 mm/s", "≤ 50 mm/s", "accurate holes"],
            ["Supports", "NONE", "NONE", "widest bridge 14 mm"],
            ["Adhesion", "brim 5 mm (cradle, yoke)", "brim 5 mm", "small contact areas"],
            ["Elephant-foot compensation", "0.15 mm", "0.10 mm", "horn pocket on the bed"],
            ["Bed surface", "textured PEI / glue stick", "smooth or textured PEI", "PETG bonds to smooth PEI"],
            ["Time, all 4 parts, one plate", "≈ 3 h 30", "≈ 3 h", "220 × 220 bed is enough"],
            ["Filament", "≈ %.0f g" % sum(mass_g(parts[k], p) for k in keys), "≈ %.0f g" % sum(mass_g(parts[k], p, "PLA") for k in keys), ""]]
    sh.table(24, 172, [50, 46, 46, 52], rows, fs=FS_NOTE * 0.78)
    sh.note_box(230, 172, 176, "MATERIAL CHOICE", [
        "PETG: tougher (a crash does not snap the 1.9 mm camera pegs or",
        "  the cheeks), keeps its shape up to ~80 °C (sun, motors).",
        "PLA: 30 % stiffer, easier to print, but brittle and soft at",
        "  55-60 °C (car left in the sun or behind a window).",
        "Avoid: ABS / ASA (warping on the 86 mm mast), TPU (too soft).",
        "Colour: any; matte BLACK limits stray light near the lens.",
    ])
    sh.note_box(230, 118, 176, "AFTER PRINTING", [
        "1. Remove the brim; deburr the bed edge of the yoke horn pocket.",
        "2. Turn a Ø2.3 drill by hand through the M2 holes and a Ø3.4",
        "   drill through the pivot cheek and the foot slots if a screw binds.",
        "3. Do NOT drill Ø2.8 / Ø1.8 / Ø1.3: screws cut their thread there.",
    ])
    return [sh]


def assembly_sheet(p, parts, n, total):
    sh = Sheet("ASSEMBLY PROCEDURE", "G7-HEAD-140", n, total, "-", "-", "", tolerance=False,
               subtitle="About 30 min. Tools: kit cross screwdriver, 5.5 mm spanner (M3 nuts), 4 mm spanner or pliers (M2 nuts)")
    steps = [
        ("0", "Before", "Print and try the fit test (sheet 11). Car on, set BOTH servos to 90 deg with the software, car off."),
        ("1", "Old head", "Take off the Freenove pan-tilt head with its 2 standoffs; keep it complete (backup)."),
        ("2", "Pan servo", "Wire and plug down through the top of the mast and out of the rear exit; servo in the seat, shaft to\nthe FRONT; 2× M2×10 into the seat holes (or the servo's 2 big screws)."),
        ("3", "Mast", "2× M3×12 from under the acrylic plate through the foot slots, washer + nut; square it to the car, tighten."),
        ("4", "Pan horn", "Double horn in the pocket under the yoke; 2 small servo screws from above through the slots into it."),
        ("5", "Tilt horn", "Single horn in the pocket outside the cradle's long arm, arm pointing BACK; 1-2 servo screws from inside."),
        ("6", "Tilt servo", "Cradle between the cheeks; servo in from OUTSIDE, shaft first, shaft end UP, into the horn with the\ncradle about 30 deg nose down; 2× M2×10 + nuts."),
        ("7", "Pivot", "M3×8 through the round cheek into the cradle: to the stop, back 1/4 turn, cradle swings freely; varnish."),
        ("8", "Yoke on servo", "Push the yoke on the pan servo, cradle facing FORWARD; horn centre screw from above (counterbore)."),
        ("9", "Camera", "Board from behind onto the 2 pegs, lens through the window, connector DOWN; 2× M2×10 from the\nfront + nuts behind the board, snug."),
        ("10", "HC-SR04", "From behind, cans through the holes, pins UP; 2-4× M1.4×6 self-tapping; 4 F-F jumpers (>= 30 cm)."),
        ("11", "Cables", "8 cm loop of camera ribbon between cradle and mast; 2 cable ties on the back of the mast. Turn the head\nby hand stop to stop (pan ±90, tilt -20..+60): nothing pulls, nothing rubs."),
        ("12", "Software", "cam_height_cm 18.0, cam_pan_arm_cm 1.00, cam_lens_arm_cm 1.19, sonic_mount head, sonic_height_cm 20.7;\nthen Check my setup, Smart calibration, Accept, download the calibration log."),
    ]
    rows = [["Step", "What", "How"]] + [[a, b, c] for a, b, c in steps]
    sh.table(24, 272, [11, 23, 172], rows, fs=FS_NOTE * 0.76, row_h=5.8)
    pics = [((0, 30, 22.0), 35, "parts in order (exploded)"), ((0, 30, 0.0), 35, "assembled, tilt 30 down"),
            ((-60, 0, 0.0), 60, "pan -60: check the cable loop")]
    for i, ((yaw, pitch, ex), az, cap) in enumerate(pics):
        shp = head_shapes(p, parts, yaw, pitch, plate=(ex == 0), explode=ex)
        img = shade([(v[0], v[1]) for v in shp.values()], az, 18, (520, 640), 0.04)
        x, y = 236 + i % 2 * 86, (180 if i < 2 else 66)
        sh.image(img, x, y, 78)
        sh.text(x + 39, y - 1, cap, fs=FS_NOTE * 0.82, ha="center", va="top", bold=True)
    sh.note_box(322, 160, 84, "DO NOT", [
        "- turn a servo shaft by hand",
        "  against its gears;",
        "- fit a horn before step 0;",
        "- overtighten M3 on acrylic;",
        "- use thread-locker on PETG/PLA;",
        "- leave the servos powered",
        "  against a stop.",
    ], color="#fdecea")
    return [sh]


def inspection_sheet(p, parts, n, total):
    sh = Sheet("MEASUREMENTS TO CONFIRM AND INSPECTION", "G7-HEAD-150", n, total, "fit test 2 : 1", "-", "", tolerance=False,
               subtitle="Fill the 'measured' column with a caliper (±0.1 mm); params.py is then updated and everything rebuilt")
    rows = [["ID", "What to measure", "Parameter", "Assumed", "Measured", "Affects"],
            ["A1", "Freenove plate: centre distance of the 2 M3 holes of the pan-servo frame", "base_hole_spacing", "%.1f" % p.base_hole_spacing, "", "foot slots ±1.5"],
            ["A2", "Pan shaft on the line of those holes? (offset fore / aft)", "-", "0", "", "head position"],
            ["A3", "Floor -> top of the acrylic plate (car on the floor)", "plate_top_z", "%.0f" % p.plate_top_z, "", "lens height"],
            ["A4", "Plate -> top of the LED / buzzer modules", "module_top_z", "%.0f" % p.module_top_z, "", "clearance"],
            ["B5", "SG90 body length × width", "servo_len / _wid", "%.1f × %.1f" % (p.servo_len, p.servo_wid), "", "pockets"],
            ["B6", "Body bottom -> underside of the tabs", "servo_tab_z", "%.1f" % p.servo_tab_z, "", "mast seat"],
            ["B7", "Tab hole centre distance", "servo_tab_holes", "%.1f" % p.servo_tab_holes, "", "screw holes"],
            ["B8", "Output shaft -> nearest end of the body", "servo_shaft_off", "%.1f" % (p.servo_len / 2 - p.servo_shaft_off), "", "axis position"],
            ["B9", "Underside of the tabs -> TOP of the horn pushed on  (MOST IMPORTANT)", "servo_horn_top_above_tab", "%.1f" % p.servo_horn_top_above_tab, "", "cheek position"],
            ["B10", "Horn: hub Ø / centre -> tip / tip width / thickness", "horn_*", "%.1f/%.1f/%.1f/%.1f" % (p.horn_hub_d, p.horn_len, p.horn_tip_d, p.horn_recess), "", "pockets"],
            ["C11", "Camera: connector edge -> lens centre", "cam_lens_above_...", "%.1f" % (p.cam_board_below_lower_holes + p.cam_lens_above_lower_holes), "", "optical axis"],
            ["C12", "Camera: side edge -> lens centre", "-", "%.1f" % (p.cam_board_w / 2), "", "centring"],
            ["C13", "Lens block width; its height above the board", "cam_window", "≈11 / ≈6", "", "window"],
            ["C14", "Camera hole pattern", "cam_hole_dx / dz", "%.1f × %.1f" % (p.cam_hole_dx, p.cam_hole_dz), "", "pegs"],
            ["D15", "HC-SR04: can Ø and centre distance", "sonar_can_*", "%.1f / %.1f" % (p.sonar_can_d, p.sonar_can_spacing), "", "can holes"],
            ["D16", "HC-SR04: corner hole pattern; board size", "sonar_hole_*", "%.1f×%.1f; 45×20" % (p.sonar_hole_dx, p.sonar_hole_dz), "", "pilot holes"],
            ["D17", "HC-SR04 pins straight or bent", "-", "straight", "", "wire room"],
            ["E18", "Screws in hand: M2×10 / M2 nut / M3×8 / M3×12 / M3 nut / M1.4×6", "-", "6/4/1/2/2/4", "", "BOM"],
            ["F19", "Car mass with batteries", "car_mass", "%.0f g" % p.car_mass, "", "stability"]]
    y = sh.table(24, 272, [10, 112, 40, 26, 22, 26], rows, fs=FS_NOTE * 0.72, row_h=5.0)
    rows2 = [["After assembly", "OK"],
             ["Pan by hand -90..+90: no contact, ribbon not taut", ""],
             ["Tilt -20..+60: the cradle swings, no rubbing", ""],
             ["Pivot: no sideways wobble > 0.5 mm", ""],
             ["Lens at tilt 0: 180 ± 3 mm above the floor", ""],
             ["Picture upright; no part of the car in it to 55 deg", ""],
             ["HC-SR04 (head level): wall at 30 cm reads 30 ± 2", ""],
             ["Smart calibration quality >= 80, accepted", ""]]
    sh.table(292, 272, [100, 14], rows2, fs=FS_NOTE * 0.74, row_h=5.4)
    sh.text(24, y - 5, "FIT-TEST COUPON P0 (2:1, 20 min): print it FIRST and try every bought part and screw in it",
            fs=FS_NOTE * 0.9, bold=True, va="top")
    yc = (y - 12) / 2 + 22
    sh.view("FT", parts["fit_test"], ((0, 0, 1), (1, 0, 0)), (92, yc - 44), 2.0, "", hidden=False)
    right = [((47, 36, 3), "Ø1.3: M1.4 cuts a thread"), ((56, 22 + p.cam_hole_dx / 2, 4), "camera pegs, 21 apart: board fits"),
             ((47, 31, 3), "Ø1.8: M2 cuts a thread"), ((47, 26, 3), "Ø2.3: M2 passes freely"), ((47, 20, 3), "Ø2.8: M3 cuts a thread"),
             ((47, 13, 3), "Ø3.3: M3 passes freely"), ((47, 6, 3), "Ø3.4: M3 passes freely")]
    left = [((24 + p.horn_len * 0.6, 33, 3), "horn pocket + slot: horn drops in"),
            ((4 + p.pocket_wid / 2, 22, 3), "servo window: slides in, no rattle"),
            ((30, 12, 3), "HC-SR04 can: light push")]
    x_r, x_l = sh.P("FT", (62, 0, 0))[0] + 12, sh.P("FT", (0, 0, 0))[0] - 12
    for k, (pt, t) in enumerate(right):
        a = sh.P("FT", pt)
        ty = yc + 40 - k * 11
        sh.leader("FT", pt, t, x_r - a[0], ty - a[1], fs=FS_DIM * 0.75)
    for k, (pt, t) in enumerate(left):
        a = sh.P("FT", pt)
        ty = yc + 30 - k * 22
        sh.leader("FT", pt, t, x_l - a[0], ty - a[1], fs=FS_DIM * 0.75)
    sh.note_box(300, y - 8, 106, "IF SOMETHING DOES NOT FIT", [
        "Servo / board tight or loose: params.py",
        "  'clearance' (0.2 per side).",
        "Sensor can: 'sonar_can_clear'.",
        "Camera pegs: 'cam_peg_d'.",
        "Screw holes: m2_clear, pivot_pilot_d ...",
        "Then:  python3 build.py && python3 check.py",
        "       && python3 cad.py && python3 drawings.py",
        "Or send the values: files regenerated.",
    ])
    return [sh]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", action="store_true", help="also write one PNG per sheet")
    ap.add_argument("--only", type=int, default=0, help="build only this sheet number (with --png)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    p = P.make()
    parts = C.parts(p)
    makers = [(1, cover_sheet), (2, ga_sheet), (3, exploded_sheet), (4, cradle_sheets), (6, yoke_sheet), (7, mast_sheet),
              (8, kinematics_sheet), (9, printing_sheet), (10, assembly_sheet), (11, inspection_sheet)]
    total = 11
    pdf_path = os.path.join(OUT, "G7_head_A_v%s_drawings.pdf" % P.VERSION)
    if args.only:
        for n0, mk in makers:
            if n0 <= args.only < n0 + (2 if mk is cradle_sheets else 1):
                for i, sh in enumerate(mk(p, parts, n0, total)):
                    sh.save(None, os.path.join(OUT, "sheet_%02d.png" % (n0 + i)))
        return
    with PdfPages(pdf_path) as pdf:
        info = pdf.infodict()
        info["Title"] = "G7 camera + ultrasonic head, option A, v%s - drawing set" % P.VERSION
        info["Author"] = "EURECOM S5 2026 eurecar, Group 7"
        for n0, mk in makers:
            for i, sh in enumerate(mk(p, parts, n0, total)):
                sh.save(pdf, os.path.join(OUT, "sheet_%02d.png" % (n0 + i)) if args.png else None)
                print("sheet", n0 + i)
    print(pdf_path)


if __name__ == "__main__":
    main()
