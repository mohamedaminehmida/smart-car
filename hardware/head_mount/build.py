#!/usr/bin/env python3
"""Generate the STL files of the head mount from params.py.

    pip install manifold3d trimesh numpy        (once)
    python3 build.py                            (writes stl/*.stl and stl/manifest.json)
    python3 build.py --lens-height 165          (one more mast, any height)

Parts (see README.md for the pictures):
    mast            fixed on the acrylic plate, carries the pan servo at its top            (one per lens height)
    pan_yoke        sits on the pan servo's horn, carries the tilt servo and the pivot      (options A and B)
    cradle A        tilts: camera + HC-SR04                                                 (option A)
    cradle B        tilts: camera only                                                      (option B)
    sonar bracket   screwed on the pan yoke, holds the HC-SR04 horizontal under the camera  (option B)

Every part is modelled in its working position (frames in params.py) and turned to its printing orientation
only when it is exported.
"""
import argparse
import json
import math
import os

import numpy as np
import manifold3d as m3
import trimesh

import params as P

HERE = os.path.dirname(os.path.abspath(__file__))
SEG = 64          # facets of a full circle
EPS = 0.02        # cutters stick out by this much so no paper-thin skin is left


# ------------------------------------------------------------------ small CAD helpers
def box(x0, x1, y0, y1, z0, z1):
    return m3.Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def cyl_z(r, z0, z1, x=0.0, y=0.0):
    return m3.Manifold.cylinder(z1 - z0, r, r, SEG).translate([x, y, z0])


def cyl_y(r, y0, y1, x=0.0, z=0.0):
    return m3.Manifold.cylinder(y1 - y0, r, r, SEG).rotate([-90, 0, 0]).translate([x, y0, z])


def cyl_x(r, x0, x1, y=0.0, z=0.0):
    return m3.Manifold.cylinder(x1 - x0, r, r, SEG).rotate([0, 90, 0]).translate([x0, y, z])


def hull(*parts):
    return m3.Manifold.batch_hull(list(parts))


def union(parts):
    out = parts[0]
    for q in parts[1:]:
        out = out + q
    return out


def _ccw(pts):
    a = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]))
    return pts if a > 0 else pts[::-1]


def prism_x(yz, x0, x1):
    """Polygon given in (y, z), extruded along x."""
    s = m3.Manifold.extrude(m3.CrossSection([_ccw(list(yz))]), x1 - x0)
    return s.transform([[0, 0, 1, x0], [1, 0, 0, 0], [0, 1, 0, 0]])


def prism_y(xz, y0, y1):
    """Polygon given in (x, z), extruded along y."""
    s = m3.Manifold.extrude(m3.CrossSection([_ccw([(z, x) for x, z in xz])]), y1 - y0)
    return s.transform([[0, 1, 0, 0], [0, 0, 1, y0], [1, 0, 0, 0]])


def rbox(x0, x1, y0, y1, z0, z1, r):
    """Box with its four vertical edges rounded."""
    return hull(*[cyl_z(r, z0, z1, x, y) for x in (x0 + r, x1 - r) for y in (y0 + r, y1 - r)])


def to_trimesh(man):
    mesh = man.to_mesh()
    out = trimesh.Trimesh(vertices=np.asarray(mesh.vert_properties)[:, :3], faces=np.asarray(mesh.tri_verts),
                          process=True)
    # where two solids were joined flush, the kernel leaves zero-area triangles: drop them so that every slicer
    # (and check.py) sees one clean closed skin
    out.update_faces(out.nondegenerate_faces())
    out.remove_unreferenced_vertices()
    return out


# ------------------------------------------------------------------ bought parts (dummies for checks and pictures)
def servo_dummy(p, grow=0.0):
    """SG90 in its own frame: shaft along +z through the origin, tab underside at z = 0, body towards -x."""
    c, L, W = -p.servo_shaft_off, p.servo_len / 2 + grow, p.servo_wid / 2 + grow
    return union([
        box(c - L, c + L, -W, W, -p.servo_tab_z, p.servo_top_above_tab),
        box(c - p.servo_tab_span / 2, c + p.servo_tab_span / 2, -W, W, 0, p.servo_tab_t),
        cyl_z(p.servo_turret_r, p.servo_top_above_tab - 0.1, p.servo_turret_above_tab),
        cyl_z(2.4, p.servo_turret_above_tab - 0.1, p.servo_horn_top_above_tab - 0.6),
    ])


def pan_servo(p):
    return servo_dummy(p).translate([0, 0, p.seat_z])                                   # CAR frame


TILT_SERVO_T = lambda p: [[0, -1, 0, p.cam_pan_arm], [0, 0, -1, p.cheek_l_out + p.servo_tab_t], [1, 0, 0, p.tilt_axis_h]]


def tilt_servo(p):
    return servo_dummy(p).transform(TILT_SERVO_T(p))                                    # PAN frame


def camera_dummy(p):
    """Camera Module 3 behind the cradle plate (TILT frame): board, lens block, connector and the start of the cable."""
    xb, zl = p.cam_board_front_x, -p.cam_lens_above_lower_holes
    z0, w = zl - p.cam_board_below_lower_holes, p.cam_board_w / 2
    board = box(xb - 1.0, xb, -w, w, z0, z0 + p.cam_board_h)
    for sy in (-1, 1):
        for z in (zl, zl + p.cam_hole_dz):                       # the four 2.2 mm mounting holes
            board = board - cyl_x(1.1, xb - 1.1, xb + 0.1, sy * p.cam_hole_dx / 2, z)
    return union([
        board,
        box(xb - 0.1, xb + 8.0, -5.5, 5.5, -5.5, 5.5),
        box(xb - 3.9, xb - 0.9, -10.5, 10.5, z0, z0 + 5.5),
    ])


def sonar_dummy(p, board_rear_x, cz, plug=0, cy=0.0):
    """HC-SR04 looking along +x: board, the two cans, parts on the back, and (plug = +1 up / -1 down) the space
    taken by the header pins and the jumper-wire plug (frame of the part it is mounted on)."""
    w, h = p.sonar_board_w / 2, p.sonar_board_h / 2
    xf = board_rear_x + 1.6
    extra = []
    if plug:
        za, zb = sorted((cz + plug * (h - 1), cz + plug * (h + p.sonar_plug_len)))
        extra.append(box(board_rear_x - 3.0, board_rear_x + 0.1, cy - 5.5, cy + 5.5, za, zb))
    return union(extra + [
        box(board_rear_x, xf, cy - w, cy + w, cz - h, cz + h),
        box(board_rear_x - 2.0, board_rear_x + 0.1, cy - 12, cy + 12, cz - 6, cz + 6),
        cyl_x(p.sonar_can_d / 2, xf - 0.1, xf + p.sonar_can_h, cy - p.sonar_can_spacing / 2, cz),
        cyl_x(p.sonar_can_d / 2, xf - 0.1, xf + p.sonar_can_h, cy + p.sonar_can_spacing / 2, cz),
    ])


def sonar_a(p):
    """Option A: the sensor on the tilt cradle (TILT frame), pins up."""
    return sonar_dummy(p, p.plate_front_x - p.plate_t - 1.6, p.a_sonar_z, plug=1)


def sonar_b(p):
    """Option B: the sensor on the bracket (PAN frame); pins down when there is room, else up."""
    return sonar_dummy(p, p.b_sonar_board_rear_x, -p.b_sonar_drop, plug=p.b_header_dir)


def chassis_dummy(p):
    """A piece of the acrylic plate with the LED and buzzer modules in front (estimated from the tutorial)."""
    plate = box(-60, 16, -55, 55, -3, 0)
    led = box(11, 34, 8, 25, 6, p.module_top_z)
    buz = box(11, 34, -25, -8, 6, p.module_top_z)
    return plate + led + buz


# ------------------------------------------------------------------ printed parts
def sonar_cuts(p, x0, x1, cz, cy=0.0):
    """What is removed from a plate (spanning x0..x1) to take an HC-SR04 from behind."""
    r = p.sonar_can_d / 2 + p.sonar_can_clear
    cuts = [cyl_x(r, x0 - EPS, x1 + EPS, cy + s * p.sonar_can_spacing / 2, cz) for s in (-1, 1)]
    cuts.append(box(x0 - EPS, x1 + EPS, cy - p.sonar_xtal_w / 2, cy + p.sonar_xtal_w / 2,
                    cz - p.sonar_xtal_h / 2, cz + p.sonar_xtal_h / 2))
    for sy in (-1, 1):
        for sz in (-1, 1):
            cuts.append(cyl_x(p.sonar_screw_pilot / 2, x0 - EPS, x1 + EPS,
                              cy + sy * p.sonar_hole_dx / 2, cz + sz * p.sonar_hole_dz / 2))
    return union(cuts)


def mast(p):
    """CAR frame. A closed box column (stiff in twisting) with a foot on the acrylic plate and the pan servo seat."""
    x0, x1, hw, zs = p.col_x0, p.col_x1, p.col_half_w, p.seat_z
    iw = p.col_inner_w / 2
    body = box(x0, x1, -hw, hw, 0, zs)
    foot = rbox(x0, x1, -p.foot_half_w, p.foot_half_w, 0, p.foot_t, 3.0)
    gus = [prism_x([(s * (hw - 1), p.foot_t - 1), (s * (p.foot_half_w - 3), p.foot_t - 1), (s * (p.foot_half_w - 3), p.foot_t),
                    (s * hw, p.foot_t + p.gusset_h), (s * (hw - 1), p.foot_t + p.gusset_h)],
                   x0, x0 + p.wall) for s in (-1, 1)]
    solid = union([body, foot] + gus)

    cavity = box(x0 + p.wall, x1 - p.wall, -iw, iw, p.foot_t, zs - p.seat_t)
    open_front = box(x1 - p.wall - EPS, x1 + EPS, -iw, iw, max(p.foot_t, zs - p.col_open_h), zs - p.seat_t)
    c = p.pan_body_cx
    window = box(c - p.pocket_len / 2, c + p.pocket_len / 2, -p.pocket_wid / 2, p.pocket_wid / 2,
                 zs - p.seat_t - EPS, zs + EPS)
    tabs = [cyl_z(p.servo_screw_pilot / 2, zs - p.seat_t - EPS, zs + EPS, c + s * p.servo_tab_holes / 2, 0)
            for s in (-1, 1)]
    wire = box(x0 - EPS, x0 + p.wall + EPS, -p.wire_exit_w / 2, p.wire_exit_w / 2, p.foot_t, p.foot_t + p.wire_exit_h)
    slots = []
    for s in (-1, 1):
        y = s * p.base_hole_spacing / 2
        slots.append(hull(cyl_z(p.base_hole_d / 2, -EPS, p.foot_t + EPS, 0, y - p.base_hole_slot),
                          cyl_z(p.base_hole_d / 2, -EPS, p.foot_t + EPS, 0, y + p.base_hole_slot)))
    return solid - union([cavity, open_front, window, wire] + tabs + slots)


def pan_yoke(p):
    """PAN frame (z = 0 on top of the base). Base on the pan horn, a cheek for the tilt servo, a cheek for the pivot."""
    a, ht, t = p.cam_pan_arm, p.tilt_axis_h, p.yoke_base_t
    hx = p.pocket_wid / 2 + p.cheek_margin                    # half width of the servo cheek along x
    xb0, xb1 = -(p.horn_hub_d / 2 + 5.4), a + hx
    rib_d = 5.0
    y0, y1 = p.cheek_r_out - rib_d, p.cheek_l_out
    base = rbox(xb0, xb1, y0, y1, -t, 0, 2.5)

    # tilt-servo cheek (left, +y): the servo goes in from OUTSIDE, shaft first, its tabs rest on the outer face
    cz = p.tilt_body_cz
    top = cz + p.servo_tab_span / 2 + 1.5
    cheek_l = box(a - hx, a + hx, p.cheek_l_in, p.cheek_l_out, -t / 2, top)
    ribs = []
    for s in (-1, 1):
        xa, xb = sorted((a + s * hx, a + s * (hx - p.rib_t)))
        ribs.append(prism_x([(p.cheek_l_in + 1, -1), (p.cheek_l_in - 6.0, -1), (p.cheek_l_in - 6.0, 0),
                             (p.cheek_l_in, 18.0), (p.cheek_l_in + 1, 18.0)], xa, xb))
    window = box(a - p.pocket_wid / 2, a + p.pocket_wid / 2, p.cheek_l_in - EPS, p.cheek_l_out + EPS,
                 cz - p.pocket_len / 2, cz + p.pocket_len / 2)
    tabs = [cyl_y(p.m2_clear / 2, p.cheek_l_in - EPS, p.cheek_l_out + EPS, a, cz + s * p.servo_tab_holes / 2)
            for s in (-1, 1)]

    # pivot cheek (right, -y)
    pr = 7.0
    cheek_r = hull(box(a - pr, a + pr, p.cheek_r_out, p.cheek_r_in, -t / 2, 1.0),
                   cyl_y(pr, p.cheek_r_out, p.cheek_r_in, a, ht))
    for s in (-1, 1):
        xa, xb = sorted((a + s * pr, a + s * (pr - p.rib_t)))
        ribs.append(prism_x([(p.cheek_r_out + 1, -1), (p.cheek_r_out - rib_d + 0.5, -1), (p.cheek_r_out - rib_d + 0.5, 0),
                             (p.cheek_r_out, 16.0), (p.cheek_r_out + 1, 16.0)], xa, xb))
    pivot = cyl_y(p.pivot_hole_d / 2, p.cheek_r_out - EPS, p.cheek_r_in + EPS, a, ht)

    # horn pocket under the base (arms along y), slots for the horn screws, centre screw
    rh, rt = p.horn_hub_d / 2 + p.clearance, p.horn_tip_d / 2 + p.clearance
    recess = hull(cyl_z(rt, -t - EPS, -t + p.horn_recess, 0, -p.horn_len),
                  cyl_z(rh, -t - EPS, -t + p.horn_recess, 0, 0),
                  cyl_z(rt, -t - EPS, -t + p.horn_recess, 0, p.horn_len))
    slots = [hull(cyl_z(p.horn_slot_w / 2, -t - EPS, EPS, 0, s * p.horn_slot_from),
                  cyl_z(p.horn_slot_w / 2, -t - EPS, EPS, 0, s * p.horn_slot_to)) for s in (-1, 1)]
    centre = cyl_z(p.horn_centre_d / 2, -t - EPS, EPS) + cyl_z(p.horn_centre_head_d / 2, -1.2, EPS)
    bx, by = p.b_screw_xy
    bracket = [cyl_z(p.m3_clear / 2, -t - EPS, EPS, bx, s * by) for s in (-1, 1)]

    return union([base, cheek_l, cheek_r] + ribs) - union([window, pivot, recess, centre] + tabs + slots + bracket)


def cradle(p, with_sonar):
    """TILT frame (x = optical axis). The camera sits BEHIND the plate, its lens looks through the window."""
    xf, xr = p.plate_front_x, p.plate_front_x - p.plate_t
    ah = p.arm_half_h
    plate = box(xr, xf, p.arm_r_out, p.arm_l_out, -p.plate_below, p.plate_above)
    back = -(p.horn_len + 3.0)
    arm_l = hull(box(-1, xr + 1, p.cradle_inner_half, p.arm_l_out, -ah, ah),
                 cyl_y(ah, p.cradle_inner_half, p.arm_l_out, 0, 0),
                 cyl_y(4.2, p.cradle_inner_half, p.arm_l_out, back + 4.2, 0))
    arm_r = hull(box(-1, xr + 1, p.arm_r_out, -p.cradle_inner_half, -ah, ah),
                 cyl_y(ah, p.arm_r_out, -p.cradle_inner_half, 0, 0))
    solids = [plate, arm_l, arm_r]

    # camera: 4 bosses; 2 pegs + 2 screw holes (or 4 screw holes)
    zl = -p.cam_lens_above_lower_holes
    xb = p.cam_board_front_x
    cuts = [box(xr - p.cam_boss_h - EPS, xf + EPS, -p.cam_window / 2, p.cam_window / 2,
                -p.cam_window / 2, p.cam_window / 2)]
    for sy in (-1, 1):
        for row, z in enumerate((zl, zl + p.cam_hole_dz)):
            y = sy * p.cam_hole_dx / 2
            solids.append(cyl_x(p.cam_boss_d / 2, xb, xr + 1, y, z))
            peg = p.cam_fix == "pegs+screws" and ((sy > 0) == (row == 1))      # one diagonal gets the pegs
            if peg:
                solids.append(cyl_x(p.cam_peg_d / 2, xb - p.cam_peg_len, xb + 0.6, y, z))
            else:
                cuts.append(cyl_x(p.m2_clear / 2, xb - EPS, xf + EPS, y, z))

    # horn of the tilt servo: pocket on the outer face of the left arm, arm of the horn pointing backwards
    rh, rt = p.horn_hub_d / 2 + p.clearance, p.horn_tip_d / 2 + p.clearance
    y_floor = p.arm_l_out - p.horn_recess
    cuts.append(hull(cyl_y(rh, y_floor, p.arm_l_out + EPS, 0, 0), cyl_y(rt, y_floor, p.arm_l_out + EPS, -p.horn_len, 0)))
    cuts.append(cyl_y(2.4, p.cradle_inner_half - EPS, p.arm_l_out + EPS, 0, 0))            # centre screw / its head
    cuts.append(hull(cyl_y(p.horn_slot_w / 2, p.cradle_inner_half - EPS, p.arm_l_out + EPS, -p.horn_slot_from - 3.0, 0),
                     cyl_y(p.horn_slot_w / 2, p.cradle_inner_half - EPS, p.arm_l_out + EPS, -p.horn_slot_to, 0)))
    # pivot: the M3 screw cuts its thread here and stops at the bottom of the hole (so it cannot clamp the cheek)
    depth = p.pivot_screw_len - p.cheek_t - p.pivot_gap - 0.3
    cuts.append(cyl_y(p.pivot_pilot_d / 2, p.arm_r_out - EPS, p.arm_r_out + depth, 0, 0))

    if with_sonar:
        hw, cz, h = p.a_plate_half_w, p.a_sonar_z, p.sonar_board_h / 2
        z0, z1 = cz - h - 2.5, cz + h + 2.4
        solids.append(box(xr, xf, -hw, hw, z0, z1))
        for s in (-1, 1):                               # stiffening edge above the board (open in the middle: header)
            ya, yb = sorted((s * hw, s * 8.0))
            solids.append(box(xr - 4.0, xr + 1, ya, yb, z1 - p.rib_t, z1))
        cuts.append(sonar_cuts(p, xr, xf, cz))
    return union(solids) - union(cuts)


def sonar_bracket(p):
    """Option B, PAN frame: a tab screwed UNDER the yoke base, a plate hanging in front of the mast."""
    xr, xf = p.b_plate_rear_x, p.b_plate_front_x
    hw, cz, top = p.b_plate_half_w, -p.b_sonar_drop, -p.yoke_base_t
    z0 = cz - p.sonar_board_h / 2 - 2.5
    tab = box(p.b_tab_from_x, xr + 1, -p.b_tab_half_w, p.b_tab_half_w, top - p.b_tab_t, top)
    apron = box(xr, xf, -hw, hw, z0, top)
    ribs = []
    for s in (-1, 1):
        ya, yb = sorted((s * hw, s * (hw - p.rib_t)))
        ribs.append(box(xr - 6.0, xr + 1, ya, yb, z0, top))
    bx, by = p.b_screw_xy
    holes = [cyl_z(p.pivot_pilot_d / 2, top - p.b_tab_t - EPS, top + EPS, bx, s * by) for s in (-1, 1)]
    return union([tab, apron] + ribs) - union(holes + [sonar_cuts(p, xr, xf, cz)])


# ------------------------------------------------------------------ placing things
def rot_z(man, deg):
    return man.rotate([0, 0, deg])


def pan_to_car(p, man, yaw_left_deg=0.0):
    return rot_z(man, yaw_left_deg).translate([0, 0, p.yoke_top_z])


def tilt_to_pan(p, man, pitch_down_deg=0.0):
    return man.rotate([0, pitch_down_deg, 0]).translate([p.cam_pan_arm, 0, p.tilt_axis_h])


def assembly(p, option, yaw_left_deg=0.0, pitch_down_deg=0.0, with_chassis=True):
    """Named solids of the whole head in the CAR frame: {name: (manifold, kind)}; kind = printed | bought | car."""
    out = {}
    if with_chassis:
        out["chassis"] = (chassis_dummy(p), "car")
    out["mast"] = (mast(p), "printed")
    out["pan_servo"] = (pan_servo(p), "bought")
    pan = lambda man: pan_to_car(p, man, yaw_left_deg)
    tilt = lambda man: pan(tilt_to_pan(p, man, pitch_down_deg))
    out["pan_yoke"] = (pan(pan_yoke(p)), "printed")
    out["tilt_servo"] = (pan(tilt_servo(p)), "bought")
    out["cradle"] = (tilt(cradle(p, option == "A")), "printed")
    out["camera"] = (tilt(camera_dummy(p)), "bought")
    if option == "A":
        out["sonar"] = (tilt(sonar_a(p)), "bought")
    else:
        out["sonar_bracket"] = (pan(sonar_bracket(p)), "printed")
        out["sonar"] = (pan(sonar_b(p)), "bought")
    return out


# ------------------------------------------------------------------ export
PRINT_ROT = {"back": [0, -90, 0],     # mast: its rear wall on the bed
             "front": [0, 90, 0],     # cradle / bracket: the front face of the plate on the bed
             "flat": [0, 0, 0]}       # yoke: as it stands
PRINT_HOW = {"mast": "back", "pan_yoke": "flat", "cradle": "front", "sonar_bracket": "front"}


def print_pose(man, how):
    """(rotation, shift) that turns a part to its printing orientation (no supports) and puts it on the bed."""
    x0, y0, z0, x1, y1, z1 = man.rotate(PRINT_ROT[how]).bounding_box()
    return PRINT_ROT[how], [-(x0 + x1) / 2, -(y0 + y1) / 2, -z0]


def apply_pose(man, pose):
    return man.rotate(pose[0]).translate(pose[1])


def for_printing(man, how):
    return apply_pose(man, print_pose(man, how))


def mast_name(lens_height):
    return "mast_lens%03d.stl" % round(lens_height)


def fit_test(p):
    """A 15-minute coupon with every critical fit, to print FIRST on the real printer (see README, 'Fit test')."""
    t = 3.0
    plate = rbox(0, 62, 0, 44, 0, t, 2.0)
    cuts = [box(4, 4 + p.pocket_wid, 22 - p.pocket_len / 2, 22 + p.pocket_len / 2, -EPS, t + EPS)]          # servo window
    cuts += [cyl_z(p.servo_screw_pilot / 2, -EPS, t + EPS, 4 + p.pocket_wid / 2, 22 + s * p.servo_tab_holes / 2) for s in (-1, 1)]
    cuts.append(cyl_z(p.sonar_can_d / 2 + p.sonar_can_clear, -EPS, t + EPS, 30, 12))                        # one sensor can
    rh, rt = p.horn_hub_d / 2 + p.clearance, p.horn_tip_d / 2 + p.clearance                                  # horn pocket
    cuts.append(hull(cyl_z(rh, t - p.horn_recess, t + EPS, 24, 33), cyl_z(rt, t - p.horn_recess, t + EPS, 24 + p.horn_len, 33)))
    cuts.append(hull(cyl_z(p.horn_slot_w / 2, -EPS, t + EPS, 24 + p.horn_slot_from, 33),
                     cyl_z(p.horn_slot_w / 2, -EPS, t + EPS, 24 + p.horn_slot_to, 33)))
    cuts.append(cyl_z(p.horn_centre_d / 2, -EPS, t + EPS, 24, 33))
    for y, d in ((6, p.base_hole_d), (13, p.m3_clear), (20, p.pivot_pilot_d), (26, p.m2_clear), (31, p.servo_screw_pilot),
                 (36, p.sonar_screw_pilot)):                                                                 # the screw holes, big to small
        cuts.append(cyl_z(d / 2, -EPS, t + EPS, 47, y))
    solids = [plate]
    for s in (-1, 1):                                                                                        # camera pegs, 21 mm apart
        y = 22 + s * p.cam_hole_dx / 2
        solids.append(cyl_z(p.cam_boss_d / 2, t - 1, t + p.cam_boss_h, 56, y))
        solids.append(cyl_z(p.cam_peg_d / 2, t, t + p.cam_boss_h + p.cam_peg_len, 56, y))
    return union(solids) - union(cuts)


def printed_parts(heights):
    """{file name: (manifold in printing orientation, description)}"""
    p = P.make()
    parts = {
        "fit_test.stl": (for_printing(fit_test(p), "flat"), "print this first"),
        "pan_yoke.stl": (for_printing(pan_yoke(p), "flat"), "options A and B"),
        "A_tilt_cradle_cam_sonar.stl": (for_printing(cradle(p, True), "front"), "option A"),
        "B_tilt_cradle_cam.stl": (for_printing(cradle(p, False), "front"), "option B"),
        "B_sonar_bracket.stl": (for_printing(sonar_bracket(p), "front"), "option B"),
    }
    for h in heights:
        parts[mast_name(h)] = (for_printing(mast(P.make(h)), "back"), "mast, lens at %g mm" % h)
    return parts


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lens-height", type=float, action="append",
                    help="lens height above the floor in mm (repeatable); default: %s" % (P.MAST_HEIGHTS,))
    ap.add_argument("--out", default=os.path.join(HERE, "stl"))
    args = ap.parse_args()
    heights = args.lens_height or list(P.MAST_HEIGHTS)
    os.makedirs(args.out, exist_ok=True)
    p = P.make()
    manifest = {"units": "mm", "parts": {}, "params": {k: v for k, v in vars(p).items()}}
    for name, (man, what) in printed_parts(heights).items():
        mesh = to_trimesh(man)
        mesh.export(os.path.join(args.out, name))
        vol = mesh.volume / 1000.0
        manifest["parts"][name] = {
            "what": what, "size_mm": [round(float(v), 2) for v in mesh.extents], "volume_cm3": round(vol, 2),
            "mass_g": {k: round(vol * d * p.print_fill, 1) for k, d in p.density.items()},
        }
        print("%-32s %6.1f x %5.1f x %5.1f mm  %5.2f cm3  ~%4.1f g PETG" % (
            name, *mesh.extents, vol, vol * p.density["PETG"] * p.print_fill))
    for opt in ("A", "B"):                                     # for looking at, not for printing
        pa = P.make(P.RECOMMENDED_LENS_HEIGHT)
        scene = trimesh.util.concatenate([to_trimesh(man) for man, _ in assembly(pa, opt, 0, 30).values()])
        name = "view_only_assembly_%s_lens%03d.stl" % (opt, round(pa.lens_height))
        scene.export(os.path.join(args.out, name))
        print(name, "(assembly, look only)")
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1, default=str)


if __name__ == "__main__":
    main()
