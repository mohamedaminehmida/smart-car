#!/usr/bin/env python3
"""Exact CAD (B-rep) of the final head, option A, with CadQuery: STEP files and the geometry of the drawings.

    pip install cadquery            (once; brings OpenCascade)
    python3 cad.py                  (writes cad/*.step, cad/*.stl, cad/*.3mf and checks them against build.py)

build.py (manifold3d, meshes) is the geometry that check.py verifies (fits, collisions over the whole pan / tilt
range, camera view). This file builds THE SAME parts from THE SAME params.py as exact solids, so that the STEP
files and the dimensioned drawings are true CAD, and compares the two (`compare()`): they must agree within the
faceting of the meshes (circles are 64-gons in build.py, true circles here).

Frames (as in params.py):
    CAR  frame: origin on the pan axis, on the TOP surface of the acrylic plate; x forward, y left, z up.
    PAN  frame: origin on the pan axis, on the top surface of the yoke base; turns with the pan servo.
    TILT frame: origin on the tilt axis, in the middle of the cradle; x = optical axis of the camera.
"""
import math
import os
import sys

import cadquery as cq
import numpy as np

import params as P

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "cad")
EPS = 0.02


# ------------------------------------------------------------------ primitives
def V(x, y, z):
    return cq.Vector(float(x), float(y), float(z))


def box(x0, x1, y0, y1, z0, z1):
    return cq.Solid.makeBox(x1 - x0, y1 - y0, z1 - z0, V(x0, y0, z0))


def cyl_z(r, z0, z1, x=0.0, y=0.0):
    return cq.Solid.makeCylinder(r, z1 - z0, V(x, y, z0), V(0, 0, 1))


def cyl_y(r, y0, y1, x=0.0, z=0.0):
    return cq.Solid.makeCylinder(r, y1 - y0, V(x, y0, z), V(0, 1, 0))


def cyl_x(r, x0, x1, y=0.0, z=0.0):
    return cq.Solid.makeCylinder(r, x1 - x0, V(x0, y, z), V(1, 0, 0))


def union(parts):
    out = parts[0]
    for q in parts[1:]:
        out = out.fuse(q)
    return out.clean()


def cut(a, parts):
    return a.cut(*parts).clean() if parts else a


# 2D convex hull of circles (points = circles of radius 0), EXACT: tangent lines and arcs
def _hull_order(circles):
    """Circles on the hull, in counter-clockwise order (support function sampled densely)."""
    seq = []
    for k in range(2048):
        a = 2 * math.pi * k / 2048
        u = (math.cos(a), math.sin(a))
        i = max(range(len(circles)), key=lambda j: circles[j][0] * u[0] + circles[j][1] * u[1] + circles[j][2] + 1e-9 * j)
        if not seq or seq[-1] != i:
            seq.append(i)
    while len(seq) > 1 and seq[0] == seq[-1]:
        seq.pop()
    return seq


def _tangent(c1, c2):
    """Outer tangent from circle c1 to circle c2 with both on the LEFT... returns the two touch points (CCW hull)."""
    (x1, y1, r1), (x2, y2, r2) = c1, c2
    dx, dy = x2 - x1, y2 - y1
    d = math.hypot(dx, dy)
    a = math.atan2(dy, dx)
    b = math.acos(max(-1.0, min(1.0, (r1 - r2) / d)))
    n = a - b                                  # outward normal of the tangent (hull to the left = CCW)
    return (x1 + r1 * math.cos(n), y1 + r1 * math.sin(n)), (x2 + r2 * math.cos(n), y2 + r2 * math.sin(n)), n


def hull_face_xy(circles):
    """Planar face (z = 0) = convex hull of the circles [(x, y, r)], r = 0 for corner points."""
    order = _hull_order(circles)
    if len(order) == 1:
        x, y, r = circles[order[0]]
        return cq.Face.makeFromWires(cq.Wire.makeCircle(r, V(x, y, 0), V(0, 0, 1)))
    tans = [_tangent(circles[order[k]], circles[order[(k + 1) % len(order)]]) for k in range(len(order))]
    edges = []
    for k in range(len(order)):
        p_in = tans[k - 1][1]                  # arrival on circle order[k]
        p_out = tans[k][0]                     # departure from circle order[k]
        x, y, r = circles[order[k]]
        if r > 1e-9:
            a0, a1 = tans[k - 1][2], tans[k][2]
            while a1 < a0:
                a1 += 2 * math.pi
            if a1 - a0 > 1e-4 and math.hypot(p_out[0] - p_in[0], p_out[1] - p_in[1]) > 1e-4:
                am = 0.5 * (a0 + a1)
                edges.append(cq.Edge.makeThreePointArc(V(*p_in, 0), V(x + r * math.cos(am), y + r * math.sin(am), 0),
                                                       V(*p_out, 0)))
        a, b = tans[k][0], tans[k][1]
        if math.hypot(b[0] - a[0], b[1] - a[1]) > 1e-4:
            edges.append(cq.Edge.makeLine(V(*a, 0), V(*b, 0)))
    return cq.Face.makeFromWires(cq.Wire.assembleEdges(edges))


def poly_face_xy(pts):
    return cq.Face.makeFromWires(cq.Wire.makePolygon([V(x, y, 0) for x, y in pts], close=True))


def _extrude(face, length):
    return cq.Solid.extrudeLinear(face, V(0, 0, length))


def _trsf(rows):
    from OCP.gp import gp_Trsf
    t = gp_Trsf()
    t.SetValues(*[float(v) for r in rows for v in r])
    return t


def _place(solid, rows):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    return cq.Solid(BRepBuilderAPI_Transform(solid.wrapped, _trsf(rows), True).Shape())


def prism_z(face, z0, z1):
    return _extrude(face, z1 - z0).translate(V(0, 0, z0))


def prism_x(face_yz, x0, x1):
    """Profile drawn with (a, b) = (y, z), extruded along x."""
    return _place(_extrude(face_yz, x1 - x0), [[0, 0, 1, x0], [1, 0, 0, 0], [0, 1, 0, 0]])


def prism_y(face_zx, y0, y1):
    """Profile drawn with (a, b) = (z, x), extruded along y."""
    return _place(_extrude(face_zx, y1 - y0), [[0, 1, 0, 0], [0, 0, 1, y0], [1, 0, 0, 0]])


def rect_pts(a0, a1, b0, b1):
    return [(a0, b0, 0.0), (a1, b0, 0.0), (a1, b1, 0.0), (a0, b1, 0.0)]


def rbox(x0, x1, y0, y1, z0, z1, r):
    return prism_z(hull_face_xy([(x, y, r) for x in (x0 + r, x1 - r) for y in (y0 + r, y1 - r)]), z0, z1)


def slot_z(r, a, b, z0, z1):
    """Stadium (hull of two circles of radius r at a = (x, y), b = (x, y)) along z."""
    return prism_z(hull_face_xy([(a[0], a[1], r), (b[0], b[1], r)]), z0, z1)


def slot_y(r, a, b, y0, y1):
    """Stadium in the x-z plane, a = (x, z), b = (x, z), extruded along y."""
    return prism_y(hull_face_xy([(a[1], a[0], r), (b[1], b[0], r)]), y0, y1)


# ------------------------------------------------------------------ printed parts (same construction as build.py)
def mast(p):
    """CAR frame."""
    x0, x1, hw, zs = p.col_x0, p.col_x1, p.col_half_w, p.seat_z
    iw = p.col_inner_w / 2
    body = box(x0, x1, -hw, hw, 0, zs)
    foot = rbox(x0, x1, -p.foot_half_w, p.foot_half_w, 0, p.foot_t, 3.0)
    gus = []
    for s in (-1, 1):
        pts = [(s * (hw - 1), p.foot_t - 1), (s * (p.foot_half_w - 3), p.foot_t - 1), (s * (p.foot_half_w - 3), p.foot_t),
               (s * hw, p.foot_t + p.gusset_h), (s * (hw - 1), p.foot_t + p.gusset_h)]
        if s < 0:
            pts = pts[::-1]
        gus.append(prism_x(poly_face_xy(pts), x0, x0 + p.wall))
    solid = union([body, foot] + gus)
    cavity = box(x0 + p.wall, x1 - p.wall, -iw, iw, p.foot_t, zs - p.seat_t)
    open_front = box(x1 - p.wall - EPS, x1 + EPS, -iw, iw, max(p.foot_t, zs - p.col_open_h), zs - p.seat_t)
    c = p.pan_body_cx
    window = box(c - p.pocket_len / 2, c + p.pocket_len / 2, -p.pocket_wid / 2, p.pocket_wid / 2, zs - p.seat_t - EPS, zs + EPS)
    tabs = [cyl_z(p.servo_screw_pilot / 2, zs - p.seat_t - EPS, zs + EPS, c + s * p.servo_tab_holes / 2, 0) for s in (-1, 1)]
    wire = box(x0 - EPS, x0 + p.wall + EPS, -p.wire_exit_w / 2, p.wire_exit_w / 2, p.foot_t, p.foot_t + p.wire_exit_h)
    slots = [slot_z(p.base_hole_d / 2, (0, s * p.base_hole_spacing / 2 - p.base_hole_slot),
                    (0, s * p.base_hole_spacing / 2 + p.base_hole_slot), -EPS, p.foot_t + EPS) for s in (-1, 1)]
    return cut(solid, [cavity, open_front, window, wire] + tabs + slots)


def pan_yoke(p):
    """PAN frame."""
    a, ht, t = p.cam_pan_arm, p.tilt_axis_h, p.yoke_base_t
    hx = p.pocket_wid / 2 + p.cheek_margin
    xb0, xb1 = -(p.horn_hub_d / 2 + 5.4), a + hx
    rib_d = 5.0
    y0, y1 = p.cheek_r_out - rib_d, p.cheek_l_out
    base = rbox(xb0, xb1, y0, y1, -t, 0, 2.5)
    cz = p.tilt_body_cz
    top = cz + p.servo_tab_span / 2 + 1.5
    cheek_l = box(a - hx, a + hx, p.cheek_l_in, p.cheek_l_out, -t / 2, top)
    ribs = []

    def rib(pts_yz, xa, xb):
        return prism_x(poly_face_xy(pts_yz), xa, xb)
    for s in (-1, 1):
        xa, xb = sorted((a + s * hx, a + s * (hx - p.rib_t)))
        ribs.append(rib([(p.cheek_l_in + 1, -1), (p.cheek_l_in + 1, 18.0), (p.cheek_l_in, 18.0), (p.cheek_l_in - 6.0, 0),
                         (p.cheek_l_in - 6.0, -1)][::-1], xa, xb))
    window = box(a - p.pocket_wid / 2, a + p.pocket_wid / 2, p.cheek_l_in - EPS, p.cheek_l_out + EPS,
                 cz - p.pocket_len / 2, cz + p.pocket_len / 2)
    tabs = [cyl_y(p.m2_clear / 2, p.cheek_l_in - EPS, p.cheek_l_out + EPS, a, cz + s * p.servo_tab_holes / 2) for s in (-1, 1)]
    pr = 7.0
    # pivot cheek: hull of a low box and a disc around the tilt axis, in the x-z plane (profile drawn as (z, x))
    cheek_r = prism_y(hull_face_xy([(-t / 2, a - pr, 0), (-t / 2, a + pr, 0), (1.0, a - pr, 0), (1.0, a + pr, 0), (ht, a, pr)]),
                      p.cheek_r_out, p.cheek_r_in)
    for s in (-1, 1):
        xa, xb = sorted((a + s * pr, a + s * (pr - p.rib_t)))
        ribs.append(rib([(p.cheek_r_out + 1, -1), (p.cheek_r_out - rib_d + 0.5, -1), (p.cheek_r_out - rib_d + 0.5, 0),
                         (p.cheek_r_out, 16.0), (p.cheek_r_out + 1, 16.0)], xa, xb))
    pivot = cyl_y(p.pivot_hole_d / 2, p.cheek_r_out - EPS, p.cheek_r_in + EPS, a, ht)
    rh, rt = p.horn_hub_d / 2 + p.clearance, p.horn_tip_d / 2 + p.clearance
    recess = prism_z(hull_face_xy([(0, -p.horn_len, rt), (0, 0, rh), (0, p.horn_len, rt)]), -t - EPS, -t + p.horn_recess)
    slots = [slot_z(p.horn_slot_w / 2, (0, s * p.horn_slot_from), (0, s * p.horn_slot_to), -t - EPS, EPS) for s in (-1, 1)]
    centre = cyl_z(p.horn_centre_d / 2, -t - EPS, EPS).fuse(cyl_z(p.horn_centre_head_d / 2, -1.2, EPS))
    bx, by = p.b_screw_xy
    bracket = [cyl_z(p.m3_clear / 2, -t - EPS, EPS, bx, s * by) for s in (-1, 1)]
    return cut(union([base, cheek_l, cheek_r] + ribs), [window, pivot, recess, centre] + tabs + slots + bracket)


def cradle(p, with_sonar=True):
    """TILT frame. Option A when with_sonar."""
    xf, xr = p.plate_front_x, p.plate_front_x - p.plate_t
    ah = p.arm_half_h
    plate = box(xr, xf, p.arm_r_out, p.arm_l_out, -p.plate_below, p.plate_above)
    back = -(p.horn_len + 3.0)
    # arms: hull in the x-z plane (profile drawn as (z, x)), extruded along y
    arm_l = prism_y(hull_face_xy(rect_pts(-ah, ah, -1, xr + 1) + [(0, 0, ah), (0, back + 4.2, 4.2)]),
                    p.cradle_inner_half, p.arm_l_out)
    arm_r = prism_y(hull_face_xy(rect_pts(-ah, ah, -1, xr + 1) + [(0, 0, ah)]), p.arm_r_out, -p.cradle_inner_half)
    solids = [plate, arm_l, arm_r]
    zl = -p.cam_lens_above_lower_holes
    xb = p.cam_board_front_x
    cuts = [box(xr - p.cam_boss_h - EPS, xf + EPS, -p.cam_window / 2, p.cam_window / 2, -p.cam_window / 2, p.cam_window_top)]
    for sy in (-1, 1):
        for row, z in enumerate((zl, zl + p.cam_hole_dz)):
            y = sy * p.cam_hole_dx / 2
            solids.append(cyl_x(p.cam_boss_d / 2, xb, xr + 1, y, z))
            peg = p.cam_fix == "pegs+screws" and ((sy > 0) == (row == 1))
            if peg:
                solids.append(cyl_x(p.cam_peg_d / 2, xb - p.cam_peg_len, xb + 0.6, y, z))
            else:
                cuts.append(cyl_x(p.m2_clear / 2, xb - EPS, xf + EPS, y, z))
    rh, rt = p.horn_hub_d / 2 + p.clearance, p.horn_tip_d / 2 + p.clearance
    y_floor = p.arm_l_out - p.horn_recess
    cuts.append(prism_y(hull_face_xy([(0, 0, rh), (0, -p.horn_len, rt)]), y_floor, p.arm_l_out + EPS))
    cuts.append(cyl_y(2.4, p.cradle_inner_half - EPS, p.arm_l_out + EPS, 0, 0))
    cuts.append(slot_y(p.horn_slot_w / 2, (-p.horn_slot_from - 3.0, 0), (-p.horn_slot_to, 0), p.cradle_inner_half - EPS,
                       p.arm_l_out + EPS))
    depth = p.pivot_screw_len - p.cheek_t - p.pivot_gap - 0.3
    cuts.append(cyl_y(p.pivot_pilot_d / 2, p.arm_r_out - EPS, p.arm_r_out + depth, 0, 0))
    if with_sonar:
        hw, cz, h = p.a_plate_half_w, p.a_sonar_z, p.sonar_board_h / 2
        z0, z1 = cz - h - 2.5, cz + h + 2.4
        solids.append(box(xr, xf, -hw, hw, z0, z1))
        for s in (-1, 1):
            ya, yb = sorted((s * hw, s * 8.0))
            solids.append(box(xr - 4.0, xr + 1, ya, yb, z1 - p.rib_t, z1))
        r = p.sonar_can_d / 2 + p.sonar_can_clear
        cuts += [cyl_x(r, xr - EPS, xf + EPS, s * p.sonar_can_spacing / 2, cz) for s in (-1, 1)]
        cuts.append(box(xr - EPS, xf + EPS, -p.sonar_xtal_w / 2, p.sonar_xtal_w / 2, cz - p.sonar_xtal_h / 2, cz + p.sonar_xtal_h / 2))
        cuts += [cyl_x(p.sonar_screw_pilot / 2, xr - EPS, xf + EPS, sy * p.sonar_hole_dx / 2, cz + sz * p.sonar_hole_dz / 2)
                 for sy in (-1, 1) for sz in (-1, 1)]
    return cut(union(solids), cuts)


def fit_test(p):
    t = 3.0
    plate = rbox(0, 62, 0, 44, 0, t, 2.0)
    cuts = [box(4, 4 + p.pocket_wid, 22 - p.pocket_len / 2, 22 + p.pocket_len / 2, -EPS, t + EPS)]
    cuts += [cyl_z(p.servo_screw_pilot / 2, -EPS, t + EPS, 4 + p.pocket_wid / 2, 22 + s * p.servo_tab_holes / 2) for s in (-1, 1)]
    cuts.append(cyl_z(p.sonar_can_d / 2 + p.sonar_can_clear, -EPS, t + EPS, 30, 12))
    rh, rt = p.horn_hub_d / 2 + p.clearance, p.horn_tip_d / 2 + p.clearance
    cuts.append(prism_z(hull_face_xy([(24, 33, rh), (24 + p.horn_len, 33, rt)]), t - p.horn_recess, t + EPS))
    cuts.append(slot_z(p.horn_slot_w / 2, (24 + p.horn_slot_from, 33), (24 + p.horn_slot_to, 33), -EPS, t + EPS))
    cuts.append(cyl_z(p.horn_centre_d / 2, -EPS, t + EPS, 24, 33))
    for y, d in ((6, p.base_hole_d), (13, p.m3_clear), (20, p.pivot_pilot_d), (26, p.m2_clear), (31, p.servo_screw_pilot),
                 (36, p.sonar_screw_pilot)):
        cuts.append(cyl_z(d / 2, -EPS, t + EPS, 47, y))
    solids = [plate]
    for s in (-1, 1):
        y = 22 + s * p.cam_hole_dx / 2
        solids.append(cyl_z(p.cam_boss_d / 2, t - 1, t + p.cam_boss_h, 56, y))
        solids.append(cyl_z(p.cam_peg_d / 2, t, t + p.cam_boss_h + p.cam_peg_len, 56, y))
    return cut(union(solids), cuts)


# ------------------------------------------------------------------ bought parts (simplified, for the assembly)
def servo_dummy(p):
    c, L, W = -p.servo_shaft_off, p.servo_len / 2, p.servo_wid / 2
    return union([
        box(c - L, c + L, -W, W, -p.servo_tab_z, p.servo_top_above_tab),
        box(c - p.servo_tab_span / 2, c + p.servo_tab_span / 2, -W, W, 0, p.servo_tab_t),
        cyl_z(p.servo_turret_r, p.servo_top_above_tab - 0.1, p.servo_turret_above_tab),
        cyl_z(2.4, p.servo_turret_above_tab - 0.1, p.servo_horn_top_above_tab - p.horn_recess),
    ])


def horn_dummy(p, double):
    """Horn in the servo frame (shaft along +z), its top face at servo_horn_top_above_tab."""
    z1 = p.servo_horn_top_above_tab
    z0 = z1 - p.horn_recess
    c = [(0, 0, p.horn_hub_d / 2), (-p.horn_len, 0, p.horn_tip_d / 2)]
    if double:
        c.append((p.horn_len, 0, p.horn_tip_d / 2))
    return prism_z(hull_face_xy(c), z0, z1)


def tilt_horn_dummy(p):
    """Single-arm horn lying in the cradle's pocket (TILT frame), arm pointing backwards."""
    y1 = p.arm_l_out
    return prism_y(hull_face_xy([(0, 0, p.horn_hub_d / 2), (0, -p.horn_len, p.horn_tip_d / 2)]), y1 - p.horn_recess, y1)


def camera_dummy(p):
    xb, zl = p.cam_board_front_x, -p.cam_lens_above_lower_holes
    z0, w = zl - p.cam_board_below_lower_holes, p.cam_board_w / 2
    board = box(xb - 1.0, xb, -w, w, z0, z0 + p.cam_board_h)
    holes = [cyl_x(1.1, xb - 1.1, xb + 0.1, sy * p.cam_hole_dx / 2, z) for sy in (-1, 1) for z in (zl, zl + p.cam_hole_dz)]
    board = cut(board, holes)
    lens = box(xb - 0.1, xb + 8.0, -5.5, 5.5, -5.5, 5.5).fuse(cyl_x(3.6, xb + 7.9, xb + 9.0))
    return union([board, lens, box(xb - 3.9, xb - 0.9, -10.5, 10.5, z0, z0 + 5.5)])


def sonar_dummy(p):
    """Option A: on the cradle (TILT frame), pins up."""
    board_rear_x = p.plate_front_x - p.plate_t - 1.6
    cz = p.a_sonar_z
    w, h = p.sonar_board_w / 2, p.sonar_board_h / 2
    xf = board_rear_x + 1.6
    board = cut(box(board_rear_x, xf, -w, w, cz - h, cz + h),
                [cyl_x(0.7, board_rear_x - 0.1, xf + 0.1, sy * p.sonar_hole_dx / 2, cz + sz * p.sonar_hole_dz / 2)
                 for sy in (-1, 1) for sz in (-1, 1)])
    cans = [cyl_x(p.sonar_can_d / 2, xf - 0.1, xf + p.sonar_can_h, s * p.sonar_can_spacing / 2, cz) for s in (-1, 1)]
    pins = [box(board_rear_x - 2.5, board_rear_x - 0.1, -5.08 + 2.54 * k - 0.32, -5.08 + 2.54 * k + 0.32, cz + h - 2.5, cz + h + 6.0)
            for k in range(4)]
    return union([board, box(board_rear_x - 2.0, board_rear_x + 0.1, -12, 12, cz - 6, cz + 6)] + cans + pins)


def plate_dummy(p):
    """A piece of the Freenove acrylic plate (3 mm) with the LED and buzzer modules in front, CAR frame."""
    plate = cut(box(-60, 16, -55, 55, -3, 0), [cyl_z(1.6, -3.1, 0.1, 0, s * p.base_hole_spacing / 2) for s in (-1, 1)])
    led = box(11, 34, 8, 25, 6, p.module_top_z)
    buz = box(11, 34, -25, -8, 6, p.module_top_z)
    return union([plate, led, buz])


# ------------------------------------------------------------------ placing
def loc_pan(p, yaw_left=0.0):
    return cq.Location(V(0, 0, p.yoke_top_z)) * cq.Location(V(0, 0, 0), V(0, 0, 1), yaw_left)


def loc_tilt(p, pitch_down=0.0):
    # manifold's rotate([0, pitch, 0]) = rotation about +y by +pitch (nose down for +pitch)
    return cq.Location(V(p.cam_pan_arm, 0, p.tilt_axis_h)) * cq.Location(V(0, 0, 0), V(0, 1, 0), pitch_down)


def tilt_servo_loc(p):
    """Servo frame -> PAN frame (same matrix as build.TILT_SERVO_T)."""
    return cq.Location(_trsf([[0, -1, 0, p.cam_pan_arm], [0, 0, -1, p.cheek_l_out + p.servo_tab_t], [1, 0, 0, p.tilt_axis_h]]))


def tilt_horn_loc(p):
    """The tilt horn lies in the cradle's pocket, arm pointing backwards (TILT frame: the shaft is the -y axis... the
    servo frame's +z is the TILT frame's -y, its -x the TILT frame's -x)."""
    return tilt_servo_loc(p)


PART_INFO = {
    # key: (file stem, part number, name, colour)
    "cradle": ("P1_tilt_cradle_cam_sonar", "G7-HEAD-P1", "Tilt cradle (camera + HC-SR04)", (0.35, 0.70, 0.43)),
    "pan_yoke": ("P2_pan_yoke", "G7-HEAD-P2", "Pan yoke", (0.24, 0.55, 0.86)),
    "mast": ("P3_mast_lens180", "G7-HEAD-P3", "Mast (lens 180 mm)", (0.93, 0.54, 0.16)),
    "fit_test": ("P0_fit_test", "G7-HEAD-P0", "Fit-test coupon", (0.75, 0.75, 0.75)),
}


def parts(p=None):
    p = p or P.make()
    return {"cradle": cradle(p, True), "pan_yoke": pan_yoke(p), "mast": mast(p), "fit_test": fit_test(p)}


def assembly(p, yaw_left=0.0, pitch_down=0.0, with_plate=True, solids=None):
    """cq.Assembly of the head in the CAR frame (origin: pan axis on the acrylic plate)."""
    s = solids or parts(p)
    a = cq.Assembly(name="G7_head_A_v%s" % P.VERSION)
    grey = cq.Color(0.62, 0.64, 0.68)
    if with_plate:
        a.add(plate_dummy(p), name="freenove_plate_and_modules", color=cq.Color(0.30, 0.30, 0.33, 0.6))
    a.add(s["mast"], name="P3_mast", color=cq.Color(*PART_INFO["mast"][3]))
    a.add(servo_dummy(p), name="pan_servo_SG90", loc=cq.Location(V(0, 0, p.seat_z)), color=grey)
    pan = loc_pan(p, yaw_left)
    a.add(s["pan_yoke"], name="P2_pan_yoke", loc=pan, color=cq.Color(*PART_INFO["pan_yoke"][3]))
    a.add(horn_dummy(p, True), name="pan_horn", loc=cq.Location(V(0, 0, p.seat_z)) * cq.Location(V(0, 0, 0), V(0, 0, 1), yaw_left + 90),
          color=cq.Color(0.95, 0.95, 0.95))
    a.add(servo_dummy(p), name="tilt_servo_SG90", loc=pan * tilt_servo_loc(p), color=grey)
    tl = pan * loc_tilt(p, pitch_down)
    a.add(s["cradle"], name="P1_tilt_cradle", loc=tl, color=cq.Color(*PART_INFO["cradle"][3]))
    a.add(camera_dummy(p), name="camera_module_3", loc=tl, color=cq.Color(0.92, 0.80, 0.24))
    a.add(sonar_dummy(p), name="HC-SR04", loc=tl, color=cq.Color(0.16, 0.35, 0.67))
    return a


# ------------------------------------------------------------------ printing orientation (as build.PRINT_HOW)
PRINT_ROT = {"mast": (0, -90, 0), "pan_yoke": (0, 0, 0), "cradle": (0, 90, 0), "fit_test": (0, 0, 0)}


def rotate_xyz(shape, rot):
    out = shape
    for axis, ang in zip(((1, 0, 0), (0, 1, 0), (0, 0, 1)), rot):
        if ang:
            out = out.rotate(V(0, 0, 0), V(*axis), ang)
    return out


def for_printing(key, shape):
    s = rotate_xyz(shape, PRINT_ROT[key])
    bb = s.BoundingBox()
    return s.translate(V(-(bb.xmin + bb.xmax) / 2, -(bb.ymin + bb.ymax) / 2, -bb.zmin))


# ------------------------------------------------------------------ meshes
def to_trimesh(shape, tol=0.02, ang=0.15):
    import trimesh
    verts, tris = shape.tessellate(tol, ang)
    return trimesh.Trimesh(vertices=np.array([v.toTuple() for v in verts]), faces=np.array(tris), process=True)


def compare(p=None):
    """CadQuery solids against build.py meshes (same params): volumes and the volume of their difference."""
    import manifold3d as m3
    import build as B
    p = p or P.make()
    ref = {"cradle": B.cradle(p, True), "pan_yoke": B.pan_yoke(p), "mast": B.mast(p), "fit_test": B.fit_test(p)}
    out = {}
    for k, s in parts(p).items():
        mesh = to_trimesh(s, 0.01, 0.1)
        man = m3.Manifold(m3.Mesh(vert_properties=np.asarray(mesh.vertices, np.float32), tri_verts=np.asarray(mesh.faces, np.uint32)))
        diff = (man - ref[k]).volume() + (ref[k] - man).volume()
        out[k] = {"volume_cad_mm3": round(s.Volume(), 1), "volume_mesh_mm3": round(ref[k].volume(), 1),
                  "sym_diff_mm3": round(diff, 2), "valid": bool(s.isValid()), "solids": len(s.Solids())}
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    p = P.make()
    s = parts(p)
    for k, shape in s.items():
        stem = PART_INFO[k][0]
        cq.exporters.export(shape, os.path.join(OUT, stem + "_working_position.step"))
        pr = for_printing(k, shape)
        cq.exporters.export(pr, os.path.join(OUT, stem + ".step"))
        cq.exporters.export(pr, os.path.join(OUT, stem + ".stl"), tolerance=0.01, angularTolerance=0.1)
        cq.exporters.export(pr, os.path.join(OUT, stem + ".3mf"), tolerance=0.01, angularTolerance=0.1)
        bb = pr.BoundingBox()
        print("%-34s %6.1f x %5.1f x %5.1f mm (as printed)  %6.0f mm3  valid=%s" % (stem, bb.xlen, bb.ylen, bb.zlen, shape.Volume(), shape.isValid()))
    asm = assembly(p, 0, 30, solids=s)
    asm.save(os.path.join(OUT, "G7_head_A_v%s_assembly_pitch30.step" % P.VERSION))
    print("assembly STEP written")
    res = compare(p)
    bad = False
    for k, r in res.items():
        rel = r["sym_diff_mm3"] / r["volume_cad_mm3"]
        ok = r["valid"] and r["solids"] == 1 and rel < 0.01
        bad |= not ok
        print("  compare %-9s CAD %8.1f mm3  mesh %8.1f mm3  difference %6.2f mm3 (%.2f %%)  one valid solid: %s  [%s]"
              % (k, r["volume_cad_mm3"], r["volume_mesh_mm3"], r["sym_diff_mm3"], 100 * rel, r["valid"] and r["solids"] == 1,
                 "ok" if ok else "FAIL"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
