#!/usr/bin/env python3
"""Automatic checks of the head mount.  Run after build.py:   python3 check.py     (exit code 0 = all good)

1. STL files      watertight, one body, same shape as params.py, fit the bed, lie flat, print without supports.
2. Fits           the SG90, the Camera Module 3 and the HC-SR04 (nominal sizes from params.py) go in, with the
                  clearance asked for and not much more; screw holes are where the parts' holes are.
3. Moving         nothing touches anything over the whole pan / tilt range, for options A and B and every mast.
4. Camera         the camera does not see the robot's own parts (which pitch is free for each lens).
5. Software       the lever arms given in the README reproduce the lens position of the 3D model.
"""
import json
import math
import os
import sys

import numpy as np
import manifold3d as m3
import trimesh

import build as B
import params as P

HERE = os.path.dirname(os.path.abspath(__file__))
STL = os.path.join(HERE, "stl")
PAN_RANGE = range(-90, 91, 15)          # degrees, + = left
PITCH_RANGE = range(-20, 61, 10)        # degrees, + = down
LENSES = {"standard": (66.0, 41.0), "wide": (102.0, 67.0)}     # Camera Module 3: horizontal, vertical field of view

results = []


def check(ok, text):
    results.append(bool(ok))
    print("  [%s] %s" % ("ok" if ok else "FAIL", text))


def inter(a, b):
    return (a ^ b).volume()


def load(name):
    mesh = trimesh.load(os.path.join(STL, name))
    man = m3.Manifold(m3.Mesh(vert_properties=np.asarray(mesh.vertices, np.float32),
                              tri_verts=np.asarray(mesh.faces, np.uint32)))
    return mesh, man


# ---------------------------------------------------------------- 1. STL files
def groups(mesh, mask):
    """Connected groups of the selected faces -> list of face index arrays."""
    idx = np.nonzero(mask)[0]
    if len(idx) == 0:
        return []
    sel = set(idx.tolist())
    adj = [(a, b) for a, b in mesh.face_adjacency if a in sel and b in sel]
    comps = trimesh.graph.connected_components(adj, nodes=idx, min_len=1)
    return [np.asarray(c) for c in comps]


def narrow(mesh, faces):
    """Smallest horizontal size of a group of faces (what a bridge has to span)."""
    pts = mesh.vertices[mesh.faces[faces]].reshape(-1, 3)[:, :2]
    best = 1e9
    for ang in range(0, 180, 15):
        c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        d = pts @ np.array([c, s])
        best = min(best, d.max() - d.min())
    return best


def check_stl(name, expected, p):
    print(name)
    mesh, man = load(name)
    check(mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0, "watertight, consistent, volume %.2f cm3"
          % (mesh.volume / 1000))
    check(man.status() == m3.Error.NoError and mesh.body_count == 1, "valid manifold, one single body")
    dv = (man - expected).volume() + (expected - man).volume()
    check(dv < 1.0, "same shape as params.py gives now (difference %.3f mm3) - else run build.py again" % dv)
    e = mesh.extents
    check(e[0] <= p.bed_x and e[1] <= p.bed_y and e[2] <= p.bed_z, "fits the bed: %.1f x %.1f x %.1f mm" % tuple(e))
    nz, zc = mesh.face_normals[:, 2], mesh.triangles_center[:, 2]
    on_bed = (nz < -0.99) & (zc < 0.01)
    contact = mesh.area_faces[on_bed].sum()
    check(abs(mesh.bounds[0][2]) < 1e-3 and contact > 150, "lies flat on the bed (contact %.0f mm2)" % contact)
    flat = groups(mesh, (nz < -0.99) & (zc > 0.05))
    slope = groups(mesh, (nz > -0.99) & (nz < -0.75) & (zc > 0.05))
    span = max([narrow(mesh, g) for g in flat] or [0])
    arch = max([narrow(mesh, g) for g in slope] or [0])
    check(span <= 16.0, "bridges: %d, widest gap to span %.1f mm (limit 16)" % (len(flat), span))
    check(arch <= 4.0, "overhangs steeper than 45 deg only as roofs of small holes: widest %.1f mm (limit 4)" % arch)
    return man


# ---------------------------------------------------------------- 2. fits
def pin_x(d, x0, x1, y, z):
    return B.cyl_x(d / 2, x0, x1, y, z)


def fits(p, parts):
    print("fits (nominal bought parts from params.py against the STL files)")
    cl = p.clearance
    # --- mast and pan servo (CAR frame)
    mast, pose = parts["mast"], parts["mast_pose"]
    put = lambda man: B.apply_pose(man, pose)
    check(inter(mast, put(B.pan_servo(p))) < 1e-3, "pan servo %.1f x %.1f (tabs %.1f) drops into the mast seat"
          % (p.servo_len, p.servo_wid, p.servo_tab_span))
    big = B.servo_dummy(p, grow=cl + 0.15).translate([0, 0, p.seat_z])
    check(inter(mast, put(big)) > 0.5, "... and the pocket is not loose (a servo %.2f mm bigger per side would not fit)" % (cl + 0.15))
    check(inter(mast, put(B.pan_servo(p).translate([0, 0, -0.3]))) > 0.5, "the tabs rest on the seat")
    c = p.pan_body_cx
    for s in (-1, 1):
        x = c + s * p.servo_tab_holes / 2
        thin = B.cyl_z(p.servo_screw_pilot / 2 - 0.1, p.seat_z - p.seat_t - 1, p.seat_z + 1, x, 0)
        fat = B.cyl_z(p.servo_screw_pilot / 2 + 0.3, p.seat_z - p.seat_t + 0.5, p.seat_z - 0.5, x, 0)
        check(inter(mast, put(thin)) < 1e-3 and inter(mast, put(fat)) > 0.5,
              "tab screw hole %.1f mm at x = %+.1f (holes %.1f apart)" % (p.servo_screw_pilot, x, p.servo_tab_holes))
    for s in (-1, 1):
        ok = all(inter(mast, put(B.cyl_z(1.5, -1, p.foot_t + 1, 0, s * (p.base_hole_spacing / 2 + d)))) < 1e-3
                 for d in (-p.base_hole_slot, 0, p.base_hole_slot))
        check(ok, "M3 screw passes the foot at y = %+.1f +- %.1f mm" % (s * p.base_hole_spacing / 2, p.base_hole_slot))
    wire = B.box(p.col_x0 - 5, p.col_x0 + p.wall + 1, -4, 4, p.foot_t + 0.5, p.foot_t + 3.5)
    check(inter(mast, put(wire)) < 1e-3, "the servo plug (8 x 3 mm) passes the wire exit")

    # --- yoke (PAN frame, printed as it stands)
    yoke, pose = parts["yoke"], parts["yoke_pose"]
    put = lambda man: B.apply_pose(man, pose)
    check(inter(yoke, put(B.tilt_servo(p))) < 1e-3, "tilt servo goes into its cheek from outside")
    big = B.servo_dummy(p, grow=cl + 0.15).transform(B.TILT_SERVO_T(p))
    check(inter(yoke, put(big)) > 0.5, "... and the window is not loose")
    for s in (-1, 1):
        z = p.tilt_body_cz + s * p.servo_tab_holes / 2
        check(inter(yoke, put(B.cyl_y(1.0, p.cheek_l_in - 1, p.cheek_l_out + 1, p.cam_pan_arm, z))) < 1e-3,
              "M2 screw passes the cheek at the tab hole z = %.1f" % z)
    check(inter(yoke, put(B.cyl_y(1.5, p.cheek_r_out - 1, p.cheek_r_in + 1, p.cam_pan_arm, p.tilt_axis_h))) < 1e-3,
          "M3 pivot screw passes the pivot cheek on the tilt axis")
    t = p.yoke_base_t
    horn = B.hull(B.cyl_z(p.horn_tip_d / 2, -t - 1, -t + p.horn_recess - 0.05, 0, -p.horn_len),
                  B.cyl_z(p.horn_hub_d / 2, -t - 1, -t + p.horn_recess - 0.05, 0, 0),
                  B.cyl_z(p.horn_tip_d / 2, -t - 1, -t + p.horn_recess - 0.05, 0, p.horn_len))
    check(inter(yoke, put(horn)) < 1e-3, "a double horn (hub %.1f, tips %.1f, %.1f long each side) fits the pocket under the base"
          % (p.horn_hub_d, p.horn_tip_d, p.horn_len))
    bx, by = p.b_screw_xy
    check(all(inter(yoke, put(B.cyl_z(1.5, -t - 1, 1, bx, s * by))) < 1e-3 for s in (-1, 1)),
          "M3 screws of the option-B bracket pass the base at (%.1f, +-%.1f)" % (bx, by))

    # --- cradles (TILT frame)
    for opt in ("A", "B"):
        cr, pose = parts["cradle" + opt], parts["cradle%s_pose" % opt]
        put = lambda man: B.apply_pose(man, pose)
        check(inter(cr, put(B.camera_dummy(p))) < 1e-3,
              "cradle %s: Camera Module 3 (holes %.1f x %.1f) sits on the bosses, pegs in its holes, lens in the window"
              % (opt, p.cam_hole_dx, p.cam_hole_dz))
        check(inter(cr, put(B.camera_dummy(p).translate([0.4, 0, 0]))) > 0.2, "cradle %s: the board touches the bosses" % opt)
        check(inter(cr, put(B.camera_dummy(p).translate([0, 0.5, 0]))) > 0.01 if p.cam_fix == "pegs+screws" else True,
              "cradle %s: the pegs hold the board sideways" % opt)
        zl, xb = -p.cam_lens_above_lower_holes, p.cam_board_front_x
        free = [(sy, z) for sy in (-1, 1) for z in (zl, zl + p.cam_hole_dz)
                if inter(cr, put(pin_x(2.0, xb - 3, p.plate_front_x + 1, sy * p.cam_hole_dx / 2, z))) < 1e-3]
        want = 2 if p.cam_fix == "pegs+screws" else 4
        check(len(free) == want, "cradle %s: %d M2 screw holes on the camera pattern" % (opt, len(free)))
        y_floor = p.arm_l_out - p.horn_recess
        horn = B.hull(B.cyl_y(p.horn_hub_d / 2, y_floor + 0.05, p.arm_l_out + 1, 0, 0),
                      B.cyl_y(p.horn_tip_d / 2, y_floor + 0.05, p.arm_l_out + 1, -p.horn_len, 0))
        check(inter(cr, put(horn)) < 1e-3, "cradle %s: a single horn fits the pocket of the left arm" % opt)
        screw = B.cyl_y(1.5, p.arm_r_out - 1, p.arm_r_out + 3.0, 0, 0)
        v = inter(cr, put(screw))
        check(0.5 < v < 8.0, "cradle %s: pivot hole %.1f mm for an M3 thread on the tilt axis" % (opt, p.pivot_pilot_d))

    # --- HC-SR04
    def sonar_fit(man, pose, rear_x, cz, label):
        put = lambda q: B.apply_pose(q, pose)
        check(all(inter(man, put(B.sonar_dummy(p, rear_x, cz, plug))) < 1e-3 for plug in (-1, 1)),
              "%s: HC-SR04 (cans %.1f mm, %.1f apart) goes in from behind, pins up or down" % (label, p.sonar_can_d, p.sonar_can_spacing))
        fat = [B.cyl_x(p.sonar_can_d / 2 + p.sonar_can_clear + 0.2, rear_x + 1.7, rear_x + 6, s * p.sonar_can_spacing / 2, cz)
               for s in (-1, 1)]
        check(all(inter(man, put(f)) > 0.5 for f in fat), "%s: can holes are not loose" % label)
        ok = all(inter(man, put(pin_x(p.sonar_screw_pilot - 0.2, rear_x, rear_x + 6, sy * p.sonar_hole_dx / 2,
                                      cz + sz * p.sonar_hole_dz / 2))) < 1e-3 for sy in (-1, 1) for sz in (-1, 1))
        check(ok, "%s: 4 pilot holes on the %.1f x %.1f pattern" % (label, p.sonar_hole_dx, p.sonar_hole_dz))

    sonar_fit(parts["cradleA"], parts["cradleA_pose"], p.plate_front_x - p.plate_t - 1.6, p.a_sonar_z, "cradle A")
    sonar_fit(parts["bracket"], parts["bracket_pose"], p.b_sonar_board_rear_x, -p.b_sonar_drop, "bracket B")
    br, pose = parts["bracket"], parts["bracket_pose"]
    top = -p.yoke_base_t
    thin = [B.apply_pose(B.cyl_z(p.pivot_pilot_d / 2 - 0.1, top - p.b_tab_t - 1, top + 1, bx, s * by), pose) for s in (-1, 1)]
    fat = [B.apply_pose(B.cyl_z(1.6, top - p.b_tab_t + 0.5, top - 0.5, bx, s * by), pose) for s in (-1, 1)]
    check(all(inter(br, q) < 1e-3 for q in thin) and all(inter(br, q) > 0.5 for q in fat),
          "bracket B: %.1f mm holes for an M3 thread under the yoke's screw holes" % p.pivot_pilot_d)
    check(inter(br, B.apply_pose(B.pan_yoke(p), pose)) < 1e-3
          and inter(br, B.apply_pose(B.pan_yoke(p).translate([0, 0, -0.3]), pose)) > 0.5,
          "bracket B: the tab lies under the yoke base, nothing else touches the yoke")


# ---------------------------------------------------------------- 3. moving parts
def groups_of(p, option):
    fixed = [B.mast(p), B.chassis_dummy(p), B.pan_servo(p)]
    pan_parts = [B.pan_yoke(p), B.tilt_servo(p)]
    tilt_parts = [B.cradle(p, option == "A"), B.camera_dummy(p)]
    if option == "A":
        tilt_parts.append(B.sonar_a(p))
    else:
        pan_parts += [B.sonar_bracket(p), B.sonar_b(p)]
    return fixed, pan_parts, tilt_parts


def sweep(p, option):
    """Worst overlap volume (mm3) and smallest gaps (mm) over the pan and tilt range. The gaps leave out the servo
    that carries the joint (the yoke sits on the pan servo's horn, the cradle on the tilt servo's horn)."""
    fixed, pan_parts, tilt_parts = groups_of(p, option)
    fixed_all, fixed_gap = B.union(fixed), B.union(fixed[:2])
    pan_group, tilt_group = B.union(pan_parts), B.union(tilt_parts)
    pan_gap = B.union([q for i, q in enumerate(pan_parts) if i != 1])
    worst, gap_pt, gap_fp, gap_ft = 0.0, 1e9, 1e9, 1e9
    tilted = {}
    for pitch in PITCH_RANGE:
        tilted[pitch] = B.tilt_to_pan(p, tilt_group, pitch)
        worst = max(worst, inter(pan_group, tilted[pitch]))
        gap_pt = min(gap_pt, pan_gap.min_gap(tilted[pitch], 20.0))
    for yaw in PAN_RANGE:
        worst = max(worst, inter(fixed_all, B.pan_to_car(p, pan_group, yaw)))
        gap_fp = min(gap_fp, fixed_gap.min_gap(B.pan_to_car(p, pan_group, yaw), 20.0))
        for pitch in PITCH_RANGE:
            tg = B.pan_to_car(p, tilted[pitch], yaw)
            worst = max(worst, inter(fixed_all, tg))
            gap_ft = min(gap_ft, fixed_all.min_gap(tg, 20.0))
    return worst, gap_pt, gap_fp, gap_ft


def tilt_limits(p, option):
    """Pitch range (deg, + down) the cradle can turn before it touches the pan stage."""
    _, pan_parts, tilt_parts = groups_of(p, option)
    pg, tg = B.union(pan_parts), B.union(tilt_parts)
    lo = hi = 0
    while lo > -120 and inter(pg, B.tilt_to_pan(p, tg, lo - 5)) < 1e-3:
        lo -= 5
    while hi < 120 and inter(pg, B.tilt_to_pan(p, tg, hi + 5)) < 1e-3:
        hi += 5
    return lo, hi


# ---------------------------------------------------------------- 4. what the camera sees of the robot
def lens_car(p, yaw_left, pitch_down):
    """Lens position in the CAR frame, from the 3D model's transforms."""
    pt = B.box(-0.01, 0.01, -0.01, 0.01, -0.01, 0.01).translate([p.cam_lens_arm, 0, 0])
    b = B.pan_to_car(p, B.tilt_to_pan(p, pt, pitch_down), yaw_left).bounding_box()
    return np.array([(b[0] + b[3]) / 2, (b[1] + b[4]) / 2, (b[2] + b[5]) / 2])


def own_parts_seen(p, option, pitch, fov, rng):
    """Names of the robot's own parts inside the picture at this pitch (pan 0)."""
    seen = []
    lens = lens_car(p, 0, pitch)
    c, s = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    ax, up = np.array([c, 0, -s]), np.array([s, 0, c])
    th, tv = math.tan(math.radians(fov[0] / 2)), math.tan(math.radians(fov[1] / 2))
    for name, (man, kind) in B.assembly(p, option, 0, pitch).items():
        if name in ("cradle", "camera"):
            continue
        mesh = B.to_trimesh(man)
        pts = np.vstack([mesh.vertices, trimesh.sample.sample_surface(mesh, 6000, seed=rng)[0]]) - lens
        d = pts @ ax
        inside = (d > 1.0) & (np.abs(pts[:, 1]) < th * d) & (np.abs(pts @ up) < tv * d)
        if inside.any():
            seen.append(name)
    return seen


def free_pitch(p, option, fov):
    """Steepest pitch (deg down) up to which the camera sees none of the robot's own parts, and what comes in first."""
    for pitch in range(0, 81):
        seen = own_parts_seen(p, option, pitch, fov, 1)
        if seen:
            return pitch - 1, seen
    return 80, []


# ---------------------------------------------------------------- 5. software parameters
def software_numbers(p, option):
    a, b = p.cam_pan_arm / 10, p.cam_lens_arm / 10
    out = {"cam_pan_arm_cm": round(a, 2), "cam_lens_arm_cm": round(b, 2), "cam_height_cm": round(p.lens_height / 10, 1)}
    if option == "A":
        out.update(sonic_mount="head", sonic_height_cm=round((p.lens_height + p.a_sonar_z) / 10, 1),
                   sonar_front_ahead_of_tilt_axis_cm=round(p.a_sonar_front_x / 10, 2),
                   sonar_above_optical_axis_cm=round(p.a_sonar_z / 10, 2))
    else:
        zs = p.plate_top_z + p.yoke_top_z - p.b_sonar_drop
        out.update(sonic_mount="pan", sonic_height_cm=round(zs / 10, 1),
                   sonar_front_ahead_of_pan_axis_cm=round(p.b_sonar_front_x / 10, 2),
                   sonar_below_lens_cm=round((p.lens_height - zs) / 10, 2))
    return out


def check_software(p):
    print("software lever arms (pi/car/camera_pose.py: lens_offset) against the 3D model")
    a, b = p.cam_pan_arm, p.cam_lens_arm
    err = 0.0
    ref = lens_car(p, 0, 0)
    for yaw_right in (-60, 0, 35, 90):
        for pitch in (0, 20, 45):
            y, pr = math.radians(yaw_right), math.radians(pitch)
            r = a + b * math.cos(pr)
            dx, dy, dz = r * math.sin(y), -b * math.sin(pr), r * math.cos(y) - (a + b)     # right, up, ahead
            got = lens_car(p, -yaw_right, pitch) - ref                                     # car frame: x ahead, y left
            err = max(err, abs(got[0] - dz), abs(-got[1] - dx), abs(got[2] - dy))
    check(err < 0.02, "cam_pan_arm_cm = %.2f and cam_lens_arm_cm = %.2f reproduce the model's lens position (max error %.3f mm)"
          % (a / 10, b / 10, err))
    check(abs(ref[2] + p.plate_top_z - p.lens_height) < 1e-3 and abs(ref[1]) < 1e-3,
          "lens on the car's centre line, %.1f mm above the floor when it looks horizontally" % (ref[2] + p.plate_top_z))


# ---------------------------------------------------------------- main
def main():
    p = P.make()
    if not os.path.isdir(STL):
        sys.exit("no stl/ folder: run build.py first")
    print("== 1. STL files")
    expected = B.printed_parts(P.MAST_HEIGHTS)
    mans = {name: check_stl(name, expected[name][0], p) for name in expected}

    print("== 2. fits")
    pm = P.make(P.RECOMMENDED_LENS_HEIGHT)
    parts = {
        "mast": mans[B.mast_name(pm.lens_height)], "mast_pose": B.print_pose(B.mast(pm), "back"),
        "yoke": mans["pan_yoke.stl"], "yoke_pose": B.print_pose(B.pan_yoke(p), "flat"),
        "cradleA": mans["A_tilt_cradle_cam_sonar.stl"], "cradleA_pose": B.print_pose(B.cradle(p, True), "front"),
        "cradleB": mans["B_tilt_cradle_cam.stl"], "cradleB_pose": B.print_pose(B.cradle(p, False), "front"),
        "bracket": mans["B_sonar_bracket.stl"], "bracket_pose": B.print_pose(B.sonar_bracket(p), "front"),
    }
    fits(pm, parts)

    print("== 3. moving parts: pan %+d..%+d, pitch %+d..%+d deg" % (PAN_RANGE[0], PAN_RANGE[-1], PITCH_RANGE[0], PITCH_RANGE[-1]))
    report = {"options": {}}
    for opt in ("A", "B"):
        for h in P.MAST_HEIGHTS:
            ph = P.make(h)
            worst, g_pt, g_fp, g_ft = sweep(ph, opt)
            pins = "" if opt == "A" else ", sensor pins %s" % ("down" if ph.b_header_dir < 0 else "UP")
            check(worst < 1e-3 and g_pt >= p.pivot_gap - 0.01 and min(g_fp, g_ft) >= 1.5,
                  "option %s, lens %3d mm: no contact; smallest gaps: cradle/yoke %.1f (pivot play), pan stage/mast+car %.1f, "
                  "cradle/mast+car %.1f mm%s" % (opt, h, g_pt, g_fp, g_ft, pins))
        lo, hi = tilt_limits(pm, opt)
        check(lo <= -20 and hi >= 60, "option %s: the cradle turns freely from %+d to %+d deg" % (opt, lo, hi))
        report["options"][opt] = {"tilt_free_deg": [lo, hi]}

    print("== 4. what the camera sees of the robot (pan 0; chassis shape estimated, wheels not modelled)")
    for opt in ("A", "B"):
        for h in P.MAST_HEIGHTS:
            ph = P.make(h)
            for lens, fov in LENSES.items():
                deg, first = free_pitch(ph, opt, fov)
                need = 45 if lens == "standard" else 30
                check(deg >= need, "option %s, lens %3d mm, %s lens: nothing of the robot in the picture up to %d deg down%s"
                      % (opt, h, lens, deg, (" (then: %s)" % ", ".join(first)) if first else ""))
                report["options"][opt].setdefault("free_pitch_deg", {})["%d_%s" % (h, lens)] = [deg, first]

    print("== 5. software")
    check_software(pm)
    for opt in ("A", "B"):
        report["options"][opt]["software"] = {int(h): software_numbers(P.make(h), opt) for h in P.MAST_HEIGHTS}
        print("  option %s:" % opt, json.dumps(report["options"][opt]["software"][int(pm.lens_height)]))
    with open(os.path.join(HERE, "check_report.json"), "w") as f:
        json.dump(report, f, indent=1)

    bad = results.count(False)
    print("\n%d checks, %d failed" % (len(results), bad))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
