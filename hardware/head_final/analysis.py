#!/usr/bin/env python3
"""Engineering numbers behind the README (masses, servo loads, stability, stiffness, camera and sensor geometry).

    python3 analysis.py [--material PETG|PLA]      prints Markdown tables

Everything is computed from params.py and the 3D model. Inputs that are ESTIMATES (car mass, centre of gravity,
servo torque, material stiffness) are named as such in params.py and in the README: the results are orders of
magnitude to compare designs, not measurements.
"""
import argparse
import math

import numpy as np

import build as B
import params as P

G = 9.81
SERVO_STALL_KGCM = 1.6        # SG90 at 4.8 V (datasheets: 1.6 .. 1.8)
SERVO_SPEED_S_PER_60 = 0.10   # no load, 4.8 V
HFOV, VFOV, WIDTH = 66.0, 41.0, 640      # Camera Module 3 standard lens, the 640 x 480 stream of the car
BEAM = 15.0                   # HC-SR04 half angle (datasheet); echoes mostly come from the inner half


def bodies(p, option, pitch=0.0, material="PETG"):
    """{name: (mass g, centre xyz in the CAR frame mm, inertia tensor about that centre g mm2)} at pan 0."""
    out = {}
    given = {"pan_servo": p.mass_servo, "tilt_servo": p.mass_servo, "camera": p.mass_camera, "sonar": p.mass_sonar}
    for name, (man, kind) in B.assembly(p, option, 0.0, pitch, with_chassis=False).items():
        mesh = B.to_trimesh(man)
        vol = mesh.volume / 1000.0
        mass = given[name] if kind == "bought" else vol * p.density[material] * p.print_fill
        inertia = mesh.moment_inertia * (mass / mesh.volume)
        out[name] = (mass, np.array(mesh.center_mass), inertia)
    return out


TILT_GROUP = {"A": ("cradle", "camera", "sonar"), "B": ("cradle", "camera")}
PAN_GROUP = {"A": ("pan_yoke", "tilt_servo", "cradle", "camera", "sonar"),
             "B": ("pan_yoke", "tilt_servo", "cradle", "camera", "sonar", "sonar_bracket")}


def group(bod, names, extra=0.0):
    m = sum(bod[n][0] for n in names)
    c = sum(bod[n][0] * bod[n][1] for n in names) / m
    return m + extra, c


def inertia_about(bod, names, point, axis):
    """Moment of inertia (g mm2) of a group about an axis through `point`."""
    axis = np.asarray(axis, float)
    total = 0.0
    for n in names:
        m, c, I = bod[n]
        d = c - point
        d_perp = d - axis * (d @ axis)
        total += axis @ I @ axis + m * (d_perp @ d_perp)
    return total


def servo_loads(p, option, material):
    tilt_axis = np.array([p.cam_pan_arm, 0, p.yoke_top_z + p.tilt_axis_h])
    worst_t, worst_pitch = 0.0, 0
    for pitch in range(-20, 61, 5):
        bod = bodies(p, option, pitch, material)
        m, c = group(bod, TILT_GROUP[option])
        t = m / 1000 * abs(c[0] - tilt_axis[0]) / 10          # kg cm
        if t > worst_t:
            worst_t, worst_pitch = t, pitch
    bod = bodies(p, option, 30, material)
    m_t, c_t = group(bod, TILT_GROUP[option])
    i_t = inertia_about(bod, TILT_GROUP[option], tilt_axis, [0, 1, 0])
    m_p, c_p = group(bod, PAN_GROUP[option], p.mass_screws_head)
    r_p = math.hypot(c_p[0], c_p[1])
    i_p = inertia_about(bod, PAN_GROUP[option], np.zeros(3), [0, 0, 1])
    stall_nm = SERVO_STALL_KGCM * G / 100
    omega = math.radians(60) / SERVO_SPEED_S_PER_60
    return {
        "tilt_mass_g": m_t, "tilt_torque_kgcm": worst_t, "tilt_torque_pitch": worst_pitch,
        "tilt_load_pct": 100 * worst_t / SERVO_STALL_KGCM,
        "tilt_inertia_gcm2": i_t / 100, "tilt_spinup_ms": 1000 * omega * (i_t * 1e-9) / stall_nm,
        "pan_mass_g": m_p, "pan_cg_r_mm": r_p, "pan_cg": c_p,
        "pan_torque_05g_kgcm": m_p / 1000 * 0.5 * r_p / 10, "pan_load_pct": 100 * (m_p / 1000 * 0.5 * r_p / 10) / SERVO_STALL_KGCM,
        "pan_shaft_bending_kgcm": m_p / 1000 * r_p / 10,
        "pan_inertia_gcm2": i_p / 100, "pan_spinup_ms": 1000 * omega * (i_p * 1e-9) / stall_nm,
    }


def stability(p, option, material):
    bod = bodies(p, option, 30, material)
    names = list(bod)
    m_new, c_new = group(bod, names, p.mass_screws_head + 3.0)           # + mast screws
    h_new = c_new[2] + p.plate_top_z
    m_car = p.car_mass - p.old_head_mass + m_new
    h_car = (p.car_mass * p.car_cg_h - p.old_head_mass * p.old_head_cg_h + m_new * h_new) / m_car
    half = p.track / 2 * p.cg_from_rear_frac                             # CG to the tipping line (front wheel - rear wheel)
    return {"head_mass_g": m_new, "head_cg_h_mm": h_new, "car_mass_g": m_car, "car_cg_h_mm": h_car,
            "cg_rise_mm": h_car - p.car_cg_h, "tip_g_now": half / p.car_cg_h, "tip_g_new": half / h_car,
            "brake_tip_g": (1 - p.cg_from_rear_frac) * p.wheelbase / h_car}


def mast_stiffness(p, option, material):
    """First bending / twisting frequencies of the mast as a beam clamped at its foot with the head on top."""
    E = p.youngs_gpa[material] * 1e9 * 0.8                               # printed walls are not as stiff as the raw plastic
    Gs = E / 2.7
    bx, by, t = (p.col_x1 - p.col_x0) / 1000, 2 * p.col_half_w / 1000, p.wall / 1000
    i_side = (bx * by ** 3 - (bx - 2 * t) * (by - 2 * t) ** 3) / 12        # bending sideways (weak direction)
    i_fore = (by * bx ** 3 - (by - 2 * t) * (bx - 2 * t) ** 3) / 12
    am, per = (bx - t) * (by - t), 2 * (bx - t + by - t)
    j_box = 4 * am ** 2 * t / per                                        # closed box (Bredt)
    j_open = (2 * bx + by) * t ** 3 / 3                                  # the same walls as an open U
    bod = bodies(p, option, 30, material)
    m_top, c_top = group(bod, PAN_GROUP[option] + ("pan_servo",), p.mass_screws_head)
    m_mast = bod["mast"][0]
    L = c_top[2] / 1000
    m_eff = (m_top + 0.24 * m_mast) / 1000
    f = lambda i: math.sqrt(3 * E * i / (L ** 3 * m_eff)) / (2 * math.pi)
    i_yaw = inertia_about(bod, PAN_GROUP[option] + ("pan_servo",), np.zeros(3), [0, 0, 1]) * 1e-9
    ft = lambda j: math.sqrt(Gs * j / (p.seat_z / 1000) / i_yaw) / (2 * math.pi)
    return {"f_side_hz": f(i_side), "f_fore_hz": f(i_fore), "f_twist_hz": ft(j_box), "f_twist_open_hz": ft(j_open),
            "top_mass_g": m_top, "L_mm": L * 1000}


def fresnel(grazing_deg, n=1.5):
    """Mirror reflection of a glossy floor (unpolarised light) seen at this angle above the floor."""
    ti = math.radians(90 - grazing_deg)
    tt = math.asin(math.sin(ti) / n)
    rs = (math.cos(ti) - n * math.cos(tt)) / (math.cos(ti) + n * math.cos(tt))
    rp = (n * math.cos(ti) - math.cos(tt)) / (n * math.cos(ti) + math.cos(tt))
    return (rs * rs + rp * rp) / 2


def camera_table(heights_cm, look_cm=50.0):
    rows = []
    ifov = 2 * math.tan(math.radians(HFOV / 2)) / WIDTH                 # radians per pixel
    for h in heights_cm:
        pitch = math.degrees(math.atan2(h, look_cm))                     # picture centre on the floor at look_cm
        r = math.hypot(h, look_cm)
        near = h / math.tan(math.radians(pitch + VFOV / 2))
        above = max(0.0, (VFOV / 2 - pitch) / VFOV)
        rows.append({"h": h, "pitch": pitch, "along_mm_px": 10 * r * r / h * ifov, "across_mm_px": 10 * r * ifov,
                     "near_cm": near, "above_horizon_pct": 100 * above, "mirror_pct": 100 * fresnel(pitch),
                     "mirror_source_deg": pitch})
    return rows


def sonar_table(p):
    rows = []
    for label, h, pitches in (("stock head (radar car)", 100.0, (0,)),
                              ("A: on the tilt cradle", p.lens_height + p.a_sonar_z, (0, 15, 30, 45)),
                              ("B: on the pan stage", p.plate_top_z + p.yoke_top_z - p.b_sonar_drop, (0,))):
        for pitch in pitches:
            hh = h - (p.a_sonar_front_x * math.sin(math.radians(pitch)) if label.startswith("A") else 0)
            edge = hh / math.tan(math.radians(pitch + BEAM)) / 10
            axis = hh / math.tan(math.radians(pitch)) / 10 if pitch > 0 else float("inf")
            low30 = max(0.0, hh - 300 * math.tan(math.radians(BEAM))) / 10 if pitch == 0 else float("nan")
            rows.append((label, hh / 10, pitch, edge, axis, low30))
    return rows


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(str(c) for c in r) + " |")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--material", default="PETG", choices=("PETG", "PLA"))
    mat = ap.parse_args().material
    print("material: %s, servo stall torque %.1f kg cm\n" % (mat, SERVO_STALL_KGCM))

    print("### Servo loads (lens 180 mm)\n")
    rows = []
    for opt in ("A", "B"):
        s = servo_loads(P.make(180), opt, mat)
        rows.append((opt, "%.0f g" % s["tilt_mass_g"], "%.3f kg cm at pitch %+d (%.1f %%)" % (s["tilt_torque_kgcm"], s["tilt_torque_pitch"], s["tilt_load_pct"]),
                     "%.0f g cm2, %.0f ms" % (s["tilt_inertia_gcm2"], s["tilt_spinup_ms"]),
                     "%.0f g" % s["pan_mass_g"], "%.1f mm" % s["pan_cg_r_mm"],
                     "%.3f kg cm (%.1f %%)" % (s["pan_torque_05g_kgcm"], s["pan_load_pct"]),
                     "%.3f kg cm" % s["pan_shaft_bending_kgcm"],
                     "%.0f g cm2, %.0f ms" % (s["pan_inertia_gcm2"], s["pan_spinup_ms"])))
    table(("option", "mass on the tilt servo", "worst static tilt torque (share of stall)", "tilt inertia, time to reach full speed",
           "mass on the pan servo", "its CG from the pan axis", "pan torque in a 0.5 g turn (share of stall)",
           "bending on the pan shaft", "pan inertia, time to full speed"), rows)

    print("### Mass, centre of gravity, tipping\n")
    rows = []
    for opt in ("A", "B"):
        for h in P.MAST_HEIGHTS:
            p = P.make(h)
            s = stability(p, opt, mat)
            rows.append((opt, "%d" % h, "%.0f g" % s["head_mass_g"], "%.0f mm" % s["head_cg_h_mm"], "%.0f g" % s["car_mass_g"],
                         "%.1f mm (+%.1f)" % (s["car_cg_h_mm"], s["cg_rise_mm"]),
                         "%.2f g -> %.2f g" % (s["tip_g_now"], s["tip_g_new"]), "%.2f g" % s["brake_tip_g"]))
    table(("option", "lens height mm", "new head + mast", "its CG above the floor", "car", "car CG height (change)",
           "sideways acceleration that tips the car (now -> new)", "braking that tips it forward"), rows)
    rows = [("%.1f m/s" % v, "%.2f m" % r, "%.2f g" % (v * v / r / G)) for v in (0.5, 0.8, 1.0) for r in (0.3, 0.5)]
    table(("speed", "turn radius", "sideways acceleration"), rows)

    print("### Mast stiffness (first natural frequencies, mast clamped at its foot)\n")
    rows = []
    for opt in ("A", "B"):
        for h in P.MAST_HEIGHTS:
            for m in ("PETG", "PLA"):
                s = mast_stiffness(P.make(h), opt, m)
                rows.append((opt, "%d" % h, m, "%.0f Hz" % s["f_side_hz"], "%.0f Hz" % s["f_fore_hz"], "%.0f Hz" % s["f_twist_hz"],
                             "%.0f Hz" % s["f_twist_open_hz"]))
    table(("option", "lens height mm", "material", "sideways bending", "fore-aft bending", "twisting (closed box)",
           "twisting if the column were an open U"), rows)

    print("### Camera: picture centre on the floor 50 cm ahead (standard lens %g x %g deg, %d px wide)\n" % (HFOV, VFOV, WIDTH))
    rows = [("%.0f" % r["h"], "%.1f" % r["pitch"], "%.1f" % r["along_mm_px"], "%.1f" % r["across_mm_px"], "%.0f" % r["near_cm"],
             "%.0f %%" % r["above_horizon_pct"], "%.0f %%" % r["mirror_pct"]) for r in camera_table((9, 12, 15, 18, 20, 22))]
    table(("lens height cm", "pitch deg", "floor mm/px along the track at 50 cm", "mm/px across", "nearest floor seen cm",
           "picture above the horizon", "mirror reflection of the floor at 50 cm (n = 1.5)"), rows)
    rows = []
    for h in (9, 15, 18, 20):
        for pitch in (25, 35, 45):
            near = h / math.tan(math.radians(pitch + VFOV / 2))
            mid = h / math.tan(math.radians(pitch))
            far = h / math.tan(math.radians(pitch - VFOV / 2)) if pitch > VFOV / 2 else float("inf")
            rows.append((h, pitch, "%.0f" % near, "%.0f" % mid, "%.0f" % far, "%.0f %%" % (100 * fresnel(pitch))))
    table(("lens height cm", "pitch deg", "bottom of the picture cm", "centre cm", "top cm", "mirror reflection at the centre"), rows)

    print("### Ultrasonic sensor (half angle %g deg), lens 180 mm\n" % BEAM)
    rows = [(l, "%.1f" % h, p_, "%.0f" % e, ("%.0f" % a) if math.isfinite(a) else "never", ("%.1f" % lo) if lo == lo else "-")
            for l, h, p_, e, a, lo in sonar_table(P.make(180))]
    table(("mount", "sensor height cm", "camera pitch deg", "beam edge reaches the floor at cm", "beam axis reaches the floor at cm",
           "lowest obstacle top still in the beam at 30 cm (cm)"), rows)


if __name__ == "__main__":
    main()
