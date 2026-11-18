#!/usr/bin/env python3
"""Pictures (PNG) of every part and of the two assemblies, without any CAD software.

    python3 render.py            (writes renders/*.png; needs numpy, pillow, manifold3d, trimesh)

A small software renderer: orthographic view, depth buffer, flat shading, dark outlines.
"""
import math
import os

import numpy as np
from PIL import Image, ImageDraw

import build as B
import params as P

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "renders")
COLORS = {
    "printed": (238, 138, 40), "printed2": (60, 140, 220), "printed3": (90, 180, 110), "printed4": (200, 90, 160),
    "bought": (150, 155, 165), "camera": (235, 205, 60), "sonar": (40, 90, 170), "car": (70, 70, 75),
}
PART_COLOR = {"mast": "printed", "pan_yoke": "printed2", "cradle": "printed3", "sonar_bracket": "printed4",
              "pan_servo": "bought", "tilt_servo": "bought", "camera": "camera", "sonar": "sonar", "chassis": "car"}


def view_matrix(azim_deg, elev_deg):
    """Rows: screen right, screen up, towards the viewer (z is up in the model)."""
    a, e = math.radians(azim_deg), math.radians(elev_deg)
    fwd = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])     # from the model to the eye
    right = np.cross([0, 0, 1], fwd)
    right /= np.linalg.norm(right)
    up = np.cross(fwd, right)
    return np.vstack([right, up, fwd])


def render(solids, azim=35, elev=22, size=(900, 700), ss=2, title=None, margin=0.06):
    """solids: list of (trimesh, rgb). Returns a PIL image."""
    R = view_matrix(azim, elev)
    W, H = size[0] * ss, size[1] * ss
    tris, cols, ids, nrm = [], [], [], []
    for k, (mesh, rgb) in enumerate(solids):
        t = mesh.vertices[mesh.faces] @ R.T
        tris.append(t)
        n = mesh.face_normals @ R.T
        light = np.array([-0.35, 0.55, 0.76])
        lam = np.clip(n @ light, 0, 1) * 0.65 + 0.35 + 0.1 * np.clip(n[:, 2], 0, 1)
        cols.append(np.clip(lam[:, None] * np.array(rgb)[None, :], 0, 255))
        ids.append(np.full(len(t), k))
        nrm.append(n)
    tris, cols, ids, nrm = np.concatenate(tris), np.concatenate(cols), np.concatenate(ids), np.concatenate(nrm)
    lo, hi = tris[..., :2].reshape(-1, 2).min(0), tris[..., :2].reshape(-1, 2).max(0)
    scale = min(W / (hi[0] - lo[0]), H / (hi[1] - lo[1])) * (1 - 2 * margin)
    off = np.array([W, H]) / 2 - scale * (lo + hi) / 2
    sx = tris[..., 0] * scale + off[0]
    sy = H - (tris[..., 1] * scale + off[1])
    sz = tris[..., 2]
    zbuf = np.full((H, W), -1e9)
    img = np.full((H, W, 3), 255.0)
    idb = np.full((H, W), -1, dtype=np.int64)
    nb = np.zeros((H, W, 3))
    for i in np.argsort(sz.mean(1)):
        x, y, z = sx[i], sy[i], sz[i]
        x0, x1 = max(int(math.floor(x.min())), 0), min(int(math.ceil(x.max())) + 1, W)
        y0, y1 = max(int(math.floor(y.min())), 0), min(int(math.ceil(y.max())) + 1, H)
        if x0 >= x1 or y0 >= y1:
            continue
        d = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
        if abs(d) < 1e-9:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        w0 = ((y[1] - y[2]) * (gx - x[2]) + (x[2] - x[1]) * (gy - y[2])) / d
        w1 = ((y[2] - y[0]) * (gx - x[2]) + (x[0] - x[2]) * (gy - y[2])) / d
        w2 = 1 - w0 - w1
        zz = w0 * z[0] + w1 * z[1] + w2 * z[2]
        sub = zbuf[y0:y1, x0:x1]
        ok = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6) & (zz > sub)
        sub[ok] = zz[ok]
        img[y0:y1, x0:x1][ok] = cols[i]
        idb[y0:y1, x0:x1][ok] = ids[i]
        nb[y0:y1, x0:x1][ok] = nrm[i]
    edge = np.zeros((H, W), bool)
    edge[:, 1:] |= idb[:, 1:] != idb[:, :-1]
    edge[1:, :] |= idb[1:, :] != idb[:-1, :]
    hit = idb >= 0
    edge[:, 1:] |= ((nb[:, 1:] * nb[:, :-1]).sum(-1) < 0.9) & hit[:, 1:] & hit[:, :-1]      # sharp creases
    edge[1:, :] |= ((nb[1:, :] * nb[:-1, :]).sum(-1) < 0.9) & hit[1:, :] & hit[:-1, :]
    dz = np.zeros((H, W), bool)
    dz[:, 1:] |= np.abs(zbuf[:, 1:] - zbuf[:, :-1]) > 1.5
    dz[1:, :] |= np.abs(zbuf[1:, :] - zbuf[:-1, :]) > 1.5
    edge |= dz & (idb >= 0)
    img[edge] = img[edge] * 0.25
    out = Image.fromarray(img.astype(np.uint8)).resize(size, Image.LANCZOS)
    if title:
        ImageDraw.Draw(out).text((10, 8), title, fill=(20, 20, 20))
    return out


def sheet(images, cols):
    w, h = images[0].size
    rows = (len(images) + cols - 1) // cols
    out = Image.new("RGB", (w * cols, h * rows), "white")
    for i, im in enumerate(images):
        out.paste(im, ((i % cols) * w, (i // cols) * h))
    return out


def assembly_solids(p, option, yaw=0.0, pitch=30.0, chassis=True):
    return [(B.to_trimesh(man), COLORS[PART_COLOR[name]])
            for name, (man, _) in B.assembly(p, option, yaw, pitch, chassis).items()]


def main():
    os.makedirs(OUT, exist_ok=True)
    made = []

    def save(im, name):
        im.save(os.path.join(OUT, name))
        made.append(name)

    # 1. every printed part, as it lies on the printer bed (two views)
    colour = {"pan_yoke.stl": "printed2", "A_tilt_cradle_cam_sonar.stl": "printed3", "B_tilt_cradle_cam.stl": "printed3",
              "B_sonar_bracket.stl": "printed4", "fit_test.stl": "bought"}
    for name, (man, what) in B.printed_parts(P.MAST_HEIGHTS).items():
        mesh = B.to_trimesh(man)
        rgb = COLORS[colour.get(name, "printed")]
        e = mesh.extents
        label = "%s  (%s)  %.0f x %.0f x %.0f mm, as printed (bed = bottom)" % (name, what, e[0], e[1], e[2])
        a = render([(mesh, rgb)], 40, 28, (700, 560), title=label)
        b = render([(mesh, rgb)], 220, 28, (700, 560), title="other side")
        save(sheet([a, b], 2), "part_" + name[:-4] + ".png")

    # 2. assemblies at the recommended height
    p = P.make(P.RECOMMENDED_LENS_HEIGHT)
    for opt in ("A", "B"):
        tag = "Option %s, lens %d mm, camera 30 deg down" % (opt, p.lens_height)
        ims = [render(assembly_solids(p, opt), 35, 18, (760, 760), title=tag + " - front left"),
               render(assembly_solids(p, opt), -90, 0, (760, 760), title="side (front of the car on the right)"),
               render(assembly_solids(p, opt), 0, 0, (760, 760), title="front"),
               render(assembly_solids(p, opt), 145, 22, (760, 760), title="rear left")]
        save(sheet(ims, 2), "assembly_%s.png" % opt)
        ims = [render(assembly_solids(p, opt, yaw, pitch, False), -90 if yaw == 0 else 35, 0 if yaw == 0 else 18,
                      (560, 620), title="pan %+d, pitch %+d deg" % (yaw, pitch))
               for yaw, pitch in ((0, -15), (0, 0), (0, 45), (0, 60), (60, 30), (-90, 30))]
        save(sheet(ims, 3), "motion_%s.png" % opt)

    # 3. the three heights side by side (option B)
    ims = [render(assembly_solids(P.make(h), "B"), -90, 0, (420, 760), title="lens %d mm" % h, margin=0.04)
           for h in P.MAST_HEIGHTS]
    save(sheet(ims, 3), "heights_B.png")
    print("\n".join(made))


if __name__ == "__main__":
    main()
