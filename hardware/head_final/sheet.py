"""A3 drawing sheets with matplotlib, at true scale (print at 100 %): frame, title block, views, dimensions.

All sheet coordinates are millimetres of PAPER, origin at the bottom-left corner of the A3 sheet (420 x 297).
A view places the 2D projection (part millimetres) at a paper point with a scale.
"""
import datetime
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, FancyBboxPatch, Circle
from matplotlib.path import Path
import numpy as np

import hlr as H

W, HT = 420.0, 297.0
PT = 72.0 / 25.4                       # points per millimetre
LW_VIS, LW_THIN, LW_FRAME = 0.5 * PT, 0.18 * PT, 0.7 * PT
FS_DIM, FS_NOTE, FS_TITLE = 2.5 / 0.3528 * 1.25, 2.2 / 0.3528 * 1.25, 5.0 / 0.3528 * 1.25   # ~cap height in mm
INK, HID, CEN, DIMC, RED = "#111111", "#555555", "#2a5ea8", "#111111", "#b3261e"
FONT = "DejaVu Sans"

PROJECT = "EURECOM S5 2026 - eurecar - Group 7"
OWNER = "Group 7 (pillar 1: perception)"


class Sheet:
    def __init__(self, title, number, sheet_no, sheet_total, scale_text="", material="", mass="", rev="2.0",
                 subtitle="", tolerance=True, status="FOR REVIEW - measurements pending"):
        self.fig = plt.figure(figsize=(W / 25.4, HT / 25.4))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(0, HT)
        self.ax.set_aspect("equal")
        self.ax.axis("off")
        self.views = {}
        self._frame()
        self._title_block(title, number, sheet_no, sheet_total, scale_text, material, mass, rev, subtitle, tolerance, status)

    # ------------------------------------------------------------------ frame and title block
    def _frame(self):
        a = self.ax
        a.add_patch(Rectangle((20, 10), W - 30, HT - 20, fill=False, lw=LW_FRAME, ec=INK))
        # centring marks and grid references (ISO 5457)
        for x in (W / 2,):
            a.plot([x, x], [0, 10], color=INK, lw=LW_VIS)
            a.plot([x, x], [HT - 10, HT], color=INK, lw=LW_VIS)
        for y in (HT / 2,):
            a.plot([0, 20], [y, y], color=INK, lw=LW_VIS)
            a.plot([W - 10, W], [y, y], color=INK, lw=LW_VIS)
        cols = 8
        for i in range(cols):
            x = 20 + (W - 30) * (i + 0.5) / cols
            for y in (5, HT - 5):
                a.text(x, y, str(i + 1), ha="center", va="center", fontsize=FS_NOTE * 0.8, color="0.4", family=FONT)
        for j, ch in enumerate("ABCDEF"):
            y = HT - 10 - (HT - 20) * (j + 0.5) / 6
            for x in (15, W - 5):
                a.text(x, y, ch, ha="center", va="center", fontsize=FS_NOTE * 0.8, color="0.4", family=FONT)

    def _title_block(self, title, number, sheet_no, sheet_total, scale_text, material, mass, rev, subtitle, tolerance, status):
        a = self.ax
        x0, y0, w, h = W - 10 - 180, 10, 180, 44
        a.add_patch(Rectangle((x0, y0), w, h, fill=True, fc="white", lw=LW_FRAME, ec=INK, zorder=5))

        def cell(cx, cy, cw, ch, label, value, fs=FS_NOTE, bold=False):
            a.add_patch(Rectangle((cx, cy), cw, ch, fill=False, lw=LW_THIN, ec=INK, zorder=6))
            a.text(cx + 1.2, cy + ch - 1.2, label, ha="left", va="top", fontsize=FS_NOTE * 0.62, color="0.35", family=FONT, zorder=7)
            a.text(cx + 1.2, cy + 1.5, value, ha="left", va="bottom", fontsize=fs, color=INK, family=FONT,
                   weight="bold" if bold else "normal", zorder=7)
        today = datetime.date.today().isoformat()
        cell(x0, y0 + 30, 110, 14, "TITLE", title, FS_TITLE * 0.62, True)
        cell(x0 + 110, y0 + 30, 70, 14, "PROJECT", PROJECT, FS_NOTE * 0.8)
        cell(x0, y0 + 21, 110, 9, "", subtitle, FS_NOTE * 0.85 * min(1.0, 84.0 / max(len(subtitle), 1)))
        cell(x0 + 110, y0 + 21, 40, 9, "DRAWING No.", number, FS_NOTE, True)
        cell(x0 + 150, y0 + 21, 15, 9, "REV", rev, FS_NOTE, True)
        cell(x0 + 165, y0 + 21, 15, 9, "SHEET", "%d / %d" % (sheet_no, sheet_total), FS_NOTE * 0.85)
        cell(x0, y0 + 12, 55, 9, "MATERIAL", material or "-", FS_NOTE * 0.85)
        cell(x0 + 55, y0 + 12, 25, 9, "MASS", mass or "-", FS_NOTE * 0.85)
        cell(x0 + 80, y0 + 12, 30, 9, "SCALE (A3)", scale_text or "-", FS_NOTE * 0.85)
        cell(x0 + 110, y0 + 12, 45, 9, "UNITS / TOLERANCE", "mm  |  ISO 2768-m" if tolerance else "mm", FS_NOTE * 0.8)
        cell(x0 + 155, y0 + 12, 25, 9, "PROJECTION", "", FS_NOTE)
        self._projection_symbol(x0 + 167.5, y0 + 15.3)
        cell(x0, y0 + 3, 55, 9, "DRAWN", "Claude (AI) for %s" % "G7", FS_NOTE * 0.75)
        cell(x0 + 55, y0 + 3, 55, 9, "CHECKED / APPROVED", "...................", FS_NOTE * 0.75)
        cell(x0 + 110, y0 + 3, 40, 9, "DATE", today, FS_NOTE * 0.85)
        cell(x0 + 150, y0 + 3, 30, 9, "SIZE", "A3", FS_NOTE * 0.85)
        a.add_patch(Rectangle((x0, y0), w, 3, fill=True, fc="#fff3cd" if "pending" in status.lower() else "#d9f2d9",
                              lw=LW_THIN, ec=INK, zorder=6))
        a.text(x0 + w / 2, y0 + 1.5, "STATUS: " + status, ha="center", va="center", fontsize=FS_NOTE * 0.62, family=FONT,
               zorder=7, weight="bold")

    def _projection_symbol(self, cx, cy):
        """First-angle (ISO E) symbol: truncated cone, its circles on the RIGHT."""
        a = self.ax
        s = 0.55
        a.add_patch(Polygon([(cx - 8 * s, cy - 2 * s), (cx - 8 * s, cy + 2 * s), (cx - 1 * s, cy + 3.5 * s),
                             (cx - 1 * s, cy - 3.5 * s)], closed=True, fill=False, lw=LW_THIN, ec=INK, zorder=7))
        a.add_patch(Circle((cx + 5 * s, cy), 3.5 * s, fill=False, lw=LW_THIN, ec=INK, zorder=7))
        a.add_patch(Circle((cx + 5 * s, cy), 2 * s, fill=False, lw=LW_THIN, ec=INK, zorder=7))
        a.plot([cx - 9.5 * s, cx + 9.5 * s], [cy, cy], color=INK, lw=LW_THIN * 0.7, ls=(0, (6, 1.5, 1, 1.5)), zorder=7)

    # ------------------------------------------------------------------ views
    def view(self, key, shape, view, at, scale, label=None, hidden=True, lw=None, label_dy=None):
        """Project `shape` with HLR and draw it with its 2D point `origin` at the paper point `at` (centre of its box
        if at is ("c", x, y))."""
        r = H.hlr(shape, view, hidden=hidden)
        allp = np.vstack(r["visible"] + r["hidden"]) if r["visible"] else np.zeros((1, 2))
        lo, hi = allp.min(0), allp.max(0)
        if at[0] == "c":
            off = np.array([at[1], at[2]]) - scale * (lo + hi) / 2
        else:
            off = np.array(at, float)
        for pl in r["hidden"]:
            q = off + scale * pl
            self.ax.plot(q[:, 0], q[:, 1], color=HID, lw=LW_THIN, ls=(0, (3.5, 1.8)), solid_capstyle="butt")
        for pl in r["visible"]:
            q = off + scale * pl
            self.ax.plot(q[:, 0], q[:, 1], color=INK, lw=lw or LW_VIS, solid_capstyle="round", solid_joinstyle="round")
        v = {"view": view, "off": off, "scale": scale, "lo": off + scale * lo, "hi": off + scale * hi}
        self.views[key] = v
        if label:
            dy = label_dy if label_dy is not None else 7
            if dy < 0:                                   # negative: above the view
                yl, va = v["hi"][1] - dy, "bottom"
            else:
                yl, va = v["lo"][1] - dy, "top"
            self.ax.text((v["lo"][0] + v["hi"][0]) / 2, yl, label, ha="center", va=va, fontsize=FS_NOTE * 1.05,
                         family=FONT, weight="bold", color=INK)
        return v

    def P(self, key, pt3):
        """Paper point of a 3D point of the part in view `key`."""
        v = self.views[key]
        return v["off"] + v["scale"] * H.project([pt3], v["view"])[0]

    # ------------------------------------------------------------------ annotation primitives (paper mm)
    def text(self, x, y, s, fs=None, ha="left", va="center", color=INK, bold=False, rot=0, box=False, zorder=8):
        kw = {}
        if box:
            kw["bbox"] = dict(boxstyle="round,pad=0.25", fc="white", ec="0.6", lw=0.4)
        self.ax.text(x, y, s, fontsize=fs or FS_NOTE, ha=ha, va=va, color=color, family=FONT,
                     weight="bold" if bold else "normal", rotation=rot, zorder=zorder, **kw)

    def arrow_head(self, tip, direction, size=2.6):
        d = np.asarray(direction, float)
        d /= np.linalg.norm(d)
        n = np.array([-d[1], d[0]])
        base = tip - d * size
        self.ax.add_patch(Polygon([tip, base + n * size * 0.17, base - n * size * 0.17], closed=True, fc=DIMC, ec=DIMC,
                                  lw=0.2, zorder=8))

    def line(self, a, b, lw=None, color=DIMC, ls="-", zorder=7):
        self.ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw or LW_THIN, ls=ls, zorder=zorder, solid_capstyle="butt")

    def dim(self, key, p1, p2, offset, direction="h", text=None, fmt="%.1f", tol=None, prefix="", fs=None, value=None):
        """Linear dimension between two 3D points of view `key`. direction: "h" / "v" (paper axes) or "a" (aligned).
        offset: paper mm from p1 / p2 to the dimension line (sign chooses the side)."""
        a, b = self.P(key, p1), self.P(key, p2)
        return self.dim_paper(a, b, offset, direction, text, fmt, tol, prefix, fs, value, self.views[key]["scale"])

    def dim_paper(self, a, b, offset, direction="h", text=None, fmt="%.1f", tol=None, prefix="", fs=None, value=None, scale=1.0):
        a, b = np.asarray(a, float), np.asarray(b, float)
        if direction == "h":
            u = np.array([1.0, 0.0])
        elif direction == "v":
            u = np.array([0.0, 1.0])
        else:
            u = (b - a) / np.linalg.norm(b - a)
        n = np.array([-u[1], u[0]])
        la, lb = a @ u, b @ u
        base = max(a @ n, b @ n) if offset > 0 else min(a @ n, b @ n)
        level = base + offset
        A = u * la + n * level
        B = u * lb + n * level
        for P0, P1 in ((a, A), (b, B)):                      # extension lines: 1 mm gap, 1.5 mm beyond
            d = P1 - P0
            L = np.linalg.norm(d)
            if L > 1.2:
                e = d / L
                self.line(P0 + e * 1.0, P1 + e * 1.5)
        length = abs(lb - la)
        val = value if value is not None else length / scale
        s = text if text is not None else prefix + (fmt % val)
        if tol:
            s += " " + tol
        dirv = (B - A) / (np.linalg.norm(B - A) or 1)
        mid = (A + B) / 2
        tw = 1.9 * len(s) * (fs or FS_DIM) / FS_DIM + 2
        if length > 7:
            self.line(A, B)
            self.arrow_head(A, -dirv)
            self.arrow_head(B, dirv)
            pos = mid
        else:                                                # small: arrows outside, text beside
            self.line(A - dirv * 6, B + dirv * 6)
            self.arrow_head(A, dirv)
            self.arrow_head(B, -dirv)
            pos = B + dirv * (6 + tw / 2 + 1)
        ang = math.degrees(math.atan2(dirv[1], dirv[0]))
        if ang > 90.01 or ang < -89.99:
            ang += 180
        nn = np.array([-math.sin(math.radians(ang)), math.cos(math.radians(ang))])
        tp = pos + nn * 1.2
        self.ax.text(tp[0], tp[1], s, fontsize=fs or FS_DIM, ha="center", va="bottom", rotation=ang, rotation_mode="anchor",
                     family=FONT, color=DIMC, zorder=9, bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))
        return A, B

    def leader(self, key_or_pt, pt3, text, dx, dy, fs=None, ha=None, dot=False):
        """Leader line from a feature (3D point in a view, or paper point) to a note."""
        a = self.P(key_or_pt, pt3) if isinstance(key_or_pt, str) else np.asarray(key_or_pt, float)
        b = a + np.array([dx, dy])
        self.line(a, b)
        ha = ha or ("left" if dx >= 0 else "right")
        c = b + np.array([5 if dx >= 0 else -5, 0])
        self.line(b, c)
        if dot:
            self.ax.add_patch(Circle(a, 0.6, fc=DIMC, ec=DIMC, zorder=9))
        else:
            self.arrow_head(a, a - b)
        self.text(c[0] + (0.8 if ha == "left" else -0.8), c[1], text, fs=fs or FS_DIM, ha=ha, va="center", zorder=9)

    def diameter(self, key, centre3, r, text, ang_deg=45, length=10, fs=None):
        """Ø callout: arrow onto the circle at `ang_deg` (paper), leader outwards."""
        c = self.P(key, centre3)
        rp = r * self.views[key]["scale"]
        u = np.array([math.cos(math.radians(ang_deg)), math.sin(math.radians(ang_deg))])
        tip = c + u * rp
        knee = tip + u * length
        self.line(tip, knee)
        self.arrow_head(tip, -u)
        right = u[0] >= 0
        end = knee + np.array([6 if right else -6, 0])
        self.line(knee, end)
        self.text(end[0] + (0.8 if right else -0.8), end[1], text, fs=fs or FS_DIM, ha="left" if right else "right", zorder=9)

    def centre_mark(self, key, centre3, r, ext=1.8):
        c = self.P(key, centre3)
        rp = r * self.views[key]["scale"] + ext
        for d in (np.array([1, 0]), np.array([0, 1])):
            self.line(c - d * rp, c + d * rp, color=CEN, ls=(0, (8, 1.5, 1.5, 1.5)), lw=LW_THIN * 0.9, zorder=6)

    def axis_line(self, key, p1, p2, ext=3.0, label=None):
        a, b = self.P(key, p1), self.P(key, p2)
        d = (b - a) / (np.linalg.norm(b - a) or 1)
        self.line(a - d * ext, b + d * ext, color=CEN, ls=(0, (10, 1.5, 2, 1.5)), lw=LW_THIN, zorder=6)
        if label:
            q = b + d * (ext + 1)
            self.text(q[0], q[1], label, fs=FS_NOTE * 0.8, color=CEN, ha="left" if d[0] >= 0 else "right")

    def section_marks(self, key, p1, p2, name, ext=6):
        """Cutting plane line with arrows (ISO 128-40 style) between two 3D points of view `key`; viewing direction =
        to the left of p1 -> p2 on paper."""
        a, b = self.P(key, p1), self.P(key, p2)
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[1], d[0]])
        A, B = a - d * ext, b + d * ext
        self.line(A, B, color=INK, ls=(0, (10, 2, 2, 2)), lw=LW_THIN)
        for P0 in (A, B):
            self.line(P0, P0 + d * (4 if P0 is A else -4), color=INK, lw=LW_VIS * 1.4)
            self.line(P0, P0 + n * 5, color=INK, lw=LW_THIN)
            self.arrow_head(P0 + n * 5, n, 2.6)
            t = P0 + n * 8
            self.text(t[0], t[1], name, fs=FS_DIM * 1.25, ha="center", bold=True)

    def hatch_section(self, key, polys):
        """Fill the cut faces (list of (2D polygon in part mm of the view, is_outer))."""
        v = self.views[key]
        verts, codes = [], []
        for pts, _ in polys:
            q = v["off"] + v["scale"] * pts
            verts += list(q) + [q[0]]
            codes += [Path.MOVETO] + [Path.LINETO] * (len(q) - 1) + [Path.CLOSEPOLY]
        if verts:
            from matplotlib.patches import PathPatch
            self.ax.add_patch(PathPatch(Path(verts, codes), fc="none", ec=INK, lw=LW_VIS, hatch="////", zorder=4))

    def table(self, x, y_top, col_w, rows, row_h=5.2, fs=None, header=True, wrap=None, zebra=True):
        """Table at paper (x, y_top). rows: list of lists of strings. Returns the bottom y."""
        fs = fs or FS_NOTE * 0.82
        y = y_top
        for i, row in enumerate(rows):
            lines = max(str(c).count("\n") + 1 for c in row)
            h = row_h * lines - (lines - 1) * row_h * 0.25
            xx = x
            for j, (c, w) in enumerate(zip(row, col_w)):
                fc = "#e8eef7" if (header and i == 0) else ("#f6f6f6" if zebra and i % 2 == 0 else "white")
                self.ax.add_patch(Rectangle((xx, y - h), w, h, fc=fc, ec="0.45", lw=LW_THIN * 0.8, zorder=3))
                self.ax.text(xx + 1.2, y - h / 2, str(c), fontsize=fs, ha="left", va="center", family=FONT, zorder=4,
                             weight="bold" if (header and i == 0) else "normal", linespacing=1.15)
                xx += w
            y -= h
        return y

    def image(self, img, x, y, w, h=None, zorder=2):
        """Place an RGB numpy image / PIL image with its bottom-left corner at paper (x, y), width w mm."""
        arr = np.asarray(img)
        if h is None:
            h = w * arr.shape[0] / arr.shape[1]
        self.ax.imshow(arr, extent=(x, x + w, y, y + h), zorder=zorder, interpolation="lanczos")
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(0, HT)
        return h

    def note_box(self, x, y_top, w, title, lines, fs=None, color="#f7f9fc"):
        fs = fs or FS_NOTE * 0.85
        lh = fs / PT * 1.45
        h = 7 + lh * len(lines) + 2
        self.ax.add_patch(FancyBboxPatch((x, y_top - h), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=color,
                                         ec="0.5", lw=LW_THIN, zorder=3))
        self.text(x + 2, y_top - 3.5, title, fs=fs * 1.08, bold=True, zorder=4)
        for i, ln in enumerate(lines):
            self.text(x + 2, y_top - 8 - i * lh, ln, fs=fs, zorder=4, va="center")
        return y_top - h

    def save(self, pdf=None, png=None, dpi=110):
        if pdf is not None:
            pdf.savefig(self.fig)
        if png:
            self.fig.savefig(png, dpi=dpi)
        plt.close(self.fig)
