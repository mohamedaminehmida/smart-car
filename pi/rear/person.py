"""THE guided person in the rear camera: learn his appearance once (enrolment), then find him in every frame,
whoever else walks by.

Course methods (Representation of images and videos): colour histograms in HSV, histogram back-projection with a
ratio histogram (object / background, Swain & Ballard colour indexing), morphology to clean the mask, connected
components, Bhattacharyya distance to compare histograms; frame differencing / motion history to find a moving
person when nothing is known yet; a constant-velocity Kalman filter to follow him on the floor.

A neural person detector is not used: from a camera 12 cm above the floor a near person is only legs, which
generic detectors miss, and the Pi 4 has no CPU to spare. The colour model works on legs alone, and it is what
tells THE person from somebody else.
"""
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

H_BINS, S_BINS, V_BINS = 16, 8, 8
N_BINS = H_BINS * S_BINS * V_BINS


def hsv_of(frame):
    """Bin index (0..N_BINS-1) of every pixel in a quantised HSV colour space (hue 16, saturation 8, value 8).
    (Histograms are built with explicit bin indices: OpenCV reads a 3-D numpy histogram as a multi-channel
    2-D image, which silently breaks calcBackProject / compareHist.)"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h = (hsv[..., 0].astype(np.int32) * H_BINS) // 180
    s = hsv[..., 1].astype(np.int32) >> 5
    v = hsv[..., 2].astype(np.int32) >> 5
    return (h * S_BINS + s) * V_BINS + v


def _hist(idx, mask):
    sel = idx[mask > 0] if mask is not None else idx.ravel()
    h = np.bincount(sel.ravel(), minlength=N_BINS).astype(np.float32)
    s = float(h.sum())
    return h / s if s > 0 else h


def bhattacharyya(p, q):
    """Bhattacharyya distance between two normalised histograms (0 = same, 1 = disjoint)."""
    bc = float(np.sum(np.sqrt(p * q)))
    return math.sqrt(max(0.0, 1.0 - bc))


class AppearanceModel:
    """Colour model of the person: ratio histogram for back-projection, plain histogram for the identity score."""

    def __init__(self):
        self.obj = None
        self.ratio = None
        self.ready = False

    def fit(self, frame, box, person_mask=None):
        """box = (x0, y0, x1, y1) around the person (pixels). person_mask (optional, uint8) refines it."""
        hsv = hsv_of(frame)
        H, W = hsv.shape[:2]
        x0, y0, x1, y1 = [int(v) for v in box]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        m = np.zeros((H, W), np.uint8)
        if person_mask is not None:              # motion masks have a halo of background: erode it away
            pm = (person_mask[y0:y1, x0:x1] > 0).astype(np.uint8) * 255
            k = max(3, (x1 - x0) // 10) | 1
            m[y0:y1, x0:x1] = cv2.erode(pm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        else:                                    # central part of the box: the person, little background
            bw, bh = x1 - x0, y1 - y0
            m[y0 + int(0.03 * bh):y1 - int(0.02 * bh), x0 + int(0.22 * bw):x1 - int(0.22 * bw)] = 255
        bg = np.full((H, W), 255, np.uint8)
        pad = 0.25
        bg[max(0, int(y0 - pad * (y1 - y0))):min(H, int(y1 + pad * (y1 - y0))),
           max(0, int(x0 - pad * (x1 - x0))):min(W, int(x1 + pad * (x1 - x0)))] = 0
        self.obj_c = np.bincount(hsv[m > 0], minlength=N_BINS).astype(np.float32)
        self.bg_c = np.bincount(hsv[bg > 0], minlength=N_BINS).astype(np.float32)
        self.obj = self.obj_c / max(1.0, float(self.obj_c.sum()))
        self.support = (self.obj >= 0.002).astype(np.float32)
        self._make_ratio()
        self.ready = True
        return self

    def _make_ratio(self):
        """Ratio histogram (Swain & Ballard): R = min(model count / scene count, 1), i.e. the share of the pixels
        of that colour that belong to the person. Colours everywhere in the scene (wall, floor) get ~0."""
        oc = self.obj * float(self.obj_c.sum())          # counts (follow a slowly adapted self.obj)
        r = oc / (oc + self.bg_c + 1e-6)
        r = np.minimum(1.0, r / 0.8)                     # half-person colours (shoes on a dark floor) still count
        r[self.obj < 0.002] = 0.0                        # colours hardly in the person: never "person"
        self.ratio = (r * 255).astype(np.float32)
        self.lut = self.ratio.astype(np.uint8)

    def backproject(self, idx):
        """Histogram back-projection: every pixel gets the ratio-histogram value of its colour (0..255)."""
        return self.lut[idx]

    def identity(self, hsv, mask):
        """1 - Bhattacharyya distance between the person's histogram and the pixels of `mask` (0..1)."""
        if mask is None or np.count_nonzero(mask) < 30:
            return 0.0
        h = _hist(hsv, mask)
        return 1.0 - bhattacharyya(self.obj, h)

    def adapt(self, hsv, mask, rate=0.03):
        """Slow update with a confirmed view (light changes), never with a doubtful one."""
        h = _hist(hsv, mask) * self.support             # re-weight known colours only, never learn new ones
        if h.sum() <= 0:
            return
        h /= h.sum()
        self.obj = (1 - rate) * self.obj + rate * h
        self._make_ratio()

    def to_dict(self):
        return {"obj_c": self.obj_c.tolist(), "bg_c": self.bg_c.tolist(), "obj": self.obj.tolist()}

    @classmethod
    def from_dict(cls, d):
        m = cls()
        m.obj_c = np.asarray(d["obj_c"], np.float32)
        m.bg_c = np.asarray(d["bg_c"], np.float32)
        m.obj = np.asarray(d.get("obj", m.obj_c / max(1.0, float(m.obj_c.sum()))), np.float32)
        m.support = (m.obj >= 0.002).astype(np.float32)
        m._make_ratio()
        m.ready = True
        return m


# ------------------------------------------------------------------ automatic enrolment (car standing still)
class MotionEnroller:
    """Finds the person who MOVES behind the standing car: accumulated frame differences (a motion history image),
    cleaned, largest region = the person. Then call AppearanceModel.fit(frame, box, mask).

    Protocol: car stopped, the person 1-2 m behind it, makes a few steps on the spot / towards the car (2 s)."""

    def __init__(self, cfg, frames_needed=20):
        self.cfg = cfg
        self.need = frames_needed
        self.prev = None
        self.acc = None
        self.n = 0
        self.last = None

    def add(self, frame):
        g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if self.prev is not None:
            d = cv2.absdiff(g, self.prev)
            m = (d > 18).astype(np.float32)
            self.acc = m if self.acc is None else np.maximum(self.acc * 0.93, m)
            self.n += 1
        self.prev = g
        self.last = frame
        return self.n >= self.need

    def result(self):
        """(box, mask) of the moving person, or (None, None)."""
        if self.acc is None:
            return None, None
        m = (self.acc > 0.25).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 25)))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        if n <= 1:
            return None, None
        i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        x, y, w, h = st[i, :4]
        if st[i, cv2.CC_STAT_AREA] < 4 * self.cfg.min_area_px or h < 1.3 * w * 0.5:
            return None, None
        mask = (lab == i).astype(np.uint8) * 255
        # fill the silhouette: moving edges -> filled body (columns between the outer edges, per row)
        filled = mask.copy()
        for r in range(y, y + h):
            cols = np.flatnonzero(mask[r, x:x + w])
            if len(cols) >= 2:
                filled[r, x + cols[0]:x + cols[-1] + 1] = 255
        return (int(x), int(y), int(x + w), int(y + h)), filled


def hog_find_person(frame):
    """Full-body person (OpenCV's HOG people detector) for enrolment from ~1.5-3 m, or None. Box (x0, y0, x1, y1)."""
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    rects, weights = hog.detectMultiScale(frame, winStride=(8, 8), padding=(8, 8), scale=1.05)
    if len(rects) == 0:
        return None
    k = int(np.argmax(np.asarray(weights).ravel()))
    x, y, w, h = rects[k]
    return int(x), int(y), int(x + w), int(y + h)


# ------------------------------------------------------------------ tracking on the floor
class FloorKalman:
    """Constant-velocity Kalman filter of the person's feet on the floor: state (x, z, vx, vz)."""

    def __init__(self, x, z, t, accel=1.5, meas=0.04):
        self.s = np.array([x, z, 0.0, 0.0])
        self.P = np.diag([0.05, 0.05, 0.5, 0.5])
        self.t = t
        self.q = accel
        self.r = meas

    def predict(self, t):
        dt = max(0.0, min(t - self.t, 1.0))
        self.t = t
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.array([[0.5 * dt * dt, 0], [0, 0.5 * dt * dt], [dt, 0], [0, dt]])
        self.s = F @ self.s
        self.P = F @ self.P @ F.T + G @ G.T * self.q ** 2
        return self.s[:2].copy()

    def update(self, x, z, r_scale=1.0):
        Hm = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        R = np.eye(2) * (self.r * r_scale * max(1.0, self.s[1]) ** 2) ** 2   # foot-pixel error grows as z^2
        y = np.array([x, z]) - Hm @ self.s
        S = Hm @ self.P @ Hm.T + R
        d2 = float(y @ np.linalg.inv(S) @ y)
        if d2 > 9.0:                                     # outlier (bad foot pixel): robust, Huber-like down-weight
            R = R * (d2 / 9.0)
            S = Hm @ self.P @ Hm.T + R
        K = self.P @ Hm.T @ np.linalg.inv(S)
        self.s = self.s + K @ y
        self.P = (np.eye(4) - K @ Hm) @ self.P
        return float(np.sqrt(y @ np.linalg.inv(S) @ y))                    # Mahalanobis distance of the innovation


@dataclass
class PersonObs:
    seen: bool = False
    box: tuple = None                 # x0, y0, x1, y1 (pixels)
    foot_px: tuple = None
    x_m: float = None                 # feet on the floor (REAR frame), filtered
    z_m: float = None
    vx_mps: float = 0.0
    vz_mps: float = 0.0               # + = moving away from the car
    head_m: float = None              # top of the silhouette above the floor (None if cut by the picture top)
    top_cut: bool = False
    base_hidden: bool = False         # feet below the picture: nearer than the nearest visible floor
    edge_cut: bool = False            # cut by the left/right picture border: only partly seen, range unreliable
    identity: float = 0.0
    width_m: float = None
    mask: np.ndarray = field(default=None, repr=False)


class PersonFinder:
    def __init__(self, cfg, cam):
        self.cfg = cfg
        self.cam = cam
        self.model = AppearanceModel()
        self.kf = None
        self.last_seen = -1e9
        self.k_open = np.ones((3, 3), np.uint8)
        self.k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 21))

    @property
    def enrolled(self):
        return self.model.ready

    def enrol(self, frame, box, mask=None):
        self.model.fit(frame, box, mask)
        self.kf = None
        return self

    # ---------------------------------------------------------------- one frame
    def find(self, frame, t, tape_u=None):
        """tape_u (optional): per picture row, the column of the tape found in the previous frame (nan = none),
        so the tape under the person's feet is not taken for his shoes."""
        self.tape_u = tape_u
        obs = PersonObs()
        if not self.enrolled:
            return obs
        hsv = hsv_of(frame)
        bp = self.model.backproject(hsv)
        bp = cv2.GaussianBlur(bp, (5, 5), 0)
        raw = (bp > self.cfg.bp_threshold).astype(np.uint8) * 255
        m = cv2.morphologyEx(raw, cv2.MORPH_OPEN, self.k_open)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self.k_close)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        comps = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= self.cfg.min_area_px]
        if not comps:
            return self._miss(obs, t)
        cands = self._group(st, comps)
        pred = self.kf.predict(t) if (self.kf is not None and t - self.last_seen < 2.0) else None
        best, best_score = None, -1.0
        for g in cands:
            box = self._union(st, g)
            cmask = np.isin(lab, g).astype(np.uint8) * 255
            ident = self.model.identity(hsv, cmask)
            if ident < self.cfg.identity_min:
                continue
            score = ident
            fu, fv = self._foot(cmask, box)
            fv = self._ground_contact(frame, box, fv)
            if pred is not None and fv < self.cam.h - 2:
                p = self.cam.floor_point(fu, fv)
                if p is not None:
                    d = math.hypot(p[0] - pred[0], p[1] - pred[1])
                    score -= 0.6 * max(0.0, d - 0.35)          # far from where he should be: unlikely him
            if score > best_score:
                best, best_score = (g, box, cmask, ident, fu, fv), score
        if best is None:
            return self._miss(obs, t)
        g, box, cmask, ident, fu, fv = best
        H = self.cam.h
        obs.seen, obs.box, obs.identity, obs.mask = True, box, ident, cmask
        obs.top_cut = box[1] <= 1
        obs.base_hidden = box[3] >= H - 2
        box = (box[0], box[1], box[2], max(box[3], int(fv)))
        obs.box = box
        obs.base_hidden = box[3] >= H - 2
        obs.foot_px = (fu, fv)
        W = self.cam.w
        obs.edge_cut = box[0] <= 1 or box[2] >= W - 1
        r = self.cam.ray(fu, fv if fv < H else H - 1)
        bear = r[0] / max(r[2], 1e-6)                  # horizontal bearing x/z: precise, valid for any pixel
        lat = self.cam.C[0]
        tracking = self.kf is not None and t - self.last_seen <= 2.0
        kz = float(self.kf.s[1]) if tracking else None
        p = None if obs.base_hidden else self.cam.floor_point(fu, fv)
        r_scale = 1.0
        if obs.base_hidden:                            # feet under the picture: nearer than the nearest floor seen
            z = self.cam.nearest_floor_z()
            if kz is not None:
                z = min(z, max(0.2, kz))
            r_scale = 3.0
        elif p is not None:
            z = p[1]
        elif kz is not None:                           # no floor contact visible (leaving the picture, ...)
            z = kz
            r_scale = 3.0
        else:
            return self._miss(PersonObs(), t)          # cannot place him on the floor yet
        # lateral: bearing x range; the range from the foot row jumps with the stride, so it is smoothed
        zr = z if (kz is None or p is None) else 0.5 * kz + 0.5 * z
        x = lat + bear * zr
        if self.kf is None or t - self.last_seen > 2.0:
            self.kf = FloorKalman(x, z, t)
        else:
            self.kf.update(x, z, r_scale=r_scale)
        self.last_seen = t
        obs.x_m, obs.z_m = float(self.kf.s[0]), float(self.kf.s[1])
        obs.vx_mps, obs.vz_mps = float(self.kf.s[2]), float(self.kf.s[3])
        zz = obs.z_m                                     # filtered distance: the raw one jumps with the gait
        has_floor = p is not None
        if not obs.top_cut and (has_floor or obs.base_hidden or not obs.edge_cut):
            ys, xs = np.nonzero(cmask[box[1]:box[1] + 3, box[0]:box[2]])
            tu = box[0] + (float(np.median(xs)) if len(xs) else (box[2] - box[0]) / 2.0)
            obs.head_m = self.cam.height_at(tu, box[1], zz)
        pl = self.cam.floor_point(box[0], min(fv, H - 1))
        pr = self.cam.floor_point(box[2], min(fv, H - 1))
        if pl and pr:
            obs.width_m = abs(pr[0] - pl[0]) * zz / max(pl[1], 1e-3)
        if self.cfg.adapt_rate > 0 and ident > 0.75 and not obs.base_hidden and not obs.top_cut:
            self.model.adapt(hsv, cv2.bitwise_and(cmask, raw), rate=self.cfg.adapt_rate)   # never the gaps the closing filled
        return obs

    def _miss(self, obs, t):
        if self.kf is not None and t - self.last_seen < 2.0:
            self.kf.predict(t)
        return obs

    @staticmethod
    def _union(st, g):
        x0 = min(st[i, 0] for i in g)
        y0 = min(st[i, 1] for i in g)
        x1 = max(st[i, 0] + st[i, 2] for i in g)
        y1 = max(st[i, 1] + st[i, 3] for i in g)
        return int(x0), int(y0), int(x1), int(y1)

    def _group(self, st, comps):
        """Components that belong to one body (legs, shoes, arms, torso, head): boxes overlapping horizontally
        and close vertically are merged."""
        groups = [[i] for i in comps]
        merged = True
        while merged:
            merged = False
            for a in range(len(groups)):
                for b in range(a + 1, len(groups)):
                    A, B = self._union(st, groups[a]), self._union(st, groups[b])
                    wa, wb = A[2] - A[0], B[2] - B[0]
                    ov = min(A[2], B[2]) - max(A[0], B[0])
                    gapx = -ov
                    gapy = max(A[1], B[1]) - min(A[3], B[3])
                    hmax = max(A[3] - A[1], B[3] - B[1])
                    if (ov > -0.35 * max(wa, wb) or gapx < 0.25 * hmax) and gapy < 0.35 * hmax:
                        groups[a] += groups[b]
                        del groups[b]
                        merged = True
                        break
                if merged:
                    break
        return groups

    def _ground_contact(self, frame, box, v0):
        """The colour silhouette usually stops at the trouser hem (shoes are dark/neutral, like the floor).
        Scan down from it while the pixels under the legs differ from the floor beside them on the SAME row
        (same distance, same floor look): the last such row is where the shoes touch the floor.
        Works for any shoe colour; the faint mirror image on a glossy floor is below the contrast threshold."""
        H, W = frame.shape[:2]
        x0, y0, x1, y1 = box
        v0 = int(min(v0, H - 1))
        h = max(y1 - y0, 10)
        w = max(x1 - x0, 4)
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.int16)
        side = max(6, w // 3)
        r1 = min(H, v0 + max(12, int(0.6 * h)))
        if r1 - v0 < 3:
            return float(v0)
        D = np.zeros((r1 - v0, x1 - x0), bool)
        unsure = np.zeros(r1 - v0, bool)
        for k, r in enumerate(range(v0, r1)):
            row = g[r]
            ref = np.concatenate([row[max(0, x0 - 2 * side):max(0, x0 - side // 2)],
                                  row[min(W, x1 + side // 2):min(W, x1 + 2 * side)]])
            if len(ref) < 4:
                return float(v0)
            med = float(np.median(ref))
            spread = float(np.percentile(np.abs(ref - med), 80)) + 8.0
            unsure[k] = spread > 45.0            # the floor/wall edge crosses this row: no reference
            D[k] = np.abs(row[x0:x1] - med) > 1.6 * spread
            tu = self.tape_u[r] if getattr(self, "tape_u", None) is not None else None
            if tu is not None and np.isfinite(tu[0]):
                a, b = int(tu[0]) - x0, int(tu[1]) - x0 + 1
                D[k, max(0, a):max(0, b)] = False
        # floor features (the tape the person walks on, joints) go on below the shoes: drop those columns
        tail = D[-max(3, len(D) // 3):]
        floor_cols = tail.mean(0) > 0.5
        floor_cols = np.convolve(floor_cols.astype(float), np.ones(5), "same") > 0
        keep = ~floor_cols
        if keep.sum() < 3:
            return float(v0)
        frac = D[:, keep].mean(1)
        last, gap = v0, 0
        max_gap = max(3, h // 40)
        for k, f in enumerate(frac):
            if unsure[k]:
                continue
            if f > 0.08:
                last, gap = v0 + k + 1, 0
            else:
                gap += 1
                if gap > max_gap:
                    break
        return float(last)

    @staticmethod
    def _foot(mask, box):
        """Foot point. Row: the lowest row of the silhouette (refined later by the ground contact).
        Column: median column of the LOWER HALF of the body (both legs + hips): the lowest foot alone is the
        forward leg, ~10 cm off the body's centre and switching sides at every step."""
        x0, y0, x1, y1 = box
        h = max(y1 - y0, 1)
        band = mask[y0 + h // 2:y1, x0:x1]
        ys, xs = np.nonzero(band)
        u = x0 + (float(np.median(xs)) if len(xs) else (x1 - x0) / 2.0)
        rows = np.flatnonzero(mask[y0:y1, x0:x1].any(1))
        v = y0 + (int(rows[-1]) + 1 if len(rows) else h)
        return u, float(v)
