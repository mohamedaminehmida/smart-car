"""Fall detection from the rear camera.

Cue 1 (main): the head height above the floor (top of the silhouette, at the person's distance) drops FAST and
stays LOW, shortly after the person was seen standing. Sitting or crouching is slow and/or not low enough.
Cue 2 (when the head is out of the picture, i.e. the person is close): the silhouette becomes much wider than
high on the floor.
Cue 3: the head was dropping fast and the person then VANISHED from the middle of the picture (a backward fall:
from 12 cm above the floor a body lying behind its own shoes is almost invisible) -> fall. Walking out of the picture
sideways is not a fall (the guard says LOST / OFF_LINE).
A fall is LATCHED: it is only cleared once the person stands again for 2 s, or by an explicit reset.
"""
from collections import deque


class FallDetector:
    def __init__(self, cfg):
        self.cfg = cfg
        self.hist = deque()              # (t, head_m)
        self.last_standing_t = -1e9
        self.low_since = None
        self.fallen = False
        self.stand_since = None
        self.fell_at = None
        self.reason = ""
        self.last_drop_t = -1e9           # last time the head was seen dropping fast
        self.last_seen_t = -1e9
        self.last_central = False         # last view well inside the picture (not leaving by a side)

    def reset(self):
        self.__init__(self.cfg)

    def update(self, obs, t):
        c = self.cfg
        head = obs.head_m if (obs.seen and not obs.top_cut) else None
        if head is not None:
            self.hist.append((t, head))
        while self.hist and t - self.hist[0][0] > 1.5:
            self.hist.popleft()
        if head is not None and head > c.standing_m:
            self.last_standing_t = t

        if self.fallen:
            if head is not None and head > c.standing_m:
                self.stand_since = self.stand_since if self.stand_since is not None else t
                if t - self.stand_since >= 2.0:
                    self.fallen = False
                    self.reason = "stood up"
                    self.low_since = None
            else:
                self.stand_since = None
            return self.fallen

        was_standing = t - self.last_standing_t < 3.0
        speed = self._drop_speed(t)
        if speed is not None and speed > c.fall_drop_mps:
            self.last_drop_t = t
        if obs.seen:
            self.last_seen_t = t
            self.last_central = not getattr(obs, "edge_cut", False)
        elif (was_standing and self.last_central and self.last_drop_t >= self.last_seen_t - 0.6
              and t - self.last_seen_t >= c.fall_stay_s):     # was dropping when he vanished, still gone
            self.fallen, self.fell_at = True, t
            self.reason = "head dropped fast, then vanished from the middle of the picture"
            return True
        lying_shape = (obs.seen and obs.width_m is not None and obs.head_m is not None
                       and obs.width_m > 1.3 * max(obs.head_m, 0.1) and obs.head_m < c.fall_low_m)
        low = head is not None and head < c.fall_low_m
        if was_standing and (low or lying_shape):
            if self.low_since is None:
                fast = speed is not None and speed > c.fall_drop_mps
                if fast or lying_shape:
                    self.low_since = t
            elif t - self.low_since >= c.fall_stay_s:
                self.fallen, self.fell_at = True, t
                self.reason = "head dropped fast to %.2f m" % (head if head is not None else -1)
        elif head is not None and head >= c.fall_low_m:
            self.low_since = None
        return self.fallen

    def _drop_speed(self, t):
        """Fastest head drop (m/s, positive = going down) over ~0.5 s windows in the recent history."""
        h = list(self.hist)
        if len(h) < 2:
            return None
        best = 0.0
        j = 0
        for i in range(len(h)):
            while h[i][0] - h[j][0] > 0.6:
                j += 1
            dt = h[i][0] - h[j][0]
            if dt >= 0.15:
                best = max(best, (h[j][1] - h[i][1]) / dt)
        return best
