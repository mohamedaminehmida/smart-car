"""Test presets: ready-made sets of settings, one button each, to compare variants on the track ([U], round 5).

Why: "the tape detection and the autopilot do not work as intended" is impossible to fix without knowing WHICH
setting helps. Changing ten sliders by hand between runs is slow, error-prone and nobody remembers afterwards what
was tried. A preset is a named, described set of settings; applying it is one click, the run recorded with it is
tagged with its name, and "Back to my settings" puts back exactly what the team had before.

Files: `pi/presets/*.json`, one file per group (other engineers add their own files):

    {"group": "Tape detection", "order": 10, "about": "one line about the group",
     "presets": [{"id": "tape_loose", "name": "Looser", "description": "what it tests, what to look for",
                  "short": "loose", "params": {"tape_min_score": 0.6, "check_tape_width": false}}]}

(a plain JSON list of presets, each with its own "group", is accepted too). `pi/presets/user.json` holds the presets
saved from the console ("Save current settings as preset"), group "My presets".

Rules:
* Every value is checked against the Params (car/config.py): unknown key, wrong type, value outside the slider's
  range, or a key that is MEASURED on the car (calibration, wiring, see PROTECTED) -> the whole preset is skipped and
  the reason is listed in the console. A preset that silently half-applies would make an A/B test lie.
* One active preset per group; presets of different groups stack (e.g. "Speed: guide 0.25" + "Tape: looser"), the
  later one wins when two set the same key. Choosing another preset of the same group replaces the first one: the
  keys it set and the new one does not are put back to the user's values, so a run never inherits a leftover.
* Before a preset changes a setting for the first time, the user's own value is remembered (`saved`); "Back to my
  settings" writes those values back (exactly, then forgets them). Settings the presets never touched are left alone.
  The state is kept in `preset_state.json` next to the car's config, so a restart of the car does not lose it.
* A preset can only be applied while the autopilot is off: each recorded run is tagged with the presets it started
  with (session name suffix `_p-<short>`, `meta.json["preset"]`). "Back to my settings" works at any time.

Test plan: the team picks several presets; the console then steps through them, one autopilot run each:
preset applied -> the team starts the autopilot -> when the run ends (any reason) the result is noted and the next
preset is applied. A run stopped by the user within RUN_MIN_S is not counted (a bad start). At the end the settings
go back to what they were before the plan, and the checklist shows each run's result.

Messages (core.handle): preset_apply {id}, preset_remove {id}, preset_restore, preset_save {name, description},
preset_delete {id}, preset_reload, preset_plan {ids}, preset_plan_skip, preset_plan_stop.
"""
import json
import os
import re
import threading
import time

from .config import PARAMS, SPEC, _coerce

PI_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRESETS_DIR = os.path.join(PI_DIR, "presets")
USER_FILE = "user.json"
USER_GROUP = "My presets"
STATE_FILE = "preset_state.json"
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,47}$")
RUN_MIN_S = 3.0           # a run stopped by the user before this is a bad start: the test-plan step is not counted
PLAN_MAX = 24             # steps in a test plan
TAG_MAX = 40              # characters of the session-name suffix

# Measured on the car (calibration, wiring, the car's own dimensions): never changed by a preset. A preset made on
# another car (or before the camera was re-calibrated) must not undo a measurement.
PROTECTED = frozenset({
    "cam_calibrated", "cam_calib_done", "cam_calib_quality", "cam_height_cm", "cam_pitch_deg", "cam_hfov_deg",
    "cam_calib_tilt", "cam_calib_pan", "cam_tilt_gain", "cam_pan_gain", "cam_servo_lag_s", "cam_lens_arm_cm",
    "cam_pan_arm_cm", "cam_roll_deg", "cam_mount_yaw_deg", "cam_lens_up_cm", "cam_lens_side_cm", "head_hardware",
    "tape_width_cm", "car_speed_mps", "wheelbase_cm", "track_width_cm", "sonic_height_cm",
    "motor_reversed", "steer_reversed", "steer_trim", "balance", "steer_mode",
    "cam_pan_reversed", "cam_tilt_reversed", "cam_center_pan", "cam_center_tilt",
    "cam_pan_min", "cam_pan_max", "cam_tilt_min", "cam_tilt_max", "cam_hflip", "cam_vflip", "cam_yuv",
})
# Not saved in "Save current settings as preset" either: recording options and manual-driving comfort.
NOT_SAVED = PROTECTED | {"session_record", "session_video", "session_fps", "session_preroll_s", "session_keep",
                         "session_max_min", "session_min_free_mb", "session_detector_log", "manual_speed",
                         "show_rings"}


# -- files ------------------------------------------------------------------------------------------------------
def check_value(key, value):
    """None when `value` is a valid value for the Param `key`, else why not (plain English)."""
    p = SPEC.get(key)
    if p is None:
        return f"unknown setting '{key}'"
    if key in PROTECTED:
        return f"'{key}' is measured on the car (calibration / wiring), not a test setting"
    if p.kind == "bool":
        if not isinstance(value, bool):
            return f"{key}: expected true or false, got {value!r}"
    elif p.kind == "choice":
        if value not in p.choices:
            return f"{key}: {value!r} is not one of {', '.join(p.choices)}"
    else:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"{key}: expected a number, got {value!r}"
        if not p.lo - 1e-9 <= value <= p.hi + 1e-9:
            return f"{key}: {value} is outside {p.lo:g}..{p.hi:g}"
        if p.kind == "int" and abs(value - round(value)) > 1e-9:
            return f"{key}: {value} must be a whole number"
    return None


def _slug(text, n=24):
    return re.sub(r"[^A-Za-z0-9\-]+", "-", str(text)).strip("-").lower()[:n].strip("-")


def _read_file(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _entries(data, path):
    """(file-level group, order, about, [raw presets]) from one file's JSON."""
    stem = os.path.splitext(os.path.basename(path))[0]
    if isinstance(data, list):
        return None, 100, "", data
    if isinstance(data, dict):
        order = data.get("order", 100)
        return (data.get("group") or None, order if isinstance(order, (int, float)) else 100,
                str(data.get("about") or ""), data.get("presets") if isinstance(data.get("presets"), list) else
                [data] if "params" in data else [])
    raise ValueError(f"{stem}: expected a list of presets or an object with \"presets\"")


def _validate(raw, group, src, user=False):
    """A clean preset dict from a raw one, or raise ValueError(why)."""
    if not isinstance(raw, dict):
        raise ValueError("not an object")
    pid = raw.get("id")
    if not isinstance(pid, str) or not ID_RE.match(pid):
        raise ValueError(f"bad or missing id {pid!r} (letters, digits, _ and -)")
    params = raw.get("params")
    if not isinstance(params, dict) or not params:
        raise ValueError(f"{pid}: no \"params\"")
    bad = [e for e in (check_value(k, v) for k, v in params.items()) if e]
    if bad:
        raise ValueError(f"{pid}: " + "; ".join(bad[:4]) + (f" (+{len(bad) - 4} more)" if len(bad) > 4 else ""))
    group = USER_GROUP if user else (raw.get("group") or group or "Other")
    short = _slug(raw.get("short") or pid.replace("_", "-"), 16) or "x"
    return {"id": pid, "name": str(raw.get("name") or pid)[:60], "description": str(raw.get("description") or "")[:300],
            "group": str(group)[:40], "short": short, "user": bool(user), "file": os.path.basename(src),
            "params": {k: _coerce(SPEC[k], v) for k, v in params.items()}}


def load_presets(folder=PRESETS_DIR, user_path=None):
    """Read every preset file. Returns (presets in display order, groups [{name, about}], errors [str]).
    Invalid presets (and a later preset with an id already used) are left out and reported in `errors`."""
    user_path = user_path or os.path.join(folder, USER_FILE)
    try:
        files = sorted(os.path.join(folder, f) for f in os.listdir(folder)
                       if f.endswith(".json") and f != USER_FILE and not f.startswith("."))
    except OSError:
        files = []
    sources = [(f, False) for f in files]
    if os.path.isfile(user_path):
        sources.append((user_path, True))
    presets, errors, seen, groups = [], [], set(), {}
    for n, (path, user) in enumerate(sources):
        try:
            group, order, about, raws = _entries(_read_file(path), path)
        except (OSError, ValueError) as e:
            errors.append(f"{os.path.basename(path)}: cannot read it ({e})")
            continue
        if user:
            group, order = USER_GROUP, 10_000
        for raw in raws:
            try:
                p = _validate(raw, group, path, user)
            except ValueError as e:
                errors.append(f"{os.path.basename(path)}: {e}")
                continue
            if p["id"] in seen:
                errors.append(f"{os.path.basename(path)}: id '{p['id']}' is used twice (kept the first one)")
                continue
            seen.add(p["id"])
            g = groups.setdefault(p["group"], {"name": p["group"], "about": "", "order": order, "n": n})
            if about and not g["about"] and p["group"] == group:
                g["about"] = about
            g["order"] = min(g["order"], order)
            presets.append(p)
    gl = sorted(groups.values(), key=lambda g: (g["order"], g["n"], g["name"]))
    if USER_GROUP not in groups:
        gl.append({"name": USER_GROUP, "about": "", "order": 10_000, "n": 10_000})
    rank = {g["name"]: i for i, g in enumerate(gl)}
    presets.sort(key=lambda p: rank[p["group"]])        # stable: file order inside a group
    for g in gl:
        if g["name"] == USER_GROUP and not g["about"]:
            g["about"] = "Your own presets: 'Save current settings as preset' stores every test setting as it is now."
    return presets, [{"name": g["name"], "about": g["about"]} for g in gl], errors


def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _same(a, b):
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) < 1e-9
        except (TypeError, ValueError):
            return False
    return a == b


# -- the manager (one per CarCore) ---------------------------------------------------------------------------
class PresetManager:
    """Applies / removes presets, remembers the user's values, runs test plans. Thread-safe: messages arrive on the
    web server's thread, `tick` runs in the 50 Hz control loop (and costs nothing without a test plan)."""

    def __init__(self, core, folder=None, user_path=None, state_path=None):
        self.core = core
        self.cfg = core.cfg
        self.folder = folder or PRESETS_DIR
        self.user_path = user_path or os.path.join(self.folder, USER_FILE)
        cfg_dir = os.path.dirname(os.path.abspath(getattr(self.cfg, "path", "") or os.path.join(PI_DIR, "x")))
        self.state_path = state_path or os.path.join(cfg_dir, STATE_FILE)
        self._lock = threading.RLock()
        self.rev = 0                   # +1 whenever the list of presets changes (the console reloads it)
        self.presets, self.groups, self.errors, self.by_id = [], [], [], {}
        self.stack = []                # active presets, in the order applied: [{"id", "applied"}]
        self.saved = {}                # key -> the user's own value, before a preset changed it
        self.plan = None
        self._view = {"active": None, "plan": None, "rev": 0, "n": 0, "errors": 0}
        self._finished_seen = None
        self._load()
        self._load_state()
        with self._lock:
            self._sync()
            self._publish()

    # -- loading ----------------------------------------------------------------------------------------------
    def _load(self):
        presets, groups, errors = load_presets(self.folder, self.user_path)
        with self._lock:
            self.presets, self.groups, self.errors = presets, groups, errors
            self.by_id = {p["id"]: p for p in presets}
            self.rev += 1
        for e in errors:
            print("preset skipped:", e)

    def _load_state(self):
        try:
            st = _read_file(self.state_path)
        except (OSError, ValueError):
            return
        if not isinstance(st, dict):
            return
        saved = st.get("saved") if isinstance(st.get("saved"), dict) else {}
        self.saved = {k: _coerce(SPEC[k], v) for k, v in saved.items() if k in SPEC}
        self.stack = [{"id": e["id"], "applied": float(e.get("applied") or 0.0)} for e in st.get("stack") or []
                      if isinstance(e, dict) and e.get("id") in self.by_id]
        plan = st.get("plan")
        if isinstance(plan, dict) and isinstance(plan.get("steps"), list):
            for s in plan["steps"]:
                if s.get("state") == "running":         # the car restarted during a run: run it again
                    s["state"] = "ready"
            self.plan = plan

    def _save_state(self):
        try:
            _write_json(self.state_path, {"saved": self.saved, "stack": self.stack, "plan": self.plan})
        except OSError as e:
            print("preset state not saved:", repr(e))

    # -- applying -----------------------------------------------------------------------------------------------
    def _target(self):
        out = {}
        for e in self.stack:
            p = self.by_id.get(e["id"])
            if p is not None:
                out.update(p["params"])
        return out

    def _sync(self):
        """Make the config = the user's values + the active presets (in order). Keys no preset sets any more go back
        to the user's value."""
        self.stack = [e for e in self.stack if e["id"] in self.by_id]
        target = self._target()
        cfg = self.cfg
        for key in [k for k in self.saved if k not in target]:
            value = self.saved.pop(key)
            if not _same(cfg[key], value):
                cfg.set(key, value)
        for key, value in target.items():
            if key not in self.saved:
                self.saved[key] = cfg[key]
            if not _same(cfg[key], value):
                cfg.set(key, value)

    def _active(self):
        """`core.active_preset`: None, or {"id", "name", "applied", "changed": {key: [mine, now]}, "tag", "presets":
        [...each active preset with its own changes...], "test_plan": {...} during a test plan}."""
        if not self.stack:
            return None
        items, owner = [], {}
        for e in self.stack:
            for k in self.by_id[e["id"]]["params"]:
                owner[k] = e["id"]
        changed = {}
        for e in self.stack:
            p = self.by_id[e["id"]]
            mine, same, over = {}, [], []
            for k, v in p["params"].items():
                if owner[k] != p["id"]:
                    over.append(k)
                elif _same(self.saved.get(k), v):
                    same.append(k)
                else:
                    mine[k] = [self.saved.get(k), v]
                    changed[k] = mine[k]
            items.append({"id": p["id"], "name": p["name"], "group": p["group"], "short": p["short"],
                          "applied": e["applied"], "changed": mine, "same": same, "overridden": over})
        tag = ".".join(i["short"] for i in items)[:TAG_MAX].strip(".-")     # shorts are slugs: [a-z0-9-]
        out = {"id": "+".join(i["id"] for i in items), "name": " + ".join(i["name"] for i in items),
               "applied": max(i["applied"] for i in items), "changed": changed, "tag": tag,
               "presets": items}
        step = self._plan_step()
        if step is not None:
            out["test_plan"] = {"plan": self.plan["id"], "step": self.plan["i"] + 1, "of": len(self.plan["steps"]),
                                "preset": step["id"]}
        return out

    def _publish(self):
        """Refresh what the console and the session recorder read (core.active_preset, snapshot)."""
        active = self._active()
        self.core.active_preset = active
        plan = None
        if self.plan is not None:
            plan = {"id": self.plan["id"], "state": self.plan["state"], "i": self.plan["i"],
                    "steps": [{k: s.get(k) for k in ("id", "name", "state", "result", "session")}
                              for s in self.plan["steps"]]}
        self._view = {"active": active, "plan": plan, "rev": self.rev, "n": len(self.presets),
                      "errors": len(self.errors)}

    def _changed_text(self, active, pid):
        item = next((i for i in (active or {}).get("presets", []) if i["id"] == pid), None)
        if item is None or not item["changed"]:
            return "nothing to change (already set)"
        parts = [f"{k} {_fmt(a)} -> {_fmt(b)}" for k, (a, b) in list(item["changed"].items())[:3]]
        more = len(item["changed"]) - 3
        return ", ".join(parts) + (f" (+{more} more)" if more > 0 else "")

    def _event(self, text, level="info"):
        ev = getattr(self.core, "_event", None)
        if ev is not None:
            ev("preset", text, level)

    def _auto(self):
        return getattr(self.core, "mode", "manual") == "auto"

    def apply(self, pid, now=None):
        """Apply a preset (replacing the active one of its group). False (with an event saying why) if refused."""
        now = time.time() if now is None else now
        with self._lock:
            p = self.by_id.get(pid)
            if p is None:
                self._event(f"Unknown preset '{pid}' (reload the page?).", "warn")
                return False
            if self._auto():
                self._event("Stop the autopilot first: each recorded run is tagged with the presets it started with.",
                            "warn")
                return False
            if self._plan_active():
                self._event("A test plan is running: stop it first (Test presets card).", "warn")
                return False
            self.stack = [e for e in self.stack
                          if e["id"] != pid and self.by_id.get(e["id"], {}).get("group") != p["group"]]
            self.stack.append({"id": pid, "applied": round(now, 3)})
            self._sync()
            self._publish()
            self._save_state()
            self._event(f"Preset '{p['name']}' ({p['group']}): {self._changed_text(self.core.active_preset, pid)}.")
            return True

    def remove(self, pid):
        with self._lock:
            if self._plan_active():
                self._event("A test plan is running: stop it first (Test presets card).", "warn")
                return False
            if self._auto():
                self._event("Stop the autopilot first (or use 'Back to my settings').", "warn")
                return False
            if not any(e["id"] == pid for e in self.stack):
                return False
            self.stack = [e for e in self.stack if e["id"] != pid]
            self._sync()
            self._publish()
            self._save_state()
            self._event(f"Preset '{self.by_id[pid]['name']}' removed: its settings are yours again.")
            return True

    def restore(self):
        """Back to my settings: every value a preset changed goes back to what the user had (any time, also while
        driving: it is the way out of a bad preset). Stops a running test plan."""
        with self._lock:
            n = len(self.saved)
            if self.plan is not None and self.plan["state"] != "done":
                self.plan["state"] = "stopped"
            self.stack = []
            self._sync()
            self._publish()
            self._save_state()
            self._event(f"Back to your own settings ({n} restored)." if n else "Your own settings are active already.")
            return True

    def forget(self):
        """'Reset all to defaults' in the console: the remembered values are meaningless now."""
        with self._lock:
            self.stack, self.saved, self.plan = [], {}, None
            self._publish()
            self._save_state()

    # -- user presets ---------------------------------------------------------------------------------------------
    def _user_list(self):
        try:
            data = _read_file(self.user_path)
        except (OSError, ValueError):
            return []
        return data.get("presets", []) if isinstance(data, dict) else data if isinstance(data, list) else []

    def save_user(self, name, description=""):
        """Store every test setting as it is now (calibration, wiring and recording options left out) as a preset of
        the group "My presets" (pi/presets/user.json). The same name replaces the older one."""
        name = " ".join(str(name or "").split())[:40]
        if not name:
            self._event("Give the preset a name.", "warn")
            return None
        pid = "user_" + (_slug(name, 30).replace("-", "_") or "preset")
        cfg = self.cfg
        params = {p.key: cfg[p.key] for p in PARAMS if p.key not in NOT_SAVED}
        entry = {"id": pid, "name": name, "description": str(description or "").strip()[:300]
                 or f"Saved from the console on {time.strftime('%d %b %H:%M')}.", "params": params}
        with self._lock:
            items = [e for e in self._user_list() if isinstance(e, dict) and e.get("id") != pid] + [entry]
            try:
                os.makedirs(os.path.dirname(self.user_path) or ".", exist_ok=True)
                _write_json(self.user_path, {"group": USER_GROUP, "presets": items})
            except OSError as e:
                self._event(f"Could not save the preset: {e}", "warn")
                return None
            self._load()
            self._sync()
            self._publish()
        self._event(f"Saved your current settings as the preset '{name}' (My presets).")
        return pid

    def delete_user(self, pid):
        with self._lock:
            p = self.by_id.get(pid)
            if p is None or not p["user"]:
                self._event("Only your own presets (My presets) can be deleted.", "warn")
                return False
            if any(e["id"] == pid for e in self.stack) and (self._auto() or self._plan_active()):
                self._event("This preset is in use: stop the autopilot / the test plan first.", "warn")
                return False
            items = [e for e in self._user_list() if not (isinstance(e, dict) and e.get("id") == pid)]
            try:
                _write_json(self.user_path, {"group": USER_GROUP, "presets": items})
            except OSError as e:
                self._event(f"Could not delete the preset: {e}", "warn")
                return False
            self._load()
            self._sync()            # if it was active, its settings go back to the user's
            self._publish()
            self._save_state()
        self._event(f"Preset '{p['name']}' deleted.")
        return True

    def reload(self):
        self._load()
        with self._lock:
            self._sync()
            self._publish()
            self._save_state()
        self._event(f"{len(self.presets)} presets loaded" + (f", {len(self.errors)} skipped (see the card)."
                                                             if self.errors else "."),
                    "warn" if self.errors else "info")

    # -- test plans -----------------------------------------------------------------------------------------------
    def _plan_active(self):
        return self.plan is not None and self.plan["state"] == "running"

    def _plan_step(self):
        if not self._plan_active():
            return None
        i = self.plan["i"]
        return self.plan["steps"][i] if 0 <= i < len(self.plan["steps"]) else None

    def plan_start(self, ids, now=None):
        now = time.time() if now is None else now
        with self._lock:
            ids = [i for i in (ids or []) if isinstance(i, str)][:PLAN_MAX]
            unknown = [i for i in ids if i not in self.by_id]
            if not ids or unknown:
                self._event("Pick at least one preset for the test plan." if not ids else
                            f"Unknown preset(s) {', '.join(unknown)}: reload the page.", "warn")
                return False
            if self._auto():
                self._event("Stop the autopilot first, then start the test plan.", "warn")
                return False
            self.plan = {"id": time.strftime("%Y%m%d-%H%M%S", time.localtime(now)), "started": round(now, 3),
                         "state": "running", "i": 0, "base": [dict(e) for e in self.stack],
                         "steps": [{"id": i, "name": self.by_id[i]["name"], "state": "pending"} for i in ids]}
            self._event(f"Test plan: {len(ids)} runs. Each preset is applied in turn; start the autopilot for each.")
            self._enter(0, now)
            return True

    def _enter(self, i, now):
        """Go to step i: the plan's starting presets, with the step's preset replacing its group's one."""
        plan = self.plan
        plan["i"] = i
        steps = plan["steps"]
        if i >= len(steps):
            plan["state"] = "done"
            self.stack = [dict(e) for e in plan["base"]]
            self._sync()
            self._publish()
            self._save_state()
            done = sum(1 for s in steps if s["state"] == "done")
            self._event(f"Test plan finished: {done} runs. Settings are back to what they were before the plan; "
                        f"compare the runs in the Test presets card or with tools/session_report.py.")
            return
        step = steps[i]
        p = self.by_id.get(step["id"])
        if p is None:
            step["state"], step["result"] = "skipped", {"note": "preset not found"}
            self._enter(i + 1, now)
            return
        self.stack = [dict(e) for e in plan["base"] if self.by_id.get(e["id"], {}).get("group") != p["group"]]
        self.stack.append({"id": p["id"], "applied": round(now, 3)})
        self._sync()
        step["state"] = "ready"
        step.pop("result", None)
        self._publish()
        self._save_state()
        self._event(f"Test plan {i + 1}/{len(steps)}: '{p['name']}' applied "
                    f"({self._changed_text(self.core.active_preset, p['id'])}). Put the car on the line and start "
                    f"the autopilot.")

    def plan_skip(self, now=None):
        now = time.time() if now is None else now
        with self._lock:
            step = self._plan_step()
            if step is None:
                return False
            if step["state"] == "running" or self._auto():
                self._event("Stop the autopilot first: the run in progress belongs to this step.", "warn")
                return False
            step["state"] = "skipped"
            self._enter(self.plan["i"] + 1, now)
            return True

    def plan_stop(self):
        """Stop (or, when finished, close) the test plan: back to the presets active before it."""
        with self._lock:
            if self.plan is None:
                return False
            if self.plan["state"] == "running":
                self.plan["state"] = "stopped"
                self.stack = [dict(e) for e in self.plan["base"]]
                self._sync()
                self._event("Test plan stopped: settings are back to what they were before it.")
            else:
                self.plan = None
            self._publish()
            self._save_state()
            return True

    def tick(self, now):
        """Control loop, every tick (after the session recorder): notices when a test-plan run starts and ends."""
        if self.plan is None:
            return
        with self._lock:
            self._fill_results()
            step = self._plan_step()
            if step is None:
                return
            core = self.core
            auto = core.mode == "auto"
            if step["state"] == "ready" and auto:
                step["state"] = "running"
                step["t0"] = now
                active = ((core.sessions.status() or {}).get("active") or {}) if getattr(core, "sessions", None) else {}
                step["session"] = active.get("name")
                self._publish()
                self._save_state()
            elif step["state"] == "running" and not auto:
                dur = now - float(step.get("t0") or now)
                reason = ("estop" if core.estop else "link_lost" if not core.link_ok else
                          {"end": "end_of_line", "lost": "line_lost"}.get(core.auto_state, "user"))
                if reason == "user" and dur < RUN_MIN_S:
                    step["state"] = "ready"           # a bad start: not counted, the same preset stays
                    step.pop("session", None)
                    self._publish()
                    self._save_state()
                    self._event(f"Run stopped by you after {dur:.1f} s: not counted. Start again when ready.")
                    return
                step["state"] = "done"
                step["result"] = {"duration_s": round(dur, 1), "end_reason": reason}
                self._fill_results()
                n = len(self.plan["steps"])
                self._event(f"Test plan run {self.plan['i'] + 1}/{n} done ({_END.get(reason, reason)} after "
                            f"{dur:.0f} s).")
                self._enter(self.plan["i"] + 1, now)

    def _fill_results(self):
        """Add the recorded session's summary (mean speed, offset...) to the step it belongs to, once written."""
        rec = getattr(self.core, "sessions", None)
        if rec is None or self.plan is None:
            return
        finished = getattr(rec, "finished", None)
        if finished == self._finished_seen:
            return
        self._finished_seen = finished
        last = getattr(rec, "last", None) or {}
        for s in self.plan["steps"]:
            if s.get("session") and s.get("session") == last.get("name") and s.get("result") is not None:
                for k in ("duration_s", "end_reason", "mean_speed_pct", "max_abs_offset_cm", "time_searching_s"):
                    if last.get(k) is not None:
                        s["result"][k] = last[k]
                self._publish()
                self._save_state()

    # -- console -----------------------------------------------------------------------------------------------
    def catalog(self):
        """For the console (hello and GET /api/presets): every preset, the groups, what was skipped and why."""
        with self._lock:
            return {"rev": self.rev, "groups": list(self.groups), "errors": list(self.errors),
                    "presets": [{k: p[k] for k in ("id", "name", "description", "group", "short", "user", "params")}
                                for p in self.presets]}

    def snapshot(self):
        """Small, for the 20 Hz state message: the active presets with their changes, the test plan, the list's rev."""
        return self._view

    def handle(self, msg):
        """preset_* messages. True when the message was for the presets."""
        t = msg.get("t")
        if t == "cfg_reset":
            self.forget()
            return False                 # core still resets the config
        if not isinstance(t, str) or not t.startswith("preset_"):
            return False
        pid = msg.get("id")
        if t == "preset_apply":
            self.apply(pid)
        elif t == "preset_remove":
            self.remove(pid)
        elif t == "preset_restore":
            self.restore()
        elif t == "preset_save":
            self.save_user(msg.get("name"), msg.get("description"))
        elif t == "preset_delete":
            self.delete_user(pid)
        elif t == "preset_reload":
            self.reload()
        elif t == "preset_plan":
            self.plan_start(msg.get("ids"))
        elif t == "preset_plan_skip":
            self.plan_skip()
        elif t == "preset_plan_stop":
            self.plan_stop()
        return True


_END = {"end_of_line": "end of the line", "line_lost": "line lost", "user": "stopped by you", "estop": "emergency stop",
        "link_lost": "connection lost"}


def _fmt(v):
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)
