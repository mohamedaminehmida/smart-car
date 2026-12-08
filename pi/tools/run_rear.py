"""Rear camera guard (pi/rear/): run it on the simulator, a USB webcam or a recorded video.

Standalone: it does NOT drive the car and does not talk to the autopilot. It prints what the guard decides
(one JSON line per state change, or per frame with --every) and can sound the alarms on the car's buzzer.

    cd pi
    python tools/run_rear.py --source sim:fall --out fall.mp4                  # simulator scenario -> annotated video
    python tools/run_rear.py --source sim:all                                 # every scenario, one summary line each
    python tools/run_rear.py --source usb:0 --enrol motion --buzzer           # on the car: USB webcam at the back
    python tools/run_rear.py --source video:rear.mp4 --enrol box:100,40,220,230 --out rear_annotated.mp4

Enrolment (who is THE person to guide):
    motion   the car stands still, the person makes a few steps behind it (2 s)   [default for usb/video]
    box:x0,y0,x1,y1   a box around him in the first frame (pixels of the --width x --height picture)
    hog      OpenCV's people detector on the first frames (full body visible, 1.5-3 m away)
    truth    simulator only: the box from the scenario's ground truth                [default for sim]
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rear.config import RearConfig  # noqa: E402
from rear.pipeline import RearPipeline  # noqa: E402
from rear.sounds import AlarmPlayer  # noqa: E402


def truth_box(sim, cam, t):
    tr = sim.truth(t)
    uv, _ = cam.project([[tr["x"] - 0.25, 0, tr["z"]], [tr["x"] + 0.25, 1.75, tr["z"]]])
    x0, x1 = sorted([uv[0, 0], uv[1, 0]])
    y0, y1 = sorted([uv[0, 1], uv[1, 1]])
    return x0, y0, x1, y1


def frames_from(source, cfg, fps):
    """Yields (t, frame_bgr resized to cfg, truth or None)."""
    kind, _, arg = source.partition(":")
    if kind == "sim":
        from rear.sim import RearSim
        sim = RearSim(cfg, arg or "follow")
        yield "sim", sim
        for t, img, tr in sim.frames(fps, 0.0, sim.sc.duration):
            yield t, img, tr
        return
    if kind == "usb":
        cap = cv2.VideoCapture(int(arg or 0))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    elif kind == "video":
        cap = cv2.VideoCapture(arg)
    else:
        raise SystemExit("unknown source %r (sim:<scenario> | usb:<index> | video:<file>)" % source)
    if not cap.isOpened():
        raise SystemExit("cannot open %s" % source)
    yield "cap", None
    vfps = cap.get(cv2.CAP_PROP_FPS) or fps
    t0, n = time.time(), 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        img = cv2.resize(img, (cfg.width, cfg.height), interpolation=cv2.INTER_AREA)
        t = (time.time() - t0) if kind == "usb" else n / vfps
        n += 1
        yield t, img, None
    cap.release()


def run(source, cfg, args, log):
    gen = frames_from(source, cfg, args.fps)
    kind, sim = next(gen)
    rp = RearPipeline(cfg)
    enrol = args.enrol or ("truth" if kind == "sim" else "motion")
    player = None
    if args.buzzer:
        from car.hardware import Hardware
        player = AlarmPlayer(Hardware(), log=lambda m: log({"info": m}))
        rp.guard.add_listener(player)
    writer = None
    timeline, ms = [], []
    for t, img, tr in gen:
        if not rp.person.enrolled:
            box = None
            if enrol == "truth" and sim is not None:
                box = truth_box(sim, rp.cam, t)
                rp.enrol_box(img, box)
            elif enrol.startswith("box:"):
                box = tuple(float(v) for v in enrol[4:].split(","))
                rp.enrol_box(img, box)
            elif enrol == "hog":
                box = rp.enrol_hog(img)
            else:
                box = rp.auto_enrol(img)
            if box is not None:
                log({"t": round(t, 2), "enrolled": [int(v) for v in box], "by": enrol.split(":")[0]})
        a = time.time()
        rep = rp.process(img, t)
        ms.append(1000 * (time.time() - a))
        if rep.changed or args.every:
            d = rep.to_dict()
            if tr is not None:
                d["truth"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in tr.items()}
            log(d)
        if rep.changed:
            timeline.append("%.1f:%s%s" % (t, rep.state, "(%s)" % rep.guide_side if rep.guide_side else ""))
        if args.out:
            vis = rp.draw(img, rep)
            if writer is None:
                writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
                                         (vis.shape[1], vis.shape[0]))
            writer.write(vis)
        if args.show:
            cv2.imshow("rear", rp.draw(img, rep))
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
    if writer is not None:
        writer.release()
    if player is not None:
        player.close()
    return timeline, (float(np.mean(ms)) if ms else 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="sim:follow", help="sim:<scenario>|sim:all, usb:<index>, video:<file>")
    ap.add_argument("--enrol", default=None, help="motion | box:x0,y0,x1,y1 | hog | truth (sim)")
    ap.add_argument("--config", default=None, help="JSON file of RearConfig values")
    ap.add_argument("--set", action="append", default=[], help="override a config value, e.g. --set far_m=2.5")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--out", default=None, help="annotated .mp4")
    ap.add_argument("--log", default=None, help="JSON lines file (default: stdout)")
    ap.add_argument("--every", action="store_true", help="log every frame, not only state changes")
    ap.add_argument("--buzzer", action="store_true", help="sound the alarms on the car's buzzer (on the Pi)")
    ap.add_argument("--show", action="store_true", help="show the annotated picture in a window")
    args = ap.parse_args()

    over = {}
    for s in args.set:
        k, _, v = s.partition("=")
        over[k] = json.loads(v)
    cfg = RearConfig.load(args.config, **over)
    fh = open(args.log, "w") if args.log else None

    def log(d):
        line = json.dumps(d)
        if fh:
            fh.write(line + "\n")
        elif not args.source.endswith(":all"):
            print(line)

    if args.source == "sim:all":
        from rear.sim import SCENARIOS
        for name in SCENARIOS:
            tl, m = run("sim:" + name, cfg, args, log)
            print("%-15s %5.1f ms/frame  %s" % (name, m, "  ".join(tl)))
    else:
        tl, m = run(args.source, cfg, args, log)
        print("# %s: %.1f ms/frame  %s" % (args.source, m, "  ".join(tl)), file=sys.stderr)
    if fh:
        fh.close()


if __name__ == "__main__":
    main()
