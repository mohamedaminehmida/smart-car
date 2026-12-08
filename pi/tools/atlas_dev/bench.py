import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE); _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_HERE)))
import sys, json
from multiprocessing import Pool
import sim1
def one(args):
    t, kw = args
    try:
        out, st, core = sim1.run(t, quiet=True, **kw)
        out["reg"] = core.atlas.reg["applied"]; out["w"] = round((core.atlas.width_m or 0) * 100, 1)
        return out
    except Exception as e:
        import traceback; return {"track": t, "error": traceback.format_exc()[-600:]}
if __name__ == "__main__":
    tracks = sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1] != "all" else ["straight", "s_curve", "corner", "zigzag90", "zigzag120", "holes", "loop"]
    kw = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    kw.setdefault("seconds", 60)
    with Pool(2) as p:
        for o in p.imap(one, [(t, kw) for t in tracks]):
            if "error" in o: print(o["track"], "ERROR", o["error"]); continue
            ok = (o["end"] and o["remaining"] < 0.3) or (o["track"] == "loop" and o["t"] > 59)
            print("%-10s %s rms %5.1f max %5.1f cm  t %5.1f  left %.2f m  lost %d  v %.2f  reg %d w %.1f  %s" % (o["track"], "OK  " if ok and o["max"] < 8 else ("ok~ " if ok else "FAIL"), o["rms"], o["max"], o["t"], o["remaining"] if o["remaining"] < 99 else -1, o["lost"], o["vmean"], o["reg"], o["w"], ",".join(o["states"])))
