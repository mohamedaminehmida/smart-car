"""Web server for the Smart Car console.

    python server.py                 # on the Pi
    python server.py --dev           # on a PC: fake hardware + synthetic camera (UI work only)
    python server.py --https         # needed by some browsers for gamepad support
"""
import argparse
import asyncio
import inspect
import json
import os
import shutil
import subprocess
import time
import traceback
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from car import calib_log, session_log
from car.core import VIEWS, CarCore
from car.hardware import Hardware, NullHardware

HERE = os.path.dirname(os.path.abspath(__file__))
core: CarCore = None
STATE_HZ = 20
STARTED = time.time()


def _version():
    """What software this car runs: the git commit (+ "-dirty" with local edits) and the newest console file's time.
    The console compares it on every reconnect: a different value means the page is old and should be reloaded."""
    commit = "unknown"
    try:
        out = subprocess.run(["git", "-C", HERE, "describe", "--always", "--dirty", "--abbrev=7"],
                             capture_output=True, text=True, timeout=2)
        if out.returncode == 0 and out.stdout.strip():
            commit = out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    web = os.path.join(HERE, "web")
    try:
        stamp = max(int(os.path.getmtime(os.path.join(web, f))) for f in os.listdir(web))
    except (OSError, ValueError):
        stamp = 0
    return f"{commit}+{stamp}"


VERSION = _version()


def _cpu_temp_c():
    """The SoC temperature in degC (Raspberry Pi / Linux), None elsewhere. The Pi slows itself down from ~80 degC."""
    try:
        with open("/sys/class/thermal/thermal_zone0/temp", "r") as f:
            return round(int(f.read().strip()) / 1000.0, 1)
    except (OSError, ValueError):
        return None


@asynccontextmanager
async def lifespan(app):
    core.start()
    yield
    try:
        core.shutdown()
    except Exception:           # a failing part must not leave the motors running or the settings unsaved
        traceback.print_exc()
        for fn in (lambda: core.hw.stop(), lambda: core.cfg.save(), lambda: core.hw.close()):
            try:
                fn()
            except Exception as e:
                print("shutdown:", repr(e))


app = FastAPI(lifespan=lifespan, title="Smart Car Console")


@app.get("/stream/{view}")
async def stream(view: str):
    if view not in VIEWS:
        raise HTTPException(404, "unknown view")

    async def frames():
        core.vision.subscribe(view, +1)
        last = -1
        try:
            while True:
                jpg, fid = core.vision.jpeg(view)
                if jpg is not None and fid != last:
                    last = fid
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                           + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                await asyncio.sleep(0.012)
        finally:
            core.vision.subscribe(view, -1)

    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


def _dumps(obj):
    """JSON for the console. Other modules may put numpy numbers in the snapshot: convert them instead of
    letting one bad value kill the state stream (the console would then show a frozen car)."""
    return json.dumps(obj, default=session_log._jsonable)


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    prev, driving = core.driver, core.mode == "auto"
    cid = core.client_connected()
    if driving and prev is not None and prev in core.clients:
        # A console opened while the autopilot drives (a phone joining mid-run) watches: it must not silently take
        # the car from the one running the test. "Drive from here" takes control; STOP works from any console.
        core.driver = prev
    try:
        hello = core.hello(cid)
        hello["server"] = {"version": VERSION, "started": round(STARTED)}
        await sock.send_text(_dumps(hello))
    except Exception:
        core.client_disconnected(cid)
        return
    sent_cfg = core.cfg.version

    async def sender():
        nonlocal sent_cfg
        try:
            while True:
                await sock.send_text(_dumps(core.snapshot()))
                if core.cfg.version != sent_cfg:
                    sent_cfg = core.cfg.version
                    await sock.send_text(_dumps({"t": "cfg", "cfg": core.cfg.as_dict()}))
                await asyncio.sleep(1.0 / STATE_HZ)
        except asyncio.CancelledError:
            raise
        except Exception as e:      # broken socket, or a snapshot bug: close, the console reconnects by itself
            print("ws sender stopped:", repr(e))
            try:
                await sock.close()
            except Exception:
                pass

    task = asyncio.create_task(sender())
    try:
        while True:
            try:
                msg = json.loads(await sock.receive_text())
            except (ValueError, KeyError):      # not JSON, or a binary frame (no "text"): ignore it
                continue
            if not isinstance(msg, dict):
                continue
            if msg.get("t") == "take_control":
                # a watching console (another tab / laptop) asks to drive: it becomes the driver
                if cid in core.clients:
                    core.driver = cid
                    core.last_client = time.time()
                    core._event("driver", f"Console {cid} took control.")
                continue
            try:
                core.handle(msg, cid)
            except Exception as e:
                # One bad message (or a bug behind it) must not drop the connection: that would stop the car
                # ("connection lost") and hide the error. Report it in the console instead.
                traceback.print_exc()
                try:
                    core._event("error", f"The car could not do '{msg.get('t')}': {e!r}", "warn")
                except Exception:
                    pass
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        task.cancel()
        core.client_disconnected(cid)


# -- health / status: one small JSON for a quick check from a phone or a script (curl http://car:8000/api/health)
@app.get("/api/health")
@app.get("/api/status")
def health():
    res = getattr(core.vision, "result", None)
    fps, lat = round(float(core.vision.fps), 1), round(float(core.vision.latency_ms))
    try:
        load = [round(x, 2) for x in os.getloadavg()]
    except (OSError, AttributeError):
        load = None
    cfg = core.cfg
    return JSONResponse({
        "ok": True, "version": VERSION, "uptime_s": round(time.time() - STARTED),
        "mode": core.mode, "estop": core.estop, "auto_state": getattr(core, "auto_state", None),
        "model": cfg["auto_model"], "safety": cfg["auto_safety"],
        "line_detector": None if cfg["auto_model"] == "atlas" else cfg["vision_mode"],
        "vision": {"fps": fps, "latency_ms": lat, "proc_ms": round(float(core.vision.proc_ms), 1),
                   "slow": fps < 8 or lat > 150, "line_found": bool(getattr(res, "found", False))},
        "camera": core.camera.backend, "camera_error": core.camera.error,
        "clients": len(core.clients), "driver": core.driver,
        "cpu_temp_c": _cpu_temp_c(), "load": load,
        "active_preset": (core.active_preset or {}).get("name") if getattr(core, "active_preset", None) else None,
    }, headers={"Cache-Control": "no-store"})


# -- autopilot sessions (car/session_log.py) ---------------------------------------------------------
def _sessions_root():
    rec = getattr(core, "sessions", None)
    return rec.root if rec is not None else session_log.SESSIONS_DIR


def _active_session():
    rec = getattr(core, "sessions", None)
    st = rec.status() if rec is not None else {}
    return (st.get("active") or {}).get("name")


def _zip_response(folders, filename):
    return StreamingResponse(session_log.iter_zip(folders), media_type="application/zip",
                             headers={"Content-Disposition": f'attachment; filename="{filename}"',
                                      "Cache-Control": "no-store"})


@app.get("/api/sessions")
def sessions_list():
    root = _sessions_root()
    rec = getattr(core, "sessions", None)
    return JSONResponse({"sessions": session_log.list_sessions(root, _active_session()),
                         "status": rec.status() if rec is not None else None,
                         "free_mb": None if session_log.free_mb(root) is None else round(session_log.free_mb(root))},
                        headers={"Cache-Control": "no-store"})


@app.get("/api/sessions/download-all")
def sessions_download_all(n: int = 5):
    """The newest n finished sessions in one zip (the one being recorded is left out)."""
    root, active = _sessions_root(), _active_session()
    names = [s["name"] for s in session_log.list_sessions(root, active) if not s["active"]][:max(1, min(n, 50))]
    if not names:
        raise HTTPException(404, "no sessions recorded yet")
    folders = [session_log.session_dir(root, x) for x in names]
    return _zip_response([f for f in folders if f], f"sessions-{time.strftime('%Y%m%d-%H%M%S')}.zip")


@app.get("/api/sessions/{name}/download")
def sessions_download(name: str):
    folder = session_log.session_dir(_sessions_root(), name)
    if folder is None:
        raise HTTPException(404, "no such session")
    if name == _active_session():
        raise HTTPException(409, "this session is still being recorded: stop the autopilot first")
    return _zip_response([folder], f"{name}.zip")


@app.delete("/api/sessions/{name}")
def sessions_delete(name: str):
    folder = session_log.session_dir(_sessions_root(), name)
    if folder is None:
        raise HTTPException(404, "no such session")
    if name == _active_session():
        raise HTTPException(409, "this session is still being recorded")
    shutil.rmtree(folder, ignore_errors=True)
    return {"deleted": name}


# -- test presets [U] (car/presets.py): the console reloads the list when snapshot()["presets"]["rev"] changes -----
@app.get("/api/presets")
def presets_list():
    return JSONResponse(core.presets.catalog(), headers={"Cache-Control": "no-store"})


# -- [C] calibration logs (car/calib_log.py): one folder per calibration / self-test run -------------------
def _calib_root():
    cal = getattr(core, "calib", None)
    return cal.log.root if cal is not None else calib_log.default_root()


@app.get("/api/calibration/logs")
def calibration_logs():
    root = _calib_root()
    return JSONResponse({"logs": [calib_log.summary(root, n) for n in calib_log.list_logs(root)[:30]]},
                        headers={"Cache-Control": "no-store"})


@app.get("/api/calibration/last.zip")
def calibration_last(n: int = 1, kind: str = ""):
    """The newest calibration log(s) in one zip (kind: smart / remount / selftest, or all)."""
    root = _calib_root()
    names = [x for x in calib_log.list_logs(root) if not kind or x.endswith("_" + kind)][:max(1, min(n, 20))]
    if not names:
        raise HTTPException(404, "no calibration log yet: run Calibrate camera or Check my setup first")
    cal = getattr(core, "calib", None)
    if cal is not None:
        cal.log.flush(2.0)                  # the last run's files may still be in the writer's queue
    return _zip_response([calib_log.log_dir(root, x) for x in names],
                         f"calibration-{names[0]}.zip" if len(names) == 1 else f"calibration-last{len(names)}.zip")


@app.get("/api/calibration/{name}/download")
def calibration_download(name: str):
    folder = calib_log.log_dir(_calib_root(), name)
    if folder is None:
        raise HTTPException(404, "no such calibration log")
    return _zip_response([folder], f"calibration-{name}.zip")


class FreshFiles(StaticFiles):
    """The console files change with every update: make the browser re-check them each time (no Ctrl+F5 needed)."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/", FreshFiles(directory=os.path.join(HERE, "web"), html=True), name="web")


def main():
    global core
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--dev", action="store_true", help="no shield, synthetic camera")
    ap.add_argument("--sim", action="store_true",
                    help="simulated car (car/simcar.py): motors, steering, head and camera of a car on a taped floor; "
                         "every button works. Settings go to car_config_sim.json unless --config is given")
    ap.add_argument("--track", default=None, help="with --sim: straight, s_curve, corner, zigzag90, zigzag120, holes, "
                                                  "loop (also Tuning > Simulator)")
    ap.add_argument("--camera", default="auto", choices=["auto", "picamera2", "opencv", "synthetic"])
    ap.add_argument("--https", action="store_true", help="serve over HTTPS (run scripts/gen_cert.sh first)")
    ap.add_argument("--config", default=None, help="settings file (default car_config.json, car_config_sim.json "
                                                   "with --sim)")
    ap.add_argument("--sessions", default=None, help="folder for the autopilot sessions (default pi/recordings/sessions)")
    args = ap.parse_args()

    config = args.config or os.path.join(HERE, "car_config_sim.json" if args.sim else "car_config.json")
    if args.sim:
        from car.simcar import make_sim_core
        core = make_sim_core(config, track=args.track)
        print(f"simulated car on track '{core.camera.sim.track.name}': open http://localhost:{args.port}")
    else:
        core = CarCore(config, NullHardware() if args.dev else Hardware(),
                       "synthetic" if args.dev else args.camera)
    if args.sessions:
        core.sessions.root = os.path.abspath(args.sessions)
    ssl = {}
    if args.https:
        ssl = {"ssl_keyfile": os.path.join(HERE, "certs", "key.pem"),
               "ssl_certfile": os.path.join(HERE, "certs", "cert.pem")}
    # The camera streams never end by themselves: without a time limit Ctrl+C (or systemd) would wait for every open
    # browser tab before the car is stopped and the settings saved.
    extra = {"timeout_graceful_shutdown": 3} if "timeout_graceful_shutdown" in inspect.signature(uvicorn.Config).parameters else {}
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", **ssl, **extra)


if __name__ == "__main__":
    main()
