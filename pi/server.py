"""Web server for the Smart Car console.

    python server.py                 # on the Pi
    python server.py --dev           # on a PC: fake hardware + synthetic camera (UI work only)
    python server.py --https         # needed by some browsers for gamepad support
"""
import argparse
import asyncio
import json
import os
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from car.core import VIEWS, CarCore
from car.hardware import Hardware, NullHardware

HERE = os.path.dirname(os.path.abspath(__file__))
core: CarCore = None
STATE_HZ = 20


@asynccontextmanager
async def lifespan(app):
    core.start()
    yield
    core.shutdown()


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


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    cid = core.client_connected()
    await sock.send_text(json.dumps(core.hello(cid)))
    sent_cfg = core.cfg.version

    async def sender():
        nonlocal sent_cfg
        while True:
            await sock.send_text(json.dumps(core.snapshot()))
            if core.cfg.version != sent_cfg:
                sent_cfg = core.cfg.version
                await sock.send_text(json.dumps({"t": "cfg", "cfg": core.cfg.as_dict()}))
            await asyncio.sleep(1.0 / STATE_HZ)

    task = asyncio.create_task(sender())
    try:
        while True:
            try:
                msg = json.loads(await sock.receive_text())
            except ValueError:
                continue
            if isinstance(msg, dict):
                core.handle(msg, cid)
    except WebSocketDisconnect:
        pass
    finally:
        task.cancel()
        core.client_disconnected(cid)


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
    ap.add_argument("--camera", default="auto", choices=["auto", "picamera2", "opencv", "synthetic"])
    ap.add_argument("--https", action="store_true", help="serve over HTTPS (run scripts/gen_cert.sh first)")
    ap.add_argument("--config", default=os.path.join(HERE, "car_config.json"))
    args = ap.parse_args()

    core = CarCore(args.config, NullHardware() if args.dev else Hardware(),
                   "synthetic" if args.dev else args.camera)
    ssl = {}
    if args.https:
        ssl = {"ssl_keyfile": os.path.join(HERE, "certs", "key.pem"),
               "ssl_certfile": os.path.join(HERE, "certs", "cert.pem")}
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", **ssl)


if __name__ == "__main__":
    main()
