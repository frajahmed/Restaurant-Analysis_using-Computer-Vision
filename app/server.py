"""Step 3.4 – the full dashboard. Start with: python main.py"""
from __future__ import annotations

import os
import socket
import sys
from contextlib import asynccontextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse, Response, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from rcv.config import Config, ConfigError  # noqa: E402
from rcv.streaming import MJPEG_MEDIA_TYPE  # noqa: E402

from .db import Database  # noqa: E402
from .engine import Engine  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"
# All interfaces, so phones on the same Wi-Fi and Docker port mapping can reach the dashboard.
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8000"))


def create_app(engine: Engine, db: Database) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        engine.start()
        yield
        engine.stop()

    app = FastAPI(title="Restaurant Analytics", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def dashboard_page():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/settings", include_in_schema=False)
    def settings_page():
        return FileResponse(STATIC_DIR / "settings.html")

    @app.get("/video")
    def video():
        return StreamingResponse(engine.annotated_frames.mjpeg_stream(), media_type=MJPEG_MEDIA_TYPE)

    @app.get("/api/snapshot")
    def snapshot():
        jpeg = engine.clean_frames.get()
        if jpeg is None:
            raise HTTPException(503, "Noch kein Bild verfügbar")
        return Response(jpeg, media_type="image/jpeg")

    @app.get("/api/stats")
    def stats():
        return {**engine.stats, "today": db.today_summary()}

    @app.get("/api/visits")
    def visits(limit: int = 50):
        return db.recent_visits(limit)

    @app.get("/api/history")
    def history():
        return db.hourly()

    @app.delete("/api/history")
    def clear_history():
        db.clear()
        return {"ok": True}

    @app.get("/api/config")
    def get_config():
        return Config.load().to_dict()

    @app.post("/api/config")
    def set_config(changes: dict):
        config = Config.load()
        try:
            config.update(changes)
        except (ConfigError, TypeError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc
        config.save()
        engine.restart()
        return {"ok": True}

    return app


def local_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))     # UDP connect sends nothing; it only selects the LAN interface
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


# Module level, so `uvicorn app.server:app` works too.
database = Database()
app = create_app(Engine(database), database)


def port_in_use(port: int) -> bool:
    # Binding alone is not enough on Windows: a server on 127.0.0.1 and one on 0.0.0.0 can share a port,
    # and the browser would silently show the other program. So also check whether something answers.
    for family, address in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        try:
            with socket.socket(family, socket.SOCK_STREAM) as probe:
                probe.settimeout(0.3)
                if probe.connect_ex((address, port)) == 0:
                    return True
        except OSError:
            pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind((HOST, port))
    except OSError:
        return True
    return False


def free_port(start: int, attempts: int = 20) -> int:
    for port in range(start, start + attempts):
        if not port_in_use(port):
            return port
    raise RuntimeError(f"Kein freier Port zwischen {start} und {start + attempts - 1} gefunden.")


def main() -> None:
    import uvicorn

    port = free_port(PORT)
    if port != PORT:
        print(f"\n  Port {PORT} ist schon belegt (anderes Programm) - nehme Port {port}.")
    print(f"\n  Dashboard:  http://localhost:{port}\n  Im WLAN:    http://{local_ip()}:{port}\n")
    if os.environ.get("OPEN_BROWSER") == "1":
        import threading
        import webbrowser
        threading.Timer(4.0, webbrowser.open, args=(f"http://localhost:{port}",)).start()
    uvicorn.run(app, host=HOST, port=port, log_level="warning")


if __name__ == "__main__":
    main()
