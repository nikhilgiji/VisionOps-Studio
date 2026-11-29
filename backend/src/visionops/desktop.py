"""Standalone desktop/executable launcher for VisionOps Studio (PyInstaller-ready).

Starts the durable background worker thread, launches FastAPI + built React UI on
127.0.0.1:8080, and opens the user's default web browser automatically.
"""

from __future__ import annotations

import logging
import threading
import time
import webbrowser

import uvicorn

from visionops.api.app import create_app
from visionops.config import Settings
from visionops.jobs.worker import run_worker_loop


def _open_browser_later(url: str, delay: float = 1.5) -> None:
    time.sleep(delay)
    webbrowser.open(url)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = Settings()
    settings.ensure_local_dirs()

    worker_thread = threading.Thread(
        target=run_worker_loop,
        args=(settings,),
        daemon=True,
        name="visionops-worker",
    )
    worker_thread.start()

    url = f"http://{settings.host}:{settings.port}"
    threading.Thread(target=_open_browser_later, args=(url,), daemon=True).start()

    app = create_app(settings)
    uvicorn.run(app, host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
