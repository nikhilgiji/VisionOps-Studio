"""Standalone desktop/executable launcher for VisionOps Studio (PyInstaller-ready).

Starts the durable background worker thread, launches FastAPI + built React UI on
127.0.0.1:8080, and opens the user's default web browser automatically.
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

from visionops.api.app import create_app
from visionops.config import Settings
from visionops.download_models import main as download_models_main
from visionops.jobs.worker import run_worker_loop


def _open_browser_later(url: str, delay: float = 1.5) -> None:
    time.sleep(delay)
    webbrowser.open(url)


def _ensure_default_models_background(models_dir: Path) -> None:
    """Download default foundation models into ./models/ on first launch if missing."""
    if os.environ.get("VISIONOPS_SKIP_DEFAULT_MODEL_DOWNLOAD", "").lower() in {"1", "true", "yes"}:
        return
    try:
        logging.getLogger("visionops.desktop").info("Checking/downloading default models in %s ...", models_dir)
        download_models_main(["--models-dir", str(models_dir), "--only", "all"])
    except Exception as exc:  # noqa: BLE001
        logging.getLogger("visionops.desktop").warning("Default model bootstrap skipped/failed: %s", exc)


def main() -> None:
    # If launched from PyInstaller wrapper next to an installed .venv (Windows Inno Setup),
    # delegate to the full AI-enabled .venv Python so PyTorch/SAM2/Ultralytics/ONNX are available.
    if getattr(sys, "frozen", False) and os.environ.get("VISIONOPS_DELEGATED_VENV") != "1":
        exe_dir = Path(sys.executable).resolve().parent
        venv_pyw = exe_dir / ".venv" / "Scripts" / "pythonw.exe"
        venv_py = exe_dir / ".venv" / ("Scripts" if os.name == "nt" else "bin") / ("python.exe" if os.name == "nt" else "python")
        bootstrap_ps1 = exe_dir / "bootstrap_runtime.ps1"
        if not venv_py.exists() and os.name == "nt" and bootstrap_ps1.exists():
            import subprocess

            subprocess.call(
                ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(bootstrap_ps1), "-InstallDir", str(exe_dir)],
                cwd=str(exe_dir),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        target_py = venv_pyw if (os.name == "nt" and venv_pyw.exists()) else venv_py
        if target_py.exists():
            import subprocess

            env = os.environ.copy()
            env["VISIONOPS_DELEGATED_VENV"] = "1"
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            raise SystemExit(
                subprocess.call(
                    [str(target_py), "-m", "visionops.desktop"],
                    cwd=str(exe_dir),
                    env=env,
                    creationflags=creationflags,
                )
            )

    # Single-user desktop executable allows full local output paths (e.g. C:\Users\...\out) as well as relative paths
    os.environ.setdefault("VISIONOPS_ALLOW_LOCAL_ABSOLUTE_PATHS", "true")
    settings = Settings()
    settings.ensure_local_dirs()
    log_file = settings.state_dir.resolve() / "visionops_diagnostics.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    # Under Windows pythonw.exe / --noconsole, sys.stdout and sys.stderr are None,
    # which causes uvicorn's default formatter (.isatty()) and StreamHandler to crash.
    if sys.stdout is None:
        sys.stdout = open(log_file, "a", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(log_file, "a", encoding="utf-8")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )
    logging.getLogger("visionops.desktop").info("Diagnostic log file active: %s", log_file)

    # Auto-bootstrap ffmpeg & ffprobe on first launch if not already on system PATH
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        try:
            import static_ffmpeg  # type: ignore[import-not-found]

            logging.getLogger("visionops.desktop").info("FFmpeg/ffprobe not found on PATH; auto-downloading via static-ffmpeg...")
            static_ffmpeg.add_paths()
            logging.getLogger("visionops.desktop").info("FFmpeg/ffprobe ready on PATH.")
        except Exception as exc:  # noqa: BLE001
            logging.getLogger("visionops.desktop").warning("Automatic FFmpeg bootstrap failed: %s", exc)

    models_dir = Path("./models").resolve()
    models_dir.mkdir(parents=True, exist_ok=True)
    bootstrap_marker = settings.state_dir.resolve() / ".bootstrap_complete"
    if not bootstrap_marker.exists():
        threading.Thread(
            target=_ensure_default_models_background,
            args=(models_dir,),
            daemon=True,
            name="visionops-model-bootstrap",
        ).start()

    worker_thread = threading.Thread(
        target=run_worker_loop,
        args=(settings,),
        daemon=True,
        name="visionops-worker",
    )
    worker_thread.start()

    url = f"http://{settings.host}:{settings.port}"
    app = create_app(settings)

    # Launch in a native desktop window (Edge WebView2 / Cocoa WebKit) if pywebview is available;
    # otherwise fall back cleanly to the user's default browser.
    use_browser_only = os.environ.get("VISIONOPS_OPEN_IN_BROWSER", "").lower() in {"1", "true", "yes"}
    if not use_browser_only:
        try:
            import webview  # type: ignore[import-not-found]

            server_thread = threading.Thread(
                target=uvicorn.run,
                args=(app,),
                kwargs={"host": settings.host, "port": settings.port, "log_config": None},
                daemon=True,
                name="visionops-api",
            )
            server_thread.start()
            time.sleep(1.2)
            webview.create_window("VisionOps Studio", url, width=1400, height=900, min_size=(1024, 680))
            webview.start()
            return
        except Exception as exc:  # noqa: BLE001
            logging.getLogger("visionops.desktop").info("Native window unavailable (%s); opening browser.", exc)

    threading.Thread(target=_open_browser_later, args=(url,), daemon=True).start()
    uvicorn.run(app, host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
