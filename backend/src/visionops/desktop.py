"""Standalone desktop/executable launcher for VisionOps Studio (PyInstaller-ready).

Fixes WIN-002, WIN-003, WIN-006, WIN-007, WIN-009, WIN-010:
- Validates & repairs partial .venv environments before delegating.
- Single Uvicorn server lifecycle shared by native window and browser fallback.
- Real /api/v1/health/live readiness handshake & single-instance / occupied-port handling.
- Coordinated graceful shutdown of API server and durable background worker on exit.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any

import uvicorn

from visionops.api.app import create_app
from visionops.config import Settings
from visionops.download_models import main as download_models_main
from visionops.jobs.worker import run_worker_loop


def _show_desktop_error(title: str, message: str) -> None:
    """Show a visible error dialog on Windows (when running windowless) and log to stderr."""
    logging.getLogger("visionops.desktop").error("%s: %s", title, message)
    if os.name == "nt":
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(0, message, title, 0x10)
        except Exception:  # noqa: BLE001
            pass


def _read_install_state(base_dir: Path) -> dict[str, Any]:
    state_path = base_dir / "var" / "state" / "install_state.json"
    if not state_path.exists():
        return {}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def _is_venv_healthy(venv_py: Path) -> bool:
    """Verify the delegated .venv interpreter exists and can import core VisionOps modules."""
    if not venv_py.exists() or not venv_py.is_file():
        return False
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    try:
        res = subprocess.run(
            [str(venv_py), "-c", "import visionops, fastapi, uvicorn, pydantic, sqlalchemy, PIL"],
            capture_output=True,
            text=True,
            timeout=20,
            creationflags=creationflags,
        )
        return res.returncode == 0
    except Exception:  # noqa: BLE001
        return False


def _probe_existing_service(host: str, port: int) -> str:
    """Return 'visionops' if VisionOps is already healthy on host:port, 'occupied' if another service owns it, else 'free'."""
    probe_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
    is_in_use = False
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind((probe_host, port))
    except OSError:
        is_in_use = True

    if not is_in_use:
        try:
            with socket.create_connection((probe_host, port), timeout=0.4):
                is_in_use = True
        except OSError:
            return "free"

    try:
        with urllib.request.urlopen(f"http://{probe_host}:{port}/api/v1/health/live", timeout=1.5) as resp:
            if resp.status == 200:
                body = json.loads(resp.read().decode("utf-8"))
                if body.get("status") == "ok" and "version" in body:
                    return "visionops"
    except Exception:  # noqa: BLE001
        pass
    return "occupied"


def _wait_for_server_ready(url: str, server_thread: threading.Thread, *, timeout: float = 20.0) -> bool:
    """Poll /api/v1/health/live until ready, failing early if the server thread crashes."""
    deadline = time.monotonic() + timeout
    health_url = f"{url.rstrip('/')}/api/v1/health/live"
    while time.monotonic() < deadline:
        if not server_thread.is_alive():
            return False
        try:
            with urllib.request.urlopen(health_url, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:  # noqa: BLE001
            time.sleep(0.2)
    return False


def _ensure_default_models_background(models_dir: Path, stop_event: threading.Event) -> None:
    """Download default foundation models into ./models/ on first launch if missing and AI is enabled."""
    if os.environ.get("VISIONOPS_SKIP_DEFAULT_MODEL_DOWNLOAD", "").lower() in {"1", "true", "yes"}:
        return
    if stop_event.is_set():
        return
    try:
        logging.getLogger("visionops.desktop").info("Checking/downloading default models in %s ...", models_dir)
        download_models_main(["--models-dir", str(models_dir), "--only", "all"])
    except Exception as exc:  # noqa: BLE001
        logging.getLogger("visionops.desktop").warning("Default model bootstrap skipped/failed: %s", exc)


def _resolve_stable_app_base_dir() -> Path:
    """Return a consistent, writable base directory regardless of launch working directory."""
    env_home = os.environ.get("VISIONOPS_APP_HOME")
    if env_home:
        base = Path(env_home).expanduser().resolve()
        base.mkdir(parents=True, exist_ok=True)
        return base

    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        try:
            probe = exe_dir / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return exe_dir
        except OSError:
            pass
    elif os.environ.get("VISIONOPS_DELEGATED_VENV") == "1":
        cwd = Path.cwd().resolve()
        if (cwd / ".venv").exists() or (cwd / "bootstrap_runtime.ps1").exists():
            try:
                probe = cwd / ".write_probe"
                probe.write_text("ok", encoding="utf-8")
                probe.unlink(missing_ok=True)
                return cwd
            except OSError:
                pass

    cwd = Path.cwd().resolve()
    if (cwd / "pyproject.toml").exists() and (cwd / "backend").exists():
        return cwd
    if os.name == "nt":
        local_app = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        base = local_app / "VisionOpsStudio"
    else:
        base = Path.home() / ".visionops_studio"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _delegate_to_installed_venv() -> None:
    """If launched from the PyInstaller wrapper inside an installed folder, verify/repair .venv and delegate (WIN-006)."""
    if not (getattr(sys, "frozen", False) and os.environ.get("VISIONOPS_DELEGATED_VENV") != "1"):
        return

    exe_dir = Path(sys.executable).resolve().parent
    venv_py = exe_dir / ".venv" / ("Scripts" if os.name == "nt" else "bin") / ("python.exe" if os.name == "nt" else "python")
    venv_pyw = exe_dir / ".venv" / "Scripts" / "pythonw.exe"
    bootstrap_ps1 = exe_dir / "bootstrap_runtime.ps1"

    # Only enter installed-venv repair/delegation mode if bootstrap_runtime.ps1 or .venv exists alongside exe
    if not (bootstrap_ps1.exists() or venv_py.exists()):
        return

    if not _is_venv_healthy(venv_py):
        if os.name == "nt" and bootstrap_ps1.exists():
            saved_state = _read_install_state(exe_dir)
            cmd = [
                "powershell.exe",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(bootstrap_ps1),
                "-InstallDir",
                str(exe_dir),
            ]
            # Respect previously saved AI / GPU choices during repair (WIN-003, WIN-004)
            if saved_state.get("install_ai", True):
                cmd.append("-InstallAi")
                if saved_state.get("gpu_requested", False):
                    cmd.append("-EnableGpu")
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            rc = subprocess.call(cmd, cwd=str(exe_dir), creationflags=creationflags)
            if rc != 0 or not _is_venv_healthy(venv_py):
                log_path = exe_dir / "var" / "state" / "bootstrap_install.log"
                _show_desktop_error(
                    "VisionOps Studio Repair Failed",
                    f"VisionOps Studio could not repair its Python runtime (exit code {rc}).\n\n"
                    f"Please check your internet connection and review:\n{log_path}",
                )
                raise SystemExit(1)
        else:
            _show_desktop_error(
                "VisionOps Studio Runtime Incomplete",
                f"The installed Python environment at {venv_py} is incomplete or damaged. Please re-run VisionOpsStudio-Setup.exe.",
            )
            raise SystemExit(1)

    target_py = venv_pyw if (os.name == "nt" and venv_pyw.exists()) else venv_py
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


def main() -> None:
    _delegate_to_installed_venv()

    base_dir = _resolve_stable_app_base_dir()
    os.environ.setdefault("VISIONOPS_ALLOW_LOCAL_ABSOLUTE_PATHS", "true")
    os.environ.setdefault("VISIONOPS_INPUT_ROOT", str(base_dir / "data" / "input"))
    os.environ.setdefault("VISIONOPS_OUTPUT_ROOT", str(base_dir / "data" / "output"))
    os.environ.setdefault("VISIONOPS_STATE_DIR", str(base_dir / "var" / "state"))
    os.environ.setdefault("VISIONOPS_MODELS_DIR", str(base_dir / "models"))
    settings = Settings()
    settings.ensure_local_dirs()
    log_file = settings.state_dir.resolve() / "visionops_diagnostics.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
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
    logger = logging.getLogger("visionops.desktop")
    logger.info("Diagnostic log file active: %s", log_file)

    url = f"http://{settings.host}:{settings.port}"

    # Single-instance & occupied-port check (WIN-009)
    port_state = _probe_existing_service(settings.host, settings.port)
    if port_state == "visionops":
        logger.info("VisionOps Studio is already running at %s; opening existing session.", url)
        webbrowser.open(url)
        return
    if port_state == "occupied":
        _show_desktop_error(
            "VisionOps Studio Port In Use",
            f"Port {settings.port} on {settings.host} is already in use by another application.\n"
            f"Close that application or set VISIONOPS_PORT to a different port.",
        )
        raise SystemExit(1)

    # Auto-bootstrap ffmpeg & ffprobe if not already on system PATH
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        try:
            import static_ffmpeg  # type: ignore[import-not-found]

            logger.info("FFmpeg/ffprobe not found on PATH; ensuring via static-ffmpeg...")
            static_ffmpeg.add_paths()
            logger.info("FFmpeg/ffprobe ready on PATH.")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Automatic FFmpeg bootstrap failed: %s", exc)

    app = create_app(settings)
    stop_event = threading.Event()

    # Single Uvicorn Server lifecycle shared across native window & browser fallback (WIN-007)
    uv_config = uvicorn.Config(app, host=settings.host, port=settings.port, log_config=None)
    server = uvicorn.Server(uv_config)
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
    server_thread = threading.Thread(target=server.run, daemon=True, name="visionops-api")
    server_thread.start()

    if not _wait_for_server_ready(url, server_thread, timeout=20.0):
        _show_desktop_error(
            "VisionOps Studio Failed to Start",
            f"The local API server failed to start on {url}.\nSee diagnostic log: {log_file}",
        )
        raise SystemExit(1)

    # Start durable worker ONLY after API server is verified ready (WIN-009, WIN-010)
    worker_thread = threading.Thread(
        target=run_worker_loop,
        args=(settings, stop_event),
        daemon=False,
        name="visionops-worker",
    )
    worker_thread.start()

    # Background model bootstrap only if AI was enabled and models are not yet marked ready (WIN-002, WIN-003)
    models_dir = settings.models_dir.resolve()
    models_dir.mkdir(parents=True, exist_ok=True)
    install_state = _read_install_state(base_dir)
    ai_enabled = install_state.get("install_ai", True)
    models_ready = install_state.get("models_status") == "ready" or (settings.state_dir.resolve() / ".bootstrap_complete").exists()
    if ai_enabled and not models_ready:
        threading.Thread(
            target=_ensure_default_models_background,
            args=(models_dir, stop_event),
            daemon=True,
            name="visionops-model-bootstrap",
        ).start()

    use_browser_only = os.environ.get("VISIONOPS_OPEN_IN_BROWSER", "").lower() in {"1", "true", "yes"}
    opened_native = False
    if not use_browser_only:
        try:
            import webview  # type: ignore[import-not-found]

            webview.create_window("VisionOps Studio", url, width=1400, height=900, min_size=(1024, 680))
            webview.start()
            opened_native = True
        except Exception as exc:  # noqa: BLE001
            logger.info("Native window unavailable (%s); falling back to browser on same server.", exc)

    if not opened_native:
        webbrowser.open(url)
        try:
            while server_thread.is_alive() and not stop_event.is_set():
                server_thread.join(timeout=0.5)
        except KeyboardInterrupt:
            pass

    # Coordinated graceful shutdown (WIN-010)
    logger.info("Shutting down VisionOps Studio cleanly...")
    stop_event.set()
    server.should_exit = True
    worker_thread.join(timeout=5.0)
    server_thread.join(timeout=5.0)


if __name__ == "__main__":
    main()
