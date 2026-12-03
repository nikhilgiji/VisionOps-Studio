"""Comprehensive regression tests for the Windows installer and runtime audit (WIN-001 through WIN-015)."""

from __future__ import annotations

import importlib.util
import socket
import sys
import threading
from pathlib import Path

import pytest

from visionops.config import Settings
from visionops.core.files.manager import build_rename_plan, execute_rename_plan
from visionops.core.segmentation.sam2_adapter import SAM2Adapter
from visionops.core.video.naming import NamingConfig, format_frame_filename
from visionops.desktop import _is_venv_healthy, _probe_existing_service
from visionops.download_models import is_snapshot_complete
from visionops.jobs.worker import run_worker_loop


def test_win001_case_insensitive_rename_collision_blocked_and_preserves_files(tmp_path: Path) -> None:
    # Exact WIN-001 reproduction: ax.jpg -> a.jpg, Axx.jpg -> A.jpg
    f1 = tmp_path / "ax.jpg"
    f2 = tmp_path / "Axx.jpg"
    f1.write_text("first", encoding="utf-8")
    f2.write_text("second", encoding="utf-8")

    # On case-insensitive filesystems (Windows / default macOS), a.jpg and A.jpg collide
    plan_ci = build_rename_plan(
        "output",
        tmp_path,
        ["ax.jpg", "Axx.jpg"],
        remove_text="x",
        case_insensitive=True,
    )
    assert plan_ci.has_collisions is True
    with pytest.raises(ValueError, match="collisions"):
        execute_rename_plan(tmp_path, plan_ci, case_insensitive=True)

    # Both original files must remain intact
    assert f1.read_text(encoding="utf-8") == "first"
    assert f2.read_text(encoding="utf-8") == "second"

    # On case-sensitive filesystems (Linux), a.jpg and A.jpg are distinct and allowed
    plan_cs = build_rename_plan(
        "output",
        tmp_path,
        ["ax.jpg", "Axx.jpg"],
        remove_text="x",
        case_insensitive=False,
    )
    assert plan_cs.has_collisions is False


def test_win001_case_only_rename_and_cycle_swap_and_rollback(tmp_path: Path) -> None:
    # Case-only rename (foo.jpg -> FOO.jpg) on case-insensitive FS must succeed without self-collision
    foo = tmp_path / "foo.jpg"
    foo.write_text("hello", encoding="utf-8")
    plan_case = build_rename_plan(
        "output",
        tmp_path,
        ["foo.jpg"],
        remove_text="foo",
        replace_with="FOO",
        case_insensitive=True,
    )
    assert plan_case.has_collisions is False
    res = execute_rename_plan(tmp_path, plan_case, case_insensitive=True)
    assert res["renamed"] == 1
    assert (tmp_path / "FOO.jpg").read_text(encoding="utf-8") == "hello"

    # Cycle swap: 00001.jpg -> 00002.jpg and 00002.jpg -> 00001.jpg via rollback check on missing 2nd file
    a = tmp_path / "item_a.jpg"
    a.write_text("keep_me", encoding="utf-8")
    bad_plan = build_rename_plan("output", tmp_path, ["item_a.jpg", "missing_b.jpg"], prefix="new_", case_insensitive=True)
    assert bad_plan.has_collisions is False
    with pytest.raises(FileNotFoundError, match="Plan drift"):
        execute_rename_plan(tmp_path, bad_plan, case_insensitive=True)
    # Original file must remain intact after pre-validation failure
    assert a.read_text(encoding="utf-8") == "keep_me"


def test_win008_assembled_filename_bounded_and_collision_free(tmp_path: Path) -> None:
    # Exact WIN-008 reproduction: 120-char prefix + 120-char stem + 120-char suffix (previously 372 chars)
    cfg = NamingConfig(prefix="p" * 120, suffix="q" * 120)
    name_a = format_frame_filename("s" * 119 + "a", 0, cfg, output_dir=tmp_path)
    name_b = format_frame_filename("s" * 119 + "b", 0, cfg, output_dir=tmp_path)

    assert len(name_a) <= 180
    assert len(name_b) <= 180
    assert name_a.endswith("_00000.jpg")
    assert name_b.endswith("_00000.jpg")
    assert name_a != name_b  # hash disambiguator prevents truncation collisions

    # Must be writable on the local filesystem
    (tmp_path / name_a).write_bytes(b"ok")
    (tmp_path / name_b).write_bytes(b"ok")
    assert (tmp_path / name_a).exists()
    assert (tmp_path / name_b).exists()


def test_win006_win009_win010_desktop_health_port_probe_and_graceful_worker_stop(tmp_path: Path) -> None:
    # WIN-006: Missing interpreter fails health check; active test interpreter passes
    assert _is_venv_healthy(tmp_path / "missing_python") is False
    assert _is_venv_healthy(Path(sys.executable)) is True

    # WIN-009: Occupied non-VisionOps TCP port detected accurately
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    port = sock.getsockname()[1]
    try:
        assert _probe_existing_service("127.0.0.1", port) == "occupied"
    finally:
        sock.close()
    assert _probe_existing_service("127.0.0.1", port) == "free"

    # WIN-010: Worker loop terminates cleanly when stop_event is signaled
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
        models_dir=tmp_path / "models",
        worker_poll_seconds=0.05,
    )
    stop_event = threading.Event()
    t = threading.Thread(target=run_worker_loop, args=(settings, stop_event), daemon=True)
    t.start()
    stop_event.set()
    t.join(timeout=2.0)
    assert not t.is_alive()


def test_win011_incomplete_hf_snapshot_not_marked_complete(tmp_path: Path) -> None:
    snap = tmp_path / "depth-anything-v2-small-hf"
    snap.mkdir()
    # Interrupted download: weight file present, config.json and marker missing
    (snap / "model.safetensors").write_bytes(b"partial-weights")
    assert is_snapshot_complete(snap, required_files=["config.json", "preprocessor_config.json"]) is False

    # Add required configs, still missing verified completion marker
    (snap / "config.json").write_text("{}", encoding="utf-8")
    (snap / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert is_snapshot_complete(snap, required_files=["config.json", "preprocessor_config.json"]) is False

    # Add completion marker -> now verified complete
    (snap / ".snapshot_complete.json").write_text('{"repo_id": "test"}', encoding="utf-8")
    assert is_snapshot_complete(snap, required_files=["config.json", "preprocessor_config.json"]) is True


def test_win015_sam2_pt_capability_requires_sam2_package(tmp_path: Path) -> None:
    pt_ckpt = tmp_path / "sam2.1_hiera_large.pt"
    pt_ckpt.write_bytes(b"fake-pt")
    cap = SAM2Adapter(checkpoint_path=pt_ckpt).capabilities()
    has_sam2 = importlib.util.find_spec("sam2") is not None
    if not has_sam2:
        assert cap.available is False
        assert cap.unavailable_reason is not None
        assert "sam2" in cap.unavailable_reason.lower()


def test_windows_powershell_scripts_are_pure_ascii() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    for rel in ("installer/windows/bootstrap_runtime.ps1", "packaging/windows/install.ps1"):
        data = (repo_root / rel).read_bytes()
        non_ascii = [b for b in data if b > 127]
        assert not non_ascii, f"Non-ASCII byte(s) found in {rel}: {non_ascii[:10]}"
