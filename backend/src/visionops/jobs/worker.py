"""Durable background worker executing queued VisionOps jobs."""

from __future__ import annotations

import logging
import socket
import threading
import time
from dataclasses import asdict
from pathlib import Path

from visionops.config import Settings
from visionops.core.image.transform import ImageTransformConfig, transform_image_batch
from visionops.core.video.extract import ExtractionConfig, extract_frames
from visionops.core.video.naming import NamingConfig, sanitize_filename_component
from visionops.jobs.store import JobStore
from visionops.storage.roots import SafeRootManager

logger = logging.getLogger("visionops.worker")


def process_one_job(settings: Settings, store: JobStore, worker_id: str) -> bool:
    store.reconcile_expired_leases()
    job = store.claim_next_job(worker_id=worker_id, lease_seconds=settings.lease_seconds)
    if not job:
        return False

    job_id = job["id"]
    cfg = job["config"]
    roots = SafeRootManager(
        settings.get_roots(),
        allow_local_absolute_paths=settings.allow_local_absolute_paths,
    )

    try:
        op = job["operation"]
        if op == "image.transform":
            input_alias = cfg.get("input_root_alias", "output")
            output_alias = cfg.get("output_root_alias", "output")
            output_subdir = (cfg.get("output_absolute_dir") if settings.allow_local_absolute_paths else None) or cfg.get("output_relative_dir", f"img_run_{job_id[:8]}")
            source_paths: list[str] = cfg["source_paths"]
            base_output_dir = roots.resolve(output_alias, output_subdir, require_writable=True)

            resolved_sources = [
                (roots.resolve(input_alias, rel_src, require_writable=False), rel_src)
                for rel_src in source_paths
            ]
            t_cfg = ImageTransformConfig(
                resize_mode=cfg.get("resize_mode", "none"),
                width=cfg.get("width"),
                height=cfg.get("height"),
                rotate_deg=int(cfg.get("rotate_deg", 0)),
                flip_horizontal=bool(cfg.get("flip_horizontal", False)),
                flip_vertical=bool(cfg.get("flip_vertical", False)),
                color_mode=cfg.get("color_mode", "keep"),
                output_format=cfg.get("output_format", "jpg"),
                quality=int(cfg.get("quality", 90)),
            )
            res = transform_image_batch(
                sources=resolved_sources,
                output_dir=base_output_dir,
                config=t_cfg,
                is_cancelled=lambda: store.is_cancel_requested(job_id),
                on_progress=lambda cur, tot: store.update_progress(job_id, cur, tot, lease_seconds=settings.lease_seconds),
            )
            store.mark_completed(
                job_id,
                {
                    "total_images_processed": res["total_images_processed"],
                    "elapsed_seconds": res["elapsed_seconds"],
                    "output_root_alias": output_alias,
                    "output_relative_dir": output_subdir,
                },
            )
            return True

        if op != "video.extract":
            raise ValueError(f"Unsupported operation: {op!r}")

        input_alias = cfg.get("input_root_alias", "input")
        output_alias = cfg.get("output_root_alias", "output")
        output_subdir = (cfg.get("output_absolute_dir") if settings.allow_local_absolute_paths else None) or cfg.get("output_relative_dir", f"run_{job_id[:8]}")
        source_paths: list[str] = cfg["source_paths"]

        base_output_dir = roots.resolve(output_alias, output_subdir, require_writable=True)
        naming_raw = cfg.get("naming", {})
        extract_cfg = ExtractionConfig(
            mode=cfg.get("mode", "every_nth"),
            every_nth=int(cfg.get("every_nth", 10)),
            target_fps=float(cfg.get("target_fps", 2.0)),
            offset=int(cfg.get("offset", 0)),
            naming=NamingConfig(
                prefix=naming_raw.get("prefix", ""),
                suffix=naming_raw.get("suffix", ""),
                zero_pad=int(naming_raw.get("zero_pad", 5)),
                start_index=int(naming_raw.get("start_index", 0)),
                include_source_stem=bool(naming_raw.get("include_source_stem", True)),
                image_format=naming_raw.get("image_format", "jpg"),
            ),
        )

        results = []
        total_frames = 0
        t0 = time.perf_counter()

        for idx, rel_src in enumerate(source_paths):
            if store.is_cancel_requested(job_id):
                store.mark_cancelled(job_id)
                return True

            src_path = roots.resolve(input_alias, rel_src, require_writable=False)
            target_dir = (
                base_output_dir / sanitize_filename_component(src_path.stem)
                if len(source_paths) > 1
                else base_output_dir
            )
            res = extract_frames(
                source_path=src_path,
                source_relative_path=rel_src,
                output_dir=target_dir,
                config=extract_cfg,
                is_cancelled=lambda: store.is_cancel_requested(job_id),
            )
            results.append(asdict(res))
            total_frames += res.frames_extracted
            store.update_progress(job_id, idx + 1, len(source_paths), lease_seconds=settings.lease_seconds)

        store.mark_completed(
            job_id,
            {
                "total_videos": len(source_paths),
                "total_frames_extracted": total_frames,
                "elapsed_seconds": round(time.perf_counter() - t0, 4),
                "output_root_alias": output_alias,
                "output_relative_dir": output_subdir,
                "items": results,
            },
        )
    except InterruptedError:
        store.mark_cancelled(job_id)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Job %s failed", job_id)
        store.mark_failed(job_id, str(exc))

    return True


def run_worker_loop(settings: Settings, stop_event: threading.Event | None = None) -> None:
    settings.ensure_local_dirs()
    store = JobStore(settings.db_path)
    worker_id = f"{socket.gethostname()}-{int(time.time())}"
    logger.info("VisionOps worker %s started (db=%s)", worker_id, settings.db_path)

    while stop_event is None or not stop_event.is_set():
        did_work = process_one_job(settings, store, worker_id)
        if not did_work:
            if stop_event is not None:
                stop_event.wait(settings.worker_poll_seconds)
            else:
                time.sleep(settings.worker_poll_seconds)
    logger.info("VisionOps worker %s stopped cleanly", worker_id)
