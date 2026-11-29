"""FastAPI application for VisionOps Studio R0."""

from __future__ import annotations

import shutil
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from visionops import __version__
from visionops.config import Settings
from visionops.core.conversion.onnx_export import get_conversion_capabilities
from visionops.core.datasets.builder import build_dataset_split
from visionops.core.datasets.qc import run_dataset_qc
from visionops.core.files.manager import build_rename_plan, execute_rename_plan
from visionops.core.pipelines.runner import run_sequential_pipeline
from visionops.core.segmentation.adapters import (
    PolygonPrediction,
    export_label_studio_predictions,
    get_model_registry,
)
from visionops.core.video.naming import NamingConfig, format_frame_filename, sanitize_filename_component
from visionops.core.video.extract import probe_video
from visionops.jobs.store import JobStore
from visionops.storage.roots import ALLOWED_VIDEO_EXTENSIONS, PathSafetyError, SafeRootManager


class NamingPayload(BaseModel):
    prefix: str = ""
    suffix: str = ""
    zero_pad: int = Field(default=5, ge=1, le=10)
    start_index: int = Field(default=0, ge=0)
    include_source_stem: bool = True
    image_format: Literal["jpg", "png", "webp"] = "jpg"


class ProbeRequest(BaseModel):
    root_alias: str = "input"
    relative_path: str


class NamePreviewRequest(BaseModel):
    source_stem: str = "sample_clip"
    count: int = Field(default=5, ge=1, le=20)
    naming: NamingPayload = Field(default_factory=NamingPayload)


class RenamePlanRequest(BaseModel):
    root_alias: str = "output"
    relative_paths: list[str] = Field(min_length=1, max_length=500)
    prefix: str = ""
    suffix: str = ""
    remove_text: str = ""
    replace_with: str = ""
    sequential: bool = False
    zero_pad: int = Field(default=5, ge=1, le=10)
    start_index: int = Field(default=0, ge=0)


class DatasetSplitRequest(BaseModel):
    input_root_alias: str = "output"
    output_root_alias: str = "output"
    output_relative_dir: str = Field(min_length=1, max_length=120)
    relative_paths: list[str] = Field(min_length=1, max_length=5000)
    train_ratio: float = Field(default=0.7, ge=0.0, le=1.0)
    val_ratio: float = Field(default=0.2, ge=0.0, le=1.0)
    test_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    seed: int = 42
    group_by_source: bool = True


class DatasetQCRequest(BaseModel):
    input_root_alias: str = "output"
    relative_paths: list[str] = Field(min_length=1, max_length=2000)
    blur_threshold: float = Field(default=15.0, ge=0.0)
    save_report_dir: str | None = None


class PipelineStagePayload(BaseModel):
    operation: Literal["video.extract", "image.transform", "dataset.qc", "dataset.split"]
    params: dict = Field(default_factory=dict)


class PipelineRunRequest(BaseModel):
    name: str = Field(default="visionops_pipeline", min_length=1, max_length=80)
    input_root_alias: str = "input"
    source_video_path: str
    output_root_alias: str = "output"
    output_relative_dir: str = Field(min_length=1, max_length=120)
    stages: list[PipelineStagePayload] = Field(min_length=1, max_length=10)


class PresetCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    operation: Literal["video.extract", "image.transform", "dataset.split", "dataset.qc"]
    config: dict = Field(default_factory=dict)


class JobCreateRequest(BaseModel):
    operation: Literal["video.extract", "image.transform"] = "video.extract"
    input_root_alias: str = "input"
    output_root_alias: str = "output"
    output_relative_dir: str = Field(min_length=1, max_length=120)
    source_paths: list[str] = Field(min_length=1, max_length=500)
    # Video extraction fields
    mode: Literal["every_nth", "fps"] = "every_nth"
    every_nth: int = Field(default=10, ge=1, le=10000)
    target_fps: float = Field(default=2.0, gt=0.0, le=120.0)
    offset: int = Field(default=0, ge=0)
    naming: NamingPayload = Field(default_factory=NamingPayload)
    # Image transform fields
    resize_mode: Literal["none", "exact", "fit", "letterbox"] = "none"
    width: int | None = Field(default=None, ge=1, le=16384)
    height: int | None = Field(default=None, ge=1, le=16384)
    rotate_deg: Literal[0, 90, 180, 270] = 0
    flip_horizontal: bool = False
    flip_vertical: bool = False
    color_mode: Literal["keep", "rgb", "grayscale"] = "keep"
    output_format: Literal["jpg", "png", "webp"] = "jpg"
    quality: int = Field(default=90, ge=1, le=100)


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings()
    cfg.ensure_local_dirs()
    roots = SafeRootManager(cfg.get_roots())
    store = JobStore(database_url=cfg.effective_database_url)

    app = FastAPI(title=cfg.app_name, version=__version__)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/v1/health/live")
    def health_live() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/api/v1/health/ready")
    def health_ready() -> dict:
        ffmpeg_ok = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
        roots_ok = all(r.path.exists() for r in roots.list_roots())
        ready = ffmpeg_ok and roots_ok
        return {
            "ready": ready,
            "ffmpeg_available": ffmpeg_ok,
            "roots_mounted": roots_ok,
            "db_path_exists": cfg.db_path.exists(),
        }

    @app.get("/api/v1/devices")
    def list_devices() -> dict:
        return {
            "gpu_available": False,
            "mode": "cpu_only",
            "devices": [],
            "note": "No CUDA GPU detected on this host. CPU data-engineering workflows are active; GPU segmentation and TensorRT conversion are unavailable.",
        }

    @app.get("/api/v1/models")
    def list_models() -> dict:
        return {"models": get_model_registry()}

    @app.get("/api/v1/conversion/capabilities")
    def conversion_capabilities() -> dict:
        return {"capabilities": get_conversion_capabilities()}

    @app.post("/api/v1/exports/label-studio")
    def export_label_studio_sample(payload: dict) -> dict:
        tasks = payload.get("tasks") or []
        model_version = str(payload.get("model_version") or "visionops-v1")
        parsed_tasks = []
        for t in tasks:
            preds = [
                PolygonPrediction(
                    label=p["label"],
                    points_xy=[(float(pt[0]), float(pt[1])) for pt in p["points_xy"]],
                    score=p.get("score"),
                )
                for p in t.get("predictions", [])
            ]
            parsed_tasks.append(
                {
                    "image_url": t["image_url"],
                    "original_width": t["original_width"],
                    "original_height": t["original_height"],
                    "predictions": preds,
                }
            )
        return {
            "count": len(parsed_tasks),
            "label_studio_json": export_label_studio_predictions(parsed_tasks, model_version=model_version),
        }

    @app.get("/api/v1/presets")
    def list_presets(operation: str | None = Query(default=None)) -> dict:
        return {"items": store.list_presets(operation=operation)}

    @app.post("/api/v1/presets", status_code=201)
    def create_preset(req: PresetCreateRequest) -> dict:
        try:
            preset = store.create_preset(req.name, req.operation, req.config)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"preset": preset}

    @app.delete("/api/v1/presets/{preset_id}")
    def delete_preset(preset_id: str) -> dict:
        try:
            deleted = store.delete_preset(preset_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail="Preset not found")
        return {"deleted": True, "id": preset_id}

    @app.post("/api/v1/files/rename/preview")
    def preview_rename(req: RenamePlanRequest) -> dict:
        try:
            root_dir = roots.resolve(req.root_alias, "", require_writable=True)
            for rel in req.relative_paths:
                roots.resolve(req.root_alias, rel, require_writable=True)
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        plan = build_rename_plan(
            req.root_alias,
            root_dir,
            req.relative_paths,
            prefix=req.prefix,
            suffix=req.suffix,
            remove_text=req.remove_text,
            replace_with=req.replace_with,
            sequential=req.sequential,
            zero_pad=req.zero_pad,
            start_index=req.start_index,
        )
        return asdict(plan)

    @app.post("/api/v1/files/rename/execute")
    def run_rename(req: RenamePlanRequest) -> dict:
        try:
            root_dir = roots.resolve(req.root_alias, "", require_writable=True)
            for rel in req.relative_paths:
                roots.resolve(req.root_alias, rel, require_writable=True)
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        plan = build_rename_plan(
            req.root_alias,
            root_dir,
            req.relative_paths,
            prefix=req.prefix,
            suffix=req.suffix,
            remove_text=req.remove_text,
            replace_with=req.replace_with,
            sequential=req.sequential,
            zero_pad=req.zero_pad,
            start_index=req.start_index,
        )
        if plan.has_collisions:
            raise HTTPException(status_code=409, detail="Rename plan contains filename collisions")
        try:
            return execute_rename_plan(root_dir, plan)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/v1/datasets/split")
    def dataset_split(req: DatasetSplitRequest) -> dict:
        try:
            out_dir = roots.resolve(req.output_root_alias, req.output_relative_dir, require_writable=True)
            for rel in req.relative_paths:
                roots.resolve(req.input_root_alias, rel, require_writable=False)
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            return build_dataset_split(
                req.relative_paths,
                out_dir,
                train_ratio=req.train_ratio,
                val_ratio=req.val_ratio,
                test_ratio=req.test_ratio,
                seed=req.seed,
                group_by_source=req.group_by_source,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/v1/datasets/qc")
    def dataset_qc(req: DatasetQCRequest) -> dict:
        try:
            resolved = [
                (roots.resolve(req.input_root_alias, rel, require_writable=False), rel)
                for rel in req.relative_paths
            ]
            out_dir = (
                roots.resolve("output", req.save_report_dir, require_writable=True)
                if req.save_report_dir
                else None
            )
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return run_dataset_qc(resolved, output_dir=out_dir, blur_threshold=req.blur_threshold)

    @app.post("/api/v1/pipelines/run")
    def run_pipeline(req: PipelineRunRequest) -> dict:
        try:
            return run_sequential_pipeline(
                roots,
                name=req.name,
                input_root_alias=req.input_root_alias,
                source_video_path=req.source_video_path,
                output_root_alias=req.output_root_alias,
                output_relative_dir=req.output_relative_dir,
                stages=[s.model_dump() for s in req.stages],
            )
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/v1/roots")
    def list_roots() -> dict:
        return {
            "roots": [
                {
                    "alias": r.alias,
                    "read_only": r.read_only,
                    "description": r.description,
                    "exists": r.path.exists(),
                }
                for r in roots.list_roots()
            ]
        }

    @app.get("/api/v1/sources")
    def list_sources(
        root_alias: str = Query(default="input"),
        relative_dir: str = Query(default=""),
        recursive: bool = Query(default=True),
        limit: int = Query(default=200, ge=1, le=1000),
    ) -> dict:
        try:
            entries = roots.scan_videos(root_alias, relative_dir, recursive=recursive, limit=limit)
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"root_alias": root_alias, "count": len(entries), "items": [asdict(e) for e in entries]}

    @app.post("/api/v1/videos/uploads", status_code=201)
    async def upload_video(
        request: Request,
        filename: str = Query(..., min_length=1),
    ) -> dict:
        raw_name = Path(filename).name
        ext = Path(raw_name).suffix.lower()
        if ext not in ALLOWED_VIDEO_EXTENSIONS:
            raise HTTPException(status_code=400, detail=f"Unsupported video extension: {ext}")
        safe_stem = sanitize_filename_component(Path(raw_name).stem, fallback="uploaded_video")
        upload_dir = cfg.input_root.resolve() / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest = upload_dir / f"{safe_stem}{ext}"
        tmp_dest = upload_dir / f".upload_{safe_stem}_{id(request)}{ext}"

        total_bytes = 0
        try:
            with tmp_dest.open("wb") as fh:
                async for chunk in request.stream():
                    if not chunk:
                        continue
                    total_bytes += len(chunk)
                    if total_bytes > cfg.max_upload_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"Upload exceeds limit of {cfg.max_upload_bytes} bytes",
                        )
                    fh.write(chunk)
            if total_bytes == 0:
                raise HTTPException(status_code=400, detail="Empty upload body")
            tmp_dest.replace(dest)
        except Exception:
            tmp_dest.unlink(missing_ok=True)
            raise

        rel = dest.relative_to(cfg.input_root.resolve()).as_posix()
        return {"root_alias": "input", "relative_path": rel, "size_bytes": total_bytes}

    @app.get("/api/v1/images")
    def list_images(
        root_alias: str = Query(default="output"),
        relative_dir: str = Query(default=""),
        recursive: bool = Query(default=True),
        limit: int = Query(default=200, ge=1, le=1000),
    ) -> dict:
        try:
            entries = roots.scan_images(root_alias, relative_dir, recursive=recursive, limit=limit)
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"root_alias": root_alias, "count": len(entries), "items": [asdict(e) for e in entries]}

    @app.get("/api/v1/media/preview")
    def media_preview(
        root_alias: str = Query(default="output"),
        relative_path: str = Query(...),
    ) -> FileResponse:
        try:
            target = roots.resolve(root_alias, relative_path, require_writable=False)
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="Media file not found")
        return FileResponse(target)

    @app.post("/api/v1/videos/probe")
    def video_probe(req: ProbeRequest) -> dict:
        try:
            path = roots.resolve(req.root_alias, req.relative_path, require_writable=False)
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not path.exists() or not path.is_file():
            raise HTTPException(status_code=404, detail="Source file not found")
        try:
            meta = probe_video(path)
        except RuntimeError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"root_alias": req.root_alias, "relative_path": req.relative_path, "metadata": asdict(meta)}

    @app.post("/api/v1/preview/names")
    def preview_names(req: NamePreviewRequest) -> dict:
        naming_cfg = NamingConfig(**req.naming.model_dump())
        samples = [format_frame_filename(req.source_stem, i, naming_cfg) for i in range(req.count)]
        return {"samples": samples}

    @app.post("/api/v1/jobs", status_code=202)
    def submit_job(
        req: JobCreateRequest,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> dict:
        try:
            roots.resolve(req.output_root_alias, req.output_relative_dir, require_writable=True)
            for rel_src in req.source_paths:
                p = roots.resolve(req.input_root_alias, rel_src, require_writable=False)
                if not p.exists() or not p.is_file():
                    raise HTTPException(status_code=404, detail=f"Source not found: {rel_src}")
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            job, created = store.create_job(
                req.operation,
                req.model_dump(),
                idempotency_key=idempotency_key,
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"created": created, "job": job}

    @app.get("/api/v1/jobs")
    def get_jobs(limit: int = Query(default=50, ge=1, le=200)) -> dict:
        return {"items": store.list_jobs(limit=limit)}

    @app.get("/api/v1/jobs/{job_id}")
    def get_job(job_id: str) -> dict:
        job = store.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return {"job": job}

    @app.post("/api/v1/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict:
        job = store.request_cancel(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return {"job": job}

    @app.post("/api/v1/jobs/{job_id}/retry")
    def retry_job(job_id: str) -> dict:
        try:
            job = store.retry_job(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return {"job": job}

    def _resolve_job_output_dir(job_id: str) -> Path:
        job = store.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        cfg_map = job.get("config") or {}
        out_alias = cfg_map.get("output_root_alias", "output")
        out_rel = cfg_map.get("output_relative_dir", "")
        try:
            return roots.resolve(out_alias, out_rel, require_writable=False)
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/v1/jobs/{job_id}/artifacts")
    def list_job_artifacts(job_id: str, limit: int = Query(default=60, ge=1, le=500)) -> dict:
        out_dir = _resolve_job_output_dir(job_id)
        if not out_dir.exists() or not out_dir.is_dir():
            return {"job_id": job_id, "images": [], "manifests": []}

        images: list[str] = []
        manifests: list[str] = []
        for path in sorted(out_dir.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            rel = path.relative_to(out_dir).as_posix()
            if path.name in {"manifest.json", "manifest.csv", "COMPLETE.json"}:
                manifests.append(rel)
            elif path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and len(images) < limit:
                images.append(rel)
        return {"job_id": job_id, "images": images, "manifests": manifests}

    @app.get("/api/v1/jobs/{job_id}/files/{file_path:path}")
    def get_job_file(job_id: str, file_path: str) -> FileResponse:
        out_dir = _resolve_job_output_dir(job_id).resolve()
        if "\x00" in file_path or ".." in Path(file_path).parts or file_path.startswith(("/", "\\")):
            raise HTTPException(status_code=400, detail="Invalid artifact file path")
        target = (out_dir / file_path).resolve()
        try:
            target.relative_to(out_dir)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Artifact path escapes job output directory") from exc
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="Artifact file not found")
        return FileResponse(target)

    # Serve built React frontend if present (supports both source checkout and PyInstaller bundle)
    meipass = getattr(sys, "_MEIPASS", None)
    frontend_dist = (
        Path(meipass) / "frontend" / "dist"
        if meipass
        else Path(__file__).resolve().parents[4] / "frontend" / "dist"
    )
    if frontend_dist.exists():
        app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="ui")

    return app
