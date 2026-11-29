"""Durable local SQLite job store with transactional leases and restart reconciliation."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import DateTime, Integer, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class JobRow(Base):
    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    operation: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    idempotency_key: Mapped[str | None] = mapped_column(String(128), nullable=True, unique=True)
    config_json: Mapped[str] = mapped_column(Text, nullable=False)
    result_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    progress_current: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    progress_total: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    attempt: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    lease_owner: Mapped[str | None] = mapped_column(String(64), nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "operation": self.operation,
            "status": self.status,
            "config": json.loads(self.config_json),
            "result": json.loads(self.result_json) if self.result_json else None,
            "error_message": self.error_message,
            "progress_current": self.progress_current,
            "progress_total": self.progress_total,
            "attempt": self.attempt,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
        }


class PresetRow(Base):
    __tablename__ = "presets"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    name: Mapped[str] = mapped_column(String(100), nullable=False, unique=True)
    operation: Mapped[str] = mapped_column(String(64), nullable=False)
    schema_version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    config_json: Mapped[str] = mapped_column(Text, nullable=False)
    is_builtin: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "operation": self.operation,
            "schema_version": self.schema_version,
            "config": json.loads(self.config_json),
            "is_builtin": bool(self.is_builtin),
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


_BUILTIN_PRESETS: list[dict[str, Any]] = [
    {
        "name": "Quick Preview (Every 30th Frame)",
        "operation": "video.extract",
        "config": {"mode": "every_nth", "every_nth": 30, "image_format": "jpg"},
    },
    {
        "name": "Annotation Prep (2 FPS PNG)",
        "operation": "video.extract",
        "config": {"mode": "fps", "target_fps": 2.0, "image_format": "png"},
    },
    {
        "name": "Training Prep (640x640 Letterbox)",
        "operation": "image.transform",
        "config": {"resize_mode": "letterbox", "width": 640, "height": 640, "output_format": "jpg"},
    },
]


class JobStore:
    def __init__(self, db_path: Path | None = None, *, database_url: str | None = None) -> None:
        if database_url:
            url = database_url
        elif db_path is not None:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            url = f"sqlite:///{db_path}"
        else:
            raise ValueError("Either db_path or database_url must be provided")

        connect_args = {"check_same_thread": False} if url.startswith("sqlite:") else {}
        self.engine = create_engine(url, connect_args=connect_args, future=True)
        Base.metadata.create_all(self.engine)
        self._seed_builtin_presets()

    def _seed_builtin_presets(self) -> None:
        with Session(self.engine) as session:
            for item in _BUILTIN_PRESETS:
                exists = session.scalar(select(PresetRow).where(PresetRow.name == item["name"]))
                if not exists:
                    session.add(
                        PresetRow(
                            id=str(uuid.uuid4()),
                            name=item["name"],
                            operation=item["operation"],
                            schema_version=1,
                            config_json=json.dumps(item["config"], sort_keys=True),
                            is_builtin=1,
                        )
                    )
            session.commit()

    def list_presets(self, operation: str | None = None) -> list[dict[str, Any]]:
        with Session(self.engine) as session:
            stmt = select(PresetRow).order_by(PresetRow.is_builtin.desc(), PresetRow.name.asc())
            if operation:
                stmt = stmt.where(PresetRow.operation == operation)
            return [r.to_dict() for r in session.scalars(stmt).all()]

    def create_preset(self, name: str, operation: str, config: dict[str, Any]) -> dict[str, Any]:
        with Session(self.engine) as session:
            if session.scalar(select(PresetRow).where(PresetRow.name == name)):
                raise ValueError(f"Preset {name!r} already exists")
            row = PresetRow(
                id=str(uuid.uuid4()),
                name=name,
                operation=operation,
                schema_version=1,
                config_json=json.dumps(config, sort_keys=True),
                is_builtin=0,
            )
            session.add(row)
            session.commit()
            session.refresh(row)
            return row.to_dict()

    def delete_preset(self, preset_id: str) -> bool:
        with Session(self.engine) as session:
            row = session.get(PresetRow, preset_id)
            if not row:
                return False
            if row.is_builtin:
                raise ValueError("Built-in presets cannot be deleted")
            session.delete(row)
            session.commit()
            return True

    def create_job(
        self,
        operation: str,
        config: dict[str, Any],
        *,
        idempotency_key: str | None = None,
    ) -> tuple[dict[str, Any], bool]:
        config_str = json.dumps(config, sort_keys=True)
        with Session(self.engine) as session:
            if idempotency_key:
                existing = session.scalar(select(JobRow).where(JobRow.idempotency_key == idempotency_key))
                if existing:
                    if existing.config_json != config_str:
                        raise ValueError("Idempotency-Key reused with a different request payload")
                    return existing.to_dict(), False

            row = JobRow(
                id=str(uuid.uuid4()),
                operation=operation,
                status="queued",
                idempotency_key=idempotency_key,
                config_json=config_str,
                progress_current=0,
                progress_total=len(config.get("source_paths", [])),
            )
            session.add(row)
            session.commit()
            session.refresh(row)
            return row.to_dict(), True

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with Session(self.engine) as session:
            row = session.get(JobRow, job_id)
            return row.to_dict() if row else None

    def list_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        with Session(self.engine) as session:
            rows = session.scalars(
                select(JobRow).order_by(JobRow.created_at.desc()).limit(limit)
            ).all()
            return [r.to_dict() for r in rows]

    def request_cancel(self, job_id: str) -> dict[str, Any] | None:
        with Session(self.engine) as session:
            row = session.get(JobRow, job_id)
            if not row:
                return None
            if row.status == "queued":
                row.status = "cancelled"
                row.completed_at = _utcnow()
            elif row.status == "running":
                row.status = "cancel_requested"
            session.commit()
            session.refresh(row)
            return row.to_dict()

    def retry_job(self, job_id: str) -> dict[str, Any] | None:
        with Session(self.engine) as session:
            row = session.get(JobRow, job_id)
            if not row:
                return None
            if row.status not in {"failed", "cancelled", "interrupted"}:
                raise ValueError(f"Cannot retry job in status {row.status!r}")
            row.status = "queued"
            row.attempt += 1
            row.error_message = None
            row.lease_owner = None
            row.lease_expires_at = None
            row.completed_at = None
            session.commit()
            session.refresh(row)
            return row.to_dict()

    def reconcile_expired_leases(self) -> int:
        now = _utcnow()
        with Session(self.engine) as session:
            rows = session.scalars(
                select(JobRow).where(
                    JobRow.status.in_(["running", "cancel_requested"]),
                    JobRow.lease_expires_at < now,
                )
            ).all()
            for row in rows:
                row.status = "interrupted"
                row.error_message = "Worker lease expired before completion; safe to retry."
                row.lease_owner = None
                row.lease_expires_at = None
            session.commit()
            return len(rows)

    def claim_next_job(self, worker_id: str, lease_seconds: int = 30) -> dict[str, Any] | None:
        now = _utcnow()
        with Session(self.engine) as session:
            row = session.scalar(
                select(JobRow).where(JobRow.status == "queued").order_by(JobRow.created_at.asc()).limit(1)
            )
            if not row:
                return None
            row.status = "running"
            row.lease_owner = worker_id
            row.lease_expires_at = now + timedelta(seconds=lease_seconds)
            if row.started_at is None:
                row.started_at = now
            session.commit()
            session.refresh(row)
            return row.to_dict()

    def is_cancel_requested(self, job_id: str) -> bool:
        with Session(self.engine) as session:
            row = session.get(JobRow, job_id)
            return bool(row and row.status in {"cancel_requested", "cancelled"})

    def update_progress(self, job_id: str, current: int, total: int, lease_seconds: int = 30) -> None:
        with Session(self.engine) as session:
            row = session.get(JobRow, job_id)
            if row:
                row.progress_current = current
                row.progress_total = total
                row.lease_expires_at = _utcnow() + timedelta(seconds=lease_seconds)
                session.commit()

    def mark_completed(self, job_id: str, result: dict[str, Any]) -> None:
        with Session(self.engine) as session:
            row = session.get(JobRow, job_id)
            if row:
                row.status = "completed"
                row.result_json = json.dumps(result)
                row.completed_at = _utcnow()
                row.lease_owner = None
                row.lease_expires_at = None
                session.commit()

    def mark_cancelled(self, job_id: str) -> None:
        with Session(self.engine) as session:
            row = session.get(JobRow, job_id)
            if row:
                row.status = "cancelled"
                row.completed_at = _utcnow()
                row.lease_owner = None
                row.lease_expires_at = None
                session.commit()

    def mark_failed(self, job_id: str, error_message: str) -> None:
        with Session(self.engine) as session:
            row = session.get(JobRow, job_id)
            if row:
                row.status = "failed"
                row.error_message = error_message[:1000]
                row.completed_at = _utcnow()
                row.lease_owner = None
                row.lease_expires_at = None
                session.commit()
