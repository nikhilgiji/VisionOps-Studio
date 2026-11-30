"""SQL Metadata Sink & External SQL Connector (VO-047).

Writes per-frame metadata, QC findings, and inference predictions to either a
portable output .sqlite file or any SQLAlchemy-supported external SQL database.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import DateTime, Float, Integer, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class MetadataBase(DeclarativeBase):
    pass


class FrameMetadataRow(MetadataBase):
    __tablename__ = "frame_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_name: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    source_path: Mapped[str] = mapped_column(String(512), nullable=False)
    output_filename: Mapped[str] = mapped_column(String(256), nullable=False)
    sequence_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    size_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    format: Mapped[str | None] = mapped_column(String(16), nullable=True)
    extra_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class QCFindingRow(MetadataBase):
    __tablename__ = "qc_findings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_name: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    relative_path: Mapped[str] = mapped_column(String(512), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    sharpness: Mapped[float | None] = mapped_column(Float, nullable=True)
    reasons_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class InferencePredictionRow(MetadataBase):
    __tablename__ = "inference_predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_name: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    image_path: Mapped[str] = mapped_column(String(512), nullable=False)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    label: Mapped[str] = mapped_column(String(128), nullable=False)
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    geometry_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class SQLMetadataSink:
    def __init__(self, *, sqlite_path: Path | None = None, connection_url: str | None = None) -> None:
        if connection_url:
            url = connection_url
        elif sqlite_path is not None:
            sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            url = f"sqlite:///{sqlite_path}"
        else:
            raise ValueError("Either sqlite_path or connection_url must be provided")

        self.url = url
        self.engine = create_engine(url, future=True)
        MetadataBase.metadata.create_all(self.engine)

    def write_frame_records(self, run_name: str, records: list[dict[str, Any]]) -> int:
        with Session(self.engine) as session:
            for r in records:
                session.add(
                    FrameMetadataRow(
                        run_name=run_name,
                        source_path=str(r.get("source_relative_path", "")),
                        output_filename=str(r.get("output_filename", "")),
                        sequence_index=r.get("sequence_index", r.get("index")),
                        size_bytes=r.get("size_bytes"),
                        format=r.get("format"),
                        extra_json=json.dumps(r),
                    )
                )
            session.commit()
        return len(records)

    def write_qc_findings(self, run_name: str, findings: list[dict[str, Any]]) -> int:
        with Session(self.engine) as session:
            for f in findings:
                session.add(
                    QCFindingRow(
                        run_name=run_name,
                        relative_path=str(f.get("relative_path", "")),
                        status=str(f.get("status", "unknown")),
                        sharpness=f.get("sharpness"),
                        reasons_json=json.dumps(f.get("reasons", [])),
                    )
                )
            session.commit()
        return len(findings)

    def write_predictions(self, run_name: str, model_version: str, predictions: list[dict[str, Any]]) -> int:
        with Session(self.engine) as session:
            for p in predictions:
                session.add(
                    InferencePredictionRow(
                        run_name=run_name,
                        image_path=str(p.get("image_path", "")),
                        model_version=model_version,
                        label=str(p.get("label", "Object")),
                        score=p.get("score"),
                        geometry_json=json.dumps(p.get("geometry")),
                    )
                )
            session.commit()
        return len(predictions)

    def count_rows(self) -> dict[str, int]:
        with Session(self.engine) as session:
            return {
                "frame_records": len(session.scalars(select(FrameMetadataRow.id)).all()),
                "qc_findings": len(session.scalars(select(QCFindingRow.id)).all()),
                "inference_predictions": len(session.scalars(select(InferencePredictionRow.id)).all()),
            }
