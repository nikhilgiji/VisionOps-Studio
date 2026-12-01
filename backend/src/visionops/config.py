"""Application configuration and approved root definitions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


@dataclass(frozen=True)
class RootConfig:
    alias: str
    path: Path
    read_only: bool
    description: str


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VISIONOPS_",
        env_file=".env",
        extra="ignore",
    )

    app_name: str = "VisionOps Studio"
    host: str = "127.0.0.1"
    port: int = 8080
    input_root: Path = Path("./data/input")
    output_root: Path = Path("./data/output")
    state_dir: Path = Path("./var/state")
    models_dir: Path = Path("./models")
    database_url: str | None = None
    worker_poll_seconds: float = 0.5
    lease_seconds: int = 30
    max_scan_entries: int = 2000
    max_upload_bytes: int = 500 * 1024 * 1024  # 500 MB default upload cap
    allow_local_absolute_paths: bool = False  # Opt-in for local desktop absolute output paths
    sam2_checkpoint: Path = Path("./models/sam2.1_hiera_large.pt")
    sam2_config: str = "configs/sam2.1/sam2.1_hiera_l.yaml"

    @property
    def db_path(self) -> Path:
        return self.state_dir.resolve() / "visionops.db"

    @property
    def effective_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        return f"sqlite:///{self.db_path}"

    def get_roots(self) -> dict[str, RootConfig]:
        return {
            "input": RootConfig(
                alias="input",
                path=self.input_root.resolve(),
                read_only=True,
                description="Approved read-only input media root",
            ),
            "output": RootConfig(
                alias="output",
                path=self.output_root.resolve(),
                read_only=False,
                description="Approved writable dataset output root",
            ),
        }

    def ensure_local_dirs(self) -> None:
        self.state_dir.resolve().mkdir(parents=True, exist_ok=True)
        self.input_root.resolve().mkdir(parents=True, exist_ok=True)
        self.output_root.resolve().mkdir(parents=True, exist_ok=True)
        self.models_dir.resolve().mkdir(parents=True, exist_ok=True)
