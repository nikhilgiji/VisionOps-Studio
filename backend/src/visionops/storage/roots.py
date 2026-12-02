"""Safe root-aliased path resolution and bounded directory scanning."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from visionops.config import RootConfig

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg", ".ts"}
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
_DRIVE_OR_UNC_RE = re.compile(r"^[a-zA-Z]:|^\\\\|^//")


class PathSafetyError(ValueError):
    """Raised when a path violates root-aliasing or traversal rules."""


@dataclass(frozen=True)
class MediaEntry:
    root_alias: str
    relative_path: str
    name: str
    size_bytes: int
    mtime: float
    extension: str


class SafeRootManager:
    def __init__(self, roots: dict[str, RootConfig], *, allow_local_absolute_paths: bool = False) -> None:
        self._roots = roots
        self._allow_local_absolute_paths = allow_local_absolute_paths

    def list_roots(self) -> list[RootConfig]:
        return list(self._roots.values())

    def get_root(self, alias: str) -> RootConfig:
        if alias not in self._roots:
            raise PathSafetyError(f"Unknown root alias: {alias!r}")
        return self._roots[alias]

    def resolve(self, alias: str, relative_path: str = "", *, require_writable: bool = False) -> Path:
        root = self.get_root(alias)
        if require_writable and root.read_only:
            raise PathSafetyError(f"Root alias {alias!r} is read-only")

        if "\x00" in relative_path or any(ord(c) < 32 for c in relative_path):
            raise PathSafetyError("Control characters are not allowed in paths")

        cleaned = relative_path.strip().strip('"').strip("'")
        if _DRIVE_OR_UNC_RE.match(cleaned) or cleaned.startswith(("/", "\\", "~")):
            if self._allow_local_absolute_paths:
                abs_path = Path(cleaned).expanduser()
                if ".." in abs_path.parts:
                    raise PathSafetyError("Parent directory traversal ('..') is not allowed")
                return abs_path.resolve()
            raise PathSafetyError("Absolute, drive, or UNC paths are not allowed")

        parts = Path(cleaned).parts if cleaned else ()
        if any(part == ".." for part in parts):
            raise PathSafetyError("Parent directory traversal ('..') is not allowed")

        root_real = root.path.resolve()
        candidate = (root_real / cleaned).resolve()
        try:
            candidate.relative_to(root_real)
        except ValueError as exc:
            raise PathSafetyError("Resolved path escapes approved root") from exc

        return candidate

    def scan_videos(
        self,
        alias: str,
        relative_dir: str = "",
        *,
        recursive: bool = True,
        limit: int = 500,
    ) -> list[MediaEntry]:
        return self._scan_by_ext(alias, relative_dir, ALLOWED_VIDEO_EXTENSIONS, recursive=recursive, limit=limit)

    def scan_images(
        self,
        alias: str,
        relative_dir: str = "",
        *,
        recursive: bool = True,
        limit: int = 500,
    ) -> list[MediaEntry]:
        return self._scan_by_ext(alias, relative_dir, ALLOWED_IMAGE_EXTENSIONS, recursive=recursive, limit=limit)

    def _scan_by_ext(
        self,
        alias: str,
        relative_dir: str,
        allowed_extensions: set[str],
        *,
        recursive: bool = True,
        limit: int = 500,
    ) -> list[MediaEntry]:
        root = self.get_root(alias)
        root_real = root.path.resolve()
        start_dir = self.resolve(alias, relative_dir)
        if not start_dir.exists():
            return []
        if start_dir.is_file():
            ext = start_dir.suffix.lower()
            if ext not in allowed_extensions:
                return []
            resolved = start_dir.resolve()
            rel_str = resolved.relative_to(root_real).as_posix() if resolved.is_relative_to(root_real) else str(resolved)
            st = resolved.stat()
            return [
                MediaEntry(
                    root_alias=alias,
                    relative_path=rel_str,
                    name=resolved.name,
                    size_bytes=st.st_size,
                    mtime=st.st_mtime,
                    extension=ext,
                )
            ]
        if not start_dir.is_dir():
            return []

        entries: list[MediaEntry] = []
        queue: list[Path] = [start_dir]

        while queue and len(entries) < limit:
            current = queue.pop(0)
            try:
                with os.scandir(current) as it:
                    for entry in sorted(it, key=lambda e: e.name.lower()):
                        if len(entries) >= limit:
                            break
                        if entry.is_symlink() or entry.name.startswith("."):
                            continue
                        entry_path = Path(entry.path)
                        try:
                            resolved = entry_path.resolve()
                            if resolved.is_relative_to(root_real):
                                rel_str = resolved.relative_to(root_real).as_posix()
                            elif self._allow_local_absolute_paths:
                                rel_str = str(resolved)
                            else:
                                continue
                        except (OSError, ValueError):
                            continue

                        if entry.is_dir(follow_symlinks=False):
                            if recursive:
                                queue.append(resolved)
                        elif entry.is_file(follow_symlinks=False):
                            ext = entry_path.suffix.lower()
                            if ext in allowed_extensions:
                                st = entry.stat(follow_symlinks=False)
                                entries.append(
                                    MediaEntry(
                                        root_alias=alias,
                                        relative_path=rel_str,
                                        name=entry.name,
                                        size_bytes=st.st_size,
                                        mtime=st.st_mtime,
                                        extension=ext,
                                    )
                                )
            except PermissionError:
                continue

        return entries
