"""Generate deterministic synthetic test video fixtures into ./data/input."""

from __future__ import annotations

import subprocess
from pathlib import Path


def generate_synthetic_clip(output_path: Path, duration_sec: int = 10, fps: int = 30) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-v", "error",
        "-f", "lavfi",
        "-i", f"testsrc2=size=640x360:rate={fps}:duration={duration_sec}",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)
    return output_path


if __name__ == "__main__":
    target = Path("data/input/sample_10s_30fps.mp4")
    generate_synthetic_clip(target)
    print(f"Generated synthetic fixture: {target.resolve()}")
