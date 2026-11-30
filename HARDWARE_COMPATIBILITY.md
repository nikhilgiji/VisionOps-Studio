# Hardware & OS Compatibility (`HARDWARE_COMPATIBILITY.md`)

| Environment | Status in `v1.0.0` | Notes |
|---|---|---|
| **macOS Apple Silicon (M-Series, 24 GB+ Unified Memory)** | **Verified (CPU) / Supported (MPS/MLX)** | 29/29 pytest passing; React build verified; FFmpeg 8.x verified. SAM 2 / SAM 3 / DINOv3+SAM 2 can run via PyTorch `mps` or MLX ports (keep 1 model loaded at a time on 24 GB unified memory). |
| **Linux x86-64 (CPU / Docker)** | **CI-Ready** | Automated via `.github/workflows/ci.yml` and `compose.yaml` |
| **Windows 10/11 (Source / PyInstaller)** | **CI-Ready** | Automated executable build via `.github/workflows/release.yml` |
| **NVIDIA Ada / Blackwell (CUDA / TensorRT)** | **Unverified** | Requires Linux/WSL2 CUDA host with NVIDIA Container Toolkit |
| **macOS CUDA / TensorRT** | **Not Supported** | NVIDIA CUDA/TensorRT are unavailable on macOS |
