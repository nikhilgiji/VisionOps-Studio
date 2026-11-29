# Known Limitations (`KNOWN_LIMITATIONS.md`)

1. **No Built-In Multi-User Authentication (Yet):** `v1.0.0` binds to `127.0.0.1:8080` for single-user workstation or trusted-network use. Place behind an authenticated HTTPS reverse proxy before exposing on a shared network.
2. **No Model Training:** VisionOps Studio does not train or fine-tune models.
3. **GPU & TensorRT Qualification:** `v1.0.0` automated tests are verified on CPU (macOS Apple Silicon). CUDA GPU execution (`SAM2Adapter`, TensorRT engine builds) requires optional `[gpu]` dependencies and target NVIDIA hardware.
4. **Docker & Multi-OS Executables:** `compose.yaml` and `.github/workflows/release.yml` are provided; verify on your target Docker/OS environment before production use.
5. **Fast R0 Hash Policy:** Video extraction manifests record file size and metadata without per-frame SHA-256 hashing for speed; full SHA-256 duplicate detection is provided in Dataset QC.
