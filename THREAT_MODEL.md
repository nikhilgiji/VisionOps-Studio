# Threat Model (`THREAT_MODEL.md`)

**Scope:** VisionOps Studio `v1.0.0` (React UI, FastAPI REST API, Python SDK, Durable SQLite/PostgreSQL Job Store, Background Worker, Local/NAS/S3 Storage, FFmpeg/Pillow Media Processing).

## 1. Trust Boundaries
1. **Browser / SDK Client ↔ FastAPI API (`127.0.0.1:8080`):** Untrusted user input (paths, filenames, job configs, uploaded video bytes).
2. **FastAPI API ↔ Durable Job Store (SQLite / PostgreSQL):** Validated, typed Pydantic payloads persisted with parameterized SQLAlchemy queries.
3. **Background Worker ↔ Storage Roots (`input` RO, `output` RW):** Strictly confined to allowlisted root aliases via `SafeRootManager`.
4. **Background Worker ↔ Subprocesses (`ffmpeg`, `ffprobe`):** Argument-array execution with no shell interpolation.

## 2. STRIDE Threats & Mitigations

| Threat | Vector | Mitigation in `v1.0.0` | Residual Risk |
|---|---|---|---|
| **Spoofing / Access Control** | Unauthenticated remote access | Binds to `127.0.0.1` by default; `SECURITY.md` mandates reverse-proxy auth + TLS for network exposure. | Native RBAC/SSO planned for `V3.0`. |
| **Tampering (Path Traversal)** | `../`, absolute paths, symlinks in API params or filenames | `SafeRootManager.resolve()` canonicalizes paths, rejects `..`/drive/UNC/control chars, and skips symlinks. | OS-level file permissions must still be enforced by host. |
| **Tampering (Command Injection)** | Malicious filenames passed to `ffmpeg`/`ffprobe` | Subprocesses use Python list argument arrays (`shell=False`) and sanitized filenames. | None known in argument passing. |
| **Information Disclosure** | Error traces or secrets in logs/responses | Structured HTTP errors; `.gitignore` excludes `.env`, `var/`, `data/`. | Users must avoid putting secrets in preset names or custom configs. |
| **Denial of Service (DoS)** | Oversized video uploads or huge directory scans | Streaming chunked upload enforces `VISIONOPS_MAX_UPLOAD_BYTES` (`413` + temp cleanup); directory scans bounded by `limit`. | Shared servers should add reverse-proxy rate limiting. |
| **Elevation of Privilege (RCE)** | Loading untrusted PyTorch pickle checkpoints | No arbitrary pickle/Python upload endpoints; `SAM2Adapter` and ONNX export require local trusted code/weights. | Optional plugins (`V3.0`) will require explicit code review. |
