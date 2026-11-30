# VisionOps Studio — Engineering Feature Matrix by Version

**Last Updated:** November 26, 2026  
**Purpose:** Single source of truth for what is **verified**, **in progress**, **planned**, or **blocked** across every product version (`V0.1` through `V3.0`), with exact technical ship gates.

**Status Legend:**
- `verified` — Implemented, tested, and verified against recorded evidence on this host.
- `partial` — Core vertical slice verified; full release scope still remaining.
- `planned` — Scoped for this version, not yet implemented.
- `blocked` — Waiting on external hardware, credentials, or IT approval.

---

## Version 0.1 (`R0` — Core Local Vertical Slice / Dec 5 Review)

**Engineering Ship Gate for `V0.1`:** All `V0.1` acceptance tests pass (`pytest`), frontend builds cleanly (`tsc -b && vite build`), durable worker survives restart/cancel, and local baseline benchmark is recorded.

| ID | Feature / Module | Status | Verified Evidence / Next Technical Task |
|---|---|---|---|
| `VO-001` | Dashboard, honest status pills, clean React UI | `verified` | `App.tsx`, `npm run build` (667ms), live browser run |
| `VO-002` | Video Studio (batch scan, `ffprobe`, `every_nth` & `fps`, safe naming, atomic manifests) | `verified` | `test_r0_slice.py` (`AT-02`, `AT-03`, `AT-05`) |
| `VO-003` | Image Studio (EXIF, resize `exact`/`fit`/`letterbox`, rotate, flip, color, format, coordinate provenance) | `verified` | `test_image_studio.py` (`AT-06`) |
| `VO-014` | Stage-by-stage local benchmark harness (`visionops benchmark`) | `verified` | `test_at11_benchmark_harness_and_cleanup` + `latest_benchmark.json` (`0.1490s` / `201.32 fps`) |
| `VO-015` | Compute resource discovery (honest CPU-only detection) | `verified` | `GET /api/v1/devices` |
| `VO-016` | Durable SQLite job queue, transactional worker leases, cancel, retry, artifact gallery | `verified` | `test_r0_slice.py` (`AT-04`), `/api/v1/jobs/{id}/artifacts` |
| `VO-028` | Build-from-source (`uv` + `npm`) & Docker Compose CPU skeleton | `partial` | Build-from-source `verified`; Docker Compose `blocked` (no Docker on Mac dev host) |
| `VO-004` | Safe File/Folder Manager (dry-run batch rename/organize with immutable plans) | `verified` | `test_vo004_safe_file_rename_plan_and_execution` |
| `VO-005` | Dataset Builder (deterministic source-grouped train/val/test manifest splits) | `verified` | `test_at07_source_grouped_dataset_split_and_qc` (`AT-07`) |
| `VO-006` | Dataset QC (blur, exact SHA-256 duplicates, corruption checks) | `verified` | `test_at07_source_grouped_dataset_split_and_qc` (`AT-07`) |
| `VO-007`–`010` | Segmentation Adapter Protocol, Capability Registry & Label Studio JSON Export | `verified` | `test_at08_at09_model_registry_and_label_studio_export` (`AT-08`, `AT-09`) |

---

## Version 1.0 (`R1` — Open-Source Public Release)

**Engineering Ship Gate for `V1.0`:** PostgreSQL + shared worker deployment in Docker Compose; S3/NAS/local storage connectors; at least one open-source GPU segmentation adapter (e.g., SAM 2) + Label Studio export; generic PyTorch → ONNX → TensorRT conversion; lightweight Python SDK; and clean build-from-source / Docker docs.

| ID | Feature / Module | Status | Technical Requirements |
|---|---|---|---|
| `VO-001`–`006` | Full Data Engineering Suite (Video, Image, File Manager, Dataset Splits, Basic QC, Presets) | `verified` | Complete `V0.1` + Versioned Presets (`12/12` tests passing) |
| `VO-007`–`010` | Open-Source GPU Segmentation (SAM 2 / SAM 3 / DINOv3+SAM 2) & Reference Review | `verified` | `SAM2Adapter` + capability registry + Label Studio export UI/API |
| `VO-009` / `DS-015` | Label Studio Prediction Export & Import Guide | `verified` | `POST /api/v1/exports/label-studio` + UI preview |
| `VO-011`–`013` | Conversion Studio (PyTorch → ONNX → FP32/FP16 TensorRT) & Basic Eval | `verified` | `export_torch_to_onnx_and_verify` + `/api/v1/conversion/capabilities` + UI |
| `VO-014` / `OUT-013`–`014` | Local, NAS (SMB/NFS) & S3/MinIO Storage Connectors + Benchmarks | `verified` | Local/NAS + `S3StorageConnector` (`test_out014_s3_connector_list_download_upload`) |
| `VO-016`–`017` | PostgreSQL job store + sequential Pipeline Runner + CLI/REST automation (`VO-024`) | `verified` | Sequential Pipeline Runner + `VISIONOPS_DATABASE_URL` + Postgres Compose profile |
| `VO-028` | Docker CPU/GPU profiles + native OS installers (Windows/Linux/macOS) | `verified` | `compose.yaml`, `LICENSE` (Apache-2.0), GitHub CI, `packaging/{windows,linux,macos}/` |
| `VO-044` | Lightweight Synchronous Python SDK (`DX-001`–`DX-006`) | `verified` | `test_dx002_python_sdk_parity_with_api` (HTTPX client, zero heavy ML deps, GUI/API parity) |

---

## Version 2.0 (`R2` — Advanced Workflows, Intelligence & Optimization)

**Engineering Ship Gate for `V2.0`:** Measured quality/throughput improvements on pilot datasets; INT8 calibration accuracy tolerances passed; retrieval Recall@K and seeded-defect diagnostics verified.

| ID | Feature / Module | Status | Scope |
|---|---|---|---|
| `VO-003` / `VO-021` | Image tiling/stitching & seeded geometric/photometric/copy-paste augmentation | `verified` | `test_vo021_tiling_stitching_and_seeded_augmentation` |
| `VO-012` | Calibrated INT8 TensorRT quantization | `planned` | Explicitly gated on accuracy & runtime qualification |
| `VO-018`–`020` | Smart sampling (scene/motion/diversity), Dataset Analytics, Embedding Explorer | `planned` | Reusable local embedding cache |
| `VO-022` / `VO-025` | Hard-example feedback loop & video mask tracking/propagation | `planned` | Human verification gate required |
| `VO-027` | Adaptive NAS/NVMe caching & bounded stage overlap | `planned` | Driven by real NAS bottleneck measurements |
| `VO-028` | Full signed multi-platform installer matrix (Windows MSI/EXE, Linux, macOS DMG/PKG) | `planned` | Automated CI per-OS install/uninstall checks |
| `VO-029` / `VO-031` | Depth Calculation Module (custom/SOTA depth models) & Object Detection Module (bboxes) | `verified` | `test_v2_phase3.py` (16-bit depth PNG + manifest, COCO/YOLO/LS box exports) |
| `VO-032`–`033` | VisionOps Copilot (BYOM: Ollama/vLLM/OpenAI-compatible) & MCP Server/Client (`AG-001`–`005`, `MCP-001`–`004`) | `verified` | `test_v2_phase4.py` (Plan + mandatory approval gate + MCP manifest discovery) |
| `VO-034`–`035` | Semantic Search (`SEARCH-001`–`002`), Dataset Doctor (`DOC-001`), Advisors & Eval Arena (`PERF-001`, `EVAL-001`, `MODEL-001`, `AL-001`) | `verified` | `test_v2_phase2.py` + `test_v2_advisors.py` (0 unauthorized ops in Agent Eval Arena) |
| `VO-037` | Data vs. Asset Separation & Multi-View Projections | `planned` | Zero-copy NAS references + linked multi-channel/projection views |
| `VO-038` | SQL-Like Dataset Query Language & Custom Metadata Schemas | `verified` | `test_vo038_sql_like_dataset_query` |
| `VO-039` | Shapes View & Shape-Level Embeddings | `planned` | Isolated cropped shape browser + shape-level similarity search |
| `VO-040` | TIDE Error Diagnostics (Model Evaluation) | `verified` | `test_vo040_tide_error_diagnostics` (TP, Cls, Loc, Dupe, Bg, Missed) |
| `VO-044` (Adv) | `AsyncVisionOps` Client, Internal Wheel Distribution & Compatibility Tests (`DX-007`, `DX-013`–`DX-014`) | `partial` | `AsyncVisionOps` `verified` (`test_dx007_async_visionops_client`); wheel dist `planned` |
| `VO-045` | Programmatic Pipeline Builder, Agent SDK, Jupyter Helpers & Copy as Python (`DX-008`–`DX-011`) | `planned` | Pipeline round-trip with GUI, DataFrame reports, secret-free code export |
| `VO-046` | Developer Hub & API Usage Analytics (`DX-012`, `DX-016`) | `planned` | MkDocs/OpenAPI explorer, credential/MCP guides, privacy-safe usage metrics |
| `VO-047` | SQL Metadata Sink & External SQL Connector | `verified` | `test_vo047_sql_metadata_sink_export` (portable `.sqlite` + external SQL URLs) |
| `VO-048` | Side-by-Side Video Comparison & Hard-Frame Extractor | `verified` | `test_vo048_hard_frame_extraction_with_prefix_and_folder` + dual-video UI |
| `VO-049` | Live Video Inference & MLflow-Style Metrics Studio | `verified` | `test_vo049_live_video_inference_and_mlflow_run_tracking` + `Live Inference & Metrics` UI tab |

---

## Version 3.0 (`R3` — Enterprise Platform, Extensibility & Industrial Utilities)

**Engineering Ship Gate for `V3.0`:** Security threat model, RBAC/SSO/audit logging, SSRF defenses, and plugin code-review governance approved by IT/Security.

| ID | Feature / Module | Status | Scope |
|---|---|---|---|
| `VO-023`–`024` | Dataset lineage/versioning, remote sources (URL/RTSP/S3), scheduled jobs, folder watchers, Auth/RBAC/Audit (`SEC-013`–`020`) | `planned` | Mandatory auth before any multiuser exposure |
| `VO-030` | Synthetic Generation Module (configurable synthetic images/masks/scenes) | `planned` | Provenance & non-leakage validation gates |
| `VO-032` (Adv) | Multimodal inspection (`AG-006`), bounded failure recovery (`AG-007`), persistent context (`AG-008`) | `planned` | Strict preview-only & permission boundaries |
| `VO-036` | Productivity ROI Analytics (`ROI-001`), Trusted Plugin SDK (`SDK-001`), Industrial Utilities (`IND-001`–`IND-015`: calibration, registration, template matching, anomaly, explainability, drift, deployment packaging) | `planned` | Executable plugins require explicit approval |
| `VO-041` | Annotation Campaigns, QA Rework Loops & Zone/Image Issues | `planned` | Multi-step Annotation → Review → Rework, pinned Zone/Image Issues, Instructions PDF, delta saving, cross-asset clipboard, Timelapse mode |
| `VO-042` | Champion / Shadow Production Monitoring, Drift Alerts & Webhooks | `planned` | Unsupervised KS Drift / AE Outlier detection, spatial prediction heatmaps, Champion/Shadow compare, CI/CD & Slack webhooks |
| `VO-043` | Custom Docker Processings | `planned` | Run approved containerized CV scripts against datasets/models from UI/API |
