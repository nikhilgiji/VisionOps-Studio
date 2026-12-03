# VisionOps Studio V3.0 — Enterprise Scalability & Governance Roadmap

This roadmap captures the team-scale architectural requirements for evolving VisionOps Studio from a rock-solid single-team V2.0 workspace into a multi-project, large-dataset, authenticated enterprise platform — while strictly preserving the **inference-only (no model training)** core boundary.

---

## Colleague Review Mapping & Gap Analysis

| # | Area | Requirement | Current V2.0 Baseline | Planned V3.0 Architecture |
|---|---|---|---|---|
| **1** | **Project Scalability & Abstraction** | Modular, project-independent architecture isolating configs, resources, datasets, and pipelines while sharing core engines. | Single global workspace (`input/`, `output/`, `var/state/`). | First-class `Project` entity (`projects` table + isolated root namespaces `projects/<slug>/{input,output,artifacts}`), project-scoped configs/presets/jobs, and a Project Switcher in the Studio header. |
| **2** | **Video Studio Scalability** | Large video collections via async processing, background workers, lazy loading, pagination, caching, and on-demand previews. | Durable background worker & streaming upload exist; `/api/v1/sources` returns flat up to 200 entries; full video loaded directly. | Cursor/offset pagination (`?page=&page_size=&q=`) on `/api/v1/sources`, cached `ffprobe` metadata index in SQLite/Postgres, lazy-loaded poster thumbnails (`/api/v1/media/poster`), and on-demand proxy transcode cache for huge 4K/raw clips. |
| **3** | **Image Scalability** | Large image datasets via thumbnails, batch processing, object storage, caching, and lazy loading. | Batch transform jobs & S3 connector exist; Visual Asset Grid renders full-res previews up to 200 items. | Dedicated disk/LRU **thumbnail generator & cache** (`GET /api/v1/media/thumbnail?w=256` with `ETag`/`Cache-Control`), paginated virtualized React grid (`?offset=&limit=`), and direct S3/MinIO virtual dataset browsing without full local copy. |
| **4** | **Dataset Versioning** | Independent versioning for `train` / `val` / `test` splits; track dataset modifications, annotations, and reproducible snapshots. | Deterministic source-grouped split manifests (`dataset_split`) without version lineage. | Content-addressed immutable **Dataset Snapshots** (`dataset_versions` + `split_versions` tables with independent `train@vN`, `val@vM`, `test@vK` pointers, SHA-256 item hashes, annotation diffs, and 1-click snapshot checkout/export). |
| **5** | **Dataset Similarity (FiftyOne-Grade)** | Embedding-based search, exact duplicate detection, near-duplicate detection, and cross-split overlap/leakage analysis. | Basic histogram/color visual search + SHA-256 exact duplicate check + Dataset Doctor leakage warning. | Plug-in **CLIP / DINOv2 / SigLIP embedding indexer** (cached vectors in SQLite/pgvector/FAISS), cosine near-duplicate clustering with adjustable threshold, **cross-split overlap matrix** (`train ↔ val ↔ test` near-dupe leakage audit), and interactive similarity scatter/cluster browser. |
| **6** | **Pipeline Versioning** | Version pipeline definitions, configs, steps, dependencies, and generated artifacts; enable reproducibility, execution tracking, and rollback. | Sequential pipeline runner + versioned presets exist; runs aren't linked to immutable pipeline DAG versions. | Immutable **Pipeline Definition Versions** (`pipeline_definitions` + `pipeline_runs` tables capturing YAML/JSON DAG spec, resolved dependency versions, input dataset snapshot hash, output artifact lineage, run diffing, and 1-click rollback to prior version). |
| **7** | **Server Authentication & RBAC** | User auth, Role-Based Access Control (RBAC), project-level permissions, API authentication, and secure session management. | Localhost-bound single-user trust model (`127.0.0.1`) with no login or RBAC. | Opt-in server auth mode (`VISIONOPS_AUTH_ENABLED=true`, disabled by default for local desktop UX): **Argon2/bcrypt local users + OIDC/SSO**, signed HttpOnly sessions, scoped **API Keys (`vos_...`)**, RBAC roles (`Admin`, `Maintainer`, `Annotator`, `Viewer`), and per-project membership ACLs enforced via FastAPI dependency middleware. |

---

## Recommended Phased Implementation Order (Post-V2.0 Windows Stabilization)

1. **Phase 3A — Scalability Foundation (Areas 2 & 3):** Paginated video/image APIs, disk-cached WebP/JPEG thumbnails (`ETag` + lazy virtualized grid), and cached `ffprobe` metadata table.
2. **Phase 3B — Multi-Project Isolation & Versioning (Areas 1, 4 & 6):** `Project` workspace abstraction + independent `train`/`val`/`test` dataset snapshots + versioned pipeline definitions with run lineage & rollback.
3. **Phase 3C — FiftyOne-Grade Embedding Similarity & Leakage Audit (Area 5):** DINOv2/CLIP vector index, near-duplicate clusters, and cross-split overlap/leakage detector.
4. **Phase 3D — Enterprise Server Authentication & RBAC (Area 7):** Opt-in authentication, RBAC roles, project-level ACLs, scoped API keys, and secure session cookies (leaving zero-friction desktop mode untouched when `VISIONOPS_AUTH_ENABLED=false`).
