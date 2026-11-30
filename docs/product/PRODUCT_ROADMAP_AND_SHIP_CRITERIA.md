# VisionOps Studio — Product Roadmap, OKRs, KPIs & Ship Criteria by Version

**Last Updated:** November 26, 2026  
**Purpose:** Product Manager view of every release version (`V0.1` → `V3.0`), what user problem each version solves, its OKRs/KPIs, and the exact **Go / No-Go criteria** before shipping, deploying, or publishing.

---

## Release Overview & Current Position

We are currently building **`V0.1` (Core Local Vertical Slice)** ahead of the **December 5, 2026** stakeholder review.
- **Done & Verified Today:** Video Studio, Image Studio, Safe Mounted Roots, Durable Job Queue + Gallery/Manifests, Local Benchmark Harness (`6/6` automated tests passing).
- **Next for `V0.1` (Nov 27 – Dec 4):** Safe File Manager, Dataset Builder (source-grouped splits), Dataset QC, and Segmentation Adapter + Label Studio Export contract.

---

## Version 0.1 (`R0`) — Reviewable Core Data-Engineering Slice

**Target Audience:** Internal CV engineers & manager review (Dec 5, 2026).  
**Core Value:** Replace repetitive local video/image/dataset scripts with a clean, durable, browser-controlled workspace.

- **OKR:** Prove that a single unified local tool can safely extract frames, transform images, split/QC datasets, and export manifests/predictions with zero data corruption.
- **KPIs:**
  - Automated acceptance test pass rate: **100%** *(Currently 6/6 passing)*.
  - Local E2E extraction baseline recorded: **Yes** *(0.149s median / 201.32 fps on synthetic 10s clip)*.
  - Zero arbitrary path/overwrite safety violations: **Verified**.
- **Ship / Demo Criteria:** Live end-to-end demo works without mocks, all limitations are honestly documented, and stakeholders decide whether to sponsor `V1.0` pilot access (NAS + GPU + Label Studio).

---

## Version 1.0 (`R1`) — Open-Source Public Release

**Target Audience:** Open-source computer vision engineers, researchers, and teams running locally, on workstations, or on self-hosted servers.  
**Core Value:** Fast local/NAS/S3 data engineering, zero/one/few-shot segmentation, Label Studio export, PyTorch → ONNX → TensorRT conversion, and a lightweight synchronous Python SDK (`visionops-sdk`, `DX-001`–`DX-006`) with zero heavy client dependencies.

- **OKR:** Publish a clean, reproducible open-source `V1.0` that anyone can install and run via Docker, build-from-source, or Python SDK in under 5 minutes.
- **KPIs:**
  - **Time to First Successful Run:** < 5 minutes from clone/pull to first extracted dataset.
  - **Automated Test Pass Rate:** 100% on CI across core data, SDK, pipeline, and export suites.
  - **Job Reliability:** ≥ 99% terminal success rate on local/S3/NAS batches.
  - **Label Studio Export Accuracy:** 100% valid `[0, 100]` polygon coordinates and labels.
- **Ship / Publish Criteria:**
  - Open-source license (Apache-2.0 / MIT), clean `README.md`, and `compose.yaml` (SQLite + PostgreSQL profiles).
  - All core modules tested and documented; optional GPU/S3 extras degrade cleanly when absent.

---

## Version 2.0 (`R2`) — Intelligence, Optimization & Multi-Platform Distribution

**Target Audience:** Broader CV & annotation teams across Windows, Linux, and macOS workstations.  
**Core Value:** Scale productivity with VisionOps Agent (BYOM), MCP interoperability, semantic search, Dataset Doctor, calibrated INT8, Depth/Object Detection modules, Live Video Inference & MLflow-Style Metrics Studio (`VO-049`), Data/Asset separation with Projections, SQL-like dataset querying, Shapes View with shape-level embeddings, TIDE error diagnostics, SQL Metadata Sink & External SQL Connectors (PostgreSQL/MySQL/SQL Server/SQLite), Side-by-Side Video Comparison & Hard-Frame Extractor (with custom prefix, save location, and folder name), `AsyncVisionOps` + programmatic `Pipeline` builder + Jupyter helpers + **Copy as Python** + **Developer Hub** (`DX-007`–`DX-014`, `DX-016`), and native OS installers.

- **OKR:** Reduce dataset debugging and optimization effort while expanding safe access across non-Docker workstations.
- **KPIs:**
  - **Agent Evaluation Arena:** ≥ 95% valid tool calls, **0** unauthorized operations executed.
  - **Dataset Doctor & Search:** Verified Recall@K and 100% detection of seeded quality defects.
  - **Developer Experience (`DX`):** Time to first successful SDK call, API success rate, request latency (separate from processing time), and backward-compatibility pass rate *(baselines established before setting targets)*.
  - **Multi-Platform Distribution:** Signed Windows, Linux, and macOS installers pass clean install/run/uninstall on target OSes.
- **Ship / Publish Criteria:**
  - All new AI/Advisor claims backed by reproducible benchmarks (no unverified speedup claims).
  - Code-signing/notarization and IT software approval completed for native installers.

---

## Version 3.0 (`R3`) — Enterprise Platform & Industrial Ecosystem

**Target Audience:** Multi-team enterprise engineering orgs.  
**Core Value:** Multiuser governance (Auth/RBAC/Audit), dataset version control, synthetic data generation, Annotation Campaigns (QA rework loops, Zone/Image issues, Instructions PDF, power-user Studio UX), Champion/Shadow production monitoring with drift alerts & Webhooks, Custom Docker Processings, Trusted Plugin SDK, ROI analytics, and industrial CV utilities (`IND-001`–`IND-015`).

- **OKR:** Enable safe multi-team adoption and custom internal extensibility with measurable engineering ROI.
- **KPIs:**
  - **Activation & Repeat Use:** % of eligible engineers completing ≥ 2 workflows/month.
  - **Measured Weekly Hours Saved:** Tracked via `ROI-001` (clearly separating measured observations from capacity estimates).
  - **Security Compliance:** 100% pass on negative authorization, SSRF, and plugin review gates.
- **Ship / Publish Criteria:** Full security threat model, RBAC/SSO, audit logging, and enterprise deployment docs signed off by IT/Security.
