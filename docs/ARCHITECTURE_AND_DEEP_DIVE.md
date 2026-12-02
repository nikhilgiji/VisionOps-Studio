# Inside VisionOps Studio: Building a Self-Hosted, MCP-Native Computer Vision Workspace with Safe Recursive Self-Improvement

*How we designed an open-source, inference-only computer vision engineering studio — combining durable media pipelines, real foundation models (SAM 2, Depth Anything V2, Grounding DINO, RT-DETR), a Model Context Protocol (MCP) agent bridge with human approval gates, NVIDIA GPU Docker deployment, and a deterministic TIDE-driven self-optimizing auto-labeling loop.*

---

## 1. Why We Built VisionOps Studio (and Our Hard Scope Boundary)

Most computer vision teams don't struggle with training loops — PyTorch, Ultralytics, and Hugging Face already make training a few lines of code. Where teams quietly lose **70% of their engineering hours** is everything *around* training:

- Fragile one-off `ffmpeg` and OpenCV scripts for extracting, deduplicating, resizing, and splitting raw video frames.
- Auto-labeling pipelines glued together across incompatible JSON schemas (COCO, YOLO, Label Studio).
- Zero visibility into *why* a deployed detector is failing on real video (false background triggers vs. missed objects vs. duplicate boxes).
- Shipping proprietary factory, medical, or robotics video to third-party cloud SaaS platforms that security teams won't approve.

**VisionOps Studio** (Apache-2.0) solves this as a **self-hosted, performance-first computer vision engineering workspace** accessible through a modern React desktop/web studio, a REST API, a CLI, a Sync/Async Python SDK, and an **MCP (Model Context Protocol)** server.

> **Hard Architectural Boundary:** VisionOps Studio is strictly for **data engineering, inference-only auto-labeling, live video evaluation, TIDE diagnostics, and post-training model conversion**. It intentionally does **not** perform neural network training or fine-tuning — keeping the platform lightweight, deterministic, and cleanly decoupled from your training cluster.

![VisionOps Studio Dashboard](assets/dashboard-ui.png)

---

## 2. End-to-End System Architecture

VisionOps Studio follows a **4-layer control-plane / data-plane separation** so the exact same operations work identically whether triggered from the browser UI, a desktop shortcut, a CI pipeline, a Python script, or an AI agent via MCP.

![VisionOps Studio V2.0 — System Architecture](assets/architecture-overview.png)

```mermaid
flowchart TB
    subgraph Clients["1. Clients & Interfaces"]
        UI["React + TypeScript + Vite Studio UI"]
        SDK["Python SDK (VisionOps / AsyncVisionOps)"]
        CLI["CLI & Native Desktop App (pywebview)"]
        MCPClient["External MCP Clients (IDE / Agents)"]
    end

    subgraph ControlPlane["2. FastAPI Control Plane & Security Boundary"]
        API["FastAPI REST API & Swagger (/docs)"]
        Roots["SafeRootManager (Path Safety & Local Picker)"]
        Copilot["BYOM Copilot Planner + Mandatory Approval Gate"]
        MCP["MCP Streamable-HTTP Bridge (/api/v1/mcp/manifest)"]
    end

    subgraph Execution["3. Durable Worker & Multi-Modal AI Engines"]
        Queue["Durable Job Store (SQLite / PostgreSQL) + Lease Worker"]
        Media["FFmpeg / FFprobe Video & Image Studio Engine"]
        Seg["Auto Segment (SAM 2 .safetensors / .pt)"]
        Depth["Auto Depth (Depth Anything V2 HF / ONNX)"]
        Det["Auto Detect (Grounding DINO / RT-DETR / YOLO)"]
        Live["Live Inference & Conversion (YOLO / Depth / ONNX / JIT)"]
        TIDE["TIDE Evaluator + Deterministic Self-Optimizer"]
    end

    subgraph Sinks["4. Storage, Presets & Ecosystem Sinks"]
        Local["Local Roots (input/ · output/ · models/ · var/state/)"]
        S3["MinIO / S3 Buckets"]
        LS["Label Studio Direct Push"]
        MLflow["MLflow Tracking Server & SQL Sink"]
    end

    UI --> API
    SDK --> API
    CLI --> API
    MCPClient --> MCP
    MCP --> Copilot
    API --> Roots
    API --> Copilot
    Copilot --> Queue
    API --> Queue
    API --> Seg & Depth & Det & Live & TIDE
    Queue --> Media
    Media & Seg & Depth & Det & Live --> Local
    API --> S3 & LS & MLflow
```

### Core Architectural Pillars

1. **Single-Binary / Single-Port Experience:** FastAPI serves both `/api/v1/*` and the compiled React/Vite bundle (`frontend/dist`). In desktop mode (`visionops.desktop`), a background thread runs the durable job worker alongside Uvicorn while `pywebview` opens a native OS window (Edge WebView2 on Windows, Cocoa WebKit on macOS) with zero terminal popups.
2. **Durable, Crash-Recoverable Job Queue (`SQLite` or `PostgreSQL`):** Long-running video extraction and batch image transforms are never executed inline inside HTTP requests. `POST /api/v1/jobs` atomically persists a job record (supporting `Idempotency-Key` headers), and the lease-based worker claims, heartbeats, extracts into hidden `.staging_<ts>` directories, and atomically moves completed frames into their final destination before marking the job `completed`. If a worker crashes mid-run, expired leases are automatically reclaimed.
3. **`SafeRootManager` Security Boundary:** Every file read and write passes through `SafeRootManager`, which rejects control characters, null bytes, symlinks, and parent directory traversal (`..`). In server/Docker mode, all operations are strictly confined to approved `input` (read-only) and `output` (read-write) root aliases. In single-user desktop mode (`VISIONOPS_ALLOW_LOCAL_ABSOLUTE_PATHS=true`), users can also select any local folder or single image via native OS **Browse** dialogs (`POST /api/v1/system/pick-folder` & `/pick-file`).
4. **Stable App-Data Paths:** On desktop installations, `_resolve_stable_app_base_dir()` pins `data/input`, `data/output`, `var/state`, and `models/` to a consistent writable directory regardless of whether the user launches VisionOps Studio from a Start Menu shortcut, Desktop icon, or terminal.

---

## 3. Multi-Modal AI Engines & Media Studio

A core engineering principle of VisionOps Studio is **zero fake fallbacks and honest hardware/model reporting**:

- **Dynamic Capability Registries:** `/api/v1/models`, `/api/v1/depth/models`, `/api/v1/detection/models`, and `/api/v1/conversion/capabilities` inspect the live Python environment (`torch`, `transformers`, `ultralytics`, `onnxruntime`, CUDA/MPS availability) and actual local checkpoints in `models_dir` — never hardcoding availability.
- **Auto Segment (`SAM2Adapter`):** Supports both Hugging Face `model.safetensors` (via native `transformers.Sam2Model`, requiring zero external C++ build tools on Windows) and Meta `.pt` checkpoints, plus explicit request routing for `SAM 3` and `DINOv3 + SAM 2`. Exports simplified Label Studio `polygonlabels` JSON and stitches H.264 overlay videos.
- **Auto Depth (`DepthPredictor`):** Runs genuine neural depth estimation via **Depth Anything V2 (Relative & Metric Hugging Face snapshots)** (`AutoModelForDepthEstimation`) or **Custom ONNX Depth models** (`*depth*.onnx` via `onnxruntime`), producing 16-bit lossless PNG depth maps, colormap previews (`Inferno`, `Viridis`, `Plasma`, `Magma`, `Grayscale`), and H.264 overlay MP4s.
- **Auto Detect:** Routes cleanly between **Grounding DINO Tiny** (quoted zero-shot text prompts), **RT-DETR-Large**, and custom uploaded Ultralytics detection models (`.pt` / `.onnx`), with real COCO JSON, YOLO TXT, and Label Studio exports.
- **Live Video Inference & MLflow-Style Metrics (`VO-049`):** Evaluates single videos or entire folders against uploaded YOLO detection/segmentation weights or real `DepthPredictor` models, enforcing strict vs. letterbox/stretch resolution checks, tracking per-frame latency/FPS/confidence, generating interactive Plotly HTML dashboards, and compiling annotated H.264 playback videos.
- **Overlay Video + Optional Frame Storage:** Across Auto Segment, Auto Depth, Auto Detect, and Live Inference, overlays are always compiled into an H.264 MP4 video; a UI checkbox (`save_frames`) lets engineers decide whether to also retain every individual frame on disk or keep only the compact overlay video + JSON labels.

---

## 4. How MCP & the BYOM Copilot Are Connected

Rather than bolting an AI chatbot onto the side of the UI, VisionOps Studio exposes its workflows through a **unified tool registry shared by both the in-app Copilot and external MCP clients**.

![MCP Bridge & Human-in-the-Loop Copilot Architecture](assets/mcp-and-copilot-flow.png)

```mermaid
sequenceDiagram
    actor User as CV Engineer / IDE Agent
    participant Client as External MCP Client or UI Copilot
    participant Bridge as MCP Bridge & CopilotPlanner
    participant Gate as Mandatory Approval Gate
    participant Roots as SafeRootManager & Job Worker

    User->>Client: "Extract every 10th frame, run QC, split 70/20/10"
    Client->>Bridge: GET /api/v1/mcp/manifest (discover tools & schemas)
    Bridge-->>Client: SHARED_TOOL_REGISTRY + resources + prompts
    Client->>Bridge: POST /api/v1/copilot/plan (prompt + BYOM provider)
    Bridge-->>User: Structured multi-step plan (tool args + requires_approval flags)

    alt Read-Only Tools (list_sources, dataset_qc)
        Bridge->>Roots: Execute immediately within approved roots
        Roots-->>User: Inspection / QC findings
    else Mutating Tools (extract_frames, dataset_split)
        User->>Gate: Explicit human review & click "Approve Plan"
        Gate->>Roots: POST /api/v1/copilot/execute (approved plan_id)
        Roots-->>User: Durable job queued + audited manifest written
    end
```

### Inside the MCP Bridge (`backend/src/visionops/mcp/server.py`)

External AI agents (such as IDE coding agents, Claude Desktop, or custom orchestration scripts) discover VisionOps Studio's capabilities via `GET /api/v1/mcp/manifest` using the `streamable-http` MCP specification:

```json
{
  "protocol": "mcp",
  "server_name": "visionops-studio",
  "transport": "streamable-http",
  "tools": [
    { "name": "list_sources", "requires_approval": false },
    { "name": "extract_frames", "requires_approval": true },
    { "name": "dataset_qc", "requires_approval": false },
    { "name": "dataset_split", "requires_approval": true }
  ],
  "resources": [
    { "uri": "visionops://roots", "description": "Approved storage root aliases" },
    { "uri": "visionops://models", "description": "Segmentation, depth, and detection model capabilities" }
  ],
  "prompts": [
    {
      "name": "prepare_industrial_dataset",
      "description": "Extract frames, run Dataset QC, and create a source-grouped train/val/test split."
    }
  ]
}
```

### Key Safety & BYOM Design Choices

1. **Single Source of Truth (`SHARED_TOOL_REGISTRY`):** Both `CopilotPlanner` and `get_mcp_server_manifest()` import the exact same `ToolDefinition` list (including JSON Schema parameter validation and `requires_approval` booleans). Neither the UI Copilot nor an MCP client can invent arbitrary shell commands.
2. **Bring Your Own Model (BYOM):** Teams can plug in **Ollama** or **vLLM** (100% air-gapped on-prem), **OpenAI**, **Google Gemini**, or VisionOps Studio's built-in **deterministic local rule planner** (zero LLM latency or API key required).
3. **Mandatory Human Approval Gate:** Every write or compute-heavy tool (`extract_frames`, `dataset_split`) carries `requires_approval=True`. The planner produces a transparent, inspectable plan first; execution is blocked until a human explicitly approves the plan ID.

---

## 5. Safe, Deterministic Recursive Self-Improvement (TIDE Auto-Optimizer)

When engineers hear *"recursive self-improvement"* in an AI application, the immediate — and justified — concern is safety: **you never want a production tool autonomously rewriting its own Python source code or silently mutating model weights.**

In computer vision data engineering, however, there is a place where closed-loop recursive self-improvement is **100% safe, completely deterministic, auditable, and extraordinarily high-value**: **optimizing auto-labeling configurations (confidence thresholds, box caps, and prompt guidance) against ground-truth validation diagnostics.**

![Safe, Deterministic Recursive Self-Improvement Loop (TIDE Auto-Optimizer)](assets/tide-self-optimization-loop.png)

```mermaid
flowchart LR
    A["1. Candidate Config\n(box_threshold, max_boxes, prompt)"] --> B["2. Filter Predictions\n& Run TIDE Diagnostics"]
    B --> C{"3. Dominant TIDE Error?"}
    C -->|"background_error\n(False Positives)"| D1["Raise box_threshold (+step)"]
    C -->|"missed_gt\n(False Negatives)"| D2["Lower box_threshold (-step)"]
    C -->|"duplicate_error\n(Overlapping Boxes)"| D3["Tighten max_boxes (×0.75)\n+ raise threshold"]
    C -->|"localization / classification"| D4["Fine-tune threshold\n+ emit prompt guidance"]
    D1 & D2 & D3 & D4 --> E{"4. Strict Monotonic Gate:\nF1 improved?"}
    E -->|"Yes (Keep)"| F["Update Best Config\n& Log Iteration"]
    E -->|"No (Reject)"| G["Halve step size\n(binary convergence)"]
    F & G -->|"iter < max_iters"| B
    F -->|"Converged"| H["5. Save Versioned Preset\n& 1-Click Apply to Auto Detect"]
```

### How the Closed-Loop Algorithm Works (`auto_optimizer.py`)

Instead of relying on an unpredictable LLM guess, `optimize_autolabel_with_tide()` executes a bounded, deterministic optimization loop (`1–15` iterations) driven by **TIDE (Toolbox for Identifying Object Detection Errors)**:

1. **Baseline Evaluation:** Filter the validation predictions using `(initial_box_threshold, initial_max_boxes)` and run `compute_tide_diagnostics()` to obtain exact `precision`, `recall`, `F1`, and error counts across 5 orthogonal failure modes:
   - `background_error` (false positives on background)
   - `missed_gt` (missed ground-truth objects)
   - `duplicate_error` (duplicate boxes on the same object)
   - `localization_error` (right class, loose IoU)
   - `classification_error` (right location, wrong class)
2. **Error-Driven Proposal:** Identify the single dominant TIDE error and compute the next deterministic parameter candidate:
   - High `background_error` → raise `box_threshold` by `+step` (clamped to `[0.05, 0.95]`).
   - High `missed_gt` → lower `box_threshold` by `-step`.
   - High `duplicate_error` → tighten `max_boxes` to `max(1, round(max_boxes * 0.75))` and nudge threshold upward.
   - High `classification_error` / `localization_error` → probe precision-improving threshold steps and generate human-readable prompt refinement guidance (e.g., splitting visually similar classes or adding synonyms).
3. **Strict Monotonic Acceptance Gate:** A candidate is **only kept** if `candidate_f1 > best_f1` (or `candidate_f1 == best_f1` with strictly higher precision). Whenever a candidate is rejected, `step` is halved (`0.15 → 0.075 → 0.0375 → ...`), guaranteeing fast, oscillation-free convergence.
4. **Full Audit Trail & Versioned Presets:** Every iteration (`iteration`, `box_threshold`, `max_boxes`, `dominant_error`, `f1`, `Kept`/`Rejected`, `action`) is returned to the UI audit table. With one click (or via `save_preset_name`), the winning configuration is saved into VisionOps Studio's **Versioned Preset Store** (`operation="auto_detect.optimize"`) and applied straight to **Auto Detect**.

### Concrete Example

Suppose Grounding DINO runs on a validation set at `box_threshold = 0.30`, producing 2 true positives (`score = 0.92, 0.88`) and 3 low-confidence background false positives (`score = 0.32, 0.35, 0.38`):

| Iteration | Threshold | Dominant TIDE Error | Precision | Recall | F1 | Decision |
|---:|---:|---|---:|---:|---:|---|
| 0 (Baseline) | `0.30` | `background_error` (3) | 40.0% | 100.0% | **57.1%** | Baseline |
| 1 | `0.45` | `none` (0) | 100.0% | 100.0% | **100.0%** | **Kept (+42.9% F1)** |

Zero code was touched. Zero weights were retrained. The loop converged in milliseconds, produced a full audit record, and saved a reusable preset for the team.

---

## 6. Cross-Platform Packaging & NVIDIA GPU Docker Deployment

One of the hardest problems in open-source CV tooling is shipping heavy native dependencies (`PyTorch`, `CUDA`, `ONNX Runtime`, `FFmpeg`, `OpenCV`) without forcing users to fight environment conflicts. VisionOps Studio uses three purpose-built distribution strategies:

### A. Docker with NVIDIA CUDA 12.4 GPU Acceleration
Our multi-stage `docker/Dockerfile.gpu` builds the React frontend in a slim `node:22-slim` stage, then copies only the compiled static assets into a clean `python:3.12-slim` runtime image with FFmpeg, **CUDA 12.4 PyTorch (`cu124`)**, **`onnxruntime-gpu`**, Ultralytics, and Transformers.

Pairing `compose.yaml` with `compose.gpu.yaml` attaches host NVIDIA GPUs via the **NVIDIA Container Toolkit** and mounts persistent host directories for `input/`, `output/`, and `models/`:

```bash
# Pre-download default open-source models into ./models/ on your host
docker compose -f compose.yaml -f compose.gpu.yaml run --rm api \
  visionops-download-models --models-dir /app/models --only all

# Start GPU-accelerated API + Durable Worker + React UI
docker compose -f compose.yaml -f compose.gpu.yaml up --build
```

### B. Windows Desktop Setup (`VisionOpsStudio-Setup.exe`)
Rather than bundling a fragile 4 GB monolithic PyInstaller binary, our **Inno Setup** installer runs an isolated post-install bootstrap (`bootstrap_runtime.ps1`) *inside the installer progress window*:
1. Provisions Python 3.12 into `<install_dir>\.venv` using `uv` (pure binary wheels — no Visual Studio C++ build tools or `git` required).
2. Auto-detects `nvidia-smi`: installs **CUDA 12.4 PyTorch + `onnxruntime-gpu`** on NVIDIA machines, or CPU wheels on standard laptops.
3. Pre-installs FFmpeg/ffprobe and downloads all default open-source models into `<install_dir>\models`.
4. Launches cleanly via windowless `pythonw.exe` + `pywebview` (`--noconsole`) with stdout/stderr routed safely to `var\state\visionops_diagnostics.log`.

### C. Linux & macOS Auto-GPU Installer (`scripts/install_local.sh`)
On macOS (Apple Silicon `arm64`), PyTorch automatically unlocks **Apple Metal (MPS)** unified-memory acceleration; on Linux, `install_local.sh` detects `nvidia-smi` for CUDA 12.4 or supports explicit `--gpu` / `--cpu` flags.

---

## 7. Security, Verification, and Getting Involved

VisionOps Studio is built to be auditable enough for real engineering teams from day one:

- **Security Controls:** Root-aliased path confinement (`SafeRootManager`), streaming upload size caps & extension allowlists, symlink/traversal rejection, mandatory approval gates for mutating agent tools, and zero model weights committed to Git.
- **Automated Verification:** 36 automated `pytest` acceptance, security, SDK parity, TIDE optimization, and regression tests run against live FastAPI `TestClient` + SQLite + FFmpeg fixtures.
- **Open Source (Apache-2.0):** Clone the repository, inspect every line of code, add custom model adapters, or connect your own MCP agent workflows.

```bash
git clone https://github.com/nikhilgiji/visionops-studio.git
cd visionops-studio
./scripts/install_local.sh
.venv/bin/python -m visionops.desktop
```

---

*If you found this architecture walkthrough helpful, give VisionOps Studio a star on GitHub, try running the TIDE Self-Optimization Loop on your own detection outputs, and share what computer vision workflow bottlenecks your team wants solved next!*
