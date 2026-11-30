# Integrations Hub & VisionOps Agent (`V2.0`)

Open **Integrations Hub** in the sidebar under **Operations** to connect VisionOps Studio to your existing MLOps stack in one click — or automate everything via REST API and Python SDK.

---

## 1. MinIO / S3 Object Storage

Connect any S3-compatible bucket (MinIO, AWS S3, Cloudflare R2, Ceph):
1. Enter **Endpoint URL** (e.g. `http://localhost:9000` for local MinIO), **Bucket**, **Access Key**, and **Secret Key**.
2. Click **List Objects** to browse bucket contents (with optional prefix filter).
3. Click **Download to `input/`** next to any video or image to pull it straight into your VisionOps input root.
4. Enter any relative file path in `output/` (e.g. `sam2_polygons/label_studio_predictions.json`) and click **Upload to S3** to push artifacts back to object storage.

---

## 2. Label Studio Direct Push

Push extracted frames and SAM 2 polygon / bounding-box predictions straight into a Label Studio project:
1. Enter your **Label Studio URL** (e.g. `http://localhost:8080`), **Project ID**, and **API Token** (from Label Studio → Account & Settings → Access Token).
2. Enter the **Predictions JSON** path in `output/` (default: `sam2_polygons/label_studio_predictions.json`).
3. Click **Push Polygons & Tasks to Label Studio** — VisionOps posts directly to `/api/projects/{project_id}/import`.

---

## 3. MLflow Tracking Server

Sync any locally tracked **Live Inference & Metrics** run to an external MLflow Tracking Server:
1. Enter your **MLflow Tracking URI** (e.g. `http://localhost:5000`) and **Experiment Name** (e.g. `VisionOps-Studio`).
2. Select a tracked inference run from the dropdown and click **Push Run to MLflow**.
3. VisionOps creates/reuses the experiment, creates the run, and logs all parameters (`model_name`, `every_nth`, `conf_threshold`, `native_resolution`, `effective_resolution`) and metrics (`mean_latency_ms`, `p95_latency_ms`, `mean_fps`, `mean_confidence`, `total_detections`) via MLflow's REST API 2.0.

---

## 4. SQL Database Connector (SQLite / PostgreSQL / MySQL)

Export frame manifests, QC findings, and inference predictions to a portable `.sqlite` database or any external SQL database:
- Leave **SQLAlchemy URL** blank to export a portable `metadata.sqlite` inside `output/sql_export/`.
- Or enter a SQLAlchemy connection URL such as `postgresql://user:pass@localhost:5432/visionops` or `mysql+pymysql://...`.

---

## 5. VisionOps Agent & MCP (BYOM)

Open **Agent & MCP** (or click **Ask Agent** in the top bar) to plan and execute multi-step workflows in natural language:
- **Bring Your Own Model (BYOM):** Connect local open-weight LLMs (**Ollama** `http://localhost:11434`, **vLLM**) or cloud APIs (**OpenAI**, **Gemini**), or use the deterministic local planner.
- **Mandatory Approval Gate:** Every mutating plan (extracting frames, running pipelines, modifying files) requires explicit user approval before execution.
- **Advisors & Active Learning:** Run the **Agent Eval Arena** (verifies 0 unauthorized operations), get hardware-aware **Model Recommendations**, and prioritize uncertain predictions with **Active Learning**.
