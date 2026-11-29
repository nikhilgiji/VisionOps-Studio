# Getting Started

This guide walks you through installing VisionOps Studio and running your first end-to-end computer vision data workflow.

## 1. Prerequisites
- **FFmpeg & FFprobe** installed and available on your `PATH` (`ffmpeg -version`).
- For **build-from-source**: Python 3.12+ and Node.js 20+.
- For **Docker**: Docker Engine + Docker Compose v2.

## 2. Installation Options

### A. Standalone Executable (Fastest)
Download the binary for your OS from **GitHub Releases** (`visionops-studio-windows.exe`, `visionops-studio-macos`, or `visionops-studio-linux`) and run it. It automatically launches both the API/UI server and the background worker, then opens `http://127.0.0.1:8080`.

### B. Build from Source
```bash
git clone https://github.com/nikhilgiji/visionops-studio.git
cd visionops-studio
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
npm --prefix frontend install && npm --prefix frontend run build
```

Start the server and worker in two terminals:
```bash
# Terminal 1
uvicorn visionops.api.app:create_app --factory --host 127.0.0.1 --port 8080

# Terminal 2
visionops worker
```

### C. Docker Compose
```bash
docker compose up --build
```

## 3. Your First Workflow (5 Minutes)
1. Open **http://127.0.0.1:8080**.
2. Click **Video Studio** in the left sidebar.
3. Click **`+ Upload Video(s)`** to upload a local `.mp4`/`.mov` clip (or place videos in `data/input/` and click **Scan Folder**).
4. Click **Inspect** to view `ffprobe` resolution, FPS, duration, and codec.
5. Pick a preset or choose **Every Nth Frame** (`10`), check the **Live Output Naming Preview**, and click **Run Extraction**.
6. In **Jobs & Gallery**, click **Inspect Output** to browse the extracted thumbnails and download `manifest.json` / `manifest.csv`.
7. Open **Image Studio** to letterbox those frames to `640×640`, then **Dataset & QC** to run duplicate/blur checks and generate a source-grouped train/val/test split.
