#!/usr/bin/env bash
set -euo pipefail
echo "Installing VisionOps Studio (macOS)..."
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
npm --prefix frontend install
npm --prefix frontend run build
echo "Done! Open http://127.0.0.1:8080 after starting uvicorn and visionops worker."
