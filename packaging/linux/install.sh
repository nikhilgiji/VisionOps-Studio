#!/usr/bin/env bash
set -euo pipefail
echo "Installing VisionOps Studio (macOS / Linux)..."
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
npm --prefix frontend install
npm --prefix frontend run build
echo "Done! Start with: source .venv/bin/activate && uvicorn visionops.api.app:create_app --factory --host 127.0.0.1 --port 8080"
