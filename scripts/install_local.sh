#!/usr/bin/env bash
# VisionOps Studio — Linux & macOS Local Installer with Auto GPU Detection (CUDA / Apple Silicon MPS / CPU)
# Usage:
#   ./scripts/install_local.sh          # Auto-detect NVIDIA CUDA (Linux) or Apple Silicon MPS (macOS)
#   ./scripts/install_local.sh --gpu    # Force NVIDIA CUDA 12.4 PyTorch + onnxruntime-gpu
#   ./scripts/install_local.sh --cpu    # Force CPU-only PyTorch + onnxruntime
set -euo pipefail

MODE="auto"
for arg in "$@"; do
  case "$arg" in
    --gpu) MODE="gpu" ;;
    --cpu) MODE="cpu" ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

if ! command -v uv >/dev/null 2>&1; then
  echo "[1/4] Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if [ ! -d ".venv" ]; then
  echo "[2/4] Creating Python 3.12 virtual environment..."
  uv venv --python 3.12 .venv
fi

USE_CUDA="false"
if [ "$MODE" = "gpu" ]; then
  USE_CUDA="true"
elif [ "$MODE" = "auto" ] && [ "$(uname -s)" = "Linux" ] && command -v nvidia-smi >/dev/null 2>&1; then
  USE_CUDA="true"
fi

if [ "$USE_CUDA" = "true" ]; then
  echo "[3/4] Installing CUDA 12.4 PyTorch + GPU AI stack..."
  uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu124 torch torchvision
  uv pip install --python .venv/bin/python . ultralytics transformers safetensors huggingface-hub onnx onnxruntime-gpu opencv-python-headless
else
  if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]; then
    echo "[3/4] Apple Silicon detected — installing PyTorch (with Metal MPS GPU acceleration) + AI stack..."
  else
    echo "[3/4] Installing PyTorch (CPU) + AI stack..."
  fi
  uv pip install --python .venv/bin/python . torch torchvision ultralytics transformers safetensors huggingface-hub onnx onnxruntime opencv-python-headless
fi

echo "[4/4] Downloading default open-source models into ./models/..."
.venv/bin/python -m visionops.download_models --models-dir "$ROOT_DIR/models" --only all

echo ""
echo "VisionOps Studio installed! Launch with: .venv/bin/python -m visionops.desktop"
