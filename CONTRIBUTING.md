# Contributing to VisionOps Studio

Thank you for your interest in contributing to **VisionOps Studio**!

## Development Setup

### Prerequisites
- Python 3.12+
- Node.js 20+
- FFmpeg & FFprobe on your `PATH`

### 1. Backend
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```

### 2. Frontend
```bash
cd frontend
npm install
npm run dev      # Hot-reload dev server on :5173
npm run build    # Production build served by FastAPI
```

## Pull Request Guidelines
1. Keep changes focused and modular—pure CV/data logic belongs under `backend/src/visionops/core/` with no HTTP/UI imports.
2. Add or update unit/integration tests in `backend/tests/` for every new feature or bug fix.
3. Ensure `pytest -v` and `npm --prefix frontend run build` pass before opening a PR.
4. Never commit `.env` files, local media datasets (`data/`), SQLite databases (`var/`), or model weights.
