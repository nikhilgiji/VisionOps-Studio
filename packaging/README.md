# VisionOps Studio — Multi-Platform Distribution & Installers (`VO-028`)

VisionOps Studio supports 5 distribution paths:

1. **Docker (Primary):**
   ```bash
   docker compose up --build                    # Default SQLite
   docker compose --profile postgres up --build # Shared PostgreSQL
   ```
2. **Build from Source (macOS / Linux / Windows):**
   ```bash
   uv venv && source .venv/bin/activate
   uv pip install -e ".[dev]"
   npm --prefix frontend install && npm --prefix frontend run build
   uvicorn visionops.api.app:create_app --factory --host 127.0.0.1 --port 8080
   ```
3. **macOS Installer (`packaging/macos/install.sh`):** Local bootstrapper for Apple Silicon / Intel Macs.
4. **Linux Installer (`packaging/linux/install.sh`):** Local bootstrapper for Ubuntu/Debian/Fedora workstations.
5. **Windows Installer (`packaging/windows/install.ps1`):** PowerShell installer for Windows 10/11 workstations.
