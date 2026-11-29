# Security Policy

## Supported Versions

| Version | Supported |
|---|---|
| `1.0.x` | Yes |

## Security Design & Deployment Guidance

VisionOps Studio is designed for **local workstation** or **trusted internal network** deployment:

1. **Localhost Binding by Default:** The API and UI bind to `127.0.0.1:8080`. Do **not** expose VisionOps Studio directly to the public internet without placing it behind an authenticated HTTPS reverse proxy (e.g., Nginx, Caddy, or Traefik with OAuth/OIDC).
2. **Root-Scoped File Access:** All media reads and writes are strictly constrained to configured `VISIONOPS_INPUT_ROOT` and `VISIONOPS_OUTPUT_ROOT` directories. Parent traversal (`..`), absolute host paths, and symlink escapes are rejected.
3. **Safe Media Execution:** `ffmpeg` and `ffprobe` are invoked via argument arrays with no shell interpolation.
4. **Upload Limits:** Browser video uploads stream to disk and enforce `VISIONOPS_MAX_UPLOAD_BYTES` (default 500 MB) to prevent memory exhaustion.
5. **No Untrusted Code Execution:** Do not load untrusted PyTorch pickle checkpoints.

## Reporting a Vulnerability

Please report security vulnerabilities privately via GitHub Security Advisories (**Security → Advisories → Report a vulnerability**) rather than opening a public issue. Include reproduction steps and affected versions.
