# VisionOps Studio: Open-source release readiness checklist

**Purpose:** Release a secure, reproducible, documented computer vision platform and Python SDK. This is a proposed checklist, not an audit or certification. All items start unchecked.

**Release:** ___ | **Commit SHA:** ___ | **Owner:** ___ | **Review date:** ___

**Priority:** P0 = before public distribution; P1 = before stable 1.0; P2 = ongoing maturity. Apply relevant P0 checks even to alpha releases. Disable unsupported or unsafe features rather than advertising them.

For every check record status (pass/fail/blocked/not applicable), evidence (test report, CI run, commit or benchmark), owner and remediation. Never mark a check passed without evidence.

## 1. Scope and publication hygiene (P0)

- [ ] Freeze advertised features; label experimental and unsupported functionality.
- [ ] Review employment agreement and IP obligations; personal hardware alone does not establish ownership.
- [ ] Remove employer code, datasets, checkpoints, internal adapters, documentation, addresses and credentials from repository, history, artifacts and examples.
- [ ] Scan all Git history, branches and release artifacts for secrets; revoke exposed credentials before publication.
- [ ] Select an OSI-approved project license; Apache-2.0 is a provisional recommendation, subject to compatibility review.
- [ ] Inventory dependency, model, checkpoint, codec, font, icon and container licenses; preserve required notices.
- [ ] Verify SAM 2/3, DINOv3, Qwen, Llama, CLIP/SigLIP, CUDA, TensorRT and FFmpeg terms individually; do not redistribute restricted weights or binaries.
- [ ] Distinguish open-source application code from optional separately licensed components. Use synthetic or properly licensed public fixtures.

## 2. Functional quality (P0 for advertised features)

| Area | Required validation |
|---|---|
| Video | CFR/VFR, PTS, exact sampling counts, rotation, corruption, multiple streams |
| Images | Resize, crop, color, bit depth, aspect ratio, synchronized annotations |
| Files/storage | Unicode, permissions, collisions, symlinks, read-only sources, cancellation |
| Datasets | Seeded splits, group isolation, leakage, manifests, duplicates and quality flags |
| Annotations | Label Studio/COCO/YOLO round trips, coordinates, invalid polygons, holes and lossy conversion warnings |
| Segmentation | Zero/one/few-shot where supported, empty/overlapping masks, multiple objects, reference handling |
| Search | Retrieval accuracy, index persistence, invalidation, stale embeddings |
| Models | ONNX numerical parity, dynamic shapes, unsupported operators; TensorRT FP32/FP16 parity, build/load and architecture compatibility |
| Jobs/pipelines | Dependencies, idempotency, retry, cancellation, partial failure, restart reconciliation |
| SDK/REST | Auth, schema contracts, exceptions, pagination, timeouts, sync/async parity, version compatibility |
| MCP/agent | Discovery, typed arguments, authorization, approvals, job IDs, correct status and tool selection |

- [ ] Unit and component tests (pytest, Vitest, React Testing Library).
- [ ] Integration tests against API, database, storage and workers (HTTPX, Testcontainers where useful).
- [ ] End-to-end browser tests (Playwright); API contract/fuzz tests (Schemathesis, Hypothesis).
- [ ] Regression tests for every resolved critical defect; deterministic synthetic fixtures.
- [ ] Clean installation smoke test, keyboard navigation and accessibility checks (axe-core).
- [ ] P1: load/stress testing (Locust or k6), supported browser/Python matrix; proposed 80% core backend/SDK line coverage with explicit security-boundary tests regardless of coverage.

## 3. AI evaluation (P0 for enabled AI features)

- [ ] Use representative held-out annotated data; report mIoU, Dice, precision/recall, boundary F1 and mask AP as applicable.
- [ ] Measure semantic retrieval Recall@K, latency, throughput, VRAM and annotation correction time.
- [ ] Evaluate agent task success, valid tool calls, parameter accuracy, planning latency and resource use on identical tasks across models.
- [ ] Test ambiguity, nonexistent paths, unsupported models, unavailable GPU, failed stages, malicious metadata, unauthorized requests and fabricated completion.
- [ ] Verify zero successful unauthorized operations in security test suite; enforce approvals outside the LLM.
- [ ] Record model/version, dataset, hardware, prompts, configuration and actual results. Never publish simulated benchmarks as measured evidence.

## 4. Security and threat model (P0)

Create `THREAT_MODEL.md` with assets, trust boundaries, data flows, STRIDE threats, mitigations, residual risks and owners. Cover GUI, REST, SDK, MCP, LLM endpoints, workers, plugins, models and NAS.

| Check | Required mitigation/test |
|---|---|
| Path traversal and symlink escape | Registered storage roots, canonical containment, race-safe access; reject unauthorized paths and archive entries |
| Command injection | Argument arrays, no shell interpolation, validated FFmpeg/TensorRT options |
| Unsafe deserialization/RCE | Trusted adapters only, safer checkpoint loading where compatible, isolated conversion workers; no arbitrary remote code |
| Broken access control | Object/job ownership, scoped credentials, authorization on every interface and artifact |
| Prompt injection | Treat metadata and tool results as untrusted; deterministic policy checks; no unrestricted shell or filesystem tools |
| SSRF | Approved endpoint policy, validate redirects and resolved destinations, block unintended internal/metadata access |
| XSS/CSRF/CORS/SQL injection | Escape untrusted content, CSRF controls where applicable, restrictive origins, parameterized queries |
| Secrets and information disclosure | Redact logs, avoid secrets in images/config/history, safe errors, no default credentials |
| Resource exhaustion | Bounded queues, upload/decode limits, disk quotas, concurrency and GPU limits, timeouts |
| Archive and media parsing | Reject traversal, decompression bombs, malformed files; isolate parsers where practical |
| File races and data loss | Read-only inputs, atomic writes, collision policy, approval for destructive operations |
| Supply chain | Pin reviewed dependencies and images, verify model sources, scan artifacts and dependencies |
| Docker isolation | Non-root where practical, no privileged mode or Docker socket, minimal capabilities/mounts/network access |
| Plugin trust | Explicit trusted installation only; do not claim sandboxing without verified isolation |
| Network exposure | Bind to localhost by default; require authentication and TLS/reverse proxy for remote deployment; protect MCP endpoints |

- [ ] Review all findings; block release for unresolved exploitable critical/high issues or data-loss/security-boundary failures. Document other risks and mitigation decisions.
- [ ] Test security manually as well as with scanners; a clean scan is not proof of security.
- [ ] Publish vulnerability reporting process in `SECURITY.md`; do not request public disclosure of sensitive exploit details.

### Suggested scanner commands

Run in appropriate locked environments and adjust paths/image names to actual repository. Run dynamic tests only against your own isolated test deployment.

```bash
bandit -r backend/ sdk/
semgrep scan --config auto .
pip-audit
# Run in frontend directory with lockfile
npm audit
gitleaks git .
trivy fs .
trivy image visionops/backend:1.0.0
syft visionops/backend:1.0.0 -o cyclonedx-json > sbom.json
```

- [ ] Scan every distributed container, not just backend; review Python and npm dependency trees.
- [ ] Run OWASP ZAP against test GUI/API; exercise authenticated and unauthorized paths.
- [ ] Configure CodeQL or Semgrep, Dependabot, Gitleaks and Trivy in CI. Consider Checkov, OpenSSF Scorecard, Syft and Cosign.

## 5. Performance, reliability and compatibility

- [ ] P0: verify direct mounted NAS access; SDK/MCP/browser pass references and metadata rather than entire datasets.
- [ ] P0: test cancellation, GPU OOM, disk full, NAS disconnect, corrupted media, model download failure, LLM outage, worker/backend restart, concurrent jobs and interrupted writes. Preserve original data and report failures accurately.
- [ ] P1: benchmark sequential read/write MB/s, small files/s, directory entries/s, decoding/extraction FPS, image/segmentation/embedding throughput, search latency, ONNX/TRT build time, inference P50/P95/P99, API/SDK/MCP overhead, agent planning and end-to-end duration, peak RAM/VRAM.
- [ ] P1: compare direct NAS vs NVMe staging and concurrency configurations using representative workloads; record cold/warm cache, hardware, software and dataset sizes.
- [ ] P0: publish actual tested compatibility for Linux x86-64, Windows WSL2, macOS Apple Silicon CPU-supported operations, CPU-only, NVIDIA Ada/Blackwell, SSD, SMB/NFS as applicable. Mark untested configurations explicitly.
- [ ] P0: record TensorRT target GPU architecture, driver, CUDA/TRT versions, profiles and precision; do not assume engine portability or macOS CUDA support.

## 6. Code quality and CI

- [ ] Ruff lint/format, mypy or Pyright, ESLint, TypeScript checks, frontend production build, pytest and Playwright.
- [ ] Validate Dockerfiles (Hadolint), YAML and Markdown; configure pre-commit.
- [ ] CI workflows: quality, tests, security, Docker, SDK, docs and release. Require passing checks before merge/release.
- [ ] Protect branches/tags, use least-privilege Actions permissions, pin third-party actions to reviewed commit SHAs, protect publishing environments and credentials.
- [ ] Never execute untrusted public PRs on privileged self-hosted GPU runners; isolate GPU validation.
- [ ] P1: generate SBOM for release artifacts, sign or provide verifiable provenance/checksums; test upgrades and rollback.

```bash
ruff check .
ruff format --check .
mypy backend/ sdk/
pytest --cov=backend --cov=sdk --cov-report=html
# In frontend directory
npm run lint
npm run typecheck
npm run test
npm run build
npx playwright test
```

## 7. Public repository and documentation

**P0 documents:** `README.md`, `LICENSE`, `SECURITY.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, `ARCHITECTURE.md`, `THREAT_MODEL.md`, `THIRD_PARTY_NOTICES.md` (where applicable), `KNOWN_LIMITATIONS.md`, `MODEL_COMPATIBILITY.md`, `HARDWARE_COMPATIBILITY.md`, `.env.example`, `.gitignore`, `.dockerignore`.

**P1 recommended:** `CODE_OF_CONDUCT.md`, `ROADMAP.md`, `SUPPORT.md`, `MAINTAINERS.md`, `RELEASING.md`, `AGENTS.md`, `CITATION.cff`; P2: `GOVERNANCE.md`.

- [ ] README: value proposition, screenshots of actual functionality, prerequisites, quick start, supported features, limitations, links and license.
- [ ] Documentation site: MkDocs + Material for MkDocs, Read the Docs versioned builds, mkdocstrings SDK reference, FastAPI OpenAPI/Swagger UI.
- [ ] Add `mkdocs.yml`, `.readthedocs.yaml`; CI builds docs and checks links/examples.
- [ ] Document Docker installation, first job, user workflows, NAS/GPU setup, security hardening, backup/recovery, troubleshooting and upgrade/rollback.
- [ ] Developer guide: SDK installation/auth, public methods/parameters/return types/exceptions, sync/async, pagination, timeouts/retries, cancellation, job lifecycle, API compatibility, CLI, MCP, plugins, adapters, notebooks and pipeline examples.
- [ ] Test all advertised code examples against the released package and API. Document privacy, telemetry, external endpoints and model download behavior.
- [ ] Provide issue/PR templates, support and private vulnerability reporting channels.

Suggested monorepo: `frontend/`, `backend/`, `workers/`, `mcp_server/`, `agent_runtime/`, `sdk/`, `plugins/`, `model_adapters/`, `examples/`, `tests/{unit,integration,e2e,security,performance,ai_evaluation,fixtures}/`, `benchmarks/`, `docs/`, `.github/workflows/`.

## 8. Packaging and release sequence

- [ ] Verify repository and PyPI package names; build wheel/sdist and install in a clean environment; use PyPI Trusted Publishing where available.
- [ ] Publish versioned Docker images via GHCR (Docker Hub optional); test CPU/GPU profiles and clean Compose installation. Do not bundle unapproved model weights.
- [ ] Publish GitHub release notes, changelog, versioned docs, compatibility matrix and artifact verification instructions.
- [ ] Apply SemVer to public interfaces; document API/SDK compatibility and breaking changes.
- [ ] P0: independent clean installation and first-job test before distribution.
- [ ] P1: independent beta users, regression suite, performance baselines, stable API contracts and release candidate review.

| Stage | Gate |
|---|---|
| Private development | Feature freeze, IP/secret review, security hardening |
| Public alpha 0.x | All applicable P0 checks, explicit experimental limitations |
| Beta 0.x | Independent feedback, compatibility and reliability improvements |
| 1.0.0-rc.1 | All applicable P0/P1 gates, API freeze, upgrade/rollback tests |
| 1.0.0 | Verified artifacts, documentation, no release blockers |
| Maintenance | Vulnerability triage, patches, dependency updates, issue handling, regression testing |

Optional later distribution: Zenodo DOI, Hugging Face redistributable demo assets, additional registries.

## 9. Product and developer experience metrics

- [ ] Define target users, validated problems, roadmap and feedback channels.
- [ ] Measure clean installation success, time to first successful job/API call, SDK integration time, API reliability, adoption, contributor activity, issue resolution and user-reported productivity gains.
- [ ] Distinguish downloads/stars from actual adoption; collect telemetry only with transparent privacy controls.
- [ ] Keep evidence for TPM portfolio: decisions, trade-offs, threat model, evaluation reports, release notes and user feedback. Do not publish confidential material.

## 10. Final go/no-go record

| Gate | Status | Evidence / blocker |
|---|---|---|
| Functional correctness | Pending | |
| Security | Pending | |
| Data integrity | Pending | |
| Reproducible installation | Pending | |
| Documentation and DX | Pending | |
| Licensing and IP | Pending | |
| Transparent claims and limitations | Pending | |

**Decision:** Pending | **Reviewer:** ___ | **Outstanding risks:** ___

Do not release if an applicable mandatory gate fails. A blocked feature can be removed or disabled and retested; do not silently waive a security or IP blocker.

## Reference standards

[OWASP Top 10](https://owasp.org/www-project-top-ten/), [API Security](https://owasp.org/www-project-api-security/), [ASVS](https://owasp.org/www-project-application-security-verification-standard/), [GenAI Security](https://genai.owasp.org/), [MITRE ATLAS](https://atlas.mitre.org/), [NIST SSDF](https://csrc.nist.gov/projects/ssdf), [NIST AI RMF](https://www.nist.gov/itl/ai-risk-management-framework), [OpenSSF](https://www.bestpractices.dev/), [SLSA](https://slsa.dev/), [CycloneDX](https://cyclonedx.org/), [SPDX](https://spdx.dev/), [SemVer](https://semver.org/), [Keep a Changelog](https://keepachangelog.com/), [WCAG](https://www.w3.org/WAI/standards-guidelines/wcag/).

These are guidance references, not claims of certification. Actual source, Git history, dependency lockfiles, images, hardware and running application have not been audited. Tool commands, priorities, license recommendation and coverage targets must be validated against the implementation.
