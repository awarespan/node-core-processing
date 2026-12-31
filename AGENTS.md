# AWARESPAN repository map and working rules

## Product architecture — keep these roles distinct

1. **Unified backend / database authority** — `awarespan-backend/`, remote `https://github.com/awarespan/database.git`. Java 17 / Spring Boot 3.4.1. This is the only application service allowed to connect directly to PostgreSQL. It owns REST APIs, authentication, Flyway migrations, WebSockets, MQTT integration, node enrollment and device credentials. Android and the operator dashboard use this gateway; the edge node synchronizes through its device-facing interfaces.
2. **Edge node and ML runtime** — `node-core-processing/`, remote `https://github.com/awarespan/node-core-processing.git`. Raspberry Pi Node/Python runtime and edge ML pipeline. It is not the unified database backend and must not become a second direct database client.
3. **Android operator client** — `android-app/`, remote `https://github.com/awarespan/android-app.git`. Talks to the Spring Boot gateway; never directly to PostgreSQL, Pi hardware, or MQTT.
4. **Operator web dashboard** — `awarespan-web-dashboard/`. React operator console; talks to the same Spring Boot gateway as Android. GitHub remote: `https://github.com/awarespan/web-app.git` (public repository). Use the `bchbenjamin` GitHub CLI account and personal Git author identity for all commits and pushes.
5. **Public landing site** — `awarespan-site/`, remote `https://github.com/awarespan/awarespan.git`. Public web presence; it is not the operator dashboard and does not directly connect to the backend.
6. **Temporary volunteer camera portal** — `awarespan-portal/`, remote `https://github.com/awarespan/temp_frontend.git`. Temporary browser camera client. Its current contract sends frames to the Pi edge node; it is not the unified database API and does not connect to PostgreSQL.
7. **3D hardware prototype** — `sip-3d-render/`, remote `https://github.com/awarespan/sip-3d-render.git`. Interactive Three.js / React visualization for hardware demonstrations; not a backend or production operator client.
8. **Model registry** — `model-registry/`, private remote `https://github.com/awarespan/model-registry.git`. Release metadata and approved model artifacts only; model binaries are GitHub Release assets, not ordinary Git files.
9. **Academic poster** — `4th_sem_poster/`, remote `https://github.com/awarespan/4th_sem_poster.git`. Separate academic deliverable.

## Development and production boundaries

- Keep all development repositories and worktrees under `/home/bchbenjamin/projects/`.
- `/home/bchbenjamin/node-core-processing` is the live Pi production checkout used by systemd and the auto-updater. Treat it as read-only. Never edit, move, reset, clean, or use it as an OpenCode working directory.
- Deploy through the existing updater only when the owner explicitly requests deployment. Do not restart services or deploy during ordinary development.
- The Oracle VM `awarespan-training` is for AWARESPAN ML training only; do not use it for Coneale or Pi application development.

## Git identity and account ownership

- Git commit author identity for work performed by Benjamin must be `B C H Benjamin <bchbenjamin@gmail.com>` (or the verified GitHub noreply address belonging to `bchbenjamin`). Never author commits as `awarespan`.
- Dashboard repository `awarespan/web-app` is already created. Do not switch to or require the AwareSpan GitHub account; authenticate Git operations as `bchbenjamin` and use Benjamin’s personal Git author identity.
- Do not commit or push unless the owner explicitly authorizes it.

## Preservation and security

- Inspect `git status` before editing. Preserve all existing uncommitted and untracked work; never use destructive reset/clean commands to make a checkout appear tidy.
- Keep each component in its designated repository. Do not create duplicate clones or arbitrary temporary repository directories.
- Do not overwrite `.env`, credentials, signing keystores, or provider configuration. Never copy secrets between AWARESPAN and Coneale projects.
- Never commit or push datasets, private media, model checkpoints, signing keys, or generated build artifacts without explicit owner authorization and rights review.
