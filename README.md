# AWARESPAN — Edge Node

AWARESPAN is an edge safety node for media ingestion, visual inference, threat assessment, deterrence control and backend synchronization. Raspberry Pi 5 (64-bit Raspberry Pi OS) is the production target; ordinary Linux workstations can run the same software for development and demonstrations.

## One setup command

Clone the repository, enter it, and run:

```bash
./scripts/setup.sh
```

The setup wizard detects Raspberry Pi hardware versus a general Linux machine and asks whether to install ML training dependencies, connect to the production backend, install Pi system services, and configure the optional Telegram operator bot. The supported interpreter range is CPython 3.11 and 3.12 (CI tests both; 3.11 remains the Pi baseline) with exact package pins. The installer replaces an incompatible existing virtual environment, installs the CPU-only PyTorch 2.5.1 / torchvision 0.20.1 pair first, and refuses source builds. Selecting ML training installs the complete development/test stack plus the dedicated dataset/training packages. All components use the same sectioned root `.env`, created from `.env.example` and protected with mode `0600`. Safe defaults are used: production connectivity, training and Telegram remain off unless selected.

The same choices are available as flags for automation:

```bash
# Raspberry Pi production install (interactive credentials if needed)
./scripts/setup.sh --profile pi --no-train --production --service

# Fedora/Ubuntu workstation, production API enabled, no training
PI_ENROLLMENT_TOKEN="$ONE_TIME_TOKEN" ./scripts/setup.sh --profile linux --production --no-train --non-interactive

# Workstation prepared for ML training, isolated from production
./scripts/setup.sh --profile linux --train --no-production

# Opt in to the separate Telegram operator bot on a Pi
./scripts/setup.sh --profile pi --production --service --telegram-bot
```

Secrets must never be passed as command-line arguments. For a brand-new node, run setup and start the runtime once without a token; it generates a persistent installation UUID and logs it. An authenticated ADMIN/OPERATOR then issues a 15-minute one-time token bound to that UUID through the backend. Add the returned token as `PI_ENROLLMENT_TOKEN` in the private `.env` and restart. The backend issues `PI_NODE_ID` and `PI_DEVICE_SECRET`; do not create or copy an admin password or shared API key onto the Pi. The `.env` is stored with mode `0600`.

See [`scripts/README.md`](scripts/README.md) for all flags and [`docs/EVALUATION_GUIDE.md`](docs/EVALUATION_GUIDE.md) for a workstation demo.

## Run on a Linux workstation

After setup, start the node and its volunteer portal on any supported Linux device:

```bash
./scripts/run-demo.sh
```

The launcher binds both services to all network interfaces, prints the device's LAN addresses, and advertises `awarespan.local` with Avahi when available. Only run one AWARESPAN node on the LAN at a time so that this shared name has one owner. If mDNS is unavailable, use the printed LAN IP. The same launcher works on a laptop and on the Raspberry Pi; the Pi is not a requirement for software validation.

For local-only testing, `http://127.0.0.1:8443/` is also available while the node is running. For phone camera access over Wi-Fi, use HTTPS: run `./scripts/setup-lan-https.sh <LAN-IP>`, install the generated local CA on the phone once, set `VOLUNTEER_GATEWAY_TLS=true` in `.env`, and restart the launcher. The certificate covers both the current LAN IP and `awarespan.local`.

In a second terminal, send webcam frames from the same Linux device:

```bash
.venv/bin/python laptop/stream_client.py --pi-host 127.0.0.1 --pi-port 8766 --camera 0 --fps 8
```

For another LAN device, replace `127.0.0.1` with `awarespan.local` (or the printed LAN IP). Allow TCP ports `8443` and `8766` through the host firewall. Do not expose the runtime directly to the public internet.

A Linux workstation can connect to production REST APIs when explicitly configured. On first boot, the runtime generates and logs a stable installation UUID. An authenticated operator issues a short-lived token bound to that UUID; the Pi consumes it once, and the backend assigns the public node ID/name and a unique device secret. Subsequent REST calls use that per-node credential. Existing nodes skip first-time enrollment. MQTT is a separate integration and requires broker configuration.

## Raspberry Pi production

Use a 64-bit Raspberry Pi OS image whose repositories provide CPython 3.11 (the validated Pi baseline is Raspberry Pi OS Bookworm), complete first boot, clone this repository and run `./scripts/setup.sh`. The Pi profile installs runtime dependencies and can install the production systemd services. It never installs ML training dependencies. See [`docs/RASPBERRY_PI_SETUP.md`](docs/RASPBERRY_PI_SETUP.md).

## Architecture

```text
node_runtime/       Production inference and edge application logic (no training)
node_manager/       Health checks, update orchestration and rollback
shared/             Runtime configuration, event models, logging and utilities
shared/models/      Versioned deployment weights used by Pi and Linux workstations
models/             Deployment manifest, checksums and model registry
pi/                 Raspberry Pi launchers and optional temporary Telegram bot
ml_pipeline/        Workstation-side datasets, training, evaluation and packaging
datasets/           Small committed fixtures/manifests; private datasets stay external
deployment/         Raspberry Pi systemd and sudoers templates
scripts/            Setup wizard and operator commands
laptop/             Webcam sender for Linux workstation demonstrations
static/             Volunteer portal assets
docs/               Project and deployment documentation
```

## Models and ML lifecycle

The committed deployment weights are in `shared/models/`; `models/deployed/manifest.json` declares their paths and SHA-256 checksums. Validate them with:

```bash
.venv/bin/python ml_pipeline/tools/validate_deployment.py --profile pi5_edge
.venv/bin/python ml_pipeline/tools/smoke_test_models.py
```

The smoke test loads the actual weights and performs local inference; it requires the runtime ML dependencies and can be slow on CPU. Training is a separate, explicit workstation workflow. Installing training dependencies does not mean a dataset is ready or a training job is approved. See [`ml_pipeline/README.md`](ml_pipeline/README.md).

## Tests

```bash
./scripts/test.sh all
```

Re-run just the setup/dependency-selection checks with `./scripts/test.sh setup`. See [`tests/README.md`](tests/README.md) for the test-suite layout.

Software tests on a workstation do not verify Pi boot, CSI camera, GPIO, audio hardware, thermal/power behaviour or sustained ARM inference. Those checks require the physical Pi.

## Secrets and local state

The single canonical configuration is the repository-root `.env`, created from [`.env.example`](.env.example) by the setup wizard. It is shared by the node runtime, ML training tools, Telegram operator bot, MQTT and systemd services. Keep `.env` at mode `0600`; it is ignored by Git. Never commit provisioning tokens, device secrets, bot tokens, MQTT credentials, TOTP secrets or SSH credentials. `AWARESPAN_ENV_FILE` can explicitly point a process at that same file when launched outside the repository working directory. Training datasets, caches and run outputs should remain outside Git unless explicitly reviewed for publication.

## Node-hosted volunteer portal

The canonical portal source is [`awarespan/temp_frontend`](https://github.com/awarespan/temp_frontend) on `main`. This repository carries an offline-build snapshot at `web/volunteer-portal/`; `source.json` pins the exact source commit. The node gateway serves its built `static/volunteer/index.html` at `/` and the associated hashed assets from the same directory. Build and sync the snapshot with `scripts/build-volunteer-portal.sh`. The Pi's `VOLUNTEER_PORTAL_STATIC_DIR` must be `static/volunteer`; an empty override is treated as the default path.
