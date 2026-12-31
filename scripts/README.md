# Operator scripts

Run scripts from any working directory; each resolves the repository root itself.

## Unified setup wizard

`./scripts/setup.sh` is the supported entrypoint for Raspberry Pi and general Linux hosts. It detects hardware/OS, installs host packages and Python dependencies, creates or migrates the repository-root `.env` from `.env.example`, and optionally enables production REST connectivity and the separate Telegram operator bot. The supported interpreter range is CPython 3.11 or 3.12 (3.11 is the CI baseline); the installer recreates a venv built with another Python minor instead of reusing its ABI. It installs pinned CPU-only PyTorch 2.5.1 / torchvision 0.20.1 first, then uses `--only-binary=:all:` to prevent surprise source builds. Ultralytics 8.2.70 is installed separately with `--no-deps` because AWARESPAN deliberately uses `opencv-python-headless` rather than the GUI `opencv-python` wheel. On a workstation, `--train` installs both `requirements/dev.txt` and `requirements/training.txt`; the latter includes the full runtime stack and the exact pinned dataset/training packages. The generated config includes `ML_TRAINING_ENABLED`, `ML_DATASET_DIR`, `ML_CHECKPOINT_DIR` and `ML_DEPLOYMENT_MANIFEST`. It asks questions by default; use flags for repeatable automation.

| Flag | Meaning |
|---|---|
| `--profile auto|pi|linux` | Detect automatically or force a target profile |
| `--train` / `--no-train` | Install or omit workstation ML training dependencies |
| `--production` / `--no-production` | Enable or disable production backend REST sync |
| `--service` / `--no-service` | Install/start Pi systemd services; Pi profile only |
| `--telegram-bot` / `--no-telegram-bot` | Configure the optional Telegram bot; separate Pi systemd unit when services are enabled |
| `--backend-url URL` | Override the production backend URL |
| `--env-file PATH` | Advanced override for the shared configuration path (default: repository-root `.env`) |
| `--non-interactive` | Disable prompts; only explicitly selected options are enabled |

Secrets are not accepted as command-line arguments. A new node can be installed without a token: its first runtime start generates and logs a persistent installation UUID. An authenticated ADMIN/OPERATOR then requests a 15-minute token bound to that UUID; add the token as `PI_ENROLLMENT_TOKEN` in the private `.env` and restart. If a token has already been issued, automation may export `PI_ENROLLMENT_TOKEN` before setup. The backend returns the node ID and per-node device secret. Existing nodes retain their identity and do not re-enrol. Telegram setup similarly prompts for `BOT_TOKEN` (hidden) and an authorised chat ID; the bot refuses to start without a numeric allowlist.

Examples:

```bash
./scripts/setup.sh
./scripts/setup.sh --profile pi --no-train --production --service
PI_ENROLLMENT_TOKEN="$ONE_TIME_TOKEN" ./scripts/setup.sh --profile linux --production --no-train --non-interactive
./scripts/setup.sh --profile linux --train --no-production
./scripts/setup.sh --profile pi --production --service --telegram-bot
```

The backend assigns each installation a unique node ID and display name during enrollment. `PI_ENROLLMENT_TOKEN` is a first-time-only, 15-minute token bound to the Pi's installation UUID. After enrollment, routine REST requests use the backend-issued per-node secret; existing nodes skip enrollment. MQTT remains separate and requires its own broker configuration.

## Other operator commands

| Script | Purpose | Target |
|---|---|---|
| `status.sh` | Inspect installed services and node health | Raspberry Pi |
| `update.sh` / `rollback.sh` | Manage a deployed node revision | Raspberry Pi |
| `uninstall.sh` | Remove deployed services (optional `--purge`) | Raspberry Pi |
| `evaluation_demo.py` | Run fixture-based local evaluation | Linux workstation |

Specialist tools live under `pi/`, `tools/` and `ml_pipeline/tools/`.

## Test runner

Use `./scripts/test.sh setup` to re-run the isolated setup wizard and dependency-selection tests, or `./scripts/test.sh all` for the full suite. See [`../tests/README.md`](../tests/README.md) and [`../requirements/README.md`](../requirements/README.md) for the test matrix and dependency update policy.

## Shared configuration

All components read the repository-root `.env`, created from `.env.example` and protected with mode `0600`. Do not create a Telegram-specific env file or a second `/etc/awarespan/node.env`; systemd units point to the same root file. `AWARESPAN_ENV_FILE` is available for an explicit path when a process is launched from outside the repository.
