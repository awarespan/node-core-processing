# AWARESPAN evaluation guide

AWARESPAN can run the same `node_runtime` software on a Raspberry Pi production node or a general Linux workstation. A workstation can also be explicitly configured to send REST incidents to the production backend for an end-to-end demonstration. The supported software baseline is CPython 3.11 or 3.12 with exact dependency pins and CPU-only PyTorch.

## 1. Prepare a Linux workstation

```bash
./scripts/setup.sh --profile linux
```

The wizard asks whether to install ML training dependencies and whether to connect to production. For an isolated demo, answer no to production. To demonstrate production REST synchronization, answer yes and provide the backend `one-time node provisioning token` when prompted. The backend assigns the public node ID and display name during enrollment. Each installation keeps a private installation UUID locally so re-enrollment is idempotent.

The same configuration can be selected without prompts:

```bash
PI_ENROLLMENT_TOKEN="$ONE_TIME_TOKEN" ./scripts/setup.sh --profile linux --production --no-train --non-interactive
```

Configuration is stored in the repository-root `.env` with mode `0600`, shared by every component and ignored by Git. For a new node, first start the runtime without a token and copy its logged installation UUID. An authenticated operator issues a 15-minute token bound to that UUID; put it in `PI_ENROLLMENT_TOKEN` and restart. The backend returns the node ID and per-node secret. MQTT is independent and is not enabled merely by selecting production REST.

## 2. Verify and start the node

```bash
.venv/bin/python ml_pipeline/tools/validate_deployment.py --profile pi5_edge
.venv/bin/python ml_pipeline/tools/smoke_test_models.py
.venv/bin/python -m pytest -q
```

Start terminal 1:

```bash
AWARESPAN_ENV_FILE="$PWD/.env" .venv/bin/python -m node_runtime.main --host 127.0.0.1 --port 8766
```

Start terminal 2:

```bash
.venv/bin/python laptop/stream_client.py --pi-host 127.0.0.1 --pi-port 8766 --camera 0 --fps 8
```

For a phone or another LAN client, bind the runtime to `0.0.0.0`, open the port only on the trusted LAN, and connect to the workstation's LAN IP. Do not expose the runtime directly to the public internet.

## 3. Production backend demonstration

For first-time production REST provisioning, the runtime first generates and logs a persistent installation UUID. An authenticated operator creates a short-lived token bound to that UUID; the Pi consumes it once and persists the backend-issued node ID and per-node secret in `.env`. Subsequent requests use the per-node credential and do not re-enrol. Confirm the new node appears in the backend after an actual incident is sent. Do not share provisioning tokens in screenshots, logs or terminal recordings.

A successful REST API sync does not imply MQTT is connected. MQTT needs its own broker URL, credentials and per-node authentication configuration. It also does not validate Pi-specific hardware.

## 4. Raspberry Pi production

When the Pi is available, run the same setup wizard using the Pi profile:

```bash
./scripts/setup.sh --profile pi
```

See [`RASPBERRY_PI_SETUP.md`](RASPBERRY_PI_SETUP.md) for first boot and hardware acceptance.

## 5. What a workstation can and cannot prove

A Linux workstation can demonstrate application startup, local model loading/inference, webcam ingestion, threat assessment, local queueing and explicitly configured production REST synchronization.

It cannot prove Pi boot firmware, ARM64 package compatibility, CSI camera operation, Pi GPIO, `vcgencmd` power monitoring, speaker hardware, Pi thermal behaviour or sustained Pi inference performance. Label those checks as pending until tested on the physical Pi. Keep speaker/siren/deterrence disabled on a workstation.
