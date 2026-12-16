# Dedicated AWARESPAN SD card recovery

Status: preparation only, 2026-12-16. The attached old SIP card was not
enumerated by Linux; no claim is made that its unique files were recovered.
Do not reimage a card containing irreplaceable files until it has been read
and backed up. The current running card was backed up locally separately:
268 files (25,885,979 bytes), including both production weights, model
manifests, small dataset files and a per-file SHA-256 backup manifest.
Keep this backup on the current card; never flash that card inadvertently.

## 1. Fresh card and production runtime

Use Raspberry Pi Imager with Raspberry Pi OS Desktop 64-bit Bookworm
(CPython 3.11; 3.12 supported). Select the actual SIP card by its capacity
and identity, not the running card. Configure SSH, Wi-Fi, time zone and
the intended account (bchbenjamin on the current Pi); use fresh credentials.
Complete first boot on the physical Pi. Verify the disk identity with
`lsblk -o NAME,SIZE,FSTYPE,UUID,MOUNTPOINTS` before any dataset download.
The production previous main revision a7bb402 is safely available on GitHub.

Clone the latest main, keeping this checkout on main for the updater:

```sh
git clone --branch main https://github.com/awarespan/node-core-processing.git
cd node-core-processing
./scripts/setup.sh --profile pi --no-train --production --service
./scripts/status.sh
.venv/bin/python ml_pipeline/tools/validate_deployment.py --profile pi5_edge
systemctl is-enabled awarespan-node.service awarespan-updater.timer
systemctl is-active awarespan-node.service awarespan-updater.timer
```

The installer privately prompts for the existing backend device enrollment
key. Do not copy VENV binaries, clone SSH keys or commit .env files. A fresh
installation enrolls independently; only restore a previous node identity
via an explicitly verified and authorized private configuration backup.
The existing systemd updater interval is two minutes. Do not run a second
node runtime manually on the same ports. Test actual camera and backend
heartbeat/incident delivery before calling the card ready.

The two runtime weights are already tracked on main; expected SHA-256:
- yolov8n.pt: f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36
- yolov8n_best_weapon.pt: e817da6a6bd08861095bf456f10bbad19dc3eda46669282fc266ddc47dca3e34

## 2. Separate CPU research checkout

From the production repo, fetch the experimental branch and create a
separate worktree without changing the main runtime checkout:

```sh
git fetch origin semester5/cpu-prep-a7bb402
git worktree add --detach "$HOME/awarespan-sem5" FETCH_HEAD
cd "$HOME/awarespan-sem5"
```

Use the existing pinned runtime venv for the bounded pilot, not the
workstation-only --train installer option. Never enable ML_TRAINING_ENABLED
in the production config. The pilot writes only to explicitly selected
storage. Run it outside live operation if CPU or memory contention occurs.

## 3. Dataset acquisition ONLY on the new dedicated card

The owner approved storing training data on the newly imaged AWARESPAN
SD card. The other running card and any unrelated disk are excluded.
Use the external storage root below only after verifying the new card
identity and UUID. The pinned source provides videos for research and
education; cite the study DOI 10.1016/j.dib.2020.106587. Do not redistribute
raw media. Read the upstream README and review the dataset before training.

```sh
DATA="$HOME/Agent/SIP datasets"
python3 -m ml_pipeline.training.acquire_airtlab --root "$DATA"
# Replace VERIFIED_UUID with the verified NEW dedicated card filesystem UUID.
# Review the upstream terms before using --accept-research-terms.
python3 -m ml_pipeline.training.acquire_airtlab --root "$DATA" \
  --filesystem-uuid VERIFIED_UUID --download --accept-research-terms
```

The default pilot is 32 clips (8 paired acts per class, 94,943,476 bytes).
Add --all for 350 clips (1,100,846,444 bytes). Re-run the same command to
continue: each existing blob is verified and skipped. Bad existing files
are reported, not overwritten. A 4 GiB free-space reserve is enforced.
The same download command obtains the official 10.3 MB pretrained encoder and verifies its complete SHA-256. Do not run acquisition or training on the current card.

## 4. Prepare and audit the data

```sh
PY="$HOME/node-core-processing/.venv/bin/python"
RAW="$DATA/raw/airtlab/violence-detection-dataset"
INDEX="$DATA/manifests/human-pilot.csv"
"$PY" -m ml_pipeline.training.prepare_temporal_data index-airtlab \
  --root "$RAW" --output "$INDEX"
"$PY" -m ml_pipeline.training.prepare_temporal_data audit \
  --root "$RAW" --index "$INDEX" --task human --ffprobe
```

Install FFmpeg using the system package manager if ffprobe is absent.
Review media rights, labels and split leakage; metadata checks do not
prove consent, subject independence, annotation quality or accuracy.
Keep the pilot index frozen in its own dataset snapshot; if acquiring the
full set later, build a new index, never silently overwrite the pilot.

## 5. CPU pilot (no GPU)

The acquisition command downloads ImageNet MobileNetV3-Small from torchvision's official source, https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth, into the dedicated weights directory. The complete SHA-256 was independently verified against the streamed official file on the Pi without retaining a local copy.
Only after the dataset is reviewed and approved for this academic pilot,
run a single bounded experiment with the production runtime not under
load. Check available RAM and temperatures before starting.

```sh
WEIGHTS="$DATA/weights/mobilenet_v3_small-047dcff4.pth"
SHA="$(sha256sum "$WEIGHTS" | cut -d' ' -f1)"
test "$SHA" = 047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f || exit 1
AWARESPAN_CPU_PILOT_APPROVED=true OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 nice -n 15 "$PY" -m ml_pipeline.training.temporal_pilot pilot \
  --task human --root "$RAW" --index "$INDEX" --weights "$WEIGHTS" \
  --weights-sha256 "$SHA" --output "$DATA/training-runs/human-pilot-01" \
  --epochs 1 --samples-per-class 4 --frames 4 --size 96
```

The candidate remains review-only. Do not promote it into the runtime,
or trigger autonomous deterrence, based on this pilot. Canine behaviour
datasets still require suitable rights and reviewed labels. No Oracle GPU
resources until CPU results and the readiness gate are reviewed.

## Current-card exception (2026-12-16)
The owner subsequently approved using the running SD card for a **small subset only**, because the dedicated card was not detected. Keep at least 4 GiB free; do not download the full dataset. A 12-clip CPU mechanics pilot completed; see [the experiment report](experiments/2026-12-16-human-cpu-pilot/README.md). Previous dedicated-card instructions remain applicable to full acquisition. No experimental model is deployed.
