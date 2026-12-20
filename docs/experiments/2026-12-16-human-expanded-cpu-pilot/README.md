# Expanded human-action CPU pilot — 2026-12-16

The physical Raspberry Pi 5 ran a second limited research experiment on the
existing microSD card. 24 staged AIRTlab clips (61,439,264 bytes), 12 paired
actions. All original 12 clips retained their split and exact hashes;
new groups from the smaller-half size range were selected with seed 42
for bounded I/O, not representativeness. Split: train 12, validation 8,
test 4 (unchanged). Independent annotation and subject independence remain
unverified. ffprobe metadata audit passed (113.8 seconds).
No raw media, derived embeddings or learned weights are committed.

## Architecture change

Frozen MobileNetV3-Small encoder -> versioned local embedding cache ->
GRU temporal head. Run bounded feature extraction batches (up to eight
clips); reuse cache keyed by exact source SHA-256, encoder hash,
preprocessing version, frame count and input size. Only train/validation
clips are extracted. Cache files are float32, checked shape and finite
values, and never read with pickle. The original video-to-logits path
and cached classifier path match in synthetic tests.
This makes repeated CPU head experiments much cheaper without changing
production runtime architecture. 12 unit tests passed on the Pi,
including acquisition, data preparation and feature-cache equivalence.

## Reproduce the extraction and training

From the research worktree, use the existing runtime venv, the audited
expanded index and the officially pinned encoder:

```sh
DATA="$HOME/Agent/SIP datasets"
PY="$HOME/node-core-processing/.venv/bin/python"
RAW="$DATA/raw/airtlab-expanded/violence-detection-dataset"
IDX="$DATA/manifests/expanded-human-pilot.csv"
W="$DATA/weights/mobilenet_v3_small-047dcff4.pth"
SHA=047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f
CACHE="$DATA/processed/temporal-features"
# After reviewing the upstream research terms, run bounded batches until
# remaining is zero. Check Pi resource headroom first.
AWARESPAN_CPU_PILOT_APPROVED=true OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 nice -n 15 "$PY" -m ml_pipeline.training.temporal_features \
  --task human --root "$RAW" --index "$IDX" --weights "$W" \
  --weights-sha256 "$SHA" --cache "$CACHE" --frames 4 --size 96 --limit 8

AWARESPAN_CPU_PILOT_APPROVED=true OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 nice -n 15 "$PY" -m ml_pipeline.training.temporal_pilot pilot \
  --task human --root "$RAW" --index "$IDX" --weights "$W" \
  --weights-sha256 "$SHA" --feature-cache "$CACHE" \
  --epochs 6 --samples-per-class 6 --frames 4 --size 96 \
  --output "$DATA/training-runs/expanded-human-pilot-new"
```

The prior frozen split and expanded source selection are recorded in the
versioned experiment metadata. Treat media and features as local only.

## Results (not a field estimate)

| Epoch | Training accuracy | Validation accuracy | Validation loss |
|---:|---:|---:|---:|
| 1 | 50.0% | 50.0% | 0.7649 |
| 2 | 91.7% | 50.0% | 0.7216 |
| 3 | 83.3% | 75.0% | 0.5975 |
| 4 | 100% | 75.0% | 0.5430 |
| 5 | 100% | 75.0% | 0.5298 |
| 6 | 100% | 75.0% | 0.4876 |

Final validation confusion matrix [[2,2],[0,4]] (ordinary, violent):
2/4 ordinary clips falsely classified violent, 4/4 violent clips correctly
classified. Small validation size and expanded validation set prevent a
fair comparison with the previous 50% on four examples. Test remained
untouched. Training reached perfect memorization; further generalization
work matters more than further tuning this tiny set. No field deployment,
no autonomous triggers, no Oracle GPU provisioned.

Local checkpoint SHA-256:
15ff2def39522c1edb63df718d43a29d4ac664d3bc46231a2476d8d2b9e48396.
Storage after run: 89 MB total, 8.7 GB free. RAM 2.5 -> 2.4 GiB available,
zero swap, temperature 54.3 -> 57.1 C. Both AWARESPAN production service
and updater remained active. The learned weights remain local pending
rights and evaluation review.
