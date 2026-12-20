# Human action temporal head fine-tuning — 2026-12-16

Ran on physical Raspberry Pi 5 using the existing 24-clip expanded
AIRTlab research subset, same frozen split and pretrained MobileNetV3
feature cache. The initial checkpoint from the expanded CPU experiment
was checked against SHA-256 and the exact source frozen encoder.

The refinement trains only the GRU and classification head, with:
- six bounded epochs, AdamW, learning rate 0.0005, weight decay 0.02
- input embedding dropout 0.15 and label smoothing 0.05
- ordinary/action class weights 1.5/1.0 to explore false-positive reduction
- batch size 4; deterministic seed 42
- selection by balanced clip accuracy, ordinary specificity, then loss,
  including the original checkpoint as epoch zero. This is an experimental
  selection rule, not production safety policy.

## Result: trade-off, not independent improvement

| Metric | Initial checkpoint | Selected epoch 3 |
|---|---:|---:|
| Clip validation accuracy | 6/8 (75%) | 6/8 (75%) |
| Ordinary correctly classified | 2/4 | 3/4 |
| Action correctly classified | 4/4 | 3/4 |
| Ordinary false positives | 2 | 1 |
| Action false negatives | 0 | 1 |
| Cross-entropy loss | 0.4876 | 0.4127 |
| Group-level accuracy (mean of paired camera logits) | 4/4 | 4/4 |

Group-level results use only four groups and aggregate two matched
camera views; they are not a single-camera or independent field metric.
The candidate cuts one false positive but adds one missed action.
No reliable superiority has been demonstrated. Test clips are held out
from extraction, inference and selection; their hashes were audited.
Neither checkpoint is deployed; neither is suitable for autonomous
response. More diverse data, genuinely independent evaluation and
appropriate rights/annotation review are necessary.

Original state remains available. Candidate checkpoint SHA-256:
1ccc05dbec85c7e2330a5f93ff35bfe20fb64bc2c8b32448a71177df81435535.
Encoder unchanged, no swap, 93 MB total pilot storage, 8.7 GB free,
temperature 57.1 to 58.7 C, node and updater active.
Three additional metric tests passed. No Oracle GPU resources used.
Do not publish the research-derived checkpoint before rights and evaluation
review; the code and numeric report are committed instead.

## Reproduce

Using the same expanded pilot's frozen index, data and feature cache
(see the [expanded experiment](../2026-12-16-human-expanded-cpu-pilot/README.md)):

```sh
DATA="$HOME/Agent/SIP datasets"
PY="$HOME/node-core-processing/.venv/bin/python"
AWARESPAN_CPU_PILOT_APPROVED=true OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 nice -n 15 "$PY" -m ml_pipeline.training.temporal_finetune \
  --task human --root "$DATA/raw/airtlab-expanded/violence-detection-dataset" \
  --index "$DATA/manifests/expanded-human-pilot.csv" \
  --weights "$DATA/weights/mobilenet_v3_small-047dcff4.pth" \
  --weights-sha256 047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f \
  --checkpoint "$DATA/training-runs/expanded-human-pilot-02/pilot.pt" \
  --checkpoint-sha256 15ff2def39522c1edb63df718d43a29d4ac664d3bc46231a2476d8d2b9e48396 \
  --cache "$DATA/processed/temporal-features" \
  --output "$DATA/training-runs/expanded-human-finetune-new" \
  --frames 4 --size 96 --epochs 6
```
