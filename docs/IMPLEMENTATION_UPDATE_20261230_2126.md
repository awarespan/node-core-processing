# AWARESPAN implementation update · 30 December 2026
1. Record R5 completion and compare its saved best with R4 on identical validation frames at 960. Freeze promotion.
2. Investigate the reported chimpanzee person detection. Check local assets, run the deployed person/dog model on evaluation-only Open Images, and keep the reported failure open until the exact frame and model can be replayed. Require unseen animal negatives and retained human recall before changing thresholds.
3. Train compact AirTLab controls on frozen 16-frame embeddings using train only. Compare static, pooled and motion features with fixed regularisation on validation and repeat with shuffled time. No deployment selection from paired camera scores.
4. Verify runtime presence and incident tests. Preserve dog emotion quarantine. Record model hashes, source and limitations.

## Results and decisions
VM baseline 7b320cf003a5b3eb1356665607b9f92ece0f750a plus local runtime changes. 14 focused runtime and fusion tests passed. No live hardware tests. No independent test media. Logs, trained heads, predictions and hashes reside in /home/ubuntu/awarespan/controls-2126.

R5 completed 12 epochs. At 960, confidence 0.25 and IoU 0.50, R4 had 111 TP, 100 FP and 164 FN. R5 best had 93 TP, 70 FP and 182 FN, including zero of 17 small objects. Retain R4 for research comparison only.

On 200 Open Images validation frames, general YOLO at 416 and 0.45 matched 135/212 annotated people and 93/120 dogs. Unmatched predictions require manual verification due to partial annotations. No annotated monkey overlap. Obtain the original chimp frame and model settings. Build a separate primate and ordinary human challenge set, including mixed scenes. Evaluate proposed person verification before changing the person threshold. Preserve labels for other animals and uncertainty. Never train on this evaluation-only benchmark.

AirTLab 274 training clips, 40 validation clips from 20 groups. Four logistic heads on frozen MobileNet features, 16 frames at 160, balanced class weighting, C=1, seed 42. Static 78.30%, mean 94.51%, absolute motion 89.01%, signed half-window difference 31.59% clip balanced accuracy. The mean baseline equals the earlier GRU on this split. Require participant and site separation before selecting a model. No dog threat training on emotion labels.

Reproduction from repository root using Bash

```bash
source /home/ubuntu/awarespan/audit-20261230-1540/env.sh
src=/home/ubuntu/awarespan/controls-2126
export Q=$(mktemp -d /home/ubuntu/awarespan/replay.XXXXXX)
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1
"$P" "$src/train.py"
"$P" "$src/bench.py"
h=2ec0719205dd82f9158790b993ff5e76b0a87a97e8f663061143439de5f3bee4
O="$Q" "$P" "$O/probe.py" "$R/train/weights/best.pt" "$h"
"$P" "$O/score.py" "$Q/$h.jsonl"
"$P" -m pytest tests/test_runtime.py tests/test_fusion.py -q
```
