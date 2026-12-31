# AWARESPAN implementation update — 30 December 2026

This is a research and engineering record, not a production-readiness statement.

## Work performed

1. Compared weapon detector R4 and R5 on the same 960px validation configuration; retained R4 only as a research comparator.
2. Investigated person/dog detection behaviour on 200 Open Images validation frames, including incomplete annotation coverage and a reported primate false-positive lead.
3. Compared static and temporal feature baselines on AirTLab using frozen 16-frame MobileNet embeddings.
4. Reviewed edge-runtime readiness, inference failure handling, and offline incident persistence.

## Results and limitations

- **R4:** 111 true positives, 100 false positives and 164 false negatives at 960px, confidence 0.25 and IoU 0.50.
- **R5 best:** 93 true positives, 70 false positives and 182 false negatives, including zero detections for 17 small objects. R5 was not selected.
- **General person/dog model:** on 200 Open Images validation frames at 416px/confidence 0.45, it matched 135/212 annotated people and 93/120 annotated dogs. Partial annotations mean unmatched detections require manual review; these figures are not field recall.
- **AirTLab:** 274 training clips and 40 validation clips from 20 groups. Four logistic heads on frozen MobileNet features (16 frames at 160px, balanced class weights, C=1, seed 42) produced clip-balanced accuracy of 78.30% for static features, 94.51% for mean-pooled features, 89.01% for absolute motion and 31.59% for signed half-window difference.
- The mean-pooled baseline matched the earlier GRU on this split. Participant/site separation is still required before model selection.

## Operational boundary

No live hardware test or independent test-media evaluation was performed. The provisional person/weapon spatial-association rule is for operator review only. It does not establish possession, intent, attack or aggression. Dog presence and dog behaviour candidates are not production threat classifications.

The ONNX general detector is separately archived in the private model registry. The active main manifest remains pointed at the repository-tracked general checkpoint so a clean installation and CI runner can reproduce the deployed file without depending on a user-local cache.

Training logs, heads, predictions and hashes remain in the separate training workspace under /home/ubuntu/awarespan/controls-2126; no training-media files or research checkpoint binaries are included in this repository.
