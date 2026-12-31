# AWARESPAN unified audio research run — 2026-12-23

## Status and scope

This is the first real optimizer run for the unified AWARESPAN multi-task model prototype. It trained the shared audio encoder and five task-specific auxiliary heads on Oracle CPU. It did not train the video encoder, audiovisual fusion layers, person-violence, weapon, or dog-threat heads.

The result is a research baseline only. It is not a threat detector, not a production model, and not eligible for Pi deployment.

## Reproducibility

- Run: unified-audio-research-20261223-v1
- Start: 2026-12-23 16:18:17 UTC
- Completion: 2026-12-23 16:28:35 UTC
- Host: dedicated AWARESPAN Oracle training VM; PyTorch 2.5.1 CPU
- Seed: 20261223
- Optimizer: AdamW, learning rate 0.001, weight decay 0.0001
- Batch size: 32; 4 data-loader workers; 6 CPU threads
- Requested/completed epochs: 6
- Best validation epoch: 5
- Combined records: 13,862 train / 724 validation / 46 test windows
- Run directory: /mnt/awarespan-training-data/runs/awarespan/unified-audio-research-20261223-v1
- Metrics: metrics.jsonl and final_report.json
- Best checkpoint: best_audio_branch.pt
- Checkpoint SHA-256: 23ba5abddfb363627a1c17fb92106c2e0c20b34cdb25dea099f934254f0c5388

## Training sources and label meaning

| Source | Train | Validation | Test | Supervision |
|---|---:|---:|---:|---|
| Barkopedia Dog Activity/Environment | 12,480 | 500 | — | 8 activity classes; 7 mapped environment classes |
| EmotionalCanines | 1,000 | 200 | — | Vocal arousal and valence proxies |
| Dog Play/Pant | 382 | 24 | 46 | Growl sound vs other dog calls inside social-play sessions |

Barkopedia's dataset card declares MIT (the AWARESPAN experiment remains research-only under project policy). EmotionalCanines is CC BY-NC-SA 4.0: non-commercial research only, with attribution and ShareAlike obligations. Dog Play/Pant is conservatively treated as CC BY-NC 4.0 pending resolution of a Zenodo-record/README discrepancy. Its labels describe vocal sounds during social play, not aggression or threat.

Barkopedia reuses clip IDs in separate train and validation directories; those files are not byte-identical. The adapter therefore namespaces IDs by split. The sources do not expose reliable uploader/subject identity for Barkopedia or EmotionalCanines, so subject-level separation cannot be claimed.

## Metrics

The selection score is the arithmetic mean of the five task-level validation balanced accuracies. It peaked at 0.3860 at epoch 5.

| Task | Validation N | Accuracy | Balanced accur
acy | Interpretation |
|---|---:|---:|---:|---|
| Barkopedia activity | 500 | 0.204 | 0.190 | Poor; not fit for use |
| Barkopedia environment | 498 | 0.791 | 0.143 | Collapsed to the dominant class; unusable |
| EmotionalCanines arousal | 200 | 0.485 | 0.486 | Weak auxiliary baseline |
| EmotionalCanines valence | 200 | 0.445 | 0.445 | Weak auxiliary baseline |
| Dog Play/Pant growl sound | 24 | 0.667 | 0.667 | Small validation set |

The 79.1% environment accuracy is misleading: 9,546/12,480 Barkopedia training labels were "indoor (general)", and validation balanced accuracy is exactly 1/7. The model effectively learned the dominant class rather than the environment taxonomy. A class-balanced follow-up run was launched separately as unified-audio-research-20261223-v2-balanced; it must be evaluated on its own results.

The only test partition in v1 is Dog Play/Pant: N=46, accuracy 0.848, balanced accuracy 0.848, macro-F1 0.847. Those windows are from a single held-out dog (dog 02); the validation windows are from dog 06. This is a very small one-subject-per-partition test and is not evidence of generalization across dogs. Barkopedia and EmotionalCanines have no test partition in this run.

## Hard release gates

- No dog-threat or aggression classification was trained.
- No emotion, growl, pose, or ordinary-activity label may be used as a threat verdict.
- The video encoder and AV fusion blocks in this checkpoint are untrained.
- The output is not compatible with the production Pi runtime as a model release.
- No Pi deployment, model promotion, emergency action, or operator-facing threat output is authorized by this experiment.
- Research-derived weights that include NC-restricted material remain research-only.

## FSD50K acquisition — separate, in progress at report time

The official FSD50K metadata and ground-truth tables have been acquired from the public Hugging Face mirror at pinned revision ccf1acaff12f3f4a4c10052dddafbb6d22152c9b. Per-clip rights were inspected before media download. From 40,966 development clips, 39,592 CC0, CC-BY 3.0 and CC-BY-NC 3.0 clips were selected for academic research; 1,374 Sampling+ clips were excluded.

At the last audit on 2026-12-23 16:32 UTC, 958 WAV files (about 570 MB) were present in /mnt/awarespan-training-data/datasets/external/fsd50k-dev-academic-20261223; the bulk transfer process was still active. This is partial acquisition, not a complete download. The acquisition script writes acquisition_report.json only after its expected-count and non-empty-file checks complete. FSD50K labels are multi-label acoustic event labels, not threat labels.

## Code and tests

- Canonical sample/collator with source groups and explicit timestamp alignment: unified_av_data.py
- Shared model and masked task losses: unified_av_multitask.py
- Source adapters: unified_av_audio_sources.py
- v1 executable: train_unified_audio_research.py
- v2 class-balanced executable: train_unified_audio_research_balanced.py
- Focused tests: tests/test_unified_av_data.py, tests/test_unified_av_multitask.py

The focused suite passed 8 tests after adding explicit AV alignment gating. AV loss is suppressed if av_aligned is absent or false; audio-only training skips the video encoder. This tests the research scaffolding, not real-time Pi operation.

## Next work

1. Finish FSD50K acquisition and verify all file hashes/counts; retain per-clip licence metadata and official train/validation labels.
2. Evaluate v2 class-balanced results and compare class-level confusion, not only raw accuracy.
3. Build FSD50K as a multi-label BCE audio-event head; do not force multi-label clips into a single class.
4. Add stronger independent dog audio/video sources and correctly synchronized human violence AV sources.
5. Train video-only and truly aligned AV heads only after source/session-level splits and rights checks.
6. Benchmark and independently evaluate before any runtime integration or Pi promotion.
