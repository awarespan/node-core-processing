# Semester 5: CPU-first preparation and review gates

## Objective
Retain Pi 5 inference and the existing visual detectors. Introduce experimental video-level human-action and canine-behaviour recognition as review-only outputs. No incident escalation or physical warning should be triggered by a new behaviour classifier until separately evaluated and authorized. A person or dog's mere presence is not a threat. Defer the dotted branches (fire, other animals and other human threats).

## Source acquisition register (2026-12-16)

| Candidate | Scope | Status / constraints |
| --- | --- | --- |
| [AIRTlab staged video dataset](https://github.com/airtlab/A-Dataset-for-Automatic-Violence-Detection-in-Videos) | 350 clips, 175 paired actions captured using two cameras; violent and nonviolent examples, including false-positive challenges | Upstream permits research/education. Acquire on an approved CPU data staging workspace; owner approved a Pi-attached external SSD or the newly imaged dedicated AWARESPAN SD card for the prototype pilot, never the existing unrelated boot SD card or Box. Never redistribute raw media or assert commercial rights. Pair same-label, same-ID camera views before splitting. Actor/scene overlap remains a limitation. Cite DOI 10.1016/j.dib.2020.106587. |
| [RWF-2000](https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection) | Surveillance-domain evaluation candidate | Original project removed raw video downloads for privacy; request access and rights from authors; no unofficial mirror. |
| [Canine audiovisual emotions](https://data.mendeley.com/datasets/5g5hg9hrkv/1) | 127 recordings, exploratory only | CC BY-NC-ND; upstream describes clustered labels, not validated behavioural annotations. Do not train or redistribute until appropriate authorization and independent annotation. |
| [K9-Bench](https://ogmenrobotics.github.io/K9Bench/) | Canine action/posture/context benchmark, 907 videos | Research reference; review benchmark terms and media rights separately. Not an aggression classifier training set. |
| Consented local recordings | Representative ordinary/ambiguous canine behaviours and controlled nonviolent human activity | Collect with written consent and welfare-aware protocol. Never provoke animals or stage real violence; use permitted naturally occurring or safely staged material. Record source/session/subject-group IDs, separate subjects and acquisition sessions across splits. |

No dataset files have been acquired or approved for training by this document. Verify the exact dataset revision, source/rights and the annotation quality before use. Do not store personal or raw media in Git. Avoid labels that infer emotion, intent, identity or character. Annotate observable behaviour; keep uncertainty/occlusion as a review disposition, not an invented ground-truth label.

## CPU-only workflow
1. Allocate an isolated CPU data-staging host and storage with enough space. Do not put dataset payloads on Box, the existing unrelated boot disk, or Coneale production VMs. GPU access and credit deadline must be verified on the OCI Console before provisioning. No GPU starts in this phase.
2. Acquire approved media and model weights, record revision, license and SHA-256. Keep protected source metadata offline.
3. Build and audit the local index. For AIRTlab, use the upstream folder structure:

```sh
python -m ml_pipeline.training.prepare_temporal_data index-airtlab \
  --root /path/to/violence-detection-dataset --output /path/to/index.csv
python -m ml_pipeline.training.prepare_temporal_data audit \
  --root /path/to/violence-detection-dataset --index /path/to/index.csv \
  --task human --ffprobe
```

Index fields: path,label,source_id,group_id,split,sha256,rights. For canine data supply a manually reviewed CSV following those fields; do not invent labels from filenames or auto-classification. `group_id` must group shared animals/subjects and recording sessions, and a reviewer must resolve inter-source subject overlap. Audit catches exact duplicates across splits and source group leakage but cannot establish permission, actor independence, near-duplicate separation, correct labels or full-video decode. The optional ffprobe check verifies stream metadata only. Full CPU decode, label review and near-duplicate checks remain required.
4. Implement a clip loader, temporal trainer and prediction adapter with explicit local weights, a CPU dry-run batch, and a fixed validation set. Export to a Pi-compatible inference format and perform CPU-only inference smoke tests on synthetic and consented footage. The existing object-detection runner is not a video trainer; do not enable placeholder profiles.
5. Measure model-independent accuracy baselines and plan held-out evaluation (per-class precision, recall, F1, confusion matrix, false alarms on ordinary behaviour, resource usage, latency and dropped-frame rate). Freeze dataset hashes/splits and baseline configuration before GPU provisioning.
6. Build the web dashboard as a separate authenticated product surface, not a public landing page. Reuse existing backend APIs, node/incident feeds, and policy models; browser never contacts the Pi. Implement node list/status, incident feed/evidence, settings, model readiness/version and responsive layouts. Share policy schema with Android. Display unavailable models distinctly and keep new outputs review-only. Validate permissions and mobile/desktop states on CPU; do not expose test recordings publicly.

## GPU readiness gate (all items must pass)
- [ ] OCI trial balance, quota and exact expiry verified; spending ceiling agreed.
- [ ] Approved datasets acquired, rights and labels reviewed, splits frozen, hashes verified.
- [ ] Local weights and lockfile present; CPU loader and one small training/validation step verified.
- [ ] GPU dependency image prepared on CPU; no training or package installation on production Pi.
- [ ] Storage snapshot and artifact export plan tested; budget stop and interruption/resume verified.
- [ ] Operator review of evaluation protocol and classification limits.

Actual full GPU run is not authorized by this checklist. Launch only after the readiness gate is satisfied and the owner approves. Use a dedicated ephemeral GPU instance, short pilot run first, stop unused compute, export checkpoints and reports before trial expiration. Retain staged artifacts outside Git until their redistribution rights are verified; publish only cleared weights and metrics. Keep previous deployed weights intact.

## Verified on Raspberry Pi 5 — 2026-12-16

The isolated semester-5 worktree uses a frozen MobileNetV3-Small encoder and a GRU head for temporal classification. The bounded CPU pilot accepts a separately reviewed index and local checksum-pinned pretrained weights. For a synthetic, no-download check:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m ml_pipeline.training.temporal_pilot smoke
```

Live Pi results: five dataset-audit tests passed; two synthetic optimizer steps succeeded; cross-entropy losses 0.693803 and 0.693372; output shape 2×2. The production service remained active and no swap was used. This is a training-mechanics check, not a measure of accuracy. No model was deployed and no Oracle resources were provisioned. The external SSD was not enumerated by Linux, so real datasets are still blocked pending the SSD connection. Do not write dataset payloads to the current unrelated SD card. A dedicated newly imaged AWARESPAN SD card is now an approved alternative; see [SD card recovery](SD_CARD_RECOVERY.md).

## Current-card exception (2026-12-16)
The owner subsequently approved using the running SD card for a **small subset only**, because the dedicated card was not detected. Keep at least 4 GiB free; do not download the full dataset. A 12-clip CPU mechanics pilot completed; see [the experiment report](experiments/2026-12-16-human-cpu-pilot/README.md). Previous dedicated-card instructions remain applicable to full acquisition. No experimental model is deployed.

## Expanded temporal experiment (2026-12-16)
The second bounded experiment doubled the audited dataset to 24 clips and
introduced versioned cached frozen-encoder embeddings, preserving the
previous test split. Training mechanics and multi-epoch CPU execution
passed; validation 6/8 correct, but 2/4 ordinary clips were false positives.
See [expanded experiment details](experiments/2026-12-16-human-expanded-cpu-pilot/README.md).
This remains a research model, not a production threat classifier.

## Temporal fine-tuning (2026-12-16)
A six-epoch, cached-feature refinement selected epoch 3, with ordinary
false positives 2 -> 1 but action false negatives 0 -> 1; validation
accuracy stayed 6/8. Both candidate and initial model are retained
locally. See [fine-tuning report](experiments/2026-12-16-human-temporal-finetune/README.md).
Do not deploy; collect better evaluation data before further tuning.
