# AWARESPAN ML Recovery Audit — 2026-12-26

## Executive decision

AWARESPAN does not currently have a threat-detection model that is validated for deployment. The existing work is not lost: one human-aggression candidate and several weapon specialists warrant controlled evaluation, while the latest dog-audio auxiliary experiment is invalidated by a label-schema mismatch.

The recovery strategy is to **salvage and independently test existing specialists before starting new training**. The autonomous campaign supervisor is paused. No training, deployment, checkpoint publication, or dataset publication is authorized by this audit.

## Live training host and controls

The dedicated Oracle training VM was checked on 2026-12-26:

- RAM: 31 GiB total; approximately 28 GiB available at inspection.
- Persistent ML volume: approximately 88 GiB free.
- Root filesystem: approximately 89% used; avoid filling it with datasets, caches, or checkpoints.
- No model-training process was active at inspection.
- The long-running `research_autopilot --loop` process was paused with SIGSTOP. Its process and state are preserved. Its internal task ledger is stale and is not evidence of a successful evaluation. Do not resume it until its queue, launcher, completion detection, and evaluation gates are repaired.

All research datasets and model weights remain on the dedicated ML volume. This document contains no media, dataset payloads, model checkpoints, or secrets.

## Candidate assessment

### Human aggression

Existing candidate:

- Run: `human-airtlab-edge-128px-8f-20261222`
- Held-out report: 36 clips across 18 groups.
- Clip-level balanced accuracy: 0.875.
- Group-level balanced accuracy: 0.833.
- Candidate checkpoint SHA-256: 5ecf7fa6416ec13456811412db77958154c40db8aad60eb5c81264839a7464c2.
- Held-out report SHA-256: 31747d38a0f212abf29bdf2192e3410d99ffea5b85a218c56bf168a68b690ab4.
- Test index SHA-256: eb2082612feb138483c85a4fcec672818bc1e7331b4e3d06b721e345ad3d4334.

The report records that the grouped test was evaluated once after validation-based checkpoint selection, with no retuning after the test. Preserve that locked result; do not reuse it for threshold selection or additional training.

This is promising enough to preserve and investigate, but the test sample is too small to establish robust generalization. The groups only keep paired camera views of the same source action together; there are no participant identity labels, and the report records that video metadata was not checked. The manifest explicitly marks the candidate as not participant-independent. Before any further training or promotion, verify recording/source grouping, label quality, subject separation and metadata, then obtain a genuinely separate source/domain test. The task remains a limited physical-aggression proxy, not a comprehensive human-aggression detector and not bus-only violence classification.

### Visible weapon detection

The strongest existing Open Images V6 specialist selected for independent testing was:

- Run: `weapon_open_images_v6_refine2b_20261221`
- Training: 20 epochs; validation mAP@0.50 0.56059 and mAP@0.50:0.95 0.39287.
- Held-out test: 852 images, 767 annotated instances.
- Test precision: 0.677.
- Test recall: 0.519.
- Test mAP@0.50: 0.548.
- Test mAP@0.50:0.95: 0.399.
- Checkpoint SHA-256: 4cf378391188d92bf7039563ffe3c3635d016ea49f688fcc7adfd3f7635212d5.
- Test image+label index SHA-256: 6882798da61d059b11bf29b035b642a9f6425afa92e572d52038c411322ac0ad.
- Evaluation log SHA-256: a1bf8d578193eaa7194fa5eda4430fe078af1279bd7a09788d464ad1bf1fa2c4.
- Fixed-threshold diagnostic at confidence 0.25 / IoU 0.50: 421 true-positive matches, 346 false negatives, and 244 false positives across 852 images.
- 68 images had at least one missed instance; 40 positive images had no correct detection. 22 of the 332 negative images had at least one false detection.
- Error-audit JSON SHA-256: 610a3575578be84b2f281c2ea6d048f1efa8ad623ff806179a7a3774fd863bc1.

The test was run on the dataset's separate registered test split, not on the validation split. The fixed-threshold count above is a descriptive object-matching audit, separate from the PR-derived mAP metrics; it is not a threshold-selection result. Recall is not adequate for safety-critical alerting. The listed errors need manual visual review for small/occluded objects, annotation quality, and confusing negatives, followed by a separate camera/domain test before deciding whether fine-tuning is worthwhile.

A CCTV-adapted non-commercial candidate is not ready for evaluation: its Cam7 test YAML points to a directory that does not exist. Correct the test manifest/path before using that split. The CCTV dataset is CC BY-NC 4.0 and research-only; do not deploy or commercially use that candidate.

The person-occlusion fine-tune reduced validation mAP relative to its base model and should not be promoted. A general weapon run with near-zero mAP should be rejected.

### Dog behaviour and audio

The PRS group28 behaviour experiment covers ordinary behaviours such as eating, lying, sitting, standing, and walking/running. It contains no aggression labels. Its score must not be described as dog-threat detection.

The TigDog checkpoint failed held-out evaluation. Dog pose and VideoMAE components can remain as feature extractors, but neither posture nor vocalization alone establishes aggression.

The Barkopedia-only experiment `unified-av-research-20261224-v1` is invalidated by a confirmed class-vocabulary mismatch:

- The adapter and model define activity classes in different orders.
- The adapter and model define environment classes in different orders.
- The adapter maps `bathroom` to its own class zero, while the model interprets class zero as `indoor (general)`.
- Several source labels are outside the model vocabulary. Some are marked invalid and discarded; there is no documented, reviewed alias policy for the remaining labels.
- The evaluation path writes NaN for evaluation loss rather than calculating it.

Do not resume or fine-tune that checkpoint. First establish one canonical, versioned label vocabulary, explicit reviewed aliases, rejection of unknown labels, and tests proving adapter/model index equality. Recompute all class distributions and baselines after the repair. Environment classification is auxiliary, not a substitute for threat detection.

The source audit also found independent training/evaluation defects:

- The trainer's activity and environment category arrays are ordered differently from the adapter's encoded indices. For example, adapter activity index 0 means alerting to sounds, while the trainer interprets index 0 as rest; adapter environment index 1 means indoor (general), while the trainer interprets index 1 as near window.
- The trainer's train_epoch accumulates per-batch accuracy under a metric named macro_f1, suppresses metric exceptions, and assigns the final batch loss divided by the number of batches instead of accumulating all batch losses.
- evaluate_epoch always returns eval_loss = NaN. Its metric keys are eval_macro_f1, but the early-stopping and final-summary code looks for macro_f1; consequently the expected validation macro-F1/best-epoch tracking is not populated.
- The pipeline takes samples from both the publisher's train and validation folders, then randomly repartitions all those rows into new train/validation/test groups. It therefore does not preserve the supplied validation partition as a locked validation set.
- The two CSVs reuse 500 audio_id strings, but all 500 corresponding train/validation WAV pairs have different SHA-256 hashes. The shared IDs alone do not prove duplicate media; use content/source identity, not the bare ID, for leakage checks.

These issues mean the experiment's own training summary and split construction are not dependable. Fixing only class weights would leave the fundamental defects in place. Keep the old checkpoint quarantined and rebuild the experiment from a corrected data contract.


## Recovery sequence

1. **Freeze autonomous execution.** Keep the campaign supervisor paused. No training until every run has a reviewed configuration, immutable manifest, group-disjoint splits, clear stop conditions, and an evaluation plan.
2. **Salvage human and weapon candidates.** Preserve checkpoints; independently reproduce the human report and inspect the completed weapon test metrics. Record confusion matrices and class/threshold-specific errors.
3. **Repair the audio schema.** Use one canonical source of truth for class names and indices. Add tests for label aliases, unknown labels, distribution counts, and metric computation. Retire the old Barkopedia checkpoint.
4. **Address dog-label scarcity.** Keep pose/ordinary-action components separate from threat labels. Acquire and review dog-threat data with dog/source-group disjoint splits before any threat training.
5. **Run small transfer-learning experiments only where justified.** Prefer pretrained backbones and small task-specific heads. Do not start from scratch or choose epoch counts in advance. Compare against simple baselines and stop when held-out metrics fail to improve.
6. **Promote only independently passing specialists.** Require unseen-source evaluation, precision/recall and confusion analysis, calibration/abstention, and documented rights. Keep uncertain cases explicitly uncertain.

## Git and data-handling policy

- Commit source code, tests, manifests, and documentation; do not commit datasets, video/audio media, model weights, caches, tokens, or other secrets.
- Record SHA-256 checksums for model/data artifacts and test manifests.
- Preserve all pre-existing worktree changes. Stage only reviewed paths.
- Use the personal `bchbenjamin` GitHub identity for publication.
- Research-only and non-commercial restrictions remain attached to affected datasets and candidates. A later commercial product requires a separate rights review and appropriately cleared training data.

## Immediate next gates

- [x] Reproduce and archive the weapon test metrics with checkpoint and test-manifest SHA-256 values.
- [ ] Review weapon false negatives and false positives; no retraining until error analysis is complete.
- [ ] Audit human candidate provenance and source groups; preserve its once-used test set and obtain participant/source-independent external evaluation.
- [ ] Implement and test the canonical Barkopedia taxonomy, correct metric aggregation, and publisher-split preservation before any further audio experiment.
- [ ] Repair or replace the broken CCTV Cam7 test manifest before use.
- [ ] Keep the autopilot disabled until it becomes a review-gated scheduler with reliable process tracking and hard stop conditions.

**Current overall status:** research candidates exist; none is approved for production deployment.
