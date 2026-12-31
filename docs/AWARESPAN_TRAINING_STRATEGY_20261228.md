# AWARESPAN — Multi-Branch Training Strategy
**Canonical revision:** 2026-12-28

This is the current training-strategy authority. It supplements docs/AWARESPAN_ACTIVE_TRAINING_SCOPE.md, ml_pipeline/training/UNIFIED_AV_TRAINING_PLAN_20261223.md, dataset manifests and per-run reports. For run status, prefer the newest hash-verified report and verify actual process/service state.

## 1. Product objective and hierarchy

AWARESPAN is a safety-awareness system, not a collection of unrelated accuracy demos. Detect observable entities/events, preserve uncertainty and support useful awareness decisions. Do not infer intent, anger, guilt or danger from appearance alone.

- Detection
  - Person: presence/tracking; physical aggression/altercation; other human threats (future task-specific heads).
  - Weapons: visible weapon presence/localisation; separately evaluated partial-occlusion robustness.
  - Animal -> Dog: presence/tracking; observable behaviour and interaction context; threat / not-threat / uncertain assessment only when evidence supports it.
  - Other animals and hazards: future branches.

Person presence is not aggression. Dog presence is not dog threat. A growl, bark, stare, fearful expression or pose alone is not a threat verdict. A person being present, shouting, running or holding an object is not automatically aggression. Support UNCERTAIN, INSUFFICIENT_EVIDENCE, PARTIAL and NO_DECISION.

## 2. Strategy: staged specialists, then controlled multi-task fusion

Do not force all labels into one monolithic classifier. First qualify specialist branches because their datasets, labels, temporal scales and failure modes differ. Reuse encoders/features where justified, but retain separate task heads, label masks, metrics and release gates.

### Stage A — Presence and localisation

Train/evaluate independent object-detection heads for person presence, dog presence and weapon presence/localisation. Use verified boxes, explicit class mappings and source-aware splits. Presence detection is separate from behaviour classification.

For weapons, preserve the distinction between generic weapon and firearm/blade subclasses. Never map one generic weapon label to both gun and knife. Current CCTV adaptation is a generic visible-weapon candidate, not a concealment classifier.

### Stage B — Temporal specialist behaviour models

Use the portable-video architecture as the first reproducible temporal baseline:
- MobileNetV3-Small visual backbone + GRU temporal head.
- 16 ordered frames per clip as primary experiment; 8-frame variants only as controlled ablations.
- Initially freeze the backbone and train the temporal head; selectively unfreeze final backbone blocks only when validation supports it.
- 30 epochs is a research budget ceiling, not a target. Use early stopping, validation-selected checkpoints and per-epoch recovery checkpoints.
- Every experiment gets a new run directory. Never overwrite deployed weights or earlier candidates.
- Compare frame/feature base
lines. VideoMAE and pose/keypoint features are auxiliary alternatives/ablations, not automatic replacements.

**Person branch:** model observable physical aggression/altercation over time. AirTLab violent/non-violent is only a physical-violence proxy, not a complete aggression ontology. Its historical test is consumed; never reuse it for tuning. The next meaningful acceptance run needs rights-cleared, participant-independent, source/event-disjoint footage and difficult benign negatives. Bus Violence is not the target dataset.

**Dog branch:** train from temporally labelled ethological behaviours and interaction context. Positive cues may include timestamped stiffening, sustained threat display, growl/snarl, lunge, snap or bite. Negatives must include reviewed relaxed behaviour, avoidance, appeasement, routine play, feeding, petting and ordinary movement. Keep dog action, human action, interaction context and outcome distinct. Do not relabel ordinary behaviour, facial emotion or play growls as aggression. Do not train the threat head until source video, dog identity/event grouping, annotation codebook, licence and temporal labels pass review.

Dog presence can proceed independently using box-labelled dog images/video. It is a useful application but must be reported as DOG_PRESENT, never DOG_THREAT.

### Stage C — Audio as separately supervised auxiliary branch

Audio models may detect bark, growl, scream, shouting, gunshot, glass break or alarm only where their own dataset/labels support those events. A growl detector is not a dog aggression detector. Audio-only and video-only samples train their own encoders/heads; missing modalities use masks, never fabricated pairs.

### Stage D — Controlled multi-task / audio-visual learning

After specialist baselines and data contracts are reliable, use a shared harness with separate modality encoders and task heads:
- Visual: person presence, dog presence, weapon localisation, human temporal aggression, dog temporal behaviour/threat.
- Audio: supported acoustic events.
- Optional fusion: only synchronized audio/video windows from the same source and event.

Canonical samples carry dataset ID, source/session/video ID, person/dog identity where legitimately available, camera/domain, timestamps, split, rights class, labels, label masks and modality-presence flags. Split by source video/session, person, dog and camera BEFORE extracting frames or overlapping windows. No source group may leak across train/validation/test.

Use balanced task/domain batches and compute only losses for labels actually present. Track per-task sample counts, sampler balance, class weights, difficult negatives, modality dropout and source/domain mix. Do not let a large easy dataset drown out a safety-critical branch. Fusion requires same-source timestamp alignment and bounded buffers; missing/misaligned audio-video produces partial/no-decision semantics.

## 3. Dataset strategy and rights gates

Classify each source:
- READY: media exi
sts locally; licence/permission covers intended research; labels/grouping audited; every manifest row resolves to a file.
- RESEARCH-ONLY / LIMITED: use only within documented academic/non-commercial terms; no redistribution, commercial deployment or Pi promotion is inferred.
- CANDIDATE / ACCESS REQUEST: metadata/paper exists but media, permission or labels are unavailable.
- BLOCKED / EXCLUDED: no training until the issue is resolved.

Record source URL/DOI, licence text/version, attribution, permission evidence, media hashes, label provenance, subject/source grouping, exclusions and intended-use limits. A paper or dataset-card licence does not automatically relicense third-party video. Do not scrape mirrors or bypass access controls. Future commercial use requires a separately cleared corpus and retraining plan.

| Source | Valid use | Not valid evidence for |
|---|---|---|
| AirTLab | Human physical-violence temporal proxy | Participant-independent general aggression |
| PRS Group28 dog annotations | Ordinary dog behaviour / benign interaction auxiliary work where source rights allow | Dog threat labels |
| Dog Play/Pant | Growl acoustic-event research | Dog aggression/threat |
| DVIDS controlled working-dog footage | Separate working-dog domain after segmentation/annotation | General household-dog negatives or unreviewed threat labels |
| InterPet4D selected clips | Non-commercial benign interaction context | General threat labels |
| Open Images V6 person/dog boxes | Person/dog presence | Aggression or dog threat |
| Open Images V6 weapon boxes | Generic weapon localisation | Concealment intent or guaranteed CCTV performance |
| Seville Mock Attack CCTV | Real-CCTV weapon-domain research with recording-group splits | Concealment labels absent from annotations |
| Simuletic CCTV | Synthetic small-object/occlusion ablation | Real-camera performance |
| VID / UFSD and other gated human corpora | Candidate pending rights, access and participant-group audit | Training-ready data before permission |

## 4. Evaluation — no accuracy-only promotion

Keep an untouched final test set. Use validation for checkpoint selection and threshold development only. Never tune against test data. Report:
- Per-class precision, recall, F1, macro-F1, balanced accuracy, PR-AUC and calibration.
- Confusion matrices, abstention coverage and reviewed false-positive/false-negative examples.
- Event-level precision/recall, temporal localisation and time-to-detection for video.
- False alarms per camera-hour.
- Subject-, dog-, source-video-, event- and camera-disjoint results where IDs exist.
- Slices for small/distant objects, partial occlusion, motion blur, lighting, day/night, indoor/outdoor, camera domain and crowded scenes.
- CPU latency, RAM, throughput, dropped frames and eventual edge thermal/power behaviour.

Small validation sets, source-group splits without participant IDs, and same-source cross-dog tests are limited evidence. Audio growl recall, ordinary-dog b
ehaviour accuracy, dog-presence mAP and weapon mAP are never dog-threat or human-aggression performance.

## 5. Compute, orchestration and artifacts

- Train only on the dedicated standalone AWARESPAN Oracle VM and persistent volume. Never use it for Coneale. Raspberry Pi is an eventual inference target, not the training host.
- Run eligible independent branches in parallel only when CPU/RAM/disk allow; otherwise use a fair sequential queue. Track human, dog, presence and weapon status separately.
- A supervisor/monitor is not a trainer. A heartbeat, queued job or active service does not count as training. Verify live trainer PID, CPU activity, log progress, epoch/checkpoint updates and monitor discovery.
- Every run records immutable config, seed, source-manifest hashes, code revision, rights summary, logs, epoch checkpoints, best/last weights, metrics and machine-readable report. Resume only from a verified checkpoint and matching manifest/config.
- Never delete datasets/checkpoints to make room without review. Never push datasets, raw media or weights to GitHub by default. Keep research candidates separate from deployment directories.
- No automatic promotion or Pi deployment. Promotion requires explicit owner approval.

## 6. Verified branch status — 2026-12-28

### Person presence
An earlier Open Images V6 validation-only baseline used 220 images (120 positive, 100 verified negatives): precision 0.713, recall 0.607, mAP50 0.614, mAP50-95 0.457. Presence only, not aggression. A broader train/validation/test-capable detector still needs manifest/file-coverage and split verification.

### Dog presence
An earlier Open Images V6 validation-only baseline used 183 images (120 positive, 63 verified negatives): precision 0.907, recall 0.809, mAP50 0.917, mAP50-95 0.818. Presence only, not threat. Expand and verify train/validation coverage and camera-domain evaluation.

### Human aggression
The AirTLab temporal candidate completed 21 epochs, selecting epoch 13. Its one-time test was 36 clips / 18 source-action groups; group balanced accuracy was 0.875. Participant identity metadata is absent, so it is not participant-independent. Test is consumed. New participant-independent, rights-cleared footage remains the key gap. No human-aggression trainer was active at last process audit.

### Dog behaviour / threat
The PRS ordinary-behaviour TCN completed 27 epochs; held-out balanced accuracy was about 0.623. It is not a threat model. PRS interaction labels are benign context only. Growl audio models detect acoustic events, not threat. Actual dog-threat training remains blocked pending rights-cleared, temporally labelled ethological video and dog/event-disjoint evaluation. Dog presence is separate and must not wait for threat-media acquisition.

### Weapon detector
Run weapon-cctv-domain-adapt-r2-20261227 completed 24 epochs from the Open Images V6 refinement checkpoint, using 8,652 train and 658 validation images. Cam7 was reserved as test and not accessed.
 Validation:
- Baseline: precision 0.439, recall 0.168, mAP50 0.162, mAP50-95 0.072.
- CCTV candidate: precision 0.408, recall 0.296, mAP50 0.298, mAP50-95 0.160.

Candidate improves recall/mAP on this validation mix but has lower precision. Cam7 test files are absent locally, so no held-out-camera result exists. The run is complete; its systemd service is inactive after normal process exit, not currently training. Candidate SHA-256: 22e1fb9e7729308d65d18e7b2bbcfafe3e5dffd3ebd1a0dd8a04f39aff02535e. CCTV source is CC BY-NC 4.0: research-only, not commercially usable or deployable on that basis.

## 7. Immediate execution priorities

1. **Person and dog presence:** qualify local box-labelled assets and rights; train/evaluate separate presence branches with group-aware splits. Do not call this threat recognition.
2. **Human aggression:** prepare a new temporal run only when participant-independent, rights-cleared footage is available. Preserve AirTLab proxy; do not reopen its consumed test.
3. **Dog threat:** pursue author-access routes (Meints dog-behaviour stimuli; Cimarelli controlled approach/response footage; Free-ranging Dog Behavioural Dynamics at Seasonal Fairs; Dog Clip) and already acquired DVIDS working-dog media. Request permission, codebooks and event-level labels. Keep working-dog and domestic-dog domains separate.
4. **Weapons:** preserve candidate; retrieve/verify Cam7 only through an authorised route, then perform final camera-held-out evaluation. Design a separate occlusion-aware phase from audited IsOccluded/person-overlap labels. Do not claim fully concealed-weapon detection.
5. **Multi-task AV:** finish canonical manifest/collator/task-mask contracts, then smoke-test each eligible branch before joint training. Joint training must not delay presence or temporal specialist work.

## 8. Definition of done

A branch is not complete because a script ran or checkpoint exists. It is complete only when its intended task has rights-cleared or explicitly bounded data, audited labels and source-disjoint splits, reproducible training, untouched independent evaluation, documented errors/uncertainty, edge-resource benchmark and explicit release decision. Presence, behaviour, threat assessment and multimodal fusion are distinct deliverables.


## 9. Execution update — 2026-12-28

### Dog presence candidate (already trained)
A separate dog-pose model can also serve as a dog-presence detector through its bounding-box head:
- Run: /mnt/awarespan-training-data/runs/awarespan/dog-pose/dog-pose-research-expansion-r2-20261222
- 30 epochs on the Ultralytics Dog-Pose / StanfordExtra subset (6,773 train / 1,703 validation images).
- Validation box metrics: precision 0.95579, recall 0.97739, mAP50 0.98697, mAP50-95 0.88617.
- Keypoint metrics are lower and must be assessed separately; presence metrics do not establish threat recognition.
- Rights: research-only due to Stanford Dogs source images; no redistribution and no commercial deployment.
- Treat this as a trained dog-presence research candidate, not a deployed model. It has since received cross-source validation on the separate Open Images dog subset (results recorded below); representative camera-footage evaluation remains outstanding.

### Human aggression 16-frame refit (completed train/validation experiment)
A new research-only refit was started on 2026-12-28:
- Service: awarespan-human-aggression-16f160.service
- Script: /mnt/awarespan-training-data/artifacts/experiments/train_human_aggression_16f160.py
- Run: /mnt/awarespan-training-data/runs/awarespan/human-airtlab-trainval-16f160-20261228-r1
- Architecture: frozen MobileNetV3-Small features + GRU(64) + 2-class head; 16 frames at 160px.
- Data: 274 train / 40 validation clips, group-disjoint; maximum 30 epochs, early stopping, atomic best/last checkpoint each epoch and resume support.
- Test media is not opened. This is still the AirTLab physical-violence proxy and is not participant-independent. It is a new research candidate, not a completed general human-threat model.
### Person-presence data audit
The locally acquired Open Images weapon-context subset was checked for person annotations and image-level verification:
- Train: 7,380 local images; 4,241 Person boxes across 1,720 images; image-level Person labels include 2,814 positive and 268 verified-negative images.
- Validation: 292 local images; 113 Person boxes across 69 images; 79 positive and 5 verified-negative images.
- The validation negative count is too small for a credible person-detector false-alarm estimate, and the image selection is biased toward weapon-context imagery. Do not present this as a general person detector training corpus.
- Existing COCO-pretrained person-presence baseline remains the usable starting point (220-image validation-only benchmark: precision 0.713, recall 0.607, mAP50 0.614). A broader, person-focused, rights-cleared dataset is required before fine-tuning a dedicated person detector.

### High-priority dog-threat data-access lead: pre-bite behaviour study
Owczarczak-Garstecka et al., Scientific Reports (2018), DOI 10.1038/s41598-018-25671-7, is unusually relevant to the dog-threat branch. The study reviewed 143 dog-bite videos and coded pre-bite human/dog behaviour in 56 videos, using 3-second scan intervals. Its ethograms include observable posture, body carriage, stiffening, snapping, vocalisation, movement and human-dog contact/context. Supplementary datasets and ethogram documents are available with the CC BY 4.0 article.

**Critical rights boundary:** the article's CC BY 4.0 licence covers the article and included material, not automatically the underlying third-party YouTube videos. The paper explicitly sourced videos from YouTube. Treat its supplementary tables/codebook as usable with attribution, but request the video IDs, annotation mapping and explicit author guidance/permission for research use of the underlying footage. Do not scrape or rehost videos based on the paper alone. This is a high-priority author-access lead, not a ready-to-train media corpus.

### DogEmo / Dog Clip auxiliary source boundary
The Dog Clip study describes 100 videos in five emotion classes (fear, frustration, happiness, positive anticipation and relaxation). The original Dog Clip videos and transformations are not publicly released due to copyright and are available only by reasonable request to the authors. Some segmented/derived Harvard Dataverse releases are CC BY-SA 4.0, but their exact modality and files must be checked individually. Fear/frustration labels are not dog-threat labels; they may only be auxiliary behaviour/emotion evidence after rights and provenance review.

### Human 16-frame refit — completed train/validation experiment
The new refit completed successfully and early-stopped after epoch 11 (patience 8); best checkpoint was epoch 3:
- Best validation group-balanced accuracy: 0.96154 on 20 source-action groups.
- Best epoch group confusion matrix: 7 ordinary groups correctly classified, 13 physical-violence groups with 12 correct and 1 missed.
- Best checkpoint SHA-256: e5930023429f20f87787dfda26a7e06c679af613b93c2ebd8463823542b396c7.
- Report: /mnt/awarespan-training-data/runs/awarespan/human-airtlab-trainval-16f160-20261228-r1/report.json
- The service exited successfully (ExecMainStatus=0, NRestarts=0); it is not currently running.
- This is validation performance only on a small AirTLab proxy set. It is not participant-independent, does not establish general threat detection and has no new test result. The historical test was not accessed.

### Dog presence — cross-source validation
The StanfordExtra dog-pose checkpoint was evaluated on the separate 183-image Open Images dog benchmark (120 positive images, 63 negative images, 132 boxes). This is cross-source validation, not a final test:
- StanfordExtra dog-pose box head: AP50 0.7994; at confidence 0.25, precision 0.6458 and recall 0.9394 (TP 124, FP 68, FN 8).
- COCO YOLOv8n baseline on the same benchmark: AP50 0.8394; at confidence 0.25, precision 0.7273 and recall 0.8485 (TP 112, FP 42, FN 20).
- The pose model is more recall-heavy but generates more false positives and has lower AP50 on this external source. Keep both as research candidates; do not automatically promote either. Threshold selection and a separate camera-domain test remain necessary.
- Machine-readable report: /mnt/awarespan-training-data/artifacts/ml-evaluations/dog-presence-cross-source-openimages-20261228.json

### Next training gate — 2026-12-28
- No trainer was active at the latest process/service inspection. The monitor and research supervisor are not trainers.
- The completed human run is train/validation-only; do not use its consumed historical test split for tuning.
- The dog-presence cross-source comparison is validation evidence, not permission to tune on a final test. Keep both detector candidates unpromoted pending a separate camera-domain evaluation.
- Dog-threat training remains blocked on access to temporally labelled pre-bite footage and rights clearance. The 2018 bite-video study's supplementary codebook can guide annotation, but the article licence does not grant rights to the underlying YouTube videos.
- The weapon CCTV adaptation uses CC BY-NC 4.0 data and has no locally available Cam7 held-out test. Do not claim concealed-weapon detection or commercial/deployment readiness. Further training must use only train/validation partitions and must not consume or tune against Cam7.
- Storage at this inspection: approximately 86 GiB free on the dedicated data volume and 6.5 GiB free on root. Keep datasets, checkpoints and experiment outputs on the dedicated data volume; preserve existing artifacts.

### Occlusion-aware weapon refinement r3 — active
- Service: `awarespan-weapon-occlusion-r3.service`; trainer PID at launch: 2490742.
- Tracked script: `ml_pipeline/training/weapon_person_occlusion_r3.py`. The active service launched the matching copy at `/mnt/awarespan-training-data/artifacts/experiments/train_weapon_person_occlusion_r3.py`.
- Run directory: `/mnt/awarespan-training-data/runs/awarespan/vision-training/weapon_person_occlusion_r3_20261228`.
- Base: `weapon_open_images_v6_refine2b_20261221/weights/best.pt`, SHA-256 `4cf378391188d92bf7039563ffe3c3635d016ea49f688fcc7adfd3f7635212d5`.
- Data: 8,732 weighted training-list entries; full validation 292 images; person-associated occlusion diagnostic subset 14 images. Open Images image licence CC BY 2.0; annotations CC BY 4.0.
- Training plan: 12-epoch ceiling, patience 5, 640px, batch 8, CPU, AdamW, learning rate 0.00015, deterministic seed 42. Test split is excluded.
- Baseline before fine-tuning: full validation P=0.5248, R=0.3891, mAP50=0.4290, mAP50-95=0.1901. The 14-image occlusion diagnostic baseline: P=0.6015, R=0.3846, mAP50=0.4335, mAP50-95=0.2811.
- The ML-training guard was enabled only in this service's process environment for this explicitly requested run; the VM's persistent default remains disabled.
- At the first post-launch inspection, the service was active with zero restarts and the model had entered the training setup. Epoch completion had not yet been verified. Keep the run research-only; do not promote or deploy. The 14-image subset is diagnostic only, and person-box overlap is not ground-truth physical occlusion.

## 2026-12-29 ML production-readiness audit and weapon R3 follow-up

This update records validation-only evidence gathered after the 28 Dec baseline. It does not promote any checkpoint or declare a specialist production-ready.

### Release gate

`ml_pipeline/registry/release_gate.py` implements the proposed thresholds and deployment evidence from `AWARESPAN_Implementation_Plan.pdf`. The registry now refuses direct registration or lifecycle transitions to `APPROVED`/`DEPLOYED` unless the artifact SHA-256, every source's rights/deployment eligibility, independent locked test report, group-disjoint splits, audited labels, uncertainty evaluation, operational false-alert rate, target edge benchmark, remote release/asset checksum with 72-hour stability, and explicit scoped owner approval all exist and pass. `force=True` cannot bypass the evidence gate.

The lookup path also validates any legacy row already marked `APPROVED`/`DEPLOYED`; a stale state label without release evidence is not served to the inference router. Research states remain inspectable. Visual/video routes use the gated lookup. Audio live routing was updated to require a qualified `DEPLOYED` registry entry; loaded research audio adapters remain shadow-only. The registry JSON and active Pi weights were not modified by this work.

### Weapon R3 validation-only analysis

The error-analysis script `ml_pipeline/training/analyze_weapon_validation_errors.py` is hard-guarded to the registered `images/validation` and `labels/validation` directories. It compares the parent `weapon_open_images_v6_refine2b` checkpoint and `weapon_person_occlusion_r3` at 640px, IoU matching 0.50, and a confidence-threshold sweep. It records per-image false negatives/positives and size/error slices. It did not open train/test partitions; the report is not a final test evaluation.

At confidence 0.25, using this script's manually computed IoU@0.50 operating-point score on the same 292 validation images:

| Model | Precision | Recall | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| Parent R2b | 0.523 | 0.411 | 0.460 | 113 | 103 | 162 |
| R3 occlusion candidate | 0.562 | 0.476 | 0.516 | 131 | 102 | 144 |

This shows a modest R3 validation improvement under the matched custom operating-point metric; it does not supersede the original Ultralytics validation report and is not a deployment metric claim. Both remain far below the proposed 0.90 precision/recall target.

The R3 confidence sweep shows the trade-off directly:
- confidence 0.05: precision 0.263, recall 0.669;
- confidence 0.15: precision 0.463, recall 0.542;
- confidence 0.25: precision 0.562, recall 0.476;
- confidence 0.35: precision 0.689, recall 0.444;
- confidence 0.50: precision 0.800, recall 0.349.

No tested threshold satisfies the proposed precision and recall targets simultaneously. The corrected all-proposal diagnostics show that at the 0.25 operating point, 104 of R3's 144 false negatives still have a raw proposal at IoU >= 0.50 but below the selected confidence threshold; 32 are localization misses (best IoU 0.10–0.50), and 8 have no meaningful overlap. R3 still misses 16/17 small boxes and 30/36 medium boxes. This makes score calibration/hard-positive learning and medium/small-object coverage the next research topics; threshold lowering alone is not an acceptable production fix because it materially increases false positives.

A paired 960px inference-only ablation reduced R3 validation performance (at confidence 0.25, precision 0.445 / recall 0.386). The 1280px attempt was killed by the VM memory limit before producing a report. Neither result justifies increasing inference resolution. The 640px PR-sweep report is stored at:

`/mnt/awarespan-training-data/artifacts/ml-evaluations/weapon-r3-pr-sweep-20261229/`

The corrected 640px per-image error analysis is stored at:

`/mnt/awarespan-training-data/artifacts/ml-evaluations/weapon-r3-error-analysis-20261229-corrected-final/`

### Weapon data rights gate

The registered Open Images V6 weapon manifest explicitly sets commercial_use_authorized=false and deployment_eligible=false for the current project acquisition, despite recording per-image CC BY 2.0 image licences and CC BY 4.0 annotations. The training run is therefore research-only under the current source registry decision. Other local weapon sources are not a cleared substitute: the 141-image Simuletic free sample is marked non-deployable; the 460/74/23-image Roboflow export is generic one-class data with unresolved upstream lineage; the US mock-attack set is CC BY-NC 4.0 and research-only; the local sample's CC BY 4.0 declaration needs source/license verification. Do not silently override these source manifests.

R4 is intentionally not launched from this audit: further optimization on an explicitly deployment-ineligible data mixture would create another research checkpoint without closing the release rights gate. Before R4 or production retraining, qualify a source with explicit intended-use rights (or collect controlled original images/video with documented consent and licence grants), verify source provenance, then lock source/group-disjoint train/validation/test partitions before training.

### Current ML disposition

- Weapon: research-only. R3 is a modest validation improvement, but the 0.90/0.90 target, independent final test, rights/deployment eligibility, operational false-alert trial, Pi benchmark, and publication verification are not met.
- Human aggression: proxy/validation evidence only; independent unseen-environment evaluation and a locked final test are still required.
- Dog threat: blocked by lack of rights-cleared, temporally labelled threat-positive footage. Dog presence remains a separate task and is not threat recognition.
- Audio: no qualified Pi audio specialist is present; YAMNet weights are absent on Pi and research audio data cannot be treated as deployment-authorized.
- AV fusion: not qualified until the component specialists pass their own gates and combined false-alert/uncertainty behaviour is independently evaluated.

No new training run was launched from this audit. R3/parent checkpoints and the test partition were preserved. The fail-closed code/tests/docs are local to the training branch; the Pi runtime and active model files were not changed.
