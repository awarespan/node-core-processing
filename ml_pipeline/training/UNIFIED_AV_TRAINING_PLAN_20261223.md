# AWARESPAN unified audiovisual training contract
Audit date: 2026-12-23. One coordinated system, not independent dataset models.

## Model package
One multi-task release with a shared spatiotemporal video encoder, shared audio encoder, timestamp-aligned cross-modal fusion and task-specific heads. The package includes person-action and dog-context heads, acoustic-event heads, weapon localisation decoder, preprocessing, label maps, calibration and model card. One checkpoint contains shared representations and all heads; task label spaces remain separate.

Video features support person aggression/action, dog behaviour/context and weapon localisation. Audio features describe speech/shouting, screams, gunshots, glass break, alarms, bark and growl. A growl is a sound observation, not a dog-threat verdict. Fusion correlates only synchronized windows from the same source/event. Audio-only and video-only samples train their own encoders/heads with modality masks; they never create fabricated AV pairs.

## Dataset participation
Every source in registry v2 is tracked and assigned only to labels it genuinely supports:
- Human violence clips supervise temporal person-action only after labels, source groups and rights are checked.
- Box-annotated weapon images/videos supervise localisation. Preserve occlusion/truncation metadata and test partly concealed, small, distant and blurred objects. A generic weapon label is not automatically gun or knife.
- Dog pose/keypoint data supervise pose/motion representation, not aggression.
- PRS Group28, benign dog-human interaction and routine activity supervise normal context/interaction only where labels agree.
- Actual dog-threat classification requires rights-cleared temporally labelled ethological footage.
- Bark/growl corpora, ESC-50, FSD50K and environmental recordings supervise acoustic events/context. Growls in play remain play-context growls.
- XD-Violence is a priority AV candidate, gated on original source reuse permissions, synchronization and weak-label review. MIVIA, Gunshot/Gunfire, TAU, NIGENS, VOICe, TUT Rare Events, DASE/Bi-DASE and AEDAF feed audio heads only unless synchronized video is verified.
- InterPet4D and Dog Play/Pant may support paired interaction context only for genuinely aligned sessions; neither supplies general CCTV threat labels. ToCaDa may support synchronized surveillance/normal context, not general violence labels.
Metadata-only, annotation-only, empty, duplicated, restricted, no-derivatives and rights-unclear entries remain recorded with blockers. No folder is assumed training-ready.

## Joint training data contract
Canonical records carry dataset_id, modality, source/session/subject group, source timestamps, split, rights class, labels, label masks and modality-presence flags. Audio uses rolling log-mel windows with sample-clock origin; video uses ordered frames preserving media PTS and track IDs. Split by source video/session/person/dog/camera before frame or window extraction.
One optimizer/checkpoint uses balanced task/domain batches. Compute only supported losses: audio-event, video-temporal/context, weapon localisation, and AV alignment/fusion only for paired samples. Never fabricate a missing label or modality. Record sampler balance, class weights, hard negatives, modality dropout and provenance.

## Evaluation and release gates
Use exact/near-duplicate audits, subject/source-disjoint splits, untouched external tests, per-class precision/recall, macro-F1, balanced accuracy, PR-AUC and calibration. Report false alarms per camera-hour, missed-event reviews, event-level temporal metrics, latency, RAM, CPU/thermal limits, frame drops, occlusion/small-object slices, day/night, indoor/outdoor, distance, motion blur, overlapping audio, missing modalities and out-of-distribution conditions. Compare RGB-only, audio-only, aligned AV, shifted AV and modality-drop ablations.
Research-only is the default. Pi promotion requires explicit rights, independent evaluation, reproducible signed artifacts, device benchmarking, rollback and operator acceptance. Non-commercial/no-derivatives sources are not silently promoted.

## Live Pi contract and verified blockers
Preserve camera PTS and audio sample-clock timestamps. Maintain bounded per-source AV buffers, sequence-gap and clock-offset handling, independent audio/video inference, and same-source overlapping-window fusion. Missing model/modality must produce UNSUPPORTED, PARTIAL or NO_DECISION—not PROCESSED with threat=NONE.
Current audit found: /ingest rejects audio_chunk; browser microphone is disabled; uploaded AUDIO reports PROCESSED/threat=NONE despite no classifier; AudioClassifier.classify_wav returns an empty list; AudioThreatAdapter is DSP-only; TemporalVideoAdapter is unimplemented; CoreMediaRouter buffers audio but has no inference consumer; uploaded video timestamps use decode wall-clock and ignore its audio track; ThreatFusionEngine uses unsafe simple temporal proximity. Dog-threat labels remain blocked pending rights-cleared temporal ethology video. The 10-minute autopilot is a monitor/launcher, not a joint trainer.

## Execution order
1. Reconcile registry, duplicates, splits, local asset contents and rights.
2. Build dataset adapters and canonical AV sample/collator with source-group and timestamp checks.
3. Implement and test the joint model/trainer; run smoke training only on verified task-specific sources.
4. Acquire XD-Violence/audio corpora and dog/human temporal sources via authorised routes.
5. Implement Pi AV streaming inference and safe unsupported/partial semantics.
6. Run balanced multi-task research training; evaluate externally before any Pi promotion.
