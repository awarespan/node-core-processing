# AWARESPAN unified-model build brief (2026-12-23)

AWARESPAN is one coordinated, versioned multimodal safety model system. It consumes video and audio and produces uncertainty-aware safety assessments. "One model" need not be one monolithic neural network: shared vision/audio encoders, temporal modules, fusion and task-specific heads are acceptable when jointly trained, evaluated and packaged under one inference contract.

## Owner-defined hierarchy
- Detection → Person → observable aggression/physical altercation; visible weapon presence; other human threats (future).
- Detection → Animal → Dogs → observable threat behaviour / reviewed non-threat behaviour / unknown or ambiguous (abstain); other animals (future).
- Other threat categories are future scope.

Dog threat means observable behaviour and context, not internal anger, intent or temperament. A growl can occur during play. Never equate growl, emotion, fear, face, pose or one frame with threat. Weapon presence is distinct from aggression. Bus-violence recognition is explicitly not the target.

## Unified architecture target
Video/vision encoder + temporal reasoning; audio encoder; alignment-aware fusion; task-specific heads for person aggression, weapon presence, dog observable-threat behaviour and auxiliary audio/context tasks. One prediction contract should return labels/scores, calibrated confidence, uncertainty/abstention, time interval, available modalities, evidence references and model version. Fusion must support audio-only/video-only and never invent missing or unaligned evidence. Use task and label masks; FSD50K is multi-label acoustic event data, not one-class softmax. Auxiliary emotion/context labels must not silently become threat labels.

## Verified status at last inspection
- Oracle VM awarespan-training: CPU-focused, ~32 GB RAM; venv /mnt/awarespan-training-data/envs/awarespan-cpu311; no CUDA detected in previous check. Pi is later edge-inference target, not training host.
- Audio V1: six epochs, mean task validation balanced accuracy ~0.386; checkpoint SHA256 23ba5abddfb363627a1c17fb92106c2e0c20b34cdb25dea099f934254f0c5388.
- Audio V2 balanced: six epochs, best epoch 5, mean validation balanced accuracy 0.3777589; checkpoint SHA256 f6081b56c4137f43176577bfbb9464c1daf6b1a65f3fdc7b0c136f763d72d367. Best val BA: Barkopedia activity .1781 (n=500), environment .1597 (n=498), EmotionalCanines arousal .4809 (n=200), valence .4451 (n=200), DogPlay growl proxy .625 (n=24). Test n=0 for first four tasks; only DogPlay n=46, BA .8478. This is not aggression testing; dog-level generalisation is limited. Do not call this a capable audio model.
- Prototypes: unified_av_multitask.py, unified_av_data.py, unified_av_audio_sources.py, unified_av_fsd50k.py and two audio runners. Focused tests were previously 9/9; rerun current tree.
- video_adapter.py was found to raise NotImplementedError until a validated temporal backend is registered. threat_fusion.py has evidence-correlation rules, not trained fusion.
- FSD50K mirror Fhrozen/FSD50k pinned at ccf1acaff12f3f4a4c10052dddafbb6d22152c9b. Rights: 39,592 selected (20,017 CC BY 3.0; 4,616 CC BY-NC 3.0; 14,959 CC0); 1,374 Sampling+ excluded. Download incomplete: last check 6,189 WAVs and repeated HTTP 429 after ~1 hour. Preserve partial files; resume with low concurrency/backoff; CC BY-NC remains non-commercial.

## Source governance
Existing source files: datasets/manifests/research_source_catalog_2026-12-20.jsonl (86 lines at last check), research_source_addendum_2026-12-23.jsonl (16 lines), individual manifests and local folders under datasets/{external,incoming,registered,candidates,processed}. A metadata field still says 82; reconcile it. These are not all approved sources. Record upstream URL/DOI, pinned version/date, local path, modality, labels/semantics, counts, exact licence/attribution, commercial/NC/derivative/redistribution terms, privacy/consent, split/group IDs, duplicate lineage, training authorisation and run/checkpoint usage. Mark unknowns UNKNOWN. Catalogue rejected and unused sources too. Acquired ≠ rights-approved; academic rights ≠ commercial rights; trained ≠ validated; validated ≠ deployable.

## Evaluation and milestones
Split by person/dog/actor/session/camera/source video/event/uploader; keep related windows together; deduplicate variants. Preserve raw labels and reviewed mappings. Report per-task/source balanced accuracy, macro-F1, precision/recall, PR-AUC where suitable, calibration, confusion, false-positive burden, abstention and failure cases. Test unseen subjects/environments/devices/sources. Fix data mappings and splits before long runs.

Build in order: source audit; code/architecture audit; canonical samples with modality/label masks, PTS, source/group IDs and provenance; minimal audio-only/video-only/aligned AV baseline; validated task heads; trained alignment-aware fusion; whole-model held-out tests; edge packaging only after validation.

## Safety of repository work
Canonical tree /home/ubuntu/awarespan/repo is on semester5/cpu-prep-a7bb402 with one local commit ahead and many modified/untracked files. Preserve it. No reset, clean, stash, overwrite, branch switch, new branch/worktree, force push, deployment or Pi runtime change. Never commit datasets, checkpoints, secrets or tokens.
