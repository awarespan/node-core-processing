# OpenCode handoff — AWARESPAN unified model

Read before editing:
- docs/UNIFIED_MODEL_BUILD_BRIEF_20261223.md
- docs/SOURCE_REGISTRY_AUDIT_20261223.md
- docs/AWARESPAN_ACTIVE_TRAINING_SCOPE.md
- docs/ML_ARCHITECTURE.md
- docs/THREAT_TAXONOMY.md
- docs/DATASET_SOURCE_CATALOG.md
- docs/EVALUATION_GUIDE.md
- docs/MODEL_REGISTRY.md
- datasets/manifests/README.md
- Both source JSONL catalogues and relevant individual manifests.

## Mission
Advance AWARESPAN toward one unified, versioned multimodal model system with audio/vision encoders, temporal reasoning, alignment-aware fusion and task heads under one output contract. Do not build unrelated standalone AI products or claim the finished model exists.

## Required order
1. Inspect current Git state, modified/untracked files, branch, commits, tests and run manifests. Preserve everything. No reset, clean, stash, overwrite, branch switch, new branches/worktrees or push.
2. Reconcile the 86-line historical catalogue, 16-line addendum, individual manifests and every local source folder. Validate JSON, duplicates, aliases, mirrors and derivatives. Verify exact upstream licence/attribution and local files; never infer rights from a folder name. Return COMPLETE / PARTIAL / UNKNOWN / EXCLUDED / RIGHTS_REVIEW statuses and unmatched folders.
3. Inspect real code: encoders, heads, losses, temporal modules, fusion, adapters and tests. A filename or doc is not proof that a feature works. Prior source inspection found video_adapter.py raising NotImplementedError until a temporal backend is registered; confirm.
4. Define one canonical batch/sample contract with modality masks, per-task label masks, PTS/timestamps, source and subject/session/group IDs, segment intervals and provenance. FSD50K is multi-label audio data, not single-label softmax. Auxiliary emotion/context labels must not become threats.
5. Propose/implement the smallest integrated audio-only, video-only and aligned AV baseline using compatible components. Test missing modalities, invalid/misaligned timestamps, empty labels, multi-label losses, group leakage, checkpoint round-trip and abstention. Separate rule-based evidence correlation from learned fusion.
6. Run CPU data-loader/model-shape smoke tests. Fix class mappings/split leakage and produce per-task/source metrics before long training. Current audio V2 best mean validation BA is .3778; Barkopedia activity/environment .1781/.1597; four of five task test sets have n=0. DogPlay test n=46 is play-growl sound classification, not aggression. Do not claim audio capability or chase 300 epochs.
7. Update all source manifests, registry, architecture/training docs and model registry. Record source IDs, licence, commands, versions, hashes, splits, run IDs, checkpoints and metrics. Research-only weights stay off Pi.

## Non-negotiable
Never invent rights, counts, metrics or implementation status. Preserve unsupported, unavailable, partial, ambiguous and abstaining states. No Pi deployment, siren/actuation change or production action. Bus-violence is not the target. Growl/emotion/fear/face/pose are not dog-threat labels. Visible weapon is not aggression. Never commit datasets, media, weights, secrets or tokens. Check CPU/RAM/disk before heavy work and do not overlap heavy jobs.

## First deliverables before another substantial training run
- Complete source registry plus folder inventory and discrepancy report.
- Verified code/architecture state and checkpoint compatibility matrix.
- Unified model plan and implementation gaps.
- Minimal integrated baseline with tests and held-out evaluation plan.
Only start a major new training run once these are sound.
