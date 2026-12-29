# Documentation index

## Start here
- [Raspberry Pi deployment](RASPBERRY_PI_SETUP.md)
- [Evaluation and Fedora fallback](EVALUATION_GUIDE.md)
- [Runtime architecture](ML_ARCHITECTURE.md)
- [Threat taxonomy](THREAT_TAXONOMY.md)

## ML lifecycle
- [Datasets and training](ML_DATASETS_AND_TRAINING.md)
- [Model acquisition](MODEL_ACQUISITION.md)
- [Model registry](MODEL_REGISTRY.md)
- [Model evaluation](MODEL_EVALUATION.md)
- [Training architecture](../ml_pipeline/README.md)

## Runtime and operations
- [LAN networking](LAN_NETWORKING_AP.md)
- [Pi update verification](PI_UPDATE_VERIFICATION.md)
- [Volunteer gateway API](VOLUNTEER_GATEWAY_API.md)
- [Acoustic warning research and safety limitations](ACOUSTIC_WARNING_RESEARCH.md)
- [Threat testing](THREAT_TESTING_GUIDE.md)

Historical project notes are retained under `archive/context/` and are not authoritative deployment instructions.

## Temporary volunteer portal (LAN demo)

The portal source is maintained in `web/volunteer-portal/` and its production build is served by the Node volunteer gateway from `static/volunteer/`. See [Volunteer Portal LAN Demo](VOLUNTEER_PORTAL_LAN_DEMO.md) for installation, HTTPS trust, and same-Wi-Fi access.

## Unified model build (2026-12-23)

- [Unified model build brief](UNIFIED_MODEL_BUILD_BRIEF_20261223.md)
- [Source registry audit](SOURCE_REGISTRY_AUDIT_20261223.md)
- [Dataset storage inventory](DATASET_STORAGE_INVENTORY_20261223.md)
- [OpenCode handoff](OPENCODE_HANDOFF_20261223.md)

## Current ML strategy

The canonical multi-branch training strategy and verified branch status are documented in [AWARESPAN_TRAINING_STRATEGY_20261228.md](AWARESPAN_TRAINING_STRATEGY_20261228.md). It supplements the active scope, dataset catalog and evaluation guide.

The current implementation, model-by-model done/not-done status and newly discovered data leads are tracked in [ML_STATUS_AND_DATA_ACQUISITION_20261229.md](ML_STATUS_AND_DATA_ACQUISITION_20261229.md). The source-discovery addendum is [research_source_addendum_2026-12-29.jsonl](../datasets/manifests/research_source_addendum_2026-12-29.jsonl).
