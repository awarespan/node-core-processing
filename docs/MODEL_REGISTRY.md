# AWARESPAN Model Registry & Lifecycle Management

**Project:** AWARESPAN
**Tagline:** Awareness Without Boundaries.
**Official Problem Statement:** An AI-Powered Safety Device.
**Contact:** awarespan@bchbenjamin.in

---

## 1. Overview

The AWARESPAN Local Model Registry tracks every machine learning model evaluated or deployed across edge nodes and training stations. It is distinct from the dataset registry: a dataset version represents training corpus provenance, whereas a model registry entry represents a trained, checksummed, audited artifact.

---

## 2. Model Lifecycle States

A model transitions through strict, traceable gates. An unverified model can never become a production model automatically.

```mermaid
stateDiagram-v2
    [*] --> DISCOVERED: Catalogued from research / upstream
    DISCOVERED --> DOWNLOADED: Weights fetched & SHA-256 verified
    DOWNLOADED --> AUDITED: License, architecture & dependencies checked
    AUDITED --> LOADED: Framework adapter loads weights cleanly
    LOADED --> EVALUATED: Benchmarked on validation split / latency
    EVALUATED --> APPROVED: Approved by ML systems engineer
    APPROVED --> DEPLOYED: Active in production node runtime
    DEPLOYED --> DEPRECATED: Replaced by superior checkpoint
    EVALUATED --> DEPRECATED: Rejected due to latency / precision
    DISCOVERED --> DEPRECATED: Incompatible license or hardware
```

---

## 3. Current Registry Inventory

The checked-in registry has two visual artifacts available locally and several candidates whose weights are not present. The Pi edge profile currently selects the weapon model and general COCO baseline. The latter is enabled as a provisional person/dog presence baseline and still needs field validation on the Pi camera.

| Model Identifier | Artifact | Classes / Task | Registry state | Runtime status |
| :--- | :--- | :--- | :---: | :--- |
| `awarespan-weapon-yolov8n` | `shared/models/yolov8n_best_weapon.pt` | Gun, knife | **DEPLOYED** | Selected in `pi5_edge` |
| `awarespan-general-yolov8n` | `shared/models/yolov8n.pt` | COCO person, dog (allow-listed) | **EVALUATED** | Provisional edge baseline; camera validation pending |
| `awarespan-weapon-yolov8n-epoch80` | `artifacts/model-checkpoints/recovered/epoch80_best_map.pt` | Gun, knife | **DISCOVERED** | Blocked: referenced file absent from checkout |
| `awarespan-yamnet-audio` | `models/working/audio/yamnet.h5` | Audio event classification | **DISCOVERED** | Disabled: weight file absent |

The runtime `AudioThreatAdapter` currently implements a rule-based spectral DSP baseline; it is not a loaded YAMNet neural network. The video temporal adapter is an extension contract only; no action-recognition weights are currently deployed.

See [`models/deployed/manifest.json`](../models/deployed/manifest.json) for model profiles and checksum validation. `pi5_edge` is the active local profile. `cloud_full` is a planning contract and cannot be selected for execution until a real cloud inference provider is implemented.

## 4. Local Model Storage Layout

```
models/
├── registry/
│   ├── models.json         # Versioned registry database
│   └── taxonomy.json       # Versioned taxonomy schema
├── working/                # Staged binary artifacts (git-ignored)
│   ├── weapon/
│   ├── animal/
│   ├── human_activity/
│   ├── audio/
│   └── environmental/
├── deployed/
│   └── manifest.json       # Active node deployment manifest
└── archive/                # Deprecated or superseded checkpoints
```

---

## 5. API Reference

The Python registry API is implemented in [`LocalModelRegistry`](../ml_pipeline/registry/model_registry.py):
- `register_model(entry: ModelRegistryEntry) -> bool`
- `transition_state(model_id: str, version: str, target_state: ModelState, reason: str) -> bool`
- `get_model(model_id: str, version: Optional[str]) -> Optional[ModelRegistryEntry]`
- `list_models(modality=None, state=None, task=None) -> List[ModelRegistryEntry]`
- `get_deployed_models() -> List[ModelRegistryEntry]`

## Research workstreams aligned to the owner diagram (2026-12-19)

| Workstream | Research status | Deployment status |
|---|---|---|
| Physical aggression | AirTLab proxy candidate exists; historical test consumed | Not promoted |
| Generic weapon detection | `weapon_open_images_v6_research_v1` dataset acquisition/QA on standalone Oracle VM; old Roboflow run paused at 11 epochs, mAP50 0.019 | Not promoted; deployed gun/knife specialist unchanged |
| Dog threat behaviour | Blocked pending behaviour-labelled dataset and QA | Not implemented |

The dashed branches (other human threats, other animals, fire/other hazards) remain future-only. `weapon.general` is a generic one-class research label and must not be mistaken for the deployed gun/knife taxonomy.

## 2026-12-20 research-only candidates (not deployed)

| Candidate | Scope | Status |
|---|---|---|
| dog-growl-audio-event-20261220-r1 | Growl acoustic event vs other calls in dog-human play audio | Research-only; 0.761 balanced accuracy on a single held-out dog identity; not a threat model; CC BY-NC conservative handling |
| human-airtlab-trainval-only-8f128-20261220-r2 | AirTLab physical-aggression proxy, 8f/128px, train/validation only | Completed; best validation group-balanced accuracy 0.929; participant-independent generalization not established |
| weapon_person_occlusion_ft_v1_* | Generic weapon detector fine-tuned with person-associated occlusion candidates | Running; must improve occlusion validation without unacceptable generic validation regression |

No candidate above is eligible for automatic production promotion.
## Deployment-time artifact retrieval

The deployed baseline weights currently live under `shared/models/` in the
`awarespan/node-core-processing` source repository. A normal clone or update of
that repository therefore restores those baseline files without needing the
training VM.

Additional, separately versioned weights belong in the private
`awarespan/model-registry` GitHub Releases repository. The runtime checkout now
includes `tools/fetch_model_artifacts.py` and the machine-readable source map
`models/deployed/sources.json`. Each source-map entry must pin all of:

- a stable model ID;
- an exact release tag (never an implicit `latest`);
- the exact artifact name in that release's `manifest.json`;
- a destination path relative to this repository;
- the expected SHA-256 from the reviewed release manifest.

The fetcher downloads the release manifest and binary parts, checks part sizes
and SHA-256 values, reconstructs the artifact, verifies its full size and
SHA-256, and only then atomically installs it at the configured destination.
It does not extract archives or execute downloaded content. Pre-releases are
refused unless the specific source-map entry explicitly sets
`allow_prerelease: true`.

### Enable only after a model is approved

1. Review the model's held-out evaluation, provenance, and dataset/weight
   redistribution and deployment rights.
2. Publish the approved artifact as a versioned release in
   `awarespan/model-registry`.
3. Add its exact release tag, artifact name, destination, and SHA-256 to
   `models/deployed/sources.json`.
4. Set `AWARESPAN_MODEL_AUTO_FETCH=true` in the deployment `.env`.
5. Provide `AWARESPAN_MODEL_REGISTRY_TOKEN` as a read-only token for that
   private repository, or use an authenticated GitHub CLI session. Never
   commit the token.

The normal launcher (`scripts/run-demo.sh`) runs the fetcher before starting
the runtime only when that toggle is true. The default is false. An empty
source map intentionally downloads nothing; it does not guess which model is
appropriate. The runtime model manifest must point to the destination path
pinned in each source-map entry.

**Important:** existing research releases are not automatically approved for
deployment. In particular, do not configure restricted dataset-derived
checkpoints until their license and redistribution permissions are confirmed.
A model being present in the private registry does not itself make it
deployment-eligible.
