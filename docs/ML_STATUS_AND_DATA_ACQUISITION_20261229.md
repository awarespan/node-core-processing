# AWARESPAN ML implementation and data-acquisition status — 2026-12-29

## Executive status

**Not production-ready.** The current work establishes stronger reproducibility and a fail-closed release process; it does not qualify any model for deployment. No model checkpoint was promoted, no Pi model was replaced, and no production inference setting was changed in this work.

## Completed in the training repository

- Added an evidence-based ML release gate and task-semantic assertions (`9bbfba2`, `09fc90b`).
- Release evidence checks bind checkpoint, manifest and evaluation report hashes; require authorized datasets, locked source-group-disjoint test evidence, reviewed labels, uncertainty behaviour, operational false-alert evidence, Pi benchmark and explicit owner approval.
- Added a validation-only weapon error-analysis tool. R3 was not promoted; the parent/R3 comparison and validation operating points remain documented in its experiment report. The test partition was not accessed for this comparison.
- Added six new source leads to `datasets/manifests/research_source_addendum_2026-12-29.jsonl` and `docs/DATASET_SOURCE_CATALOG.md`.
- Added CI-only scientific/audio dependencies to `requirements/dev.txt`; the research autopilot now uses the runner temporary directory in CI and retains `/mnt/awarespan-training-data` on the training VM.

## New data leads and restrictions

| Source | Potential use | Status / limitation |
|---|---|---|
| Firearm-related action recognition and object detection, 398 videos | Visible weapon and temporal action context | Mendeley v2 is CC BY-NC 3.0; commercial use only with prior permission. Verify original footage and derivative-model rights. Research-only unless permission is obtained. |
| VID, 3,020 raw clips plus 3,020 masked counterparts | Human temporal aggression pretraining | Article CC BY-NC 4.0; dataset access described for academic/research/instructional use. Only 20 CCTV clips (10 violent, 10 non-violent); mostly participant-recorded smartphone footage. Verify asset-level terms. |
| DVD, 500 videos / ~2.7M frames | Frame-level human violence temporal evaluation | Access by Academic Research EULA. A permanent/continuing academic must lead; a student applies through their supervisor. Not acquired. |
| PLOS ONE dog aggression study (2025) | Dog threat ethogram and annotation protocol | CC BY 4.0 paper and Zenodo coding data; public video corpus not established. Use as behavioural coding reference only. |
| PRS Group28 dog behaviour / interaction | Benign dog posture, interaction and pose context | CC BY 4.0 annotations; third-party source video terms limit raw clips to non-commercial research/education. Not threat-positive. |
| DogSpeak BarkSeq | Auxiliary dog-vocalization audio | CC BY-NC-SA 4.0 reported; canonical source and exact rights need reconciliation. Bark is not aggression. |

The current registry contains 140 records / 140 distinct IDs; its audit records the five-row mismatch in the previous snapshot count breakdown. The dated machine-readable snapshot is [source_registry_complete_2026-12-29.json](../datasets/manifests/source_registry_complete_2026-12-29.json), with counts and caveats in [source_registry_audit_2026-12-29.json](../datasets/manifests/source_registry_audit_2026-12-29.json). Discovery records do not authorize download or training.

## Model status: done versus not done

| Specialist / component | Done | Not done / blocker |
|---|---|---|
| Visible weapon | Existing Open Images and US mock-attack research intake; R3 validation analysis; release gate | Production-authorized, representative real CCTV data; small-object recall; deployment rights; independent final test; Pi acceptance |
| Human aggression | MobileNetV3-Small + GRU temporal research baseline and AIRTlab/proxy evaluation | Broad source-diverse CCTV footage, independent source-disjoint final test, target acceptance and Pi benchmark |
| Dog threat | Dog-presence, benign-interaction and weak-proxy research; ethogram/source discovery | Rights-cleared, temporally labelled threat-positive and benign footage; independent dog/source-disjoint evaluation. Bark/growl/fear alone remains non-threat |
| Audio events | FSD50K/Barkopedia research intake and sound-event pipeline work | Full FSD50K WAV acquisition/reconciliation, rights audit per clip, supported event coverage, independent evaluation and Pi edge weights |
| Multimodal AV fusion | Architecture and research pipeline prototypes | Qualified specialists, synchronized rights-cleared AV evidence, fusion calibration, combined false-alert evaluation and Pi runtime acceptance |
| Release safety | Fail-closed evidence gate, checksum and task-semantic checks | Complete real candidate evidence and explicit owner approval for any release |

## Validation and release rules

- No final test-set tuning, no source/group leakage, and no promotion based on validation-only results.
- Person presence is not aggression; weapon presence is not aggression; dog presence is not threat.
- Dog growling, barking, fear, or facial expression alone must never become a positive dog-threat label.
- Keep non-commercial, no-derivatives, unclear-provenance, and restricted-access sources out of deployment training unless written permission and derivative-model rights are documented.
- Keep raw media, credentials, `.env`, model weights and private checkpoints out of GitHub. Publish approved weights only through the reviewed release mechanism with hashes.

## Immediate next work

1. Request the DVD dataset through an eligible academic supervisor if access is pursued.
2. Verify the Mendeley asset licence and source-media rights for the firearm-action dataset; request author clarification if necessary.
3. Verify the Harvard Dataverse asset licence and media provenance for VID before acquisition.
4. Use the PLOS/Zenodo dog aggression work to refine the temporal ethogram, not as assumed video training data.
5. Reconcile PRS and DogSpeak exact upstream releases and restrictions; keep them auxiliary/non-commercial as applicable.
6. Acquire and annotate a rights-cleared, representative dog-threat sequence corpus and real CCTV weapon/human-action footage.
7. Run locked source-group-disjoint training/validation/test cycles, Pi benchmarks and the full release gate.

## Repository / backup record

This report is part of the AWARESPAN training repository. The implementation and documentation snapshot was merged through [PR #4](https://github.com/awarespan/node-core-processing/pull/4) on 2026-12-29.

- Main merge commit: `4141ed1ff2ac603c873dfa4d99cea84ad2ae5135`.
- GitHub backup branch: [`backup/2026-12-29-ml-release-snapshot`](https://github.com/awarespan/node-core-processing/tree/backup/2026-12-29-ml-release-snapshot), commit `4860a18471a5d7f1936e8f4766f0400051630c45`.
- Verified main and backup tree SHA-1: `34456bd85db13e0f274a57185a18266d23485375` (identical trees).
- GitHub Actions checks on PR #4: Python 3.11 pass, Python 3.12 pass, active-model smoke pass.
- Local post-merge suite: 179 passed; the protected TOTP provisioning test was excluded because the training VM cannot read its protected secret.
- No model was promoted, no model weights were published, and no Pi production runtime or deployment was changed.
