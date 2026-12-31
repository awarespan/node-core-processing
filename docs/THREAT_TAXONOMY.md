# AWARESPAN Threat & Safety Taxonomy

**Taxonomy:** `awarespan-threat-taxonomy` · **Version:** `1.1.0` · **Updated:** 2026-12-19

Machine-readable definitions are mirrored in `ml_pipeline/taxonomy/taxonomy.json` and `models/registry/taxonomy.json`.

## Active scope — solid branches

| Owner diagram branch | Stable class ID | Task |
|---|---|---|
| Person → Aggression | `human_activity.aggression.physical` | Temporal physical-aggression recognition. AirTLab violent/non-violent is a limited proxy. |
| Person → Weapons | `weapon.general` | Generic one-class weapon object detection; no subtype inference. |
| Animal → Dogs → Angry (threat) | `animal.companion.dog.threat_behavior` | Observable threatening behaviour, based on expert labels. |
| Animal → Dogs → Not angry | `animal.companion.dog.non_threat_behavior` | Reviewed non-threatening behaviour; ambiguous states abstain. |

`human.presence.person` and `animal.companion.dog` remain presence labels, not threat-state classifiers. Existing gun/knife classes remain fine-grained labels in the deployed weapon specialist.

## Dashed / future-only scope

Other human threats, other animals, and environmental threats such as fire are not active targets. Do not acquire data, train, or implement these branches in this phase. Legacy classes remain future placeholders.

## Evidence and response

Use visible objects and temporally consistent behaviour, not identity, appearance or guessed mental state. Dog fear/anxiety/unknown is not automatically “not angry”. Research detections default to logging/alerts only. No new model may activate deterrence. Promotion requires a separate owner decision after independent evaluation.

See [`AWARESPAN_ACTIVE_TRAINING_SCOPE.md`](AWARESPAN_ACTIVE_TRAINING_SCOPE.md) and [`ML_DATASETS_AND_TRAINING.md`](ML_DATASETS_AND_TRAINING.md).
