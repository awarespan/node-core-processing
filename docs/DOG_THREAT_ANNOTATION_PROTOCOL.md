# AWARESPAN Dog Threat Annotation Protocol (Draft 0.1)

## Purpose and boundary

This is an annotation contract for a future dog-behaviour dataset. It is not a trained model, a clinical/ethological diagnostic instrument, or an automated threat rule. It records observable events and the interaction context so a later temporal model can be trained and evaluated without conflating dog-dog aggression, dog-human interactions, ordinary behaviour, emotion, and vocalizations.

Every clip and annotation must carry a stable source-group identifier. Related clips, camera views, edits, and segments from the same original recording or interaction must remain in one split.

## Separate the interaction target

Each behaviour event records its target as one of:

- dog
- human
- unknown

Dog-directed and human-directed interactions are separate evaluation tasks. A model trained on dog-dog interaction footage must not be presented as validated for dog-human threat detection.

## Observable event vocabulary

The initial event vocabulary is informed by the operational ethogram in Cussen, Lu and Reid (2025), including bite, bite-and-hold, fixated biting, bite-and-shake, regrip, knockdown, pinning, clasping, head-over, ride-up, stand-over, stare, T-position dominant, growl, guttural growl, inspect, sniff, and avoid.

The source study's context is a model-conspecific screening test in a selected population; it does not make every listed event a universal aggression marker. For example, posturing and clasping occurred in comparator groups, and the authors report that growls were rare. Therefore growling, guttural growling, staring, head-over, stand-over, ride-up, clasping, and avoidance are retained as observable events but are explicitly not standalone threat labels.

Source: Cussen, V. A., Lu, Q., & Reid, P. J. (2025). Topography of violent intraspecific aggression in a subset of dogs from directionally selected lines of Canis familiaris. PLOS ONE 20(11), e0335278. https://doi.org/10.1371/journal.pone.0335278

## Required annotation fields

Each event records: event ID, source group ID, source clip ID, actor ID, event type, start/end timestamps in milliseconds, interaction target kind, optional target ID, and annotator confidence.

Each window-level assessment records: assessment ID, source group/clip, interaction target, state (threat, not_threat, uncertain), references to event IDs, observation interval, whether the observation is complete, reviewer ID, reviewer confidence, and an abstention reason when uncertain.

## Assessment discipline

- threat must be a human-reviewed assessment with explicit event references; this schema does not automatically infer it from one event.
- not_threat requires a complete observation window. Missing, occluded, too-short, or ambiguous footage must not be labelled not_threat.
- uncertain requires an explicit abstention reason.
- Never infer threat from breed, body shape, facial-emotion labels, a single growl, a stare, or posture alone.
- Preserve neutral, affiliative, play, investigation, avoidance, and ordinary movement as distinct observed contexts.
- Keep label provenance and reviewer identity; disagreements should be adjudicated rather than silently collapsed.

## Data and evaluation requirements

Before training, obtain lawful video rights, time-bounded annotations, source/dog identity groups, and independent reviewer agreement. Keep a locked test set separated by both source group and dog identity. Evaluate dog-directed and human-directed tasks separately. Report event-level and window-level precision/recall, confusion matrices, false-positive contexts, false-negative contexts, calibration, and abstention coverage.

The PLOS study's linked Zenodo record contains a spreadsheet rather than its archived source footage; its tables/ethogram can inform annotation definitions but are not video training data. Access to source video requires separate rights/permission or a new consented collection.
