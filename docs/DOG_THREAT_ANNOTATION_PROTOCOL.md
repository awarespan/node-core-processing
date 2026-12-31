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


## Separate interaction context from observed outcome

The current draft schema exposes two independent annotation layers in addition to the final threat assessment:

- DogInteractionContext: aggressive, playful, neutral, or uncertain.
- DogInteractionOutcome: attack_or_harm, playful_continuation, no_further_interaction, other, or uncertain.
- DogThreatAssessment: a separate human-reviewed threat, not_threat, or uncertain judgement for the interaction target.

Context and outcome are recorded in separate, ordered time windows. An aggressive context is not automatically an attack/harm outcome; a playful or neutral context is not an automatic guarantee of safety. An incomplete context window must be uncertain. Aggressive/playful context labels require explicit event references. Attack/harm and playful continuation outcomes require observed outcome events; non-harm continuation labels require a complete outcome window. These annotations do not silently convert into a threat assessment.

This separation is informed by Epperlein et al. (2022), who presented the first 2–5 seconds of interaction context separately from the subsequent observed interaction and outcome. The dog subset comprised 18 clips across aggressive, playful and neutral contexts; the paper's supporting information lists three example dog videos (one per context), not an independent, large-scale dog dataset. The study concerns dog-dog interactions and must not be treated as a validated dog-human threat benchmark. The authors report 83% agreement between their context labels and independent expert ratings across the study material, so even expert context coding retains uncertainty.

Source: Epperlein, T. et al. (2022). Context and prediction matter for the interpretation of social interactions across species. PLOS ONE 17(12): e0277783. https://doi.org/10.1371/journal.pone.0277783

## External ontology references and access restrictions

K9-Bench (Attarde et al., arXiv:2607.02680, 2026) describes an expert-curated ontology of 70 canine behaviour types with observable cues, typical contexts and activities, and five benchmark tasks: posture, action sequence, context, cause-effect and interaction analysis. It is a useful secondary reference when reviewing observable cue and context vocabulary, but it is not a dedicated dog-threat classifier or a reviewed attack/non-attack ground-truth video corpus.

Its Hugging Face release is gated. The dataset card says it distributes YouTube URLs/video IDs, QA pairs and splits rather than the original video files; the CC BY-NC 4.0 license applies to its QA pairs and metadata, not underlying videos. The terms limit use to non-commercial research, prohibit sharing/redistribution, and prohibit creating a derivative dataset without written consent. Do not accept the gated terms, retrieve its metadata, or download/collect linked YouTube footage as part of this project without a separate explicit rights review and authorization. The public paper may inform taxonomy design; it does not grant rights to the linked videos.

Paper: https://arxiv.org/abs/2607.02680
Dataset card and terms: https://huggingface.co/datasets/ogmen/K9Bench

## Assessment discipline

- threat must be a human-reviewed assessment with explicit event references; this schema does not automatically infer it from one event.
- not_threat requires a complete observation window. Missing, occluded, too-short, or ambiguous footage must not be labelled not_threat.
- uncertain requires an explicit abstention reason.
- Never infer threat from breed, body shape, facial-emotion labels, a single growl, a stare, or posture alone.
- Preserve neutral, affiliative, play, investigation, avoidance, and ordinary movement as distinct observed contexts.
- Keep label provenance and reviewer identity; disagreements should be adjudicated rather than silently collapsed.

## Current benign-play audio reference and no-threat boundary

The Dog Play Pant dataset (Zenodo DOI 10.5281/zenodo.23806945, CC BY 4.0) contains 30 continuous dog-human social-play sessions from 17 dogs with timestamped sound-event annotations. Its expert-reviewed second layer includes 198 growl events across 10 dogs and 13 sessions, as well as pant and grunt events. These are benign-play examples and are useful to show that a growl is not a threat label.

The original AWARESPAN growl-event experiments already used this exact source archive (matching published MD5), so the reacquired copy is not an independent test set. It must not be used to claim new external validation. Any future split for this corpus must be grouped by dog, not by clip or segment, and must remain strictly within the scope of acoustic sound-event recognition.

A separate free-ranging-dog seasonal-fair dataset (Mendeley DOI 10.17632/gsvmfgxcfs.1, CC BY 4.0) publishes only two CSV files; its public file manifest contains no video. It includes precise site/location and individual-dog identification fields. The data table was not downloaded or imported. It can inform context/ethogram design only, not video training.

## Data and evaluation requirements

Before training, obtain lawful video rights, time-bounded annotations, source/dog identity groups, and independent reviewer agreement. Keep a locked test set separated by both source group and dog identity. Evaluate dog-directed and human-directed tasks separately. Report event-level and window-level precision/recall, confusion matrices, false-positive contexts, false-negative contexts, calibration, and abstention coverage.

The PLOS study's linked Zenodo record contains a spreadsheet rather than its archived source footage; its tables/ethogram can inform annotation definitions but are not video training data. Access to source video requires separate rights/permission or a new consented collection.
