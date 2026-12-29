# AWARESPAN dataset manifests

Manifests record provenance, licences, splits and canonical labels. Dataset media stays outside Git. See docs/AWARESPAN_ACTIVE_TRAINING_SCOPE.md.

- airtlab_physical_aggression_proxy.json: human physical-violence proxy; historical test consumed.
- weapon_open_images_v6.json: new one-class weapon intake; per-image CC BY 2.0 filter; official test reserved.
- weapon_general_research.json: older 557-image Roboflow experiment, paused/replaced after poor validation.
- dog_emotion_weak_proxy.json: image-only Kaggle dog emotion proxy; not actual threat-behaviour labels.
- dog_speak_barkseq_finetune.json: non-commercial DogSpeak bark-sequence audio; growl discrimination only.
- dog_emotions_mendeley_excluded.json: excluded canine-emotion media; CC BY-NC-ND 4.0 no-derivatives restriction.
- dog_threat_behavior_candidate.json: blocked pending behaviour-labelled data and annotation QA.
- dog_video_weak_supervision_candidates.json: discovery-only mixed-rights video leads; no automatic ingestion.
- fsd50k_research.json: per-clip CC BY/CC0 audio subset; uploader-disjoint research-only training.
- dog_emotions_mendeley_excluded.json: excluded due CC BY-NC-ND terms.
- bus_violence_out_of_scope.json: preserved historical experiment, not an AWARESPAN target.
- person_dog_detection.json: presence detection only, not dog threat-state classification.

## Additional dog audio research sources (2026-12-22)

- `barkopedia_dog_activity_environment.json`: 12,480 train / 500 validation WAV clips; MIT; activity/environment context only, not aggression.
- `emotionalcanines_vocal_affect.json`: 1,000 train / 200 dog-disjoint validation clips; CC BY-NC-SA 4.0; non-commercial arousal/valence auxiliary model only.
- `fsd50k_research_noncommercial_v2.json`: FSD50K uploader-disjoint expansion including CC BY-NC clips under non-commercial-only use; Sampling+ remains excluded.

- `prs_group28_skeletons.json`: PRS-Group28 dog behaviour and dog-human interaction pose sequences; CC BY 4.0 skeletons/annotations, non-commercial research-only video source terms. Uses the authors frozen grouped splits; outputs are context models, not aggression detection.

- `dogemo_vp_face_bbox.json`: DogEmo VP Face Bounding Box dog-emotion image dataset, CC BY-SA 4.0; 32,006 train / 9,932 video-disjoint test images across anticipation, fear, frustration, happiness and relaxed. Emotion proxy only, not aggression detection.
