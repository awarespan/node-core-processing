# AWARESPAN datasets and training — owner scope
## Current execution snapshot - 2026-12-20
### Active Oracle training jobs
- Dog pose auxiliary run uses the Ultralytics Dog-Pose StanfordExtra subset: 6773 train images, 1703 validation images and 24 keypoints. Runtime-compatible YOLOv8n-pose, Ultralytics 8.2.70 and PyTorch 2.5.1 CPU.
- Run ultralytics-dog-pose-finetune-20261220-r3 has a 40-epoch maximum. Latest verified metrics at epoch 2: box mAP50 0.94191 and keypoint mAP50 0.01049. Pose quality is still weak. This is posture and localisation pretraining, not dog aggression recognition.
- Weapon refinement uses Open Images V6 filtered weapon-only data: 7380 train, 292 validation and 852 reserved test images. Selected images are CC BY 2.0 and annotation terms are CC BY 4.0.
- Existing YOLOv8 weapon weights are being refined in separate 10-epoch run open-images-v6-weapon-refine-20261220-r2. Epoch 1 validation: mAP50 0.51375, precision 0.72062, recall 0.41818. Original checkpoint and official test split remain untouched.
### Human aggression data and model status
- AirTLab remains the main human video proxy: 350 clips across 175 paired-view source-action groups. The train-validation-only temporal candidate used 274 train clips and 40 validation clips. Best group-balanced validation accuracy was 0.9286.
- The historical 36-clip AirTLab test split was used by an earlier experiment. It is not a fresh final test. Participant independence is not established.
- The separate UT-Interaction pilot used 52 train, 24 validation and 70 cross-set test events. Latest cross-set balanced accuracy was 0.389 and attack-like recall was zero. It remains a failed research pilot.
- No human temporal training process is running. The custom trainer is a Python module and the remote SSH admin interface rejects direct Python execution. No shell wrapper or executable disguise has been used to bypass that restriction.
- FFmpeg 4.4.2 is installed on Oracle. AirTLab frame proxy is complete with 1363 train and 225 validation frames at 1 fps and 320px. The test split remains untouched. Human frame classifier airtlab-frame-classifier-20261220-r1 is active for up to 30 epochs. At epoch 2, validation top-1 accuracy is 0.8578 on 225 frames. This remains a frame-level proxy, not clip or temporal aggression performance. The source manifest and reserved test split remain unchanged.
### Dog data actually acquired and used
- Ultralytics Dog-Pose: 6773 training images and 1703 validation images with 24 dog keypoints. Used by the active auxiliary dog-pose run. Stanford Dogs imagery is research-only.
- PRS Group28 dog skeleton annotations were used for ordinary-behaviour baselines. Labels cover walking or running, eating or drinking, playing alone, lying or sleeping, sitting and standing. There is no aggression or threat class.
- TigDog was evaluated as an ordinary dog-action source. Its labels do not represent aggression or threat.
- Dog Play Pant Zenodo recordings were used for a growl-versus-other-dog-calls audio pilot. Zenodo and the bundled README show inconsistent CC BY 4.0 versus CC BY-NC 4.0 terms. The stricter non-commercial interpretation was applied. A growl event is not an aggression label.
- Seven dog reference videos are held for label QA: two Wikimedia CC BY-SA 3.0 and five PLOS supplementary clips. New PLOS aggressive-bimodal video is 19.084 sec, Commons CC BY 4.0. SHA256 52a8aaa6347e52b9d637dcce3a050ab0b1e7f60b36a1364992924b2123da3b06. Reference-only.
- Dog Emotion Dataset v2 has 3200 train and 800 test images labelled sad, angry, relaxed and happy. The model card declares CreativeML OpenRAIL-M and says the data are Kaggle-based. These are facial-emotion labels, not observable threat behaviour. Not used for dog-threat training.
- The West Bengal free-ranging-dog study is present only as structured observations and video identifiers. The public files do not expose a downloadable video corpus. It remains an author-access lead.
- Mendeley v5 dog-fireworks facial-landmark dataset (DOI 10.17632/swk97wxzzg.5) declares CC BY 4.0 and includes manual ethogram behaviour coding plus two ZIP archives of CSV facial landmarks extracted from video frames. It is not raw video. Public metadata is visible, but the v5 data and file APIs return HTTP 401 without client credentials. Not acquired. Treat as fear/distress auxiliary data, not aggression labels.
### Pretrained human model acquisition and rejection
- Aleris X3D plus ResNet18 was downloaded from Hugging Face revision b7682b5495416292e9a9d1ebe051e6865e986ebd. The ONNX file is 69756296 bytes with SHA256 dff225ca8db8458a19fed216ee6f8e86b61cf051d5ae60e6f44056754d7a7243.
- Its model card declares Apache 2.0 and specifies 16 frames at 224 pixels. It describes a custom training dataset without enough provenance. ONNX Runtime is not installed, so this checkpoint has not been evaluated or integrated.
- GitHub Musawer1214/Fight-Violence-detection-yolov8 supplied nano and small YOLOv8 weights. Repository metadata has no formal licence field although its README claims MIT. Both failed smoke tests on AirTLab validation clips and remain quarantined.
- The YOLO11n-pose checkpoint failed under Ultralytics 8.2.70 because C3k2 was unavailable. The active dog-pose run uses the compatible YOLOv8n-pose checkpoint.
### Environment and promotion state
- FFmpeg was installed from configured Ubuntu 22.04 repositories. dill 0.3.9 was added to the AWARESPAN CPU virtual environment for loading the third-party YOLOv8 small checkpoint.
- New runs and acquired weights remain on the Oracle training volume. No Raspberry Pi production model, runtime manifest, speaker warning, siren or deterrence action was changed.
- All new models remain research-only. Promotion requires rights review, source and label QA, group or subject-independent validation, independent evaluation, false-positive review, edge testing and an explicit owner decision.

The authoritative scope is docs/AWARESPAN_ACTIVE_TRAINING_SCOPE.md. Only the three solid branches are active: Person→Aggression, Person→Weapons, Animal→Dogs→Angry threat/Not angry. Dashed branches (other human threats, other animals, fire/other hazards) are future-only.

## Active workstreams

| Branch | Dataset / status | Constraints |
|---|---|---|
| Person→Aggression | AirTLab 350 clips / 175 paired-view action groups; research proxy only | Violent/non-violent is not a complete aggression label. Historical test consumed; do not tune or report it as a fresh test. Need new subject/event-disjoint data. |
| Person→Weapons | Open Images V6 intake; 9,444 train, 372 validation, 1,101 held-out test candidates | One generic weapon class mapped from dagger, handgun, kitchen knife, knife, rifle, shotgun, sword and generic weapon. Per-image CC BY 2.0 license filter and attribution. No gun/knife subtype claim. |
| Dogs→Angry threat / Not angry | Weak image-only Kaggle emotion proxy prepared (3,996 unique images); actual behaviour model still blocked | Angry expression is only a weak signal. Happy/relaxed→not_angry; sad→uncertain. Not a behaviour model; expert/ethological validation required. |

## Person→Aggression baseline

The AirTLab-only temporal run completed 21 epochs and selected epoch 13. Validation balanced accuracy was 1.000 on 40 clips / 20 source-action groups. The one-time held-out test was 0.833 clip balanced accuracy (36 clips) and 0.875 group balanced accuracy (18 groups), with 0.833 group accuracy. This is a small source-action-disjoint research proxy, not participant-independent and not a reliable real-world performance claim. Bus Violence was excluded. See docs/experiments/2026-12-19-owner-scope/human-aggression-airtlab.md.

## Weapon dataset provenance

Source: https://storage.googleapis.com/openimages/web/download_v6.html. Annotation files are CC BY 4.0; selected image records are individually filtered to CC BY 2.0 and retain author, title, author-profile, landing-page and source URLs in attribution.jsonl. Training negatives require a human-verified absence of the parent Weapon label and no positive child weapon label. Official train/validation/test splits are preserved; test remains untouched for one final evaluation. Dataset manifest: datasets/manifests/weapon_open_images_v6.json. Builder: scripts/prepare_openimages_weapon.py.

The previous 557-image Roboflow generic-weapon experiment is preserved but paused/replaced after 11 epochs with mAP50 0.019. Do not resume or promote it. The unrelated Bus Violence run and its checkpoints are preserved but out of scope.

## Dog threat-data gap

The current dog run is an image-only facial-emotion weak proxy, not the actual dog threat-behaviour model. The Mendeley free-ranging-dog source exposes behaviour observations/video identifiers but no public media files; the Mangalore video dataset is CC BY-NC-ND and excluded; the Roboflow Aggressive/Passive source lacks provenance and could not be exported for audit. Actual threat training remains blocked until behaviour-labelled, rights-cleared media with dog/event-disjoint splits is available. See datasets/manifests/dog_threat_behavior_candidate.json.

## Training and storage

Train only on the standalone AWARESPAN Oracle VM and persistent volume. The VM is not a Coneale worker and is not a Pi proxy. Pi is inference-only. Video uses portable_video; object detection uses YOLO; do not mix modalities or task labels. All experiments write under /mnt/awarespan-training-data/runs/awarespan/. No research model automatically deploys.

## Promotion gates

Require source/license audit, label/visual QA, group/subject-aware validation, independent held-out evaluation, false-positive and false-negative review, edge latency/RAM testing and an explicit owner decision. Research labels are log-only; no speaker, siren, deterrence, Pi deployment or cloud fallback.

## 2026-12-19 dataset reconciliation and additional source review

The populated weapon dataset is weapon-open-images-v6-ccby20-v1 (7,380 train / 292 validation / 852 test images). Its attribution file contains 10,917 source records, each declaring https://creativecommons.org/licenses/by/2.0/; annotation terms are CC BY 4.0. The v2 directory is incomplete (9,444 label files, zero training images and no validation/test splits) and is not eligible for training. Registry and dataset manifest point to v1. Visual QA remains a hard gate; the official test split remains reserved.

Additional dog data review:
- PRS Group 28 supplies 202 ordinary dog-behaviour clips and 147 human-dog interaction clips, but no explicit threat/aggression class. Its labels cannot be repurposed as threat/not-threat. Source video rights are third-party and restricted to non-commercial research/education.
- K9-Bench has 907 dog videos and 4,744 QA pairs with ethologically grounded tasks. Its terms prohibit creating derivative datasets without written consent, and YouTube video rights remain with their owners; do not train on its media absent permission.
- TigDog offers ordinary frame-level dog actions, not aggression labels; any auxiliary use requires license verification.

The weak dog facial-expression proxy has been paused (not deleted); its checkpoints are preserved. It is not a dog threat model.

## Human aggression data candidate: VID (not acquired)

Harvard Dataverse lists VID: A Comprehensive Dataset for Violence Detection in Various Contexts (DOI 10.7910/DVN/N4LNZD), with 3,020 short clips (1,510 violent / 1,510 non-violent), 3–12 seconds, and participant-recorded street/classroom/domestic/other scenarios. The Dataverse API reports CC0 1.0 metadata and fileAccessRequest=true; the associated Data in Brief article states CC BY-NC 4.0 and academic/research/instructional use. These terms/access signals need reconciliation before acquisition. Participant/actor IDs and a participant-disjoint split are not established from the public metadata. Treat it as a candidate only, not training-ready data. Do not infer broad aggression from clip-level violent/non-violent labels.

## Person/dog baseline benchmark (2026-12-19)

Built class-specific evaluation-only subsets from the official Open Images V6 validation split, filtering images to per-image CC BY 2.0 and retaining author/title/landing-page attribution. Annotation terms are CC BY 4.0. The person set has 220 images (120 positive, 100 human-verified negative); the dog set has 183 images (120 positive, 63 human-verified negative). No official test split was used.

The existing COCO-pretrained YOLOv8n at 416px on the Oracle VM CPU achieved:
- Person: precision 0.713, recall 0.607, mAP50 0.614, mAP50-95 0.457; ~9.3 ms/image.
- Dog: precision 0.907, recall 0.809, mAP50 0.917, mAP50-95 0.818; ~9.5 ms/image.

These are small validation-subset results for presence detection only. They are not aggression/threat metrics, not a Pi 5 benchmark, and not production acceptance. Expand the validation set and test on representative edge-camera footage before any promotion.

Further dog-behaviour source review:
- The Dog Clip dataset used in a 2024 canine video study is not publicly distributable due to copyright; the paper says access may be requested from the original dataset authors. It is a potential collaboration/request route, not an acquired dataset. DogEmo's public segmentation clips do not establish a threat-behaviour label set.
- Roboflow's Dog Emotion Videos reserve lists 1,873 images and classes Aggressive/Anxiety/Fear/Happy, but has no documented temporal behaviour protocol or reliable source-video provenance. Excluded as an emotion-image proxy.
- WildDog-Videos has eight African wild dogs with frame-level tracking/ethogram labels, but files are restricted and the species is not the domestic dog target. Not used.

High-value dog-video access lead: Free-ranging Dog Behavioural Dynamics at Seasonal Fairs (Mendeley DOI 10.17632/gsvmfgxcfs.1; CC BY 4.0). The West Bengal study covers 14 fairs and 167 unique free-ranging dogs; the paper describes 5–15 minute videos and behaviour observations including aggressive, territorial and vigilance states. Labels were derived through instantaneous scan sampling (about two scans/minute), not event-boundary annotation. The public dataset page exposes the licence but no visible file inventory; its API requires OAuth. Request a de-identified video-only subset and codebook from the authors before any acquisition. This is a strong local ethology lead, but not yet training-ready.

Potential author-access requests (not sent):
- Free-ranging Dog Behavioural Dynamics at Seasonal Fairs: corresponding author Anindita Bhadra (abhdra@iiserkol.ac.in). Request only a de-identified video subset, ethogram/codebook, dog/video grouping, event-level labels if available, and explicit consent/redistribution terms; exclude GPS and unrelated person metadata.
- Dog Clip dataset: Cátia Correia-Caeiro (ccorreicaeiro@lincoln.ac.uk) is a source-dataset author contact listed in the associated research literature. Request a threat-relevant subset and verify whether labels are observable growl/snap/lunge/bite behaviours rather than emotion proxies.

Ethology reference for dog threat annotation: the 2018 Scientific Reports study “Online videos indicate human and dog behaviour preceding dog bites and the context in which bites occur” coded 143 bite videos and pre-bite behaviour in 56. It is useful for designing an observable interaction/context annotation rubric, but the source YouTube clips are not a licensed training corpus. Do not download or repackage them for training without rights.

Additional human aggression source review:
- Violence-Cap advertises CC BY 4.0 for 10,907 frame-caption-label triples across 1,991 RLVS videos, but it is frame-level and its underlying RLVS video rights remain separate. Not a temporal video replacement.
- UFSD advertises 604 violent/non-violent videos for academic research and requires a signed request; source clips are from public social platforms. Treat as request-only until source rights, consent and participant grouping are verified.
- SPHAR aggregates 7,759 clips from 14 classes but inherits mixed source terms (public, non-commercial, research-only, author permission). No blanket repository license; only individually cleared subsets could be used.
- UniDataPro's simulated fight dataset is marked CC BY-NC-ND 4.0 and the full footage is paid/limited-preview. No-derivatives terms make it unsuitable for model training/derived weights.

## Additional source audit (2026-12-20)

PRS Group 28 was metadata-audited (no MP4s downloaded): 202 dog-only clips (196 valid), 68 source videos/66 dogs; labels are walking_run (30), eating_drinking (23), playing_alone (26), lying_sleeping (50), sitting (37), standing (36). No threatening/growl/snap/bite class. Dog-only clips cite Bilibili (120) or YouTube (82), so do not acquire absent rights clearance.

Its 147 human-dog interaction clips (144 valid) have playing_together (40), petting (39), hand_feeding (35), no_interaction (33). Sources include YouTube (52), Pexels (43), Mixkit (3), SmartHomeBench (9), InterPet (7), unresolved/project IDs (36). Pexels/Mixkit are only candidates after exact item-page licence verification. Pexels bars use depicting identifiable people in a bad light; do not use for aggression labels. Mixkit has Free and Restricted licences; verify each item. The CC BY 4.0 dataset-card licence applies to annotations/manifests/skeletons, not blanket re-licensing of third-party MP4s. Possible non-threatening interaction reference only.

RWF-2000 is a 2,000-clip human violence candidate, but the official repository disallows modification/redistribution and commercial use without SMIIP Lab approval, and says videos are currently unavailable due to privacy concerns. Do not download third-party mirrors or train without written permission.


## Parallel research updates (2026-12-20)

### Human physical-aggression refit
A separate AirTLab train/validation-only refit completed from 274 training clips / 137 paired-view source-action groups and 40 validation clips / 20 groups. Best epoch 1 achieved 0.9286 group validation balanced accuracy. The 36 previously evaluated test clips were not opened or evaluated in this run. The candidate remains non-participant-independent and a limited violent/non-violent proxy, not a comprehensive physical-aggression model. Research only; not deployed.

### Dog threat branch
The PRS Group28 CC BY 4.0 skeleton annotations (170 usable dog sequences; no MP4 source videos downloaded) were used for a five-class ordinary-behaviour baseline. Group split: 102 train / 40 validation / 28 test, with zero dog/source-video group leakage. Validation balanced accuracy 0.6027; held-out balanced accuracy 0.6067. Test recall for standing was 0.0 (two examples). This weak model is NOT a dog-threat model. Actual threat training remains blocked pending rights-cleared temporal footage with observable growl/snarl/lunge/snap/bite labels and dog/event-disjoint evaluation. The University of Edinburgh Dog Aggression teaching video is listed under a CC BY-NC collection, but its official Kaltura download endpoints returned HTTP 404; no video was acquired and no mirror was used.

### Weapon CCTV and occlusion sources
The official University of Seville Mock Attack archive was acquired, SHA-256 verified, safety checked and extracted. It contains 5,149 matched JPEG/XML pairs across Cam1 (607), Cam5 (1,031), and Cam7 (3,511), with 1,714 handgun, 797 short-rifle, and 210 knife annotations; 3,615 frames have empty annotations. The 20 recording-segment groups must remain intact across partitions. XML labels contain no explicit occluded or truncated positives, so this is a real-CCTV domain benchmark, NOT a concealment-labelled dataset. It is CC BY-NC 4.0 and research-only; any derivative model must not be promoted to commercial/production use without a separate rights basis.

A 141-image synthetic Simuletic CCTV sample was acquired under CC BY 4.0, with 141 YOLO label files and 269 person/weapon annotation rows. It is a small-object and occlusion-robustness candidate; actual person-occlusion must be confirmed per image before assigning that label. Keep its six synthetic scene groups intact and do not present synthetic results as real CCTV performance.

Concealment requirement: the detector target is a weapon that remains partly visible but is partially occluded by a hand, body, clothing edge, or carried object. An ordinary RGB camera cannot infer a weapon that is completely hidden behind opaque clothing with no visible evidence. The current Open Images training job is generic weapon presence; a concealment-specific training/evaluation phase remains separate and has not been accepted or deployed. Synthetic or person-overlap augmentation must be evaluated separately from naturally occluded real examples.

No model from these experiments has been promoted to the Raspberry Pi or production manifest. Non-commercial datasets remain isolated research assets.


### Dog interaction-context baseline (not threat model)
The PRS Group28 paired person/dog skeleton annotations provide 144 valid clips across hand-feeding (34), no interaction (33), petting (39), and playing together (38). Skeletons only were acquired under CC BY 4.0; no raw MP4 was acquired. A grouped split by dog, person and source video yielded 99 train / 22 validation / 23 test clips. The baseline performed poorly: 0.375 validation balanced accuracy and 0.3583 held-out balanced accuracy; petting recall was 0.0 and play recall 0.1667. Preserve only as a failed auxiliary baseline. It is not a threat classifier.

### Open Images V6 explicit weapon occlusion audit
The original CSV's IsOccluded and IsTruncated labels were audited only for the downloaded CC BY 2.0 filtered train/validation images, after reproducing weapon-box parent/child suppression and near-duplicate removal. Train: 5,510 boxes, 2,433 IsOccluded (44.16%), 1,166 IsTruncated, and 1,044 occluded boxes whose weapon bbox overlaps an annotated Person bbox by at least 15% of weapon area. Validation: 257 boxes, 35 IsOccluded (13.62%), 44 IsTruncated, and 16 with the same Person-box overlap screen. The official test split was not accessed. Person-box overlap is only a candidate association; it does not prove the person is the occluder. The current YOLO conversion omitted these flags, so a separate occlusion-aware fine-tune is needed after the generic base run completes.

## 2026-12-20 autonomous research runs

### Dog acoustic event pilot (not a threat model)
- Source: Dog Play/Pant, Zenodo DOI 10.5281/zenodo.18972388.
- 30 annotated recordings / 17 dog identities; 198 timestamped Growl events. Balanced-by-identity event selection produced 452 clips (198 growl, 254 other dog calls).
- Train/validation/test groups are dog-disjoint: 15 train identities, dog 06 validation, dog 02 test.
- Best epoch 2; validation balanced accuracy 0.792; one-dog test balanced accuracy 0.761 (46 clips), growl precision 0.731 and recall 0.826.
- Checkpoint SHA-256: 7e2794cb0b252160c6249b88e78d8e72b86b03952db08df2266fab0b502bf04f.
- Semantics: acoustic growl event vs other dog calls, in dog-human social-play recordings. This is not aggression or threat recognition. Growling alone must not cause a threat decision.
- The Zenodo record says CC BY 4.0 while its bundled README says CC BY-NC 4.0. Applied the stricter non-commercial terms and held the weights off the Pi pending author clarification.

### Human physical-aggression temporal refit
- New train/validation-only run: human-airtlab-trainval-only-8f128-20261220-r2.
- 8 frames / 128px; 274 training clips and 40 validation clips across disjoint source-action groups.
- Best epoch 1; validation group-balanced accuracy 0.929. The official test media was never opened. Participant identity metadata is absent, so the run is not participant-independent. No production promotion.

### Weapon person-occlusion follow-on
- Generic Open Images V6 detector completed 40 epochs; validation precision 0.680, recall 0.480, mAP50 0.543, mAP50-95 0.379.
- Follow-on fine-tune adds person-associated occlusion candidates (676 unique training images; 14-image occlusion validation subset; 15 epochs requested).
- It reports generic and occlusion-only validation separately. Official test split remains untouched. It is research-only and not deployed.

### Autonomous supervisor
- ml_pipeline.training.research_autopilot runs as awarespan-research-autopilot.service under the dedicated Oracle VM user.
- It checks training PIDs/reports every 10 minutes, launches only manifest-authorized jobs, uses a bounded three-attempt retry policy, records state under /mnt/awarespan-training-data/artifacts/autopilot/, and audits official source metadata every 12 hours.
- loginctl user lingering is enabled so the supervisor survives logout and starts after reboot.
- Human and dog-threat footage are not auto-acquired when file access or upstream video rights are unclear. No production Pi manifest or deployed model is modified.

## Dog threat video source expansion — 2026-12-20

Priority author-access leads now include:
1. Meints et al. (2018), University of Lincoln: 2 sets of 16 real six-second video stimuli covering stiffening/staring, growling, snarling, snapping, biting, avoidance/distress signals and relaxed controls; three dog-behaviour specialists reviewed expression. Contact kmeints@lincoln.ac.uk. Video rights and AI-training permission still required.
2. Cimarelli et al. (2016), University of Veterinary Medicine Vienna: controlled threatening-approach videos from a 220-dyad study; explicit aggression coding (growling, snarling, snapping) and appeasement/retreat/passive categories. Anonymised supplementary data exists; raw-video rights and access require author approval. Contact giulia.cimarelli@vetmeduni.ac.at.
3. Owczarczak-Garstecka et al. (2018), University of Liverpool: 143 bite videos, with 56 videos receiving detailed pre-bite human/dog behaviour coding. Supplementary tables are CC BY 4.0, but source YouTube videos remain third-party assets. Contact s.owczarczak-garstecka@liverpool.ac.uk; alternate Carri.Westgarth@liverpool.ac.uk. No mirror downloads.

The 60-video predatory-sequence ethogram (Broseghini et al., 2024) is retained as methodology/context only. Predatory search/chase/bite must not be silently relabelled as dog aggression.

### AWARESPAN video inference input
- Added ml_pipeline.inference.video_input.VideoInputProcessor for video-file, camera-index and stream-source ingestion using OpenCV.
- Samples frames at a configurable rate, preserves source frame indices and timestamps, routes sampled frames through deployed visual adapters, and forwards ordered rolling frame windows to deployed temporal-video adapters.
- Added InferenceRouter.route_video() with the same registry eligibility rules as other modalities.
- Current state is explicit: per-frame object detection can run on a video, but no deployed temporal dog-threat classifier is registered yet. The processor returns this limitation in its result rather than fabricating behaviour predictions.
- Added focused tests for frame sampling, timestamps, bounded processing and invalid FPS handling.
- This is research-branch infrastructure only; no deployed Pi manifest or model was changed.
### DVIDS public-domain working-dog media acquisition — 2026-12-20
- Acquired 10 DVIDS working-dog MP4s under source-page PUBLIC DOMAIN notices. Files are in datasets/external/dog-dvids-controlled-apprehension-20261220. Total about 1.2 GB. All 10 files were SHA-256 hashed. Source page HTML is in datasets/external/source_probe.
- Apprehension candidates: DVIDS 965133 (Zecki controlled-aggression demonstration), 866176 (820 BDG bite demonstration), 742055 (PMO controlled-aggression training), 342774 (Ellsworth controlled aggression and apprehension), 594319 (security-forces dog bite training).
- More apprehension candidates: DVIDS 872371 (45th SFS bite training), 976540 (509 SFS water aggression training), 859968 (Nellis bite-work and obedience), and 993035 (Creech AFB controlled-aggression demonstration).
- Context-only DVIDS 993689 covers a drug-detection dog and handler. Its listing mentions controlled-aggression work at the kennel, but this video is not explicitly a bite or apprehension event. Do not use as positive without manual segment review.
- Acquired 3 routine context videos in datasets/external/dog-dvids-routine-context-20261220: DVIDS 667831 (obedience and detection drills), 395040 (routine training and handler bonding), and 819192 (obstacle course, patrol and search). Total about 76 MB.
- Routine-context clips are not ground-truth safe/not-threat labels. They are reference material only and require event-level review before use.
- DVIDS clips depict military/police working dogs in controlled training scenarios. They are not representative of ordinary household or free-ranging dogs and must remain a separate source domain.
- Do not directly mix DVIDS footage into the domestic-dog threat class without an explicit domain label and separate evaluation split.
- The acquired videos have NOT yet been manually segmented, event-annotated or used for model training. No dog/event-disjoint split exists yet.
- DogEmo 2024 Harvard Dataverse is a CC BY-SA 4.0 access-request candidate with five emotion labels and segmented VP/AP datasets. API metadata shows fileAccessRequest=true for dataset files. Fear/frustration are emotion-risk proxies, not aggression events. Original DogClips media remains copyrighted. Naturalistic dog-threat training still needs rights-cleared event labels.
### InterPet4D benign interaction-context acquisition — 2026-12-20
- Acquired four single ego-camera clips from InterPet4D v1.1 at pinned Hugging Face commit 7835a62bbe1ca3a37cb9957186700b1eb6e40c44. Dataset licence is CC BY-NC 4.0. Four videos plus captions total about 149 MB.
- Clips cover dog01, dog03, dog11 and dog12. Captions describe owner-led recall, sit, wait, paw/hand touch, guided movement, lying and petting interactions. Each clip is HEVC 1200x1600 with AAC audio and passed ffprobe. SHA-256 hashes are recorded in the acquisition notes.
- This subset is benign interaction context only, not a safe/not-threat label or aggression negative set. Keep under non-commercial terms, group splits by dog and participant, and do not deploy.
- The full InterPet4D video tree is about 81.4 GB with many synchronized views. Only one ego-view was acquired per selected dog. No additional camera views were downloaded.
### Updated live training status — 2026-12-20
- Human AirTLab frame proxy airtlab-frame-classifier-20261220-r1 completed 19 epochs. Best checkpoint validated at 0.938 top-1 on 225 frames in both PyTorch and ONNX. CPU inference was 10.3 ms per frame in PyTorch and 10.8 ms in ONNX. These are weak frame-level proxy results, not aggression-event recognition.
- Dog pose auxiliary YOLOv8n-pose run ultralytics-dog-pose-finetune-20261220-r3 reached epoch 6. Box mAP50 was 0.96853 and keypoint mAP50 was 0.18114. Epoch 7 is in progress. The pose head is weak. This is posture pretraining, not a threat model. A cross-source probe sampled 41 frames from four InterPet4D clips and saved 30 pose label files. Dog detection was intermittent. Mean CPU inference was 633 ms per sampled frame at 256px. This does not establish robust cross-source pose performance.
- Weapon Open Images V6 r2 was stopped after validation mAP50 regressed 0.51375 to 0.46315 to 0.38665 over epochs 1 to 3. New r3 restarts from the original checkpoint with AdamW lr0 0.0002 for 8 epochs. Epoch 2 validation mAP50 improved to 0.54042, precision 0.62339 and recall 0.54775. This is near the original baseline but not yet a meaningful gain. It remains active. Official test remains reserved.
