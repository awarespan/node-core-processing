# AWARESPAN ML Recovery Audit — 2026-12-26

## Executive decision

AWARESPAN does not currently have a threat-detection model that is validated for deployment. The existing work is not lost: one human-aggression candidate and several weapon specialists warrant controlled evaluation, while the latest dog-audio auxiliary experiment is invalidated by a label-schema mismatch.

The recovery strategy is to **salvage and independently test existing specialists before starting new training**. The autonomous campaign supervisor is paused. No training, deployment, checkpoint publication, or dataset publication is authorized by this audit.

## Live training host and controls

The dedicated Oracle training VM was checked on 2026-12-26:

- RAM: 31 GiB total; approximately 28 GiB available at inspection.
- Persistent ML volume: approximately 88 GiB free.
- Root filesystem: approximately 89% used; avoid filling it with datasets, caches, or checkpoints.
- No model-training process was active at inspection.
- The long-running `research_autopilot --loop` process was paused with SIGSTOP. Its process and state are preserved. Its internal task ledger is stale and is not evidence of a successful evaluation. Do not resume it until its queue, launcher, completion detection, and evaluation gates are repaired.

All research datasets and model weights remain on the dedicated ML volume. This document contains no media, dataset payloads, model checkpoints, or secrets.

## Candidate assessment

### Human aggression

Existing candidate:

- Run: `human-airtlab-edge-128px-8f-20261222`
- Held-out report: 36 clips across 18 groups.
- Clip-level balanced accuracy: 0.875.
- Group-level balanced accuracy: 0.833.
- Candidate checkpoint SHA-256: 5ecf7fa6416ec13456811412db77958154c40db8aad60eb5c81264839a7464c2.
- Held-out report SHA-256: 31747d38a0f212abf29bdf2192e3410d99ffea5b85a218c56bf168a68b690ab4.
- Test index SHA-256: eb2082612feb138483c85a4fcec672818bc1e7331b4e3d06b721e345ad3d4334.

The report records that the grouped test was evaluated once after validation-based checkpoint selection, with no retuning after the test. Preserve that locked result; do not reuse it for threshold selection or additional training.

This is promising enough to preserve and investigate, but the test sample is too small to establish robust generalization. The groups only keep paired camera views of the same source action together; there are no participant identity labels, and the report records that video metadata was not checked. The manifest explicitly marks the candidate as not participant-independent. Before any further training or promotion, verify recording/source grouping, label quality, subject separation and metadata, then obtain a genuinely separate source/domain test. The task remains a limited physical-aggression proxy, not a comprehensive human-aggression detector and not bus-only violence classification.

### Human candidate reproducibility and external evaluator (updated 2026-12-26)

The missing human run provenance has been recovered and verified:

- Source commit: bb25c173ed8ae19953f8f30f18caa941cae92bb8 (Expand AWARESPAN training and inference pipeline).
- Trainer: ml_pipeline/training/portable_video.py; SHA-256 99923bc40acbbf1c976e11b9a1582c3d817c44a08f97c7e7ade45ac7eda7a6c8. The hash matches the exact file stored in the source commit.
- Encoder SHA-256: 047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f.
- Training config: CPU, 8 frames at 128 px, batch 8, seed 42, lr 0.0005; early stopped after 21 epochs, selected epoch 15.
- Owner authorization is recorded for non-commercial research/education on the standalone AWARESPAN training VM only. Commercial use, redistribution and Pi deployment are not authorized.
- The recovery branch's temporal_pilot.py and temporal_features.py match the original training revision byte-for-byte. The broader portable_video.py wrapper differs, so the standalone external evaluator uses the matching temporal_pilot model and video decoder instead of that wrapper.
- The saved checkpoint loads strictly with all 246 state tensors matching. A checksum-verified training clip decoded to an 8 x 3 x 128 x 128 tensor and produced finite two-class logits. This is a preprocessing/load smoke test only, not an accuracy result and not a held-out evaluation.
- A new evaluation-only script, ml_pipeline/training/external_video_evaluation.py, and tests/test_external_video_evaluation.py are implemented on the recovery branch. Fifteen unit tests pass, covering locked split/variant/source checks, path traversal and symlinks, media/reference SHA-256 validation, overlap and duplicate rejection, explicit labels, metrics, recording groups and missing participant IDs. The evaluator rejects anything other than a separate external_test manifest, an explicitly blurred media variant, reviewed label mapping, SHA-256-verified files, and media not overlapping the AIRT-Lab reference set. It does not train, tune thresholds or alter the checkpoint.

VID's DataCite DOI metadata records CC0 1.0 Universal at dataset level. The article itself has a different CC BY-NC 4.0 license. The official Dataverse file-list endpoint remains blocked by HTTP 403 from Oracle, so the file IDs, hashes, blurred-file mapping and participant/session fields are still unverified. No VID media has been downloaded; follow docs/VID_EXTERNAL_EVALUATION.md and do not run the external evaluator until that official file manifest is available.

### Visible weapon detection

The strongest existing Open Images V6 specialist selected for independent testing was:

- Run: `weapon_open_images_v6_refine2b_20261221`
- Training: 20 epochs; validation mAP@0.50 0.56059 and mAP@0.50:0.95 0.39287.
- Held-out test: 852 images, 767 annotated instances.
- Test precision: 0.677.
- Test recall: 0.519.
- Test mAP@0.50: 0.548.
- Test mAP@0.50:0.95: 0.399.
- Checkpoint SHA-256: 4cf378391188d92bf7039563ffe3c3635d016ea49f688fcc7adfd3f7635212d5.
- Test image+label index SHA-256: 6882798da61d059b11bf29b035b642a9f6425afa92e572d52038c411322ac0ad.
- Evaluation log SHA-256: a1bf8d578193eaa7194fa5eda4430fe078af1279bd7a09788d464ad1bf1fa2c4.
- Fixed-threshold diagnostic at confidence 0.25 / IoU 0.50: 421 true-positive matches, 346 false negatives, and 244 false positives across 852 images.
- 68 images had at least one missed instance; 40 positive images had no correct detection. 22 of the 332 negative images had at least one false detection.
- Error-audit JSON SHA-256: 610a3575578be84b2f281c2ea6d048f1efa8ad623ff806179a7a3774fd863bc1.

The test was run on the dataset's separate registered test split, not on the validation split. The fixed-threshold count above is a descriptive object-matching audit, separate from the PR-derived mAP metrics; it is not a threshold-selection result. Recall is not adequate for safety-critical alerting. The listed errors need manual visual review for small/occluded objects, annotation quality, and confusing negatives, followed by a separate camera/domain test before deciding whether fine-tuning is worthwhile.

A CCTV-adapted non-commercial candidate is not ready for evaluation: its Cam7 test YAML points to a directory that does not exist. Correct the test manifest/path before using that split. The CCTV dataset is CC BY-NC 4.0 and research-only; do not deploy or commercially use that candidate.

The person-occlusion fine-tune reduced validation mAP relative to its base model and should not be promoted. A general weapon run with near-zero mAP should be rejected.

### Dog behaviour and audio

The PRS group28 behaviour experiment covers ordinary behaviours such as eating, lying, sitting, standing, and walking/running. It contains no aggression labels. Its score must not be described as dog-threat detection.

The TigDog checkpoint failed held-out evaluation. Dog pose and VideoMAE components can remain as feature extractors, but neither posture nor vocalization alone establishes aggression.

The Barkopedia-only experiment `unified-av-research-20261224-v1` is invalidated by a confirmed class-vocabulary mismatch:

- The adapter and model define activity classes in different orders.
- The adapter and model define environment classes in different orders.
- The adapter maps `bathroom` to its own class zero, while the model interprets class zero as `indoor (general)`.
- Several source labels are outside the model vocabulary. Some are marked invalid and discarded; there is no documented, reviewed alias policy for the remaining labels.
- The evaluation path writes NaN for evaluation loss rather than calculating it.

Do not resume or fine-tune that checkpoint. First establish one canonical, versioned label vocabulary, explicit reviewed aliases, rejection of unknown labels, and tests proving adapter/model index equality. Recompute all class distributions and baselines after the repair. Environment classification is auxiliary, not a substitute for threat detection.

The source audit also found independent training/evaluation defects:

- The trainer's activity and environment category arrays are ordered differently from the adapter's encoded indices. For example, adapter activity index 0 means alerting to sounds, while the trainer interprets index 0 as rest; adapter environment index 1 means indoor (general), while the trainer interprets index 1 as near window.
- The trainer's train_epoch accumulates per-batch accuracy under a metric named macro_f1, suppresses metric exceptions, and assigns the final batch loss divided by the number of batches instead of accumulating all batch losses.
- evaluate_epoch always returns eval_loss = NaN. Its metric keys are eval_macro_f1, but the early-stopping and final-summary code looks for macro_f1; consequently the expected validation macro-F1/best-epoch tracking is not populated.
- The pipeline takes samples from both the publisher's train and validation folders, then randomly repartitions all those rows into new train/validation/test groups. It therefore does not preserve the supplied validation partition as a locked validation set.
- The two CSVs reuse 500 audio_id strings, but all 500 corresponding train/validation WAV pairs have different SHA-256 hashes. The shared IDs alone do not prove duplicate media; use content/source identity, not the bare ID, for leakage checks.

These issues mean the experiment's own training summary and split construction are not dependable. Fixing only class weights would leave the fundamental defects in place. Keep the old checkpoint quarantined and rebuild the experiment from a corrected data contract.


### PRS frozen-split audit (2026-12-27)

The committed audit_prs_dog_manifests.py utility was run against the two actual Oracle manifests and the local PRS video folder. It verified zero active train/dev/val/test overlap across dog and source-video identifiers for the dog-only manifest, and across dog/person/source-video identifiers for the interaction manifest. Excluded rows were not counted as active splits. The interaction manifest has nine excluded identifiers that also occur in active rows in each grouping field; these do not create active-split overlap. The audit could not establish local video-file coverage because neither CSV contains a recognized relative media-path field. Full aggregate results and manifest hashes are recorded above; the machine-readable report remains on Oracle at artifacts/ml-evaluations/prs-dog-manifest-audit-20261227.json and is not a media artifact.

The five focused regression files passed on Oracle: 5 PRS audit tests, 20 dog schema tests, 5 growl-fold audit tests, 33 external evaluator tests and 16 temporal-window builder tests (79 total). The relevant Python modules also passed compileall. These are software/data-integrity checks, not model-performance validation.

### Dog threat detection and data gap

Existing candidates were audited on 2026-12-26:

- PRS Group 28 frozen manifests were audited on Oracle 2026-12-27 using valid active splits only (train, dev/val, test); invalid and excluded rows were kept separate. Dog-only manifest: 233 rows, 201 valid/active (train 31, dev 137, test 33), 32 invalid; five ordinary labels (walking/run 56, lying/sleeping 47, sitting 36, standing 39, eating/drinking 23). Dog IDs (81 unique) and source-video IDs (83 unique) had zero overlap across active splits. Interaction manifest: 147 rows, 121 valid/active (train 75, val 22, test 24), 26 invalid and 23 excluded; four benign labels (no interaction 33, petting 31, hand-feeding 29, playing together 28). Dog, person and source-video IDs had zero overlap across active splits; nine IDs in each grouping column appeared in both excluded and active rows, which is not active-split leakage. All valid rows in both manifests have source notes. The local folder contains 202 MP4s, but neither manifest exposes a recognized relative media-path column, so per-row local-file coverage was not established. The manifests contain no aggression/threat labels. Annotation/manifest CC BY 4.0 does not supersede original video/platform terms; no redistribution or deployment permission is inferred. Manifest SHA-256: dog-only b61142fa58e4a98696acfb51a2cefc0030c4beff75fbc7ea250f66ad178ffd8f; interaction ad9a1a27db3c285115b4db630047219374ece4bdab73d8d253f6f815b871c6f8. Oracle report SHA-256: fac80e2eb80ea5864542d75328eec85186449d9d5c36f7f3c4f01438370787d3. The previously reported fused five-class test (33 clips; accuracy 0.667, balanced accuracy 0.669, macro-F1 0.653) was iteratively reused and is not a clean final benchmark; report SHA-256 1831f02d1a6dc3221740c8e72c86095456ace0f6d26c1d23deb4dbfbceaa6333, fused checkpoint SHA-256 c6b843a5e4edf57dbc58eadf8ecebfc583bb322fd637c6b2cfe441467175552a.
- TigDog: 192 intervals across six ordinary action labels; test accuracy 0.075 and balanced accuracy 0.10. It is not a threat dataset. Report SHA-256: af6eafe315e4e3c76c62add29e046afd7cf32ff6419ec50b9acf86e3aec892ba.
- Growl-event classifiers: the three archived reports use genuine dog-disjoint train/validation/test groups: 15 training dogs, one validation dog, and one held-out dog per run. The same validation dog was reused across the three runs, while three distinct dogs were held out for test. The filename grouping key maps one-to-one to the 17 dog IDs in the source metadata. The held-out test sizes were 46, 78 and 210 annotated examples. Per-fold growl precision/recall were 0.731/0.826, 0.632/0.923 and 0.551/0.971. The source archive MD5 in all three reports is 655f4ea80ebdc1c2cd5ac0c7eee4b5d3, exactly matching the Dog Play Pant archive acquired below; these are same-source held-out-dog folds, not an independent dataset test. Across the three folds (n=334), the pooled confusion matrix is [[56,111],[10,157]]: specificity 0.335, growl precision 0.586, growl recall 0.940, balanced accuracy 0.638, and growl F1 0.722. This is an acoustic growl-event detector under dog-human play conditions, not aggression or threat detection. Only 3 of 17 dogs appear in the pooled test folds. Report SHA-256 values: 4c772c4ece3967bcee52a6a54ef0b6784bd7b4984fd21ae722c53edbe9dd4a1c, e408ffea3a52f2d2840d73a2e635b8ad20c22a5072f79838d96979ff20878fc1, ee7216854bad47f87db40c0bad0d8b3a99334764678bd08ebd6d3ddcbae657f2.
- Dog emotion image proxies use subjective facial emotion labels, not ethological threat-behaviour ground truth. The source image rights/provenance are also incomplete or inconsistent. Do not promote them as aggression models.
- Harvard DogEmo AP face data is emotion/context image data, not temporal aggression ground truth; its supplied test covers only Fear and Frustration, and the parent Dog Clips corpus has separate copyright restrictions.

#### Dog Play Pant benign-play audio source (acquired, not independent)

- Official Zenodo record: DOI 10.5281/zenodo.23806945, CC BY 4.0. The small README, semicolon-delimited metadata CSV, annotation ZIP and audio-only session-recording ZIP were acquired from the official record. The 43.4 GB raw audio/video archive, participant-profile spreadsheet, and sample videos were not downloaded.
- The 376,734,434-byte audio-only ZIP matches Zenodo's published MD5 655f4ea80ebdc1c2cd5ac0c7eee4b5d3, SHA-256 339465a8754e5ad85356e1221a244135b54d7ada19acf5b7ba908c5aa4c61389, and passes ZIP CRC validation.
- The processed, pseudonymized dataset at datasets/external/dog-play-pant-audio-only-zenodo-23806945 contains 30 original WAV sessions from 17 dogs, 7,481.926 seconds total. Twenty-seven sessions were recorded with a Sennheiser ME66 microphone and three with an ME64; all are 48 kHz. AppleDouble sidecar files were excluded. Names, ages, sex, breed, weight, dates, locations and annotator identities were not copied into the processed dataset.
- session_manifest.csv contains SHA-256 for all 30 WAV files and leaves split=unassigned_dog_group until a future dog-group split is explicitly designed. Session-manifest SHA-256: 455bdc259cb75f31879990e994da3db4fdb0f1296293c97ffcb309b7dce597ca.
- sound_events.csv has 5,016 timestamped event rows from the first annotation layer and expert-reviewed second layer. The second layer includes 198 growl events (147.1 seconds) across 13 sessions and 10 dogs, 1,294 pant events and 163 grunt events. All 30 recordings are dog-human social-play sessions; these sound-event labels are not threat/aggression outcomes.
- Important reuse correction: the original growl models already trained on this exact archive (same source MD5). The acquired copy therefore supports integrity/reproducibility and source inspection, but not a new external evaluation. Do not report a second evaluation on these sessions as independent validation. The new report-only utility ml_pipeline/training/audit_dog_growl_folds.py reproduces the three archived dog-held-out folds from their JSON reports and has five regression tests.

#### Free-ranging dog dataset: observation tables only

- Mendeley DOI 10.17632/gsvmfgxcfs.1, CC BY 4.0, describes observations across 14 West Bengal seasonal fairs and includes aggressive/territorial behaviour derived from video-based field observations.
- The official public Mendeley file manifest contains only two CSV files: fair_data.csv (~940 KB) and README.csv (~2.2 KB). It contains no video recordings. The README identifies sensitive/precise context fields including fair/site location and individual dog identifiers/photos; the observation CSV was not downloaded, and none of its location- or dog-identification-rich content was imported.
- This is a possible ethological/context-label reference only, not a video training or external test dataset.

A useful scientific reference was identified: Cussen, Lu and Reid, PLOS ONE (published 19 November 2025), studied violent intraspecific aggression in 137 dogs using archival model-conspecific screening videos. Its data availability points to Zenodo DOI 10.5281/zenodo.17253397; that Zenodo record contains only an 81.1 KB S2 Datasets.xlsx file, not the source video footage. The linked CC BY 4.0 Figshare behaviour inventory and tables can inform definitions and analysis, but they cannot train a video model. The paper is about dog-to-dog intraspecific aggression and must not be treated as ground truth for dog-to-human threats. Sources: https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0335278 and https://zenodo.org/records/17253397.

A further annotation-design source was reviewed:

- Epperlein et al. (2022), PLOS ONE, separates a short context window (2–5 seconds before the interaction) from the later observed interaction/outcome. The paper used 18 dog clips across aggressive, playful and neutral contexts; its supplementary materials list three example dog videos (one for each context), not a large dog dataset. The dog subset is dog-dog interaction footage. Three independent experts per species reviewed context categories; reported agreement across study clips/species was 83%. The study found people particularly poor at identifying dog aggression. This is useful for annotation design, not model training or a general dog-threat benchmark. Source: https://doi.org/10.1371/journal.pone.0277783.
- K9-Bench (arXiv:2607.02680, 2026) provides a 70-behaviour expert ontology and long-horizon action/context/interaction QA design. Its gated HF release only distributes QA metadata, splits and YouTube IDs/URLs, not source videos. Its CC BY-NC 4.0 applies only to QA/metadata; terms prohibit redistribution and derivative datasets without written consent. We have not accepted the gated terms, accessed the dataset, or retrieved its linked video content. Paper: https://arxiv.org/abs/2607.02680; terms: https://huggingface.co/datasets/ogmen/K9Bench.

The dog annotation schema now separately models interaction context (aggressive/playful/neutral/uncertain), subsequent observed outcome (attack/harm, play continues, no further interaction, other, uncertain), and the final reviewed threat assessment. These are not interchangeable labels. Context/outcome windows are ordered and independently evidenced; incomplete windows require uncertainty.

**Dog decision:** keep the pose estimator as a perception component only; keep ordinary behaviour and growl models as auxiliary research only; do not train a dog-threat classifier until we have temporally annotated, source-identified, rights-documented threat and non-threat footage. Separate dog-directed aggression from human-directed threat, and include neutral, affiliative, play, avoidance and uncertain examples. An observed posture, emotion label, growl, or breed must not alone be treated as proof of threat. Seek lawful access to the referenced archival videos or build a consented, professionally reviewed annotation set. Keep a held-out dog/source split that is never reused for model selection.

A first code-level annotation foundation has now been added on this recovery branch:

- ml_pipeline/taxonomy/dog_behavior_schema.py defines the observed-event vocabulary, dog/human/unknown interaction targets, human-reviewed threat/not-threat/uncertain states, timestamp/source-group metadata, evidence links, and validation rules.
- tests/test_dog_behavior_schema.py covers twenty focused cases, including separate context/outcome windows, required event evidence, incomplete-window abstention, and guards against ambiguous-only threat assessments. All twenty passed using an isolated import harness; the Pi's minimal system Python lacks the repository's optional dotenv/pytest dependencies, so no packages were installed. A full project test run in the pinned training environment remains a required CI gate.
- docs/DOG_THREAT_ANNOTATION_PROTOCOL.md describes the draft annotation workflow and scientific boundary.

This is a data/annotation contract only. It is not wired into inference, it does not create labels for existing footage, and it is not a dog-threat model.


## Additional external-data audit (2026-12-26)

### Stronger human external-source lead: DVD (2025)

The Diverse Video Violence Database is now the highest-priority acquisition lead, subject to a signed Academic Research EULA. Its paper reports 500 long videos, approximately 2.7 million frames, frame-level violence labels, diverse footage (CCTV, phone, bodycam, dashcam and doorbell sources), rich metadata, and a manually checked 55/15/30 train/validation/test split. Four annotators performed the labeling with cross-annotation review. However, the database's violence scope includes physical altercations, crowd violence and weapon-based events; AWARESPAN must select and preserve event subtypes rather than relabel all violent frames as human aggression.

The official access page requires a permanent/continuing/tenure-track or equivalent academic Lead Researcher to sign the EULA using an official university email and university profile. PhD students and postdocs apply through their supervisor. Undergraduate eligibility is not explicitly explained. The EULA contents could not be reviewed in this audit, and the paper states that the videos were sourced from YouTube. Do not assume model training, output retention, publication, redistribution or commercial use is permitted. The correct request route is an eligible faculty supervisor contacting the curator (d.kollias@qmul.ac.uk) and confirming whether the student can be a permitted researcher.

The original whole-video evaluator was not suitable for DVD's 15–1,200 second videos and frame-level labels because uniform sampling across the full recording can miss brief events. A generic timestamp-aware window sampler and metadata-only window-manifest builder are now implemented and tested. A DVD-native annotation converter is still required after the EULA and native annotation schema are reviewed. The first evaluation must use only DVD's official held-out test partition; no fine-tuning, threshold tuning or calibration on that partition.

Source: https://sites.google.com/view/dimitrioskollias/databases/dvd and https://arxiv.org/abs/2506.05372. The machine-readable candidate registry and detailed acquisition plan are in datasets/access_reviews/human_external_candidates_2026-12-26.json and docs/HUMAN_EXTERNAL_SOURCE_ACQUISITION.md. A deterministic metadata-only frame-window manifest builder and timestamp-aware external inference path are implemented and pass 49 focused synthetic tests (33 external-evaluator tests and 16 temporal-window-builder tests); a further gate test confirms the actual DVD access manifest is refused while its EULA/file manifest remain unverified. The adapter consumes a reviewed intermediate segment CSV; the DVD-native annotation converter remains pending native schema/EULA review. For recordings containing both violent and non-violent windows, the evaluator bootstraps window-level metrics by source-recording clusters rather than forcing a single group label; participant bootstrap requires verified participant IDs.

### Human aggression sources

- **VID: A Comprehensive Dataset for Violence Detection in Various Contexts** is the strongest new candidate found for an external human-video evaluation. The paper describes 3,020 balanced clips (1,510 violent / 1,510 non-violent), 3–12 seconds each, recorded by volunteer participants/non-professional actors using mostly handheld cameras. Violence labels include street, classroom, domestic and other contexts; it is not a bus-only dataset and is not equivalent to spontaneous surveillance footage. The DataCite REST API for the dataset DOI returned version 2.0 and a deposited rightsList entry of CC0-1.0 (Creative Commons Zero v1.0 Universal). This is the dataset rights field in the DOI metadata; it is distinct from the paper/article's CC BY-NC 4.0 license and from DataCite's own CC0 policy for its metadata service. The official Harvard Dataverse file-list/API endpoints still return HTTP 403 from the Oracle VM, so exact file IDs, the face-blurred RGB variant, any custom file-level terms, participant/recording IDs, and provider media checksums remain unverified. No VID media has been downloaded. Do not evaluate until the official file manifest and media hashes are checked. If cleared, use it as a locked external evaluation of the existing human candidate first; do not fine-tune against that test.
  - Paper: https://doi.org/10.1016/j.dib.2024.110875
  - Dataset: https://doi.org/10.7910/DVN/N4LNZD
- **AIRT-Lab's 350-clip dataset** is the source used by the current human candidate, so it is not an independent external test. The two camera folders contain paired views of the same acted events; keep those views in one source group. **RWF-2000** on the Oracle volume contains only its original training folders in the available cleaned copy: 776 fight and 764 non-fight clips. No separate test split is present in this copy, so it cannot be used as an independent external test. The original project states that modification/redistribution and commercial use require SMIIP Lab approval. It is a CCTV fight dataset, not the definition of general aggression. Source: https://github.com/chuyueliao1/violence-detection.
- **Urban Fight Scene Dataset (UFSD)** advertises 604 violence/non-violence videos across buses, trains, metro railways, shops and other enclosed spaces. Its publisher says academic research only and requires a signed request form to obtain the videos. It may be a later supplementary research source after permission, but it is not acquired and must not be treated as available. Source: https://sites.google.com/view/violencedetection/home.
- The **Real Life Violence Situations (RLVS)** derivatives found online describe 2,000 binary-labelled clips, but third-party mirrors assert research-only/no redistribution without creator permission. Do not use a mirror as proof of rights. A frame-caption derivative called Violence-Cap is useful for understanding temporal annotation, but it is not a substitute for the original video rights or an independent raw-video test.

### Dog aggression sources

- Owczarczak-Garstecka et al. (2018), *Online videos indicate human and dog behaviour preceding dog bites and the context in which bites occur*, coded context for 143 YouTube bite videos and pre-bite human/dog behaviour for 56. This is highly relevant to event definitions, but it is bite-positive and not a balanced threat/not-threat dataset. The public video platform URLs are not an authorization to download/re-distribute or train on the clips. Seek author permission or use the paper to guide a consented annotation study. Source: https://doi.org/10.1038/s41598-018-25671-7.
- The 2019 **Canine-Behaviour** research paper describes 916 clips across 'angry', 'sad', 'happy', and 'submissive' emotion categories. Its best reported test accuracy was 0.455 for the two-stream CNN+LSTM model. The 'angry' label is an emotion proxy (e.g. teeth bared/tension), not a reviewed aggression/threat outcome; the paper does not establish usable redistribution rights for the videos. Do not repurpose it as threat ground truth. Paper: https://github.com/samtwl/Deep-Learning-Fine-Grained-Action-Recognition-Canine-Behavior/blob/master/paper/Deep-Learning-Fine-Grained-Action-Recognition-Canine-Behavior.pdf.
- The 2026 Mendeley canine-emotion collection describes approximately 127 videos in four emotion classes, with labels assigned through clustering, and is CC BY-NC-ND 4.0. It is not an aggression-event dataset; the no-derivatives restriction needs separate rights review before any transformed or model-training use. Source: https://data.mendeley.com/datasets/5g5hg9hrkv/2.
- **Pawgaze** exposes 7,120 text multiple-choice records for 923 YouTube scene identifiers, not the corresponding video files in the dataset repository. It is a behaviour-understanding benchmark, not a dog-threat video corpus. Source: https://huggingface.co/datasets/pawgaze/pawgaze.

### Weapon-domain sources

- The available Simuletic sample on Zenodo is 60 synthetic CCTV images (48 train / 12 validation) under CC BY-NC 4.0; it has no independent test split and contains no real incident footage. It may be useful as a tiny synthetic stress check, but cannot establish real-camera generalization. Source: https://doi.org/10.5281/zenodo.23484059.
- The related synthetic knife sample is likewise 60 images and CC BY-NC 4.0, not real incident footage and not a camera-independent test set. Source: https://doi.org/10.5281/zenodo.23484061.
- The local Cam7 test path remains absent. Do not substitute Open Images files and describe them as a CCTV camera-domain test.

The committed external evaluator has now been exercised without using VID media:

- Its 33 focused tests pass, including the rights/file-manifest gate, split/variant guards, AIRT-Lab overlap, path traversal, symlink, duplicate media, checksum and identity-granularity guards.
- A synthetic end-to-end run used two locally generated eight-frame videos with the real AIRT-Lab checkpoint and encoder. It completed decoding, preprocessing, inference and report writing. The final synthetic fixture report SHA-256 is 5984578c9e3d2bafb8ac6be26320099883446ad4bd2f218b53a577f22b5da1b8. This final run used group_unit=clip_only and asserted that source-group metrics and participant bootstrap were both null, even though the fixture CSV contained dummy grouping fields.
- The fixture's 0.5 accuracy is not model-quality evidence; this was a software integration check only. The VID access-review manifest remains blocked because official file IDs, file variant and media checksums are not verified. The final evaluator now suppresses source-group and participant results when the source manifest declares clip_only.

### Temporal-window evaluator integration (2026-12-26)

The committed timestamp-aware evaluator and metadata-only window builder were exercised together on six generated synthetic 8-second videos. Their reviewed fixture annotations produced 18 four-second windows at a two-second stride. The existing human checkpoint/encoder decoded and inferred each timestamped window successfully.

- All six source videos remained separate recording groups; every output window retained its source-video identity and original media checksum.
- Source-recording cluster bootstrap completed with 100 replicates over six recording groups. Group-level single-label classification was correctly withheld because each recording contained both classes. Participant bootstrap remained null because no participant IDs were supplied.
- The model predicted all 18 synthetic windows as ordinary activity: accuracy 0.333 and balanced accuracy 0.5. These metrics are meaningless as model-quality evidence because the videos were generated synthetic fixtures. The test verifies only video decoding, timestamp-bounded frame sampling, checkpoint inference, source-group aggregation and report writing.
- Synthetic temporal evaluation report SHA-256: 49d43610955e5d4c7f8637852e9e17c75f1a1d054bdef7000d2b8fbaab2d4387.
- The combined focused suite now contains 49 passing tests: 33 external-evaluator tests and 16 frame-window-builder tests, run in the pinned Oracle CPU environment.

The generic adapter consumes a reviewed intermediate segment CSV. It is not a DVD-native converter; the native annotation schema, EULA, official video manifest, file variant and source identity fields remain unverified. The DVD access manifest still blocks all processing until those gates are cleared.

**Data decision:** DVD is the strongest next human-source candidate if an eligible faculty lead can secure EULA access; VID remains a secondary volunteer-recorded robustness check pending official file-manifest verification. The DataCite DOI metadata records CC0-1.0 for dataset version 2.0, while the paper is CC BY-NC 4.0; neither fact substitutes for verifying the exact official files, variant, possible custom terms, and participant/source identifiers. Dog threat video remains the highest-priority data gap; the 2018 bite-video study is a permission/annotation lead, not an acquired dataset. No new media was downloaded in this audit.

## Recovery sequence

1. **Freeze autonomous execution.** Keep the campaign supervisor paused. No training until every run has a reviewed configuration, immutable manifest, group-disjoint splits, clear stop conditions, and an evaluation plan.
2. **Salvage human and weapon candidates.** Preserve checkpoints; independently reproduce the human report and inspect the completed weapon test metrics. Record confusion matrices and class/threshold-specific errors.
3. **Repair the audio schema.** Use one canonical source of truth for class names and indices. Add tests for label aliases, unknown labels, distribution counts, and metric computation. Retire the old Barkopedia checkpoint.
4. **Address dog-label scarcity.** Keep pose/ordinary-action components separate from threat labels. Acquire and review dog-threat data with dog/source-group disjoint splits before any threat training.
5. **Run small transfer-learning experiments only where justified.** Prefer pretrained backbones and small task-specific heads. Do not start from scratch or choose epoch counts in advance. Compare against simple baselines and stop when held-out metrics fail to improve.
6. **Promote only independently passing specialists.** Require unseen-source evaluation, precision/recall and confusion analysis, calibration/abstention, and documented rights. Keep uncertain cases explicitly uncertain.

## Git and data-handling policy

- Commit source code, tests, manifests, and documentation; do not commit datasets, video/audio media, model weights, caches, tokens, or other secrets.
- Record SHA-256 checksums for model/data artifacts and test manifests.
- Preserve all pre-existing worktree changes. Stage only reviewed paths.
- Use the personal `bchbenjamin` GitHub identity for publication.
- Research-only and non-commercial restrictions remain attached to affected datasets and candidates. A later commercial product requires a separate rights review and appropriately cleared training data.

## Immediate next gates

- [x] Reproduce and archive the weapon test metrics with checkpoint and test-manifest SHA-256 values.
- [ ] Review weapon false negatives and false positives; no retraining until error analysis is complete.
- [x] Recover and verify human candidate source commit, trainer/encoder hashes, checkpoint loading and video-decoder smoke test. Preserve the once-used test set; independent participant/source evaluation remains pending clearance of a separate external source.
- [ ] Obtain lawful, temporally labelled dog threat/non-threat video; the bite-video paper is a permission/annotation lead only. The draft annotation schema/protocol is in place, but integration and data collection remain open. Keep existing pose, ordinary-behaviour and growl components explicitly auxiliary.
- [x] Build and test the inference-only external human evaluator (33 tests plus a synthetic end-to-end smoke run); keep the official VID gate closed until the file manifest, face-blurred file IDs/hashes, file-level terms and recording/participant fields are verified. DataCite DOI metadata records CC0-1.0 for version 2.0; Harvard file-list access is still blocked, so no VID files have been downloaded.
- [ ] Ask an eligible faculty supervisor to confirm DVD EULA access and whether the undergraduate project researcher can be listed as a permitted researcher; review the full EULA before requesting media.
- [x] Implement and test the generic metadata-only temporal-window builder and timestamp-aware inference path (49 focused tests plus a six-recording synthetic smoke test).
- [ ] Review DVD's native annotation format and implement its source-specific converter only after EULA/access clearance; keep the official 30% test partition locked.
- [ ] Keep UCF-Crime and XD-Violence blocked until official media rights, source identities and annotation semantics are reviewed.
- [ ] Implement and test the canonical Barkopedia taxonomy, correct metric aggregation, and publisher-split preservation before any further audio experiment.
- [ ] Repair or replace the broken CCTV Cam7 test manifest before use.
- [ ] Keep the autopilot disabled until it becomes a review-gated scheduler with reliable process tracking and hard stop conditions.

**Current overall status:** research candidates exist; none is approved for production deployment.
