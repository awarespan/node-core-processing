# AWARESPAN Human External-Source Acquisition Plan

**Status:** research/access review only. No media from the sources below has been downloaded. Nothing here authorizes training, redistribution, deployment, or commercial use.

## Priority 1 — DVD (2025): Diverse Video Violence Database

Official access page: https://sites.google.com/view/dimitrioskollias/databases/dvd
Paper: https://arxiv.org/abs/2506.05372
Maintainer: d.kollias@qmul.ac.uk

The paper describes 500 long videos and approximately 2.7 million frames, with about 900,000 violent and 1.6 million non-violent frames. Video duration ranges from 15 seconds to 20 minutes. The published dataset partition is 55% train, 15% validation and 30% test; the authors say they manually checked the partition for data leakage. Four annotators performed frame-level violence annotation, with cross-annotation review. Per-frame metadata includes participant counts, event type/description, footage type, indoor/outdoor context and sound association. Footage types include mobile phones, CCTV, body cameras, dashcams, doorbell cameras and in-vehicle cameras.

This is the strongest human external-source candidate found so far because it combines multiple camera domains, long untrimmed videos, frame-level labels and contextual metadata. Its violence definition is broader than AWARESPAN human aggression: it also includes crowd violence and weapon-based incidents. AWARESPAN must therefore use reviewed physical-aggression windows while keeping weapon-only and other event types distinct.

### Access gate

The official page requires an Academic Research EULA. The Lead Researcher must hold a permanent, continuing, tenure-track or equivalent independent academic appointment at a university, sign the EULA, use an official university email, and provide a link to an official university profile. The page says postdoctoral researchers and PhD students must apply through their supervisor as Lead Researcher. It does not clearly describe undergraduate eligibility. The next step is for the university supervisor or another eligible faculty member to ask the curator whether the semester-project student can be listed as a permitted researcher.

The linked EULA could not be reviewed in this audit. Do not assume it permits model training, derivative model release, external evaluation, retention of outputs, publication of predictions, or commercial use until the exact terms have been read and approved. The paper says videos were sourced from YouTube; dataset access under the EULA does not automatically grant rights to redistribute or republish those videos.

### Evaluation protocol if access is granted

1. Use only the official 30% test partition for the first external evaluation. Do not fine-tune, tune thresholds, calibrate, or select epochs against it.
2. Verify source/video identifiers and check overlap against the AirTLab training/reference manifest before inference.
3. Build a temporal-window adapter. The current evaluator samples eight frames uniformly over a supplied video. For videos lasting 15–1,200 seconds, this can miss a short violent event. The adapter should form fixed-duration windows from frame-level annotations, include the annotator-specified context around event boundaries, and sample matched non-violent windows from held-out test videos.
4. Preserve the original video as the source group. All windows and segments from one video must remain in one source group. Only compute participant-level metrics if the permitted metadata actually identifies participants across videos; a participant count is not a participant identity.
5. Keep physical aggression, crowd violence, weapon-only events and other hybrid events distinct. A binary violence label must not silently become a human-aggression label.
6. Report window-level and source-video-level metrics, precision/recall, confusion matrices, false-positive context, false-negative context, calibration and abstention coverage. Treat the result as research evidence, not field safety validation.

## Priority 2 — VID (2024): volunteer-recorded robustness check

Paper: https://doi.org/10.1016/j.dib.2024.110875
Dataverse: https://doi.org/10.7910/DVN/N4LNZD

DataCite version 2.0 metadata records a dataset rightsList entry of CC0-1.0. The article itself is licensed CC BY-NC 4.0; these are separate rights records. The official Harvard Dataverse file endpoints have returned HTTP 403 from Oracle, so file IDs, the exact blurred RGB variant, any file-level/custom terms and media checksums remain unverified. No files have been downloaded.

The paper describes 3,020 unique clips, balanced between 1,510 violent and 1,510 non-violent clips, plus processed/masked representations. It reports 72 volunteers but only 10 violent and 10 non-violent CCTV clips; most footage is volunteer-recorded smartphone material. Use VID only as a volunteer/staged-action robustness check, not as broad CCTV generalization. Do not count raw/processed versions as independent source clips.

## Priority 3 — UCF-Crime (2018): CCTV-domain candidate

Official page: https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/
Paper: https://arxiv.org/abs/1801.04264

The official page describes 1,900 long untrimmed surveillance videos totaling 128 hours, with 13 anomaly categories and normal events. It lists a direct dataset download and a separate temporal annotation for testing videos. Relevant human categories include Assault, Fighting, Abuse and Robbery. The remaining labels include non-human-aggression events such as Road Accident, Arson, Burglary, Explosion, Shoplifting and Vandalism. Those categories must not be mapped automatically to human aggression.

The official download page does not state an SPDX/data licence or underlying source-video redistribution terms. Treat the dataset as rights-unverified until the maintainers confirm permitted academic model evaluation and output retention. Do not use a third-party mirror's CC0 label as proof of source-dataset rights.

## Priority 4 — XD-Violence (2020): large multi-scene weak-label candidate

Official page: https://roc-ng.github.io/XD-Violence/
Paper: https://arxiv.org/abs/2007.04687

The authors describe 4,754 untrimmed videos with audio, totaling 217 hours. Violent videos can have one to three co-occurring labels: Abuse, Car Accident, Explosion, Fighting, Riot and Shooting; normal activities form the negative class. The official page lists test videos and annotations separately.

This is useful as a large multi-scene research lead, but its labels are weak and multi-label. Preserve all event tags and their importance ordering. Car accidents and explosions are not human-aggression labels. The official page does not state a dataset licence or underlying media rights; no download or evaluation is authorized by this review.

## Not an external source — AIRT-Lab 350-clip dataset

The 350-clip AIRT-Lab dataset described in the 2020 Data in Brief paper (https://doi.org/10.1016/j.dib.2020.106587) is the source used by the current AWARESPAN human candidate. It contains 230 simulated violent and 120 simulated non-violent clips in Full HD. Two camera folders contain paired views of the same acted events. The actors consented to recording, but the current candidate has already used this source for training, validation and a small held-out test. It cannot be presented as an independent external test. Never separate the paired camera views across train/test groups.

## Acquisition decision

Ask an eligible university faculty lead to review the DVD EULA and confirm student access. If permitted, request DVD as the primary independent external evaluation source, then implement the temporal-window adapter before inference. Keep VID, UCF-Crime and XD-Violence blocked until each source's exact file list, variant, rights and checksums are verified. No training begins from these sources as part of the acquisition review.
