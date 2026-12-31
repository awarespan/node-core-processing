# VID external evaluation — acquisition and execution gate

## Official dataset record

- Dataset: VID: A Comprehensive Dataset for Violence Detection in Various Contexts.
- DOI: https://doi.org/10.7910/DVN/N4LNZD
- Paper: https://doi.org/10.1016/j.dib.2024.110875
- Harvard Dataverse is the publisher.
- DataCite DOI metadata queried from the AWARESPAN Oracle VM on 2026-12-26 records CC0 1.0 Universal for the dataset. This is separate from the paper/article's CC BY-NC 4.0 license.
- The paper describes 3,020 original clips and 3,020 processed/pose-masked variants, not 6,040 independent source recordings. The original set is balanced: 1,510 violent and 1,510 non-violent clips.
- The paper describes footage recorded by 72 voluntary participants, mostly on handheld smartphones. It reports only ten CCTV clips in each class. It describes participant consent and University of Asia Pacific ethics approval.

The dataset is useful as an external-source academic evaluation, but it is not a strong CCTV-generalization benchmark and its volunteer-recorded clips should not be equated with spontaneous real-world surveillance incidents.

## Acquisition is still blocked

The official Harvard Dataverse file-list/API endpoint returned HTTP 403 / automated bot challenge from the Oracle VM. The DataCite REST API is reachable and its deposited DOI rightsList records CC0-1.0 for version 2.0. This is the dataset rights field in the DOI metadata, not merely DataCite's own metadata license. However, the official Dataverse file manifest remains blocked by HTTP 403, so exact file IDs, the blurred variant, file-level/custom terms and media checksums are still unverified. No VID media has been downloaded.

Before evaluation, obtain and verify the official Dataverse version and file list:

1. Record the official file IDs, filenames, sizes, directory structure, release version and provider checksums.
2. Identify the exact face-blurred files and confirm that the selected files are the processed/masked versions. Do not use raw identifiable footage.
3. Verify whether participant IDs and recording/session IDs are available. Do not invent or infer these identifiers. The source authorization manifest declares the available identity granularity: clip_only suppresses both source-group and participant metrics; source_recording permits recording-group metrics only; participant_id permits participant-level grouping and bootstrap confidence intervals. If IDs are absent, the evaluator withholds those metrics rather than fabricating them.
4. Preserve the original source labels and create an explicit reviewed label-map JSON. Do not guess labels based on filenames or directory names.
5. Keep every VID record in the external_test split. It must not be used for checkpoint selection, threshold tuning, fine-tuning, or training after evaluation.

Do not bypass Harvard's automated access controls or substitute an unofficial mirror for the official release.

## External manifest format

The CSV requires these columns:

    path,label,source_id,split,variant,sha256

Optional grouping fields:

    clip_id,source_group_id,participant_id

Every row must use:
- source_id: vid_harvard_2024
- split: external_test
- variant: blurred

Paths must be relative to the dataset root, non-symlink, and contained inside that root. The evaluator verifies every media SHA-256, rejects duplicate media, and rejects any file whose SHA-256 appears in the AIRT-Lab reference manifest.

Example label map only (confirm the exact official source labels before use):

    {
      "non-violent": "ordinary_activity",
      "violent": "violent_action"
    }

The evaluator requires a source-authorization JSON with matching source ID, CC0-1.0 rights metadata, owner research authorization, and explicit true flags for official file-manifest verification, media checksum verification and evaluation authorization. The current VID access-review manifest intentionally fails these gates until the missing file data is verified. The evaluator uses the saved two-class AIRT-Lab checkpoint and its 8-frame/128-pixel preprocessing. It computes clip-level metrics, source-group metrics where recording groups have consistent labels, and participant-cluster bootstrap confidence intervals only when genuine participant IDs are supplied. It uses argmax and exposes no threshold-tuning option.

## Evaluator implementation

The reusable, evaluation-only implementation is:

- ml_pipeline/training/external_video_evaluation.py
- tests/test_external_video_evaluation.py

The tests exercise split, source ID, blurred-variant, path traversal, file integrity, AIRT-Lab overlap, duplicate-media, label-map and metric guards. The evaluator does not train or alter the checkpoint. It refuses to overwrite an existing report.

## Command template after official acquisition and review

    python -m ml_pipeline.training.external_video_evaluation \
      --dataset-root /mnt/awarespan-training-data/datasets/registered/vid-harvard-cc0-v1 \
      --manifest-csv /mnt/awarespan-training-data/datasets/registered/vid-harvard-cc0-v1/external_test.csv \
      --label-map-json /mnt/awarespan-training-data/datasets/registered/vid-harvard-cc0-v1/label-map.json \
      --source-authorization-json /home/ubuntu/awarespan/repo/datasets/access_reviews/vid_2024_access_review.json \
      --expected-source-id vid_harvard_2024 \
      --checkpoint /mnt/awarespan-training-data/runs/awarespan/human-airtlab-edge-128px-8f-20261222/candidate.pt \
      --encoder-weights /mnt/awarespan-training-data/datasets/awarespan/snapshot-20261218T190302Z/data/weights/mobilenet_v3_small-047dcff4.pth \
      --reference-manifest /mnt/awarespan-training-data/datasets/awarespan/manifests/airtlab-physical-aggression-proxy-v1.csv \
      --output /mnt/awarespan-training-data/artifacts/ml-evaluations/vid-human-external-test.json

This command is intentionally not run until the official file list, blurred variant, grouping identifiers and source labels have been verified.
