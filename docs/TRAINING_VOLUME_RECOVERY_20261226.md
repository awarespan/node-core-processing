# AWARESPAN training-volume recovery — 2026-12-26

The Oracle training VM has a separate persistent OCI data volume mounted at /mnt/awarespan-training-data (label AWARESPAN_DATA). Retain and detach this volume when replacing the VM; do not select it for deletion. Reattach it at the same path on the replacement VM.

Archive path on that volume: artifacts/archives/20261226/.

It preserves the training repository Git bundle, tracked diff, untracked files, six Open-Images-only weapon research checkpoints, training args/results, attribution, model SHA-256 inventory, dataset sizes and rights notes. Ignored .env files and raw datasets are not included.

Restore the repository with the commands in the archive README. This procedure was tested: restored HEAD matched and Git reported the same 64 status entries as the original.

The six checkpoints are research-only, not deployment-approved. Open Images images are CC BY 2.0 and annotations CC BY 4.0. YOLOv8-derived weights are AGPL-3.0 by default; check full source compliance or obtain appropriate rights before redistribution/deployment: https://www.ultralytics.com/license.

Simuletic CC BY-NC conflict, AirTLab redistribution, StanfordExtra, PRS/APT-36K, FSD50K and Dog Play/Pant assets remain restricted or unresolved and were not externally published. Scripture AI is separate. The runtime remote model source map remains empty for additional research models.

This is a recovery archive on the same volume, not an independent backup. No billable OCI volume backup was created. Do not delete the data volume when retiring the VM.
