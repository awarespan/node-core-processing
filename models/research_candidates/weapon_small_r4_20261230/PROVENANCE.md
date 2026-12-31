# Weapon detector R4 — research candidate baseline

Source run: `weapon_small_r4_20261230` on the dedicated AWARESPAN training VM.
Training data: registered Open Images V6 subset; images CC BY 2.0, annotations CC BY 4.0.
Validation: 8,732 train entries are recorded in the R5 child run; R4 full-candidate metrics: precision 0.5620, recall 0.5164, mAP50 0.5402, mAP50-95 0.3698. The 14-image occlusion subset is diagnostic only (precision 0.7222, recall 0.3846, mAP50 0.4580, mAP50-95 0.3485); person overlap is not physical-occlusion ground truth.
Held-out test was not accessed. Source report status: research-only.

**Status: NOT DEPLOYED.** This is staged for controlled comparison with R5 only. It is outside `models/deployed`; no runtime manifest or active inference selection was changed.

SHA-256: `dc8f4ebc0b29a01d4ed09bafcc47de16cbd89efad52317cc0e4d33c6fec69207`
