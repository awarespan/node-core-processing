# Weapon detector R5 — research candidate only

Source: dedicated AWARESPAN training VM
Run: `weapon_small_r5_960_20261230`
Checkpoint: `train/weights/best.pt`
Parent: R4 best checkpoint (`dc8f4ebc0b29a01d4ed09bafcc47de16cbd89efad52317cc0e4d33c6fec69207`)
Training data: registered Open Images V6 subset; images CC BY 2.0, annotations CC BY 4.0.
Run metadata: 8,732 train entries; 292 validation images; held-out test was not accessed.
Purpose: research-only 960px small-object refinement; controlled ablation from R4.

**Status: NOT DEPLOYED.** No R5 evaluation report/acceptance result was available in the source run at transfer time. This file is deliberately outside `models/deployed`; the active manifest and runtime model selection were not changed. Do not use as an operational threat detector until full validation, rights review, and an explicit promotion.

SHA-256: `2ec0719205dd82f9158790b993ff5e76b0a87a97e8f663061143439de5f3bee4`
