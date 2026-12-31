# Person→Aggression: AirTLab-only research baseline

Run: human-airtlab-224px-16f-20261219-r1. Dataset: 350 AirTLab clips / 175 paired-view source-action groups. Bus Violence is excluded.

- Training: 274 clips (94 ordinary, 180 violent), 137 source-action groups.
- Validation: 40 clips (14 ordinary, 26 violent), 20 groups.
- Test: 36 clips (12 ordinary, 24 violent), 18 groups.
- Best checkpoint: epoch 13 of 21; SHA-256 32636b34a1d511bf005234e4b4b8e64299abb8897be254309e4770573b142a37.
- Validation balanced accuracy: 1.000 on 40 clips / 20 groups.
- One-time held-out test: clip accuracy 0.806, clip balanced accuracy 0.833; group accuracy 0.833, group balanced accuracy 0.875.
- Report: /mnt/awarespan-training-data/artifacts/experiments/human-airtlab-224px-16f-20261219-r1-final-test.json.

Limitations: labels are violent/non-violent, only a physical-aggression proxy. Paired camera views are grouped, but participant identities are unavailable; the split is not participant-independent. Sample sizes are small. This is a research candidate only, log-only, not production-ready.
