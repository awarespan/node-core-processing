# AWARESPAN ML training

Train only on the standalone Oracle AWARESPAN VM; Raspberry Pi remains inference-only. Python 3.11 uses pinned CPU PyTorch/torchvision, OpenCV-headless, and Ultralytics 8.2.70. Keep datasets and checkpoints outside Git on `/mnt/awarespan-training-data`.

Inspect `training_jobs.json` and dataset manifests. `python -m ml_pipeline.training.train_from_manifest --job <id>` is validation-only. Execution requires `ML_TRAINING_ENABLED=true` and `--execute`; outputs stage under the persistent `runs/awarespan/vision-training` folder. The current generic weapon job is `weapon_general_research_v1`, one class only. The gun/knife fine-tune remains blocked.

Temporal aggression uses `portable_video`; this is separate from YOLO object detection. AirTLab is a physical-violence proxy and its historical test is consumed. Dog threat behaviour requires separately acquired and reviewed behaviour labels before training. No research run deploys automatically.

## Canonical multi-branch strategy

Follow [the AWARESPAN multi-branch training strategy](../../docs/AWARESPAN_TRAINING_STRATEGY_20261228.md) for the separation of person/dog presence, human aggression, dog threat, weapons and later audio-visual fusion. A monitor or supervisor is not a trainer; only verified training processes and completed run reports count as progress.
