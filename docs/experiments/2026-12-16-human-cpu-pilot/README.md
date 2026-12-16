# Human-action temporal CPU mechanics pilot — 2026-12-16

Executed on the physical Raspberry Pi 5, using the running microSD card
with owner approval for a small sample only. The inaccessible dedicated
card is no longer a prerequisite for this limited pilot.

Dataset: pinned AIRTlab academic release, 12 clips (6 paired acts; 36,017,535
bytes). The 3 paired groups per class minimize remaining transfer bytes
after the initial interrupted acquisition. This is a biased throughput
sample, not representative. Retain same-act camera views in the same split.
Each of train, validation and test contains four clips (two per class).
All selected Git blobs matched upstream; ffprobe verified video metadata
(64.47 seconds total). No media is committed. Source labels were used for
the mechanics check; independent annotation and subject-disjoint
validation remain pending. The held-out test set was not evaluated.

Frozen MobileNetV3-Small encoder + GRU temporal head, one epoch, CPU,
four frames at 96x96, max two samples per class, one thread. Model weights
and index SHA-256 are recorded in report.json.

Observed train accuracy 50%, loss 0.909740; validation accuracy 50%,
loss 0.747577. Both confusion matrices are [[2,0],[2,0]] (ordinary,
violent label order): the classifier predicted ordinary for all examples.
This is NOT adequate recognition performance, and deployment remains off.

Checkpoint: pilot.pt, 4,321,106 bytes, SHA-256
eeb56ef60ace779503eb0231a5669d5852b0745c1351dbe5de1b1b0a3cf3076b.
Stored only in the local training-runs directory. Publishing learned
weights requires a separate redistribution-rights check and model review.

Resource observations: 2.6 GiB available RAM before/after, no swap used;
temperature 54.3 to 62.0 C; 8.7 GB free disk after; 63 MB total pilot
storage including retained extra verified clips. The production inference
service and auto-updater remained active. No Oracle GPU resources used.

Dataset selection JSON and numeric report are committed for reproducibility.
Next: curate a larger and more diverse, subject-separated academic dataset
on adequate storage; verify labels and test false-positive challenges.
Do not activate this model or fund a full GPU run on the basis of this result.
