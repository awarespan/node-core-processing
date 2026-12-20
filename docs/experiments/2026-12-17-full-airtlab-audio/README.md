# Semester 5 research-only benchmark
The complete AIRTlab dataset was verified against the official pinned Git tree
(1f7747e104301ccaa82ef5a2f6804b51ced1c398), yielding 350 clips from 175 recorded
actions. Train/validation/test: 274/40/36 clips; paired views are kept together.
Prior pilot assignments are preserved. Source is staged, from one environment;
the split does not establish participant independence or external validity.
The metadata audit and exact file index accompany this report; no source media
or research-derived weights are redistributed.

The full MobileNetV3 + GRU CPU benchmark uses a frozen encoder, class-weighted
head training, validation selection, then a one-time held-out test of the
selected checkpoint. The benchmark is not a production deployment.

Audio: the official MediaPipe YAMNet artifact (4,126,810 bytes) and label mapping
were verified against published SHA-256 hashes, then run via an isolated
LiteRT Python environment. The ESC-50 subset is pinned to revision
33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6; consult upstream LICENSE for source
attribution (ESC-50 CC BY-NC 3.0; ESC-10 CC BY 3.0).
Ten distinct recordings from five categories were benchmarked; 9/10 strict
top-five matches, median 4.3 ms per 0.975 s window. This is a small smoke test
with possible AudioSet overlap, not threat-detection accuracy. No audio output
or active deterrence is used. Source: https://github.com/karolpiczak/ESC-50
Model: https://huggingface.co/litert-community/MediaPipe-AudioClassifier-YAMNet

S3D comparison: same group-disjoint 24 train and 12 validation clips, one view
per action, two identical linear head protocols on frozen encoder features.
This is a small exploratory comparison, not a deployment gate.
