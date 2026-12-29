# AWARESPAN ML production release gate

This gate implements the proposed acceptance targets in AWARESPAN_Implementation_Plan.pdf. They are engineering criteria, not claims that any current model has passed.

A model can move to APPROVED or DEPLOYED only when its exact checkpoint SHA-256 matches the registry, every dataset is authorized for the declared release target and explicitly deployment-eligible, and a final source-group-disjoint test set was locked before training and evaluated once. The report must be checksummed and include sample counts. Label review and uncertainty/abstention behaviour must pass.

Operational evidence must show at most one false alert per camera per 24 hours. The target edge profile must have measured p95 latency and Pi visual inference must sustain at least 5 FPS. The remote registry release and asset must match the same SHA-256 and remain verified for 72 hours. Explicit owner approval must name approver, timestamp and target profile.

Proposed task targets: weapon precision >= 0.90 and recall >= 0.90; human-aggression balanced accuracy >= 0.90; dog-threat balanced accuracy >= 0.85; and audio-event macro-F1 >= 0.85. These are separate gates: presence detection does not qualify as behaviour or threat recognition.

Commercial release additionally requires explicit commercial-use authorization for the model and every underlying dataset. Research-only or non-commercial data cannot pass a commercial release gate.

Existing DEPLOYED registry rows predate this gate and are not retroactively changed by this code. Run the registry audit and resolve its blockers before any new promotion. Research candidate publication remains separate from deployment promotion.


## Task semantics are part of the gate

- Weapon detection is a visible-weapon presence/localization output; weapon presence alone does not imply aggression or a threat decision.
- Human aggression requires temporal behaviour evidence. Person presence, pose, or facial expression alone is insufficient.
- Dog threat requires temporal threat-behaviour evidence. Dog presence, fear, growling, or barking alone is not a positive threat label; evidence must include an appropriate action sequence.
- Audio event recognition remains an event label, not a threat classifier by itself.

The registry checks these task-specific semantic assertions in addition to metrics. This is deliberate: a model cannot pass by scoring well on an easier but semantically different task.
