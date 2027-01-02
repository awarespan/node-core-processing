# Threat decision change, 30 December 2026

This VM checkout remains undeployed. The active Raspberry Pi configuration and model have not been changed.

The runtime now treats person and dog detections as observations. A visible weapon whose box centre falls inside a detected person's box creates a Tier 2 threat candidate. It preserves the person and weapon labels and uses the weaker detection confidence. A weapon without that spatial association remains an observation. No temporal aggression or dog threat capability has been added.

The spatial rule is provisional. It cannot establish possession, intent or attack. Overlapping people, loose clothing, perspective and erroneous gun detections can create false candidates. The replay of 14 ordinary AirTLab validation midpoint frames changed from 12 Tier 1 person and two Tier 2 gun outputs to 12 ordinary person, one associated person–gun candidate and one unassociated gun observation. These clips lack weapon annotations. This is a regression diagnostic and cannot estimate field false alert rates.

Incidents now enter SQLite before network delivery and use a timestamp plus random event ID. A failed send leaves the row for replay. A successful send removes it. SQLite insertion failures postpone delivery. This does not establish end-to-end exactly-once delivery or evidence persistence. Backend idempotency and actual acknowledgement must be tested with REST, MQTT and network faults. The queue worker may race an immediate send, relying on backend idempotency.

Visual inference errors are recorded separately from successful empty detections and cause the frame to be skipped by the main loop. Existing tests passed. A compile attempt initially failed because existing bytecode directories are not writable. Compilation passed with a temporary bytecode directory.

Before Pi activation, review the remaining ordinary-clip gun candidate, verify weapon class mapping, test overlapping people and one-second escalation, add track consistency, validate no physical deterrence on experimental candidates, and run the real offline incident and client acceptance suite. R5 has not been selected for deployment.
