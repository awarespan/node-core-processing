# Threat decision change — 30 December 2026

## Policy boundary

Person and dog presence are observations, not threat verdicts. A visible weapon is a distinct observation. The current visual pipeline creates a **provisional operator-review candidate** only when a weapon bounding-box centre falls inside a detected person's bounding box.

This spatial association does not establish possession, intent or attack. Overlapping people, perspective, loose clothing and false weapon detections can create incorrect associations. The candidate path sends an operator-review event only; it does not activate a siren, strobe or emergency escalation.

No temporal human-aggression classifier or dog-threat classifier was added. Dog presence, fear, growling, barking, posture or expression alone must not be labelled a threat.

## Diagnostic evidence

A replay of 14 ordinary AirTLab validation midpoint frames changed from 12 Tier 1 person and two Tier 2 gun outputs to 12 ordinary person observations, one spatially associated person/weapon candidate and one unassociated weapon observation. These clips lack weapon annotations, so this is a regression diagnostic only; it is not a weapon precision measurement or a field false-alert estimate.

## Offline incident persistence

Incidents are inserted into SQLite before REST or MQTT transmission. The queue uses stable event IDs, ignores duplicate inserts rather than overwriting existing retry state, and removes a row only after a successful send. A delivery lock prevents the background replay worker racing the immediate send path. If persistence fails, delivery is postponed rather than sending an unrecorded incident.

These changes improve local durability but do not by themselves establish end-to-end exactly-once delivery. Backend idempotency, network fault injection, and actual acknowledgement semantics still require acceptance testing.

## Multi-dog localisation

Uploaded images may use a second, higher-resolution COCO dog pass (416px and 640px) followed by overlap suppression to improve individual dog box recall. The additional pass is limited to uploaded images; live Pi frames retain the bounded one-pass profile. This is a localisation improvement, not dog identity tracking or dog-threat classification.

## Deployment status

The changes are committed to source main but have **not** been activated on the Raspberry Pi. The live runtime and model profile were left untouched. Before a controlled rollout, repeat the live-camera acceptance suite, test overlapping people and one-second escalation behaviour, verify real REST/MQTT failure and acknowledgement handling, and measure Pi latency and CPU load.

R4/R5 weapon checkpoints remain research candidates. No new weight was promoted, and dataset rights restrictions remain in force.
