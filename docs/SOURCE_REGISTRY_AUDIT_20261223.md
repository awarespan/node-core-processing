# AWARESPAN source registry audit — 2026-12-23

## Conclusion
The source universe is much larger than the datasets used in the latest audio experiment. The repo has a historical source catalogue, dated addendum, individual manifests and local storage folders. They must be reconciled. This is an audit checkpoint, not a claim that every licence is legally verified.

## Existing records
- datasets/manifests/research_source_catalog_2026-12-20.jsonl: 86 physical lines at the latest filesystem check.
- datasets/manifests/research_source_addendum_2026-12-23.jsonl: 16 physical lines at the same check.
- 102 physical records before JSON validation, deduplication, aliases and lineage review; not necessarily 102 unique datasets.
- A metadata field still reports source_catalog_entry_count=82, conflicting with the 86-line count.
- datasets/manifests/README.md describes individual manifests and distinguishes proxy, excluded, candidate and out-of-scope sources.

## Storage locations and source families
Dataset folders exist under datasets/external, incoming, registered, candidates and processed on the Oracle volume. Discovered families include Barkopedia activity/environment and emotion; Dog Play/Pant Zenodo 18972388 and 23806945; DogSpeak/BarkSeq; dog-bite preceding-event data; DVIDS working-dog routine and controlled-apprehension material; dog-threat/neutral conspecific research; DogEmo VP and Harvard DogEmo/AP; PRS Group28 dog behaviour/skeletons; InterPet4D; PLOS dog aggression 2025; FSD50K; RWF-2000; bus-violence proxy; Open Images V6/V7 and weapon intake; OD-WeaponDetection; Simuletic CCTV/knife/weapon sources; TigDog; Ultralytics dog pose; Roboflow weapon material and discovery/probe folders.

This is not an exhaustive rights review. Generate a filesystem inventory and link every folder to its registry record/manifest; flag unmatched folders. Never infer licence from a folder name.

## Important label and licence distinctions
- Barkopedia activity/environment: auxiliary context, not aggression; repo docs note MIT.
- EmotionalCanines: auxiliary vocal affect; CC BY-NC-SA 4.0; non-commercial and ShareAlike obligations.
- Dog Play/Pant 18972388: growls recorded in play. Zenodo metadata and bundled README conflict; retain restrictive NC interpretation pending resolution. Not aggression.
- FSD50K: pinned mirror; per-clip CC0, CC BY 3.0 and CC BY-NC 3.0; Sampling+ excluded; local acquisition incomplete.
- AirTLab: physical-violence proxy, not complete aggression taxonomy. Keep participant-independence and research/deployment limitations; verify current manifest/run permissions.
- Bus-violence: explicitly out of scope; keep historical record but do not train it as target.
- DogEmo facial/emotion sources: emotion/context proxies, not dog threat.
- PRS skeletons: behaviour/interaction context with separate source-video terms; not aggression by default.
- Open Images weapon intake: object-presence only; preserve per-image rights filters and official test separation. Weapon presence is not aggression.
- TigDog: historical candidate failed held-out promotion; not a validated threat model.

## Required fields per source
Canonical ID and aliases; official URL/DOI; pinned version/date; local path; modality; tasks and exact label semantics; file/clip/subject counts; licence and attribution per source/file; commercial, NC, derivative, redistribution and deployment terms; privacy/consent; split and group IDs; duplicates/parent lineage; acquisition status; training authorisation; actual runs/checkpoints consumed; QA and status. Separate acquired, rights-approved, owner-authorised, trained, evaluated and deployable. Catalogue rejected and unused sources too. Use UNKNOWN or REQUIRES_REVIEW rather than guessing.

## FSD50K checkpoint
Mirror Fhrozen/FSD50k revision ccf1acaff12f3f4a4c10052dddafbb6d22152c9b. Rights manifest lists 39,592 eligible clips: 20,017 CC BY 3.0; 4,616 CC BY-NC 3.0; 14,959 CC0; 1,374 Sampling+ excluded. Last verified count: 6,674 WAVs at stop. The downloader had repeatedly hit HTTP 429 for about 65 minutes and was terminated with SIGTERM; partial files were preserved. Status PARTIAL / RATE-LIMITED, not complete. Resume only after checking the script/state with low concurrency and exponential backoff.

## Completion criterion
A source is documented only when upstream identity, exact rights, acquisition/version, local assets, labels, splits/groups, restrictions, status and usage history are traceable. Final audit must count complete, incomplete, duplicate, excluded and unresolved entries separately.
