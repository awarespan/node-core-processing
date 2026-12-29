# AWARESPAN owner-scope research workstreams — 2026-12-19

## Person → Aggression

Existing AirTLab research candidate is preserved at `/mnt/awarespan-training-data/runs/awarespan/snapshot-20261218T190302Z/human-cpu-224px-20261219/`. It was trained on the AirTLab violent/non-violent proxy, selected epoch 13, validation balanced accuracy 1.0 on 40 clips/20 paired-action groups. Historical held-out test has already been evaluated elsewhere (clip balanced accuracy 0.7292; group balanced accuracy 0.7083) and is consumed. Do not re-test or tune against it. Requires fresh participant/event-labelled external data for stronger generalisation.

## Person → Weapons

Active research job: `weapon_general_research_v1`. Dataset: `/mnt/awarespan-training-data/datasets/registered/weapon-general-ccby4-v1`; persistent copy byte-matches the 557-image repository sample. One `weapon` class only. Training uses generic COCO YOLOv8n base weights, not the deployed two-class gun/knife specialist. Test split is 23 images and reserved for one final evaluation after checkpoint selection. This is internal research only while merged upstream license provenance is reviewed.

Run output: `/mnt/awarespan-training-data/runs/awarespan/vision-training/weapon_general_research_v1_20261219T090843Z/`.

## Animal → Dogs → Angry threat / Not angry

Blocked: candidate Roboflow labels require acquisition and annotation QA; anxiety/fear must not be forced into not-angry. Mendeley dog-emotions corpus is excluded due CC BY-NC-ND. No dog threat training has started.

## Exclusions

Bus Violence is preserved as an out-of-scope historical artefact only. Dotted branches in the owner diagram are future-only. No research run changes Pi production.
