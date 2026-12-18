# Oracle GPU training (Semester 5, research only)

## Gates before paid provisioning
- AIRTLab: 350 clips, 175 source groups; source groups do not prove subject independence. Earlier baseline accuracy 66.67%; see prior report for recall. Obtain independent licensed/consented footage with varied scenes, ordinary activities, play and other hard negatives. Record source/session/rights and split. No duplicates across splits.
- TigDog: movement/pose archive, not aggression ground truth. Source independently labeled observable behavior clips with safe collection and animal-behavior expertise. Never provoke dogs. No emotion inference; allow uncertain cases. Dog training remains blocked until a valid two-class audit.
- Preserve deployed weapon/person/dog detection; don't promote these research candidates or trigger deterrence.
- Stage authorized data and weights on a persistent volume before starting GPU. Keep raw footage outside Git.
- Check actual OCI credit expiry, GPU quota/driver/shape/rate. At $2.62/h, $300 buys 114.5 hours before extras; reserve $60, cap compute at $240 (~91.6h). Set alerts and a hard external stop plan; alerts alone do not cap spend. Storage charges may persist. No provisioning without approval. Start with a 100–150 GiB volume, adjust after measuring unpacked data.

## Environment (after authorization)
Clone the pinned research branch and work from its checkout.
```bash
git clone --branch semester5/cpu-prep-a7bb402 https://github.com/awarespan/node-core-processing.git
cd node-core-processing
python3 -m venv .venv-training
source .venv-training/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements/oracle-video.txt
nvidia-smi
ROOT=/mnt/awarespan-ml/data
DATA_ROOT="$ROOT/raw/airtlab/violence-detection-dataset"
INDEX="$ROOT/manifests/full-airtlab.csv"
WEIGHTS="$ROOT/weights/mobilenet_v3_small-047dcff4.pth"
EXPECTED=047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f
python -m ml_pipeline.training.oracle_preflight --root "$DATA_ROOT" --index "$INDEX" --weights "$WEIGHTS" --weights-sha256 "$EXPECTED" --task human --device cuda --work-dir /mnt/awarespan-ml
python -m ml_pipeline.training.portable_video train --root "$DATA_ROOT" --index "$INDEX" --weights "$WEIGHTS" --weights-sha256 "$EXPECTED" --task human --device cuda --approve-research --output /mnt/awarespan-ml/runs/human-v1 --epochs 10 --patience 3 --batch 8 --frames 8 --size 160 --workers 2 --unfreeze 0 --max-minutes 30
```
Review data rights before passing --approve-research. First 30 minutes: measure speed, VRAM, validation and spend. Resume same exact configuration and Git commit with --resume, changing only time limit if needed. Last complete epoch is atomic; interrupted epochs restart. No checkpoint if no epoch completed. Time checks are between batches/epochs, not a hard billing cap. Keep external stop deadline.

## Registry and evaluation
Clone private awarespan/model-registry; authenticate gh with repository-only permissions. Never print/commit tokens.
```bash
python -m ml_pipeline.training.publish_candidate --run-dir /mnt/awarespan-ml/runs/human-v1 --registry-checkout /path/to/model-registry --tag human-action-v0.1.0 --dry-run
```
After rights review replace --dry-run with --rights-confirmed. Candidate, progress and optimizer checkpoint are release assets; registry handles splitting/checksums. Use unique snapshot tags, keep best and latest resumable checkpoints. Retain latest.pt on volume if interrupted before export.
Select via validation; evaluate once on independently reviewed held-out data with portable_video evaluate, candidate hash, --approve-final-test and new output path. Report recall, specificity, balanced accuracy, false positives and limitations. Benchmark Pi latency/memory separately. No automatic production promotion.

## Dedicated multicore CPU fallback (E5 Flex)

For a dedicated training VM, use the explicit `--allow-cpu-training` mode,
not the Raspberry Pi pilot mode. It keeps the MobileNet backbone frozen,
extracts train/validation features once with bounded parallel decoding and
channels-last CPU convolutions, then trains the GRU head on cached features.
It never extracts reserved test features. The cache is in memory, capped at
512 MiB, and is rebuilt on resume. Original source groups and checksums must
still pass the audit; checkpoints keep the exact configuration and commit.
The existing one-thread Pi pilot and CUDA paths remain supported.

For 16 vCPUs, start with 10 inference threads and 6 decoder workers; measure
actual throughput and adjust if affinity or CPU quotas are smaller. The small
GRU head uses at most two threads after extraction; maximizing utilization
of an already fast head would increase overhead rather than throughput.
Use the same ROOT/INDEX/WEIGHTS/EXPECTED definitions above:
```bash
python -m ml_pipeline.training.portable_video train --root "$DATA_ROOT" --index "$INDEX" --weights "$WEIGHTS" --weights-sha256 "$EXPECTED" --task human --device cpu --allow-cpu-training --approve-research --output ~/awarespan/runs/human-cpu-v1 --epochs 12 --patience 4 --batch 8 --frames 8 --size 160 --workers 6 --cpu-threads 10 --unfreeze 0 --max-minutes 20
```
Set an external runtime deadline, and stop dedicated compute when finished.
Check storage and actual spend before increasing disk capacity. A research
checkpoint is not a production model or an authorization for physical response.

## Per-epoch release archival

Pass `--archive-epochs` to a research run. Every completed epoch has an
immutable `epochs/epoch-NNNN/checkpoint.pt` (model, optimizer, and history)
and `epoch.json` with checksum, validation and source revision. It is
never a deployment approval. Resume restores the last complete epoch and
recovers its snapshot if needed.

On an authenticated worker, `sync_epoch_archives` copies completed archives
from the training VM and publishes them as private research prereleases.
It retries partial drafts, downloads assets to verify checksums, and
never overwrites an existing release or changes the production selection.
A local rights JSON maps an exact run name to its reviewed source commit.
Only enter a mapping after artifact storage/distribution rights are reviewed.
Do not copy GitHub credentials to the training VM. Keep raw footage off GitHub.
