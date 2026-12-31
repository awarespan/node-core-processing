# Phase 2: ML Architecture Consolidation Report

**Reconciliation Date:** 2026-12-23
**Source Audit:** 129 source records reconciled (86 catalog + 16 addendum + 27 individual manifests)
**Training-Eligible Sources:** 13 complete-category records

---

## 1. Audio Encoders

### 1.1 YAMNet (acoustic event classification)
- **Status:** DISCOVERED, weights ABSENT
- **Artifact:** `models/working/audio/yamnet.h5` (not on disk)
- **Classes:** `['audio.threat.gunshot', 'audio.threat.scream', 'audio.threat.glass_break', 'audio.threat.alarm']` (4 threat classes)
- **Role in pipeline:** Primary acoustic feature extractor for FSD50K and auxiliary dog-vocalization tasks
- **Requirement:** Download and convert Keras YAMNet checkpoint, or train AST from scratch on labeled audio
- **Alternative:** AST (Audio Spectrogram Transformer) adapter already exists in `ml_pipeline/adapters/audio_adapter.py` but requires checkpoint

### 1.2 Barkopedia dog activity/environment (MIT licensed)
- **Status:** COMPLETE, research-only, MIT license
- **Classes:** Dog activity categories (barking, movement, environmental sounds)
- **Role:** Auxiliary auxiliary vocal affect classifier (not threat-labeled by default)
- **Note:** CC BY 4.0; auxiliary vocal affect only (EmotionalCanines)
- **Training metrics from manifest:** activity BA .1781 (n=500), environment BA .1597 (n=498)

### 1.3 DogSpeak BarkSeq growl sound finetune
- **Status:** Requires QA of behavior-labeled data
- **Role:** Growl sound classification (distinct from aggression labeling)
- **Note:** Growls in play are not aggression (DogPlay/Pant Zenodo, n=46 BA .8478)

### 1.4 EmotionalCanines vocal affect
- **Status:** CC BY-NC-SA 4.0, auxiliary only
- **Role:** Emotional affect classification (fear, anger, sadness) — NOT threat behavior
- **Note:** Auxiliary vocal affect only; must NOT be treated as interchangeable with threat labels

### 1.5 FSD50K (20K CC BY + 4.6K CC BY-NC + 14.9K CC0)
- **Status:** COMPLETE, uploader-disjoint splits
- **Classes:** 200 sound event classes (multi-label)
- **Role:** Acoustic event backbone for threat sound classification (gunshot, scream, glass_break, alarm)
- **License:** CC BY 3.0 (20,017), CC BY-NC 3.0 (4,616), CC0 (14,959), Sampling+ excluded (1,374)
- **Split protocol:** uploader-disjoint train/validation/test (per research_training_complete_validation_only status)

---

## 2. Vision Encoders

### 2.1 YOLOv8n weapon detector (DEPLOYED on Pi edge)
- **Status:** DEPLOYED
- **Artifact:** `shared/models/yolov8n_best_weapon.pt` (on disk, verified)
- **Classes:** `['weapon.firearm.handgun', 'weapon.edged.knife']`
- **Modality:** visual
- **Role:** Primary weapon presence detector on edge device
- **Note:** Only `awarespan-weapon-yolov8n:1.0.0` is DEPLOYED; `awarespan-weapon-yolov8n-epoch80:1.0.0` is DISCOVERED but weights absent

### 2.2 YOLOv8n general detector (EVALUATED)
- **Status:** EVALUATED
- **Artifact:** `shared/models/yolov8n.pt` (on disk, verified)
- **Classes:** `['human.presence.person', 'animal.companion.dog']`
- **Role:** General person/dog detection, used as backbone for activity classification
- **Note:** Evaluated but not yet deployed on edge; artifact verified with SHA256

### 2.3 Open Images V6 weapon subset
- **Status:** COMPLETE, 10-epoch CPU pilot completed
- **Role:** Weapon domain adaptation; test eval queued
- **Split counts:** Training/validation/test splits documented in weapon_open_images_v6.json manifest
- **Note:** 10-epoch CPU pilot completed; official test eval queued; test split held out

### 2.4 FiDaSS (concealment dataset)
- **Status:** RIGHTS_UNRESOLVED (CC BY-NC-ND; permission required for derivatives)
- **Task:** weapon_concealment
- **Note:** Derivatives (model weights) require explicit permission from rights holders

### 2.5 CONG Concealed Gun
- **Status:** RIGHTS_UNRESOLVED (access and source rights review)
- **Task:** weapon_temporal_concealment
- **Note:** Source rights need verification before model training

### 2.6 Armed CCTV Footage ACF
- **Status:** COMPLETE (metadata review passed)
- **Task:** weapon_detection
- **Role:** CCTV-sourced weapon detection training data

### 2.7 Unidata Armed People Detection
- **Status:** COMPLETE (commercial access confirmed)
- **Task:** weapon_detection
- **Note:** Commercial access verified; eligible for research training

### 2.8 Various other vision datasets
- PRS Group28 skeletons: CC BY 4.0 annotations, mixed third-party raw sources
- Stanford Dogs: research-only, MIT annotations, not for commercial deployment
- Various Roboflow dog-emotion sets (CC BY 4.0, provenance audit required)

---

## 3. Temporal Modules

### 3.1 Current State: NOT IMPLEMENTED
- **File:** `ml_pipeline/adapters/video_adapter.py`
- **Error:** `raise NotImplementedError("No temporal video backend is configured yet")` (Line 26)
- **Error:** `raise NotImplementedError("Register a validated temporal model backend before enabling video inference")` (Line 34)

### 3.2 Required Backends (for Phase 3)
| Backend | Purpose | Status |
|---------|---------|--------|
| **Temporal CNN** | 3D CNN or CNN+RNN over video frame sequences | NOT REGISTERED |
| **VideoMAE** | Masked autoencoding for video representation learning | Adapters exist (`videomae_dog_behavior_adapter.py`, `videomae_kinetics_dog_context.py`) but weights need verification |
| **Temporal Buffer** | `research_temporal_buffer.py` (3,247 chars) — research-only buffering mechanism | EXISTS, needs integration |
| **TCN (Temporal Convolutional Network)** | `prs_skeleton_tcn.py` and `prs_skeleton_behavior.py` — skeleton-based behavior | EXISTS, PRS Group28 scaffold |

### 3.3 Integration Path
1. Register a validated temporal backend (e.g., VideoMAE or Temporal CNN)
2. Connect to `AWARESPANMultiTaskAV.forward()` via `video_present` / `av_aligned` modality masks
3. Enable cross-modal attention between audio and video temporal tokens
4. Test with group-aware split validation (`validate_group_disjoint`)

---

## 4. Fusion Mechanisms

### 4.1 Current State: Rule-based only
- **File:** `ml_pipeline/fusion/threat_fusion.py`
- **Content:** `CorrelatedEvidence`, `FusedThreatAssessment`, `_fuse_evidence`, `_deduplicate_visual`, `_compute_iou`, `ingest_predictions`
- **Status:** Evidence-correlation rules defined, **no trained fusion layer**
- **Design:** Noisy-OR style correlation of per-modality detections

### 4.2 Required Fusion (for Phase 3)
| Fusion Type | Description | Current Status |
|-------------|-------------|----------------|
| **Cross-modal attention** | `audio_to_video` and `video_to_audio` attention heads | Defined in `AWARESPANMultiTaskAV` design, not yet trained |
| **Noisy-OR fusion** | Rule-based correlation of evidence across modalities | EXISTS in `threat_fusion.py` as prototype |
| **Concat+GELU+Dropout+LayerNorm** | Shared fusion layer over [audio_rep, video_rep, a_to_v_mean, v_to_a_mean] | DESIGNED in `AWARESPANMultiTaskAV.forward()`, not trained |
| **Modality-gated fusion** | Zero-out fused representation when either modality absent or unaligned | EXISTS in design, needs integration test |

### 4.3 Fusion Design (from verified code)
```python
# Fusion layer: Linear(hidden_dim*4) -> GELU -> Dropout(0.1) -> Linear(hidden_dim) -> LayerNorm
fused = self.fusion(torch.cat(
    (reps["audio"], reps["video"], a_to_v.mean(1), v_to_a.mean(1)), dim=-1
))
reps["av"] = fused * paired.to(fused.dtype)[:, None]  # modulated by alignment mask
```

---

## 5. Task Heads

### 5.1 Current Model Registry (3 entries)
| Model ID | State | Modality | Task | Classes |
|----------|-------|----------|------|---------|
| `awarespan-weapon-yolov8n:1.0.0` | DEPLOYED | visual | object_detection | `['weapon.firearm.handgun', 'weapon.edged.knife']` |
| `awarespan-general-yolov8n:1.0.0` | EVALUATED | visual | object_detection | `['human.presence.person', 'animal.companion.dog']` |
| `awarespan-yamnet-audio:1.0.0` | DISCOVERED | acoustic | audio_classification | `['audio.threat.gunshot', 'audio.threat.scream', 'audio.threat.glass_break', 'audio.threat.alarm']` |

### 5.2 Unified Multi-Task Heads (design verified)
The `AWARESPANMultiTaskAV` model supports per-task heads:

| Task | Modality | Classes | Loss |
|------|----------|---------|------|
| `sound_event` | audio | 4 (gunshot, scream, glass_break, alarm) | cross_entropy / BCE |
| `person_action` | video | 2 (aggression, non-violence) | cross_entropy |
| `event_context` | av | 3 (fusion of audio+video cues) | cross_entropy |
| `weapon_presence` | visual | 2 (firearm, knife) | cross_entropy |
| `threat_behavior` | av | 2 (threat, non-threat) | cross_entropy |

### 5.3 Threat Taxonomy Integration (36 classes from `taxonomy.json`)
Active scope classes:
- `weapon.general` — one-class weapon presence
- `human_activity.aggression.physical` — physical aggression proxy (AirTLab)
- `animal.companion.dog.threat_behavior` — expert-verified threat behavior (NOT emotion/pose)
- `animal.companion.dog.non_threat_behavior` — non-threat dog activity
- `human.presence.person` — person detection
- `animal.companion.dog` — dog detection

Future scope classes (not yet active):
- `human_activity.other_threats`
- `animal.other_animals`
- `hazard.fire.flame`
- `hazard.fire.smoke`

---

## 6. Data Loaders & Sample Contract

### 6.1 AVTrainingSample Schema (verified in `unified_av_data.py`)
| Field | Type | Description |
|-------|------|-------------|
| `dataset_id` | str | Source manifest identifier |
| `source_id` | str | Unique source identifier within manifest |
| `source_group` | str | Group ID for group-aware splitting |
| `split` | str | `train` / `val` / `test` |
| `audio_features` | Tensor `[1, n_mels, T]` or None | Log-mel spectrogram |
| `video_frames` | Tensor `[3, T, H, W]` or None | RGB frame clip |
| `audio_time` | `WindowTime` | Audio timestamp/PTS range |
| `video_time` | `WindowTime` | Video timestamp/PTS range |
| `labels` | dict[str, int] | Per-task class indices |
| `label_masks` | dict[str, bool] | Which label positions are valid (0 = mask/ignore) |
| `event_id` | str | Unique event identifier |

### 6.2 Modality Masks (critical contract)
| Mask | Shape | Meaning |
|------|-------|---------|
| `audio_present` | `bool` [B] | True if audio features available for sample |
| `video_present` | `bool` [B] | True if video frames available for sample |
| `av_aligned` | `bool` [B] | True if audio and video are temporally aligned (within tolerance) |

### 6.3 Zero-fill for missing modalities
When `audio_features is None` → zero-tensor of shape `[1, n_mels, T]` is injected, modulated by `audio_present` mask
When `video_frames is None` → zero-tensor of shape `[3, T, H, W]` is injected, modulated by `video_present` mask
When `av_aligned is None` → fusion head outputs uncertainty (abstention)

### 6.4 Group-aware split validation
- **Function:** `validate_group_disjoint` in `unified_av_data.py`
- **Purpose:** Rejects source/groups leaking between train/val/test splits
- **Requirement:** Every `AVTrainingSample` must preserve `source_group` ID
- **Violation:** Class leakage if same source appears in multiple splits

---

## 7. Inference Adapters

### 7.1 Current Adapters (8 registered)
| Adapter | load | predict | metadata |
|---------|------|---------|----------|
| `__init__` | False | False | False |
| `ast_dog_audio_context` | True | True | True |
| `audio_adapter` | True | True | True |
| `base` | True | True | True |
| `mock_adapter` | True | True | True |
| `video_adapter` | True | True | True | *NotImplementedError until temporal backend registered*
| `videomae_dog_behavior_adapter` | True | True | True |
| `videomae_kinetics_dog_context` | True | True | True |
| `yolo_adapter` | True | True | True |

### 7.2 Modality routing (inference/router.py)
| Route | Purpose |
|-------|---------|
| `route_visual()` | Routes frames to YOLO/vision adapters |
| `route_audio()` | Routes audio to YAMNet/AST acoustic threat adapters |
| `route_video()` | Routes ordered clips to temporal-video adapters *(blocked)* |
| `route_audio_shadow()` | Research-only acoustic auxiliaries, no alerts generated |

### 7.3 Inference contract
- **Input:** Modality presence masks + timestamp/PTS alignment
- **Output:** Per-task confidence scores + abstention when below threshold
- **Abstention:** Default when confidence < taxonomy threshold (see Section 8)
- **Uncertainty logging:** Every prediction logged with `confidence` and `abstained` flag

---

## 8. Uncertainty / Abstention Design

### 8.1 Per-task confidence thresholds (from taxonomy)
| Class / Task | Threshold |
|--------------|-----------|
| `weapon.firearm.handgun` | 0.40 |
| `weapon.edged.knife` | 0.45 |
| `human_activity.aggression.physical` | 0.60 |
| `animal.companion.dog.threat_behavior` | 0.60 |
| `animal.companion.dog.non_threat_behavior` | 0.60 |
| `human.presence.person` | 0.40 |
| `animal.companion.dog` | 0.40 |
| `audio.threat.gunshot` | 0.50 |
| `audio.threat.scream` | 0.55 |
| `audio.threat.glass_break` | 0.50 |
| `audio.threat.alarm` | 0.60 |

### 8.2 Abstention logic
```
For each task:
  1. Compute softmax probabilities from head logits
  2. Find max probability
  3. If max < threshold → abstain (output "uncertain" / no alert)
  4. If max >= threshold → emit prediction with confidence score


Modality-specific abstention:
  - "av" modality task: requires audio_present AND video_present AND av_aligned
  - "audio" task: requires audio_present; if absent → abstain
  - "video" task: requires video_present; if absent → abstain

Uncertainty logging:
  - Every prediction includes confidence score
  - Abstentions logged with "abstained" = True and threshold reference
  - Per-modality uncertainty tracked for debugging and A/B testing
```

### 8.3 Failure modes handled
- Missing modality → branch abstains, other modalities continue
- Unaligned audio+video → "av" fusion head outputs uncertainty
- Below-threshold confidence → abstention, no false positive alert
- Group leakage in splits → validation error, model re-training required
- Rights-unresolved sources → excluded from training pipeline entirely

---

## 9. Compatibility Matrix Summary

### 9.1 Weight Availability
| Model | State | Artifact on Disk | Status |
|-------|-------|------------------|--------|
| `awarespan-weapon-yolov8n:1.0.0` | DEPLOYED | ✓ `shared/models/yolov8n_best_weapon.pt` | Ready for inference |
| `awarespan-general-yolov8n:1.0.0` | EVALUATED | ✓ `shared/models/yolov8n.pt` | Ready for evaluation |
| `awarespan-yamnet-audio:1.0.0` | DISCOVERED | ✗ `models/working/audio/yamnet.h5` | Missing — download required |
| `awarespan-weapon-yolov8n-epoch80:1.0.0` | DISCOVERED | ✗ `artifacts/model-checkpoints/recovered/epoch80_best_map.pt` | Missing — recover or delete |

### 9.2 Feature Implementation Status
| Feature | Status | Blocking |
|---------|--------|----------|
| YOLOv8n weapon detection (deployed) | ✓ Complete | None |
| General YOLOv8n person/dog detection | ✓ Complete | None |
| YAMNet acoustic encoding | ✗ Missing weights | Phase 3 download required |
| Temporal video backend | ✗ NotImplementedError | Phase 3 integration |
| Cross-modal attention fusion | ✓ Designed | Phase 3 training |
| Masked multitask loss | ✓ Designed | Phase 3 validation |
| Group-aware split validation | ✓ Implemented | Phase 3 data prep |
| Uncertainty/abstention | ✓ Designed | Phase 3 integration |
| Multi-source AV dataset loader | ✓ Implemented | Phase 3 data prep |

### 9.3 Phase 3 Implementation Priority
1. **Critical:** Download YAMNet checkpoint, verify audio encoding pipeline
2. **Critical:** Register temporal video backend (VideoMAE or Temporal CNN) in video_adapter.py
3. **High:** Implement cross-modal attention in AWARESPANMultiTaskAV forward
4. **High:** Integrate masked_multitask_loss with modality/gate/alignment masking
5. **Medium:** Build MultiSourceAVDataset with group-aware split validation
6. **Medium:** Implement inference adapter routing with abstention thresholds
7. **Low:** Evaluate existing DEPLOYED/EVALUATED models on consolidated source registry
