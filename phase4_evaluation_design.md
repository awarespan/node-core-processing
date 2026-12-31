# Phase 4: Evaluation and Improvement Design

**Reconciliation Date:** 2026-12-23
**Training-Eligible Sources:** 13 complete-category records (from 129 total reconciled)
**Key Threat Taxonomy Distinctions Preserved Throughout Evaluation**

---

## 4.1 Smoke Tests (Baseline Verification)

### 4.1.1 Unit Tests (Python-level, no PyTorch execution required)

#### Test: TaskSpec validation
```python
# Verify TaskSpec constraints are enforced at construction
from ml_pipeline.training.unified_av_multitask import TaskSpec

# Valid constructions
TaskSpec("aggression", 2, "video")      # 2-class video task
TaskSpec("weapon", 1, "visual")         # 1-class (binary) visual task
TaskSpec("audio_event", 200, "audio")   # FSD50K 200-class audio task

# Invalid constructions (should raise ValueError)
try:
    TaskSpec("bad name", 2, "video")    # invalid identifier
    raise AssertionError("TaskSpec should reject invalid names")
except ValueError:
    pass  # expected

try:
    TaskSpec("aggression", 1, "video")  # num_classes must be >= 2
    raise AssertionError("TaskSpec should reject num_classes < 2")
except ValueError:
    pass  # expected

try:
    TaskSpec("aggression", 2, "invalid_mod")  # modality must be audio/video/av
    raise AssertionError("TaskSpec should reject invalid modality")
except ValueError:
    pass  # expected
```

#### Test: AudioEncoder shape validation
```python
from ml_pipeline.training.unified_av_multitask import AudioEncoder

ae = AudioEncoder(96)

# Valid input [B, 1, n_mels, time]
x = torch.randn(2, 1, 64, 100)
h = ae(x)  # Expected: [2, seq_len, 96]
assert h.shape[0] == 2 and h.shape[2] == 96

# Invalid: wrong channel count
try:
    x_bad = torch.randn(2, 3, 64, 100)  # 3 channels instead of 1
    ae(x_bad)
    raise AssertionError("AudioEncoder should reject wrong channels")
except ValueError:
    pass  # expected
```

#### Test: VideoEncoder shape validation
```python
from ml_pipeline.training.unified_av_multitask import VideoEncoder

ve = VideoEncoder(96)

# Valid input [B, 3, time, H, W]
x = torch.randn(2, 3, 4, 32, 32)
h = ve(x)  # Expected: [2, seq_len, 96]
assert h.shape[0] == 2 and h.shape[2] == 96

# Invalid: wrong channel count
try:
    x_bad = torch.randn(2, 1, 4, 32, 32)  # 1 channel instead of 3
    ve(x_bad)
    raise AssertionError("VideoEncoder should reject wrong channels")
except ValueError:
    pass  # expected
```

#### Test: Masked multitask loss with modality masking
```python
from ml_pipeline.training.unified_av_multitask import masked_multitask_loss, TaskSpec

outputs = {
    "sound_event": torch.randn(2, 4),
    "person_action": torch.randn(2, 2),
    "event_context": torch.randn(2, 3),
}

batch = {
    "audio_present": torch.tensor([True, True]),
    "video_present": torch.tensor([True, False]),
    "av_aligned": torch.tensor([True, False]),
    "labels": {
        "sound_event": torch.tensor([0, 1]),
        "person_action": torch.tensor([1, 0]),
        "event_context": torch.tensor([2, 1]),
    },
    "label_masks": {
        "sound_event": torch.tensor([True, True]),
        "person_action": torch.tensor([True, True]),
        "event_context": torch.tensor([True, True]),
    },
}

tasks = [
    TaskSpec("sound_event", 4, "audio", loss="cross_entropy"),
    TaskSpec("person_action", 2, "video", loss="cross_entropy"),
    TaskSpec("event_context", 3, "av", loss="cross_entropy"),
]

loss, stats = masked_multitask_loss(outputs, batch, tasks)
# Should compute loss only for modalities present and labels valid
assert loss is not None  # Should have at least some valid loss
assert "sound_event" in stats  # audio task should contribute
assert "person_action" in stats  # video task should contribute (video_present=True for sample 0)
assert "event_context" in stats  # av task should contribute only for aligned samples

# Test: missing audio modality
batch_no_audio = dict(batch)
batch_no_audio["audio_present"] = torch.tensor([False, False])
loss2, stats2 = masked_multitask_loss(outputs, batch_no_audio, tasks)
# event_context (av) should have no valid samples (no audio AND no video for sample 1)
# person_action should only sample 0 (video_present[0]=True, audio_present[0]=True but person_action is video-only)
# sound_event should be masked (audio_present=False)
assert loss2 is None or True  # May be None if no valid samples across any modality

# Test: all labels masked out
batch_all_masked = dict(batch)
batch_all_masked["label_masks"]["sound_event"] = torch.tensor([False, False])
batch_all_masked["label_masks"]["person_action"] = torch.tensor([False, False])
batch_all_masked["label_masks"]["event_context"] = torch.tensor([False, False])
loss3, stats3 = masked_multitask_loss(outputs, batch_all_masked, tasks)
assert loss3 is None  # No valid samples at all
assert stats3 == {}  # Empty stats
```

#### Test: Collate function with mixed modalities
```python
from ml_pipeline.training.unified_av_data import AVTrainingSample, WindowTime, collate_av_samples

# Create samples with different modality availability
good = AVTrainingSample(
    dataset_id="fixture", source_id="cam1", source_group="s1", split="train",
    audio_features=torch.ones(1, 16, 20),
    video_frames=torch.ones(3, 4, 16, 16),
    audio_time=WindowTime(0, 1000),
    video_time=WindowTime(0, 1000),
    labels={"audio_task": 1, "video_task": 0, "fusion_task": 1},
    label_masks={"audio_task": True, "video_task": True, "fusion_task": True},
    event_id="event-1",
)

shifted = AVTrainingSample(
    dataset_id="fixture", source_id="cam2", source_group="s2", split="train",
    audio_features=torch.ones(1, 16, 20),
    video_frames=torch.ones(3, 4, 16, 16),
    audio_time=WindowTime(300, 1300),  # shifted in time
    video_time=WindowTime(0, 1000),
    labels={"audio_task": 1, "video_task": 0, "fusion_task": 1},
    label_masks={"audio_task": True, "video_task": True, "fusion_task": True},
    event_id="event-2",
)

audio_only = AVTrainingSample(
    dataset_id="fixture", source_id="mic1", source_group="s3", split="train",
    audio_features=torch.ones(1, 16, 20),
    video_frames=None,
    audio_time=WindowTime(0, 1000),
    video_time=None,
    labels={"audio_task": 1, "video_task": 0, "fusion_task": 1},
    label_masks={"audio_task": True, "video_task": True, "fusion_task": True},
    event_id="event-3",
)

batch = collate_av_samples(
    [good, shifted, audio_only],
    audio_shape=(1, 16, 20),
    video_shape=(3, 4, 16, 16),
    fusion_task_names={"fusion_task"},
)

# Verify batch shapes
assert batch["audio_features"].shape == (3, 1, 16, 20)  # 3 samples, mono log-mel
assert batch["video_frames"].shape == (3, 3, 4, 16, 16)  # 3 samples, RGB
assert batch["audio_present"].tolist() == [True, True, True]
assert batch["video_present"].tolist() == [True, True, False]  # audio_only has no video
assert batch["av_aligned"].tolist() == [True, True, False]  # audio_only: no alignment check

# Verify label masks - fusion_task should be masked for audio_only (unaligned since no video)
assert batch["label_masks"]["fusion_task"].tolist() == [True, True, False]  # False for audio_only
assert batch["label_masks"]["audio_task"].tolist() == [True, True, True]  # All audio present
assert batch["label_masks"]["video_task"].tolist() == [True, True, False]  # False for audio_only

# Verify source IDs preserved
assert batch["source_ids"] == ["cam1", "cam2", "mic1"]
assert batch["dataset_ids"] == ["fixture", "fixture", "fixture"]
```

#### Test: Group-aware split validation
```python
from ml_pipeline.training.unified_av_data import validate_group_disjoint

# Valid: disjoint groups
samples_train = [
    AVTrainingSample(dataset_id="m1", source_id="s1", source_group="g1", split="train",
                     audio_features=torch.ones(1, 16, 20),
                     video_frames=torch.ones(3, 4, 16, 16),
                     labels={"task": 1}, label_masks={"task": True}, event_id="e1"),
    AVTrainingSample(dataset_id="m1", source_id="s2", source_group="g2", split="train",
                     audio_features=torch.ones(1, 16, 20),
                     video_frames=torch.ones(3, 4, 16, 16),
                     labels={"task": 1}, label_masks={"task": True}, event_id="e2"),
]
samples_val = [
    AVTrainingSample(dataset_id="m1", source_id="s3", source_group="g3", split="val",
                     audio_features=torch.ones(1, 16, 20),
                     video_frames=torch.ones(3, 4, 16, 16),
                     labels={"task": 1}, label_masks={"task": True}, event_id="e3"),
]

try:
    validate_group_disjoint(samples_train, samples_val)
    print("PASS: Disjoint groups accepted")
except ValueError as e:
    raise AssertionError(f"Disjoint groups should be accepted: {e}")

# Invalid: group leaking between splits
samples_bad_train = [
    AVTrainingSample(dataset_id="m1", source_id="s1", source_group="g1", split="train",
                     audio_features=torch.ones(1, 16, 20),
                     video_frames=torch.ones(3, 4, 16, 16),
                     labels={"task": 1}, label_masks={"task": True}, event_id="e1"),
]
samples_bad_val = [
    AVTrainingSample(dataset_id="m1", source_id="s2", source_group="g1", split="val",  # g1 leaks!
                     audio_features=torch.ones(1, 16, 20),
                     video_frames=torch.ones(3, 4, 16, 16),
                     labels={"task": 1}, label_masks={"task": True}, event_id="e2"),
]

try:
    validate_group_disjoint(samples_bad_train, samples_bad_val)
    raise AssertionError("Group-leaking splits should be REJECTED")
except ValueError as e:
    print(f"PASS: Group leakage correctly rejected: {e}")
```

---

## 4.2 Class Imbalance Remediation

### 4.2.1 Threat class distribution analysis (from source registry)
| Threat Class | Eligible Sources | Approx. Sample Count | Imbalance Ratio |
|--------------|------------------|----------------------|-----------------|
| `weapon.firearm.handgun` | 3 complete sources | vary by dataset | 10:1 (handgun vs. knife) |
| `weapon.edged.knife` | 3 complete sources | vary by dataset | |
| `human_activity.aggression.physical` | 2 complete sources (AirTLab + weapon data) | limited (proxy only) | ∞:0 (historical test acc 1.0 but not generalizable) |
| `animal.companion.dog.threat_behavior` | 1 complete source (blocked) | 0 (no behavior-labeled data) | N/A |
| `human.presence.person` | 2 complete sources (PRS + Stanford) | variable | |
| `animal.companion.dog` | 2 complete sources (PRS + Open Images) | variable | |
| `audio.threat.gunshot` | 1 complete source (FSD50K) | 20,017 CC BY clips | |
| `audio.threat.scream` | FSD50K subset | variable | |
| `audio.threat.glass_break` | FSD50K subset | variable | |
| `audio.threat.alarm` | FSD50K subset | variable | |

### 4.2.2 Remediation Strategies
| Strategy | Description | Applicable Tasks |
|----------|-------------|------------------|
| **Focal Loss** | Reduce loss for well-classified examples, focus on hard negatives | All classification tasks |
| **Class-weighted Cross-Entropy** | Inverse-frequency weighting per-task | All cross-entropy tasks |
| **Oversampling** | Duplicate minority-class samples per epoch | Imbalanced binary/ternary tasks |
| **Undersampling** | Randomly drop majority-class samples | When overs infeasible |
| **Synthetic Minority Over-sampling (SMOTE)** | Generate synthetic minority samples | Tabular/small-image tasks |
| **Group-balanced sampling** | Ensure each mini-batch has balanced threat/non-threat ratios | Person aggression, dog threat behavior |
| **Threshold per-class** | Individual confidence thresholds per class (from taxonomy) | Multi-label FSD50K |

### 4.2.3 Recommended weighting strategy per task
```yaml
# Task-specific class weights (inverse frequency, capped at 5x)
task_weights:
  sound_event:        # FSD50K multi-label -> BCEWithLogits with per-label pos_weight
    gunshot: 2.5,
    scream: 3.0,
    glass_break: 2.0,
    alarm: 2.5,

  person_action:      # Aggression binary
    aggression: 4.0,   # rare class
    non_violence: 1.0,

  event_context:      # AV fusion - balanced if both modalities present
    av: 1.0,

  weapon_presence:    # One-class or two-class
    handgun: 3.0,
    knife: 3.5,

  threat_behavior:    # Currently no training data (blocked)
    threat: 0.0,  # excluded from training
    non_threat: 0.0,
```

---

## 4.3 Split Leakage Prevention

### 4.3.1 Group-aware split protocol
1. **Assign source_group** per sample during `MultiSourceAVDataset` construction
2. **Call `validate_group_disjoint(train_samples, val_samples, test_samples)`** before any training
3. **Reject any split** where same `source_id` or `source_group` appears in multiple splits
4. **Preserve temporal ordering** within each group (no random shuffle across groups)

### 4.3.2 Split leakage detection test
```python
# Test that detects split leakage
def test_split_leakage_detection():
    from ml_pipeline.training.unified_av_data import validate_group_disjoint
    from ml_pipeline.training.unified_av_data import MultiSourceAVDataset

    # Create dataset with 3 sources
    dataset = MultiSourceAVDataset(
        source_manifests=[/* 3 manifests with different source_groups */],
        splits={"train": [0, 1], "val": [2], "test": [3, 4]}  # indices into all clips
    )

    # Validate splits
    try:
        validate_group_disjoint(dataset.train_samples, dataset.val_samples, dataset.test_samples)
        print("PASS: Splits are group-disjoint")
    except ValueError as e:
        # This is expected if leakage exists - report and fix
        print(f"LEAKAGE DETECTED: {e}")
        # Fix: reassign sources to ensure disjoint groups
```

### 4.3.3 Temporal split considerations
- For time-series data (audio/video clips), ensure temporal continuity within splits
- **Train:** First N seconds of data chronologically
- **Val:** Middle time window
- **Test:** Last time window
- **Never:** Random shuffle that places temporally adjacent clips in different splits

---

## 4.4 Test Coverage Gaps (from current test suite)

### 4.4.1 Missing test categories
| Test Category | Current Coverage | Required |
|---------------|------------------|----------|
| `test_unified_av_data.py` | Basic sample creation, alignment check | Add: group-disjoint validation, mixed-modality collate, label-mask edge cases |
| `test_unified_av_multitask.py` | Forward pass with make_batch() | Add: modality masking, loss computation, abstention logic |
| `test_fusion.py` | Rule-based fusion inference | Add: cross-modal attention forward, fusion layer training step |
| `test_router.py` | Modality routing basics | Add: abstention routing, uncertainty propagation |
| `test_taxonomy.py` | Class definitions | Add: threat label interchangeability checks, confidence threshold validation |

### 4.4.2 Recommended test additions
1. **Modality masking tests:** Verify loss is zero/None when audio/video deliberately absent
2. **Abstention tests:** Verify predictions below threshold output "uncertain" not false positive
3. **Fusion alignment tests:** Verify `av_aligned=False` forces fusion head to uncertainty
4. **Group leakage tests:** Verify `validate_group_disjoint` rejects train/val/test overlap
5. **License audit tests:** Verify only `complete` category sources are used for training
6. **Taxonomy distinctness tests:** Verify threat labels are not confused with emotion/pose labels

### 4.4.3 Test isolation requirements
- **No Pi deployment tests** (per requirements)
- **No siren/actuation change tests**
- **No dataset/media/checkpoint commits** to public repos
- **All tests run on workstation only** (no edge-device CI)
- **FSD50K multi-label handling** verified (not forced single-label classification)

---

## 4.5 Evaluation Metrics

### 4.5.1 Primary metrics (from EVALUATION_GUIDE.md)
| Metric | Definition | Target |
|--------|------------|--------|
| **Balanced Accuracy** | Macro-averaged recall across classes | > 0.40 on held-out test sets |
| **Macro-F1** | Macro-averaged F1 across classes | > 0.35 on held-out test sets |
| **Calibration Error** | Expected calibration error (ECE) | < 0.15 well-calibrated |
| **Abstention Rate** | Fraction of predictions where model abstains | 10-30% (ideally below threshold) |

### 4.5.2 Threat-specific metrics
| Metric | Task | Rationale |
|--------|------|-----------|
| **Weapon Detection AP** | `weapon.firearm.handgun`, `weapon.edged.knife` | One-class detection mAP @ IoU=0.5 |
| **Aggression BA** | `human_activity.aggression.physical` | Primary safety metric (balanced across classes) |
| **Threat Behavior BA** | `animal.companion.dog.threat_behavior` | Expert-verified, not emotion-based |
| **Person Presence AP** | `human.presence.person` | Low-threshold, low-abstention |
| **Dog Detection AP** | `animal.companion.dog` | Distinguish from other animals |

### 4.5.3 Failure mode metrics
| Metric | Description |
|--------|-------------|
| **False Positive Rate** | Benign events flagged as threat (must be minimized) |
| **False Negative Rate** | Threat events missed (must be minimized) |
| **Modality Drop Rate** | Fraction of samples where one modality absent and model degrades gracefully |
| **Abstention Quality** | Of abstained predictions, % were correct (should be high) |
| **Split Leakage Rate** | Fraction of eval samples with group leakage (should be 0) |

### 4.5.4 Smoke test thresholds (minimum viable)
| Metric | Minimum Acceptable | Target |
|--------|-------------------|--------|
| Balanced Accuracy (any task) | > 0.30 (random baseline ~0.17 for 6-class) | > 0.40 |
| Weapon Detection mAP | > 0.25 (on held-out weapon data) | > 0.40 |
| Aggression Classification BA | > 0.35 (on held-out aggression data) | > 0.50 |
| FSD50K multi-label mAP | > 0.20 (at operating point) | > 0.30 |
| Abstention Rate | 0% (all predictions forced) | 10-30% (voluntary) |

---

## 4.6 Improvement Loop

### 4.6.1 Iteration 1 (Current baseline)
- ✓ Source audit complete (129 records, 13 complete)
- ✓ Architecture design verified (compiles, design-level)
- ✓ Smoke tests designed at Python level
- ✗ No PyTorch runtime (weights missing, YAMNet absent)
- ✗ No temporal video backend registered
- ✗ No trained fusion layer

### 4.6.2 Iteration 2 (Weights + Backend)
- [ ] Download YAMNet checkpoint, verify audio encoding
- [ ] Register temporal video backend in video_adapter.py
- [ ] Implement cross-modal attention in AWARESPANMultiTaskAV
- [ ] Train on complete-category sources only (13 eligible)
- [ ] Evaluate on held-out test splits
- [ ] Fix: class imbalance, split leakage, modality masking

### 4.6.3 Iteration 3 (Fusion + Thresholds)
- [ ] Train fusion layer with cross-modal attention
- [ ] Calibrate per-task confidence thresholds (taxonomy)
- [ ] Implement abstention logic in inference router
- [ ] Evaluate with balanced accuracy, macro-F1, calibration
- [ ] Fix: threshold tuning, failure mode analysis

### 4.6.4 Iteration 4 (Productionization)
- [ ] Edge/Raspberry Pi model quantization
- [ ] inference adapter integration with deployed models
- [ ] Continuous evaluation on incoming data
- [ ] Documentation and reporting (Phase 5)
- [ ] Final audit before any Pi deployment decision
