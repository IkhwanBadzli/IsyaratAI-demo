# Model card: `isyaratai_lm_v0.1` (landmark-only BIM sign MLP)

> **EXPERIMENTAL. Signer-unverified. Not validated for public BIM instruction or interpretation. Not for production deployment.**
> 10 static, isolated MyWSL2023 signs. Train, val and test contain the same few signers (no signer IDs exist), so these numbers do not show performance on new people.

## Identity
| | |
|---|---|
| File | `checkpoints/isyaratai_lm_v0.1.pt` (also `runs/isyaratai_lm_v0.1/`; both Git-ignored). Separate from, and does not replace, `isyaratai_v0.1.pt` (CNN, sha `932ada3e…a09c79`, unchanged) |
| SHA-256 | `ac6b9356bc6e6ca3b9e1a7b5d6edf2fe5a9d285d545186989e14ecb8cff5d994` |
| Architecture | `LandmarkMLP`: 176 → 512 → 256 → 10 (Linear-BN-ReLU-Dropout 0.5). **226,058 parameters** (CNN: 1,175,786) |
| Initialisation | **Random**; no pretrained classification weights (`pretrained_classification_weights: false`) |
| Supporting pretrained components | MediaPipe Pose Landmarker (full) and Hand Landmarker: the **same** `.task` files and pose cascade as P2 (checksums in `docs/ENVIRONMENT.md`). Landmark detectors only |
| Config | `configs/p21_lm_mlp_v0.1.yaml`; selection in `docs/reports/p21/selection.json` |
| Provenance | Trained 2026-12-20 ≈23:20 from an **uncommitted working tree**. HEAD was `b6da86b`; the P2.1 sources (`extract_landmarks.py`, `landmark_features.py`, `landmark_model.py`, `train_landmark_mlp.py`, the config) were untracked. The checkpoint's `git_commit_at_training` field therefore names a commit **without** the P2.1 code |

## Input: landmarks only (`lm-bodyrel-v1`; spec in `docs/reports/p21/feature_spec.json`)
- **Landmark extraction** (`mp-pose-hands-full-v2`): the P2 pipeline, re-run to keep z, world landmarks and handedness scores. Pose and hand x,y are identical to P2 (max difference 0.0 px; hand counts identical).
- **Coordinate frame:** origin at the shoulder midpoint; unit = rotation-robust body scale. No mirroring.
- **Features:**

| Group | Features |
|---|---|
| Body (26) | nose, shoulders, elbows, wrists, pose hand points |
| Per anatomical hand slot (left/right person hand, assigned by distance to the pose wrists), 75 each | present mask |
| | 21×3 hand shape relative to the wrist ÷ hand size, **not rotated** |
| | in-plane orientation (cos, sin) |
| | palm normal (world landmarks) |
| | hand size ÷ body scale |
| | MediaPipe P(Right) |
| | wrist and index-tip positions |

- **Excluded:** pixels, background, ROI/crop/frame geometry (px sizes, padding, frame edges, pose cascade stage), visibility, face landmarks other than the nose, metric body dimensions.
- **Augmentation** (train only, the same for every class): Gaussian noise 0.02 on present parts; 10% per-hand dropout, which simulates missed detections.

## Data
- Frozen `grouped-r1` split.
- **Frames:** all RAW frames with a pose: train 2,183/2,199 · val 652/663 · test 631/638.
- There is no ROI exclusion rule, because landmarks are not cropped. For like-for-like comparisons with the CNN, results are also given on the CNN-usable subset.

## Training and selection (train/val only)
- **Optimiser:** AdamW, lr 1e-3, weight decay 1e-4, batch 32, ≤ 200 epochs, early stopping (patience 25) on val macro-F1.
- **Gates:**
  - **Overfit check:** 32 samples → loss 0.004, accuracy 1.00. **PASS.**
  - **Smoke test (1 epoch):** 1.6 s, 69 MiB, 52 °C. **PASS.**
- **Selection grid:** hidden {256-128, 512-256} × dropout {0.3, 0.5} × 3 seeds. All four configurations reach mean val macro-F1 0.938–0.943 (0.9385, 0.9392, 0.9422, 0.9434); the differences are within seed noise.
  - Rule: highest mean → 512-256 / 0.5.
  - The final model is the canonical seed (20261220), **not** the best seed.
- **Final run:** best epoch 62 of 87 (early stop). 70 s wall time (mean 0.68 s/epoch), 72.8 MiB peak VRAM, GPU ≤ 57 °C (52 °C at start, 56 °C at end).

## Results
### Validation (selection set), against CNN v0.1, same 645 frames
| | Accuracy | Macro-F1 | Training time | Peak VRAM | Max GPU temperature |
|---|---|---|---|---|---|
| CNN v0.1 | 0.561 | 0.467 | 66 s (21 epochs) | 731 MiB | 77 °C |
| **LM v0.1** | **0.947** | **0.946** | 70 s (87 epochs) | 73 MiB | 57 °C |

Per class on val, CNN → LM (F1):

| Class | CNN | LM |
|---|---|---|
| air | 0.13 | 0.92 |
| demam | 0.78 | 0.97 |
| dengar | 0.74 | 0.86 |
| makan | 0.03 | 0.91 |
| minum | 0.54 | 0.99 |
| salah | 0.90 | 0.94 |
| saya | 0.00 | 0.99 |
| senyap | 0.00 | 0.97 |
| tidur | 0.74 | 0.90 |
| waktu | 0.81 | 1.00 |

Per val capture group, the groups where the CNN collapsed are now recognised: air 0.14 → 1.00, makan 0.02 → 0.89, saya 0.00 → 0.98, senyap 0.00 → 1.00.

Preprocessing cost on CPU (4 workers, 3,500 frames): about 2 min for landmark extraction alone, against about 4 min for P2 ROI images. MediaPipe (about 130 ms per 1080p frame on CPU) dominates inference cost for both models.

### Frozen test, single evaluation of this model (`docs/reports/p21/eval_test.json`)
> **Test-set exposure:** the frozen test split had already been evaluated once, for CNN v0.1 (22:52). This is the second look at the test split, for a different model. The features, architecture and configuration were fixed on train/val beforehand. Neither the CNN test result nor this one was used for any selection.

| Subset | n | Accuracy | Macro-F1 |
|---|---|---|---|
| Frames with a pose | 631 | **0.826** | **0.805** |
| All frames (no pose counted as wrong) | 638 | 0.817 | 0.801 |
| CNN-usable subset (CNN: 0.384 / 0.301) | 612 | 0.827 | 0.807 |

- **Group-bootstrap 95% interval (35 groups):** accuracy 0.70–0.92. For macro-F1 the corrected interval is **0.62–0.88**; the method is explained under *Known issue* below.
- **Per class on test (F1):**

| Class | F1 | Groups |
|---|---|---|
| waktu | 0.99 | 1 |
| salah | 0.98 | 1 |
| demam | 0.98 | 1 |
| minum | 0.81 | 4 |
| tidur | 0.79 | 2 |
| makan | 0.78 | 8 |
| saya | 0.74 | 2 |
| senyap | 0.70 | 11 |
| air | 0.69 | 4 |
| dengar | **0.59** | 1 |

- **Main confusions on test:** tidur → air 18, dengar → makan 12, dengar → air 9.
- **Test is lower than val** (0.81 against 0.94). With only 13 val groups, val is an optimistic, noisy selection estimate.

**Known issue (bootstrap):**
- `evaluate_cnn.group_bootstrap` scores classes that are absent from a resample as F1 = 0, which biases macro-F1 intervals low. The recorded LM interval of 0.44–0.79 is affected, and so is the CNN v0.1 interval already reported.
- The corrected LM interval (present classes only) is in `test_bootstrap_corrected.json`. It was computed from predictions that were re-derived and verified identical to the record.
- The CNN record is left unchanged, as required.

## Shortcut / genuineness controls (train/val only; mean of 3 seeds; `docs/reports/p21/controls.json`)
| Feature set | Features | Val macro-F1 |
|---|---|---|
| Full | 176 | 0.943 |
| **Hand shape + orientation only** (no position, no body) | 138 | **0.907** |
| Hand position only | 12 | 0.881 |
| Hands only | 150 | 0.916 |
| Body only (arms, wrists, nose) | 26 | 0.617 |
| *CNN v0.1 (pixels)* | – | *0.467* |
| *CNN on background only (person masked)* | – | *0.392* |

- **Geometry leak check** (`geometry_leak_detail.json`): the features **still encode camera distance** (log body scale in px, val R² 0.71).
  - This comes from body posture (R² 0.37) and hand position (0.33); hand shape carries almost none (0.06).
  - Class alone does **not** predict camera distance across splits (R² −0.13), so in this split distance is not a class cue that transfers. It remains a risk for webcam use.
- **Hand detection failure is class-skewed and partly learned:**
  - Frames with no hand detected: tidur 95/350, dengar 42, saya 42.
  - Causes:
    - **tidur:** the hand is pressed against the cheek, inside the dataset's face mosaic.
    - **dengar:** extreme close-ups where the hand fills the frame.
    - **saya:** a small index finger pointing at the chest.
  - On val, frames without a hand score 0.735 overall, against 0.969 with a hand.
  - Yet saya (17/17) and tidur (20/22) frames without a hand are still classified correctly. The model uses pose wrist location and/or the "no hand" pattern, so for those classes part of the score is not handshape.

## Does this show genuine gesture recognition? (assessment)
- **Evidence for:**
  - Background and pixels are absent.
  - Hand shape alone, with no position, gives 0.91 val macro-F1.
  - The groups where the CNN failed are now recognised.
  - Test performance more than doubles the CNN's (macro-F1 0.30 → 0.81) on identical frames.
- **Evidence against or unresolved:**
  - Same signers across splits (handshape idiosyncrasies may help).
  - Very few groups (most classes have 1–2 val/test groups).
  - A camera-distance signal is present.
  - Class-skewed missing hands.
  - Val (0.94) overstates test (0.81).
- **Conclusion:** landmark input substantially improves recognition of the hand configuration and location of these 10 signs within MyWSL2023, and removes the background shortcut that dominated the CNN. It is **not** yet evidence of signer-independent BIM recognition.

## Limitations
Signer-unverified; static frames only; 10 classes; no "no sign" class; glosses unreviewed (D022); untested on webcam; MediaPipe failures cascade into the classifier; the face mosaic in RAW harms hand-on-face signs.

## Reproduce
```
.\.venv\Scripts\python.exe -m training.extract_landmarks --workers 4
.\.venv\Scripts\python.exe -m training.train_landmark_mlp --mode overfit
.\.venv\Scripts\python.exe -m training.train_landmark_mlp --mode smoke
.\.venv\Scripts\python.exe -m training.train_landmark_mlp --mode select
.\.venv\Scripts\python.exe -m training.train_landmark_mlp --mode train
.\.venv\Scripts\python.exe -m training.train_landmark_mlp --mode controls
.\.venv\Scripts\python.exe -m training.compare_lm_cnn
.\.venv\Scripts\python.exe -m training.evaluate_landmark --split test   # refuses to re-run once recorded
```

## Reconciliation of reported metrics (2026-12-20, from saved artefacts only; no re-evaluation)
Two evaluation subsets exist, and earlier summaries sometimes mixed them:
- **All frames with a pose** (the LM's own set): val 652, test 631.
- **CNN-usable subset** (like-for-like with the CNN): val 645, test 612.

| Metric | Value | Source |
|---|---|---|
| Val, all with pose (selection metric) | acc 0.9448, macro-F1 0.9434 | `eval_val.json`, `run_meta.json` |
| Val, CNN-usable 645 | acc 0.9473, macro-F1 0.9456 (CNN 0.5612 / 0.4669) | `compare_val_cnn.json` |
| Val, all 663 (no pose = wrong) | macro-F1 0.9355 (CNN 0.4616) | `compare_val_cnn.json` |
| Test, all with pose 631 | acc 0.8257, macro-F1 0.8048 | `eval_test.json` |
| Test, CNN-usable 612 | acc 0.8268, macro-F1 0.8066 (CNN 0.3840 / 0.3012) | `eval_test.json`, `docs/reports/p2/eval_test.json` |
| Test, all 638 (no pose = wrong) | acc 0.8166, macro-F1 0.8006 | `eval_test.json` |
| Max GPU temperature, final run | **57 °C** (earlier written as 56 °C) | `train_log.jsonl` |
| Smoke test | 1.55 s epoch, 4.7 s wall, 68.8 MiB | `smoke_meta.json` |

The message of commit `95805ab` says "val 0.943 vs CNN 0.467; test 0.805 vs 0.301". Those pairs mix the two subsets. The like-for-like pairs are val 0.946 vs 0.467 and test 0.807 vs 0.301. The commit history is left unchanged; this table is authoritative.

## P3: local inference (2026-12-21)
- **Serving:** the primary experimental model of the local API (`/api/v1/recognize/image`); `configs/inference.yaml`.
- **Startup validation:** checkpoint SHA-256, `weights_only` load, strict architecture, feature schema, class map, MediaPipe checksums, calibration identity.
- **Parity:** 663 val frames processed, identical features on 652 with pose, 11 without pose.
- P3.1 pins the calibration JSON and label map, validates normalization and requires both OOD aggregates. Candidate count has no effect on the decision or margin. The model weights and thresholds are unchanged.
- **Calibration (val only; `configs/calibration/isyaratai_lm_v0.1.json`):**
  - Temperature 1.5: val NLL 0.172 → 0.146, ECE 0.024 → 0.014.
  - Confidence threshold 0.61: smallest threshold with val selective error ≤ 2%. The leave-one-group-out estimate is 2.3% error at 99% coverage.
  - OOD threshold: 99th percentile of the val Mahalanobis distance.
- **Rejection policy:**
  - No hand → `insufficient_landmarks`, with no candidates.
  - Shoulders outside the frame → `low_quality`.
  - Hands resting below the val signing space → `no_sign` (heuristic; not validated on real no-sign data).
- **Val outcome (in-sample):**
  - 85.4% of 663 frames recognized, with 98.1% of those correct; 11 recognized wrongly.
  - 79 frames `insufficient_landmarks`; 16 `unknown`; 2 `low_quality`.
  - Insufficient landmarks affected dengar 23/57 (20 missing hands, 3 missing pose), tidur 22/82 and saya 17/64.
- **Stress tests** (120 val frames, in memory; `docs/reports/p3/stress_tests.json`):
  - **Correctly not recognized:** hands masked 0/120 recognized; dark ×0.2 0/120; blank and noise 0/120.
  - **Still recognized well:** downscaled to 426×240, 99 correct and 1 wrong.
  - **Confident errors remain:** mirrored input gives 15 wrong recognitions (an API contract with `input_mirrored`); a crop above the shoulders gives 6 wrong out of 32 recognized.
- **Not evaluated:** the frozen test split was **not** used for any P3 calibration or evaluation; the calibrated thresholds have not been tested on held-out data. Signs outside the 10 classes, real webcam input and new signers are also untested.
