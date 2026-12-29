# Methods-to-Code Crosswalk

This document maps each locked manuscript method to its public implementation.
The machine-readable authority for model choices, weights, thresholds, and
model configuration is `reference/FinalModelLock.json`. Script filenames
that retain the historical term `tevit` implement the manuscript's **residual
longitudinal transformer**; the historical filename is not the model name.

## Cohort and Endpoints

| Method | Locked definition | Implementation |
|---|---|---|
| Cohort split | 844 internal-development patients and 308 external-validation patients | `scripts/make_model_manifests.py`; released split in `scans.csv` |
| Internal folds | Five patient-level folds, construction seed `20260605` | `scripts/make_stage1_canonical_folds.py`; reuse the assignments in `scans.csv` |
| Stage I | MIA/AIS (`0`) versus invasive adenocarcinoma (`1`) | `scripts/make_stage1_ground_truth.py`; `scripts/make_model_manifests.py` |
| Conditional Stage II | Low-risk (`0`) versus high-risk (`1`) among classifiable invasive tumors | `scripts/make_model_manifests.py` |
| High-risk pathology | Invasive size >2 cm, IASLC grade 3, LVI, VPI, or STAS positive | Final released labels in `patients.csv` and `scans.csv` |
| Low-risk pathology | Classifiable invasive tumors without a high-risk feature | Final released labels in `patients.csv` and `scans.csv` |
| Stage II masking | Explicitly mucinous tumors excluded; otherwise masked if no high-risk feature is positive and a required variable is missing | `scripts/make_model_manifests.py` |
| End-to-end endpoint | High risk versus MIA/AIS plus low-risk invasive among the 742 internal and 254 external classifiable patients | `scripts/select_stage2_combo_by_cascade_oof_auc.py` |

For local input to `make_model_manifests.py`, provide harmonized invasive
size in centimeters (`invasive_tumor_size_cm`, or `InvTumorSize` if that
column is absent). T category does not determine risk. Missing STAS is
not negative; if no high-risk feature is present, an incomplete risk
assessment excludes the tumor from both risk endpoints, not Stage I.

## Imaging and Patch Construction

| Step | Locked implementation | Code/workflow |
|---|---|---|
| Series selection | Axial CT, maximum 1.5-mm thickness, at least 50 slices, orientation and full-scan mixture checks | `workflows/00_preprocess_raw_dicom.sh`; `scripts/select_axial_series.py` |
| Conversion | Selected DICOM series to NIfTI, then LPS normalization and QC | `scripts/convert_selected_to_nifti.py`; `scripts/normalize_nifti_to_lps.py`; `scripts/qc_nifti.py` |
| Localization | Automated lobe segmentation and MONAI nodule seed followed by required human center review | `scripts/run_lobe_mask_one.py`; `scripts/run_monai_seed_one.py`; `scripts/review_seed_ui.py` |
| Canonical patch | Raw-HU `float32` array, shape `(1,64,64,64)`, 0.78125-mm isotropic spacing, 50-mm physical extent, -1024-HU padding | `scripts/run_final_patch_chunk.py`; `scripts/validate_patch_geometry.py` |
| Recent scan | Most recent eligible preoperative scan no more than 180 days before surgery | `scripts/train_stage1_emv3dcnn_benchmark.py`; `scripts/train_stage1_fmcib_image_finetune_recent.py` |
| Longitudinal input | Up to three eligible scans ordered most-recent first | `scripts/extract_stage1_tevit_allscan_features.py` |

The approved-patch route starts at `workflows/01_prepare_patch_workspace.sh`.
It validates patch bytes and metadata, preserves the locked fold assignments,
and creates only synthetic dates from relative time intervals for compatibility
with the unchanged training interface.

## Visual Encoders

Every input consists of three concentric crops treated as scale channels or
shared-backbone inputs. The two candidate geometries for the CNNs were:

- `large60_50_37p5_25`: 50, 37.5, and 25 mm; each resampled to `60^3`.
- `small40_37p5_25_12p5`: 37.5, 25, and 12.5 mm; each resampled to `40^3`.

FMCIB uses the same physical crop sizes but resamples every crop to `50^3`.

The implemented backbones are defined in
`scripts/train_stage1_emv3dcnn_benchmark.py`:

- **Inception-style 3D CNN:** 7-cube stride-2 stem (64 channels), 3-cube layer
  (192 channels), then nine parallel-branch modules using 1-cube,
  1-to-3-cube, 1-to-5-cube, and pooled-to-1-cube branches. Its flattened visual
  feature is 2,048 dimensional.
- **VGG-style 3D CNN:** five blocks of 3-cube convolution, BatchNorm3d, and
  ReLU, with widths `64,128,256,512,512` and repetitions `2,2,3,3,3`, followed
  by global average pooling to 512 dimensions.
- **ResNet-style 3D CNN:** batch-normalized 7-cube stride-2 stem and eight
  two-convolution residual blocks with widths
  `64,64,128,128,256,256,512,512`; projection shortcuts handle resolution and
  channel changes, followed by global average pooling to 512 dimensions.
- **FMCIB:** official pretrained trunk with normalization frozen and only the
  final trunk stage plus multicrop classifier trainable. Each crop is separately
  resampled to `50^3`, normalized as `(HU+1024)/3072`, clipped to `[0,1]`, run
  through the shared trunk, and concatenated before classification.

## Cross-Sectional Training

`workflows/02_submit_crosssectional_training.sh` submits exactly 72 candidate
runs: three endpoints (Stage I, conditional Stage II, and direct high risk),
each with 18 CNN runs (two geometries x three families x three learning rates)
and six FMCIB runs (two geometries x three backbone learning rates).

- Training seed: `20260625`; canonical folds are unchanged across all runs.
- CNN optimizer: Adam; learning rates `1e-4`, `3e-4`, `1e-3`; weight decay
  `1e-4`; dropout `0.50`; batch size 30 for Inception and 15 for VGG/ResNet.
- FMCIB optimizer: AdamW; head learning rate `3e-4`; backbone learning rates
  `1e-7`, `3e-7`, `1e-6`; weight decay `1e-4`; dropout `0.50`; batch size 8.
- Stage I loss: unweighted binary cross-entropy with logits.
- Conditional Stage II and direct high-risk loss: fold-balanced binary
  cross-entropy with logits using inverse-frequency weights `N/(2*N_c)`.
- Automatic mixed precision is enabled on CUDA.
- No flips are used. Augmentation is applied once to the parent patch so all
  crop scales share the transform: in-plane rotation up to +/-7.5 degrees
  (`p=0.50`), triangular translation up to +/-4 voxels, native-resolution
  degradation and restoration (`p=0.45`; up to 1.0-mm in-plane and 1.25-mm
  through-plane), blur or sharpening (`p=0.40`), and Gaussian HU noise
  (`p=0.65`, sigma 18-77 HU). CNN inputs are then windowed to -1400 to 400 HU
  and scaled to `[0,1]`; FMCIB uses its normalization above.
- Within each fold, the earliest checkpoint within `0.01` AUC of the maximum
  validation AUC is retained. Within each family-geometry cell, learning rate
  is selected by pooled OOF AUC with lower OOF NLL as tie-breaker. The final
  all-internal fit uses the median selected epoch across folds.

Candidate runs can emit external predictions for audit. External outcomes and
metrics are not consumed by fitting, checkpoint selection, hyperparameter or
geometry selection, architecture selection, ensemble-weight selection, or
threshold selection.

## Internal Selection and Longitudinal Stage I

`workflows/03_select_crosssectional_models.sh` first selects one learning rate
per model-family-by-geometry cell. It then evaluates all 16 choices formed by
one of two geometries for each of four families. For each combination, simplex
probability weights are exhaustively searched in increments of `0.02` and
ranked by internal pooled OOF AUC.

`workflows/04_train_select_stage1_longitudinal.sh` freezes each selected visual
encoder and creates one feature token per scan. Fold-specific feature
standardization is learned without the held-out fold. The residual longitudinal
head uses:

- 64-dimensional token projection and sinusoidal time-distance encoding;
- time measured from the most recent scan and divided by 30.33 days;
- eight pre-normalization transformer blocks;
- eight attention heads with 64-dimensional heads;
- MLP ratio 4, dropout 0.10, masked mean pooling, and at most three scans;
- AdamW, learning rate `3e-5`, weight decay `0.05`, batch size 64;
- 10-epoch linear warmup then cosine decay;
- unweighted binary cross-entropy with logits and seed `20260625`.

The head predicts a delta added to the most-recent-scan anchor logit. Its final
linear layer is zero initialized, so epoch 0 exactly reproduces that anchor and
is eligible for checkpoint selection. Validation AUC selects the checkpoint,
with lower NLL breaking exact ties; final all-internal fitting uses the median
selected epoch.

Stage I internal OOF AUC was 0.869417 for cross-sectional and 0.872071 for
residual longitudinal modeling; the latter was selected at three-decimal
precision. Conditional Stage II OOF AUC was 0.794728 versus 0.794854; both round
to 0.795, so the simplicity rule selected cross-sectional Stage II.

## Final Ensemble and Evaluation

`workflows/05_lock_evaluate_final_hybrid.sh` freezes the selected longitudinal
Stage I ensemble, selects Stage II family geometries and 0.02-simplex weights
by internal end-to-end OOF AUC, then evaluates the locked hybrid cascade.

| Stage | Inception | ResNet | VGG | FMCIB |
|---|---:|---:|---:|---:|
| Stage I weights | 0.28 | 0.16 | 0.32 | 0.24 |
| Stage II weights | 0.30 | 0.32 | 0.24 | 0.14 |

Stage I uses large geometry for the three CNNs and small geometry for FMCIB.
Stage II uses small geometry for Inception and FMCIB and large geometry for
ResNet and VGG. Component probabilities are averaged using these locked
weights. The end-to-end score is:

`P(high risk) = P(invasive) * P(high risk | invasive)`.

Thresholds maximize the Youden index on internal pooled OOF predictions only:
`0.775867` for invasiveness, `0.674659` for conditional high risk and `0.524498`
for end-to-end high risk. Evaluation uses the full precision values in
`config/analysis.json` without re-estimating any parameters. Bootstrap
confidence intervals use 5,000 resamples and seed `20260625`.

## Training and inference entrypoints

- `workflows/12_train_direct.sh`: matched direct high-risk residual-longitudinal training.
- `workflows/08_launch_single_case_ui.sh`: single-case frozen-model inference.

## Reproduction Boundaries

The raw-DICOM route includes a required manual lesion-center review and depends
on institutionally authorized DICOM access. For external validation, use the
patches, weights and code from the same release. Internal out-of-fold results
require the fold-specific models, not the final checkpoints. The original
training runs recorded model configurations but not the exact source revision.
Retraining is not guaranteed to reproduce the original weights bit for bit.

The five-variable CT comparator (`scripts/fit_ct_comparator.py`), solid-component
subgroup (`scripts/evaluate_external.py --calipers`) and surgeon analysis
(`scripts/analyze_pilot.py`) require separate inputs. Individual measurements,
surgeon decisions and actual operations are not included in the CT download.
