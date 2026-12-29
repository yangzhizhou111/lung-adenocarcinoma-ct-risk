# Final Model Weight Release

## Scope

The planned Zenodo archive, `lungct_final_model_v1.0.0.tar.gz`, contains
the final models trained on the internal cohort and used for external
validation. It excludes cross-validation checkpoints, experimental models
and subsequent retraining.

## Stage I artifacts

For each component, Stage I requires a recent-scan visual encoder, a residual
longitudinal transformer, and the feature standardizer fitted on all internal
patients.

| Component | Geometry | Visual learning rate | Ensemble weight |
|---|---|---:|---:|
| Inception | 50/37.5/25 mm, 60-grid | 3e-4 | 0.28 |
| ResNet | 50/37.5/25 mm, 60-grid | 3e-4 | 0.16 |
| VGG | 50/37.5/25 mm, 60-grid | 1e-4 | 0.32 |
| FMCIB | 37.5/25/12.5 mm, 50-grid | head 3e-4; backbone 1e-7 | 0.24 |

Each component directory contains:

```text
visual_encoder_best.pt
residual_longitudinal_transformer_best.pt
feature_standardizer.npz
component_manifest.json
```

The visual encoder is both a required part of the final longitudinal model and
a task-specific pretrained starting point. It is not distributed as a
separately validated cross-sectional cascade.

## Stage II artifacts

| Component | Geometry | Learning rate | Ensemble weight |
|---|---|---:|---:|
| Inception | 37.5/25/12.5 mm, 40-grid | 3e-4 | 0.30 |
| ResNet | 50/37.5/25 mm, 60-grid | 3e-4 | 0.32 |
| VGG | 50/37.5/25 mm, 60-grid | 3e-4 | 0.24 |
| FMCIB | 37.5/25/12.5 mm, 50-grid | head 3e-4; backbone 1e-6 | 0.14 |

Each component directory contains:

```text
conditional_stage2_best.pt
component_manifest.json
```

The fine-tuned FMCIB checkpoints contain the full model trunk. Released
inference reconstructs the architecture and loads the complete checkpoint; it
does not require a separate download of the original FMCIB pretrained weights.

## Package layout

```text
lungct_final_model_v1.0.0/
├── FinalModelLock.json
├── manifest.json
├── thresholds.json
├── stage1_longitudinal/
│   ├── ensemble.json
│   └── components/
│       ├── emv_inception/
│       ├── emv_resnet/
│       ├── emv_vgg/
│       └── fmcib/
└── stage2_conditional/
    ├── ensemble.json
    └── components/
        ├── emv_inception/
        ├── emv_resnet/
        ├── emv_vgg/
        └── fmcib/
```

There are 12 `.pt` checkpoints and four `.npz` standardizers. Ensemble JSON
files contain the published simplex weights. `thresholds.json` contains the
locked Stage I and composite thresholds. For evaluation, the full-precision
thresholds for all three endpoints, including conditional Stage II, are in
[`config/analysis.json`](../config/analysis.json).

## Verification

After extraction:

```bash
python scripts/validate_final_model_package.py \
  --model-package /path/to/lungct_final_model_v1.0.0

python scripts/run_final_model_package_inference.py \
  --model-package /path/to/lungct_final_model_v1.0.0 \
  --device cpu \
  --check-only
```

The validator checks the model files, component weights and thresholds
against the model lock.

## Single-scan use

The published model accepts one scan by masking the two unused positions and
assigning the available scan relative time zero. No absolute acquisition date
is needed. Bypassing the residual transformer is permitted as pretrained-model
reuse but does not reproduce the published final model.
