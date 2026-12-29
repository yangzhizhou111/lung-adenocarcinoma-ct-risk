# Lung Adenocarcinoma CT Risk

This research model estimates the probability of high-risk lung adenocarcinoma
from up to three preoperative CT scans. It is not intended for treatment decisions.

## Data and frozen model

The Zenodo links will activate upon article publication.

- [CT dataset](https://doi.org/10.5281/zenodo.25765624) (on request): 2,111 patches from 1,152 patients, linked labels, clinical metadata and folds. [Data dictionary](docs/DATA.md)
- [Frozen model](https://doi.org/10.5281/zenodo.25765711) (open): weights, standardizers, ensemble settings and thresholds. [Model files](docs/WEIGHTS.md)

## Setup

From the repository root, use Python 3.10 and set `BUNDLES` to the parent
directory of the extracted archives.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
export MODEL_PACKAGE="${BUNDLES:?Set BUNDLES first}/lungct_final_model_v1.0.0"
```

## Reproduce external validation

Both archives are required. This command validates the inputs and scores the
external cohort without retraining. Use `--device cuda` for GPU inference.

```bash
python scripts/evaluate_external.py --dataset "$BUNDLES/ct_data" --model-package "$MODEL_PACKAGE" --device cpu
```

| Endpoint | Patients | Expected AUROC |
|---|---:|---:|
| Invasiveness | 308 | 0.844 |
| High risk among classifiable invasive tumors | 136 | 0.806 |
| Composite high risk | 254 | 0.873 |

## Single-case prediction

Only the frozen model and `dcm2niix` are needed after setup. Select the most
recent DICOM scan, optionally add up to two earlier scans, and mark the same
tumor in each. [Input requirements](workflows/README.md#single-case-inputs)

```bash
bash workflows/08_launch_single_case_ui.sh
```

## Training and checks

Internal out-of-fold predictions require [training](workflows/README.md#model-development)
with the [original FMCIB weights](THIRD_PARTY_NOTICES.md).
For tests, run `python -m pip install -e '.[test]'` then `bash workflows/run_all_checks.sh`.

[Methods](docs/METHODS.md) | [Model card](MODEL_CARD.md) | [Code license](LICENSE)
