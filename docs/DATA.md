# Lung Adenocarcinoma CT Dataset

1,152 patients and 2,111 nodule-centered CT patches with linked pathology
labels and clinical variables. The archive contains deidentified patches,
not the original full CT series. The [study code](https://github.com/yangzhizhou111/lung-adenocarcinoma-ct-risk)
and frozen model are distributed separately.

## Files

`ct_data.tar.gz` extracts to one folder, `ct_data/`:

| File | Contents |
|---|---|
| `patients.csv` | One row per patient: clinical variables, pathology, and model labels |
| `scans.csv` | One row per patch: patient linkage, scan timing, folds, and array path |
| `dataset.json` | Dataset specifications, counts and variable groups |
| `README.md` | This guide and data dictionary |
| `patches/<subject_id>/<scan_id>.npy` | Raw CT arrays |

## Cohorts

| Patient group | Internal | External |
|---|---:|---:|
| MIA/AIS | 179 | 118 |
| Low-risk invasive | 191 | 62 |
| High-risk invasive | 372 | 74 |
| Unclassifiable invasive | 102 | 54 |
| Total | 844 | 308 |

MIA/AIS denotes minimally invasive adenocarcinoma or adenocarcinoma in situ.
The Stage I endpoint uses all patients. Conditional Stage II uses classifiable
invasive tumors; the end-to-end high-risk endpoint additionally includes
MIA/AIS as negative. Unclassifiable invasive tumors are excluded from these
two high-risk endpoints. Missing pathology values are not negative findings.

## Patches and Linkage

Each patch is a physical 50-mm cube centered on the reviewed tumor location,
resampled to 0.78125-mm isotropic spacing. Arrays contain raw Hounsfield units
(HU), with dtype `float32` and shape `(1, 64, 64, 64)`, stored as `(C,H,W,D)`
in the LPS-normalized CT voxel convention. Padding outside the source volume
is -1024 HU. Windowing and intensity normalization are applied by the model
code, not stored in these arrays.

`subject_id` uniquely identifies a patient and links their scans to
`patients.csv`. `scan_id` uniquely identifies one patch. Patients have one to
three scans, all assigned to the same cohort and internal fold. IDs and patch
paths are stable across the study files. The dataset contains no original
patient identifiers or absolute scan/surgery dates.

## Patient Variables

| Column | Definition or values |
|---|---|
| `subject_id` | Deidentified patient key |
| `split` | `training_internal` or `external_validation` |
| `risk_group` | `MIA_AIS`, `low_risk_invasive`, `high_risk_invasive`, or `unclassifiable_invasive` |
| `stage1_target` | `0`: MIA/AIS; `1`: invasive adenocarcinoma |
| `stage1_label` | `MIA_AIS` or `invasive` |
| `stage2_eligible` | `1`: classifiable invasive tumor; otherwise `0` |
| `stage2_target` | `0`: low risk; `1`: high risk; blank when ineligible |
| `stage2_label` | Low/high-risk invasive label; blank when ineligible |
| `age_years` | Age in years as recorded below 90; `90` denotes 90 years or older |
| `sex` | `female`, `male`, or `unknown` |
| `smoking_history` | Nominal codes: `0` = never, `1` = current, `2` = former; blank = unknown |
| `fev1_percent_predicted` | Preoperative FEV1 as percent predicted; blank if unavailable |
| `total_tumor_size_cm` | Gross tumor size at specimen sectioning, in centimeters |
| `invasive_tumor_size_cm` | Pathologic invasive size in centimeters; blank for MIA/AIS |
| `iaslc_grade` | IASLC grade `1`, `2`, `3`, or `unknown` |
| `stas` | Spread through air spaces: `positive`, `negative`, or `unknown` |
| `vpi` | Visceral pleural invasion: `positive`, `negative`, or `unknown` |
| `lvi` | Lymphovascular invasion: `positive`, `negative`, or `unknown` |
| `mucinous_histology` | `positive`, `negative`, or `unknown` |

FEV1 is forced expiratory volume in one second. IASLC is the International
Association for the Study of Lung Cancer. Total size is available for all
patients, and invasive size for all 855 invasive tumors. FEV1 is missing in
48 internal and 27 external patients; smoking history is unknown in 112
internal and 5 external patients. Missing values are not imputed in the files.

## Scan Variables

| Column | Definition |
|---|---|
| `subject_id`, `scan_id` | Patient and patch keys |
| `split` | Patient-level cohort |
| `fold` | Internal cross-validation fold `0`-`4`; blank externally |
| `analysis_order` | Stable patient ordering used by the analysis code |
| `sequence_index` | `0`: most recent eligible scan; `1` and `2`: earlier scans |
| `days_to_surgery` | Nonnegative days from the scan to surgery |
| `relative_time_days` | Days before the most recent eligible scan; zero at index 0 |
| `native_spacing_x_mm`, `native_spacing_y_mm`, `native_spacing_z_mm` | Original CT voxel spacing in millimeters |
| `patch_relpath` | `patches/<subject_id>/<scan_id>.npy`, relative to `ct_data/` |

## Load a patch

From the directory containing the extracted `ct_data` folder:

```python
from pathlib import Path
import numpy as np
import pandas as pd

root = Path('ct_data')  # path to the extracted folder
patients = pd.read_csv(root / 'patients.csv')
scans = pd.read_csv(root / 'scans.csv')
clinical = patients[['subject_id', 'age_years', 'sex', 'smoking_history']]
linked = scans.merge(clinical, on='subject_id', validate='many_to_one')
patch = np.load(root / scans.iloc[0]['patch_relpath'], allow_pickle=False)
assert patch.shape == (1, 64, 64, 64)
assert patch.dtype == np.float32
```

The software license does not govern reuse of the dataset. See the dataset
record on Zenodo for its terms.
