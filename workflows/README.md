# Workflows

## Inference and validation

- `08_launch_single_case_ui.sh`: single-case frozen-model application.
- `../scripts/evaluate_external.py`: external validation from the two downloads.
- `run_all_checks.sh`: unit tests and workflow dependency checks.

### Single-case inputs

The viewer accepts original DICOM headers without a separate deidentification
step. Use identifiable scans only if you are authorized to process them on
this computer. Images flagged with `BurnedInAnnotation=YES` are rejected.

Use conventional single-frame MONOCHROME2 CT DICOM files. Select one study
per folder, newest first. Each study needs an eligible axial series
(at least 50 slices, thickness at most 1.5 mm). Use
dedicated CT folders, not a mixed export. Limits: 16 MiB per slice, 8 GiB
total. For serial scans, the app computes intervals from DICOM StudyDate or
dates you enter. Preserve the true intervals if shifting dates. Only relative
days enter the model. The viewer does not verify the preoperative window.

Select the same lesion in each scan and inspect the three patch views.
Changing any center invalidates the score. The marker shows the end-to-end
score against the internal out-of-fold threshold (52.4%). The reference bands
come from the final model's training-set scores for 742 classifiable MGH
patients, not out-of-fold scores. Only group summaries are included in
[`MGHScoreReference.csv`](../reference/MGHScoreReference.csv).

Run on a private computer, in one tab. The server binds to 127.0.0.1 only.
Do not proxy, forward or share its port. The tab guard is not user authentication.
Files go from the browser to this computer. Reduced DICOM conversion copies
are temporary; the active case retains local volumes and generated patches,
not the original DICOMs or absolute scan dates. This is not a deidentification
tool and cannot detect all identifiers in pixels or headers.

Use **Clear case** before closing the tab and stop the server with Ctrl+C.
Closing the browser alone may not notify the server. The case directory is
removed on reset, failed upload, orderly shutdown or one hour without an API
request. After a crash, check `~/.lungct/single_case_ui` (or `WORKSPACE`)
for residual files. Cleanup is not secure erasure.

## Model Development

Use new output directories. Never overwrite the frozen study outputs.

1. `01_prepare_patch_workspace.sh`
2. `02_submit_crosssectional_training.sh`
3. `03_select_crosssectional_models.sh`
4. `04_train_select_stage1_longitudinal.sh`
5. `05_lock_evaluate_final_hybrid.sh`
6. `06_materialize_verify_model_package.sh`

Workflow 02 submits 72 candidates across Stage I, conditional Stage II and
direct high risk. Workflow 12 optionally adds matched direct residual
longitudinal modeling. These are training jobs, not prerequisites for inference with the frozen weights.

The optional raw-DICOM route is `00_preprocess_raw_dicom.sh` plus
`00_launch_roi_review_ui.sh`. It requires authorized source scans and reviewed
tumor centers. Most users should start from the released patches.

Copy `configs/reproduction.example.env` outside this checkout and set paths
to the extracted data, local environment and empty output directories.
Source that configuration before submission. For Slurm, export `PIPELINE_ROOT`
because the scheduler runs a spool copy.
Set the account, partitions and resource limits for your institution.
Run the numbered workflows in order and wait for every array in 02 to
finish successfully before starting 03. Steps 04 and 05 require a GPU
for the published training recipe. Use the original initialization file
for the FMCIB training runs, not the fine-tuned inference weights.

The optional raw route also requires dcm2niix and TotalSegmentator on PATH,
the MONAI detector at BUNDLE_CACHE_ROOT/lung_nodule_ct_detection/models/model.pt,
and a compatible local PyTorch/torchvision environment. The source series,
lookup, and manual review records are not in the downloads. These external
tools and detector weights are not redistributed. Use the documented
raw workflow modes in sequence, completing each array and the human review
before proceeding.
