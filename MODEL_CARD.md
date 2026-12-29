# Model Card: Lung Adenocarcinoma CT Risk Cascade

## Model status

- **Version:** manuscript lock dated 2026-07-05
- **Training and selection seed:** 20260625
- **Release:** v1.0.0
- **Clinical status:** research use only; not a medical device and not approved
  for independent clinical decision-making
- **Selection policy:** model development and thresholds used internal pooled
  out-of-fold predictions; the external hospital cohort was not used for
  selection

The selected-model authority is
[`reference/FinalModelLock.json`](reference/FinalModelLock.json). The release
checkpoint inventory is defined in
[`docs/WEIGHTS.md`](docs/WEIGHTS.md).

## Intended use

The model estimates pathology-defined risk in surgically treated,
adenocarcinoma-spectrum lung nodules from nodule-centered chest CT patches. It
is intended for research, independent validation, and development of
prospective clinical studies. It is not intended to replace pathology,
multidisciplinary assessment, or surgeon judgment.

## Inputs

- Raw-HU nodule-centered CT patch with shape `(1,64,64,64)`.
- Isotropic spacing of 0.78125 mm and physical extent of 50 mm per side.
- Up to three scans per patient for Stage I.
- Relative scan timing measured from the most recent scan; the most recent scan
  is assigned time zero.

The final model supports a patient with one available scan: the unused scan
positions are masked and the available scan is assigned relative time zero. An
absolute acquisition or surgery date is therefore unnecessary for single-scan
inference.

## Outputs and architecture

The model is a two-stage hybrid cascade:

1. **Stage I:** four frozen visual encoders produce scan embeddings and the
   most-recent-scan anchor logits. Four residual longitudinal transformers add
   learned delta logits. Component probabilities are combined with locked
   simplex weights.
2. **Stage II:** four cross-sectional classifiers estimate high-risk disease
   conditional on invasive adenocarcinoma. Component probabilities are
   combined with locked simplex weights.
3. **End-to-end score:**
   `P(invasive) * P(high-risk | invasive)`.

| Stage | Inception | ResNet | VGG | FMCIB |
|---|---:|---:|---:|---:|
| Stage I weight | 0.28 | 0.16 | 0.32 | 0.24 |
| Stage II weight | 0.30 | 0.32 | 0.24 | 0.14 |

The locked maximum-Youden thresholds from internal pooled out-of-fold
predictions are 0.775867 for Stage I invasiveness and 0.524498 for end-to-end
high risk.

## Cross-sectional reuse

The Stage I visual-encoder checkpoints are required by the longitudinal model
and may also be reused as task-specific pretrained starting points. This
release does **not** define or claim a separate locked cross-sectional cascade.
Investigators who bypass the residual transformer must fit and validate their
own ensemble and operating threshold; the longitudinal Stage I simplex weights
must not be presented as validated cross-sectional weights.

## Locked performance

| Endpoint and cohort | N | AUC | NLL | Brier score |
|---|---:|---:|---:|---:|
| Stage I, internal OOF | 844 | 0.872071 | 0.352546 | 0.112215 |
| Stage I, external | 308 | 0.844023 | 0.487093 | 0.161354 |
| Conditional Stage II, internal OOF | 563 | 0.794728 | 0.533170 | 0.176623 |
| Conditional Stage II, external | 136 | 0.805798 | 0.616747 | 0.215678 |
| End-to-end high risk, internal OOF | 742 | 0.847268 | 0.497480 | 0.162134 |
| End-to-end high risk, external | 254 | 0.872523 | 0.476880 | 0.155370 |

These values describe the study evaluation, not performance guarantees for other populations, scanners, reconstructions, institutions, or
clinical workflows.

## Training data

The locked study cohort contained 1,152 patients and 2,111 scans: 844 patients
in the internal development cohort and 308 in the hospital-held-out external
cohort. Stage II analyses used patients with classifiable high-risk labels.
The exact cohort construction, endpoints, masking rules, and training recipe
are documented in
[`docs/METHODS.md`](docs/METHODS.md).

## Limitations

- Retrospective data from two high-volume thoracic surgical centers.
- Restricted to surgically treated adenocarcinoma-spectrum lesions with the
  study's pathology definitions and eligibility criteria.
- Dependence on reviewed nodule localization and the specified 50-mm patch
  preprocessing contract.
- External discrimination does not establish prospective clinical utility.
- Calibration differed between the internal and external cohorts; scores must
  not be interpreted as universally calibrated absolute risks.
- Performance may change with scanner protocol, reconstruction kernel, slice
  thickness, population, disease spectrum, or pathology practice.
- Demographic, pulmonary-function, and intraoperative tumor-size variables are
  not inputs to the final locked model.

## Ethical and safety considerations

Do not use outputs as autonomous treatment recommendations. Independent local
validation, calibration assessment, governance review, and prospective
evaluation are required before clinical deployment. Do not upload protected
health information to public issue trackers.

## Citation and licenses

Citation metadata are provided in [`CITATION.cff`](CITATION.cff). Software
is released under the repository [`LICENSE`](LICENSE). FMCIB attribution and
applicable third-party terms are described in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
