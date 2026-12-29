#!/usr/bin/env bash
set -euo pipefail

: "${PIPELINE_ROOT:?Set PIPELINE_ROOT to publication_pipeline}"
: "${COHORT_ROOT:?Set COHORT_ROOT}"
: "${JOBLIST:?Set JOBLIST to lobe_mask_jobs.tsv}"
: "${SLURM_ARRAY_TASK_ID:?Submit as a Slurm array}"

if [[ -n "${ENV_ACTIVATE:-}" ]]; then source "${ENV_ACTIVATE}"; fi
export PYTHONPATH="${PIPELINE_ROOT}/src:${PIPELINE_ROOT}/scripts"
chunk=${CHUNK_SIZE:-50}
start=$(( (SLURM_ARRAY_TASK_ID - 1) * chunk + 1 ))
end=$(( SLURM_ARRAY_TASK_ID * chunk ))
mkdir -p "${COHORT_ROOT}/logs"

tail -n +2 "${JOBLIST}" | sed -n "${start},${end}p" | \
while IFS=$'\t' read -r mrn accession lobecode roi nifti_path lobe_mask_path; do
  [[ -z "${accession}" ]] && continue
  "${PYTHON_BIN:-python}" "${PIPELINE_ROOT}/scripts/run_lobe_mask_one.py" \
    --nifti-path "${nifti_path}" --lobe-mask-path "${lobe_mask_path}" \
    --roi "${roi}" --lobecode "${lobecode}" --robust 1 \
    --overwrite-existing "${OVERWRITE_EXISTING:-0}"
done
