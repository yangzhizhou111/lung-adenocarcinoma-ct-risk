#!/usr/bin/env bash
set -euo pipefail

: "${PIPELINE_ROOT:?Set PIPELINE_ROOT to publication_pipeline}"
: "${COHORT_ROOT:?Set COHORT_ROOT}"
: "${JOBLIST:?Set JOBLIST to monai_seed_jobs.tsv}"
: "${BUNDLE_CACHE_ROOT:?Set BUNDLE_CACHE_ROOT to the approved MONAI detector bundle}"
: "${SLURM_ARRAY_TASK_ID:?Submit as a Slurm array}"

if [[ -n "${ENV_ACTIVATE:-}" ]]; then source "${ENV_ACTIVATE}"; fi
export PYTHONPATH="${PIPELINE_ROOT}/src:${PIPELINE_ROOT}/scripts"
chunk=${CHUNK_SIZE:-25}
start=$(( (SLURM_ARRAY_TASK_ID - 1) * chunk + 1 ))
end=$(( SLURM_ARRAY_TASK_ID * chunk ))

tail -n +2 "${JOBLIST}" | sed -n "${start},${end}p" | \
while IFS=$'\t' read -r mrn accession nifti_path lobe_mask_path seed_json_path cube_mask_path; do
  [[ -z "${accession}" ]] && continue
  "${PYTHON_BIN:-python}" "${PIPELINE_ROOT}/scripts/run_monai_seed_one.py" \
    --nifti-path "${nifti_path}" --lobe-mask-path "${lobe_mask_path}" \
    --seed-json-path "${seed_json_path}" --cube-mask-path "${cube_mask_path}" \
    --bundle-cache-root "${BUNDLE_CACHE_ROOT}"
done
