#!/usr/bin/env bash
set -euo pipefail

: "${PIPELINE_ROOT:?Set PIPELINE_ROOT to publication_pipeline}"
: "${COHORT_ROOT:?Set COHORT_ROOT}"
: "${JOBLIST:?Set JOBLIST to final_patch_jobs_rawhu64.tsv}"
: "${SLURM_ARRAY_TASK_ID:?Submit as a Slurm array}"

if [[ -n "${ENV_ACTIVATE:-}" ]]; then source "${ENV_ACTIVATE}"; fi
export PYTHONPATH="${PIPELINE_ROOT}/src:${PIPELINE_ROOT}/scripts"
chunk=${CHUNK_SIZE:-25}
start=$(( (SLURM_ARRAY_TASK_ID - 1) * chunk + 1 ))
end=$(( SLURM_ARRAY_TASK_ID * chunk ))

"${PYTHON_BIN:-python}" "${PIPELINE_ROOT}/scripts/run_final_patch_chunk.py" \
  --joblist "${JOBLIST}" --start-row "${start}" --end-row "${end}" \
  --fail-log "${COHORT_ROOT}/reports/final_patch_failures_rawhu64.tsv" \
  --job-id "${SLURM_JOB_ID:-}" --array-task-id "${SLURM_ARRAY_TASK_ID}" \
  --pixdim 0.78125 0.78125 0.78125 \
  --roi-size 64 64 64 \
  --intensity-mode raw_hu \
  --overwrite-existing "${OVERWRITE_EXISTING:-0}" \
  --write-qc-png "${WRITE_QC_PNG:-0}"
