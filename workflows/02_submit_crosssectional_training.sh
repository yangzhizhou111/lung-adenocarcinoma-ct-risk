#!/usr/bin/env bash
# Submit the complete cross-sectional candidate pool: 72 training runs total.

set -euo pipefail
if [[ -n "${PIPELINE_ROOT:-}" ]]; then
  workflow_lib="${PIPELINE_ROOT}/workflows/lib.sh"
else
  workflow_lib="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"
fi
if [[ ! -f "${workflow_lib}" ]]; then
  echo "Cannot locate workflow library: ${workflow_lib}. Export PIPELINE_ROOT before direct Slurm submission." >&2
  exit 2
fi
# shellcheck disable=SC1090
source "${workflow_lib}"
unset workflow_lib

require_reproduction_paths
require_var SLURM_ACCOUNT
require_var GPU_PARTITION
require_var FMCIB_WEIGHTS
activate_environment

max_parallel=${MAX_PARALLEL:-3}
job_table=${OUTPUT_ROOT}/crosssectional_training_jobs.tsv
printf 'endpoint\tfamily\tjob_id\n' > "${job_table}"

submit_array() {
  local endpoint=$1
  local family=$2
  local array_spec=$3
  local job_name=ct_${endpoint}_${family}
  local job_id
  job_id=$(sbatch --parsable \
    --account="${SLURM_ACCOUNT}" \
    --partition="${GPU_PARTITION}" \
    --job-name="${job_name}" \
    --array="${array_spec}%${max_parallel}" \
    --gres=gpu:1 \
    --cpus-per-task="${GPU_CPUS:-3}" \
    --mem="${GPU_MEMORY:-96G}" \
    --time="${GPU_TIME:-24:00:00}" \
    --output="${OUTPUT_ROOT}/logs/${job_name}_%A_%a.out" \
    --error="${OUTPUT_ROOT}/logs/${job_name}_%A_%a.err" \
    --export="ALL,PIPELINE_ROOT=${PIPELINE_ROOT},COHORT_ROOT=${COHORT_ROOT},ENDPOINT=${endpoint},MODEL_FAMILY=${family},FMCIB_WEIGHTS=${FMCIB_WEIGHTS}" \
    "${WORKFLOW_DIR}/slurm_train_crosssectional_array.sbatch")
  printf '%s\t%s\t%s\n' "${endpoint}" "${family}" "${job_id}" >> "${job_table}"
  echo "Submitted ${endpoint}/${family}: ${job_id}"
}

for endpoint in stage1 stage2 direct; do
  submit_array "${endpoint}" emv 0-17
  submit_array "${endpoint}" fmcib 0-5
done

echo "Job manifest: ${job_table}"
