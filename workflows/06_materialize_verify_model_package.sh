#!/usr/bin/env bash
# Build and validate the single canonical deployment package after model lock.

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
activate_environment
require_file "${OUTPUT_ROOT}/stage1_longitudinal_outputs.env"
require_file "${OUTPUT_ROOT}/final_outputs.env"
# shellcheck disable=SC1090
source "${OUTPUT_ROOT}/stage1_longitudinal_outputs.env"
# shellcheck disable=SC1090
source "${OUTPUT_ROOT}/final_outputs.env"

model_package=${MODEL_PACKAGE_OUT:-${OUTPUT_ROOT}/final_model_package}
lock_file=${LOCK_FILE:-${PIPELINE_ROOT}/reference/FinalModelLock.json}

package_args=(
  --cohort-root "${COHORT_ROOT}"
  --project-root "${PIPELINE_ROOT}"
  --out-dir "${model_package}"
  --stage1-dir "${STAGE1_LONG_DIR}"
  --stage2-dir "${FINAL_HYBRID_DIR}"
  --source-feature-dir "${STAGE1_FEATURE_DIR}"
  --lock-file "${lock_file}"
)
if [[ "${OVERWRITE:-0}" == "1" ]]; then
  package_args+=(--overwrite)
fi
run_python "${PIPELINE_ROOT}/scripts/materialize_final_model_package.py" "${package_args[@]}"

run_python "${PIPELINE_ROOT}/scripts/validate_final_model_package.py" \
  --model-package "${model_package}" \
  --lock-file "${lock_file}" \
  --out-json "${model_package}/validation.json"

run_python "${PIPELINE_ROOT}/scripts/run_final_model_package_inference.py" \
  --model-package "${model_package}" --device "${DEVICE:-cpu}" --check-only

if [[ -n "${PARITY_PATCH_MANIFEST:-}" || -n "${PARITY_EXPECTED_PREDICTIONS:-}" ]]; then
  require_var PARITY_PATCH_MANIFEST
  require_var PARITY_EXPECTED_PREDICTIONS
  parity_args=(
    --model-package "${model_package}"
    --patch-manifest "${PARITY_PATCH_MANIFEST}"
    --expected-predictions "${PARITY_EXPECTED_PREDICTIONS}"
    --device "${DEVICE:-cpu}"
    --atol "${PARITY_ATOL:-2e-5}"
    --out-csv "${model_package}/prediction_parity.csv"
    --out-json "${model_package}/prediction_parity.json"
  )
  if [[ -n "${PARITY_PATCH_ROOT:-}" ]]; then
    parity_args+=(--patch-root "${PARITY_PATCH_ROOT}")
  fi
  if [[ -n "${PARITY_SPLIT:-}" ]]; then
    parity_args+=(--split "${PARITY_SPLIT}")
  fi
  if [[ "${PARITY_MAX_CASES:-0}" != "0" ]]; then
    parity_args+=(--max-cases "${PARITY_MAX_CASES}")
  fi
  run_python "${PIPELINE_ROOT}/scripts/verify_final_model_package_predictions.py" "${parity_args[@]}"
else
  echo "Prediction parity skipped; set PARITY_PATCH_MANIFEST and PARITY_EXPECTED_PREDICTIONS."
fi

echo "Validated final model package: ${model_package}"
