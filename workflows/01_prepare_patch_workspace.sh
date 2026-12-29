#!/usr/bin/env bash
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

require_var PATCH_MANIFEST
require_var PATCH_DATASET_ROOT
require_var PUBLIC_PATIENT_MANIFEST
require_var COHORT_ROOT

activate_environment

run_python "${PIPELINE_ROOT}/scripts/validate_patch_manifest.py" \
  "${PATCH_MANIFEST}" \
  --patch-root "${PATCH_DATASET_ROOT}" \
  --verify-patches \
  --locked-cohort
run_python "${PIPELINE_ROOT}/scripts/validate_public_patient_manifest.py" \
  --patient-manifest "${PUBLIC_PATIENT_MANIFEST}" \
  --patch-manifest "${PATCH_MANIFEST}" \
  --locked-cohort

adapter_args=(
  --manifest "${PATCH_MANIFEST}"
  --patient-manifest "${PUBLIC_PATIENT_MANIFEST}"
  --patch-dataset-root "${PATCH_DATASET_ROOT}"
  --out-cohort-root "${COHORT_ROOT}"
)
if [[ "${OVERWRITE:-0}" == "1" ]]; then
  adapter_args+=(--overwrite)
fi
run_python "${PIPELINE_ROOT}/scripts/prepare_reproduction_workspace.py" "${adapter_args[@]}"

echo "Prepared exact-reproduction cohort root: ${COHORT_ROOT}"
