#!/usr/bin/env bash
# Launch the local, single-user research viewer with the frozen model.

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

require_var MODEL_PACKAGE
umask 077
export PYTHONDONTWRITEBYTECODE=1
activate_environment
require_file "${MODEL_PACKAGE}/manifest.json"
workspace=${WORKSPACE:-${HOME}/.lungct/single_case_ui}
host=${HOST:-127.0.0.1}
port=${PORT:-8765}
device=${DEVICE:-auto}

run_python "${PIPELINE_ROOT}/scripts/validate_final_model_package.py" \
  --model-package "${MODEL_PACKAGE}" \
  --lock-file "${PIPELINE_ROOT}/reference/FinalModelLock.json"

printf -v CT_CASCADE_INFERENCE_CMD "%q %q --model-package %q --device %q --skip-checksums" \
  "${PYTHON_BIN}" "${PIPELINE_ROOT}/scripts/run_final_model_package_inference.py" \
  "${MODEL_PACKAGE}" "${device}"
export CT_CASCADE_INFERENCE_CMD

echo "Single-case UI: http://${host}:${port}"
echo "The UI invokes only the validated model package; experiment directories are not consulted."
PYTHONPATH="${PIPELINE_ROOT}/src:${PIPELINE_ROOT}/scripts" \
  "${PYTHON_BIN}" "${PIPELINE_ROOT}/scripts/run_single_case_ui.py" \
  --host "${host}" --port "${port}" --workspace-default "${workspace}"
