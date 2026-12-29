#!/usr/bin/env bash

set -euo pipefail

WORKFLOW_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PIPELINE_ROOT=${PIPELINE_ROOT:-$(cd "${WORKFLOW_DIR}/.." && pwd)}
PYTHON_BIN=${PYTHON_BIN:-python}

require_var() {
  local name=$1
  if [[ -z "${!name:-}" ]]; then
    echo "Required environment variable is not set: ${name}" >&2
    exit 2
  fi
}

require_file() {
  local path=$1
  if [[ ! -f "${path}" ]]; then
    echo "Required file is missing: ${path}" >&2
    exit 2
  fi
}

activate_environment() {
  if [[ -n "${ENV_ACTIVATE:-}" ]]; then
    require_file "${ENV_ACTIVATE}"
    # shellcheck disable=SC1090
    source "${ENV_ACTIVATE}"
  fi
}

run_python() {
  PYTHONPATH="${PIPELINE_ROOT}/src:${PIPELINE_ROOT}/scripts" "${PYTHON_BIN}" "$@"
}

require_reproduction_paths() {
  require_var COHORT_ROOT
  require_var OUTPUT_ROOT
  mkdir -p "${COHORT_ROOT}/modeling" "${COHORT_ROOT}/reports" "${OUTPUT_ROOT}/logs"
}
