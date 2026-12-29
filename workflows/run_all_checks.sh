#!/usr/bin/env bash
set -euo pipefail

WORKFLOW_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PIPELINE_ROOT=${PIPELINE_ROOT:-$(cd "${WORKFLOW_DIR}/.." && pwd)}
PYTHON_BIN=${PYTHON_BIN:-python}
export PYTHONDONTWRITEBYTECODE=1

PYTHONPATH="${PIPELINE_ROOT}:${PIPELINE_ROOT}/src:${PIPELINE_ROOT}/scripts" \
  "${PYTHON_BIN}" -m unittest discover -s "${PIPELINE_ROOT}/tests" -v
"${PYTHON_BIN}" "${PIPELINE_ROOT}/scripts/validate_workflow_dependencies.py" "${PIPELINE_ROOT}"
echo "Tests and workflow checks passed."
