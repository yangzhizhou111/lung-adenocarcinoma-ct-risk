#!/usr/bin/env bash
set -euo pipefail

WORKFLOW_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PIPELINE_ROOT=${PIPELINE_ROOT:-$(cd "${WORKFLOW_DIR}/.." && pwd)}
: "${ROI_REVIEW_JOBS_TSV:?Set ROI_REVIEW_JOBS_TSV to roi_review_jobs.tsv}"

if [[ -n "${ENV_ACTIVATE:-}" ]]; then
  # shellcheck disable=SC1090
  source "${ENV_ACTIVATE}"
fi
if [[ ! -f "${ROI_REVIEW_JOBS_TSV}" ]]; then
  echo "Missing ROI review job list: ${ROI_REVIEW_JOBS_TSV}" >&2
  exit 2
fi

export ROI_REVIEW_JOBS_TSV
host=${HOST:-127.0.0.1}
port=${PORT:-8000}
echo "ROI review writes decisions into the controlled seed JSON files and job list."
echo "Open: http://${host}:${port}"
PYTHONPATH="${PIPELINE_ROOT}/src:${PIPELINE_ROOT}/scripts" \
  "${PYTHON_BIN:-python}" "${PIPELINE_ROOT}/scripts/review_seed_ui.py" --host "${host}" --port "${port}"
