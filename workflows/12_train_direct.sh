#!/usr/bin/env bash
# Matched direct high-risk residual-longitudinal comparator; selection is internal OOF.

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

seed=20260625
bootstrap=${BOOTSTRAP:-5000}
direct_root=${OUTPUT_ROOT}/direct
direct_feature_dir=${direct_root}/features
direct_model_dir=${direct_root}/models
direct_ensemble_dir=${direct_root}/ensemble

run_python "${PIPELINE_ROOT}/scripts/extract_stage1_tevit_allscan_features.py" \
  --cohort-root "${COHORT_ROOT}" \
  --out-dir "${direct_feature_dir}" \
  --endpoint direct_high_risk \
  --seed "${seed}" \
  --candidate-mode best_lr_per_geometry \
  --batch-size 0 \
  --num-workers "${NUM_WORKERS:-8}" \
  --tta-profile none \
  --checkpoint-source-mode canonical \
  --final-train-all-splits external \
  --device "${DEVICE:-cuda}"

run_python "${PIPELINE_ROOT}/scripts/train_stage1_tevit_from_allscan_features.py" \
  --feature-dir "${direct_feature_dir}" \
  --out-dir "${direct_model_dir}" \
  --endpoint direct_high_risk \
  --residual-modes residual \
  --lrs 3e-5 \
  --weight-decay 0.05 \
  --embed-dim 64 \
  --depth 8 \
  --heads 8 \
  --dim-head 64 \
  --mlp-ratio 4.0 \
  --dropout 0.10 \
  --pooling mean \
  --max-scans 3 \
  --time-scale-days 30.33 \
  --epochs 150 \
  --warmup-epochs 10 \
  --patience 20 \
  --min-epochs 20 \
  --batch-size 64 \
  --seed "${seed}" \
  --probability-column prob_high_risk_end_to_end \
  --device "${DEVICE:-cuda}"

run_python "${PIPELINE_ROOT}/scripts/select_stage1_tevit_ensemble_by_oof_auc.py" \
  --tevit-dir "${direct_model_dir}" \
  --out-dir "${direct_ensemble_dir}" \
  --endpoint direct_high_risk \
  --weight-step 0.02 \
  --bootstrap "${bootstrap}" \
  --seed "${seed}" \
  --probability-column prob_high_risk_end_to_end \
  --target-column target

echo "Direct high-risk model complete: ${direct_ensemble_dir}"
