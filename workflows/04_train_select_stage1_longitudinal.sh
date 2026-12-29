#!/usr/bin/env bash
# Frozen-feature residual longitudinal Stage-I development and internal selection.
# Feature extraction and transformer training require a GPU node.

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
require_file "${OUTPUT_ROOT}/crosssectional_outputs.env"
# shellcheck disable=SC1090
source "${OUTPUT_ROOT}/crosssectional_outputs.env"

feature_dir=${OUTPUT_ROOT}/stage1_longitudinal_features
model_dir=${OUTPUT_ROOT}/stage1_longitudinal_models
ensemble_dir=${OUTPUT_ROOT}/stage1_longitudinal_ensemble
comparison_dir=${OUTPUT_ROOT}/stage1_architecture_selection

run_python "${PIPELINE_ROOT}/scripts/extract_stage1_tevit_allscan_features.py" \
  --endpoint stage1 \
  --cohort-root "${COHORT_ROOT}" \
  --out-dir "${feature_dir}" \
  --seed 20260625 \
  --candidate-mode best_lr_per_geometry \
  --batch-size 0 \
  --num-workers "${NUM_WORKERS:-8}" \
  --tta-profile none \
  --checkpoint-source-mode canonical \
  --final-train-all-splits external \
  --device "${DEVICE:-cuda}"

run_python "${PIPELINE_ROOT}/scripts/train_stage1_tevit_from_allscan_features.py" \
  --endpoint stage1 \
  --feature-dir "${feature_dir}" \
  --out-dir "${model_dir}" \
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
  --seed 20260625 \
  --device "${DEVICE:-cuda}"

run_python "${PIPELINE_ROOT}/scripts/select_stage1_tevit_ensemble_by_oof_auc.py" \
  --tevit-dir "${model_dir}" \
  --out-dir "${ensemble_dir}" \
  --weight-step 0.02 \
  --bootstrap "${BOOTSTRAP:-5000}" \
  --seed 20260625 \
  --probability-column prob_invasive \
  --target-column target

run_python "${PIPELINE_ROOT}/scripts/compare_internal_model_architectures.py" \
  --endpoint stage1 \
  --simple-dir "${STAGE1_CROSS_DIR}" \
  --complex-dir "${ensemble_dir}" \
  --simple-name cross-sectional \
  --complex-name residual_longitudinal \
  --precision-decimals 3 \
  --out-dir "${comparison_dir}"

cat > "${OUTPUT_ROOT}/stage1_longitudinal_outputs.env" <<EOF
STAGE1_FEATURE_DIR=${feature_dir}
STAGE1_LONG_MODEL_DIR=${model_dir}
STAGE1_LONG_DIR=${ensemble_dir}
STAGE1_ARCHITECTURE_DIR=${comparison_dir}
EOF

echo "Stage-I longitudinal selection complete: ${ensemble_dir}"
