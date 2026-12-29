#!/usr/bin/env bash
# Lock cross-sectional Stage II under frozen longitudinal Stage I, run the
# longitudinal Stage-II comparator, and evaluate only after internal selection.
# Run on a GPU node because Stage-II feature extraction/training is included.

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
require_file "${OUTPUT_ROOT}/stage1_longitudinal_outputs.env"
# shellcheck disable=SC1090
source "${OUTPUT_ROOT}/crosssectional_outputs.env"
# shellcheck disable=SC1090
source "${OUTPUT_ROOT}/stage1_longitudinal_outputs.env"

hybrid_dir=${OUTPUT_ROOT}/final_hybrid_selection
stage2_feature_dir=${OUTPUT_ROOT}/stage2_longitudinal_features
stage2_long_model_dir=${OUTPUT_ROOT}/stage2_longitudinal_models
full_long_dir=${OUTPUT_ROOT}/stage2_longitudinal_cascade
stage2_architecture_dir=${OUTPUT_ROOT}/stage2_architecture_selection
metrics_dir=${OUTPUT_ROOT}/final_evaluation

run_python "${PIPELINE_ROOT}/scripts/select_stage2_combo_by_cascade_oof_auc.py" \
  --cohort-root "${COHORT_ROOT}" \
  --stage1-ensemble-dir "${STAGE1_LONG_DIR}" \
  --direct-ensemble-dir "${DIRECT_DIR}" \
  --out-dir "${hybrid_dir}" \
  --candidate-seed 20260625 \
  --weight-step 0.02 \
  --bootstrap "${BOOTSTRAP:-5000}" \
  --chunk-size "${CHUNK_SIZE:-2048}" \
  --candidate-mode best_lr_per_geometry \
  --seed 20260625

run_python "${PIPELINE_ROOT}/scripts/extract_stage1_tevit_allscan_features.py" \
  --endpoint stage2 \
  --cohort-root "${COHORT_ROOT}" \
  --out-dir "${stage2_feature_dir}" \
  --seed 20260625 \
  --candidate-mode best_lr_per_geometry \
  --stage2-final-dir "${hybrid_dir}" \
  --batch-size 0 \
  --num-workers "${NUM_WORKERS:-8}" \
  --tta-profile none \
  --checkpoint-source-mode canonical \
  --final-train-all-splits external \
  --device "${DEVICE:-cuda}"

run_python "${PIPELINE_ROOT}/scripts/train_stage1_tevit_from_allscan_features.py" \
  --endpoint stage2 \
  --feature-dir "${stage2_feature_dir}" \
  --out-dir "${stage2_long_model_dir}" \
  --residual-modes residual \
  --lrs 1e-4 \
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
  --probability-column prob_high_risk_conditional \
  --device "${DEVICE:-cuda}"

run_python "${PIPELINE_ROOT}/scripts/select_stage2_tevit_locked_cascade_by_oof_auc.py" \
  --cohort-root "${COHORT_ROOT}" \
  --stage1-ensemble-dir "${STAGE1_LONG_DIR}" \
  --tevit-dir "${stage2_long_model_dir}" \
  --out-dir "${full_long_dir}" \
  --stage1-prob-column prob_invasive \
  --stage2-prob-column prob_high_risk_conditional \
  --weight-step 0.02 \
  --bootstrap "${BOOTSTRAP:-5000}" \
  --seed 20260625 \
  --chunk-size "${CHUNK_SIZE:-2048}"

run_python "${PIPELINE_ROOT}/scripts/compare_internal_model_architectures.py" \
  --endpoint stage2 \
  --simple-dir "${hybrid_dir}" \
  --complex-dir "${full_long_dir}" \
  --simple-name cross-sectional \
  --complex-name residual_longitudinal \
  --precision-decimals 3 \
  --out-dir "${stage2_architecture_dir}"

run_python "${PIPELINE_ROOT}/scripts/compute_final_locked_threshold_calibration_comparison.py" \
  --cohort-root "${COHORT_ROOT}" \
  --out-dir "${metrics_dir}" \
  --bootstrap "${BOOTSTRAP:-5000}" \
  --seed 20260625 \
  --calibration-bins 10 \
  --stage1-cross-dir "${STAGE1_CROSS_DIR}" \
  --stage1-longitudinal-dir "${STAGE1_LONG_DIR}" \
  --crosssectional-cascade-dir "${STAGE2_CROSS_DIR}" \
  --hybrid-cascade-dir "${hybrid_dir}" \
  --full-longitudinal-cascade-dir "${full_long_dir}"

cat > "${OUTPUT_ROOT}/final_outputs.env" <<EOF
FINAL_HYBRID_DIR=${hybrid_dir}
STAGE2_LONG_DIR=${full_long_dir}
STAGE2_ARCHITECTURE_DIR=${stage2_architecture_dir}
FINAL_METRICS_DIR=${metrics_dir}
EOF

echo "Final hybrid evaluation complete: ${metrics_dir}"
