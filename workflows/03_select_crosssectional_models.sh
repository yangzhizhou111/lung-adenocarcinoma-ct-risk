#!/usr/bin/env bash
# Run after all arrays from 02_submit_crosssectional_training.sh complete.
# Stage-II full-cohort scoring uses a GPU; invoke this workflow on a GPU node.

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

seed=20260625
weight_step=0.02
bootstrap=${BOOTSTRAP:-5000}

stage1_dir=${OUTPUT_ROOT}/stage1_crosssectional_selection
stage2_audit_dir=${OUTPUT_ROOT}/stage2_component_audit
stage2_cross_dir=${OUTPUT_ROOT}/stage2_crosssectional_cascade
direct_component_dir=${OUTPUT_ROOT}/direct_component_selection
direct_dir=${OUTPUT_ROOT}/direct_highrisk_ensemble

run_python "${PIPELINE_ROOT}/scripts/select_stage1_combo_by_oof_auc.py" \
  --cohort-root "${COHORT_ROOT}" \
  --out-dir "${stage1_dir}" \
  --seed "${seed}" \
  --weight-step "${weight_step}" \
  --bootstrap "${bootstrap}" \
  --n-jobs "${N_JOBS:-8}" \
  --chunk-size "${CHUNK_SIZE:-2048}" \
  --candidate-mode best_lr_per_geometry

run_python "${PIPELINE_ROOT}/scripts/select_seed0625_consistent_components.py" \
  --cohort-root "${COHORT_ROOT}" \
  --endpoint stage2 \
  --out-dir "${stage2_audit_dir}" \
  --seed "${seed}"

run_python "${PIPELINE_ROOT}/scripts/score_selected_highrisk_stage2_components.py" \
  --cohort-root "${COHORT_ROOT}" \
  --component-report-dir "${stage2_audit_dir}" \
  --selection-scope best_lr_per_geometry \
  --device "${DEVICE:-cuda}" \
  --batch-size 0 \
  --num-workers "${NUM_WORKERS:-4}"

run_python "${PIPELINE_ROOT}/scripts/select_seed0625_consistent_components.py" \
  --cohort-root "${COHORT_ROOT}" \
  --endpoint direct \
  --out-dir "${direct_component_dir}" \
  --seed "${seed}"

run_python "${PIPELINE_ROOT}/scripts/ensemble_stage1_emv_fmcib.py" \
  --cohort-root "${COHORT_ROOT}" \
  --emv-report-dir "${direct_component_dir}" \
  --fmcib-run "$(<"${direct_component_dir}/selected_fmcib_run.txt")" \
  --out-dir "${direct_dir}" \
  --probability-column prob_high_risk_end_to_end \
  --target-column target \
  --weight-step "${weight_step}" \
  --include-reference-simplex-weights 0 \
  --selection-scope simplex_only \
  --bootstrap "${bootstrap}" \
  --seed "${seed}"

run_python "${PIPELINE_ROOT}/scripts/select_stage2_combo_by_cascade_oof_auc.py" \
  --cohort-root "${COHORT_ROOT}" \
  --stage1-ensemble-dir "${stage1_dir}" \
  --direct-ensemble-dir "${direct_dir}" \
  --out-dir "${stage2_cross_dir}" \
  --candidate-seed "${seed}" \
  --weight-step "${weight_step}" \
  --bootstrap "${bootstrap}" \
  --chunk-size "${CHUNK_SIZE:-2048}" \
  --candidate-mode best_lr_per_geometry \
  --seed "${seed}"

cat > "${OUTPUT_ROOT}/crosssectional_outputs.env" <<EOF
STAGE1_CROSS_DIR=${stage1_dir}
STAGE2_CROSS_DIR=${stage2_cross_dir}
DIRECT_DIR=${direct_dir}
STAGE2_COMPONENT_AUDIT_DIR=${stage2_audit_dir}
EOF

echo "Cross-sectional selection complete: ${OUTPUT_ROOT}/crosssectional_outputs.env"
