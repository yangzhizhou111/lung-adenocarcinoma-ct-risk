#!/usr/bin/env bash

set -euo pipefail

: "${PIPELINE_ROOT:?Set PIPELINE_ROOT to publication_pipeline}"
: "${COHORT_ROOT:?Set COHORT_ROOT to the generated reproduction cohort root}"
: "${ENDPOINT:?Set ENDPOINT to stage1, stage2, or direct}"
: "${MODEL_FAMILY:?Set MODEL_FAMILY to emv or fmcib}"
: "${SLURM_ARRAY_TASK_ID:?Submit this file as a Slurm array}"

if [[ -n "${ENV_ACTIVATE:-}" ]]; then
  # shellcheck disable=SC1090
  source "${ENV_ACTIVATE}"
fi
PYTHON_BIN=${PYTHON_BIN:-python}
export PYTHONPATH="${PIPELINE_ROOT}/src:${PIPELINE_ROOT}/scripts"
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-${TMPDIR:-/tmp}/ct_pipeline_cache}
export TORCH_HOME=${TORCH_HOME:-${XDG_CACHE_HOME}/torch}
mkdir -p "${COHORT_ROOT}/modeling" "${XDG_CACHE_HOME}" "${TORCH_HOME}"

case "${ENDPOINT}" in
  stage1)
    task=stage1
    loss_mode=unweighted
    prefix_emv=stage1_emv3dcnn_geometrygrid_recent180_seed20260625
    prefix_fmcib=stage1_fmcib_cropgrid_b8_seed20260625
    ;;
  stage2)
    task=stage2
    loss_mode=weighted
    prefix_emv=stage2_emv3dcnn_geometrygrid_recent180_seed20260625
    prefix_fmcib=stage2_fmcib_cropgrid_b8_seed20260625
    ;;
  direct)
    task=direct_high_risk
    loss_mode=weighted
    prefix_emv=direct_highrisk_emv3dcnn_geometrygrid_recent180_seed20260625
    prefix_fmcib=direct_highrisk_fmcib_cropgrid_b8_seed20260625
    ;;
  *)
    echo "Unsupported ENDPOINT=${ENDPOINT}" >&2
    exit 2
    ;;
esac

geometry_tags=(small40 large60)
crop_0=(48 32 16)
crop_1=(64 48 32)

if [[ "${MODEL_FAMILY}" == "emv" ]]; then
  backbones=(inception vgg resnet)
  learning_rates=(1e-4 3e-4 1e-3)
  learning_rate_tags=(lr1em4 lr3em4 lr1em3)
  geometry_id=$((SLURM_ARRAY_TASK_ID / 9))
  remainder=$((SLURM_ARRAY_TASK_ID % 9))
  backbone_id=$((remainder / 3))
  learning_rate_id=$((remainder % 3))
  if [[ "${geometry_id}" == "0" ]]; then
    crop=("${crop_0[@]}")
    input_size=40
  elif [[ "${geometry_id}" == "1" ]]; then
    crop=("${crop_1[@]}")
    input_size=60
  else
    echo "Invalid EMV array index: ${SLURM_ARRAY_TASK_ID}" >&2
    exit 2
  fi
  backbone=${backbones[${backbone_id}]}
  learning_rate=${learning_rates[${learning_rate_id}]}
  run_name=${prefix_emv}_${geometry_tags[${geometry_id}]}_${backbone}_${learning_rate_tags[${learning_rate_id}]}
  "${PYTHON_BIN}" "${PIPELINE_ROOT}/scripts/train_stage1_emv3dcnn_benchmark.py" \
    --cohort-root "${COHORT_ROOT}" \
    --out-dir "${COHORT_ROOT}/modeling/${run_name}" \
    --task "${task}" \
    --recent-days 180 \
    --backbone "${backbone}" \
    --custom-view-crop-voxels "${crop[@]}" \
    --input-size-override "${input_size}" \
    --epochs 150 \
    --batch-size 0 \
    --lr "${learning_rate}" \
    --optimizer adam \
    --weight-decay 1e-4 \
    --dropout 0.50 \
    --loss-mode "${loss_mode}" \
    --selection-metric auc \
    --auc-selection-tolerance 0.01 \
    --patience 15 \
    --min-epochs 10 \
    --spatial-shift-vox 4 \
    --spatial-shift-prob 1.0 \
    --native-resolution-prob 0.45 \
    --native-xy-max-mm 1.0 \
    --native-z-max-mm 1.25 \
    --rotation-prob 0.50 \
    --rotation-max-degrees 7.5 \
    --spatial-filter-prob 0.40 \
    --noise-prob 0.65 \
    --num-workers "${NUM_WORKERS:-4}" \
    --seed 20260625 \
    --evaluate-external 1 \
    --device cuda
elif [[ "${MODEL_FAMILY}" == "fmcib" ]]; then
  : "${FMCIB_WEIGHTS:?Set FMCIB_WEIGHTS to the official FMCIB model_weights.torch file}"
  backbone_learning_rates=(1e-7 3e-7 1e-6)
  backbone_learning_rate_tags=(bb1em7 bb3em7 bb1em6)
  geometry_id=$((SLURM_ARRAY_TASK_ID / 3))
  learning_rate_id=$((SLURM_ARRAY_TASK_ID % 3))
  if [[ "${geometry_id}" == "0" ]]; then
    crop=("${crop_0[@]}")
    crop_tag=small
  elif [[ "${geometry_id}" == "1" ]]; then
    crop=("${crop_1[@]}")
    crop_tag=large
  else
    echo "Invalid FMCIB array index: ${SLURM_ARRAY_TASK_ID}" >&2
    exit 2
  fi
  backbone_learning_rate=${backbone_learning_rates[${learning_rate_id}]}
  run_name=${prefix_fmcib}_${crop_tag}_last1_h3em4_${backbone_learning_rate_tags[${learning_rate_id}]}_do50_v1
  "${PYTHON_BIN}" "${PIPELINE_ROOT}/scripts/train_stage1_fmcib_image_finetune_recent.py" \
    --cohort-root "${COHORT_ROOT}" \
    --out-dir "${COHORT_ROOT}/modeling/${run_name}" \
    --task "${task}" \
    --recent-days 180 \
    --fmcib-weights "${FMCIB_WEIGHTS}" \
    --fine-tune-mode lastn \
    --unfreeze-last-n 1 \
    --freeze-norm 1 \
    --crop-voxels "${crop[@]}" \
    --epochs 150 \
    --batch-size 8 \
    --lr 3e-4 \
    --backbone-lr "${backbone_learning_rate}" \
    --optimizer adamw \
    --weight-decay 1e-4 \
    --dropout 0.50 \
    --loss-mode "${loss_mode}" \
    --selection-metric auc \
    --auc-selection-tolerance 0.01 \
    --patience 15 \
    --min-epochs 10 \
    --spatial-shift-vox 4 \
    --spatial-shift-prob 1.0 \
    --native-resolution-prob 0.45 \
    --native-xy-max-mm 1.0 \
    --native-z-max-mm 1.25 \
    --rotation-prob 0.50 \
    --rotation-max-degrees 7.5 \
    --spatial-filter-prob 0.40 \
    --noise-prob 0.65 \
    --num-workers "${NUM_WORKERS:-4}" \
    --seed 20260625 \
    --evaluate-external 1 \
    --device cuda
else
  echo "Unsupported MODEL_FAMILY=${MODEL_FAMILY}" >&2
  exit 2
fi
