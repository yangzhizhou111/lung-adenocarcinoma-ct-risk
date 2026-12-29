#!/usr/bin/env bash
# Controlled raw-DICOM route. Run one mode at a time because ROI localization
# is a required human-review boundary.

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

require_var COHORT_ROOT
activate_environment

mode=${1:-}
patch_root=${PATCH_ROOT:-${COHORT_ROOT}/patches/final_roi50_0p781mm_64_rawhu}

array_hint() {
  local joblist=$1
  local chunk_size=$2
  local wrapper=$3
  local stage=$4
  require_file "${joblist}"
  local total
  local tasks
  total=$(( $(wc -l < "${joblist}") - 1 ))
  if (( total < 1 )); then
    echo "No ${stage} jobs remain: ${joblist}"
    return
  fi
  tasks=$(( (total + chunk_size - 1) / chunk_size ))
  cat <<EOF
Submit ${stage} on an appropriate compute partition:
sbatch --array=1-${tasks}%\${MAX_PARALLEL:-4} \\
  --export=ALL,PIPELINE_ROOT='${PIPELINE_ROOT}',COHORT_ROOT='${COHORT_ROOT}',JOBLIST='${joblist}',CHUNK_SIZE='${chunk_size}' \\
  '${WORKFLOW_DIR}/${wrapper}'
EOF
}

case "${mode}" in
  dicom-to-lobe-jobs)
    require_var LOOKUP_XLSX
    require_var RAW_CT_ROOT
    require_var COHORT_NAME
    run_python "${PIPELINE_ROOT}/scripts/import_lookup.py" \
      --lookup-xlsx "${LOOKUP_XLSX}" --cohort "${COHORT_NAME}" --cohort-root "${COHORT_ROOT}"
    run_python "${PIPELINE_ROOT}/scripts/inventory_raw_ct.py" \
      --raw-ct-root "${RAW_CT_ROOT}" --cohort-root "${COHORT_ROOT}"
    run_python "${PIPELINE_ROOT}/scripts/match_and_curate.py" \
      --cohort "${COHORT_NAME}" --cohort-root "${COHORT_ROOT}" --copy-mode "${COPY_MODE:-symlink}"
    run_python "${PIPELINE_ROOT}/scripts/select_axial_series.py" \
      --cohort-root "${COHORT_ROOT}" --max-thickness-mm 1.5 --min-slices 50 \
      --sample-slices 20 --axial-thresh 0.80 --fullscan-mixture-check 1
    run_python "${PIPELINE_ROOT}/scripts/convert_selected_to_nifti.py" --cohort-root "${COHORT_ROOT}"
    run_python "${PIPELINE_ROOT}/scripts/normalize_nifti_to_lps.py" --cohort-root "${COHORT_ROOT}"
    run_python "${PIPELINE_ROOT}/scripts/qc_nifti.py" --cohort-root "${COHORT_ROOT}"
    run_python "${PIPELINE_ROOT}/scripts/make_lobe_mask_joblist.py" --cohort-root "${COHORT_ROOT}"
    array_hint "${COHORT_ROOT}/reports/lobe_mask_jobs.tsv" "${LOBE_CHUNK_SIZE:-50}" \
      slurm_lobe_masks_array.sbatch "lobe-mask"
    ;;
  lobe-to-seed-jobs)
    require_var BUNDLE_CACHE_ROOT
    run_python "${PIPELINE_ROOT}/scripts/collect_lobe_mask_status.py" --cohort-root "${COHORT_ROOT}"
    run_python "${PIPELINE_ROOT}/scripts/make_monai_seed_joblist.py" --cohort-root "${COHORT_ROOT}"
    array_hint "${COHORT_ROOT}/reports/monai_seed_jobs.tsv" "${SEED_CHUNK_SIZE:-25}" \
      slurm_monai_seeds_array.sbatch "MONAI seed"
    ;;
  seed-to-review)
    run_python "${PIPELINE_ROOT}/scripts/collect_monai_seed_status.py" --cohort-root "${COHORT_ROOT}"
    run_python "${PIPELINE_ROOT}/scripts/make_roi_review_joblist.py" --cohort-root "${COHORT_ROOT}"
    echo "Launch the required human ROI review with:"
    echo "ROI_REVIEW_JOBS_TSV='${COHORT_ROOT}/reports/roi_review_jobs.tsv' bash '${WORKFLOW_DIR}/00_launch_roi_review_ui.sh'"
    ;;
  review-to-patch-jobs)
    run_python "${PIPELINE_ROOT}/scripts/collect_roi_review_status.py" --cohort-root "${COHORT_ROOT}"
    run_python "${PIPELINE_ROOT}/scripts/build_final_scan_list_from_review.py" \
      --cohort-root "${COHORT_ROOT}" --overwrite
    run_python "${PIPELINE_ROOT}/scripts/make_final_patch_joblist.py" \
      --cohort-root "${COHORT_ROOT}" \
      --out-root "${patch_root}" \
      --out "${COHORT_ROOT}/reports/final_patch_jobs_rawhu64.tsv" \
      --strict-paths 1
    array_hint "${COHORT_ROOT}/reports/final_patch_jobs_rawhu64.tsv" "${PATCH_CHUNK_SIZE:-25}" \
      slurm_extract_patches_array.sbatch "canonical patch"
    ;;
  patch-qc)
    run_python "${PIPELINE_ROOT}/scripts/collect_final_patch_status.py" \
      --cohort-root "${COHORT_ROOT}" --out-root "${patch_root}" \
      --out "${COHORT_ROOT}/reports/final_patch_status_rawhu64.csv"
    run_python "${PIPELINE_ROOT}/scripts/validate_patch_geometry.py" \
      --cohort-root "${COHORT_ROOT}" --patch-root "${patch_root}" \
      --expected-shape 1 64 64 64 \
      --expected-pixdim 0.78125 0.78125 0.78125 \
      --expected-intensity-mode raw_hu
    run_python "${PIPELINE_ROOT}/scripts/qc_final_patches.py" \
      --cohort-root "${COHORT_ROOT}" --out-root "${patch_root}" \
      --write-manuscript-montage 0
    ;;
  *)
    cat >&2 <<EOF
Usage: $0 MODE

Modes, in order:
  dicom-to-lobe-jobs
  lobe-to-seed-jobs
  seed-to-review
  review-to-patch-jobs
  patch-qc

This route starts from an authorized local DICOM tree. Institutional data
retrieval is intentionally outside the public code release.
EOF
    exit 2
    ;;
esac
