#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

# Activate your project environment before running this script.
# Activate your project environment before running this script.

export SO100_HPT_ZARR_ROOT="${SO100_HPT_ZARR_ROOT:?Set SO100_HPT_ZARR_ROOT to your dataset directory}"
export APRICOT_HUMAN_RIGHT_ARM_PART1234_ZARR_ROOT="${APRICOT_HUMAN_RIGHT_ARM_PART1234_ZARR_ROOT:?Set APRICOT_HUMAN_RIGHT_ARM_PART1234_ZARR_ROOT to your dataset directory}"

STEPS="${STEPS:-80000}"
DESC="${DESC:-right_arm_human_indomain_part1234_headframe_smoothrot_w9_xyzadaptive_w9_steps${STEPS}}"

python egomimic/trainHydra.py \
  --config-name train_zarr_so100_apricot_right_arm_cotrain_human_indomain_part1234_headframe_smoothrot_w9_xyz_adaptive_w9 \
  trainer.max_steps="${STEPS}" \
  model.scheduler.T_max="${STEPS}" \
  description="${DESC}" \
  ckpt_path=null \
  "$@"
