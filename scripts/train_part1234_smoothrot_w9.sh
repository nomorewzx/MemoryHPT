#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

# Activate your project environment before running this script.

export APRICOT_HUMAN_RIGHT_ARM_PART1234_SMOOTHROT_W9_ZARR_ROOT="${APRICOT_HUMAN_RIGHT_ARM_PART1234_SMOOTHROT_W9_ZARR_ROOT:?Set APRICOT_HUMAN_RIGHT_ARM_PART1234_SMOOTHROT_W9_ZARR_ROOT to your dataset directory}"

python egomimic/trainHydra.py \
  --config-name train_zarr_so100_apricot_right_arm_cotrain_human_indomain_part1234_smoothrot_w9 \
  "$@"
