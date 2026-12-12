#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"

# Activate your project environment before running this script.

if [[ -z "${PINGTI_HPT_JOINT_LOAD_ZARR_ROOT:-}" ]]; then
  echo "Set PINGTI_HPT_JOINT_LOAD_ZARR_ROOT to the PingTi Zarr dataset root." >&2
  exit 2
fi

python egomimic/trainHydra.py \
  --config-name train_zarr_pingti_right_arm_joint_load_dual_camera_history8_camera_only_relative_joint_tiny_equal_swing_epochs \
  "$@"
