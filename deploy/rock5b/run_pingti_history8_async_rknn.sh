#!/usr/bin/env bash
set -euo pipefail

# Rock5B Plus launcher matching the RTX 5080 asynchronous PingTi rollout:
# Prediction=100, resampled=30, execute/query=25, blend=5, control=30 Hz.
# Motors remain disabled unless ENABLE_MOTORS=1 is explicitly supplied.

EgoVerse_ROOT="${EGOVERSE_ROOT:-/home/radxa/hpt_sbc_bench/EgoVerse}"
PYTHON_BIN="${PYTHON_BIN:-/home/radxa/miniforge3/envs/py310/bin/python}"
CHECKPOINT="${CHECKPOINT:-/home/radxa/hpt_sbc_bench/checkpoints/history8_hpt_base_step_42000.ckpt}"
RKNN_RESNET_DIR="${RKNN_RESNET_DIR:-/home/radxa/hpt_sbc_bench/rknn}"
RKNN_TRANSFORMER_DIR="${RKNN_TRANSFORMER_DIR:-/home/radxa/hpt_sbc_bench/v232/models}"

ROBOT_TYPE="${ROBOT_TYPE:-pingti_lite_follower}"
ROBOT_ID="${ROBOT_ID:-bimanual_pingti_lite_follower_right}"
PORT="${PORT:-/dev/ttyUSB0}"
TOP_CAMERA="${TOP_CAMERA:-4}"
WRIST_CAMERA="${WRIST_CAMERA:-6}"
MAX_STEPS="${MAX_STEPS:-2700}"
FM_STEPS="${FM_STEPS:-10}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python is not executable: ${PYTHON_BIN}" >&2
  exit 2
fi
for required in "${CHECKPOINT}" "${RKNN_RESNET_DIR}" "${RKNN_TRANSFORMER_DIR}"; do
  if [[ ! -e "${required}" ]]; then
    echo "Required path is missing: ${required}" >&2
    exit 2
  fi
done

motor_args=(--dry-run)
if [[ "${ENABLE_MOTORS:-0}" == "1" ]]; then
  motor_args=(--enable-motors)
fi

video_args=()
if [[ "${RECORD_VIDEO:-1}" == "1" ]]; then
  video_args=(--record-video)
fi

cd "${EgoVerse_ROOT}"
exec "${PYTHON_BIN}" \
  egomimic/robot/pingti_hpt_joint_receding_rollout_async_rknn.py \
  --checkpoint "${CHECKPOINT}" \
  --rknn-resnet-dir "${RKNN_RESNET_DIR}" \
  --rknn-transformer-dir "${RKNN_TRANSFORMER_DIR}" \
  --rknn-fm-steps "${FM_STEPS}" \
  --device cpu \
  --precision fp32 \
  --action-representation joint_query_delta \
  --robot-type "${ROBOT_TYPE}" \
  --robot-id "${ROBOT_ID}" \
  --port "${PORT}" \
  --top-camera "${TOP_CAMERA}" \
  --wrist-camera "${WRIST_CAMERA}" \
  --camera-width 640 \
  --camera-height 480 \
  --camera-fps 30 \
  --camera-fourcc MJPG \
  --top-rotate-180 \
  --no-wrist-rotate-180 \
  --frequency 30 \
  --query-frequency 25 \
  --resampled-action-len 30 \
  --action-start-index 0 \
  --rollout-blend-steps 5 \
  --rollout-blend-dims all \
  --no-use-history-actions \
  --rknn-history-window-only \
  --async-resnet-queue-size 8 \
  --async-resnet-query-timeout-s 8 \
  --max-steps "${MAX_STEPS}" \
  --max-joint-delta 10 \
  --max-gripper-delta 30 \
  --joint-limit-margin 1.5 \
  --stuck-action warn \
  --stuck-window 30 \
  --post-rollout-hold-s 1 \
  --print-every 30 \
  --keep-torque-on-disconnect \
  "${video_args[@]}" \
  "${motor_args[@]}" \
  "$@"
