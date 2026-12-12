
source /home/zxwang/miniconda3/etc/profile.d/conda.sh
conda activate lerobot_py312

CKPT="/home/zxwang/repos/fork_egoverse/EgoVerse/logs/pingti_hpt/hpt_fm_pingti_jujube_target_condition_base_history8_597ep_noval_warmstart66k_resetopt_45k_mb16x2_w6pf1/checkpoints/step_10000.ckpt"
YOLO="/home/zxwang/repos/pick-target-annotator/runs/jujube_detector_hardneg_head_v3/yolov8s_jujube_hardneg_head/weights/best.pt"

RUN_ID="jujube_target_acq_v2_$(date +%Y%m%d_%H%M%S)"
OUT_DIR="/home/zxwang/repos/fork_egoverse/EgoVerse/logs/pingti_hpt/rollouts/${RUN_ID}"
mkdir -p "$OUT_DIR"

python egomimic/robot/pingti_hpt_target_conditioned_receding_rollout_async_resnet.py \
  --checkpoint "$CKPT" \
  --action-representation joint_query_delta \
  --port /dev/ttyUSB0 \
  --robot-type pingti_lite_follower \
  --robot-id bimanual_pingti_follower_right \
  --camera-type opencv \
  --top-camera 4 \
  --top-camera-key front \
  --wrist-camera 6 \
  --wrist-camera-key wrist \
  --camera-width 640 \
  --camera-height 480 \
  --camera-fps 30 \
  --camera-fourcc MJPG \
  --frequency 30 \
  --query-frequency 25 \
  --resampled-action-len 30 \
  --action-start-index 0 \
  --no-use-history-actions \
  --rollout-blend-steps 5 \
  --rollout-blend-dims pose \
  --async-resnet-queue-size 8 \
  --async-resnet-query-timeout-s 2.0 \
  --warmup-iters 3 \
  --max-steps 2700 \
  --max-joint-delta-deg 10.0 \
  --joint-limit-margin-deg 1.5 \
  --max-gripper-delta 30.0 \
  --lerobot-max-relative-target 20.0 \
  --stuck-action warn \
  --stuck-window 30 \
  --post-rollout-hold-s 1.0 \
  --print-every 30 \
  --precision bf16 \
  --keep-torque-on-disconnect \
  --online-target-tracker \
  --target-yolo-model "$YOLO" \
  --target-detector-device cuda:0 \
  --target-detector-image-size 640 \
  --target-detector-confidence 0.35 \
  --target-detector-interval 5 \
  --target-sam2-checkpoint /home/zxwang/models/sam2/checkpoints/sam2.1_hiera_tiny.pt \
  --target-sam2-image-size 512 \
  --target-tracker-device cuda:0 \
  --target-sam-interval 6 \
  --target-sam-anchor-max-age-s 0.30 \
  --target-acquisition-hits 3 \
  --target-acquisition-margin 0.08 \
  --target-acquisition-max-misses 1 \
  --target-selection-geometry-weight 0.5 \
  --target-selection-confidence-weight 0.5 \
  --target-precommit-sam-iou 0.30 \
  --target-precommit-sam-center-distance 0.12 \
  --target-precommit-sam-min-area-ratio 0.40 \
  --target-precommit-sam-max-area-ratio 2.50 \
  --target-precommit-sam-timeout-s 0.50 \
  --target-max-age-s 0.4 \
  --target-release-after-s 0.50 \
  --no-target-gripper-self-mask \
  --log-jsonl "$OUT_DIR/rollout.jsonl" \
  --record-video \
  --video-path "$OUT_DIR/top.mp4" \
  --wrist-video-path "$OUT_DIR/wrist.mp4" \
  --target-viz-video-path "$OUT_DIR/wrist_target_overlay.mp4" \
  --target-viz-jsonl "$OUT_DIR/tracker.jsonl" \
  --enable-motors



Rollout 实验：

## 新的 Target Condition rolloout 参数
1. 原 ckpt CKPT="/home/zxwang/repos/fork_egoverse/EgoVerse/outputs/target_condition_history8_jujube_426ep_v1/control/checkpoints/step_30000.ckpt"
2. 新 ckpt logs/pingti_hpt/hpt_fm_pingti_jujube_target_condition_base_history8_597ep_noval_warmstart66k_resetopt_45k_mb16x2_w6pf1/checkpoints/step_10000.ckpt
3. Precompute feature 后的 15k ckpt logs/pingti_hpt/hpt_fm_pingti_jujube_target_condition_base_history8_597ep_noval_cached_resnet18_resume10k_mb32x1/checkpoints/step_15000.ckpt
4. Precompute feature 后的 30k ckpt logs/pingti_hpt/hpt_fm_pingti_jujube_target_condition_base_history8_597ep_noval_cached_resnet18_resume10k_mb32x1/checkpoints/step_30000.ckpt
## Resample 到20，检查加速效果