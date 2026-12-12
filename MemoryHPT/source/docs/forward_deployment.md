## 0905 下午 Rollout

48k step ckpt

```jsx
CKPT=/home/zxwang/Downloads/hpt_base_history8_all282_step_48000.ckpt

```

54k step ckpt (0904 training dataset Finetune 至48k step之后，加上 0905上午的40mins 继续 fietune)

```jsx
CKPT=/home/zxwang/Downloads/hpt_base_history8_all282_step_54000.ckpt
```

Command

```jsx

CKPT=/home/zxwang/Downloads/hpt_base_history8_all282_step_48000.ckpt

python egomimic/robot/pingti_hpt_joint_receding_rollout_async_resnet.py \
  --checkpoint "$CKPT" \
  --action-representation joint_query_delta \
  --port /dev/ttyUSB0 \
  --robot-id bimanual_pingti_follower_right \
  --camera-type opencv \
  --camera 4 \
  --camera-key front \
  --wrist-camera 6 \
  --wrist-camera-key wrist \
  --camera-width 640 \
  --camera-height 480 \
  --camera-fps 30 \
  --camera-fourcc MJPG \
  --frequency 30 \
  --query-frequency 25 \
  --resampled-action-len 30 \
  --rollout-blend-steps 5 \
  --rollout-blend-dims pose \
  --action-start-index 0 \
  --no-use-history-actions \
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
  --enable-motors \
  --record-video

```

Rollout Table

| RolloutID | Success / Total |  |
| --- | --- | --- |
| 1 |  |  |
| 2 |  |  |