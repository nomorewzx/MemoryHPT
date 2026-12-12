# Inference

Activate the project environment and run commands from the repository root. For your own robot, start with the [custom robot inference guide](custom_robot_inference.md): it provides a hardware-independent API, checkpoint schema inspection, an offline NPZ entry point and a robot adapter example.

The hardware commands below use PingTi joint control. Provide a matching checkpoint and the calibration for the actual robot; SO100 Cartesian control has additional calibration and URDF requirements.

## History8 asynchronous rollout

```bash
export MEMORYHPT_CHECKPOINT=./weights/history8-base.ckpt
export MEMORYHPT_ROBOT_PORT=/dev/ttyUSB0
export MEMORYHPT_ROBOT_ID=my_calibrated_pingti
export MEMORYHPT_TOP_CAMERA=0
export MEMORYHPT_WRIST_CAMERA=2

python -m egomimic.robot.pingti_hpt_joint_receding_rollout_async_resnet \
  --checkpoint "$MEMORYHPT_CHECKPOINT" \
  --port "$MEMORYHPT_ROBOT_PORT" \
  --robot-type pingti_lite_follower \
  --robot-id "$MEMORYHPT_ROBOT_ID" \
  --top-camera "$MEMORYHPT_TOP_CAMERA" --top-camera-key front \
  --wrist-camera "$MEMORYHPT_WRIST_CAMERA" --wrist-camera-key wrist \
  --camera-width 640 --camera-height 480 --camera-fps 30 \
  --action-representation joint_query_delta \
  --no-use-history-actions \
  --frequency 30 --query-frequency 25 --resampled-action-len 30 \
  --async-resnet-queue-size 8 --async-resnet-query-timeout-s 2.0 \
  --precision bf16 --max-steps 300 \
  --dry-run
```

Replace the robot ID and device identifiers with your setup. Match camera rotation and image preprocessing to the demonstrations. Inspect `--help` for rotation, motion limits and logging options.

`--dry-run` connects to the robot and cameras and computes actions, but does not send policy commands. To execute actions, replace it with `--enable-motors`. This command is not an offline benchmark.

The policy reads the history horizon and normalization from the checkpoint. It encodes new images incrementally, reuses the visual history on each query, predicts a 100-step chunk and resamples it for execution. The example replans after 25 of 30 resampled steps. Do not confuse the trunk's learned action-token count with the output action horizon.

## Optional target-conditioned rollout

Use a target-conditioned checkpoint and replace the module name in the command above with:

```text
egomimic.robot.pingti_hpt_target_conditioned_receding_rollout_async_resnet
```

Without a target producer, the checkpoint uses its learned NULL target token. For online tracking, first install the [optional dependencies](installation.md#optional-target-tracking), then append the following options to the rollout command:

```text
--online-target-tracker
--target-yolo-model ./weights/task-detector.pt
--target-sam2-checkpoint ./weights/sam2.1_hiera_tiny.pt
--target-sam2-config configs/sam2.1/sam2.1_hiera_t.yaml
--target-detector-device cuda:0
--target-tracker-device cuda:0
```

Alternatively, set `MEMORYHPT_YOLO_WEIGHTS` and `MEMORYHPT_SAM2_WEIGHTS` before passing `--online-target-tracker`. The runner validates that the supplied weight files exist. A detector gets candidate instances, SAM2 maintains identity, and optical flow projects a recent measurement to the query frame. Stale or invalid conditions return to NULL.

`--target-snapshot /path/to/snapshot.json` can consume an independent target producer. It is not necessary to run a detector for target-off evaluation.

## Offline evaluation

This path reads labeled Zarr data and does not connect to a robot:

```bash
python -m egomimic.scripts.evaluate_optional_target_condition \
  --target-checkpoint ./weights/target-history8.ckpt \
  --base-checkpoint ./weights/history8-base.ckpt \
  --zarr-root "$MEMORYHPT_TARGET_DATA_ROOT" \
  --output-json ./outputs/target-evaluation.json \
  --max-valid 32 --max-invalid 32 --device cuda:0
```

The evaluation compares correct, NULL and wrong target conditions on observations. It measures prediction behavior, not physical task success.

## Other entry points

| Workflow | Entry point / guide |
| --- | --- |
| Custom robot / hardware-independent inference | `egomimic.inference` · [Integration guide](custom_robot_inference.md) |
| Synchronous PingTi rollout | `egomimic.robot.pingti_hpt_joint_receding_rollout` |
| SO100 rollout | `egomimic.robot.so100_hpt_receding_rollout` |
| Gamepad intervention | [Gamepad guide](pingti_gamepad_takeover.md) |
| SO101 DAgger | [DAgger guide](pingti_so101_dagger.md) |
| Recorded-video tracker replay | `egomimic.scripts.replay_online_apricot_target_tracker` |
| Rock5B deployment | [Deployment templates](../deploy/README.md) |
