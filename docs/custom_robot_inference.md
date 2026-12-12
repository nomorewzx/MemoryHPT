# Inference on your own robot

MemoryHPT provides a hardware-independent Python API in `egomimic.inference`.
It loads a trained HPT checkpoint, checks its input schema, applies the saved
normalization and returns an action chunk. Robot drivers, coordinate conversion
and action execution live outside this API. PingTi and SO100 have separate,
existing rollout integrations.

## Start with a matching checkpoint

An inference adapter does not make a PingTi policy transfer to another robot.
The checkpoint must have been trained for the input sensors, camera views,
joint order, units, action representation and control rates you will use.
Different joint counts, missing load sensors or different action meanings
require corresponding data/model configurations and training or fine-tuning.
Do not pad missing sensors with zeros merely to satisfy an input shape.

The API selects an **existing training domain** from the checkpoint using
`embodiment`. It does not rename a learned action head. For a new embodiment:

1. Add a stable ID to [`EMBODIMENT`](../egomimic/rldb/embodiment/embodiment.py)
   without changing existing IDs. Keep that registration available when loading
   its checkpoints.
2. Define the dataset key mappings and transforms for your robot, using
   [`So100SingleArm`](../egomimic/rldb/embodiment/so100.py) as a structural example.
   Match the episode metadata and resolver to that registration.
3. Configure the data schematic, camera encoders, state stems and action head
   for the new training domain. Match state sizes, action dimensions, history
   stride and action horizon to your demonstrations. The public `memoryhpt_*`
   training aliases describe the SO100/PingTi experiment schema; changing just
   a device port does not adapt those configurations.
4. Train or fine-tune, then deploy the resulting checkpoint with the same schema
   and normalization. See the [data contract](data.md) and
   [training guide](../MemoryHPT/README.md).

## Inspect the model contract

These commands require the project environment and a checkpoint, but no robot
SDK, camera connection, calibration or motor connection:

```bash
python -m egomimic.inference \
  --checkpoint ./weights/my-robot.ckpt \
  --embodiment my_robot \
  --describe
```

Replace `my_robot` with the registered domain used during training. The output
lists raw input keys and **unbatched** shapes, RGB camera keys, validity masks,
temporal observation keys, history horizon/stride and the output action shape.
There is no hardcoded camera count, six-joint assumption or SO100 domain in this
API. It currently supports one primary action head per domain; checkpoints
requiring shared or auxiliary action heads need a separate integration.

## Prepare observations

The API accepts the observation representation **after dataset transforms and
before model normalization**. It does not convert a raw recording, perform
forward kinematics or infer unit conventions. Use exactly the keys shown by
`--describe`.

| Input | Adapter responsibility |
| --- | --- |
| Cameras | Match training orientation, resolution and color order; provide float RGB in `[0,1]`, with shape `[3,H,W]` or `[history,3,H,W]` |
| State | Provide unnormalized values in training units and joint order; shape `[D]` or `[history,D]` as specified |
| Observation validity | Boolean mask; left padding is false, real observations are true, and the latest observation is valid |
| Action history, if trained | Supply the commands actually executed before each observation, with the training transform and a separate validity mask |
| Optional target condition | Supply the trained target vector, including a zero NULL vector when appropriate; this API does not run a detector |

Do not apply ImageNet normalization or state normalization in the adapter; the
checkpoint's evaluation transforms and saved statistics handle those steps.
`rgb_image()` converts an HWC RGB uint8 image into CHW float32. Convert an
OpenCV BGR image to RGB before calling it.

For camera/state-only history, use `ObservationHistory`:

```python
from egomimic.inference import MemoryHPTPolicy, ObservationHistory, rgb_image

policy = MemoryHPTPolicy.from_checkpoint(
    "./weights/my-robot.ckpt", embodiment="my_robot", device="cuda:0",
    precision="bf16",
)
print(policy.describe())
history = ObservationHistory(
    policy.history_horizon, policy.temporal_keys, stride=policy.history_stride,
)

# Call at every observation tick, including ticks between policy queries.
# These example keys must be replaced with your checkpoint's raw keys.
history.append({
    "observations.images.front_img_1": rgb_image(front_rgb),
    "observations.state.joint_pos": joint_positions,
})
sample = history.sample()
if not policy.mask_keys:  # current-only checkpoint
    sample.pop("history_pad_mask")
actions = policy.predict(sample)  # [action_horizon, action_dim], original units
```

The buffer samples causally with the checkpoint's stride, repeats the earliest
available frame for left padding, and generates `history_pad_mask`. Rename that
mask if your data schematic uses another raw key. Call `history.reset()` at
episode boundaries. The helper builds observation history only; callers using
executed-action history must construct its fields and masks separately.

`MemoryHPTPolicy` itself is stateless: it receives a complete sample for each
query. It runs the RGB encoders over that sample, so this general path may be
slower than the existing PingTi/SO100 asynchronous online encoders.

## Check inference without hardware

Save a prepared sample, excluding future ground-truth actions:

```python
import numpy as np

np.savez("observation.npz", **sample)
```

```bash
python -m egomimic.inference \
  --checkpoint ./weights/my-robot.ckpt \
  --embodiment my_robot \
  --input-npz observation.npz \
  --output-npy ./outputs/actions.npy \
  --device cpu
```

The API supplies the action-shape placeholder required by HPT internally.
It rejects missing/extra keys, incorrect shapes, invalid image ranges and
non-finite predictions. The returned values are unnormalized model actions;
query-relative actions remain relative until your adapter decodes them.

## Connect your driver

[`examples/custom_robot_inference.py`](../examples/custom_robot_inference.py)
defines a `RobotAdapter` protocol and a synchronous reference control loop.
Implement these methods using your robot SDK:

| Method | Contract |
| --- | --- |
| `connect()` | Connect sensors and the controller |
| `observe()` | Read one aligned observation tick, mapped to the model's raw keys |
| `decode_actions(actions, query_observation)` | Convert the chunk to driver commands, using the observation at the prediction query as the anchor |
| `send_action(command)` | Apply coordinate/unit conversion if needed, current-state checks and your robot's command limits, then send |
| `close()` | Stop execution and release resources according to the robot's shutdown policy |

From your integration script, run from the repository root:

```python
from examples.custom_robot_inference import run

# robot is your implementation of RobotAdapter; policy is loaded above.
run(policy, robot, control_hz=30, execute_steps=10, max_steps=300, dry_run=True)
```

The example observes every control tick and executes a prefix before replanning.
It supports camera/state history and assumes the training observation and action
rates match the loop rate. Adapt timing and resampling explicitly when they
differ. It is a synchronous reference loop, not a real-time controller; measure
inference latency on your hardware. `dry_run=True` connects and predicts without
calling `send_action`. Set it to `False` when your integration is ready to execute.

For query-relative joint actions, add each predicted delta to the **same
query-time joint position** for the whole chunk; do not accumulate deltas or
re-anchor them on every execution tick. Which dimensions are relative and
whether the gripper is absolute are determined by your training transform.
Cartesian policies additionally need the matching coordinate transform and IK.

This interface is covered by CPU tests with synthetic HPT checkpoints across
multiple action dimensions and camera counts. A new robot still needs validation
with its own trained checkpoint, driver and physical hardware.
