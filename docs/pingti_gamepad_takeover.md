# PingTi History HPT Gamepad Takeover

This is the first implementation stage of the DAgger-like workflow. It adds
deadman-gated **freeze-and-correct** joint control to the PingTi History HPT
rollout. It does not yet write training Zarr episodes.

## Safety behavior

Gamepad control has a dedicated entry point:

```text
egomimic/robot/pingti_hpt_joint_receding_rollout_gamepad.py
```

The normal `pingti_hpt_joint_receding_rollout.py` does not expose Gamepad
arguments. Both scripts share the tested rollout core rather than copying the
policy and robot loop.

With the default `--gamepad-start-mode hold`, the state machine is:

```text
HOLD --Menu--> POLICY --hold LT--> TAKEOVER --release LT--> HOLD
  ^                                |
  +--------- disconnect/abort -----+
```

- `HOLD` repeatedly commands a fixed joint target.
- Entering or leaving takeover clears the policy action queue and previous
  chunk, so no stale chunk is resumed.
- Releasing LT enters `HOLD`; it does not automatically resume the policy.
- Menu (called Start by XInput/SDL) clears old policy state again and forces a fresh query from the current
  observation.
- The controller is polled again after blocking policy inference and before an
  action is sent.
- A gamepad disconnect, mapping failure, or Abort first commands a safe hold and
  then ends the rollout.

The deadman is not a hardware emergency stop. Keep the physical E-stop ready,
clear the workspace, and begin with low manual velocities.

## Install and inspect the controller

The runtime uses pygame/SDL and the dependency is declared in `pyproject.toml`.
Activate the EgoVerse environment and install the updated project dependencies
before continuing.

The bundled JSON is a conventional SDL XInput mapping. Do not assume it matches
the controller until it has been inspected:

```bash
python -m egomimic.robot.gamepad_calibrate \
  --config egomimic/robot/gamepad_configs/8bitdo_ultimate_2c_xinput.json
```

The display reports raw axes, pressed button indices, and interpreted commands.
Verify all four stick axes, LT, RT, LB/RB, A/B, Menu, and View. Stop with
Ctrl-C.

For a guided mapping on the actual Laptop:

```bash
python -m egomimic.robot.gamepad_calibrate \
  --guided-output logs/pingti_hpt/8bitdo_ultimate_2c_laptop.json
```

Follow the prompts. The tool captures the four stick axes, trigger ranges, and
button indices, saves the JSON, and then enters the live inspector.

The positive stick directions captured by the tool are semantic input
directions only. They do not prove that a positive command moves the physical
robot in the intended direction.

## Default control layout

The final indices come from the calibrated JSON, but the intended controls are:

| Control | Function |
| --- | --- |
| LT | Hold for takeover |
| Left stick X/Y | J1/J2 velocity |
| Right stick Y/X | J3/J4 velocity |
| LB/RB (or independently exposed L4/R4) | J5 negative/positive |
| A/B | Gripper close/open |
| RT | Manual speed scale, from 25% to 100% of the leader-data cap |
| Menu (XInput/SDL: Start) | Resume policy from HOLD with a fresh query |
| View (XInput/SDL: Back/Select) | Hold safely and end rollout |
| Home | Unused |

Stick inputs use a rescaled deadzone and a squared response curve, providing
fine control near the center. A/B and LB/RB only have effect while LT is held.

The full-stick/full-RT defaults are the median absolute command velocities on
active frames in the 404-episode leader-arm dataset:

```text
J1=5.3, J2=15.8, J3=13.2, J4=15.8, J5=10.5 units/s
gripper=5.0 units/s
```

With RT released, only 25% of those caps is available. Partial stick deflection
and the squared response curve reduce it further.

## Test order

1. Run the standalone live inspector above. Do not connect the arm yet.
2. Run the dedicated Gamepad rollout with the calibrated config and without
   `--enable-motors`. Confirm JSONL fields and state transitions.
3. Enable motors with very low manual speeds and verify one joint direction at
   a time. Keep the policy in HOLD during this check.
4. Only after all signs are correct, press Menu to test policy takeover and
   recovery.

Use the dedicated script for the no-motor test and add the calibrated mapping:

```bash
python egomimic/robot/pingti_hpt_joint_receding_rollout_gamepad.py \
  ...the existing checkpoint/robot/camera arguments... \
  --gamepad-config logs/pingti_hpt/8bitdo_ultimate_2c_laptop.json \
  --gamepad-start-mode hold \
  --dry-run
```

For the first motor test, remove `--dry-run`, add `--enable-motors`, retain the
low speeds, and use conservative rollout safety limits. Never pass both
`--dry-run` and `--enable-motors`.

## Current diagnostic output

The current first-stage implementation writes:

- one JSONL file containing a rollout-start record, one record per 30 Hz
  control step, and a rollout-end record;
- optional top-camera and wrist-camera MP4 files when `--record-video` is used.

Every rollout step now records:

- `control_mode` and `intervention_mask`;
- gamepad deadman/resume/abort state;
- shaped joint and gripper velocities;
- raw axes and pressed buttons;
- takeover/resume/disconnect events;
- whether the policy queue was invalidated;
- the policy target, final target, safe target, and actual accepted command.

These fields are sufficient to validate timing, stale-action cancellation, and
manual controllability. They are diagnostic data and are **not yet a directly
trainable EgoVerse dataset**.

The next collection stage will write one EgoVerse Zarr store per episode. The
training-compatible core keys will be:

| Key | Content |
| --- | --- |
| `images.front_1` | Top RGB image, JPEG encoded inside Zarr |
| `images.front_2` | Wrist RGB image, JPEG encoded inside Zarr |
| `obs_joint_pos` | Measured 6D joint position at the query frame |
| `obs_joint_load` | Measured 6D joint load |
| `cmd_joint_pos` | Actual 6D command accepted by the robot |

It will also preserve ignored-by-training diagnostic arrays such as
`policy_cmd_joint_pos`, `human_joint_velocity`, `intervention_mask`,
`control_mode`, queue invalidation, safety clipping, timestamps, and frame
indices. Metadata will use `embodiment=so100_singlearm`, 30 Hz, checkpoint and
Gamepad mapping identifiers, and an episode success/keep decision.
