# PingTi History HPT + SO101 DAgger

This entry point keeps the normal and Gamepad rollouts unchanged:

```text
normal:   egomimic/robot/pingti_hpt_joint_receding_rollout.py
gamepad:  egomimic/robot/pingti_hpt_joint_receding_rollout_gamepad.py
SO101:    egomimic/robot/pingti_hpt_joint_receding_rollout_so101_dagger.py
```

The SO101 follower is used as a temporary six-joint leader. A keyboard in the
launching terminal selects takeover, hold, policy, and abort. No Gamepad is
opened by this entry point.

## Control state machine

```text
                  T / Space          within tolerance            Enter
HOLD --P--> POLICY ----------> ALIGNING -------------> READY ------------> TAKEOVER
 ^                                |                       |                      |
 +---------------- H / error -----+---------- H ----------+--------- H ----------+
```

- `HOLD`: PingTi holds its measured pose. SO101 holds its measured pose with
  torque enabled.
- `POLICY`: HPT controls PingTi. SO101 remains powered and stationary.
- `ALIGNING`: PingTi freezes immediately. SO101 moves at limited velocity to
  PingTi's frozen normalized joint pose. Do not pull the SO101 during this
  phase.
- `READY`: all six joints have remained within tolerance for five frames.
  Both arms remain frozen and SO101 torque remains enabled while the operator
  checks the pose.
- `TAKEOVER`: only after an `Enter` confirmation, SO101 torque is
  disabled and PingTi follows anchored SO101 joint deltas.

Manual control is not a residual. While in `TAKEOVER`, the policy action queue
is cleared and the policy does not command the arm. The mapping is:

```text
PingTi target = PingTi takeover anchor
              + scale * (SO101 current - SO101 takeover anchor)
```

Anchoring makes the first manual target exactly equal to the current PingTi
pose even if the two calibrations have a small fixed offset. Wrist-roll deltas
are wrap-aware.

## Keyboard controls

| Control | Function |
| --- | --- |
| First `T` or `Space` | Freeze policy and begin SO101 alignment |
| `Enter` in `READY` | Release SO101 torque and enter takeover |
| `H` | Cancel alignment/READY/takeover and HOLD both arms |
| `P` | Resume policy from HOLD with a fresh policy query |
| `Q` | HOLD safely and finish the rollout |

The terminal must have focus. Alignment never releases torque automatically:
after the `so101_alignment_ready` log appears, a new `Enter` key event is
required. Ordinary terminals do not provide reliable key release events, so
takeover is intentionally latched rather than implemented as a fake
press-and-hold deadman. `H` is the explicit software hold key; keep the
physical E-stop reachable.

`Q` is the preferred way to finish because it closes and atomically
finalizes the Zarr episode. `Ctrl-C` remains an emergency software fallback;
an interrupted Zarr is intentionally left with an `.inprogress-*` suffix
instead of being presented as a complete episode.

## Known hardware configuration

The SO101 probe identified:

```text
port: /dev/ttyACM0
calibration:
  /home/zxwang/.cache/huggingface/lerobot/calibration/robots/so_follower/my_awesome_follower_arm.json
joint representation: normalized ranges, not degrees
```

The DAgger script never calibrates the SO101 and never writes persistent motor
configuration. It checks that the selected calibration matches the motors and
that all motors are already in position mode. Before enabling torque it writes
the measured current pose as the goal, preventing a stale-goal jump.

The default automatic alignment speed is the same active-frame median used by
the leader demonstrations:

```text
J1=5.3 J2=15.8 J3=13.2 J4=15.8 J5=10.5 gripper=5.0 units/s
```

The default alignment tolerances are:

```text
J1=2.5 J2=2.5 J3=3.5 J4=3.0 J5=4.0 gripper=4.0
```

J3 uses `3.5` because the powered alignment test showed a repeatable
approximately `3.0` normalized-unit steady-state error under load. The
takeover anchors are captured only after confirmation, so this fixed pose
offset does not create a PingTi target jump.

## Test commands

Activate the environment and run from the EgoVerse repository root:

```bash
conda activate lerobot_py312
cd /home/zxwang/repos/fork_egoverse/EgoVerse
```

First run a no-motor state-machine test. SO101 stays limp in this mode, so
automatic alignment commands are logged but not sent:

```bash
python egomimic/robot/pingti_hpt_joint_receding_rollout_so101_dagger.py \
  --checkpoint /home/zxwang/repos/fork_egoverse/EgoVerse/logs/pingti_hpt/hpt_fm_pingti_multi_apricot_dual_camera_base_history8_camera_only_relative_joint_scratch_equal_swing_epochs_mb16x2_ckpt6k/checkpoints/step_42000.ckpt \
  --action-representation joint_query_delta \
  --port /dev/ttyUSB0 \
  --robot-id bimanual_pingti_follower_right \
  --top-camera 0 \
  --wrist-camera 2 \
  --frequency 30 \
  --query-frequency 25 \
  --resampled-action-len 30 \
  --no-use-history-actions \
  --so101-port /dev/ttyACM0 \
  --so101-calibration-file /home/zxwang/.cache/huggingface/lerobot/calibration/robots/so_follower/my_awesome_follower_arm.json \
  --so101-start-mode hold \
  --max-steps 600 \
  --no-record-dagger-zarr \
  --dry-run
```

For the first powered test, keep the policy in HOLD and test only one
alignment cycle. Use the same command, replace the final options with:

```bash
  --max-steps 600 \
  --so101-align-only \
  --no-record-dagger-zarr \
  --enable-motors
```

Do not hold the SO101 when pressing `T`. Watch for:

```text
control_event=['so101_alignment_start'] mode=aligning
control_event=['so101_alignment_complete_hold'] mode=hold
```

This test never disables SO101 torque. After its final pose is verified, remove
`--so101-align-only`. In normal mode the first `T`/`Space` stops in `READY`:

```text
control_event=['so101_alignment_ready'] mode=ready
SO101 aligned; torque remains ON. Press Enter ...
```

Visually verify that it is safe to support/move the SO101, then press `Enter`.
Only move it by hand after:

```text
control_event=['takeover_start'] mode=takeover
```

For a real collection rollout, omit `--so101-align-only` and
`--no-record-dagger-zarr`, keep `--enable-motors`, and optionally add
`--record-video`. Zarr episodes default to:

```text
logs/pingti_hpt/dagger_episodes/pingti_so101_dagger_<timestamp>.zarr
```

## Recorded data

Every control frame is recorded so temporal-history models can reconstruct the
visited trajectory. Core EgoVerse keys are:

| Key | Meaning |
| --- | --- |
| `images.front_1` | Top-camera RGB JPEG |
| `images.front_2` | Wrist-camera RGB JPEG |
| `obs_joint_pos` | Measured PingTi six-joint state |
| `obs_joint_load` | Measured PingTi six-joint load |
| `cmd_joint_pos` | Command actually accepted by PingTi |

The episode also records:

- `intervention_mask` / `expert_action_available`;
- `control_mode_id` (`policy=0`, `aligning=1`, `takeover=2`, `hold=3`,
  `ready=4`);
- `policy_cmd_joint_pos` and `human_cmd_joint_pos` (unavailable values are
  NaN);
- SO101 position and anchored human delta;
- queue invalidation, frame index, and timestamp.

Only `TAKEOVER` frames are expert labels. Policy, alignment, and hold frames
are useful causal context but must not be sampled as expert action targets.
Do not merge the complete episode into ordinary behavior-cloning training
without an intervention-aware sampler or a correction-segment export step.

## Export intervention-only training episodes

Use the batch extractor when the existing training loader must remain
unchanged:

```bash
conda activate lerobot_py312
cd /home/zxwang/repos/fork_egoverse/EgoVerse

python egomimic/robot/extract_so101_dagger_training_zarr.py \
  --input-root logs/pingti_hpt/dagger_episodes \
  --output-root logs/pingti_hpt/dagger_training_episodes \
  --skip-existing
```

The input root is searched recursively, so the same command handles any number
of collected rollout episodes. Every contiguous intervention becomes one
output named:

```text
<source-name>_intervention_<index>.zarr
```

Each output begins at the first `TAKEOVER` frame and ends immediately after the
last one. Every frame therefore has a human expert action and the result can be
loaded by the ordinary EgoVerse `So100SingleArm` pipeline without a custom
mask, sampler, or loss. JPEG bytes are copied without recompression. Local
`frame_index` and `timestamp_s` are rebased; `source_frame_index`,
`source_timestamp_s`, and source ranges in metadata preserve provenance. A
timestamped JSON manifest records all outputs.

The one second before intervention is intentionally not included in this
intervention-only export. The unchanged training loader treats every episode
frame as both an observation anchor and an action-label anchor, so keeping
context-only frames in the same standard episode would incorrectly train on
non-expert commands. At the beginning of an extracted episode, H8 history uses
the loader's existing `repeat_first` padding. Near the end, future action
chunks use its existing final-command padding.

Use one or more exact inputs instead of a root when needed:

```bash
python egomimic/robot/extract_so101_dagger_training_zarr.py \
  --input-zarr /path/to/rollout_a.zarr \
  --input-zarr /path/to/rollout_b.zarr \
  --output-root /path/to/training_episodes
```

## Validate and replay a recorded episode

The dedicated replay entry point is:

```text
egomimic/robot/pingti_replay_so101_dagger.py
```

It defaults to offline operation: it does not open either robot, validates the
complete Zarr schema and intervention semantics, and renders an annotated
dual-camera MP4 for one intervention segment plus one second of context on
each side:

```bash
python egomimic/robot/pingti_replay_so101_dagger.py \
  --zarr-episode logs/pingti_hpt/dagger_episodes/pingti_so101_dagger_<timestamp>.zarr \
  --scope intervention \
  --intervention-index 0
```

Use `--scope full` to render the whole rollout, or `--no-video` for validation
and summary only. The validator checks array lengths/shapes, finite robot
states and executed commands, strictly increasing timestamps, contiguous frame
indices, image decoding, mode IDs, intervention/expert-mask equality, and
policy/human label availability. It refuses `.inprogress-*` episodes.

To connect PingTi and compare live observations with the recorded commands
without sending any targets:

```bash
python egomimic/robot/pingti_replay_so101_dagger.py \
  --zarr-episode /absolute/path/to/episode.zarr \
  --scope intervention \
  --intervention-index 0 \
  --hardware \
  --no-video
```

Physical replay is separately gated:

```bash
python egomimic/robot/pingti_replay_so101_dagger.py \
  --zarr-episode /absolute/path/to/episode.zarr \
  --scope intervention \
  --intervention-index 0 \
  --hardware \
  --enable-motors \
  --move-to-start-s 10 \
  --no-video
```

The replay hardware defaults match the PingTi Lite follower:
`--robot-type pingti_lite_follower` and
`--robot-id bimanual_pingti_follower_right`. The robot ID intentionally keeps
the historical `pingti_follower` spelling because that is the filename stem of
this physical arm's existing calibration.

The script then requires the exact text `REPLAY` before connecting, moves to
the recorded segment start over ten seconds, and requires a fresh `Enter`
before replay begins. `H` or `Q` installs a measured-pose hold and stops. The
default hardware command source is the recorded `cmd_joint_pos`; SO101 is not
connected during replay. Recorded timestamps are used by default so policy
inference gaps and manual-control cadence are preserved; `--timing fixed` is
available for a fixed `--replay-frequency`. Remove branches and task objects
unless the scene is intentionally reconstructed, and keep the physical E-stop
reachable.
