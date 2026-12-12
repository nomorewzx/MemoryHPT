# MemoryHPT

**Visual history and optional target conditioning for robot imitation learning.**

MemoryHPT extends the HPT policy in EgoVerse/EgoMimic with causal visual memory and an optional target token. It predicts joint-action chunks from dual-camera observations, joint positions and joint loads, and executes them with receding-horizon control.

The implementation keeps the `egomimic` Python package name so existing imports and checkpoints remain compatible. There is one source tree; no archive restoration or patch application is required.

[中文训练与推理指南](MemoryHPT/README.md) · [Installation](docs/installation.md) · [Configuration](docs/configuration.md) · [Inference](docs/inference.md) · [Your own robot](#inference-on-your-own-robot) · [Documentation index](docs/README.md)

## Features

- **Causal visual history:** History8/History16 observations compressed into a fixed number of memory tokens.
- **Optional target conditioning:** a current-frame wrist-camera target description with a learned NULL state when no target is available.
- **Joint-action prediction:** flow-matching action chunks, including query-relative arm-joint targets and absolute gripper commands.
- **Training and inference tools:** asynchronous visual encoding, offline evaluation, and PingTi/SO100 rollout entry points.
- **Custom robot integration:** a hardware-independent inference API, checkpoint schema inspection, and a driver adapter example.
- **Human intervention:** Gamepad takeover and SO101-assisted DAgger recording and replay.

## Installation

Run from the repository root. Python 3.11 is the reference environment; GPU training requires a compatible CUDA/PyTorch installation.

```bash
git clone https://github.com/nomorewzx/MemoryHPT.git
cd MemoryHPT
python3.11 -m venv emimic
source emimic/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Dependencies are defined in `pyproject.toml`. See [installation](docs/installation.md) for Conda, hardware drivers and optional target tracking. Local Zarr training does not require access to the original authors' cloud accounts. Datasets, calibration files and model weights must be provided separately.

## Configure local paths

```bash
cp .env.example .env
# Edit .env to point to your datasets, checkpoints and weights.
set -a
source .env
set +a
```

The program does not load `.env` automatically. Paths may be absolute or relative to the launch directory; run the examples from the repository root. `.env`, data, weights and generated artifacts are ignored by Git.

## Train

Use episode-level joint/load dual-camera Zarr data. See the [data contract](docs/data.md) before preparing a dataset.

```bash
# Inspect the configuration without starting training.
python -m egomimic.trainHydra --config-name memoryhpt_history8 --cfg job

# Train the History8 base policy from scratch.
python -m egomimic.trainHydra --config-name memoryhpt_history8
```

| Configuration | Purpose | Required environment variables |
| --- | --- | --- |
| `memoryhpt_history8` | History8 Base, raw images, query-relative actions | `MEMORYHPT_DATA_ROOT` |
| `memoryhpt_target` | Add optional target conditioning to a Base checkpoint | `MEMORYHPT_TARGET_DATA_ROOT`, `MEMORYHPT_INIT_CHECKPOINT`, `MEMORYHPT_NORM_STATS` |

`memoryhpt_history8` preserves the existing **train-only** experiment setup: it uses all episodes and does not run validation. The target configuration uses an episode validation split. Do not interpret training loss as held-out performance.

Outputs are written under `logs/memoryhpt/<description>/`, or the directory specified by `MEMORYHPT_RUNS_DIR`. Use a new `description` for separate runs. Examples for target overlays, fine-tuning and resume are in the [training guide](MemoryHPT/README.md).

## Inference

### Inference on your own robot

[`MemoryHPTPolicy`](egomimic/inference/policy.py) loads a checkpoint and returns action chunks without importing a robot driver. Camera keys, state shapes, history settings and action dimensions come from the checkpoint. Your adapter maps sensor readings to this schema and converts predicted actions into commands for your robot.

Start with a checkpoint trained or fine-tuned for your robot's sensors, joint order, units and action representation. An adapter alone does not make PingTi weights work on a different robot. For a new training domain, follow the [embodiment registration and training steps](docs/custom_robot_inference.md#start-with-a-matching-checkpoint).

1. **Inspect the input/output contract.** Replace `my_robot` with the registered training domain stored in your checkpoint:

```bash
python -m egomimic.inference --checkpoint ./weights/my-robot.ckpt \
  --embodiment my_robot --describe
```

2. **Check inference offline.** Save a prepared observation as `observation.npz`, using the reported keys and unbatched shapes. Images must be RGB floats in `[0,1]`; states use training units before normalization. Include the required history and boolean validity masks, and omit future action labels:

```bash
python -m egomimic.inference --checkpoint ./weights/my-robot.ckpt \
  --embodiment my_robot --input-npz observation.npz \
  --output-npy ./outputs/actions.npy --device cpu
```

3. **Connect your driver.** Implement `connect`, `observe`, `decode_actions`, `send_action` and `close` using the [robot adapter example](examples/custom_robot_inference.py). The reference loop builds observation history, predicts a chunk and executes a prefix before replanning. Start with `dry_run=True` to read observations and predict without sending commands.

The API applies saved normalization and returns actions in the training representation. Your adapter handles query-relative action decoding, coordinate transforms or IK, command limits and execution timing. The generic path recomputes RGB features for each query; measure its latency on your hardware. Each new robot needs validation with its own checkpoint and driver.

See the [full custom robot guide](docs/custom_robot_inference.md) for Python API usage, causal history construction and action-history requirements.

### Existing PingTi and SO100 integrations

Use a checkpoint, camera arrangement and robot calibration matching the training schema. The PingTi asynchronous entry point is:

```bash
python -m egomimic.robot.pingti_hpt_joint_receding_rollout_async_resnet --help
```

The [inference guide](docs/inference.md) contains complete commands for History8 and optional target tracking. `--dry-run` still connects to hardware and reads observations; it does not send policy actions. Offline dataset evaluation is available separately.

## Repository layout

```text
MemoryHPT/README.md       Chinese training and inference guide
examples/                Local configuration examples
egomimic/               Canonical Python implementation
  algo/                  HPT policy integration and losses
  models/                TemporalMemory, target stem, visual encoders
  inference/             Hardware-independent policy API and causal history
  hydra_configs/         Public entry configurations and experiment variants
  rldb/                  Zarr datasets, history windows and action transforms
  robot/                 Rollout, tracking and intervention
  scripts/               Data preparation, evaluation, export and benchmarks
  trainHydra.py          Training entry point
tests/                  Public configuration and packaging checks
docs/                   Setup, data contract, guides and experiment records
deploy/                 Infrastructure-specific deployment templates
external/               Upstream integrations with their own dependencies
```

Historical experiment reports are indexed separately from installation instructions. Deployment templates contain environment-specific assumptions and must be configured before use.

## Development

```bash
python -m pip install -e '.[dev]'
python -m pytest tests -q
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for focused model tests, documentation conventions and how to add configurations. GPU training and hardware rollout are not part of the lightweight configuration checks.

## License and attribution

This project builds on [EgoVerse](https://github.com/GaTech-RL2/EgoVerse), EgoMimic and HPT. The inherited source is distributed under the [MIT license](LICENSE), with its original copyright notice retained. Third-party components, datasets and model weights retain their own licenses. The [upstream guide](docs/upstream_egoverse.md) documents the broader EgoVerse workflows.
