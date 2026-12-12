# Installation

Install from a checkout of this repository, with Python 3.11 as the reference environment. All commands below run at the repository root. The distribution and import name remain `egomimic` for checkpoint compatibility.

## Virtual environment

```bash
python3.11 -m venv emimic
source emimic/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

## Conda alternative

```bash
conda create -n emimic python=3.11 pip
conda activate emimic
python -m pip install -e .
```

Use the activation mechanism for your own installation; scripts do not activate a developer-specific environment. `requirements.txt` delegates to `pyproject.toml`, and `environment.yaml` uses the same requirements entry point.

The project retains the inherited Torch 2.6.0 / torchvision 0.21.0 pins. Install a build compatible with your operating system and CUDA driver. Hardware experiments may have used different environments; the experiment records are not a dependency lock file or a guarantee of compatibility with every GPU.

## Optional target tracking

Training from target annotations does not require a detector or SAM2. Online target tracking and recorded-video tracker replay require both:

```bash
python -m pip install -e '.[tracking]'
```

Install SAM2 in the same environment using its [upstream installation instructions](https://github.com/facebookresearch/sam2#installation). The code imports the installed `sam2` package; it does not add an external checkout to `sys.path`. SAM2's runtime requirements may differ from the inherited training stack, so use a separate compatible rollout environment when needed.

Set `MEMORYHPT_YOLO_WEIGHTS` and `MEMORYHPT_SAM2_WEIGHTS`, or pass `--target-yolo-model` and `--target-sam2-checkpoint`. Weights are not bundled or automatically downloaded by the MemoryHPT setup process. Use a detector trained for your task and a SAM2 configuration matching the checkpoint.

## Robot dependencies

PingTi/SO100 rollout requires a LeRobot installation exposing the selected robot driver and your robot's calibration. The PingTi interfaces are hardware-specific and are not guaranteed to exist in an arbitrary upstream LeRobot release. Verify the `pingti_lite_follower` / `pingti_follower` modules and calibration in the environment used for rollout; see [inference](inference.md).

SO100 Cartesian rollout additionally needs `SO100_CONVERSION_METADATA` and `SO100_URDF`, or the corresponding CLI flags. The fallback paths are `calibration/ee_pose_conversion.json` and `calibration/so101.urdf`; these files must be supplied by the operator.

RKNN/Rock5B exports require the matching platform toolchain. These optional integrations are separate from the base training installation.

## Check the installation without training

```bash
python -m egomimic.trainHydra --config-name memoryhpt_history8 --cfg job
python -m egomimic.robot.pingti_hpt_joint_receding_rollout_async_resnet --help
```

Printing a config verifies the entry point and imports, not dataset availability or GPU compatibility. The base training path uses local Zarr episodes; AWS/R2/OSS credentials are needed only for explicitly selected cloud workflows.
