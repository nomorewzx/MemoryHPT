# History16 precomputed ResNet18 feature pipeline

This is an independent training path for the History16 camera-only ablation. It
does not modify the source Zarr episodes and does not change the existing
raw-image training configurations.

## Design

For every frame and camera, the preprocessing command runs a frozen ImageNet
ResNet18 through `layer4`, flattens the spatial grid, and stores the result as
`[1, S, 512]` in a new episode-level Zarr dataset. With the current 480x640
images, the layer4 grid is 15x20, so `S=300`.

Training reads 16 cached feature frames for each camera. Only the 512-to-256
projection, HPT modality stems, TemporalMemory, trunk, and action head are
trained. JPEG decode, image augmentation, and all ResNet computation are
removed from the repeated training loop.

The checkpoint uses a hybrid encoder:

- cached `[B,T,N,1,S,512]` input during training: run only the trainable
  512-to-256 projection;
- raw `[B,T,N,3,H,W]` input during rollout: normalize RGB and run the frozen
  ResNet18 before the same trained projection.

As a result, the existing synchronous and asynchronous rollout scripts can load
the checkpoint without conversion.

## Important experiment boundary

The cached pipeline cannot apply a new random ColorJitter to the image on every
training sample. Features are computed once with ImageNet normalization and no
ColorJitter. Therefore:

- frozen raw-image versus trainable raw-image tests whether ResNet fine-tuning
  contributes;
- cached-feature versus frozen raw-image tests the engineering speed/accuracy
  trade-off, but image augmentation is also different unless the raw-image
  baseline disables ColorJitter;
- a result from cached features should not be described as a pure
  freeze/unfreeze ablation without that matched no-ColorJitter baseline.

## 1. Precompute the feature dataset

Do not run this GPU preprocessing command concurrently with latency-sensitive
training on the same GPU. The operation is resumable at episode granularity and
never overwrites the source root.

```bash
cd /home/zxwang/repos/fork_egoverse/EgoVerse
source /home/zxwang/miniconda3/etc/profile.d/conda.sh
conda activate lerobot_py312

python egomimic/scripts/precompute_resnet18_features_zarr.py \
  --input-root /home/zxwang/egoverse-zarr/so100-pick-apricot-swing-joint-load-dual-camera \
  --output-root /home/zxwang/egoverse-zarr/so100-pick-apricot-swing-joint-load-dual-camera-resnet18-features \
  --device cuda \
  --batch-size 32 \
  --decode-workers 8 \
  --chunk-frames 16 \
  --storage-dtype float16 \
  --compute-dtype bfloat16
```

Completed episodes are skipped when the command is run again. A mismatching
existing cache fails closed. `--overwrite` should only be used after checking
the output root carefully.

The output manifest is:

```text
<output-root>/_precomputed_resnet18_manifest.json
```

Uncompressed feature payload for the current 62,852-frame, dual-camera dataset
is approximately 36 GiB. Actual Zarr size depends on activation sparsity and
compression.

## 2. Train History16 from cached features

The default micro-batch is 4 with accumulation 6, preserving effective batch
size 24. If GPU memory allows, `batch_size=8` and
`accumulate_grad_batches=3` are directly comparable and should be benchmarked.

```bash
cd /home/zxwang/repos/fork_egoverse/EgoVerse
source /home/zxwang/miniconda3/etc/profile.d/conda.sh
conda activate lerobot_py312

export MEMORYHPT_RESNET18_FEATURE_ZARR_ROOT=/home/zxwang/egoverse-zarr/so100-pick-apricot-swing-joint-load-dual-camera-resnet18-features

python egomimic/trainHydra.py \
  --config-name=train_zarr_pingti_right_arm_joint_load_dual_camera_history16_camera_only_precomputed_resnet18_scratch20k
```

To try effective batch 24 with a larger micro-batch:

```bash
python egomimic/trainHydra.py \
  --config-name=train_zarr_pingti_right_arm_joint_load_dual_camera_history16_camera_only_precomputed_resnet18_scratch20k \
  data.train_dataloader_params.so100_singlearm.batch_size=8 \
  trainer.accumulate_grad_batches=3
```

## 3. Rollout

Use the generated checkpoint with the existing History16 rollout command. The
rollout supplies live RGB images, so the hybrid encoder automatically selects
its frozen ResNet path. No feature Zarr root is required during rollout.

## Files

- `egomimic/scripts/precompute_resnet18_features_zarr.py`: resumable episode
  conversion;
- `egomimic/models/precomputed_visual_features.py`: cached/raw hybrid encoder;
- `egomimic/hydra_configs/data/pingti_right_arm_joint_load_dual_camera_history16_camera_only_precomputed_resnet18_train_only.yaml`:
  feature dataset root;
- `egomimic/hydra_configs/model/hpt_bc_so100_singlearm_joint_load_dual_camera_history16_camera_only_precomputed_resnet18_base.yaml`:
  model input path;
- `egomimic/hydra_configs/train_zarr_pingti_right_arm_joint_load_dual_camera_history16_camera_only_precomputed_resnet18_scratch20k.yaml`:
  20k training experiment.
