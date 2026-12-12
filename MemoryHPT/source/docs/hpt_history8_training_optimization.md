# History-8 HPT Base training optimization

## Finding

The target-conditioned training path repeatedly runs two frozen ResNet18
backbones over eight history frames for every sample. Freezing parameters
removes backbone gradients, but it does not remove the backbone forward. The
original target-conditioned config also uses `batch_size=1` and
`accumulate_grad_batches=4`, which leaves the HPT trunk with very small GPU
matmuls.

The recommended path is the explicit
`train_zarr_pingti_target_condition_history8_cached_resnet18` config:

1. Precompute layer4 spatial ResNet18 features once.
2. Keep the trainable `512 -> 256` projection and HPT architecture unchanged.
3. Use `batch_size=4`, `accumulate_grad_batches=1` to preserve the original
   effective batch size while giving the trunk a real micro-batch.
4. Use pinned memory, persistent workers, and prefetching.

The cache writer copies all non-camera arrays, including `target_condition`,
so target-conditioned annotations are preserved. The dataset loader keeps the
cache's explicit float16 dtype instead of silently expanding it to float32.

## Build a target-conditioned cache

Run this on a GPU node when possible. `--input-root` must be the final
target-conditioned Zarr root (after target overlays/splits have been built).

```bash
source /home/zxwang/miniconda3/etc/profile.d/conda.sh
conda activate lerobot_py312
export PYTHONPATH=/home/zxwang/repos/fork_egoverse/EgoVerse

python -m egomimic.scripts.precompute_resnet18_features_zarr \
  --input-root /path/to/pingti-target-condition-zarr \
  --output-root /path/to/pingti-target-condition-resnet18-features \
  --device cuda \
  --batch-size 64 \
  --decode-workers 16 \
  --storage-dtype float16 \
  --compute-dtype bfloat16
```

Then point the optimized training config at the result:

```bash
export PINGTI_TARGET_CONDITION_RESNET18_FEATURE_ZARR_ROOT=/path/to/pingti-target-condition-resnet18-features
python -m egomimic.trainHydra --config-name train_zarr_pingti_target_condition_history8_cached_resnet18
```

The initialization checkpoint can still be supplied with
`HPT_HISTORY8_BASE_INIT_CKPT`, as in the raw-image target-conditioned runs.

## Benchmark

```bash
python -m egomimic.scripts.benchmark_hpt_visual_path \
  --device cuda --batch-size 4 --history 8 --views 2
```

The benchmark synchronizes CUDA around each measured step and reports raw
RGB versus cached-feature forward-plus-projection-backward time. Run it on the
same node and with the same batch size used for training.

## Other options considered

| Option | Expected value | Recommendation |
|---|---|---|
| Offline ResNet feature cache | Removes repeated decode + ResNet forward | Use; largest safe win |
| Larger micro-batch | Better GEMM/attention utilization | Use after cache, keeping effective batch intentional |
| pinned/persistent/prefetched DataLoader | Hides host I/O and copies | Use with `num_workers` sized to the node |
| AMP/bfloat16 | Reduces memory and tensor-core cost | Keep enabled; already present in the config |
| `torch.compile` | May help the HPT trunk on a stable PyTorch/GPU pair | Benchmark separately; not enabled by default |
| Spatially pooling 300 ResNet tokens to 49 | Reduces HPT token/attention cost | Potentially useful, but changes representation and needs an accuracy ablation |
| Replacing ResNet18 | Can be faster | Not a drop-in optimization; requires retraining/accuracy validation |

## Raw-image parallel configuration

If offline feature storage is not acceptable, use
`train_zarr_pingti_target_condition_history8_parallel`. It keeps raw JPEG
images but enables the safe runtime optimizations: frozen-backbone `no_grad`,
`channels_last`, cuDNN autotuning for the fixed 480×640 shape, batch size 4,
and persistent pinned DataLoader workers. The HPT batch transfer also requests
`non_blocking=True` so pinned host copies can overlap with GPU work.

Benchmark both variants on the target GPU:

```bash
python -m egomimic.scripts.benchmark_hpt_visual_path \
  --device cuda --batch-size 4 --history 8 --views 2 --channels-last
```

The two camera encoders are currently separate modules. They already process
all H8 frames in a single tensor batch per camera. Launching them on separate
CUDA streams is not enabled by default because both streams compete for the
same convolution resources; it is only worthwhile if a profiler shows one
camera encoder waiting on a CPU-side operation rather than saturating the GPU.
