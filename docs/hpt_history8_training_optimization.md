# History8 training with raw images

History8 encodes two cameras over eight history frames per sample. Training
reads the raw images and runs the visual backbone during each forward pass.
Use the public `memoryhpt_history8` and `memoryhpt_target` configurations as
starting points; see the [training guide](../MemoryHPT/README.md).

## Batch size and data loading

Tune the micro-batch to the available GPU memory, and adjust gradient
accumulation deliberately. The effective batch size is the micro-batch size
multiplied by gradient accumulation and the number of devices.

For example, this keeps the target configuration's single-GPU effective batch
size of four while increasing its micro-batch from one to four:

```bash
python -m egomimic.trainHydra \
  --config-name memoryhpt_target \
  data.train_dataloader_params.so100_singlearm.batch_size=4 \
  trainer.accumulate_grad_batches=1
```

Set the dataset, initialization checkpoint and normalization paths as described
in the [configuration guide](configuration.md) before launching training.

Pinned memory, persistent workers and prefetching can reduce data-loading
stalls. Persistent workers and `prefetch_factor` require `num_workers > 0`.
Size the worker count and prefetch depth to the host's CPU and memory capacity.
The HPT batch transfer uses `non_blocking=True` for device copies.

## Raw-image performance experiment

The historical `train_zarr_pingti_target_condition_history8_parallel`
configuration reads raw JPEG images. It enables frozen-backbone `no_grad`,
`channels_last`, cuDNN autotuning for fixed image shapes, a micro-batch of four,
and persistent pinned DataLoader workers.

That configuration freezes the visual backbone, which changes the training
recipe relative to a trainable encoder. Evaluate its closed-loop behavior
before adopting it; training throughput alone does not establish policy quality.

Measure data-loading time, GPU memory and complete training-step time on the
actual training GPU. The two camera encoders process all history frames in a
batch per camera. Separate CUDA streams are not enabled by default; both
encoders use the same GPU convolution resources.

## Inference

The asynchronous rollout path encodes each newly observed frame and reuses its
features within the live history window. This online cache remains part of
MemoryHPT inference; see [temporal visual memory](hpt_temporal_history.md).
