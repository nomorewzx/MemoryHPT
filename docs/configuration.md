# Configuration and local paths

The public configurations are `memoryhpt_history8`, `memoryhpt_target` and `memoryhpt_cached` in `egomimic/hydra_configs/`. They inherit the existing model architecture and expose a consistent environment-variable interface.

Copy `.env.example` to `.env`, edit it, and load it explicitly:

```bash
set -a
source .env
set +a
```

| Variable | Meaning |
| --- | --- |
| `MEMORYHPT_DATA_ROOT` | Episode-level joint/load dual-camera Zarr root |
| `MEMORYHPT_TARGET_DATA_ROOT` | Target-conditioned Zarr overlay |
| `MEMORYHPT_FEATURE_DATA_ROOT` | Precomputed target-conditioned ResNet18 feature dataset |
| `MEMORYHPT_INIT_CHECKPOINT` | Matching History8 Base checkpoint used for initialization |
| `MEMORYHPT_NORM_STATS` | Normalization JSON file or directory exported from the base checkpoint |
| `MEMORYHPT_RUNS_DIR` | Output root; defaults to `./logs` |
| `MEMORYHPT_YOLO_WEIGHTS` | Local detector checkpoint, for online target tracking |
| `MEMORYHPT_SAM2_WEIGHTS` | Local SAM2 checkpoint, for online target tracking |

Only variables required by the selected workflow must be set. Missing required paths do not fall back to a developer's dataset. Environment variables already used by historical configurations remain supported, but their author-specific fallback values have been removed. Use the public configurations above for new runs.

Inherited EgoVerse/Pi configurations also require explicit paths: `EGOVERSE_ZARR_ROOT` for their shared Zarr dataset, `EGOVERSE_PI_LANGUAGE_ZARR_ROOT` for the language dataset, and `PI05_CHECKPOINT_DIR` for Pi0.5 weights. These variables are not required by the three MemoryHPT entry configs.

Paths are resolved from the launch directory. Public entry configurations set `hydra.job.chdir=false`. For example:

```bash
python -m egomimic.trainHydra --config-name memoryhpt_history8 \
  description=history8_run_02 \
  trainer.max_steps=20000 \
  data.train_dataloader_params.so100_singlearm.batch_size=2 \
  trainer.accumulate_grad_batches=16
```

The public configs tie `model.scheduler.T_max` to `trainer.max_steps`. Keep effective batch size in mind when changing the micro-batch and gradient accumulation.

To restore optimizer and trainer state, pass `ckpt_path=/path/to/last.ckpt` with the same model/data settings. To initialize a different run from model weights, use `init_from_checkpoint`; this does not mean the same thing as full resume. `max_steps` is the total target number of optimizer steps.

## Configurations and checkpoints

- History length, modalities, action representation and normalization must match the checkpoint.
- `memoryhpt_history8` is train-only; target and cached variants use the inherited episode-level validation split.
- The Base, Tiny, History16, current-only and counterfactual-ranking configurations are distinct experiments. Their names are not interchangeable aliases.
- The original `egomimic.*` class paths are retained because Hydra configs and checkpoints store them.
- Data, weights, run outputs and `.env` are local artifacts, not Python package contents.
