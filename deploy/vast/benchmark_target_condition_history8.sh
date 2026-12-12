#!/usr/bin/env bash

set -euo pipefail

label=${1:-control}
microbatch=${2:-4}
steps=${3:-20}
accumulate=${4:-1}
case "$label" in
    control) config=train_zarr_pingti_target_condition_history8_base_full_control ;;
    ranking) config=train_zarr_pingti_target_condition_history8_base_full_ranking ;;
    *) echo "label must be control or ranking" >&2; exit 2 ;;
esac

repo=/workspace/EgoVerse
python=/workspace/venvs/lerobot_py312/bin/python
data=/workspace/datasets/pingti-multi-apricot/target-conditioned
output="/workspace/benchmarks/target_condition_${label}_mb${microbatch}_acc${accumulate}_${steps}step"
export HPT_HISTORY8_BASE_INIT_CKPT=/workspace/inputs/checkpoints/history8_base_step_42000.ckpt
export HPT_TARGET_NORM_STATS=/workspace/inputs/norm
export PINGTI_TARGET_CONDITION_TRAIN_ZARR_ROOT="$data/train"
export PINGTI_TARGET_CONDITION_VALID_ZARR_ROOT="$data/valid_id"
export WANDB_MODE=disabled
export MPLCONFIGDIR=/workspace/.cache/matplotlib
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$output" "$MPLCONFIGDIR"

cd "$repo"
time "$python" egomimic/trainHydra.py \
    --config-name "$config" \
    "hydra.run.dir=$output" \
    "description=benchmark_${label}_mb${microbatch}_acc${accumulate}" \
    "trainer.max_steps=$steps" \
    "trainer.accumulate_grad_batches=$accumulate" \
    "trainer.limit_val_batches=0" \
    "trainer.val_check_interval=10000" \
    "trainer.log_every_n_steps=1" \
    "data.train_dataloader_params.so100_singlearm.batch_size=$microbatch" \
    "data.valid_dataloader_params.so100_singlearm.batch_size=$microbatch" \
    "callbacks={}"
