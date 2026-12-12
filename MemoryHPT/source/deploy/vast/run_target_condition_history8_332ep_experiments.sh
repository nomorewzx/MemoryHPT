#!/usr/bin/env bash

# Run the matched 42k control and ranking experiments serially on one GPU.

set -euo pipefail

repo_dir=${TARGET_EXPERIMENT_REPO:-/workspace/EgoVerse}
python_bin=${MEMORYHPT_PYTHON:-/workspace/venvs/lerobot_py312/bin/python}
run_root=${TARGET_EXPERIMENT_RUN_ROOT:-/workspace/runs/target_condition_history8_332ep_v1}
data_root=${TARGET_EXPERIMENT_DATA_ROOT:-/workspace/datasets/pingti-multi-apricot/target-conditioned}
artifact_root=${TARGET_EXPERIMENT_OSS_ROOT:-oss://egovideozxwang/memoryhpt-training-artifacts/target-condition-history8-332ep-v1}
microbatch=${TARGET_EXPERIMENT_MICROBATCH:-4}
accumulate=${TARGET_EXPERIMENT_ACCUMULATE:-8}
valid_microbatch=${TARGET_EXPERIMENT_VALID_MICROBATCH:-4}
sync_interval=${TARGET_EXPERIMENT_SYNC_INTERVAL:-300}

if ((microbatch * accumulate != 32)); then
    echo "microbatch * accumulate must equal the fixed effective batch 32" >&2
    exit 2
fi
if ((valid_microbatch <= 0)); then
    echo "validation microbatch must be positive" >&2
    exit 2
fi
for required in \
    "$repo_dir/egomimic/trainHydra.py" \
    "$data_root/experiment_manifest.json" \
    /workspace/inputs/checkpoints/history8_base_step_42000.ckpt \
    /workspace/inputs/norm/norm_stats.json; do
    if [[ ! -e "$required" ]]; then
        echo "Missing experiment input: $required" >&2
        exit 2
    fi
done

export HPT_HISTORY8_BASE_INIT_CKPT=/workspace/inputs/checkpoints/history8_base_step_42000.ckpt
export HPT_TARGET_NORM_STATS=/workspace/inputs/norm
export PINGTI_TARGET_CONDITION_TRAIN_ZARR_ROOT="$data_root/train"
export PINGTI_TARGET_CONDITION_VALID_ZARR_ROOT="$data_root/valid_id"
export MEMORYHPT_PYTHON="$python_bin"
export WANDB_MODE=disabled
export MPLCONFIGDIR=/workspace/.cache/matplotlib
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$run_root" "$MPLCONFIGDIR"
ulimit -n 65535

checkpoint_step() {
    "$python_bin" - "$1" <<'PY'
import sys
import torch

checkpoint = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
print(int(checkpoint.get("global_step", -1)))
PY
}

run_one() {
    local label=$1
    local config_name=$2
    local run_dir="$run_root/$label"
    local oss_dest="${artifact_root%/}/$label"
    local resume_args=("ckpt_path=null")
    local trainer_pid sync_pid trainer_status sync_status
    local candidate candidate_step resume_checkpoint="" best_step=-1

    mkdir -p "$run_dir"
    if [[ -f "$run_dir/checkpoints/step_42000.ckpt" ]] \
        && [[ $(checkpoint_step "$run_dir/checkpoints/step_42000.ckpt") == 42000 ]]; then
        echo "[$label] verified step 42000 already exists; skipping trainer"
        return 0
    fi
    while IFS= read -r -d '' candidate; do
        if candidate_step=$(checkpoint_step "$candidate") \
            && ((candidate_step >= 0 && candidate_step < 42000)) \
            && ((candidate_step > best_step)); then
            best_step=$candidate_step
            resume_checkpoint=$candidate
        fi
    done < <(
        find "$run_dir/checkpoints" -maxdepth 1 -type f \
            \( -name 'last.ckpt' -o -name 'step_*.ckpt' \) -print0 \
            2>/dev/null
    )
    if [[ -n "$resume_checkpoint" ]]; then
        resume_args=(
            "ckpt_path=$resume_checkpoint"
            "init_from_checkpoint=null"
        )
        echo "[$label] resuming from step $best_step at $resume_checkpoint"
    fi

    (
        cd "$repo_dir"
        exec "$python_bin" egomimic/trainHydra.py \
            --config-name "$config_name" \
            "hydra.run.dir=$run_dir" \
            "data.train_dataloader_params.so100_singlearm.batch_size=$microbatch" \
            "data.valid_dataloader_params.so100_singlearm.batch_size=$valid_microbatch" \
            "data.valid_dataloader_params.so100_singlearm.num_workers=0" \
            "data.valid_dataloader_params.so100_singlearm.persistent_workers=false" \
            "data.valid_dataloader_params.so100_singlearm.pin_memory=false" \
            "trainer.accumulate_grad_batches=$accumulate" \
            "trainer.val_check_interval=$((2000 * accumulate))" \
            "${resume_args[@]}"
    ) &
    trainer_pid=$!
    /bin/bash "$repo_dir/egomimic/scripts/data_upload/sync_training_run_oss_pid.sh" \
        "$run_dir" "$oss_dest" "$trainer_pid" "$sync_interval" &
    sync_pid=$!

    set +e
    wait "$trainer_pid"
    trainer_status=$?
    wait "$sync_pid"
    sync_status=$?
    set -e
    if ((trainer_status != 0)); then
        echo "[$label] trainer failed with status $trainer_status" >&2
        return "$trainer_status"
    fi
    if ((sync_status != 0)); then
        echo "[$label] OSS sync failed with status $sync_status" >&2
        return "$sync_status"
    fi
    if [[ ! -f "$run_dir/checkpoints/step_42000.ckpt" ]] \
        || [[ $(checkpoint_step "$run_dir/checkpoints/step_42000.ckpt") != 42000 ]]; then
        echo "[$label] final checkpoint is missing or has the wrong step" >&2
        return 1
    fi
    echo "[$label] training and final OSS sync completed"
}

run_one control train_zarr_pingti_target_condition_history8_base_full_control
run_one ranking train_zarr_pingti_target_condition_history8_base_full_ranking

printf '%s\n' "both 42k experiments completed" >"$run_root/TRAINING_COMPLETE"
/usr/local/bin/ossutil cp \
    "$run_root/TRAINING_COMPLETE" \
    "${artifact_root%/}/TRAINING_COMPLETE" --force
echo "Both target-condition History8 Base experiments completed."
