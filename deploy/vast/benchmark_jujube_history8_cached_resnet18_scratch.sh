#!/usr/bin/env bash

set -u

repo_root=/workspace/MemoryHPT_train
cache_root=/workspace/datasets/pingti-jujube-597ep/resnet18-features-step10000-full300
fixed_resnet_ckpt=/workspace/MemoryHPT_train/logs/pingti_hpt/hpt_fm_pingti_jujube_target_condition_base_history8_597ep_noval_warmstart66k_resetopt_45k_mb16x2_w6pf1/checkpoints/step_10000.ckpt
norm_stats=/workspace/MemoryHPT_train/logs/pingti_hpt/hpt_fm_pingti_jujube_target_condition_base_history8_597ep_noval_warmstart66k_resetopt_45k_mb16x2_w6pf1/norm_stats
benchmark_steps=${MEMORYHPT_BENCHMARK_STEPS:-200}
timestamp=$(date -u +%Y%m%dT%H%M%SZ)
result_dir="$repo_root/logs/benchmarks/jujube_history8_cached_scratch_$timestamp"
summary_file="$result_dir/summary.tsv"

mkdir -p "$result_dir"
printf 'name\tbatch_size\tworkers\tprefetch\tsteps\telapsed_s\tsteps_per_s\tsamples_per_s\texit_code\n' >"$summary_file"

export PINGTI_RESNET18_FEATURE_ZARR_ROOT="$cache_root"
export HPT_FIXED_RESNET_CKPT="$fixed_resnet_ckpt"
export HPT_NORM_STATS="$norm_stats"
export PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=disabled

cd "$repo_root" || exit 1

run_probe() {
    local batch_size=$1
    local workers=$2
    local prefetch=$3
    local name="b${batch_size}_w${workers}_pf${prefetch}"
    local run_dir="$result_dir/$name"
    local start_s end_s elapsed_s steps_per_s samples_per_s rc

    mkdir -p "$run_dir"
    echo "[benchmark] START $name at $(date -u --iso-8601=seconds)"
    nvidia-smi \
        --query-gpu=timestamp,utilization.gpu,memory.used,power.draw \
        --format=csv,noheader,nounits \
        --loop=1 >"$run_dir/gpu.csv" 2>&1 &
    local gpu_sampler_pid=$!
    vmstat 1 >"$run_dir/vmstat.log" 2>&1 &
    local vmstat_pid=$!

    start_s=$(date +%s)
    /venv/main/bin/python egomimic/trainHydra.py \
        --config-name=train_zarr_pingti_history8_base_jujube_597ep_noval_cached_resnet18_scratch80k \
        "description=benchmark_${timestamp}_${name}" \
        "hydra.run.dir=$run_dir/train" \
        "trainer.default_root_dir=$run_dir/train" \
        "trainer.max_steps=$benchmark_steps" \
        "trainer.log_every_n_steps=25" \
        "data.train_dataloader_params.so100_singlearm.batch_size=$batch_size" \
        "data.train_dataloader_params.so100_singlearm.num_workers=$workers" \
        "data.train_dataloader_params.so100_singlearm.prefetch_factor=$prefetch" \
        'callbacks.milestone_checkpoint.milestones=[999999]' \
        'callbacks.milestone_checkpoint.save_last=false' \
        >"$run_dir/train.log" 2>&1
    rc=$?
    end_s=$(date +%s)

    kill "$gpu_sampler_pid" "$vmstat_pid" 2>/dev/null || true
    wait "$gpu_sampler_pid" "$vmstat_pid" 2>/dev/null || true

    elapsed_s=$((end_s - start_s))
    steps_per_s=$(awk -v steps="$benchmark_steps" -v elapsed="$elapsed_s" \
        'BEGIN { if (elapsed > 0) printf "%.4f", steps / elapsed; else print "0" }')
    samples_per_s=$(awk -v steps="$benchmark_steps" -v batch="$batch_size" -v elapsed="$elapsed_s" \
        'BEGIN { if (elapsed > 0) printf "%.2f", steps * batch / elapsed; else print "0" }')
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$name" "$batch_size" "$workers" "$prefetch" "$benchmark_steps" \
        "$elapsed_s" "$steps_per_s" "$samples_per_s" "$rc" >>"$summary_file"
    echo "[benchmark] END $name rc=$rc elapsed=${elapsed_s}s step/s=$steps_per_s samples/s=$samples_per_s"
}

# Worker/prefetch sweep at the established batch size, followed by larger
# batches using the two most plausible worker counts. Failures are recorded and
# do not prevent the remaining safe probes from running.
run_probe 32 4 1
run_probe 32 6 1
run_probe 32 8 1
run_probe 32 8 2
run_probe 48 6 1
run_probe 48 8 1
run_probe 64 4 1
run_probe 64 6 1

echo "[benchmark] COMPLETE"
cat "$summary_file"
