#!/usr/bin/env bash

set -euo pipefail

repo=/workspace/MemoryHPT_train
cache_root=/workspace/datasets/pingti-jujube-597ep/resnet18-features-step10000-full300
source_root=/workspace/datasets/pingti-jujube-597ep/egoverse-zarr-shards
raw_run="$repo/logs/pingti_hpt/hpt_fm_pingti_jujube_target_condition_base_history8_597ep_noval_warmstart66k_resetopt_45k_mb16x2_w6pf1"
probe_dir=/workspace/cached_resnet18_resume10k_mb32_probe
precompute_program=memoryhpt_jujube_resnet18_step10000_precompute
train_program=memoryhpt_jujube_target_condition_597ep_cached_resnet18_resume10k
sync_program=memoryhpt_jujube_target_condition_597ep_cached_resnet18_resume10k_oss_sync

while true; do
    status=$(supervisorctl status "$precompute_program" 2>&1 || true)
    case "$status" in
        *RUNNING*|*STARTING*) sleep 30 ;;
        *) break ;;
    esac
done

cd "$repo"
/venv/main/bin/python -m egomimic.scripts.validate_precomputed_resnet18_cache \
    --root "$cache_root" \
    --expected-episodes 597 \
    --expected-frames 957107 \
    --expected-spatial-tokens 300

source_count=$(find "$source_root" -type d -name '*.zarr' | wc -l)
if [[ "$source_count" -ne 0 ]]; then
    echo "Expected zero rolling-source episodes after conversion, found $source_count" >&2
    exit 1
fi

export PINGTI_TARGET_CONDITION_RESNET18_FEATURE_ZARR_ROOT="$cache_root"
export HPT_HISTORY8_CACHED_RESUME_CKPT="$raw_run/checkpoints/step_10000.ckpt"
export HPT_TARGET_NORM_STATS="$raw_run/norm_stats"
export WANDB_MODE=disabled
export PYTORCH_ALLOC_CONF=expandable_segments:True

/venv/main/bin/python egomimic/trainHydra.py \
    --config-name=train_zarr_pingti_target_condition_history8_base_jujube_597ep_noval_cached_resnet18_resume10k \
    trainer.max_steps=10050 \
    callbacks.milestone_checkpoint.milestones=[20000] \
    hydra.run.dir="$probe_dir"

supervisorctl start "$train_program"
supervisorctl start "$sync_program"
