#!/usr/bin/env bash

# Train both matched experiments, run checkpoint sweeps, verify OSS, then
# self-destroy the Vast instance. Any failure preserves the instance.

set -euo pipefail

repo_dir=${TARGET_EXPERIMENT_REPO:-/workspace/EgoVerse}
python_bin=${MEMORYHPT_PYTHON:-/workspace/venvs/lerobot_py312/bin/python}
run_root=${TARGET_EXPERIMENT_RUN_ROOT:-/workspace/runs/target_condition_history8_332ep_v1}
data_root=${TARGET_EXPERIMENT_DATA_ROOT:-/workspace/datasets/pingti-multi-apricot/target-conditioned}
eval_root=${TARGET_EXPERIMENT_EVAL_ROOT:-/workspace/evaluation/target_condition_history8_332ep_v1}
artifact_root=${TARGET_EXPERIMENT_OSS_ROOT:-oss://egovideozxwang/memoryhpt-training-artifacts/target-condition-history8-332ep-v1}
ossutil=${OSSUTIL_BIN:-/usr/local/bin/ossutil}
steps=(1000 2000 5000 10000 15000 20000 30000 42000)

if [[ -z "${CONTAINER_ID:-}" || -z "${CONTAINER_API_KEY:-}" ]]; then
    echo "Missing Vast self-management credentials; refusing unattended run" >&2
    exit 2
fi

/bin/bash "$repo_dir/deploy/vast/run_target_condition_history8_332ep_experiments.sh"

mkdir -p "$eval_root"
"$python_bin" "$repo_dir/egomimic/scripts/run_target_condition_checkpoint_sweep.py" \
    --repo-root "$repo_dir" \
    --run-root "$run_root" \
    --base-checkpoint /workspace/inputs/checkpoints/history8_base_step_42000.ckpt \
    --train-zarr-root "$data_root/train" \
    --valid-zarr-root "$data_root/valid_id" \
    --test-zarr-root "$data_root/test_id" \
    --train-manifest "$data_root/counterfactual_manifests/train.json" \
    --valid-manifest "$data_root/counterfactual_manifests/valid_id.json" \
    --test-manifest "$data_root/counterfactual_manifests/test_id.json" \
    --urdf /workspace/inputs/so101_new_calib.urdf \
    --output-root "$eval_root" \
    --steps "${steps[@]}"

"$python_bin" - "$eval_root/checkpoint_sweep_summary.json" <<'PY'
import json
import sys

value = json.load(open(sys.argv[1]))
if value.get("schema_version") != "target-condition-history8-checkpoint-sweep-v1":
    raise SystemExit("Unexpected checkpoint sweep schema")
if len(value.get("valid_rows", [])) != 16:
    raise SystemExit("Expected 16 validation rows (8 checkpoints x 2 runs)")
if set(value.get("selected", {})) != {"control", "ranking"}:
    raise SystemExit("Missing per-run selections")
print("[finalize] offline sweep summary validated")
PY

archive=/workspace/evaluation/EgoVerse_target_condition_history8_source.tar.gz
tar -C "$repo_dir" -czf "$archive" \
    --exclude='./.git' --exclude='./.git/*' \
    --exclude='./logs' --exclude='./logs/*' \
    --exclude='./data' --exclude='./data/*' \
    --exclude='./outputs' --exclude='./outputs/*' \
    --exclude='./external' --exclude='./external/*' .

"$ossutil" cp "$eval_root/" "${artifact_root%/}/offline-eval/" \
    --recursive --force --jobs 8 --parallel 4
"$ossutil" cp "$data_root/experiment_manifest.json" \
    "${artifact_root%/}/manifests/experiment_manifest.json" --force
"$ossutil" cp "$archive" \
    "${artifact_root%/}/source/EgoVerse_target_condition_history8_source.tar.gz" \
    --force --parallel 4

remote_size() {
    "$ossutil" stat "$1" \
        | awk -F': ' '/Content-Length/{print $2; exit}' \
        | tr -d '\r'
}

for label in control ranking; do
    for step in "${steps[@]}"; do
        local_checkpoint="$run_root/$label/checkpoints/step_$step.ckpt"
        if [[ ! -f "$local_checkpoint" ]]; then
            echo "Missing local checkpoint: $local_checkpoint" >&2
            exit 1
        fi
        actual_step=$("$python_bin" - "$local_checkpoint" <<'PY'
import sys
import torch
print(int(torch.load(sys.argv[1], map_location="cpu", weights_only=False).get("global_step", -1)))
PY
)
        if [[ "$actual_step" != "$step" ]]; then
            echo "Checkpoint step mismatch: $local_checkpoint -> $actual_step" >&2
            exit 1
        fi
        uri="${artifact_root%/}/$label/checkpoints/step_$step.ckpt"
        local_size=$(stat -c '%s' "$local_checkpoint")
        size=$(remote_size "$uri")
        if [[ "$local_size" != "$size" ]]; then
            echo "OSS size mismatch for $uri: local=$local_size remote=$size" >&2
            exit 1
        fi
        "$ossutil" stat "${uri}.sha256" >/dev/null
    done
    "$ossutil" stat "${artifact_root%/}/$label/.hydra/config.yaml" >/dev/null
    "$ossutil" stat "${artifact_root%/}/$label/csv/version_0/metrics.csv" >/dev/null
done

"$ossutil" stat "${artifact_root%/}/TRAINING_COMPLETE" >/dev/null
"$ossutil" stat "${artifact_root%/}/offline-eval/checkpoint_sweep_summary.json" >/dev/null
"$ossutil" stat "${artifact_root%/}/offline-eval/checkpoint_sweep_summary.md" >/dev/null
"$ossutil" stat "${artifact_root%/}/manifests/experiment_manifest.json" >/dev/null
"$ossutil" stat "${artifact_root%/}/source/EgoVerse_target_condition_history8_source.tar.gz" >/dev/null

printf '%s\n' "OSS verification passed; destroying Vast instance $CONTAINER_ID"
vastai destroy instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY"
