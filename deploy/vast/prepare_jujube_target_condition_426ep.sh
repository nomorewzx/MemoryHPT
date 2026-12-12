#!/usr/bin/env bash

set -euo pipefail

repo_dir=${MEMORYHPT_REPO_DIR:-/workspace/MemoryHPT}
python_bin=${MEMORYHPT_PYTHON:-/venv/main/bin/python}
ossutil=${OSSUTIL_BIN:-/usr/local/bin/ossutil}
dataset_root=${JUJUBE_DATASET_ROOT:-/workspace/datasets/pingti-jujube}
lerobot_root=${JUJUBE_LEROBOT_ROOT:-$dataset_root/lerobot}
zarr_root=${JUJUBE_ZARR_ROOT:-$dataset_root/egoverse-zarr}
target_root=${JUJUBE_TARGET_ROOT:-$dataset_root/target-conditioned}
input_root=${JUJUBE_INPUT_ROOT:-/workspace/inputs/target-condition-history8-jujube-426ep-v1}
converter=${JUJUBE_CONVERTER:-/workspace/tools/export_lerobot_right_arm_joint_to_egoverse_zarr.py}
experiment_oss=${JUJUBE_EXPERIMENT_OSS:-oss://egovideozxwang/memoryhpt-training-artifacts/target-condition-history8-jujube-426ep-v1}
latest_ready=${JUJUBE_0907_READY_OBJECT:-oss://egovideozxwang/lerobot/zhenxuan/pingti-single-arm-pick-jujube0907/_UPLOAD_COMPLETE_20261001.json}

mkdir -p "$lerobot_root" "$zarr_root" "$target_root" "$input_root" /workspace/ossutil-reports

names=(
    pingti-single-arm-pick-jujube0713
    pingti-single-arm-pick-jujube07181
    pingti-single-arm-pick-jujube07191
    pingti-single-arm-pick-jujube07192
    pingti-single-arm-pick-jujube0720
    pingti-single-arm-pick-jujube0904
    pingti-single-arm-pick-jujube09051
    pingti-single-arm-pick-jujube09052
    pingti-single-arm-pick-jujube09061-clean
    pingti-single-arm-pick-jujube09063-recovered
    pingti-single-arm-pick-jujube0907
)
sources=(
    oss://egovideozxwang/lerobot/zhenxuan/pingti-single-arm-pick-jujube-history-through-0904/pingti-single-arm-pick-jujube0713
    oss://egovideozxwang/lerobot/zhenxuan/pingti-single-arm-pick-jujube-history-through-0904/pingti-single-arm-pick-jujube07181
    oss://egovideozxwang/lerobot/zhenxuan/pingti-single-arm-pick-jujube-history-through-0904/pingti-single-arm-pick-jujube07191
    oss://egovideozxwang/lerobot/zhenxuan/pingti-single-arm-pick-jujube-history-through-0904/pingti-single-arm-pick-jujube07192
    oss://egovideozxwang/lerobot/zhenxuan/pingti-single-arm-pick-jujube-history-through-0904/pingti-single-arm-pick-jujube0720
    oss://egovideozxwang/lerobot/zhenxuan/pingti-single-arm-pick-jujube-history-through-0904/pingti-single-arm-pick-jujube0904
    oss://egovideozxwang/lerobot/zhenxuan/pingti-single-arm-pick-jujube09051
    oss://egovideozxwang/lerobot/zhenxuan/pingti-single-arm-pick-jujube09052
    oss://egovideozxwang/lerobot/zhenxuan/pingti-single-arm-pick-jujube09061
    oss://egovideozxwang/lerobot/zhenxuan/pingti-single-arm-pick-jujube09063-recovered
    oss://egovideozxwang/lerobot/zhenxuan/pingti-single-arm-pick-jujube0907
)

for index in "${!names[@]}"; do
    name=${names[$index]}
    source=${sources[$index]}
    if [[ "$name" == pingti-single-arm-pick-jujube0907 ]]; then
        echo "[prepare] waiting for latest dataset completion marker: $latest_ready"
        until "$ossutil" stat "$latest_ready" >/dev/null 2>&1; do
            sleep 20
        done
    fi
    echo "[prepare] downloading $name"
    mkdir -p "$lerobot_root/$name"
    "$ossutil" cp "${source%/}/" "$lerobot_root/$name/" \
        --recursive --update --jobs 8 --parallel 8 \
        --output-dir "/workspace/ossutil-reports/$name"
done

"$python_bin" - "$lerobot_root" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
expected = {
    "pingti-single-arm-pick-jujube0713": (48, 73326),
    "pingti-single-arm-pick-jujube07181": (48, 80570),
    "pingti-single-arm-pick-jujube07191": (45, 72645),
    "pingti-single-arm-pick-jujube07192": (18, 29761),
    "pingti-single-arm-pick-jujube0720": (17, 26486),
    "pingti-single-arm-pick-jujube0904": (64, 109707),
    "pingti-single-arm-pick-jujube09051": (42, 69304),
    "pingti-single-arm-pick-jujube09052": (47, 62115),
    "pingti-single-arm-pick-jujube09061-clean": (36, 58279),
    "pingti-single-arm-pick-jujube09063-recovered": (41, 65203),
    "pingti-single-arm-pick-jujube0907": (20, 33507),
}
for name, wanted in expected.items():
    value = json.loads((root / name / "meta" / "info.json").read_text())
    got = int(value["total_episodes"]), int(value["total_frames"])
    if got != wanted:
        raise SystemExit(f"{name}: metadata mismatch {got} != {wanted}")
    print(f"[prepare] verified {name}: episodes={got[0]} frames={got[1]}")
print("[prepare] source total: episodes=426 frames=680903")
PY

echo "[prepare] waiting for Python training environment"
until "$python_bin" -c 'import av, cv2, numpy, pandas, pyarrow, torch, zarr' >/dev/null 2>&1; do
    sleep 20
done

converter_args=(
    --preset export
    --output_root "$zarr_root"
    --include_load
    --right_video_key observation.images.right
    --allow_video_tail_padding_frames 3
    --overwrite
)
for name in "${names[@]}"; do
    converter_args+=(--source_root "$lerobot_root/$name")
    converter_args+=(--dataset_prefix "${name//-/_}")
done
echo "[prepare] converting all 426 episodes to EgoVerse Zarr"
"$python_bin" "$converter" "${converter_args[@]}"

echo "[prepare] downloading reviewed target sidecars and rollout-selected checkpoint"
"$ossutil" cp \
    "${experiment_oss%/}/inputs/jujube-wrist-target-only-v1.tar.gz" \
    "$input_root/jujube-wrist-target-only-v1.tar.gz" --force --parallel 8
"$ossutil" cp \
    "${experiment_oss%/}/inputs/history8_jujube_rollout_step_66000.ckpt" \
    "$input_root/history8_jujube_rollout_step_66000.ckpt" --force --parallel 8
printf '%s  %s\n' \
    90659aaa60d03104e75efbd0ff1d9a45751a5961b410808a99223e8605322682 \
    "$input_root/jujube-wrist-target-only-v1.tar.gz" | sha256sum --check --status
printf '%s  %s\n' \
    c0e9af233030f65703a3abf9ac3e76a77d538b8a9fe9c79b71e35bfbbaa68606 \
    "$input_root/history8_jujube_rollout_step_66000.ckpt" | sha256sum --check --status
tar -xzf "$input_root/jujube-wrist-target-only-v1.tar.gz" -C "$input_root"

echo "[prepare] building target-conditioned overlay and episode-disjoint splits"
"$python_bin" "$repo_dir/egomimic/scripts/prepare_target_condition_jujube_experiment.py" \
    --source-zarr-root "$zarr_root" \
    --sidecar-root "$input_root/jujube-wrist-target-only-v1" \
    --output-root "$target_root" \
    --overwrite

echo "[prepare] extracting base checkpoint normalization statistics"
"$python_bin" "$repo_dir/egomimic/scripts/extract_norm_stats_from_checkpoint.py" \
    --checkpoint "$input_root/history8_jujube_rollout_step_66000.ckpt" \
    --output-dir "$input_root/norm_stats_step66000"

echo "[prepare] running History-8/action-horizon target transition safe check"
"$python_bin" "$repo_dir/egomimic/scripts/validate_jujube_target_condition_history8.py" \
    --sidecar-root "$input_root/jujube-wrist-target-only-v1" \
    --output "$target_root/history8_safe_check.json" \
    --history-horizon 8 \
    --action-horizon 100

echo "[prepare] complete"
df -h /workspace
