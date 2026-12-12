#!/usr/bin/env bash

set -euo pipefail

repo_dir=${MEMORYHPT_REPO_DIR:-/workspace/MemoryHPT_train}
python_bin=${MEMORYHPT_PYTHON:-/venv/main/bin/python}
ossutil=${OSSUTIL_BIN:-/usr/local/bin/ossutil}
dataset_root=${JUJUBE_DATASET_ROOT:-/workspace/datasets/pingti-jujube-597ep}
lerobot_root=${JUJUBE_LEROBOT_ROOT:-$dataset_root/lerobot}
zarr_root=${JUJUBE_ZARR_ROOT:-$dataset_root/egoverse-zarr}
zarr_shard_root=${JUJUBE_ZARR_SHARD_ROOT:-$dataset_root/egoverse-zarr-shards}
target_root=${JUJUBE_TARGET_ROOT:-$dataset_root/target-conditioned/all}
input_root=${JUJUBE_INPUT_ROOT:-/workspace/inputs/target-condition-history8-jujube-597ep-v2}
converter=${JUJUBE_CONVERTER:-/workspace/tools/export_lerobot_right_arm_joint_to_egoverse_zarr.py}
experiment_oss=${JUJUBE_EXPERIMENT_OSS:-oss://egovideozxwang/memoryhpt-training-artifacts/target-condition-history8-jujube-597ep-v2}
base_experiment_oss=${JUJUBE_BASE_EXPERIMENT_OSS:-oss://egovideozxwang/memoryhpt-training-artifacts/target-condition-history8-jujube-426ep-v1}
converter_oss=${JUJUBE_CONVERTER_OSS:-oss://egovideozxwang/lerobot-datasets/zhenxuan/pingti-single-arm-pick-apricot-multi-0628-0711/raw-v1/tools/export_lerobot_right_arm_joint_to_egoverse_zarr.py}
conversion_mode=${JUJUBE_CONVERSION_MODE:-all}

mkdir -p "$lerobot_root" "$zarr_shard_root" "$target_root" "$input_root" /workspace/tools /workspace/ossutil-reports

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
    pingti-single-arm-pick-jujube10032
    pingti-single-arm-pick-jujube1004-repaired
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
    oss://egovideozxwang/lerobot/zhenxuan/pingti-single-arm-pick-jujube10032
    oss://egovideozxwang/lerobot/zhenxuan/pingti-single-arm-pick-jujube1004-repaired
)

echo "[prepare] downloading converter, target sidecars, and 66k initialization checkpoint"
"$ossutil" cp "$converter_oss" "$converter" --update
"$ossutil" cp \
    "${experiment_oss%/}/inputs/jujube-wrist-target-only-v2-3002.tar.gz" \
    "$input_root/jujube-wrist-target-only-v2-3002.tar.gz" --force --parallel 8
"$ossutil" cp \
    "${base_experiment_oss%/}/inputs/history8_jujube_rollout_step_66000.ckpt" \
    "$input_root/history8_jujube_rollout_step_66000.ckpt" --force --parallel 8
printf '%s  %s\n' \
    726f823a7d84f5a863fe9d98a7be59ac740a97954854200aae3e36074c4238e1 \
    "$input_root/jujube-wrist-target-only-v2-3002.tar.gz" | sha256sum --check --status
printf '%s  %s\n' \
    c0e9af233030f65703a3abf9ac3e76a77d538b8a9fe9c79b71e35bfbbaa68606 \
    "$input_root/history8_jujube_rollout_step_66000.ckpt" | sha256sum --check --status
if [[ ! -d "$input_root/jujube-wrist-target-only-v2-3002" ]]; then
    tar -xzf "$input_root/jujube-wrist-target-only-v2-3002.tar.gz" -C "$input_root"
fi

for index in "${!names[@]}"; do
    name=${names[$index]}
    source=${sources[$index]}
    echo "[prepare] downloading $name"
    mkdir -p "$lerobot_root/$name"
    "$ossutil" cp "${source%/}/" "$lerobot_root/$name/" \
        --recursive --update --jobs 12 --parallel 12 \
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
    "pingti-single-arm-pick-jujube10032": (31, 53824),
    "pingti-single-arm-pick-jujube1004-repaired": (140, 222380),
}
episodes = 0
frames = 0
for name, wanted in expected.items():
    value = json.loads((root / name / "meta" / "info.json").read_text())
    got = int(value["total_episodes"]), int(value["total_frames"])
    if got != wanted:
        raise SystemExit(f"{name}: metadata mismatch {got} != {wanted}")
    episodes += got[0]
    frames += got[1]
    print(f"[prepare] verified {name}: episodes={got[0]} frames={got[1]}")
if (episodes, frames) != (597, 957107):
    raise SystemExit(f"source total mismatch: {(episodes, frames)}")
print(f"[prepare] source total: episodes={episodes} frames={frames}")
PY

echo "[prepare] waiting for Python training environment"
until "$python_bin" -c 'import av, cv2, numpy, pandas, pyarrow, torch, zarr' >/dev/null 2>&1; do
    sleep 20
done

convert_group() {
    local shard_name=$1
    shift
    local shard_dir="$zarr_shard_root/$shard_name"
    local -a converter_args=(
        --preset export
        --output_root "$shard_dir"
        --include_load
        --right_video_key observation.images.right
        --allow_video_tail_padding_frames 4
        --overwrite
    )
    local index name
    for index in "$@"; do
        name=${names[$index]}
        converter_args+=(--source_root "$lerobot_root/$name")
        converter_args+=(--dataset_prefix "${name//-/_}")
    done
    echo "[prepare] starting $shard_name with dataset indices: $*"
    "$python_bin" "$converter" "${converter_args[@]}" \
        >"$dataset_root/${shard_name}_conversion.log" 2>&1
}

convert_range() {
    local shard_name=$1
    local index=$2
    local episode_start=$3
    local episode_end=$4
    local shard_dir="$zarr_shard_root/$shard_name"
    local name=${names[$index]}
    local -a converter_args=(
        --preset export
        --output_root "$shard_dir"
        --include_load
        --right_video_key observation.images.right
        --allow_video_tail_padding_frames 4
        --episode_start_index "$episode_start"
        --overwrite
        --source_root "$lerobot_root/$name"
        --dataset_prefix "${name//-/_}"
    )
    if [[ $episode_end != end ]]; then
        converter_args+=(--episode_end_index "$episode_end")
    fi
    echo "[prepare] starting $shard_name with dataset index $index, episodes [$episode_start,$episode_end)"
    "$python_bin" "$converter" "${converter_args[@]}" \
        >"$dataset_root/${shard_name}_conversion.log" 2>&1
}

convert_0904_split() {
    local shard_dir="$zarr_shard_root/shard4"
    local source="$lerobot_root/pingti-single-arm-pick-jujube0904"
    local prefix=pingti_single_arm_pick_jujube0904
    # Episodes 61 and 62 overlap by six video frames in file-019.mp4 even
    # though their parquet rows are disjoint. Decode the two ranges separately
    # so both episodes receive the shared boundary frames.
    "$python_bin" "$converter" \
        --preset export \
        --output_root "$shard_dir" \
        --include_load \
        --right_video_key observation.images.right \
        --allow_video_tail_padding_frames 3 \
        --episode_end_index 62 \
        --overwrite \
        --source_root "$source" \
        --dataset_prefix "$prefix" \
        >"$dataset_root/shard4_conversion.log" 2>&1
    "$python_bin" "$converter" \
        --preset append \
        --output_root "$shard_dir" \
        --include_load \
        --right_video_key observation.images.right \
        --allow_video_tail_padding_frames 3 \
        --episode_start_index 62 \
        --source_root "$source" \
        --dataset_prefix "$prefix" \
        >>"$dataset_root/shard4_conversion.log" 2>&1
}

echo "[prepare] conversion mode=$conversion_mode; using five EgoVerse Zarr shards (JPEG quality 95)"
# Balance shards by source frame count. Each process owns a disjoint output root,
# avoiding concurrent Zarr metadata writes while using the 16 available CPU cores.
convert_pids=()
cleanup_converters() {
    local pid
    for pid in "${convert_pids[@]:-}"; do
        kill "$pid" 2>/dev/null || true
    done
    wait 2>/dev/null || true
}
trap cleanup_converters EXIT INT TERM
case "$conversion_mode" in
    all)
        convert_range shard0 12 0 70 &
        convert_pids+=($!)
        convert_group shard1 1 3 11 &
        convert_pids+=($!)
        convert_group shard2 0 2 6 &
        convert_pids+=($!)
        convert_group shard3 7 8 9 10 &
        convert_pids+=($!)
        convert_0904_split &
        convert_pids+=($!)
        convert_range shard5 12 70 end &
        convert_pids+=($!)
        convert_range shard6 4 0 end &
        convert_pids+=($!)
        ;;
    shard0)
        echo "[prepare] retaining verified shard1-shard4; rerunning the remaining data as three parallel ranges"
        convert_range shard0 12 0 70 &
        convert_pids+=($!)
        convert_range shard5 12 70 end &
        convert_pids+=($!)
        convert_range shard6 4 0 end &
        convert_pids+=($!)
        ;;
    none)
        echo "[prepare] retaining all existing conversion shards"
        ;;
    *)
        echo "unknown JUJUBE_CONVERSION_MODE=$conversion_mode" >&2
        exit 2
        ;;
esac
convert_failed=0
for pid in "${convert_pids[@]}"; do
    if ! wait "$pid"; then
        convert_failed=1
    fi
done
trap - EXIT INT TERM
if [[ $convert_failed -ne 0 ]]; then
    echo "[prepare] one or more converter shards failed" >&2
    exit 1
fi

echo "[prepare] building the 597-episode Zarr union from the five verified shards"
"$python_bin" - "$zarr_shard_root" "$zarr_root" <<'PY'
import json
import os
import pathlib
import shutil
import sys

shard_root = pathlib.Path(sys.argv[1]).resolve()
union_root = pathlib.Path(sys.argv[2]).resolve()
if union_root.exists() or union_root.is_symlink():
    if union_root.is_symlink() or union_root.is_file():
        union_root.unlink()
    else:
        shutil.rmtree(union_root)
union_root.mkdir(parents=True)

items = []
frames = 0
for shard in sorted(shard_root.glob("shard*")):
    summary = json.loads((shard / "export_summary.json").read_text())
    for episode in sorted(shard.glob("*.zarr")):
        link = union_root / episode.name
        if link.exists() or link.is_symlink():
            raise SystemExit(f"duplicate union episode: {episode.name}")
        os.symlink(episode, link, target_is_directory=True)
    items.append(summary)
    root_summary = summary.get("root_summary", summary)
    frames += int(root_summary["frames"])

episodes = len(list(union_root.glob("*.zarr")))
if (episodes, frames) != (597, 957107):
    raise SystemExit(f"Zarr union mismatch: {(episodes, frames)}")
(union_root / "export_summary.json").write_text(
    json.dumps(
        {
            "format": "egoverse-parallel-shard-union-v1",
            "episodes": episodes,
            "frames": frames,
            "shards": items,
        },
        indent=2,
    )
)
print(f"[prepare] Zarr union verified: episodes={episodes} frames={frames}")
PY

echo "[prepare] building one full target-conditioned overlay; missing sidecars remain target-off"
"$python_bin" "$repo_dir/egomimic/scripts/build_target_conditioned_zarr_overlay.py" \
    --source-zarr-root "$zarr_root" \
    --sidecar-root "$input_root/jujube-wrist-target-only-v2-3002" \
    --output-root "$target_root" \
    --overwrite

"$python_bin" - "$target_root/target_condition_overlay_summary.json" <<'PY'
import json
import pathlib
import sys

summary = json.loads(pathlib.Path(sys.argv[1]).read_text())
got = summary["episodes"], summary["frames"], len(summary["missing_sidecars"])
wanted = 597, 957107, 5
if got != wanted:
    raise SystemExit(f"overlay mismatch: {got} != {wanted}")
print(
    "[prepare] overlay verified: "
    f"episodes={got[0]} frames={got[1]} missing_sidecars={got[2]} "
    "(missing sidecars are target-off)"
)
PY

echo "[prepare] validating accepted target transitions"
"$python_bin" "$repo_dir/egomimic/scripts/validate_jujube_target_condition_history8.py" \
    --sidecar-root "$input_root/jujube-wrist-target-only-v2-3002" \
    --output "$dataset_root/history8_safe_check.json" \
    --history-horizon 8 \
    --action-horizon 100

echo "[prepare] complete"
df -h /workspace
