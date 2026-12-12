#!/usr/bin/env bash

# Download the versioned PingTi multi-apricot LeRobot archives and converter
# from OSS. Long-running use is managed by the matching Supervisor config.

set -euo pipefail

ossutil=${OSSUTIL_BIN:-/usr/local/bin/ossutil}
dataset_root=${PINGTI_APRICOT_DATASET_ROOT:-/workspace/datasets/pingti-multi-apricot}
tool_root=${PINGTI_APRICOT_TOOL_ROOT:-/workspace/tools}
source_prefix=${PINGTI_APRICOT_OSS_PREFIX:-oss://egovideozxwang/lerobot-datasets/zhenxuan/pingti-single-arm-pick-apricot-multi-0628-0711/raw-v1}

if [[ ! -x "$ossutil" ]]; then
    echo "Missing ossutil executable: $ossutil" >&2
    exit 2
fi

mkdir -p "$dataset_root/archives" "$tool_root"

"$ossutil" cp \
    "$source_prefix/archives/SHA256SUMS" \
    "$dataset_root/archives/SHA256SUMS" \
    --update

while read -r expected filename; do
    [[ -n "$expected" && -n "$filename" ]] || continue
    local_path="$dataset_root/archives/$filename"
    if [[ -f "$local_path" ]] && printf '%s  %s\n' "$expected" "$local_path" \
        | sha256sum --check --status; then
        echo "[download] reuse verified $filename"
        continue
    fi
    "$ossutil" cp \
        "$source_prefix/archives/$filename" \
        "$local_path" \
        --force --parallel 4
    printf '%s  %s\n' "$expected" "$local_path" | sha256sum --check --status
done <"$dataset_root/archives/SHA256SUMS"

"$ossutil" cp \
    "$source_prefix/tools/export_lerobot_right_arm_joint_to_egoverse_zarr.py" \
    "$tool_root/export_lerobot_right_arm_joint_to_egoverse_zarr.py" \
    --update

test -f "$dataset_root/archives/SHA256SUMS"
test -f "$tool_root/export_lerobot_right_arm_joint_to_egoverse_zarr.py"
echo "PingTi multi-apricot source data is ready: $dataset_root"
