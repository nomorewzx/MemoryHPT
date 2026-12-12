#!/usr/bin/env bash

# Downloaded LeRobot archives -> parallel EgoVerse Zarr conversion.
#
# The archive layout is one tar.zst per recording date.  Conversion happens in
# independent shard roots so all CPU cores can be used without concurrent
# writers touching the same Zarr directory.  A final symlink union avoids a
# second ~90 GB copy of the encoded images.

set -euo pipefail

archive_dir=${PINGTI_APRICOT_ARCHIVE_DIR:-/workspace/datasets/pingti-multi-apricot/archives}
extract_root=${PINGTI_APRICOT_LEROBOT_ROOT:-/workspace/datasets/pingti-multi-apricot/lerobot}
shard_root=${PINGTI_APRICOT_ZARR_SHARD_ROOT:-/workspace/datasets/pingti-multi-apricot/zarr-shards}
union_root=${PINGTI_APRICOT_ZARR_ROOT:-/workspace/datasets/pingti-multi-apricot/egoverse-zarr}
converter=${PINGTI_APRICOT_CONVERTER:-/workspace/tools/export_lerobot_right_arm_joint_to_egoverse_zarr.py}
python_bin=${PINGTI_APRICOT_PYTHON:-/workspace/venvs/lerobot_py312/bin/python}
extract_jobs=${PINGTI_APRICOT_EXTRACT_JOBS:-4}
convert_jobs=${PINGTI_APRICOT_CONVERT_JOBS:-4}

dataset_names=(
    pingti-single-arm-pick-apricot-0628
    pingti-single-arm-pick-apricot-0629
    pingti-single-arm-pick-apricot-0630
    pingti-single-arm-pick-apricot-0701
    pingti-single-arm-pick-apricot-0702
    pingti-single-arm-pick-apricot-0703
    pingti-single-arm-pick-apricot-0704
    pingti-single-arm-pick-apricot-0705
    pingti-single-arm-pick-apricot-0705-2
    pingti-single-arm-pick-apricot-0706
    pingti-single-arm-pick-apricot-0708
    pingti-single-arm-pick-apricot-0711-3
)

for value in "$extract_jobs" "$convert_jobs"; do
    if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
        echo "Parallel job counts must be positive integers: $value" >&2
        exit 2
    fi
done
if [[ ! -x "$python_bin" ]]; then
    echo "Missing Python environment at $python_bin; run bootstrap_memoryhpt_vast.sh first." >&2
    exit 2
fi
if [[ ! -f "$converter" ]]; then
    echo "Missing converter: $converter" >&2
    exit 2
fi
if [[ ! -f "$archive_dir/SHA256SUMS" ]]; then
    echo "Missing archive checksum manifest: $archive_dir/SHA256SUMS" >&2
    exit 2
fi

mkdir -p "$extract_root" "$shard_root"
(
    cd "$archive_dir"
    sha256sum --check SHA256SUMS
)

export archive_dir extract_root
printf '%s\n' "${dataset_names[@]}" | xargs -P "$extract_jobs" -I{} bash -c '
    set -euo pipefail
    name=$1
    target="$extract_root/$name"
    if [[ -f "$target/meta/info.json" ]]; then
        echo "[extract] reuse $name"
        exit 0
    fi
    echo "[extract] start $name"
    tar -I zstd -xf "$archive_dir/$name.tar.zst" -C "$extract_root"
    test -f "$target/meta/info.json"
    echo "[extract] done $name"
' _ {}

export converter extract_root shard_root python_bin
printf '%s\n' "${dataset_names[@]}" | xargs -P "$convert_jobs" -I{} bash -c '
    set -euo pipefail
    name=$1
    prefix=${name#pingti-single-arm-pick-apricot-}
    prefix=${prefix//-/_}
    target="$shard_root/$name"
    partial="$shard_root/.partial-$name"
    log="$shard_root/$name.convert.log"
    if [[ -f "$target/export_summary.json" ]]; then
        echo "[convert] reuse $name"
        exit 0
    fi
    if [[ -e "$partial" ]]; then
        case "$partial" in
            "$shard_root"/.partial-*) rm -rf -- "$partial" ;;
            *) echo "Refusing unsafe partial cleanup: $partial" >&2; exit 2 ;;
        esac
    fi
    echo "[convert] start $name"
    "$python_bin" "$converter" \
        --preset export \
        --source_root "$extract_root/$name" \
        --dataset_prefix "$prefix" \
        --output_root "$partial" \
        --include_load \
        --overwrite >"$log" 2>&1
    mv "$partial" "$target"
    echo "[convert] done $name"
' _ {}

"$python_bin" - "$shard_root" "$union_root" <<'PY'
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

shard_root = Path(sys.argv[1]).resolve()
union_root = Path(sys.argv[2]).resolve()
expected_episodes = 404
expected_frames = 581_148

summaries = []
episodes = []
for summary_path in sorted(shard_root.glob("*/export_summary.json")):
    summary = json.loads(summary_path.read_text())
    summaries.append(summary)
    episodes.extend(sorted(summary_path.parent.glob("*.zarr")))

total_episodes = sum(int(item["episodes"]) for item in summaries)
total_frames = sum(int(item["frames"]) for item in summaries)
if (total_episodes, total_frames) != (expected_episodes, expected_frames):
    raise SystemExit(
        "Converted dataset mismatch: "
        f"got episodes={total_episodes}, frames={total_frames}; "
        f"expected episodes={expected_episodes}, frames={expected_frames}"
    )
if len(episodes) != expected_episodes:
    raise SystemExit(f"Found {len(episodes)} Zarr episode paths, expected {expected_episodes}")
if len({path.name for path in episodes}) != len(episodes):
    raise SystemExit("Episode names are not unique across conversion shards")

if (union_root / "export_summary.json").is_file():
    existing = json.loads((union_root / "export_summary.json").read_text())
    if (existing.get("episodes"), existing.get("frames")) == (
        expected_episodes,
        expected_frames,
    ):
        print(f"[union] reuse verified {union_root}")
        raise SystemExit(0)

partial = union_root.with_name(f".{union_root.name}.partial")
if partial.exists() or partial.is_symlink():
    if partial.parent != union_root.parent or not partial.name.startswith("."):
        raise SystemExit(f"Refusing unsafe partial cleanup: {partial}")
    if partial.is_dir() and not partial.is_symlink():
        shutil.rmtree(partial)
    else:
        partial.unlink()
partial.mkdir(parents=True)

for episode in episodes:
    os.symlink(episode, partial / episode.name, target_is_directory=True)

manifest = {
    "format": "egoverse-zarr-symlink-union-v1",
    "episodes": total_episodes,
    "frames": total_frames,
    "fps": 30,
    "duration_hours": total_frames / 30 / 3600,
    "include_load": True,
    "source_summaries": summaries,
}
(partial / "export_summary.json").write_text(json.dumps(manifest, indent=2))
if union_root.exists() or union_root.is_symlink():
    raise SystemExit(f"Refusing to replace existing unverified union root: {union_root}")
partial.rename(union_root)
print(
    f"[union] ready {union_root}: episodes={total_episodes} "
    f"frames={total_frames}"
)
PY

echo "PingTi multi-apricot EgoVerse Zarr is ready: $union_root"
