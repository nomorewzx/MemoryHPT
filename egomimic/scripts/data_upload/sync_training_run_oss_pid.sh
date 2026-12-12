#!/usr/bin/env bash

# Continuously upload a training run while an exact local PID is alive.

set -u

if [[ $# -lt 3 || $# -gt 4 ]]; then
    echo "Usage: $0 RUN_DIR OSS_DEST TRAINER_PID [INTERVAL_SECONDS]" >&2
    exit 2
fi

run_dir=$1
oss_dest=$2
trainer_pid=$3
interval_seconds=${4:-300}
ossutil_bin=${OSSUTIL_BIN:-/usr/local/bin/ossutil}
python_bin=${MEMORYHPT_PYTHON:-/workspace/venvs/lerobot_py312/bin/python}
state_root=${MEMORYHPT_SYNC_STATE_DIR:-/workspace/.memoryhpt_oss_sync}
oss_parallel=${MEMORYHPT_OSS_PARALLEL:-4}

if [[ ! "$oss_dest" =~ ^oss:// ]]; then
    echo "OSS_DEST must start with oss://" >&2
    exit 2
fi
if [[ ! "$trainer_pid" =~ ^[1-9][0-9]*$ ]]; then
    echo "TRAINER_PID must be a positive integer" >&2
    exit 2
fi
if [[ ! -x "$ossutil_bin" || ! -x "$python_bin" ]]; then
    echo "Missing ossutil or Python executable" >&2
    exit 2
fi
if [[ ! -r "/proc/$trainer_pid/stat" ]]; then
    echo "Trainer PID is not alive at sync start: $trainer_pid" >&2
    exit 2
fi
trainer_start_time=$(awk '{print $22}' "/proc/$trainer_pid/stat")
state_tag=$(printf '%s' "$oss_dest" | sha256sum | cut -c1-16)
state_dir="$state_root/$state_tag"
mkdir -p "$state_dir/uploaded_checkpoints"

trainer_is_alive() {
    [[ -r "/proc/$trainer_pid/stat" ]] || return 1
    [[ $(awk '{print $22}' "/proc/$trainer_pid/stat") == "$trainer_start_time" ]]
}

checkpoint_is_loadable() {
    "$python_bin" - "$1" <<'PY'
import sys
import torch

path = sys.argv[1]
checkpoint = torch.load(path, map_location="cpu", weights_only=False)
if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
    raise SystemExit(f"not a Lightning checkpoint: {path}")
print(
    f"[oss-sync] verified checkpoint {path}: "
    f"global_step={checkpoint.get('global_step', 'unknown')}"
)
PY
}

sync_checkpoints() {
    local checkpoint checkpoint_name digest marker remote_checkpoint sha_upload
    local fingerprint_before fingerprint_after
    local result=0
    [[ -d "$run_dir/checkpoints" ]] || return 0
    while IFS= read -r -d '' checkpoint; do
        checkpoint_name=$(basename "$checkpoint")
        fingerprint_before=$(stat -c '%s:%Y' "$checkpoint")
        digest=$(sha256sum "$checkpoint" | cut -d' ' -f1)
        marker="$state_dir/uploaded_checkpoints/$checkpoint_name.sha256"
        if [[ -f "$marker" ]] && [[ $(<"$marker") == "$digest" ]]; then
            continue
        fi
        if ! checkpoint_is_loadable "$checkpoint"; then
            echo "[oss-sync] incomplete checkpoint; retry later: $checkpoint"
            continue
        fi
        fingerprint_after=$(stat -c '%s:%Y' "$checkpoint")
        if [[ "$fingerprint_before" != "$fingerprint_after" ]]; then
            echo "[oss-sync] checkpoint changed during verification; retry later"
            continue
        fi
        remote_checkpoint="${oss_dest%/}/checkpoints/$checkpoint_name"
        if "$ossutil_bin" cp "$checkpoint" "$remote_checkpoint" \
            --force --parallel "$oss_parallel"; then
            printf '%s\n' "$digest" >"$marker"
            sha_upload="$marker.upload"
            printf '%s  %s\n' "$digest" "$checkpoint_name" >"$sha_upload"
            "$ossutil_bin" cp "$sha_upload" "${remote_checkpoint}.sha256" \
                --force >/dev/null || result=1
            rm -f -- "$sha_upload"
        else
            result=1
        fi
    # Only immutable milestone checkpoints are experiment artifacts. last.ckpt
    # is a mutable local recovery alias and would duplicate the final milestone
    # while delaying uploads over slow links.
    done < <(
        find "$run_dir/checkpoints" -maxdepth 1 -type f \
            -name 'step_*.ckpt' -print0
    )
    return "$result"
}

sync_once() {
    local result=0
    if [[ ! -d "$run_dir" ]]; then
        echo "[oss-sync] waiting for run directory: $run_dir"
        return 0
    fi
    "$ossutil_bin" cp "$run_dir/" "$oss_dest" \
        --recursive --update --jobs 8 --parallel "$oss_parallel" \
        --exclude '*.ckpt' || result=1
    sync_checkpoints || result=1
    return "$result"
}

while trainer_is_alive; do
    sync_once || echo "[oss-sync] upload failed; will retry"
    sleep "$interval_seconds"
done

for attempt in 1 2 3; do
    if sync_once; then
        echo "[oss-sync] final sync completed"
        exit 0
    fi
    echo "[oss-sync] final sync attempt $attempt failed"
    sleep 15
done
exit 1
