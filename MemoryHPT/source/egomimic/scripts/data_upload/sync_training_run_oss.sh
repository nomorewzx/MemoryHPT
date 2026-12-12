#!/usr/bin/env bash

set -u

if [[ $# -lt 3 || $# -gt 4 ]]; then
    echo "Usage: $0 RUN_DIR OSS_DEST SUPERVISOR_PROGRAM [INTERVAL_SECONDS]" >&2
    exit 2
fi

run_dir=$1
oss_dest=$2
supervisor_program=$3
interval_seconds=${4:-300}
ossutil_bin=${OSSUTIL_BIN:-/usr/local/bin/ossutil}
python_bin=${MEMORYHPT_PYTHON:-/venv/main/bin/python}
state_root=${MEMORYHPT_SYNC_STATE_DIR:-/workspace/.memoryhpt_oss_sync}
oss_parallel=${MEMORYHPT_OSS_PARALLEL:-4}

if [[ ! "$oss_dest" =~ ^oss:// ]]; then
    echo "OSS_DEST must start with oss://" >&2
    exit 2
fi
if [[ ! -x "$ossutil_bin" ]]; then
    echo "ossutil executable not found: $ossutil_bin" >&2
    exit 2
fi
if [[ ! -x "$python_bin" ]]; then
    echo "MemoryHPT Python executable not found: $python_bin" >&2
    exit 2
fi

state_dir="$state_root/$supervisor_program"
mkdir -p "$state_dir/uploaded_checkpoints"

checkpoint_is_loadable() {
    local checkpoint=$1
    "$python_bin" - "$checkpoint" <<'PY'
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
    local checkpoint checkpoint_name digest marker remote_checkpoint
    local fingerprint_before fingerprint_after
    local result=0
    local checkpoint_dir="$run_dir/checkpoints"
    [[ -d "$checkpoint_dir" ]] || return 0

    while IFS= read -r -d '' checkpoint; do
        checkpoint_name=$(basename "$checkpoint")
        fingerprint_before=$(stat -c '%s:%Y' "$checkpoint")
        digest=$(sha256sum "$checkpoint" | cut -d' ' -f1)
        marker="$state_dir/uploaded_checkpoints/$checkpoint_name.sha256"
        if [[ -f "$marker" ]] && [[ $(<"$marker") == "$digest" ]]; then
            continue
        fi
        if ! checkpoint_is_loadable "$checkpoint"; then
            echo "[oss-sync] checkpoint is incomplete; will retry: $checkpoint"
            continue
        fi
        fingerprint_after=$(stat -c '%s:%Y' "$checkpoint")
        if [[ "$fingerprint_before" != "$fingerprint_after" ]]; then
            echo "[oss-sync] checkpoint changed during verification; will retry"
            continue
        fi

        remote_checkpoint="${oss_dest%/}/checkpoints/$checkpoint_name"
        echo "[oss-sync] uploading verified checkpoint -> $remote_checkpoint"
        if "$ossutil_bin" cp "$checkpoint" "$remote_checkpoint" \
            --force \
            --parallel "$oss_parallel"; then
            printf '%s\n' "$digest" >"$marker"
        else
            echo "[oss-sync] checkpoint upload failed; will retry: $checkpoint"
            result=1
        fi
    done < <(find "$checkpoint_dir" -maxdepth 1 -type f -name '*.ckpt' -print0)
    return "$result"
}

sync_once() {
    local result=0
    if [[ ! -d "$run_dir" ]]; then
        echo "[oss-sync] waiting for run directory: $run_dir"
        return 0
    fi

    echo "[oss-sync] syncing $run_dir -> $oss_dest"
    "$ossutil_bin" cp "$run_dir/" "$oss_dest" \
        --recursive \
        --update \
        --jobs 8 \
        --parallel "$oss_parallel" \
        --exclude '*.ckpt' || result=1
    sync_checkpoints || result=1
    return "$result"
}

while true; do
    status=$(supervisorctl status "$supervisor_program" 2>&1 || true)
    echo "[oss-sync] trainer status: $status"

    case "$status" in
        *RUNNING*|*STARTING*)
            sync_once || echo "[oss-sync] upload failed; will retry"
            sleep "$interval_seconds"
            ;;
        *)
            # Upload artifacts one final time after the trainer exits, whether
            # it completed successfully or failed with a useful traceback.
            for attempt in 1 2 3; do
                if sync_once; then
                    echo "[oss-sync] final sync completed"
                    exit 0
                fi
                echo "[oss-sync] final sync attempt $attempt failed"
                sleep 15
            done
            exit 1
            ;;
    esac
done
