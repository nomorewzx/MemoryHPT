#!/usr/bin/env bash

# Destroy this Vast instance only after the 60k Tiny-History8 checkpoint and
# run metadata have been verified on Aliyun OSS. A failed training or upload
# leaves the instance intact for diagnosis.

set -euo pipefail

trainer=${TINY_HPT_TRAINER_PROGRAM:-memoryhpt_pingti_multi_apricot_tiny_history8_relative_joint_60k}
syncer=${TINY_HPT_SYNC_PROGRAM:-memoryhpt_pingti_multi_apricot_tiny_history8_relative_joint_60k_oss_sync}
run_dir=${TINY_HPT_RUN_DIR:-/workspace/MemoryHPT/logs/pingti_hpt/hpt_fm_pingti_multi_apricot_dual_camera_tiny_history8_camera_only_relative_joint_scratch60k_mb16x2_ckpt6k}
checkpoint=${TINY_HPT_FINAL_CHECKPOINT:-${run_dir}/checkpoints/step_60000.ckpt}
oss_dest=${TINY_HPT_OSS_DEST:-oss://egovideozxwang/memoryhpt-training-artifacts/hpt_fm_pingti_multi_apricot_dual_camera_tiny_history8_camera_only_relative_joint_scratch60k_mb16x2_ckpt6k}
python_bin=${MEMORYHPT_PYTHON:-/venv/main/bin/python}
ossutil=${OSSUTIL_BIN:-/usr/local/bin/ossutil}
poll_seconds=${TINY_HPT_FINALIZE_POLL_SECONDS:-60}
target_step=${TINY_HPT_TARGET_STEP:-60000}
sync_state_root=${MEMORYHPT_SYNC_STATE_DIR:-/workspace/.memoryhpt_oss_sync}
checkpoint_name=$(basename "$checkpoint")
upload_marker=${TINY_HPT_UPLOAD_MARKER:-${sync_state_root}/${trainer}/uploaded_checkpoints/${checkpoint_name}.sha256}

require_file() {
    if [[ ! -f "$1" ]]; then
        echo "Missing required local artifact: $1" >&2
        exit 1
    fi
}

if [[ ! "$poll_seconds" =~ ^[1-9][0-9]*$ ]]; then
    echo "TINY_HPT_FINALIZE_POLL_SECONDS must be a positive integer" >&2
    exit 2
fi
if [[ -z "${CONTAINER_ID:-}" || -z "${CONTAINER_API_KEY:-}" ]]; then
    echo "Missing Vast self-management credentials; refusing to destroy" >&2
    exit 2
fi

echo "[finalize] waiting for trainer $trainer"
while true; do
    trainer_status=$(supervisorctl status "$trainer" 2>&1 || true)
    echo "[finalize] trainer status: $trainer_status"
    case "$trainer_status" in
        *RUNNING*|*STARTING*) sleep "$poll_seconds" ;;
        *EXITED*) break ;;
        *)
            echo "Trainer did not exit successfully; instance will be preserved" >&2
            exit 1
            ;;
    esac
done

require_file "$checkpoint"
"$python_bin" - "$checkpoint" "$target_step" <<'PY'
import sys
import torch

path = sys.argv[1]
target_step = int(sys.argv[2])
checkpoint = torch.load(path, map_location="cpu", weights_only=False)
if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
    raise SystemExit(f"Not a Lightning checkpoint: {path}")
if int(checkpoint.get("global_step", -1)) != target_step:
    raise SystemExit(
        f"Unexpected global_step={checkpoint.get('global_step')} in {path}"
    )
print(f"[finalize] verified local checkpoint: {path}, global_step={target_step}")
PY

echo "[finalize] waiting for final OSS sync"
while true; do
    sync_status=$(supervisorctl status "$syncer" 2>&1 || true)
    echo "[finalize] sync status: $sync_status"
    case "$sync_status" in
        *RUNNING*|*STARTING*) sleep "$poll_seconds" ;;
        *EXITED*) break ;;
        *)
            echo "OSS sync did not exit successfully; instance will be preserved" >&2
            exit 1
            ;;
    esac
done

require_file "$run_dir/.hydra/config.yaml"
require_file "$run_dir/supervisor.log"
local_size=$(stat -c '%s' "$checkpoint")
local_sha256=$(sha256sum "$checkpoint" | cut -d' ' -f1)
require_file "$upload_marker"
uploaded_sha256=$(<"$upload_marker")
if [[ "$uploaded_sha256" != "$local_sha256" ]]; then
    echo "OSS upload marker mismatch: local=$local_sha256 marker=$uploaded_sha256" >&2
    exit 1
fi
remote_checkpoint="${oss_dest%/}/checkpoints/${checkpoint_name}"
remote_stat=$("$ossutil" stat "$remote_checkpoint")
remote_size=$(printf '%s\n' "$remote_stat" | awk -F': ' '/Content-Length/{print $2; exit}' | tr -d '\r')
if [[ "$remote_size" != "$local_size" ]]; then
    echo "OSS checkpoint size mismatch: local=$local_size remote=$remote_size" >&2
    exit 1
fi

"$ossutil" stat "${oss_dest%/}/.hydra/config.yaml" >/dev/null
"$ossutil" stat "${oss_dest%/}/supervisor.log" >/dev/null
checksum_file=$(mktemp "/tmp/tiny-history8-step${target_step}.XXXXXX.sha256")
trap 'rm -f -- "$checksum_file"' EXIT
printf '%s  %s\n' "$local_sha256" "$checkpoint_name" >"$checksum_file"
"$ossutil" cp \
    "$checksum_file" \
    "${remote_checkpoint}.sha256" \
    --force
"$ossutil" stat "${remote_checkpoint}.sha256" >/dev/null

echo "[finalize] OSS verified: size=$remote_size sha256=$local_sha256"
echo "[finalize] destroying Vast instance $CONTAINER_ID"
vastai destroy instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY"
