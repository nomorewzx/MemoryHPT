#!/usr/bin/env bash

# Wait for a complete History8 step_48000.ckpt, then hand the GPU to the
# current-observation-only relative-joint ablation.

set -euo pipefail

history_program=${HISTORY_PROGRAM:-memoryhpt_pingti_multi_apricot_history8_relative_joint}
current_program=${CURRENT_PROGRAM:-memoryhpt_pingti_multi_apricot_current_only_relative_joint}
current_sync_program=${CURRENT_SYNC_PROGRAM:-memoryhpt_pingti_multi_apricot_current_only_relative_joint_oss_sync}
checkpoint=${HISTORY_48K_CHECKPOINT:-/workspace/MemoryHPT/logs/pingti_hpt/hpt_fm_pingti_multi_apricot_dual_camera_base_history8_camera_only_relative_joint_scratch_equal_swing_epochs_mb16x2_ckpt6k/checkpoints/step_48000.ckpt}
python_bin=${MEMORYHPT_PYTHON:-/venv/main/bin/python}
poll_seconds=${TRANSITION_POLL_SECONDS:-15}

checkpoint_is_complete() {
    "$python_bin" - "$checkpoint" <<'PY'
import sys
import torch

path = sys.argv[1]
try:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
except Exception:
    raise SystemExit(1)
if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
    raise SystemExit(1)
if int(checkpoint.get("global_step", -1)) != 48_000:
    raise SystemExit(1)
print(f"[transition] verified {path}: global_step=48000")
PY
}

if [[ ! -x "$python_bin" ]]; then
    echo "Missing Python runtime: $python_bin" >&2
    exit 2
fi
if [[ ! "$poll_seconds" =~ ^[1-9][0-9]*$ ]]; then
    echo "TRANSITION_POLL_SECONDS must be a positive integer" >&2
    exit 2
fi

echo "[transition] waiting for complete checkpoint: $checkpoint"
while true; do
    history_status=$(supervisorctl status "$history_program" 2>&1 || true)
    echo "[transition] history status: $history_status"

    if [[ -f "$checkpoint" ]] && checkpoint_is_complete; then
        echo "[transition] stopping History8 trainer"
        supervisorctl stop "$history_program"
        echo "[transition] starting Current Only relative-joint trainer"
        supervisorctl start "$current_program"
        supervisorctl start "$current_sync_program"
        supervisorctl status "$history_program" "$current_program" "$current_sync_program"
        echo "[transition] handoff complete"
        exit 0
    fi

    case "$history_status" in
        *RUNNING*|*STARTING*) ;;
        *)
            echo "History8 trainer stopped before a valid step_48000.ckpt appeared" >&2
            exit 1
            ;;
    esac
    sleep "$poll_seconds"
done
