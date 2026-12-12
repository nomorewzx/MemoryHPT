from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
SYNC_SCRIPT = REPO_ROOT / "egomimic/scripts/data_upload/sync_training_run_oss.sh"

FAKE_OSSUTIL = r"""#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path

log_path = Path(os.environ["FAKE_OSSUTIL_LOG"])
with log_path.open("a", encoding="utf-8") as handle:
    handle.write(json.dumps(sys.argv[1:]) + "\n")
raise SystemExit(0)
"""

FAKE_SUPERVISORCTL = """#!/usr/bin/env bash
echo "$2 EXITED pid 0, uptime 0:00:00"
"""


def _install_fake_commands(tmp_path: Path) -> tuple[Path, Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    ossutil = bin_dir / "ossutil"
    ossutil.write_text(FAKE_OSSUTIL, encoding="utf-8")
    ossutil.chmod(0o755)
    supervisorctl = bin_dir / "supervisorctl"
    supervisorctl.write_text(FAKE_SUPERVISORCTL, encoding="utf-8")
    supervisorctl.chmod(0o755)
    return bin_dir, ossutil


def _run_sync(tmp_path: Path, checkpoint_bytes: bytes | None) -> list[list[str]]:
    run_dir = tmp_path / "run"
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True)
    (run_dir / "train.log").write_text("training\n", encoding="utf-8")
    checkpoint = checkpoint_dir / "step_1.ckpt"
    if checkpoint_bytes is None:
        torch.save({"state_dict": {}, "global_step": 1}, checkpoint)
    else:
        checkpoint.write_bytes(checkpoint_bytes)

    bin_dir, ossutil = _install_fake_commands(tmp_path)
    log_path = tmp_path / "ossutil-calls.jsonl"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "OSSUTIL_BIN": str(ossutil),
        "MEMORYHPT_PYTHON": sys.executable,
        "MEMORYHPT_SYNC_STATE_DIR": str(tmp_path / "sync-state"),
        "FAKE_OSSUTIL_LOG": str(log_path),
    }
    subprocess.run(
        [
            "bash",
            str(SYNC_SCRIPT),
            str(run_dir),
            "oss://unit-test-bucket/training/run-1/",
            "unit-test-trainer",
            "1",
        ],
        cwd=REPO_ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return [json.loads(line) for line in log_path.read_text().splitlines()]


def test_sync_uploads_only_loadable_checkpoints(tmp_path: Path) -> None:
    calls = _run_sync(tmp_path, checkpoint_bytes=None)
    assert any("--exclude" in call and "*.ckpt" in call for call in calls)
    checkpoint_calls = [
        call
        for call in calls
        if any(value.endswith("step_1.ckpt") for value in call)
    ]
    assert len(checkpoint_calls) == 1
    assert checkpoint_calls[0][2].endswith("/checkpoints/step_1.ckpt")


def test_sync_skips_incomplete_checkpoint(tmp_path: Path) -> None:
    calls = _run_sync(tmp_path, checkpoint_bytes=b"not-a-checkpoint")
    assert any("--exclude" in call and "*.ckpt" in call for call in calls)
    assert not any(
        any(value.endswith("step_1.ckpt") for value in call) for call in calls
    )
