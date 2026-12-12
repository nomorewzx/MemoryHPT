from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
UPLOAD_SCRIPT = REPO_ROOT / "egomimic/scripts/data_upload/upload_zarr_episodes_oss.py"
DOWNLOAD_SCRIPT = (
    REPO_ROOT / "egomimic/scripts/data_download/download_zarr_episodes_oss.py"
)


FAKE_OSSUTIL = r"""#!/usr/bin/env python3
import os
import shutil
import sys
from pathlib import Path
from urllib.parse import urlsplit


def local_path(value: str) -> Path:
    parsed = urlsplit(value)
    if parsed.scheme != "oss":
        return Path(value)
    return Path(os.environ["FAKE_OSS_ROOT"]) / parsed.netloc / parsed.path.lstrip("/")


command = sys.argv[1]
if command == "stat":
    target = local_path(sys.argv[2])
    if not target.is_file():
        print("NoSuchKey: object does not exist", file=sys.stderr)
        raise SystemExit(2)
    print(f"Content-Length: {target.stat().st_size}")
elif command == "cp":
    source = local_path(sys.argv[2])
    destination = local_path(sys.argv[3])
    if not source.is_file():
        print("NoSuchKey: object does not exist", file=sys.stderr)
        raise SystemExit(2)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
else:
    print(f"unsupported fake command: {command}", file=sys.stderr)
    raise SystemExit(2)
"""


def _make_episode(root: Path, name: str, marker: bytes) -> Path:
    episode = root / name
    (episode / "data/camera").mkdir(parents=True)
    (episode / ".zgroup").write_text('{"zarr_format": 2}\n', encoding="utf-8")
    (episode / "data/camera/.zarray").write_text(
        '{"chunks": [1], "dtype": "|u1", "shape": [1], "zarr_format": 2}\n',
        encoding="utf-8",
    )
    (episode / "data/camera/0").write_bytes(marker)
    return episode


def _run(command: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )


def _tree_files(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file() and not path.name.startswith(".egoverse_oss_")
    }


def test_incremental_upload_and_download_round_trip(tmp_path: Path) -> None:
    source = tmp_path / "source-dataset"
    source.mkdir()
    _make_episode(source, "episode_000000.zarr", b"first-episode")

    fake_oss_root = tmp_path / "fake-oss"
    fake_ossutil = tmp_path / "ossutil"
    fake_ossutil.write_text(FAKE_OSSUTIL, encoding="utf-8")
    fake_ossutil.chmod(0o755)
    env = {**os.environ, "FAKE_OSS_ROOT": str(fake_oss_root)}
    remote = "oss://unit-test-bucket/datasets/swing"

    base_upload = [
        sys.executable,
        str(UPLOAD_SCRIPT),
        "--dataset-root",
        str(source),
        "--remote",
        remote,
        "--ossutil",
        str(fake_ossutil),
        "--workers",
        "2",
        "--parallel",
        "2",
    ]
    first = _run(base_upload, env)
    assert "with 1 episodes" in first.stdout

    remote_root = fake_oss_root / "unit-test-bucket/datasets/swing"
    first_manifest = json.loads(
        (remote_root / "manifests/latest.json").read_text(encoding="utf-8")
    )
    first_object = first_manifest["episodes"][0]["object_key"]
    assert (remote_root / first_object).is_file()

    _make_episode(source, "episode_000001.zarr", b"second-episode")
    second = _run(base_upload, env)
    assert "with 2 episodes" in second.stdout
    second_manifest = json.loads(
        (remote_root / "manifests/latest.json").read_text(encoding="utf-8")
    )
    assert second_manifest["previous_manifest_id"] == first_manifest["manifest_id"]
    assert {entry["name"] for entry in second_manifest["episodes"]} == {
        "episode_000000.zarr",
        "episode_000001.zarr",
    }
    assert (remote_root / first_object).is_file()
    assert len(list((remote_root / "episodes").rglob("*.tar.gz"))) == 2

    destination = tmp_path / "downloaded-dataset"
    download = _run(
        [
            sys.executable,
            str(DOWNLOAD_SCRIPT),
            "--remote",
            remote,
            "--output-dir",
            str(destination),
            "--ossutil",
            str(fake_ossutil),
            "--workers",
            "2",
            "--parallel",
            "2",
        ],
        env,
    )
    assert "Dataset ready" in download.stdout
    for episode_name in ("episode_000000.zarr", "episode_000001.zarr"):
        assert _tree_files(destination / episode_name) == _tree_files(
            source / episode_name
        )

    resumed = _run(
        [
            sys.executable,
            str(DOWNLOAD_SCRIPT),
            "--remote",
            remote,
            "--output-dir",
            str(destination),
            "--ossutil",
            str(fake_ossutil),
        ],
        env,
    )
    assert "0 to download" in resumed.stdout


def test_upload_refuses_silent_episode_replacement(tmp_path: Path) -> None:
    source = tmp_path / "source-dataset"
    source.mkdir()
    episode = _make_episode(source, "episode_000000.zarr", b"original")
    fake_oss_root = tmp_path / "fake-oss"
    fake_ossutil = tmp_path / "ossutil"
    fake_ossutil.write_text(FAKE_OSSUTIL, encoding="utf-8")
    fake_ossutil.chmod(0o755)
    env = {**os.environ, "FAKE_OSS_ROOT": str(fake_oss_root)}
    command = [
        sys.executable,
        str(UPLOAD_SCRIPT),
        "--dataset-root",
        str(source),
        "--remote",
        "oss://unit-test-bucket/datasets/swing",
        "--ossutil",
        str(fake_ossutil),
    ]
    _run(command, env)
    (episode / "data/camera/0").write_bytes(b"changed")

    failed = subprocess.run(
        command,
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert failed.returncode == 2
    assert "--allow-replace" in failed.stderr
