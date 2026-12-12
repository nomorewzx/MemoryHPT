#!/usr/bin/env python3
"""Incrementally pack EgoVerse Zarr episodes and publish them to Aliyun OSS.

Each immediate ``*.zarr`` directory is stored as an immutable, content-addressed
tar archive.  A versioned manifest is uploaded first; ``manifests/latest.json``
is replaced last so downloaders never observe a half-published dataset.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import shutil
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

# Keep direct invocation from the repository root working:
# ``python egomimic/scripts/data_upload/upload_zarr_episodes_oss.py ...``.
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from egomimic.utils.oss_zarr_bundle import (  # noqa: E402
    OssRoot,
    OssTransferError,
    OssutilClient,
    archive_suffix,
    create_episode_archive,
    episode_entry_map,
    find_ossutil,
    inspect_episode_tree,
    load_and_validate_manifest,
    make_manifest,
    sha256_file,
    validate_episode_name,
    write_json_atomic,
)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Incrementally upload immediate *.zarr episode directories as "
            "immutable per-episode bundles plus a versioned manifest."
        )
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument(
        "--remote",
        required=True,
        help="Dataset namespace, for example oss://my-bucket/egoverse/swing-v1",
    )
    parser.add_argument(
        "--dataset-name",
        help="Manifest name (defaults to the dataset directory name)",
    )
    parser.add_argument("--episode-glob", default="*.zarr")
    parser.add_argument("--archive-format", choices=("tar.gz", "tar"), default="tar.gz")
    parser.add_argument(
        "--gzip-level",
        type=int,
        choices=range(0, 10),
        default=1,
        metavar="0..9",
        help="gzip compression level; 1 is the fast default",
    )
    parser.add_argument(
        "--workers",
        type=_positive_int,
        default=min(4, os.cpu_count() or 1),
        help="Episodes packed/uploaded concurrently",
    )
    parser.add_argument(
        "--parallel",
        type=_positive_int,
        default=4,
        help="ossutil multipart parts per episode upload",
    )
    parser.add_argument("--bigfile-threshold-mb", type=_positive_int, default=16)
    parser.add_argument("--endpoint")
    parser.add_argument("--config-file", type=Path)
    parser.add_argument("--ossutil", help="Explicit ossutil/ossutil64 executable")
    parser.add_argument(
        "--work-dir",
        type=Path,
        help="Temporary archive directory (defaults to the system temp directory)",
    )
    parser.add_argument(
        "--manifest-output",
        type=Path,
        help="Local manifest copy (default: DATASET_ROOT/.egoverse_oss_manifest.json)",
    )
    parser.add_argument(
        "--allow-replace",
        action="store_true",
        help="Publish a new bundle if an existing episode name changed",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Read the remote manifest and report changes without packing/uploading",
    )
    return parser


def _discover_episodes(dataset_root: Path, pattern: str) -> list[Path]:
    episodes = sorted(
        (path for path in dataset_root.glob(pattern) if path.is_dir()),
        key=lambda path: path.name,
    )
    if not episodes:
        raise ValueError(
            f"No episode directories matched {pattern!r} under {dataset_root}"
        )
    names: set[str] = set()
    for episode in episodes:
        validate_episode_name(episode.name)
        if episode.name in names:
            raise ValueError(f"Duplicate episode name: {episode.name}")
        names.add(episode.name)
    return episodes


def _fetch_manifest(
    client: OssutilClient, remote_root: OssRoot, temporary_dir: Path
) -> dict[str, Any] | None:
    uri = remote_root.join("manifests/latest.json")
    if not client.exists(uri):
        return None
    destination = temporary_dir / "remote-latest.json"
    client.download(uri, destination)
    return load_and_validate_manifest(destination)


def _pack_and_upload(
    *,
    episode: Path,
    client: OssutilClient,
    remote_root: OssRoot,
    temporary_dir: Path,
    checkpoint_root: Path,
    archive_format: str,
    gzip_level: int,
) -> dict[str, Any]:
    suffix = archive_suffix(archive_format)
    archive_path = temporary_dir / f"{episode.name}{suffix}"
    try:
        tree = create_episode_archive(
            episode,
            archive_path,
            archive_format=archive_format,
            gzip_level=gzip_level,
        )
        if tree.tree_sha256 is None:
            raise AssertionError("create_episode_archive did not return a tree hash")
        archive_sha256 = sha256_file(archive_path)
        object_key = f"episodes/{episode.name}/{archive_sha256}{suffix}"
        client.upload(
            archive_path,
            remote_root.join(object_key),
            checkpoint_dir=checkpoint_root / episode.name,
        )
        return {
            "name": episode.name,
            "object_key": object_key,
            "archive_format": archive_format,
            "archive_sha256": archive_sha256,
            "archive_size": archive_path.stat().st_size,
            "tree_sha256": tree.tree_sha256,
            "source_fingerprint": tree.metadata_fingerprint,
            "file_count": tree.file_count,
            "unpacked_size": tree.unpacked_size,
        }
    finally:
        archive_path.unlink(missing_ok=True)


def run(args: argparse.Namespace) -> int:
    dataset_root = args.dataset_root.expanduser().resolve()
    if not dataset_root.is_dir():
        raise ValueError(f"Dataset root is not a directory: {dataset_root}")
    if args.work_dir is not None:
        args.work_dir = args.work_dir.expanduser().resolve()
        args.work_dir.mkdir(parents=True, exist_ok=True)

    remote_root = OssRoot.parse(args.remote)
    dataset_name = args.dataset_name or dataset_root.name
    episodes = _discover_episodes(dataset_root, args.episode_glob)
    executable = find_ossutil(args.ossutil)
    client = OssutilClient(
        executable=executable,
        endpoint=args.endpoint,
        config_file=args.config_file,
        parallel=args.parallel,
        bigfile_threshold=args.bigfile_threshold_mb * 1024 * 1024,
        dry_run=args.dry_run,
    )
    manifest_output = args.manifest_output or (
        dataset_root / ".egoverse_oss_manifest.json"
    )

    temp_root = Path(tempfile.mkdtemp(prefix="egoverse-oss-upload-", dir=args.work_dir))
    archive_root = temp_root / "archives"
    checkpoint_root = temp_root / "checkpoints"
    archive_root.mkdir()
    try:
        previous = _fetch_manifest(client, remote_root, temp_root)
        if previous is not None:
            if previous["dataset_name"] != dataset_name:
                raise ValueError(
                    "Remote manifest dataset_name differs: "
                    f"{previous['dataset_name']!r} != {dataset_name!r}"
                )
            if previous.get("remote_root") != remote_root.uri:
                raise ValueError(
                    "Remote manifest belongs to another namespace: "
                    f"{previous.get('remote_root')!r}"
                )

        old_entries = episode_entry_map(previous)
        new_entries = dict(old_entries)
        upload_paths: list[Path] = []
        metadata_updates = 0

        for index, episode in enumerate(episodes, start=1):
            print(f"[scan {index}/{len(episodes)}] {episode.name}", flush=True)
            cheap_info = inspect_episode_tree(episode, content_hash=False)
            old = old_entries.get(episode.name)
            if old is None:
                upload_paths.append(episode)
                continue
            if old.get("source_fingerprint") == cheap_info.metadata_fingerprint:
                continue

            full_info = inspect_episode_tree(episode, content_hash=True)
            if full_info.tree_sha256 == old["tree_sha256"]:
                refreshed = dict(old)
                refreshed["source_fingerprint"] = full_info.metadata_fingerprint
                refreshed["file_count"] = full_info.file_count
                refreshed["unpacked_size"] = full_info.unpacked_size
                new_entries[episode.name] = refreshed
                metadata_updates += 1
                continue
            if not args.allow_replace:
                raise OssTransferError(
                    f"Episode {episode.name} already exists remotely but its "
                    "content changed. Use --allow-replace to publish a new immutable "
                    "bundle, or rename the episode."
                )
            upload_paths.append(episode)

        print(
            f"Found {len(episodes)} local episodes: {len(upload_paths)} bundle(s) "
            f"to upload, {metadata_updates} metadata refresh(es), "
            f"{len(old_entries)} episode(s) already in the remote manifest.",
            flush=True,
        )
        if args.dry_run:
            for episode in upload_paths:
                action = "replace" if episode.name in old_entries else "add"
                print(f"DRY-RUN: would {action} {episode.name}")
            print("DRY-RUN: no archives or manifests were written")
            return 0

        completed = 0
        lock = threading.Lock()
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=args.workers, thread_name_prefix="oss-upload"
        ) as executor:
            futures = {
                executor.submit(
                    _pack_and_upload,
                    episode=episode,
                    client=client,
                    remote_root=remote_root,
                    temporary_dir=archive_root,
                    checkpoint_root=checkpoint_root,
                    archive_format=args.archive_format,
                    gzip_level=args.gzip_level,
                ): episode
                for episode in upload_paths
            }
            for future in concurrent.futures.as_completed(futures):
                episode = futures[future]
                entry = future.result()
                new_entries[episode.name] = entry
                with lock:
                    completed += 1
                    print(
                        f"[uploaded {completed}/{len(upload_paths)}] "
                        f"{episode.name} ({entry['archive_size'] / 2**20:.1f} MiB)",
                        flush=True,
                    )

        changed = bool(upload_paths or metadata_updates or previous is None)
        if not changed:
            print(
                f"Remote dataset is already current: {previous['manifest_id']}",
                flush=True,
            )
            if not Path(manifest_output).exists():
                write_json_atomic(manifest_output, previous)
            return 0

        manifest = make_manifest(
            dataset_name=dataset_name,
            remote_root=remote_root,
            episodes=list(new_entries.values()),
            previous_manifest_id=(
                None if previous is None else previous["manifest_id"]
            ),
        )
        manifest_path = temp_root / f"{manifest['manifest_id']}.json"
        write_json_atomic(manifest_path, manifest)
        client.upload(
            manifest_path,
            remote_root.join(f"manifests/{manifest['manifest_id']}.json"),
        )
        # Publish the mutable pointer last. All referenced episode objects and the
        # immutable versioned manifest now exist.
        client.upload(manifest_path, remote_root.join("manifests/latest.json"))
        write_json_atomic(manifest_output, manifest)
        print(
            f"Published {manifest['manifest_id']} with "
            f"{manifest['episode_count']} episodes to {remote_root.uri}",
            flush=True,
        )
        print(f"Local manifest: {Path(manifest_output).resolve()}", flush=True)
        return 0
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


def main() -> None:
    parser = build_parser()
    try:
        raise SystemExit(run(parser.parse_args()))
    except (FileNotFoundError, ValueError, OssTransferError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
