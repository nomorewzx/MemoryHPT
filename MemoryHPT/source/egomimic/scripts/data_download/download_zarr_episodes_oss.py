#!/usr/bin/env python3
"""Download a manifest-defined EgoVerse Zarr dataset from Aliyun OSS."""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import shutil
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

# Keep direct invocation from the repository root working:
# ``python egomimic/scripts/data_download/download_zarr_episodes_oss.py ...``.
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from egomimic.utils.oss_zarr_bundle import (  # noqa: E402
    STATE_SCHEMA_VERSION,
    OssRoot,
    OssTransferError,
    OssutilClient,
    archive_suffix,
    compact_utc_now,
    find_ossutil,
    inspect_episode_tree,
    load_and_validate_manifest,
    load_sync_state,
    safe_extract_episode_archive,
    sha256_file,
    validate_episode_name,
    validate_extracted_episode,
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
            "Download, verify, and atomically extract a per-episode EgoVerse "
            "Zarr dataset published by upload_zarr_episodes_oss.py."
        )
    )
    parser.add_argument(
        "--remote",
        required=True,
        help="Dataset namespace, for example oss://my-bucket/egoverse/swing-v1",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--manifest-key",
        default="manifests/latest.json",
        help="Use an immutable manifests/<id>.json key for a reproducible snapshot",
    )
    parser.add_argument(
        "--episode",
        action="append",
        dest="episodes",
        help="Download only this exact episode name; may be repeated",
    )
    parser.add_argument(
        "--workers",
        type=_positive_int,
        default=min(8, os.cpu_count() or 1),
        help="Episode downloads/extractions running concurrently",
    )
    parser.add_argument(
        "--parallel",
        type=_positive_int,
        default=4,
        help="ossutil multipart parts per episode download",
    )
    parser.add_argument("--bigfile-threshold-mb", type=_positive_int, default=16)
    parser.add_argument("--endpoint")
    parser.add_argument("--config-file", type=Path)
    parser.add_argument("--ossutil", help="Explicit ossutil/ossutil64 executable")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help="Archive/checkpoint cache (default: OUTPUT/.egoverse_oss_cache)",
    )
    parser.add_argument(
        "--keep-archives",
        action="store_true",
        help="Keep verified episode archives after successful extraction",
    )
    parser.add_argument(
        "--replace-existing",
        action="store_true",
        help=(
            "Replace a conflicting local episode; the old directory is moved "
            "under OUTPUT/.egoverse_replaced instead of deleted"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch the manifest and report actions without downloading bundles",
    )
    return parser


def _fetch_manifest(
    client: OssutilClient,
    remote_root: OssRoot,
    manifest_key: str,
    temporary_dir: Path,
) -> dict[str, Any]:
    destination = temporary_dir / "manifest.json"
    if not client.download(
        remote_root.join(manifest_key), destination, allow_missing=True
    ):
        raise OssTransferError(
            f"Manifest does not exist: {remote_root.join(manifest_key)}"
        )
    manifest = load_and_validate_manifest(destination)
    if manifest.get("remote_root") != remote_root.uri:
        raise ValueError(
            "Manifest belongs to another OSS namespace: "
            f"{manifest.get('remote_root')!r}"
        )
    return manifest


def _verified_cache_archive(
    *,
    entry: dict[str, Any],
    client: OssutilClient,
    remote_root: OssRoot,
    cache_dir: Path,
    checkpoint_dir: Path,
) -> Path:
    suffix = archive_suffix(entry["archive_format"])
    archive = cache_dir / f"{entry['archive_sha256']}{suffix}"
    expected_size = entry["archive_size"]
    if archive.is_file():
        if (
            archive.stat().st_size == expected_size
            and sha256_file(archive) == entry["archive_sha256"]
        ):
            return archive
        archive.unlink()

    partial = archive.with_name(archive.name + ".partial")
    partial.unlink(missing_ok=True)
    client.download(
        remote_root.join(entry["object_key"]),
        partial,
        checkpoint_dir=checkpoint_dir / entry["name"],
    )
    if partial.stat().st_size != expected_size:
        partial.unlink(missing_ok=True)
        raise OssTransferError(
            f"Downloaded {entry['name']} archive size mismatch: "
            f"{partial.stat().st_size if partial.exists() else 'invalid'} != "
            f"{expected_size}"
        )
    actual_sha256 = sha256_file(partial)
    if actual_sha256 != entry["archive_sha256"]:
        partial.unlink(missing_ok=True)
        raise OssTransferError(
            f"Downloaded {entry['name']} archive hash mismatch: "
            f"{actual_sha256} != {entry['archive_sha256']}"
        )
    os.replace(partial, archive)
    return archive


def _download_and_install(
    *,
    entry: dict[str, Any],
    client: OssutilClient,
    remote_root: OssRoot,
    output_dir: Path,
    cache_dir: Path,
    checkpoint_dir: Path,
    staging_root: Path,
    replaced_root: Path,
    replace_existing: bool,
    keep_archives: bool,
) -> tuple[str, Path | None]:
    name = entry["name"]
    archive = _verified_cache_archive(
        entry=entry,
        client=client,
        remote_root=remote_root,
        cache_dir=cache_dir,
        checkpoint_dir=checkpoint_dir,
    )
    staging_dir = staging_root / f"{name}.{uuid.uuid4().hex}"
    backup: Path | None = None
    try:
        extracted = safe_extract_episode_archive(
            archive, staging_dir, expected_episode_name=name
        )
        validate_extracted_episode(extracted, entry)
        destination = output_dir / name
        if destination.exists():
            if not replace_existing:
                raise OssTransferError(
                    f"Local episode appeared during sync and differs: {destination}"
                )
            replaced_root.mkdir(parents=True, exist_ok=True)
            backup = replaced_root / (
                f"{name}.{compact_utc_now()}.{uuid.uuid4().hex[:8]}"
            )
            os.replace(destination, backup)
        try:
            os.replace(extracted, destination)
        except BaseException:
            if backup is not None and backup.exists() and not destination.exists():
                os.replace(backup, destination)
                backup = None
            raise
        return name, backup
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)
        if not keep_archives:
            archive.unlink(missing_ok=True)


def _state_entry(entry: dict[str, Any], manifest_id: str) -> dict[str, Any]:
    return {
        "manifest_id": manifest_id,
        "archive_sha256": entry["archive_sha256"],
        "tree_sha256": entry["tree_sha256"],
    }


def run(args: argparse.Namespace) -> int:
    remote_root = OssRoot.parse(args.remote)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = (
        args.cache_dir.expanduser().resolve()
        if args.cache_dir
        else output_dir / ".egoverse_oss_cache"
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = cache_dir / "checkpoints"
    staging_root = output_dir / ".egoverse_staging"
    replaced_root = output_dir / ".egoverse_replaced"
    staging_root.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / ".egoverse_oss_state.json"

    client = OssutilClient(
        executable=find_ossutil(args.ossutil),
        endpoint=args.endpoint,
        config_file=args.config_file,
        parallel=args.parallel,
        bigfile_threshold=args.bigfile_threshold_mb * 1024 * 1024,
        dry_run=False,
    )
    with tempfile.TemporaryDirectory(prefix="egoverse-oss-manifest-") as temp:
        manifest = _fetch_manifest(client, remote_root, args.manifest_key, Path(temp))

    entries = manifest["episodes"]
    if args.episodes:
        requested = set(args.episodes)
        for name in requested:
            validate_episode_name(name)
        available = {entry["name"] for entry in entries}
        missing = sorted(requested - available)
        if missing:
            raise ValueError(
                "Requested episode(s) absent from manifest: " + ", ".join(missing)
            )
        entries = [entry for entry in entries if entry["name"] in requested]

    state = load_sync_state(state_path)
    state_episodes: dict[str, Any] = state["episodes"]
    pending: list[dict[str, Any]] = []
    adopted = 0
    skipped = 0
    for index, entry in enumerate(entries, start=1):
        name = entry["name"]
        destination = output_dir / name
        recorded = state_episodes.get(name)
        if (
            destination.is_dir()
            and isinstance(recorded, dict)
            and recorded.get("archive_sha256") == entry["archive_sha256"]
        ):
            skipped += 1
            continue
        if destination.exists():
            if not destination.is_dir():
                raise OssTransferError(
                    f"Episode destination exists but is not a directory: {destination}"
                )
            print(f"[verify {index}/{len(entries)}] existing {name}", flush=True)
            local = inspect_episode_tree(destination, content_hash=True)
            if local.tree_sha256 == entry["tree_sha256"]:
                state_episodes[name] = _state_entry(entry, manifest["manifest_id"])
                adopted += 1
                continue
            if not args.replace_existing:
                raise OssTransferError(
                    f"Local episode conflicts with manifest: {destination}. "
                    "Use --replace-existing to preserve it under "
                    ".egoverse_replaced and install the manifest version."
                )
        pending.append(entry)

    print(
        f"Manifest {manifest['manifest_id']}: {len(entries)} selected episode(s), "
        f"{len(pending)} to download, {skipped} already synced, "
        f"{adopted} existing episode(s) verified and adopted.",
        flush=True,
    )
    if args.dry_run:
        for entry in pending:
            action = "replace" if (output_dir / entry["name"]).exists() else "add"
            print(
                f"DRY-RUN: would {action} {entry['name']} "
                f"({entry['archive_size'] / 2**20:.1f} MiB)"
            )
        print("DRY-RUN: no episode archives were downloaded or extracted")
        return 0

    failures: list[tuple[str, BaseException]] = []
    completed = 0
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=args.workers, thread_name_prefix="oss-download"
    ) as executor:
        futures = {
            executor.submit(
                _download_and_install,
                entry=entry,
                client=client,
                remote_root=remote_root,
                output_dir=output_dir,
                cache_dir=cache_dir,
                checkpoint_dir=checkpoint_dir,
                staging_root=staging_root,
                replaced_root=replaced_root,
                replace_existing=args.replace_existing,
                keep_archives=args.keep_archives,
            ): entry
            for entry in pending
        }
        for future in concurrent.futures.as_completed(futures):
            entry = futures[future]
            try:
                name, backup = future.result()
            except BaseException as exc:
                failures.append((entry["name"], exc))
                print(f"[failed] {entry['name']}: {exc}", file=sys.stderr)
                continue
            state_episodes[name] = _state_entry(entry, manifest["manifest_id"])
            completed += 1
            backup_note = f"; old copy: {backup}" if backup is not None else ""
            print(
                f"[installed {completed}/{len(pending)}] {name}{backup_note}",
                flush=True,
            )

    state.update(
        {
            "schema_version": STATE_SCHEMA_VERSION,
            "dataset_name": manifest["dataset_name"],
            "remote_root": remote_root.uri,
            "last_manifest_id": manifest["manifest_id"],
            "episodes": state_episodes,
        }
    )
    write_json_atomic(state_path, state)
    if failures:
        names = ", ".join(name for name, _ in failures)
        raise OssTransferError(
            f"{len(failures)} episode(s) failed: {names}. Successful episodes and "
            "sync state were retained; rerun the same command to resume."
        )

    print(
        f"Dataset ready at {output_dir} ({len(entries)} selected episodes, "
        f"manifest {manifest['manifest_id']})",
        flush=True,
    )
    return 0


def main() -> None:
    parser = build_parser()
    try:
        raise SystemExit(run(parser.parse_args()))
    except (FileNotFoundError, ValueError, OssTransferError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
