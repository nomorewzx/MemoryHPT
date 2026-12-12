"""Shared utilities for manifest-driven Zarr episode transfer through OSS.

The transfer unit is one immutable ``*.zarr`` episode directory packed into a
portable tar archive.  Archives are addressed by their SHA-256 digest while a
versioned JSON manifest describes the dataset snapshot.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable
from urllib.parse import urlsplit

MANIFEST_SCHEMA_VERSION = 1
STATE_SCHEMA_VERSION = 1
EPISODE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.zarr$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class OssTransferError(RuntimeError):
    """Raised when an ossutil command or bundle validation fails."""


@dataclass(frozen=True)
class OssRoot:
    bucket: str
    prefix: str

    @classmethod
    def parse(cls, value: str) -> "OssRoot":
        parsed = urlsplit(value)
        if parsed.scheme != "oss" or not parsed.netloc:
            raise ValueError(
                f"Expected an OSS root like oss://bucket/prefix, got {value!r}"
            )
        if parsed.query or parsed.fragment:
            raise ValueError("OSS roots must not contain query strings or fragments")
        prefix = parsed.path.strip("/")
        _validate_relative_object_key(prefix, allow_empty=True)
        return cls(bucket=parsed.netloc, prefix=prefix)

    @property
    def uri(self) -> str:
        suffix = f"/{self.prefix}" if self.prefix else ""
        return f"oss://{self.bucket}{suffix}"

    def join(self, *parts: str) -> str:
        cleaned = [self.prefix] if self.prefix else []
        for part in parts:
            part = str(part).strip("/")
            _validate_relative_object_key(part)
            cleaned.append(part)
        return f"oss://{self.bucket}/{'/'.join(cleaned)}"


@dataclass(frozen=True)
class TreeInfo:
    file_count: int
    unpacked_size: int
    metadata_fingerprint: str
    tree_sha256: str | None = None


def utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def compact_utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _validate_relative_object_key(value: str, *, allow_empty: bool = False) -> None:
    if not value:
        if allow_empty:
            return
        raise ValueError("OSS object key must not be empty")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"Unsafe OSS object key: {value!r}")


def validate_episode_name(name: str) -> None:
    if not EPISODE_NAME_RE.fullmatch(name):
        raise ValueError(
            "Episode directory names must end in .zarr and contain only "
            f"letters, digits, '.', '_' or '-': {name!r}"
        )


def find_ossutil(explicit_path: str | None = None) -> str:
    if explicit_path:
        resolved = Path(explicit_path).expanduser()
        if not resolved.is_file():
            raise FileNotFoundError(f"ossutil executable not found: {resolved}")
        return str(resolved)
    for candidate in ("ossutil", "ossutil64"):
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    raise FileNotFoundError(
        "Could not find ossutil or ossutil64 on PATH. Install and configure "
        "the Aliyun OSS CLI, or pass --ossutil explicitly."
    )


class OssutilClient:
    """Small, credential-agnostic wrapper around ossutil v1/v2 ``cp``/``stat``."""

    _MISSING_MARKERS = (
        "nosuchkey",
        "statuscode=404",
        "status code: 404",
        "objectnotexist",
        "object does not exist",
        "the specified key does not exist",
    )

    def __init__(
        self,
        *,
        executable: str,
        endpoint: str | None = None,
        config_file: Path | None = None,
        parallel: int = 4,
        bigfile_threshold: int = 16 * 1024 * 1024,
        dry_run: bool = False,
    ) -> None:
        self.executable = executable
        self.endpoint = endpoint
        self.config_file = (
            None if config_file is None else Path(config_file).expanduser()
        )
        self.parallel = int(parallel)
        self.bigfile_threshold = int(bigfile_threshold)
        self.dry_run = bool(dry_run)
        if self.parallel < 1:
            raise ValueError("parallel must be positive")
        if self.bigfile_threshold < 1:
            raise ValueError("bigfile_threshold must be positive")

    def _common_options(self) -> list[str]:
        options: list[str] = []
        if self.endpoint:
            options.extend(["-e", self.endpoint])
        if self.config_file:
            options.extend(["-c", str(self.config_file)])
        return options

    def _run(
        self,
        command: list[str],
        *,
        allow_missing: bool = False,
        simulate_when_dry_run: bool = False,
    ) -> subprocess.CompletedProcess[str] | None:
        if self.dry_run and simulate_when_dry_run:
            print("DRY-RUN:", _shell_join(command), flush=True)
            return None
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode == 0:
            return completed
        output = f"{completed.stdout}\n{completed.stderr}".lower()
        if allow_missing and any(marker in output for marker in self._MISSING_MARKERS):
            return None
        raise OssTransferError(
            "ossutil command failed with return code "
            f"{completed.returncode}: {_shell_join(command)}\n"
            f"{completed.stderr.strip()}"
        )

    def exists(self, remote_uri: str) -> bool:
        command = [self.executable, "stat", remote_uri, *self._common_options()]
        completed = self._run(command, allow_missing=True)
        return completed is not None

    def download(
        self,
        remote_uri: str,
        destination: Path,
        *,
        checkpoint_dir: Path | None = None,
        allow_missing: bool = False,
    ) -> bool:
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        command = [
            self.executable,
            "cp",
            remote_uri,
            str(destination),
            "-f",
            "--bigfile-threshold",
            str(self.bigfile_threshold),
            "--parallel",
            str(self.parallel),
        ]
        if checkpoint_dir is not None:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            command.extend(["--checkpoint-dir", str(checkpoint_dir)])
        command.extend(self._common_options())
        completed = self._run(command, allow_missing=allow_missing)
        return completed is not None

    def upload(
        self,
        source: Path,
        remote_uri: str,
        *,
        checkpoint_dir: Path | None = None,
    ) -> None:
        source = Path(source)
        if not source.is_file():
            raise FileNotFoundError(source)
        command = [
            self.executable,
            "cp",
            str(source),
            remote_uri,
            "-f",
            "--bigfile-threshold",
            str(self.bigfile_threshold),
            "--parallel",
            str(self.parallel),
        ]
        if checkpoint_dir is not None:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            command.extend(["--checkpoint-dir", str(checkpoint_dir)])
        command.extend(self._common_options())
        self._run(command, simulate_when_dry_run=True)


def _shell_join(command: Iterable[str]) -> str:
    import shlex

    return shlex.join(list(command))


def sha256_file(path: Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _episode_files(episode_dir: Path) -> list[Path]:
    episode_dir = Path(episode_dir)
    validate_episode_name(episode_dir.name)
    if not episode_dir.is_dir():
        raise ValueError(f"Episode is not a directory: {episode_dir}")
    paths = sorted(episode_dir.rglob("*"), key=lambda path: path.as_posix())
    for path in paths:
        if path.is_symlink():
            raise ValueError(f"Episode bundles do not allow symlinks: {path}")
        if not path.is_dir() and not path.is_file():
            raise ValueError(f"Unsupported filesystem entry in episode: {path}")
    return paths


def inspect_episode_tree(
    episode_dir: Path,
    *,
    content_hash: bool = False,
) -> TreeInfo:
    episode_dir = Path(episode_dir)
    paths = _episode_files(episode_dir)
    metadata_digest = hashlib.sha256()
    tree_digest = hashlib.sha256() if content_hash else None
    file_count = 0
    unpacked_size = 0

    for path in paths:
        if path.is_dir():
            continue
        relative = path.relative_to(episode_dir).as_posix()
        stat = path.stat()
        file_count += 1
        unpacked_size += stat.st_size
        metadata_record = (f"{relative}\0{stat.st_size}\0{stat.st_mtime_ns}\n").encode(
            "utf-8"
        )
        metadata_digest.update(metadata_record)
        if tree_digest is not None:
            tree_digest.update(f"{relative}\0{stat.st_size}\0".encode("utf-8"))
            with path.open("rb") as handle:
                while chunk := handle.read(8 * 1024 * 1024):
                    tree_digest.update(chunk)
            tree_digest.update(b"\n")

    return TreeInfo(
        file_count=file_count,
        unpacked_size=unpacked_size,
        metadata_fingerprint=metadata_digest.hexdigest(),
        tree_sha256=None if tree_digest is None else tree_digest.hexdigest(),
    )


def archive_suffix(archive_format: str) -> str:
    if archive_format == "tar.gz":
        return ".tar.gz"
    if archive_format == "tar":
        return ".tar"
    raise ValueError(f"Unsupported archive format: {archive_format!r}")


def create_episode_archive(
    episode_dir: Path,
    output_path: Path,
    *,
    archive_format: str = "tar.gz",
    gzip_level: int = 1,
) -> TreeInfo:
    """Create a deterministic-layout episode archive and return source metadata."""

    episode_dir = Path(episode_dir).resolve()
    output_path = Path(output_path)
    if not 0 <= gzip_level <= 9:
        raise ValueError("gzip_level must be between 0 and 9")
    expected_suffix = archive_suffix(archive_format)
    if not output_path.name.endswith(expected_suffix):
        raise ValueError(f"Archive path must end in {expected_suffix!r}: {output_path}")

    paths = _episode_files(episode_dir)
    before = inspect_episode_tree(episode_dir, content_hash=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.name + ".partial")
    temporary_path.unlink(missing_ok=True)

    def add_entries(tf: tarfile.TarFile) -> None:
        root_info = tarfile.TarInfo(episode_dir.name)
        root_info.type = tarfile.DIRTYPE
        root_info.mode = 0o755
        root_info.mtime = 0
        tf.addfile(root_info)
        for path in paths:
            relative = path.relative_to(episode_dir).as_posix()
            archive_name = f"{episode_dir.name}/{relative}"
            info = tarfile.TarInfo(archive_name)
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.mtime = 0
            if path.is_dir():
                info.type = tarfile.DIRTYPE
                info.mode = 0o755
                tf.addfile(info)
            else:
                info.type = tarfile.REGTYPE
                info.mode = 0o644
                info.size = path.stat().st_size
                with path.open("rb") as handle:
                    tf.addfile(info, handle)

    try:
        if archive_format == "tar.gz":
            with temporary_path.open("wb") as raw_handle:
                with gzip.GzipFile(
                    filename="",
                    mode="wb",
                    compresslevel=gzip_level,
                    fileobj=raw_handle,
                    mtime=0,
                ) as gzip_handle:
                    with tarfile.open(
                        fileobj=gzip_handle,
                        mode="w|",
                        format=tarfile.PAX_FORMAT,
                    ) as tf:
                        add_entries(tf)
        else:
            with tarfile.open(
                temporary_path,
                mode="w",
                format=tarfile.PAX_FORMAT,
            ) as tf:
                add_entries(tf)

        after = inspect_episode_tree(episode_dir, content_hash=False)
        if (
            before.file_count != after.file_count
            or before.unpacked_size != after.unpacked_size
            or before.metadata_fingerprint != after.metadata_fingerprint
        ):
            raise OssTransferError(
                f"Episode changed while it was being archived: {episode_dir}"
            )
        os.replace(temporary_path, output_path)
        return before
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def safe_extract_episode_archive(
    archive_path: Path,
    staging_dir: Path,
    *,
    expected_episode_name: str,
) -> Path:
    """Extract a trusted-hash archive after rejecting traversal and link entries."""

    validate_episode_name(expected_episode_name)
    archive_path = Path(archive_path)
    staging_dir = Path(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=False)

    try:
        with tarfile.open(archive_path, mode="r:*") as tf:
            members = tf.getmembers()
            if not members:
                raise OssTransferError(f"Archive is empty: {archive_path}")
            for member in members:
                member_path = PurePosixPath(member.name)
                if (
                    member_path.is_absolute()
                    or any(part in {"", ".", ".."} for part in member_path.parts)
                    or not member_path.parts
                    or member_path.parts[0] != expected_episode_name
                ):
                    raise OssTransferError(
                        f"Unsafe or unexpected archive member: {member.name!r}"
                    )
                if member.issym() or member.islnk() or member.isdev():
                    raise OssTransferError(
                        f"Archive links/devices are not allowed: {member.name!r}"
                    )
                if not member.isdir() and not member.isfile():
                    raise OssTransferError(
                        f"Unsupported archive member type: {member.name!r}"
                    )
            tf.extractall(staging_dir, members=members)

        extracted = staging_dir / expected_episode_name
        if not extracted.is_dir():
            raise OssTransferError(f"Archive did not contain {expected_episode_name!r}")
        return extracted
    except BaseException:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read JSON file {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def validate_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported manifest schema_version: {manifest.get('schema_version')!r}"
        )
    if not isinstance(manifest.get("dataset_name"), str):
        raise ValueError("Manifest dataset_name must be a string")
    if not isinstance(manifest.get("manifest_id"), str):
        raise ValueError("Manifest manifest_id must be a string")
    episodes = manifest.get("episodes")
    if not isinstance(episodes, list):
        raise ValueError("Manifest episodes must be a list")

    seen: set[str] = set()
    for entry in episodes:
        if not isinstance(entry, dict):
            raise ValueError("Every manifest episode must be an object")
        name = entry.get("name")
        if not isinstance(name, str):
            raise ValueError("Manifest episode name must be a string")
        validate_episode_name(name)
        if name in seen:
            raise ValueError(f"Duplicate episode in manifest: {name}")
        seen.add(name)
        object_key = entry.get("object_key")
        if not isinstance(object_key, str):
            raise ValueError(f"Episode {name} is missing object_key")
        _validate_relative_object_key(object_key)
        archive_sha256 = entry.get("archive_sha256")
        tree_sha256 = entry.get("tree_sha256")
        if not isinstance(archive_sha256, str) or not SHA256_RE.fullmatch(
            archive_sha256
        ):
            raise ValueError(f"Episode {name} has an invalid archive_sha256")
        if not isinstance(tree_sha256, str) or not SHA256_RE.fullmatch(tree_sha256):
            raise ValueError(f"Episode {name} has an invalid tree_sha256")
        archive_format = entry.get("archive_format")
        archive_suffix(str(archive_format))
        for numeric_key in ("archive_size", "file_count", "unpacked_size"):
            numeric_value = entry.get(numeric_key)
            if not isinstance(numeric_value, int) or numeric_value < 0:
                raise ValueError(f"Episode {name} has invalid {numeric_key}")
    if manifest.get("episode_count") != len(episodes):
        raise ValueError("Manifest episode_count does not match episodes")
    return manifest


def manifest_bytes(manifest: dict[str, Any]) -> bytes:
    return (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")


def make_manifest(
    *,
    dataset_name: str,
    remote_root: OssRoot,
    episodes: list[dict[str, Any]],
    previous_manifest_id: str | None,
) -> dict[str, Any]:
    created_at = utc_now()
    sorted_episodes = sorted(episodes, key=lambda entry: entry["name"])
    seed = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "dataset_name": dataset_name,
        "created_at": created_at,
        "remote_root": remote_root.uri,
        "previous_manifest_id": previous_manifest_id,
        "episode_count": len(sorted_episodes),
        "episodes": sorted_episodes,
    }
    digest = hashlib.sha256(manifest_bytes(seed)).hexdigest()
    manifest = {
        **seed,
        "manifest_id": f"{compact_utc_now()}-{digest[:12]}",
    }
    return validate_manifest(manifest)


def load_and_validate_manifest(path: Path) -> dict[str, Any]:
    return validate_manifest(load_json(path))


def episode_entry_map(manifest: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if manifest is None:
        return {}
    return {entry["name"]: entry for entry in manifest["episodes"]}


def load_sync_state(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {
            "schema_version": STATE_SCHEMA_VERSION,
            "episodes": {},
        }
    state = load_json(path)
    if state.get("schema_version") != STATE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported local sync state schema: {state.get('schema_version')!r}"
        )
    if not isinstance(state.get("episodes"), dict):
        raise ValueError("Local sync state episodes must be an object")
    return state


def validate_extracted_episode(
    episode_dir: Path,
    entry: dict[str, Any],
) -> None:
    info = inspect_episode_tree(episode_dir, content_hash=True)
    if info.file_count != entry["file_count"]:
        raise OssTransferError(
            f"Extracted {entry['name']} file count mismatch: "
            f"{info.file_count} != {entry['file_count']}"
        )
    if info.unpacked_size != entry["unpacked_size"]:
        raise OssTransferError(
            f"Extracted {entry['name']} byte size mismatch: "
            f"{info.unpacked_size} != {entry['unpacked_size']}"
        )
    if info.tree_sha256 != entry["tree_sha256"]:
        raise OssTransferError(
            f"Extracted {entry['name']} content hash mismatch: "
            f"{info.tree_sha256} != {entry['tree_sha256']}"
        )
