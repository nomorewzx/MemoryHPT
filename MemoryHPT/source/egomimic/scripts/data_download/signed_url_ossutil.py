#!/usr/bin/env python3
"""Minimal ossutil-compatible downloader backed by presigned object URLs.

This adapter intentionally implements only the ``cp oss://... LOCAL`` operation
used by ``download_zarr_episodes_oss.py``.  The URL mapping is supplied through
``SIGNED_OSSUTIL_MAP`` so temporary bearer URLs never need to appear in process
arguments or logs.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import urllib.parse
import urllib.request
from pathlib import Path


def _load_mapping() -> dict[str, str]:
    mapping_path = os.environ.get("SIGNED_OSSUTIL_MAP")
    if not mapping_path:
        raise RuntimeError("SIGNED_OSSUTIL_MAP is not set")
    payload = json.loads(Path(mapping_path).read_text())
    if not isinstance(payload, dict) or not payload:
        raise ValueError("signed URL map must be a non-empty JSON object")
    return {str(key): str(value) for key, value in payload.items()}


def _safe_url(value: str) -> str:
    parsed = urllib.parse.urlsplit(value)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("presigned URL must use HTTPS")
    if not parsed.hostname.endswith(".aliyuncs.com"):
        raise ValueError("presigned URL host is not an Aliyun OSS endpoint")
    return value


def _download(source: str, destination: str) -> None:
    if not source.startswith("oss://"):
        raise ValueError("source must be an oss:// URI")
    mapping = _load_mapping()
    try:
        url = _safe_url(mapping[source])
    except KeyError as exc:
        raise KeyError(f"no signed URL for {source}") from exc

    destination_path = Path(destination)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(request, timeout=120) as response:
        with destination_path.open("wb") as output:
            shutil.copyfileobj(response, output, length=8 * 1024 * 1024)


def main() -> int:
    args = sys.argv[1:]
    if len(args) < 3 or args[0] != "cp":
        print(
            "signed_url_ossutil supports only: cp oss://OBJECT LOCAL",
            file=sys.stderr,
        )
        return 2
    try:
        _download(args[1], args[2])
    except Exception as exc:
        print(f"signed URL download failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
