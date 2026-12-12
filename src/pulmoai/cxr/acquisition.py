"""Explicit checksummed acquisition for individually approved dataset files."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

from pulmoai.cxr.data import safe_path
from pulmoai.safety import require_network_access
from pulmoai.tracking import sha256_file
from pulmoai.utils.io import read_json


def _check_url(url: str) -> None:
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Acquisition requires HTTPS links without embedded credentials")


class _HTTPSRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def acquire(plan_path: str, root: str, selected: list[str], *, download: bool = False) -> dict:
    plan = read_json(plan_path)
    for key in ("dataset", "release", "terms_url", "access_basis", "review_date"):
        if not isinstance(plan.get(key), str) or not plan[key].strip():
            raise ValueError(f"Missing acquisition provenance field {key}")
    _check_url(plan["terms_url"])
    if plan.get("authorized") is not True:
        raise ValueError("The plan must record explicit authorization for the selected resource")
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Select one or more distinct file IDs")
    root_path = Path(root)
    prepared = []
    files = []
    destinations = set()
    remaining = 0
    for identity in selected:
        item = plan["files"][identity]
        _check_url(item["url"])
        size, digest = item["size"], item["sha256"]
        if type(size) is not int or size <= 0 or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("Each file requires a positive byte size and SHA-256 checksum")
        destination = safe_path(root_path, item["path"])
        if destination in destinations:
            raise ValueError("Selected downloads must have distinct destinations")
        destinations.add(destination)
        partial = destination.with_name(destination.name + ".part")
        if partial.is_symlink() or destination.is_symlink():
            raise ValueError("Download destinations cannot be symbolic links")
        verified = destination.is_file() and destination.stat().st_size == size
        if verified:
            verified = sha256_file(destination) == digest
        if destination.exists() and not verified:
            raise ValueError("An existing destination differs from the requested asset")
        length = partial.stat().st_size if partial.is_file() else 0
        if length > size or length == size and sha256_file(partial) != digest:
            length = 0
        files.append(
            {
                "id": identity,
                "path": item["path"],
                "bytes": size,
                "verified": verified,
                "resume_bytes": 0 if verified else length,
            }
        )
        if not verified:
            remaining += size - length
            prepared.append((item, destination, partial, length))
    if destinations.intersection(item.with_name(item.name + ".part") for item in destinations):
        raise ValueError("A destination conflicts with another asset's partial download")
    if download and prepared:
        require_network_access("Dataset acquisition")
        root_path.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(root_path).free < remaining:
            raise ValueError("Insufficient disk space for selected assets")
        opener = build_opener(_HTTPSRedirect())
        for item, destination, partial, length in prepared:
            destination.parent.mkdir(parents=True, exist_ok=True)
            _download(opener, item, partial, length)
            partial.replace(destination)
        return acquire(plan_path, root, selected)
    return {
        "dataset": plan["dataset"],
        "release": plan["release"],
        "files": files,
        "remaining_bytes": remaining,
    }


def _download(opener, item: dict, partial: Path, offset: int) -> None:
    from urllib.request import Request

    size = item["size"]
    if offset != size:
        request = Request(item["url"], headers={"Range": f"bytes={offset}-"} if offset else {})
        with opener.open(request, timeout=30) as response:
            status = response.status
            if status == 206:
                expected = f"bytes {offset}-{size - 1}/{size}"
                if not offset or response.headers.get("Content-Range") != expected:
                    raise ValueError("Server returned an unexpected byte range")
            elif status == 200:
                offset = 0
            else:
                raise ValueError(f"Unexpected download status {status}")
            with partial.open("ab" if offset else "wb") as handle:
                while chunk := response.read(1024**2):
                    offset += len(chunk)
                    if offset > size:
                        raise ValueError("Download exceeded its approved size")
                    handle.write(chunk)
    if partial.stat().st_size != size or sha256_file(partial) != item["sha256"]:
        raise ValueError("Download verification failed; a future run can resume or restart")
