"""Files the server hands to the user by link instead of through the model's context.

An artifact is a folder of files under a random id, e.g. a report and its graphs, or the raw
readings of a period. Only the id and the file names inside it are ever exposed:

- The id is 128 bits from `secrets`, so it cannot be guessed; the link is the only access.
- A manifest lists the files and the creation time. `resolve` serves only listed files, so a
  stray file in the folder, the manifest itself, or a path outside the folder is never served.
- An artifact expires `retention` after it was created. `resolve` enforces that on its own, and
  `cleanup` (also run by every `create`) deletes the expired folders.
- A folder is built under a temporary name and renamed, so a half-written artifact is never visible.
"""
# Standard libraries
import json
import logging
import os
import re
import secrets
import shutil
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_RETENTION = timedelta(days=15)
MANIFEST = ".manifest.json"
TEMP_PREFIX = ".tmp-"

ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{22}$")                       # what token_urlsafe(16) produces
NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")       # a plain file name, never a path
HOST_PATTERN = re.compile(r"^(\[[0-9A-Fa-f:.]+\]|[A-Za-z0-9.-]+)(:[0-9]{1,5})?$")


def create(artifacts_dir, files, retention=DEFAULT_RETENTION, now=datetime.now):
    """Store `files` as a new artifact and return {'id', 'files', 'expires'}.

    `files` maps a file name to its content: bytes or str are written, a Path is copied.
    Names must pass `safe_name`'s rules or ValueError is raised and nothing is stored.
    """
    if not files:
        raise ValueError("An artifact needs at least one file")
    for name in files:
        if not NAME_PATTERN.match(name):
            raise ValueError(f"Not a plain file name: {name!r}")
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    cleanup(artifacts_dir, retention, now)

    moment = now()
    artifact_id = secrets.token_urlsafe(16)
    temp = Path(tempfile.mkdtemp(prefix=TEMP_PREFIX, dir=artifacts_dir))
    try:
        for name, content in files.items():
            if isinstance(content, Path):
                shutil.copyfile(content, temp / name)
            else:
                (temp / name).write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
        manifest = {"created": moment.isoformat(), "files": sorted(files)}
        (temp / MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
        os.rename(temp, artifacts_dir / artifact_id)
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    return {"id": artifact_id, "files": sorted(files), "expires": (moment + retention).isoformat()}


def resolve(artifacts_dir, artifact_id, name, retention=DEFAULT_RETENTION, now=datetime.now):
    """Return the Path of a servable file, or None if there is none (unknown, expired, unlisted, unsafe)."""
    if not ID_PATTERN.match(artifact_id or "") or not NAME_PATTERN.match(name or ""):
        return None
    folder = Path(artifacts_dir) / artifact_id
    manifest = __read_manifest(folder)
    if manifest is None or name not in manifest["files"] or __expired(manifest, retention, now()):
        return None
    path = folder / name
    return path if path.is_file() and not path.is_symlink() else None


def cleanup(artifacts_dir, retention=DEFAULT_RETENTION, now=datetime.now):
    """Delete expired artifacts and leftovers of interrupted creations; return how many were removed."""
    artifacts_dir = Path(artifacts_dir)
    if not artifacts_dir.is_dir():
        return 0
    moment = now()
    removed = 0
    for folder in artifacts_dir.iterdir():
        if not folder.is_dir() or folder.is_symlink():
            continue
        manifest = __read_manifest(folder)
        if manifest is not None:
            stale = __expired(manifest, retention, moment)
        else:   # an interrupted creation, or something that is not an artifact: only remove it once old
            stale = moment - datetime.fromtimestamp(folder.stat().st_mtime) >= retention
        if stale:
            shutil.rmtree(folder, ignore_errors=True)
            removed += 1
    if removed:
        logger.info("Removed %d expired artifacts", removed)
    return removed


def url(host_header, artifact_id, name):
    """Build a link to a file from the Host header the client used to reach the server.

    The client already reached the server that way, so the link works for it. A Host value
    that is not a plain host[:port] is refused, so a forged header cannot inject anything.
    """
    if not host_header or not HOST_PATTERN.match(host_header):
        raise ValueError("The Host header is not a plain host name or address")
    return f"http://{host_header}/artifacts/{artifact_id}/{name}"


def safe_name(name):
    """Turn any text (a figure title, a period label) into a name `create` accepts."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-")
    return cleaned[:100] or "file"


def __read_manifest(folder):
    try:
        manifest = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
        datetime.fromisoformat(manifest["created"])
        return manifest if isinstance(manifest["files"], list) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def __expired(manifest, retention, moment):
    return moment - datetime.fromisoformat(manifest["created"]) >= retention
