"""Content-addressed file records shared by every mesh package layer."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

from .errors import PrepError


@dataclass(frozen=True)
class AssetDigest:
    """A package file identified by its role, absolute path and SHA-256."""

    kind: str
    path: str
    sha256: str


def sha256_file(path) -> str:
    """Return the hexadecimal SHA-256 of a file, streaming in 1 MiB blocks."""
    digest = hashlib.sha256()
    try:
        with Path(path).open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
    except OSError as exc:
        raise PrepError("candidate_asset", f"Cannot read candidate asset: {path}") from exc
    return digest.hexdigest()


__all__ = ["AssetDigest", "sha256_file"]
