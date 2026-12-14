from __future__ import annotations

import json
import zipfile

import pytest

from caelab_mesher import __version__
from caelab_mesher.assets import AssetDigest, sha256_file
from caelab_mesher.errors import MesherError, PrepError
from caelab_mesher.application import storage


def test_version_is_semantic():
    assert __version__.count(".") == 2


def test_error_round_trip():
    error = PrepError("code_x", "Message", {"a": 1})
    assert isinstance(error, MesherError)
    assert json.loads(json.dumps(error.to_dict())) == {"code": "code_x", "message": "Message", "details": {"a": 1}}
    assert PrepError("c", "m").details == {}


def test_asset_digest(tmp_path):
    path = tmp_path / "a.bin"
    path.write_bytes(b"abc")
    assert sha256_file(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert AssetDigest("msh", str(path), sha256_file(path)).kind == "msh"
    with pytest.raises(PrepError) as raised:
        sha256_file(tmp_path / "missing")
    assert raised.value.code == "candidate_asset"


def test_require_memory_limits():
    result = storage.require_memory(1 << 20, available_bytes=1 << 30)
    assert result == {"required_bytes": 1 << 20, "available_bytes": 1 << 30}
    with pytest.raises(storage.ResourceCapacityError) as raised:
        storage.require_memory(1 << 30, available_bytes=1 << 30, label="Test arrays")
    assert raised.value.code == "insufficient_memory" and "Test arrays" in raised.value.message
    assert isinstance(raised.value, ValueError)
    with pytest.raises(ValueError):
        storage.require_memory(-1, available_bytes=1)


def test_available_memory_positive():
    assert storage.available_memory() > 0


def test_require_disk(tmp_path):
    assert storage.require_disk(tmp_path / "not" / "yet", 1)["available_bytes"] > 0
    with pytest.raises(storage.ResourceCapacityError):
        storage.require_disk(tmp_path, 1 << 62)


def test_preflight_archive(tmp_path):
    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("a/b.npy", b"0123456789" * 10)
    with zipfile.ZipFile(good) as archive:
        assert storage.preflight_archive(archive)["required_bytes"] == 100
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as archive:
        archive.writestr("../escape.npy", b"x")
    with zipfile.ZipFile(bad) as archive, pytest.raises(storage.ResourceCapacityError):
        storage.preflight_archive(archive)
    bomb = tmp_path / "bomb.zip"
    with zipfile.ZipFile(bomb, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("z.npy", b"\0" * (8 << 20))
    with zipfile.ZipFile(bomb) as archive, pytest.raises(storage.ResourceCapacityError):
        storage.preflight_archive(archive)
