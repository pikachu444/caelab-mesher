"""Reopen every JSON document stored in the saved recovery archives.

Set ``CAELAB_MESHER_RECOVERY_DIR`` to a folder of ``*.tar`` archives. Set
``CAELAB_MESHER_RECOVERY_VERIFY=1`` to also re-hash every bound package file,
which reads the full archives.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from caelab_mesher import reports

pytestmark = pytest.mark.recovery

FOLDER = os.environ.get("CAELAB_MESHER_RECOVERY_DIR")
ARCHIVES = sorted(Path(FOLDER).expanduser().glob("*.tar")) if FOLDER else []


@pytest.mark.skipif(not ARCHIVES, reason="CAELAB_MESHER_RECOVERY_DIR has no saved *.tar archives")
@pytest.mark.parametrize("archive", ARCHIVES, ids=[a.name for a in ARCHIVES])
def test_recovery_archive_reopens(archive):
    verify = os.environ.get("CAELAB_MESHER_RECOVERY_VERIFY") == "1"
    result = reports.reopen_archive(archive, verify_assets=verify)
    summary = result.summary()
    assert summary["documents"] > 0 and summary["mesher_documents"] > 0
    assert set(summary["seed_labels"]) <= reports.KNOWN_SEED_LABELS
    packages = [r for r in result.reports if r.kind == "pyramid_free_report" and r.accepted]
    assert packages
    if verify:
        assert all(len(r.assets) == 3 for r in packages)
