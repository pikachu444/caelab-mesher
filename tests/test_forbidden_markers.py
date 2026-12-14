"""Every tracked text file is free of legacy provenance markers.

The pattern is assembled from fragments so this file does not match itself.
"""
from __future__ import annotations

from pathlib import Path
import re
import subprocess

from conftest import ROOT

FRAGMENTS = [("beid", "prep"), ("beider", "sim"), ("dis", "robe"), ("ghi", "dra"),
             ("_own", "mesh"), ("co_code", "_sha256"), ("pe_", "emul")]
MARKERS = re.compile("|".join("".join(f) for f in FRAGMENTS), re.IGNORECASE)
LEGACY_PACKAGE = re.compile("caelab" + "_prep")


def tracked_files():
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True).stdout
        names = [n for n in out.decode().split("\0") if n]
    except (OSError, subprocess.CalledProcessError):
        names = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*")
                 if p.is_file() and ".git" not in p.parts and "build" not in p.parts]
    files = [ROOT / n for n in names]
    # Include not-yet-committed sources so a local run checks the working tree.
    for folder in ("src", "native", "tests", "tools", "docs", ".github"):
        files += [p for p in (ROOT / folder).rglob("*") if p.is_file() and "build" not in p.parts
                  and "__pycache__" not in p.parts]
    return sorted(set(files))


def test_no_forbidden_markers():
    hits = []
    for path in tracked_files():
        if not path.is_file():
            continue
        rel = str(path.relative_to(ROOT))
        if MARKERS.search(rel):
            hits.append((rel, "path"))
        try:
            text = path.read_text(encoding="utf8")
        except (UnicodeDecodeError, OSError):
            continue
        for number, line in enumerate(text.splitlines(), 1):
            if MARKERS.search(line):
                hits.append((rel, number))
    assert hits == []


def test_no_legacy_package_name_in_sources():
    hits = [str(p.relative_to(ROOT)) for p in (ROOT / "src").rglob("*.py")
            if LEGACY_PACKAGE.search(p.read_text(encoding="utf8"))]
    assert hits == []


def test_environment_variables_use_package_prefix():
    pattern = re.compile(r"""["'](?:REA|BEID\w*)_[A-Z0-9_]+["']""")
    hits = [(str(p.relative_to(ROOT)), m.group()) for p in (ROOT / "src").rglob("*.py")
            for m in pattern.finditer(p.read_text(encoding="utf8"))]
    assert hits == []
