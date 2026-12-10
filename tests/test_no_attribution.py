"""Every file tracked by git must be free of tool-attribution references.

The forbidden words are assembled from fragments so that this file does not
match itself.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = re.compile("|".join(["cla" + "ude", "anth" + "ropic"]), re.IGNORECASE)


def _tracked_files() -> list[Path]:
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("git repository not available")
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
    ).stdout.decode("utf-8")
    return [ROOT / p for p in out.split("\0") if p]


def test_no_attribution_in_tracked_files() -> None:
    offenders: list[str] = []
    for path in _tracked_files():
        if not path.is_file():
            continue
        data = path.read_bytes()
        if b"\0" in data[:8192]:  # binary file
            continue
        text = data.decode("utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if FORBIDDEN.search(line):
                offenders.append(f"{path.relative_to(ROOT)}:{lineno}")
    assert not offenders, "Forbidden references found in: " + ", ".join(offenders)


def test_no_attribution_in_file_names() -> None:
    names = [str(p.relative_to(ROOT)) for p in _tracked_files()]
    assert not [n for n in names if FORBIDDEN.search(n)]
