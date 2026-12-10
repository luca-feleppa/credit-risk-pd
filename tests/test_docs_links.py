"""Markdown links and images resolve to tracked files, as GitHub renders them."""

from __future__ import annotations

import posixpath
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# [text](target) and ![alt](target); the target stops at whitespace or ')'.
LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)")


def _tracked() -> set[str]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout
    return set(out.splitlines())


TRACKED = _tracked()
DOCS = sorted(p for p in TRACKED if p.endswith(".md"))


def _slug(heading: str) -> str:
    """GitHub anchor of a heading: lower case, punctuation removed, spaces to dashes."""
    text = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return text.replace(" ", "-")


@pytest.mark.parametrize("doc", DOCS)
def test_relative_links_point_to_tracked_files(doc: str) -> None:
    text = (ROOT / doc).read_text(encoding="utf-8")
    anchors = {_slug(h) for h in re.findall(r"^#{1,6} (.+)$", text, flags=re.MULTILINE)}
    for target in LINK.findall(text):
        if re.match(r"^[a-z]+:", target):  # http(s), mailto
            continue
        path, _, anchor = target.partition("#")
        if not path:
            assert anchor in anchors, f"{doc}: anchor #{anchor} not found"
            continue
        assert not path.startswith("/"), f"{doc}: absolute link {target}"
        resolved = posixpath.normpath(posixpath.join(posixpath.dirname(doc), path))
        assert resolved in TRACKED, f"{doc}: {target} is not a tracked file (case-sensitive)"


def test_readme_shows_the_main_figures() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    images = [t for t in LINK.findall(readme) if t.endswith(".png")]
    assert {"reports/figures/m5_roc_test.png",
            "reports/figures/m5_calibration_gbm_test.png"} <= set(images)
