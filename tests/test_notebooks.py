"""Notebooks: no local paths, no errors, and no model logic in the cells."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

NOTEBOOKS = sorted((Path(__file__).resolve().parents[1] / "notebooks").glob("*.ipynb"))
# Absolute paths of a local machine: drive letters, home folders, temp folders.
LOCAL_PATH = re.compile(r"\b[A-Za-z]:[\\/]|[\\/](Users|home)[\\/]|AppData", re.IGNORECASE)
# Model logic belongs in src/: notebooks must not fit models.
FIT_CALL = re.compile(r"\.fit\(|fit_gbm\(|fit_scorecard\(")


def _texts(cell: dict) -> list[str]:
    """Source and every text output of a cell (image payloads are skipped)."""
    texts = ["".join(cell.get("source", ""))]
    for out in cell.get("outputs", []):
        texts.append("".join(out.get("text", "")))
        texts.append("".join(out.get("traceback", [])))
        for kind, value in out.get("data", {}).items():
            if not kind.startswith("image/"):
                texts.append("".join(value) if isinstance(value, list) else str(value))
    return texts


def test_notebooks_exist() -> None:
    assert {nb.name for nb in NOTEBOOKS} >= {"01_eda.ipynb", "02_results.ipynb"}


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_has_no_local_paths_or_errors(notebook: Path) -> None:
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    for i, cell in enumerate(cells):
        for text in _texts(cell):
            match = LOCAL_PATH.search(text)
            assert match is None, f"{notebook.name} cell {i}: local path near {match.group(0)!r}"
        errors = [o for o in cell.get("outputs", []) if o.get("output_type") == "error"]
        assert not errors, f"{notebook.name} cell {i} has an error output"


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_does_not_fit_models(notebook: Path) -> None:
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    sources = ["".join(c.get("source", "")) for c in cells if c["cell_type"] == "code"]
    assert not any(FIT_CALL.search(s) for s in sources)
