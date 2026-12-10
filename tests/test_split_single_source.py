"""The out-of-time split has a single implementation: ``pd_model.split``.

``evaluate.py`` (and every other module) must delegate to it instead of
re-implementing the year-to-set mapping, and the models directory must be
defined only in ``config.py``.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd
import pytest

import pd_model
from pd_model import config, evaluate, split
from pd_model.config import SPLIT_COL

SRC_DIR = Path(pd_model.__file__).resolve().parent
EVALUATE_PY = SRC_DIR / "evaluate.py"


def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))


def _imported_from(tree: ast.Module, module: str) -> set[str]:
    return {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == module
        for alias in node.names
    }


def _assigned_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def test_evaluate_imports_split_module() -> None:
    imported = _imported_from(_tree(EVALUATE_PY), "pd_model.split")
    assert {"assign_split", "split_out_of_time"} <= imported
    assert evaluate.assign_split is split.assign_split
    assert evaluate.split_out_of_time is split.split_out_of_time


def test_evaluate_has_no_own_split_logic() -> None:
    tree = _tree(EVALUATE_PY)
    defined = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert not defined & {"assign_split", "split_out_of_time", "check_no_overlap"}
    used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    used |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert "SPLIT_YEARS" not in used, "evaluate.py must not map years to sets itself"


@pytest.mark.parametrize("path", sorted(SRC_DIR.glob("*.py")), ids=lambda p: p.name)
def test_models_dir_defined_only_in_config(path: Path) -> None:
    if path.name == "config.py":
        return
    assert "MODELS_DIR" not in _assigned_names(_tree(path))


def test_load_splits_matches_split_module(synthetic_loans: pd.DataFrame, tmp_path: Path) -> None:
    file = tmp_path / "features.parquet"
    synthetic_loans.to_parquet(file)
    loaded = evaluate.load_splits(file, include_test=True)
    expected = split.split_out_of_time(synthetic_loans)
    assert list(loaded) == list(expected)
    for name in expected:
        pd.testing.assert_frame_equal(loaded[name], expected[name].reset_index(drop=True))


def test_load_splits_hides_test_by_default(synthetic_loans: pd.DataFrame, tmp_path: Path) -> None:
    file = tmp_path / "features.parquet"
    synthetic_loans.to_parquet(file)
    assert list(evaluate.load_splits(file)) == ["train", "validation"]


def test_load_splits_rejects_inconsistent_stored_split(
    synthetic_loans: pd.DataFrame, tmp_path: Path
) -> None:
    df = synthetic_loans.assign(**{SPLIT_COL: split.assign_split(synthetic_loans[config.DATE_COL])})
    df.loc[df.index[-1], SPLIT_COL] = "train"  # a 2015 loan mislabelled as train
    file = tmp_path / "features.parquet"
    df.to_parquet(file)
    with pytest.raises(ValueError, match="disagrees"):
        evaluate.load_splits(file)
