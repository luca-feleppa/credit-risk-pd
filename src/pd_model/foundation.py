"""TabPFN-3.5 on CPU with a sampled context (Part 2, stage A, arm A5).

PREREGISTRATION_v2.md, 4.4 and addendum A.5:

- context: 10,000 training loans, drawn at random and stratified by target (seed 42);
- train metrics: 10,000 other training loans, outside the context (seed 42);
- validation: a fixed random sample of 50,000 loans (20,000 if the time rule says so);
- the 80 Part 1 features, ``home_ownership`` and ``purpose`` declared categorical;
- default settings, no tuning. ``ignore_pretraining_limits=True`` lifts the 5,000-row
  CPU guard of the package (equivalent to ``TABPFN_ALLOW_CPU_LARGE_DATASET``).

The weights are downloaded by the package with the user's ``TABPFN_TOKEN``
environment variable; nothing about the token is read or stored here.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from pd_model import config


def context_and_train_eval(y_train: pd.Series, seed: int = config.SEED,
                           n_context: int = config.TABPFN_CONTEXT,
                           n_eval: int = config.TABPFN_TRAIN_EVAL) -> tuple[np.ndarray, np.ndarray]:
    """Row positions of the context (stratified) and of the disjoint train-evaluation sample."""
    positions = np.arange(len(y_train))
    context, rest = train_test_split(positions, train_size=n_context,
                                     stratify=y_train.to_numpy(), random_state=seed)
    rng = np.random.default_rng(seed)
    evaluation = rng.choice(rest, size=min(n_eval, len(rest)), replace=False)
    return np.sort(context), np.sort(evaluation)


def predict_batch() -> int:
    """Rows per ``predict_proba`` call: ``PD_TABPFN_PREDICT_BATCH`` or the config default.

    Prediction rows attend only to the context, so the batch should change the time
    (the context is re-encoded at every call) and not the PDs; addendum C checks this
    bit for bit before a batch other than the default is used.
    """
    return int(os.environ.get("PD_TABPFN_PREDICT_BATCH", config.TABPFN_PREDICT_BATCH))


def evaluation_sample(n_rows: int, size: int, seed: int = config.SEED) -> np.ndarray:
    """Fixed random row positions of a validation or test sample (sorted)."""
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_rows, size=min(size, n_rows), replace=False))


@dataclass
class FoundationEncoder:
    """Numeric matrix for TabPFN: categoricals as integer codes (NaN if missing/unseen)."""

    features: list[str]
    categories: dict[str, list[str]] = field(default_factory=dict)

    @classmethod
    def fit(cls, X: pd.DataFrame) -> FoundationEncoder:
        cats = {c: sorted(X[c].dropna().astype(str).unique().tolist()) for c in X.columns
                if not (pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c]))}
        return cls(list(X.columns), cats)

    @property
    def categorical_indices(self) -> list[int]:
        return [self.features.index(c) for c in self.categories]

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        out = np.empty((len(X), len(self.features)), dtype=float)
        for j, c in enumerate(self.features):
            if c in self.categories:
                lookup = {v: float(i) for i, v in enumerate(self.categories[c])}
                out[:, j] = [lookup.get(str(v), np.nan) if pd.notna(v) else np.nan for v in X[c]]
            else:
                out[:, j] = pd.to_numeric(X[c], errors="coerce").to_numpy(dtype=float)
        return out


@dataclass
class FoundationPD:
    """Fitted TabPFN classifier with its encoder and (optional) calibrator."""

    encoder: FoundationEncoder
    classifier: Any
    calibrator: Any = None
    fit_seconds: float = 0.0

    def predict_raw(self, X: pd.DataFrame, batch_size: int | None = None) -> np.ndarray:
        batch_size = batch_size or predict_batch()
        x = self.encoder.transform(X[self.encoder.features])
        parts = [self.classifier.predict_proba(x[i:i + batch_size])[:, 1]
                 for i in range(0, len(x), batch_size)]
        return np.concatenate(parts).astype(float)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = self.predict_raw(X)
        return self.calibrator.transform(p) if self.calibrator is not None else p


def fit_foundation(X_context: pd.DataFrame, y_context: pd.Series,
                   seed: int = config.SEED) -> FoundationPD:
    """TabPFN-3.5 (package default checkpoint) on CPU, default settings."""
    from tabpfn import TabPFNClassifier

    encoder = FoundationEncoder.fit(X_context)
    clf = TabPFNClassifier(device="cpu", random_state=seed, ignore_pretraining_limits=True,
                           categorical_features_indices=encoder.categorical_indices)
    t0 = time.perf_counter()
    clf.fit(encoder.transform(X_context), y_context.to_numpy(dtype=int))
    return FoundationPD(encoder, clf, fit_seconds=time.perf_counter() - t0)
