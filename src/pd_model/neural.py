"""Neural networks for tabular data: TabM and FT-Transformer (Part 2, stage A).

Preprocessing (PREREGISTRATION_v2.md, 4.2 and addendum A.5), fitted on train only:

- numeric columns: quantile transform to a normal distribution, missing -> 0
  after the transform (the ``_missing`` / ``not_collected_*`` flags stay);
- binary columns (two values, flags included): kept as 0/1;
- categorical columns: integer codes with one extra code for categories not
  seen in train (TabM one-hot encodes them, FT-Transformer embeds them).

Training: AdamW, mini-batches of ``config.NN_BATCH_SIZE``, early stopping on the
validation AUC with a fixed patience, best epoch restored. TabM averages the
binary log-loss over its k ensemble members and predicts the mean probability.
The test set is never used here.

Device: CPU by default; the environment variable ``PD_TORCH_DEVICE`` selects
another one (``cuda`` for a ROCm or CUDA build of PyTorch, ``dml`` for
DirectML). Weights are initialised and batches are shuffled on the CPU with the
same seed whatever the device, and arithmetic stays in float32, so a GPU run
differs from a CPU run only by floating-point rounding and dropout draws.
``PD_PREDICT_BATCH`` overrides the prediction batch (``config.NN_PREDICT_BATCH``)
to save memory: it changes no prediction, only how many rows go through at once.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import QuantileTransformer
from torch import nn

from pd_model import config
from pd_model.evaluate import auc


def torch_device() -> torch.device:
    """Device named by ``PD_TORCH_DEVICE`` (default ``cpu``)."""
    name = os.environ.get("PD_TORCH_DEVICE", "cpu").strip().lower()
    if name == "dml":
        import torch_directml

        return torch_directml.device()
    return torch.device(name)


def predict_batch() -> int:
    """Rows per prediction batch: ``PD_PREDICT_BATCH`` or ``config.NN_PREDICT_BATCH``."""
    return int(os.environ.get("PD_PREDICT_BATCH", config.NN_PREDICT_BATCH))


def device_label() -> str:
    """Human-readable name of the device in use, for the timing tables."""
    dev = torch_device()
    if dev.type == "cpu":
        return f"cpu ({torch.get_num_threads()} threads)"
    if dev.type == "cuda":
        return f"gpu ({torch.cuda.get_device_name(dev)})"
    return f"gpu ({dev})"


# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------
@dataclass
class TabularPreprocessor:
    """Turns a feature frame into (numeric float32, categorical int64) arrays."""

    numeric: list[str] = field(default_factory=list)
    binary: list[str] = field(default_factory=list)
    categorical: list[str] = field(default_factory=list)
    categories: dict[str, list[str]] = field(default_factory=dict)
    quantile: QuantileTransformer | None = None

    @classmethod
    def fit(cls, X: pd.DataFrame, seed: int = config.SEED) -> TabularPreprocessor:
        """Learn column roles, categories and quantiles from the training frame."""
        pre = cls()
        for c in X.columns:
            col = X[c]
            if not (pd.api.types.is_numeric_dtype(col) or pd.api.types.is_bool_dtype(col)):
                pre.categorical.append(c)
                pre.categories[c] = sorted(col.dropna().astype(str).unique().tolist())
            elif col.dropna().nunique() <= 2 and col.notna().all():
                pre.binary.append(c)
            else:
                pre.numeric.append(c)
        if pre.numeric:
            pre.quantile = QuantileTransformer(
                n_quantiles=config.NN_QUANTILES, output_distribution="normal",
                subsample=None, random_state=seed,
            ).fit(X[pre.numeric].to_numpy(dtype=float))
        return pre

    @property
    def n_num(self) -> int:
        """Number of columns of the numeric array (numeric + binary)."""
        return len(self.numeric) + len(self.binary)

    @property
    def cardinalities(self) -> list[int]:
        """Codes per categorical column: training categories + one for unseen/missing."""
        return [len(self.categories[c]) + 1 for c in self.categorical]

    def transform(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Numeric array (quantile-normal numerics, then binaries) and categorical codes."""
        parts = []
        if self.numeric:
            q = self.quantile.transform(X[self.numeric].to_numpy(dtype=float))  # type: ignore[union-attr]
            parts.append(np.nan_to_num(q, nan=0.0))
        if self.binary:
            parts.append(X[self.binary].to_numpy(dtype=float))
        x_num = np.hstack(parts).astype(np.float32) if parts else np.zeros((len(X), 0), np.float32)
        codes = []
        for c in self.categorical:
            lookup = {v: i for i, v in enumerate(self.categories[c])}
            unseen = len(self.categories[c])
            values = X[c].astype("object").where(X[c].notna(), None)
            codes.append([lookup.get(str(v), unseen) if v is not None else unseen for v in values])
        x_cat = np.asarray(codes, dtype=np.int64).T if codes else np.zeros((len(X), 0), np.int64)
        return x_num, x_cat


# --------------------------------------------------------------------------
# Architectures (both return logits of shape (batch, members))
# --------------------------------------------------------------------------
class TabMNet(nn.Module):
    """TabM (Gorishniy et al., ICLR 2025) with defaults of ``TabM.make``."""

    def __init__(self, n_num: int, cardinalities: list[int], n_blocks: int, d_block: int,
                 k: int = config.TABM_K) -> None:
        super().__init__()
        import tabm

        self.net = tabm.TabM.make(n_num_features=n_num, cat_cardinalities=cardinalities,
                                  d_out=1, k=k, n_blocks=n_blocks, d_block=d_block)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor | None) -> torch.Tensor:
        return self.net(x_num, x_cat).squeeze(-1)  # (batch, k)


class FTTransformerNet(nn.Module):
    """FT-Transformer (Gorishniy et al., NeurIPS 2021), authors' default configuration."""

    def __init__(self, n_num: int, cardinalities: list[int]) -> None:
        super().__init__()
        import rtdl_revisiting_models as rtdl

        self.net = rtdl.FTTransformer(n_cont_features=n_num, cat_cardinalities=cardinalities,
                                      d_out=1, **rtdl.FTTransformer.get_default_kwargs())

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor | None) -> torch.Tensor:
        return self.net(x_num, x_cat)  # (batch, 1)


@dataclass(frozen=True)
class NetSpec:
    """Architecture and optimiser of one network configuration."""

    kind: str  # "tabm" or "ftt"
    params: dict[str, Any] = field(default_factory=dict)
    max_epochs: int = config.TABM_MAX_EPOCHS
    patience: int = config.TABM_PATIENCE

    def build(self, n_num: int, cardinalities: list[int]) -> nn.Module:
        if self.kind == "tabm":
            return TabMNet(n_num, cardinalities, **self.params)
        if self.kind == "ftt":
            return FTTransformerNet(n_num, cardinalities)
        raise ValueError(f"Unknown network kind {self.kind!r}")

    def optimizer(self, model: nn.Module) -> torch.optim.Optimizer:
        if self.kind == "ftt":
            return model.net.make_default_optimizer()  # AdamW lr 1e-4, wd 1e-5
        return torch.optim.AdamW(model.parameters(), lr=config.TABM_LR,
                                 weight_decay=config.TABM_WEIGHT_DECAY)

    def label(self) -> str:
        return self.kind + "".join(f"_{k}{v}" for k, v in self.params.items())


def tabm_specs(max_epochs: int = config.TABM_MAX_EPOCHS) -> list[NetSpec]:
    """The 4 TabM configurations, in grid order (depth, then width)."""
    return [NetSpec("tabm", {"n_blocks": b, "d_block": d}, max_epochs, config.TABM_PATIENCE)
            for b in config.TABM_GRID["n_blocks"] for d in config.TABM_GRID["d_block"]]


def ftt_specs(max_epochs: int = config.FTT_MAX_EPOCHS) -> list[NetSpec]:
    """The single FT-Transformer configuration (authors' defaults, no grid)."""
    return [NetSpec("ftt", {}, max_epochs, config.FTT_PATIENCE)]


# --------------------------------------------------------------------------
# Training and prediction
# --------------------------------------------------------------------------
@dataclass
class Arrays:
    """Preprocessed arrays of one sample."""

    x_num: torch.Tensor
    x_cat: torch.Tensor | None
    y: torch.Tensor | None = None

    @classmethod
    def make(cls, pre: TabularPreprocessor, X: pd.DataFrame,
             y: np.ndarray | pd.Series | None = None) -> Arrays:
        x_num, x_cat = pre.transform(X)
        return cls(torch.from_numpy(x_num),
                   torch.from_numpy(x_cat) if x_cat.shape[1] else None,
                   None if y is None else torch.as_tensor(np.asarray(y), dtype=torch.float32))

    def __len__(self) -> int:
        return len(self.x_num)

    def to(self, device: torch.device) -> Arrays:
        """Copy of the arrays on ``device`` (the same object if already there)."""
        if self.x_num.device == device:
            return self
        return Arrays(self.x_num.to(device),
                      None if self.x_cat is None else self.x_cat.to(device),
                      None if self.y is None else self.y.to(device))

    def batch(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self.x_num[idx], None if self.x_cat is None else self.x_cat[idx]

    def rows(self, start: int, stop: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self.x_num[start:stop], None if self.x_cat is None else self.x_cat[start:stop]


def predict_proba(model: nn.Module, data: Arrays,
                  batch_size: int | None = None) -> np.ndarray:
    """PD: sigmoid of the logits, averaged over the ensemble members.

    Runs on the device of the model's parameters, ``batch_size`` rows at a time
    (default: ``predict_batch()``).
    """
    batch_size = batch_size or predict_batch()
    model.eval()
    data = data.to(next(model.parameters()).device)
    out = []
    with torch.inference_mode():
        for start in range(0, len(data), batch_size):
            out.append(torch.sigmoid(model(*data.rows(start, start + batch_size))).mean(dim=1))
    return torch.cat(out).cpu().numpy().astype(float)


def _train_epoch(model: nn.Module, opt: torch.optim.Optimizer, data: Arrays,
                 generator: torch.Generator, batch_size: int) -> float:
    model.train()
    loss_fn = nn.BCEWithLogitsLoss()
    order = torch.randperm(len(data), generator=generator).to(data.x_num.device)  # CPU draw
    total = 0.0
    for start in range(0, len(data), batch_size):
        idx = order[start:start + batch_size]
        logits = model(*data.batch(idx))
        target = data.y[idx].unsqueeze(1).expand_as(logits)  # same label for every member
        loss = loss_fn(logits, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        total += loss.detach().item() * len(idx)
    return total / len(data)


def _setup(spec: NetSpec, pre: TabularPreprocessor, train: Arrays, val: Arrays, seed: int
           ) -> tuple[nn.Module, torch.optim.Optimizer, torch.Generator, Arrays, Arrays]:
    """Seeded network (initialised on the CPU), optimiser, shuffling generator, data on device."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    dev = torch_device()
    model = spec.build(pre.n_num, pre.cardinalities).to(dev)
    return model, spec.optimizer(model), generator, train.to(dev), val.to(dev)


@dataclass
class FitResult:
    """Best network of one configuration and its training history."""

    spec: NetSpec
    state_dict: dict[str, torch.Tensor]
    best_epoch: int
    best_val_auc: float
    epochs_run: int
    seconds: float
    history: pd.DataFrame


def fit_network(spec: NetSpec, pre: TabularPreprocessor, train: Arrays, val: Arrays,
                seed: int = config.SEED, batch_size: int = config.NN_BATCH_SIZE,
                log: Callable[[str], None] | None = None) -> FitResult:
    """Train with early stopping on validation AUC; keep the best epoch."""
    model, opt, generator, train, val = _setup(spec, pre, train, val, seed)
    y_val = val.y.cpu().numpy()
    best_auc, best_state, best_epoch, waited = -np.inf, None, 0, 0
    rows, t0 = [], time.perf_counter()
    for epoch in range(1, spec.max_epochs + 1):
        loss = _train_epoch(model, opt, train, generator, batch_size)
        val_auc = auc(y_val, predict_proba(model, val))
        rows.append({"epoch": epoch, "train_loss": loss, "validation_auc": val_auc,
                     "seconds": time.perf_counter() - t0})
        if log is not None:
            log(f"{spec.label()} epoch {epoch}: loss {loss:.5f} "
                f"({time.perf_counter() - t0:.0f} s)")
        if val_auc > best_auc:
            best_auc, best_epoch, waited = val_auc, epoch, 0
            best_state = {k: v.detach().to("cpu", copy=True)
                          for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= spec.patience:
                break
    return FitResult(spec, best_state, best_epoch, float(best_auc), epoch,  # type: ignore[arg-type]
                     time.perf_counter() - t0, pd.DataFrame(rows))


def first_epoch_seconds(spec: NetSpec, pre: TabularPreprocessor, train: Arrays, val: Arrays,
                        seed: int = config.SEED,
                        batch_size: int = config.NN_BATCH_SIZE) -> float:
    """Time of one epoch plus the validation pass (addendum A.3).

    The predictions are computed, so that the timing includes the validation
    pass, but no metric is computed or returned: the trial is discarded.
    """
    model, opt, generator, train, val = _setup(spec, pre, train, val, seed)
    t0 = time.perf_counter()
    _train_epoch(model, opt, train, generator, batch_size)
    predict_proba(model, val)
    return time.perf_counter() - t0


@dataclass
class NeuralPD:
    """A trained network with its preprocessing and calibration, ready to score frames."""

    spec: NetSpec
    features: list[str]
    preprocessor: TabularPreprocessor
    state_dict: dict[str, torch.Tensor]
    calibrator: Any = None

    def module(self) -> nn.Module:
        model = self.spec.build(self.preprocessor.n_num, self.preprocessor.cardinalities)
        model.load_state_dict(self.state_dict)
        return model.to(torch_device())

    def predict_raw(self, X: pd.DataFrame) -> np.ndarray:
        return predict_proba(self.module(), Arrays.make(self.preprocessor, X[self.features]))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = self.predict_raw(X)
        return self.calibrator.transform(p) if self.calibrator is not None else p
