"""Part 2, stage A: discrimination with new architectures and state macro data.

Arms (PREREGISTRATION_v2.md, section 4 and addendum A), all fitted on train
2007-2013 with tuning, early stopping and calibration on validation 2014. The
test set (2015) is never loaded here.

====  =========================  =======================================
arm   model                      macro features
====  =========================  =======================================
a1    Part 1 LightGBM, unchanged  none (frozen model, only timed and scored)
a2    LightGBM, Part 1 grid       state variables + missing flags
a2s   LightGBM, Part 1 grid       state variables minus the cross-state mean of
                                  the month + flags (sensitivity, addendum A.4)
a3    TabM, 4-point grid          none
a4    TabM, 4-point grid          state variables + flags
a6    FT-Transformer, defaults    none
a7    FT-Transformer, defaults    state variables + flags
a5    TabPFN-3.5, sampled context none
====  =========================  =======================================

Commands::

    python -m pd_model.stage_a estimate ARM   # time estimate (addendum A.3), no metrics
    python -m pd_model.stage_a train ARM      # fit, calibrate, save predictions and times
    python -m pd_model.stage_a train a1       # time the frozen Part 1 configuration
    python -m pd_model.stage_a devicecheck ARM DEVICE  # CPU vs GPU equivalence and speed
    python -m pd_model.stage_a devicerun ARM TAG       # half of a check across environments
    python -m pd_model.stage_a devicecompare ARM CPU_TAG DEVICE_TAG
    python -m pd_model.stage_a tabpfnbatchcheck  # addendum C: TabPFN batch, bit for bit
    python -m pd_model.stage_a report         # tables on train and validation

The device of the networks is CPU unless ``PD_TORCH_DEVICE`` says otherwise
(see ``pd_model.neural``); it is recorded with every time.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from pd_model import config, macro
from pd_model.calibration import fit_best_calibrator
from pd_model.evaluate import (
    calibration_table,
    gini,
    load_splits,
    model_feature_columns,
    summary_metrics,
)

OUT_DIR: Path = config.P2_MODELS_DIR
TIMING_FILE: Path = OUT_DIR / "timing.json"
ESTIMATE_FILE: Path = OUT_DIR / "estimates.json"
DISCARD_FILE: Path = OUT_DIR / "discarded.json"

DEV_SUFFIX = "_dev"
STATE_DEV_VARIABLES: tuple[str, ...] = tuple(f"{v}{DEV_SUFFIX}" for v in macro.STATE_VARIABLES)
MACRO_SETS: dict[str, tuple[str, ...]] = {
    "none": (),
    "state": (*macro.STATE_VARIABLES, *macro.STATE_FLAGS),
    "state_dev": (*STATE_DEV_VARIABLES, *macro.STATE_FLAGS),
}


@dataclass(frozen=True)
class Arm:
    name: str
    family: str  # lgbm, tabm, ftt, tabpfn
    macro_set: str
    label: str


ARMS: dict[str, Arm] = {a.name: a for a in (
    Arm("a1", "lgbm", "none", "A1 LightGBM (Part 1)"),
    Arm("a2", "lgbm", "state", "A2 LightGBM + state macro"),
    Arm("a2s", "lgbm", "state_dev", "A2s LightGBM + state macro as deviation (sensitivity)"),
    Arm("a3", "tabm", "none", "A3 TabM"),
    Arm("a4", "tabm", "state", "A4 TabM + state macro"),
    Arm("a5", "tabpfn", "none", "A5 TabPFN-3.5 (sampled)"),
    Arm("a6", "ftt", "none", "A6 FT-Transformer"),
    Arm("a7", "ftt", "state", "A7 FT-Transformer + state macro"),
)}


# --------------------------------------------------------------------------
# Logging and small JSON stores
# --------------------------------------------------------------------------
def _logger(arm: str) -> Callable[[str], None]:
    log_path = OUT_DIR / "logs" / f"{arm}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    return log


def _update_json(path: Path, key: str, value: object) -> None:
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[key] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def state_month_means(state: pd.DataFrame) -> pd.DataFrame:
    """Unweighted mean across states of each state variable, per issue month (A.4)."""
    return state.groupby(macro.ISSUE_MONTH)[list(macro.STATE_VARIABLES)].mean()


def add_state_deviations(loans: pd.DataFrame, macro_cols: pd.DataFrame,
                         means: pd.DataFrame) -> pd.DataFrame:
    """``*_dev`` columns: state value minus the cross-state mean of the issue month."""
    month = pd.to_datetime(loans[config.DATE_COL]).dt.to_period("M").dt.to_timestamp()
    out = macro_cols.copy()
    for v in macro.STATE_VARIABLES:
        out[f"{v}{DEV_SUFFIX}"] = out[v] - month.map(means[v]).to_numpy()
    return out


def stage_a_data(macro_set: str) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """(features, target) for train and validation, with the requested macro columns."""
    splits = load_splits()  # train and validation only: the test is never loaded here
    features = model_feature_columns(splits["train"])
    extra = list(MACRO_SETS[macro_set])
    out = {}
    if extra:
        state = pd.read_parquet(config.MACRO_STATE_PARQUET)
        national = pd.read_parquet(config.MACRO_NATIONAL_PARQUET)
        means = state_month_means(state)
    for name, df in splits.items():
        X = df[features].copy()
        if extra:
            m = macro.attach_macro(df, state, national)
            m = add_state_deviations(df, m, means)
            X = pd.concat([X, m[extra]], axis=1)
        out[name] = (X, df[config.TARGET].astype(int))
    return out


# --------------------------------------------------------------------------
# Estimates (addendum A.3): time only, no metric
# --------------------------------------------------------------------------
def estimate_lgbm(arm: Arm, log: Callable[[str], None]) -> dict:
    from pd_model.gbm import fit_gbm, param_grid

    data = stage_a_data(arm.macro_set)
    (xt, yt), (xv, yv) = data["train"], data["validation"]
    first = param_grid()[0]
    t0 = time.perf_counter()
    fit_gbm(xt, yt, xv, yv, first)
    seconds = time.perf_counter() - t0
    n = len(param_grid())
    log(f"{arm.name}: one grid point {seconds:.0f} s x {n} points")
    return {"method": "one grid point x grid size", "seconds_unit": seconds, "units": n,
            "estimate_hours": seconds * n / 3600}


def estimate_network(arm: Arm, log: Callable[[str], None]) -> dict:
    from pd_model import neural

    data = stage_a_data(arm.macro_set)
    (xt, yt), (xv, yv) = data["train"], data["validation"]
    pre = neural.TabularPreprocessor.fit(xt)
    train, val = neural.Arrays.make(pre, xt, yt), neural.Arrays.make(pre, xv, yv)
    specs = neural.tabm_specs() if arm.family == "tabm" else neural.ftt_specs()
    first = neural.first_epoch_seconds(specs[0], pre, train, val)
    est = {"method": "first epoch of the first configuration x max epochs x configurations",
           "first_config": specs[0].label(), "first_epoch_seconds": first,
           "max_epochs": specs[0].max_epochs, "configurations": len(specs),
           "estimate_hours": first * specs[0].max_epochs * len(specs) / 3600,
           "device": neural.device_label()}
    log(f"{arm.name}: first epoch {first:.0f} s -> {est['estimate_hours']:.1f} h at most")
    if len(specs) > 1:  # also time the largest configuration (information only)
        last = neural.first_epoch_seconds(specs[-1], pre, train, val)
        est |= {"largest_config": specs[-1].label(), "largest_epoch_seconds": last,
                "estimate_hours_all_epochs_like_largest":
                    last * specs[0].max_epochs * len(specs) / 3600}
        log(f"{arm.name}: largest configuration {last:.0f} s per epoch")
    return est


def estimate_tabpfn(log: Callable[[str], None]) -> dict:
    from pd_model import foundation

    data = stage_a_data("none")
    (xt, yt), (xv, _) = data["train"], data["validation"]
    context, _ = foundation.context_and_train_eval(yt)
    model = foundation.fit_foundation(xt.iloc[context], yt.iloc[context])
    pilot = foundation.evaluation_sample(len(xv), config.TABPFN_PILOT, seed=config.SEED + 1)
    t0 = time.perf_counter()
    model.predict_raw(xv.iloc[pilot])  # timing only, the predictions are discarded
    seconds = time.perf_counter() - t0
    per_loan = seconds / len(pilot)
    frozen_rule = per_loan * 2 * config.TABPFN_EVAL / 3600  # validation + test samples (4.4)
    total = per_loan * (2 * config.TABPFN_EVAL + config.TABPFN_TRAIN_EVAL) / 3600
    log(f"a5: fit {model.fit_seconds:.0f} s, {len(pilot)} loans in {seconds:.0f} s "
        f"-> validation+test {frozen_rule:.1f} h, with train sample {total:.1f} h")
    return {"method": "inference on 1,000 validation loans (4.4)", "fit_seconds": model.fit_seconds,
            "pilot_loans": len(pilot), "pilot_seconds": seconds,
            "estimate_hours": frozen_rule, "estimate_hours_with_train_sample": total}


def estimate(arm_name: str) -> dict:
    arm, log = ARMS[arm_name], _logger(arm_name)
    if arm.family == "lgbm":
        est = estimate_lgbm(arm, log)
    elif arm.family in ("tabm", "ftt"):
        est = estimate_network(arm, log)
    else:
        est = estimate_tabpfn(log)
    est["over_budget"] = est["estimate_hours"] > config.TIME_BUDGET_HOURS
    _update_json(ESTIMATE_FILE, arm_name, est)
    return est


# Device check: criteria fixed before running it (stated to the user on
# 2026-12-11, before any GPU trial).
DEVICE_CHECK_FILE: Path = OUT_DIR / "device_check.json"
DEVICE_MAX_AUC_DIFF = 0.001
DEVICE_MIN_CORRELATION = 0.999
DEVICE_MIN_SPEEDUP = 1.5


def _sha256(tensors: list) -> str:
    import hashlib

    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().to("cpu").contiguous().numpy().tobytes())
    return h.hexdigest()


def _device_trial(arm_name: str, epochs: int, log: Callable[[str], None]) -> dict:
    """First configuration of an arm, ``epochs`` epochs on the current device.

    The device is the one named by ``PD_TORCH_DEVICE``. Returns the validation
    PDs after the last epoch, the seconds of each epoch (training plus the
    validation pass) and fingerprints of the initial weights and of the batch
    order, so that runs in different environments can be shown to start alike.
    """
    import torch

    from pd_model import neural

    arm = ARMS[arm_name]
    data = stage_a_data(arm.macro_set)
    (xt, yt), (xv, yv) = data["train"], data["validation"]
    pre = neural.TabularPreprocessor.fit(xt)
    train, val = neural.Arrays.make(pre, xt, yt), neural.Arrays.make(pre, xv, yv)
    spec = (neural.tabm_specs() if arm.family == "tabm" else neural.ftt_specs())[0]
    model, opt, gen, tr, va = neural._setup(spec, pre, train, val, config.SEED)
    init_sha = _sha256(list(model.state_dict().values()))
    orders, seconds = [], []
    for _ in range(epochs):
        probe = torch.Generator().manual_seed(0)
        probe.set_state(gen.get_state())
        orders.append(torch.randperm(len(tr), generator=probe))
        t0 = time.perf_counter()
        neural._train_epoch(model, opt, tr, gen, config.NN_BATCH_SIZE)
        pred = neural.predict_proba(model, va)
        seconds.append(time.perf_counter() - t0)
    label = neural.device_label()
    log(f"device trial {arm_name} on {label}, torch {torch.__version__}: "
        + ", ".join(f"{s:.0f} s" for s in seconds))
    return {"arm": arm_name, "configuration": spec.label(), "epochs": epochs,
            "predict_batch": neural.predict_batch(), "label": label,
            "torch": torch.__version__, "init_sha256": init_sha,
            "order_sha256": _sha256(orders), "seconds": seconds, "pred": pred,
            "y": yv.to_numpy()}


def _compare_trials(ref: dict, dev: dict) -> dict:
    """Differences between a CPU trial and a trial on another device (criteria above)."""
    from pd_model.evaluate import auc

    p_ref, p_dev, y = ref["pred"], dev["pred"], ref["y"]
    sec_ref = float(np.median(ref["seconds"][1:] or ref["seconds"]))
    sec_dev = float(np.median(dev["seconds"][1:] or dev["seconds"]))
    out = {
        "arm": ref["arm"], "configuration": ref["configuration"], "epochs": ref["epochs"],
        "predict_batch": dev["predict_batch"],
        "cpu": ref["label"], "cpu_torch": ref["torch"],
        "device": dev["label"], "device_torch": dev["torch"],
        "same_initial_weights": ref["init_sha256"] == dev["init_sha256"],
        "same_batch_order": ref["order_sha256"] == dev["order_sha256"],
        "cpu_epoch_seconds": list(ref["seconds"]),
        "device_epoch_seconds": list(dev["seconds"]),
        "speedup": sec_ref / sec_dev,
        "abs_auc_diff": float(abs(auc(y, p_ref) - auc(y, p_dev))),
        "pd_correlation": float(np.corrcoef(p_ref, p_dev)[0, 1]),
        "pd_max_abs_diff": float(np.max(np.abs(p_ref - p_dev))),
        "criteria": {"max_auc_diff": DEVICE_MAX_AUC_DIFF,
                     "min_correlation": DEVICE_MIN_CORRELATION,
                     "min_speedup": DEVICE_MIN_SPEEDUP},
    }
    out["equivalent"] = (out["abs_auc_diff"] <= DEVICE_MAX_AUC_DIFF
                         and out["pd_correlation"] >= DEVICE_MIN_CORRELATION)
    out["use_device"] = out["equivalent"] and out["speedup"] >= DEVICE_MIN_SPEEDUP
    return out


def device_check(arm_name: str, device: str, epochs: int = 3) -> dict:
    """Train the first configuration of an arm for a few epochs on CPU and on ``device``.

    One process, so one PyTorch build. Same seed, same initial weights (drawn on
    the CPU), same batch order, float32 on both. Only differences between the
    two runs are kept: the absolute difference of the validation AUC after the
    last epoch, the correlation and the largest absolute difference of the
    validation PDs, and the seconds per epoch (median of the epochs after the
    first, which includes warm-up). The trial models are discarded.
    """
    import os

    log = _logger("device_check")
    runs: dict[str, dict] = {}
    previous = os.environ.get("PD_TORCH_DEVICE")
    try:
        for dev in ("cpu", device):
            os.environ["PD_TORCH_DEVICE"] = dev
            runs[dev] = _device_trial(arm_name, epochs, log)
    finally:
        if previous is None:
            os.environ.pop("PD_TORCH_DEVICE", None)
        else:
            os.environ["PD_TORCH_DEVICE"] = previous
    out = _compare_trials(runs["cpu"], runs[device])
    _log_comparison(log, out)
    _update_json(DEVICE_CHECK_FILE, f"{arm_name}_{device}", out)
    return out


def _log_comparison(log: Callable[[str], None], out: dict) -> None:
    log(f"device check {out['arm']} ({out['cpu_torch']} vs {out['device_torch']}): speedup "
        f"{out['speedup']:.2f}, |dAUC| {out['abs_auc_diff']:.5f}, corr "
        f"{out['pd_correlation']:.5f}, same init {out['same_initial_weights']}, same order "
        f"{out['same_batch_order']} -> use {out['use_device']}")


def device_trial_file(arm_name: str, tag: str) -> Path:
    return OUT_DIR / f"device_trial_{arm_name}_{tag}.joblib"


def device_run(arm_name: str, tag: str, epochs: int = 3) -> Path:
    """Half of a check across environments: one trial on the current device, saved.

    Lets the CPU reference run in the main environment (CPU build of PyTorch)
    and the GPU run in the GPU environment; ``device_compare`` then compares them.
    """
    trial = _device_trial(arm_name, epochs, _logger("device_check"))
    path = device_trial_file(arm_name, tag)
    joblib.dump(trial, path)
    return path


def device_compare(arm_name: str, cpu_tag: str, device_tag: str) -> dict:
    """Compare two saved trials (``device_run``) with the criteria fixed above."""
    ref = joblib.load(device_trial_file(arm_name, cpu_tag))
    dev = joblib.load(device_trial_file(arm_name, device_tag))
    out = _compare_trials(ref, dev)
    _log_comparison(_logger("device_check"), out)
    _update_json(DEVICE_CHECK_FILE, f"{arm_name}_{device_tag}_vs_{cpu_tag}", out)
    return out


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def _save_predictions(arm: str, rows: dict[str, tuple[np.ndarray, pd.Series, np.ndarray,
                                                       np.ndarray]]) -> None:
    frames = []
    for split, (pos, y, raw, cal) in rows.items():
        frames.append(pd.DataFrame({"split": split, "row": pos, config.TARGET: y.to_numpy(),
                                    "pd_raw": raw, "pd": cal}))
    pd.concat(frames, ignore_index=True).to_parquet(OUT_DIR / f"pred_{arm}.parquet")


def _timed(fn: Callable[[], np.ndarray]) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


def _score_and_save(arm: Arm, model, data, train_seconds: float, log, extra: dict) -> None:
    """Calibrate on validation, predict train and validation, save model, predictions, times."""
    (xt, yt), (xv, yv) = data["train"], data["validation"]
    raw_v, inf_v = _timed(lambda: model.predict_raw(xv))
    calibrator, cv = fit_best_calibrator(raw_v, yv.to_numpy())
    model.calibrator = calibrator
    raw_t, inf_t = _timed(lambda: model.predict_raw(xt))
    _save_predictions(arm.name, {
        "train": (np.arange(len(xt)), yt, raw_t, calibrator.transform(raw_t)),
        "validation": (np.arange(len(xv)), yv, raw_v, calibrator.transform(raw_v)),
    })
    joblib.dump(model, OUT_DIR / f"{arm.name}.joblib")
    _update_json(TIMING_FILE, arm.name, {
        "train_seconds": train_seconds, "inference_seconds_train": inf_t,
        "inference_seconds_validation": inf_v, "n_train": len(xt), "n_validation": len(xv),
        "calibration": calibrator.method, **extra,
    })
    cv.to_csv(OUT_DIR / f"calibration_cv_{arm.name}.csv", index=False)
    log(f"{arm.name}: trained in {train_seconds:.0f} s, calibration {calibrator.method}")


def train_lgbm(arm: Arm, log) -> None:
    from pd_model.gbm import tune_gbm

    data = stage_a_data(arm.macro_set)
    (xt, yt), (xv, yv) = data["train"], data["validation"]
    t0 = time.perf_counter()
    model, tuning = tune_gbm(xt, yt, xv, yv)
    seconds = time.perf_counter() - t0
    tuning.to_csv(OUT_DIR / f"tuning_{arm.name}.csv", index=False)
    _score_and_save(arm, model, data, seconds, log,
                    {"selected": tuning.loc[tuning["selected"]].iloc[0].to_dict(),
                     "features": len(model.features)})


def train_network(arm: Arm, log, max_epochs: int | None) -> None:
    from pd_model import neural

    data = stage_a_data(arm.macro_set)
    (xt, yt), (xv, yv) = data["train"], data["validation"]
    t0 = time.perf_counter()
    pre = neural.TabularPreprocessor.fit(xt)
    train, val = neural.Arrays.make(pre, xt, yt), neural.Arrays.make(pre, xv, yv)
    if arm.family == "tabm":
        specs = neural.tabm_specs(max_epochs or config.TABM_MAX_EPOCHS)
    else:
        specs = neural.ftt_specs(max_epochs or config.FTT_MAX_EPOCHS)
    fits, rows = [], []
    for spec in specs:
        fit = neural.fit_network(spec, pre, train, val, log=log)
        fits.append(fit)
        rows.append({"configuration": spec.label(), "max_epochs": spec.max_epochs,
                     "epochs_run": fit.epochs_run, "best_epoch": fit.best_epoch,
                     "validation_auc": fit.best_val_auc, "seconds": fit.seconds})
        fit.history.to_csv(OUT_DIR / f"history_{arm.name}_{spec.label()}.csv", index=False)
    best = max(fits, key=lambda f: f.best_val_auc)
    seconds = time.perf_counter() - t0
    tuning = pd.DataFrame(rows)
    tuning["selected"] = tuning["configuration"] == best.spec.label()
    tuning.to_csv(OUT_DIR / f"tuning_{arm.name}.csv", index=False)
    model = neural.NeuralPD(best.spec, list(xt.columns), pre, best.state_dict)
    _score_and_save(arm, model, data, seconds, log,
                    {"selected": best.spec.label(), "max_epochs": specs[0].max_epochs,
                     "features": xt.shape[1], "torch_threads": _torch_threads(),
                     "device": neural.device_label(),
                     "predict_batch": neural.predict_batch()})


def _torch_threads() -> int:
    import torch

    return torch.get_num_threads()


def train_tabpfn(log, eval_size: int) -> None:
    from pd_model import foundation

    data = stage_a_data("none")
    (xt, yt), (xv, yv) = data["train"], data["validation"]
    context, train_eval = foundation.context_and_train_eval(yt)
    val_pos = foundation.evaluation_sample(len(xv), eval_size)
    model = foundation.fit_foundation(xt.iloc[context], yt.iloc[context])
    raw_v, inf_v = _timed(lambda: model.predict_raw(xv.iloc[val_pos]))
    log(f"a5: validation sample of {len(val_pos)} scored in {inf_v:.0f} s")
    calibrator, cv = fit_best_calibrator(raw_v, yv.iloc[val_pos].to_numpy())
    model.calibrator = calibrator
    raw_t, inf_t = _timed(lambda: model.predict_raw(xt.iloc[train_eval]))
    _save_predictions("a5", {
        "train": (train_eval, yt.iloc[train_eval], raw_t, calibrator.transform(raw_t)),
        "validation": (val_pos, yv.iloc[val_pos], raw_v, calibrator.transform(raw_v)),
    })
    np.save(OUT_DIR / "a5_context_rows.npy", context)
    joblib.dump(model, OUT_DIR / "a5.joblib")
    _update_json(TIMING_FILE, "a5", {
        "train_seconds": model.fit_seconds, "inference_seconds_train": inf_t,
        "inference_seconds_validation": inf_v, "n_train": len(train_eval),
        "n_validation": len(val_pos), "n_context": len(context),
        "calibration": calibrator.method, "predict_batch": foundation.predict_batch(),
    })
    cv.to_csv(OUT_DIR / "calibration_cv_a5.csv", index=False)


def tabpfn_batch_check(rows: int = config.TABPFN_BATCH_CHECK_ROWS,
                       large: int = config.TABPFN_PREDICT_BATCH_LARGE, key: str = "a5") -> dict:
    """Addendum C: are TabPFN PDs bit-for-bit the same with calls of ``large`` rows?

    Same fitted model as A5 (same context, same seed). The first ``rows`` loans of
    the train-evaluation sample are scored in calls of the default size and, inside
    one call of ``large`` loans, together with the following ones. Only equality and
    times are kept: no metric is computed.
    """
    from pd_model import foundation

    log = _logger("a5")
    data = stage_a_data("none")
    xt, yt = data["train"]
    context, train_eval = foundation.context_and_train_eval(yt)
    model = foundation.fit_foundation(xt.iloc[context], yt.iloc[context])
    x = xt.iloc[train_eval[:large]]
    small, sec_small = _timed(lambda: model.predict_raw(
        x.iloc[:rows], batch_size=config.TABPFN_PREDICT_BATCH))
    big, sec_big = _timed(lambda: model.predict_raw(x, batch_size=large))
    out = {"rows_compared": rows, "default_batch": config.TABPFN_PREDICT_BATCH,
           "large_batch": large, "seconds_default_batch": sec_small,
           "seconds_large_batch_call": sec_big,
           "identical": bool(np.array_equal(small, big[:rows])),
           "max_abs_diff": float(np.max(np.abs(small - big[:rows])))}
    np.savez(OUT_DIR / f"tabpfn_batch_check_{key}.npz", rows=train_eval[:rows],
             y=yt.iloc[train_eval[:rows]].to_numpy(), default_batch=small, large_batch=big[:rows])
    log(f"a5 batch check: identical {out['identical']} (max |diff| {out['max_abs_diff']:.3g}); "
        f"{rows} loans in calls of {config.TABPFN_PREDICT_BATCH}: {sec_small:.0f} s, "
        f"{large} loans in one call: {sec_big:.0f} s")
    _update_json(OUT_DIR / "tabpfn_batch_check.json", key, out)
    return out


def a5_lgbm_comparison() -> pd.DataFrame:
    """Addendum E (descriptive, not pre-registered): A5, LightGBM on the context, A1.

    LightGBM with the frozen Part 1 hyperparameters, trained on the same 10,000
    context loans as TabPFN (number of trees by early stopping on validation
    2014, as in Part 1), Platt calibration on the same validation sample as A5.
    A1 is the frozen Part 1 model with its own calibration. Same validation loans
    for all three; inference times measured here on CPU, A5's from its run.
    """
    from pd_model import foundation
    from pd_model.calibration import Calibrator
    from pd_model.gbm import fit_gbm
    from pd_model.report import write_markdown_table

    frozen = joblib.load(config.MODELS_DIR / "gbm.joblib")
    data = stage_a_data("none")
    (xt, yt), (xv, yv) = data["train"], data["validation"]
    context, _ = foundation.context_and_train_eval(yt)
    a5 = load_predictions("a5")
    a5v = a5[a5["split"] == "validation"]
    rows = a5v["row"].to_numpy()
    n_eval = json.loads(TIMING_FILE.read_text())["a5"]["n_validation"]
    assert np.array_equal(rows, foundation.evaluation_sample(len(xv), n_eval))
    xs, ys = xv.iloc[rows], yv.iloc[rows].to_numpy()
    point = {k: frozen.params[k] for k in ("num_leaves", "min_child_samples")}
    t0 = time.perf_counter()
    m10 = fit_gbm(xt.iloc[context], yt.iloc[context], xv, yv, point)
    train10 = time.perf_counter() - t0
    raw10, inf10 = _timed(lambda: m10.predict_raw(xs))
    p10 = Calibrator(method="sigmoid").fit(raw10, ys).transform(raw10)
    raw1, inf1 = _timed(lambda: frozen.predict_raw(xs))
    p1 = frozen.calibrator.transform(raw1)
    timing = json.loads(TIMING_FILE.read_text())
    lgbm_cpu = f"cpu (LightGBM, {os.cpu_count()} threads)"
    specs = [
        ("A5 TabPFN-3.5", config.TABPFN_CONTEXT, "sigmoid", a5v["pd"].to_numpy(),
         timing["a5"]["train_seconds"], timing["a5"]["inference_seconds_validation"],
         "cpu (PyTorch, 8 threads)", "context only, no training"),
        ("LightGBM on the A5 context", config.TABPFN_CONTEXT, "sigmoid", p10, train10, inf10,
         lgbm_cpu, f"{m10.model.best_iteration_} trees (early stopping)"),
        ("A1 LightGBM, full train", len(xt), frozen.calibrator.method, p1,
         timing["a1"]["train_seconds"], inf1, lgbm_cpu,
         f"{frozen.model.best_iteration_} trees (frozen Part 1)"),
    ]
    out = []
    for name, n_train, cal, p, tr_s, inf_s, device, note in specs:
        m = summary_metrics(ys, p)
        out.append({"model": name, "n_train": n_train, "calibration": cal,
                    "n_validation": len(ys), "auc": m["auc"], "gini": m["gini"],
                    "brier": m["brier"], "mean_pd": m["mean_pd"],
                    "default_rate": m["default_rate"], "train_seconds": tr_s,
                    "inference_seconds": inf_s, "inference_ms_per_loan": 1000 * inf_s / len(ys),
                    "device": device, "note": note})
    table = pd.DataFrame(out)
    table.to_csv(OUT_DIR / "a5_comparison_validation.csv", index=False)
    write_markdown_table(table, config.TABLES_DIR / "p2_a5_comparison_validation.md",
                         "A5 vs LightGBM on the same context vs A1, same validation loans "
                         "(descriptive, addendum E)")
    return table


def time_a1(log) -> None:
    """Re-run the frozen Part 1 configuration only to time it; check it reproduces the model."""
    from pd_model.gbm import fit_gbm

    frozen = joblib.load(config.MODELS_DIR / "gbm.joblib")
    data = stage_a_data("none")
    (xt, yt), (xv, yv) = data["train"], data["validation"]
    point = {"num_leaves": frozen.params["num_leaves"],
             "min_child_samples": frozen.params["min_child_samples"]}
    t0 = time.perf_counter()
    refit = fit_gbm(xt, yt, xv, yv, point)
    seconds = time.perf_counter() - t0
    raw_v, inf_v = _timed(lambda: frozen.predict_raw(xv))
    raw_t, inf_t = _timed(lambda: frozen.predict_raw(xt))
    max_diff = float(np.max(np.abs(refit.predict_raw(xv) - raw_v)))
    _save_predictions("a1", {
        "train": (np.arange(len(xt)), yt, raw_t, frozen.calibrator.transform(raw_t)),
        "validation": (np.arange(len(xv)), yv, raw_v, frozen.calibrator.transform(raw_v)),
    })
    _update_json(TIMING_FILE, "a1", {
        "train_seconds": seconds, "train_seconds_note": "selected grid point only (re-run)",
        "inference_seconds_train": inf_t, "inference_seconds_validation": inf_v,
        "n_train": len(xt), "n_validation": len(xv), "calibration": frozen.calibrator.method,
        "refit_best_iteration": int(refit.model.best_iteration_),
        "frozen_best_iteration": int(frozen.model.best_iteration_),
        "refit_max_abs_diff_validation": max_diff,
    })
    log(f"a1: refit {seconds:.0f} s, best iteration {refit.model.best_iteration_} "
        f"(frozen {frozen.model.best_iteration_}), max |diff| {max_diff:.2e}")


def train(arm_name: str, max_epochs: int | None = None,
          eval_size: int = config.TABPFN_EVAL) -> None:
    arm, log = ARMS[arm_name], _logger(arm_name)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if arm.name == "a1":
        time_a1(log)
    elif arm.family == "lgbm":
        train_lgbm(arm, log)
    elif arm.family in ("tabm", "ftt"):
        train_network(arm, log, max_epochs)
    else:
        train_tabpfn(log, eval_size)


# --------------------------------------------------------------------------
# Report (train and validation only)
# --------------------------------------------------------------------------
def load_predictions(arm: str) -> pd.DataFrame | None:
    path = OUT_DIR / f"pred_{arm}.parquet"
    return pd.read_parquet(path) if path.exists() else None


def metrics_rows(arm: str, preds: pd.DataFrame, label: str | None = None) -> list[dict]:
    rows = []
    for split in ("train", "validation"):
        p = preds[preds["split"] == split]
        m = summary_metrics(p[config.TARGET], p["pd"])
        rows.append({"model": label or ARMS[arm].label, "split": split, "n": int(m["n"]),
                     "default_rate": m["default_rate"], "mean_pd": m["mean_pd"],
                     "auc": m["auc"], "gini": m["gini"],
                     "gini_raw": gini(p[config.TARGET], p["pd_raw"]),
                     "ks": m["ks"], "brier": m["brier"]})
    return rows


def a1_on_a5_samples(a1: pd.DataFrame, a5: pd.DataFrame) -> pd.DataFrame:
    """A1 predictions on exactly the loans scored by TabPFN (paired comparison)."""
    keys = a5[["split", "row"]]
    return keys.merge(a1, on=["split", "row"], how="left")


def _device(row: pd.Series) -> str:
    """Device of a timed arm: recorded for the networks run after addendum B, else by family."""
    if isinstance(row.get("device"), str):
        return row["device"]
    family = ARMS[row["arm"]].family
    if family == "lgbm":
        return f"cpu (LightGBM, {os.cpu_count()} threads)"
    threads = row.get("torch_threads")
    threads = int(threads) if pd.notna(threads) else 8
    return f"cpu ({threads} threads)" if family != "tabpfn" else "cpu (PyTorch, 8 threads)"


def _selected(value: object) -> str:
    """Readable selected configuration (LightGBM grid points are stored as dicts)."""
    if isinstance(value, dict):
        return (f"num_leaves={value.get('num_leaves')}, "
                f"min_child_samples={value.get('min_child_samples')}, "
                f"trees={value.get('best_iteration')}")
    return "" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)


def timing_table(t: pd.DataFrame) -> pd.DataFrame:
    """Timing rows with the device always stated, epochs cap and prediction batch."""
    t = t.copy()
    t["device"] = t.apply(_device, axis=1)
    if "selected" in t.columns:
        t["selected"] = t["selected"].map(_selected)
    nets = t["arm"].map(lambda a: ARMS[a].family in ("tabm", "ftt"))
    if "predict_batch" not in t.columns:
        t["predict_batch"] = np.nan
    # networks trained before PD_PREDICT_BATCH existed used the config default
    t.loc[nets & t["predict_batch"].isna(), "predict_batch"] = config.NN_PREDICT_BATCH
    keep = [c for c in ("arm", "device", "train_seconds", "inference_seconds_train",
                        "inference_seconds_validation", "n_train", "n_validation", "max_epochs",
                        "predict_batch", "calibration", "selected") if c in t.columns]
    return t[keep]


def report() -> list[Path]:
    from pd_model.report import write_markdown_table

    rows, timing, calib = [], _read_json(TIMING_FILE), []
    preds = {a: load_predictions(a) for a in ARMS}
    for arm, p in preds.items():
        if p is None:
            continue
        rows += metrics_rows(arm, p)
        v = p[p["split"] == "validation"]
        tab = calibration_table(v[config.TARGET], v["pd"]).assign(model=ARMS[arm].label)
        calib.append(tab)
    if preds.get("a1") is not None and preds.get("a5") is not None:
        rows += metrics_rows("a1", a1_on_a5_samples(preds["a1"], preds["a5"]),
                             "A1 LightGBM on the A5 samples")
    metrics = pd.DataFrame(rows)
    t = pd.DataFrame(timing).T.reset_index(names="arm")
    out = [
        write_markdown_table(metrics, config.TABLES_DIR / "p2_stage_a_metrics.md",
                             "Stage A: train 2007-2013 and validation 2014 (calibrated PD; "
                             "gini_raw before calibration). Validation is also used for "
                             "tuning, early stopping and calibration."),
    ]
    if not t.empty:
        t = timing_table(t)
        out.append(write_markdown_table(t, config.TABLES_DIR / "p2_timing.md",
                                        "Stage A: training and inference times (seconds), "
                                        "with the device; CPU and GPU times are never compared"))
    if calib:
        out.append(write_markdown_table(pd.concat(calib, ignore_index=True),
                                        config.TABLES_DIR / "p2_stage_a_calibration_validation.md",
                                        "Stage A: calibration by decile on validation 2014"))
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("estimate")
    e.add_argument("arm", choices=[a for a in ARMS if a != "a1"])
    t = sub.add_parser("train")
    t.add_argument("arm", choices=list(ARMS))
    t.add_argument("--max-epochs", type=int, default=None, help="halved epochs (rule 4.5)")
    t.add_argument("--eval-size", type=int, default=config.TABPFN_EVAL)
    d = sub.add_parser("devicecheck")
    d.add_argument("arm", choices=["a3", "a4", "a6", "a7"])
    d.add_argument("device", help="cuda (ROCm or CUDA build) or dml (DirectML)")
    d.add_argument("--epochs", type=int, default=3)
    r = sub.add_parser("devicerun", help="one trial on PD_TORCH_DEVICE, saved under TAG")
    r.add_argument("arm", choices=["a3", "a4", "a6", "a7"])
    r.add_argument("tag", help="e.g. cpu_main or gpu")
    r.add_argument("--epochs", type=int, default=3)
    c = sub.add_parser("devicecompare", help="compare two saved trials")
    c.add_argument("arm", choices=["a3", "a4", "a6", "a7"])
    c.add_argument("cpu_tag")
    c.add_argument("device_tag")
    b = sub.add_parser("tabpfnbatchcheck", help="addendum C: TabPFN PDs equal with large calls?")
    b.add_argument("--key", default="a5", help="key in tabpfn_batch_check.json")
    sub.add_parser("a5compare", help="addendum E: A5 vs LightGBM on the context vs A1")
    sub.add_parser("report")
    args = parser.parse_args(argv)
    if args.command == "estimate":
        print(json.dumps(estimate(args.arm), indent=2, default=str))
    elif args.command == "devicecheck":
        print(json.dumps(device_check(args.arm, args.device, args.epochs), indent=2))
    elif args.command == "devicerun":
        print(device_run(args.arm, args.tag, args.epochs))
    elif args.command == "devicecompare":
        print(json.dumps(device_compare(args.arm, args.cpu_tag, args.device_tag), indent=2))
    elif args.command == "tabpfnbatchcheck":
        out = tabpfn_batch_check(key=args.key)
        print(json.dumps(out, indent=2))
        sys.exit(0 if out["identical"] else 3)
    elif args.command == "a5compare":
        print(a5_lgbm_comparison().to_string(index=False))
    elif args.command == "train":
        train(args.arm, args.max_epochs, args.eval_size)
    else:
        for path in report():
            print(path)
    sys.stdout.flush()


if __name__ == "__main__":
    from pd_model.stage_a import main as _main

    _main()
