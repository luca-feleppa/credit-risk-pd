"""Part 2, milestone P2-4: the single evaluation on the test year 2015.

The test was already observed in Part 1 (default rate 14.89%, Part 1 Gini and
underestimation known): every result here is labelled "test already observed".
Rules: PREREGISTRATION_v2.md sections 4.7 and 5.4, addenda A.4, A.5 and G.

Steps::

    python -m pd_model.final_p2 freeze    # SHA-256 of every artifact, before the test
    python -m pd_model.final_p2 predict   # the only step that reads the test: once
    python -m pd_model.final_p2 metrics   # metrics and tables from the saved predictions
    python -m pd_model.final_p2 figure    # figure of the comparisons from results.json

``predict`` refuses to start if the artifacts differ from the freeze file or if
the test was already predicted (marker file). Predictions are saved per arm as
soon as they exist; ``predict --resume`` only scores the arms still missing
after an interruption, never an arm already scored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from pd_model import config, macro, stage_b
from pd_model.evaluate import (
    bootstrap_gini_difference,
    bootstrap_metric,
    brier,
    calibration_table,
    gini,
    load_splits,
    model_feature_columns,
    psi,
    psi_label,
    summary_metrics,
)
from pd_model.stage_a import (
    ARMS,
    MACRO_SETS,
    OUT_DIR,
    add_state_deviations,
    load_predictions,
    state_month_means,
)

FINAL_DIR: Path = OUT_DIR / "final"
FREEZE_FILE: Path = config.REPORTS_DIR / "prereg_v2_freeze.json"
MARKER: Path = FINAL_DIR / "test_predicted.json"
TIMING_FILE: Path = FINAL_DIR / "timing_test.json"
A5_TEST_SAMPLE: int = config.TABPFN_EVAL_FALLBACK  # section 4.4 fallback, applied to both sets
PREDICT_ORDER: tuple[str, ...] = ("a1", "a2", "a2s", "a3", "a4", "a6", "a7", "a5")
OBSERVED_2015_PART1: float = 0.1489
PART1_CALIBRATED_MEAN_PD_2015: float = 0.137
BONFERRONI_LEVEL: float = 1 - 0.05 / 4
PRACTICAL_GINI: float = 0.01


@dataclass(frozen=True)
class Comparison:
    label: str
    model: str
    bench: str
    kind: str  # primary, secondary, informative
    question: str

    @property
    def level(self) -> float:
        return BONFERRONI_LEVEL if self.kind == "primary" else 0.95


COMPARISONS: tuple[Comparison, ...] = (
    Comparison("A3 - A1 (TabM vs LightGBM)", "a3", "a1", "primary", "D1"),
    Comparison("A6 - A1 (FT-Transformer vs LightGBM)", "a6", "a1", "primary", "D1"),
    Comparison("A5 - A1 (TabPFN vs LightGBM, same loans)", "a5", "a1", "primary", "D1"),
    Comparison("A2 - A1 (LightGBM with vs without state macro)", "a2", "a1", "primary", "D2"),
    Comparison("A4 - A3 (TabM with vs without macro)", "a4", "a3", "secondary", "D2"),
    Comparison("A7 - A6 (FT-Transformer with vs without macro)", "a7", "a6", "secondary", "D2"),
    Comparison("A2s - A1 (sensitivity A.4)", "a2s", "a1", "informative", "D2"),
    Comparison("A2s - A2 (sensitivity A.4)", "a2s", "a2", "informative", "D2"),
)


# --------------------------------------------------------------------------
# Freeze and single-run guard
# --------------------------------------------------------------------------
def artifact_paths() -> dict[str, Path]:
    """Every file whose content determines the test predictions."""
    paths = {"a1": config.MODELS_DIR / "gbm.joblib"}
    paths |= {a: OUT_DIR / f"{a}.joblib" for a in ARMS if a != "a1"}
    paths |= {
        "features": config.FEATURES_PARQUET,
        "macro_state": config.MACRO_STATE_PARQUET,
        "macro_national": config.MACRO_NATIONAL_PARQUET,
        "stage_b_base_pd": stage_b.OUT_DIR / "base_pd_2010_2014.parquet",
    }
    return paths


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_freeze(path: Path = FREEZE_FILE, artifacts: dict[str, Path] | None = None) -> dict:
    """SHA-256 of the artifacts, written once before the test is read."""
    if path.exists():
        raise RuntimeError(f"{path} already exists: the freeze is written once")
    hashes = {k: _sha256(p) for k, p in (artifacts or artifact_paths()).items()}
    path.write_text(json.dumps({"sha256": hashes}, indent=2) + "\n", encoding="utf-8")
    return hashes


def verify_freeze(path: Path = FREEZE_FILE, artifacts: dict[str, Path] | None = None) -> None:
    if not path.exists():
        raise RuntimeError(f"No freeze file {path}: run the freeze step first")
    frozen = json.loads(path.read_text(encoding="utf-8"))["sha256"]
    current = {k: _sha256(p) for k, p in (artifacts or artifact_paths()).items()}
    changed = sorted(k for k in current if frozen.get(k) != current[k])
    if changed or set(frozen) != set(current):
        raise RuntimeError(f"Artifacts differ from the freeze: {changed or 'key sets differ'}")


def guard(marker: Path = MARKER, resume: bool = False) -> None:
    """Refuse a second prediction run on the test (``resume`` only completes missing arms)."""
    if marker.exists() and not resume:
        raise RuntimeError(f"The test was already predicted ({marker}); it is used only once")
    if resume and not marker.exists():
        raise RuntimeError("Nothing to resume: the test prediction has not started")


# --------------------------------------------------------------------------
# Feature matrices (same construction as stage_a.stage_a_data)
# --------------------------------------------------------------------------
def feature_matrix(df: pd.DataFrame, features: list[str], macro_set: str,
                   state: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    X = df[features].copy()
    extra = list(MACRO_SETS[macro_set])
    if extra:
        m = macro.attach_macro(df, state, national)
        m = add_state_deviations(df, m, state_month_means(state))
        X = pd.concat([X, m[extra]], axis=1)
    return X


def _device(arm: str) -> str:
    family = ARMS[arm].family
    if family == "lgbm":
        return f"cpu (LightGBM, {os.cpu_count()} threads)"
    import torch

    return f"cpu (PyTorch, {torch.get_num_threads()} threads)"


def pred_path(arm: str) -> Path:
    return FINAL_DIR / f"pred_test_{arm}.parquet"


# --------------------------------------------------------------------------
# The single prediction run
# --------------------------------------------------------------------------
def predict_test(resume: bool = False, log: Callable[[str], None] = print) -> None:
    from pd_model import foundation

    guard(resume=resume)
    verify_freeze()
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    if not resume:
        MARKER.write_text(json.dumps({"started": time.strftime("%Y-%m-%d %H:%M:%S")}),
                          encoding="utf-8")
    log("TEST 2015 (already observed in Part 1): loading it now, predictions run once")
    splits = load_splits(include_test=True)
    test, features = splits["test"], model_feature_columns(splits["train"])
    if set(pd.to_datetime(test[config.DATE_COL]).dt.year) != {2015}:
        raise ValueError("The test split must contain the loans issued in 2015 only")
    y = test[config.TARGET].astype(int).to_numpy()
    month = pd.to_datetime(test[config.DATE_COL]).dt.to_period("M").dt.to_timestamp().to_numpy()
    state = pd.read_parquet(config.MACRO_STATE_PARQUET)
    national = pd.read_parquet(config.MACRO_NATIONAL_PARQUET)
    paths = artifact_paths()
    for arm in PREDICT_ORDER:
        if pred_path(arm).exists():
            log(f"{arm}: already predicted, skipped")
            continue
        model = joblib.load(paths[arm])
        X = feature_matrix(test, features, ARMS[arm].macro_set, state, national)
        rows = (foundation.evaluation_sample(len(X), A5_TEST_SAMPLE) if arm == "a5"
                else np.arange(len(X)))
        t0 = time.perf_counter()
        raw = np.asarray(model.predict_raw(X.iloc[rows]), dtype=float)
        seconds = time.perf_counter() - t0
        cal = model.calibrator.transform(raw)
        pd.DataFrame({"row": rows, stage_b.MONTH: month[rows], config.TARGET: y[rows],
                      "pd_raw": raw, "pd": cal}) \
            .to_parquet(pred_path(arm), index=False)
        timing = json.loads(TIMING_FILE.read_text(encoding="utf-8")) if TIMING_FILE.exists() else {}
        timing[arm] = {"inference_seconds_test": seconds, "n_test": int(len(rows)),
                       "device": _device(arm), "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
        TIMING_FILE.write_text(json.dumps(timing, indent=2), encoding="utf-8")
        log(f"{arm}: {len(rows)} test loans scored in {seconds:.0f} s")
    done = json.loads(MARKER.read_text(encoding="utf-8"))
    done["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    MARKER.write_text(json.dumps(done), encoding="utf-8")


# --------------------------------------------------------------------------
# Metrics from saved predictions (stage A)
# --------------------------------------------------------------------------
def load_test_predictions(arms: tuple[str, ...] = PREDICT_ORDER) -> dict[str, pd.DataFrame]:
    return {a: pd.read_parquet(pred_path(a)) for a in arms}


def _paired(preds: dict[str, pd.DataFrame], a: str, b: str) -> pd.DataFrame:
    """Predictions of a and b on the same loans (A5 defines the rows when involved)."""
    merged = preds[a][["row", config.TARGET, "pd", "pd_raw"]].merge(
        preds[b][["row", "pd", "pd_raw"]], on="row", suffixes=("_a", "_b"), validate="1:1")
    return merged


def arm_metrics(preds: dict[str, pd.DataFrame], train: dict[str, pd.DataFrame],
                n_boot: int = config.N_BOOTSTRAP) -> pd.DataFrame:
    """Test metrics of every arm, bootstrap CI of its Gini and PSI of its PD vs train."""
    rows = []
    for arm, p in preds.items():
        y, pd_ = p[config.TARGET].to_numpy(float), p["pd"].to_numpy(float)
        m = summary_metrics(y, pd_)
        ci = bootstrap_metric(y, pd_, gini, n_boot=n_boot)
        value = psi(train[arm]["pd"].to_numpy(float), pd_)
        rows.append({"model": ARMS[arm].label, "arm": arm, "n": int(m["n"]),
                     "default_rate": m["default_rate"], "mean_pd": m["mean_pd"],
                     "auc": m["auc"], "gini": m["gini"], "gini_ci95_low": ci.low,
                     "gini_ci95_high": ci.high,
                     "gini_raw": gini(y, p["pd_raw"].to_numpy(float)), "ks": m["ks"],
                     "brier": m["brier"], "psi_pd_train_vs_test": value,
                     "psi_reading": psi_label(value)})
    return pd.DataFrame(rows)


def comparison_rows(preds: dict[str, pd.DataFrame], validation: dict[str, pd.DataFrame],
                    comparisons: tuple[Comparison, ...] = COMPARISONS,
                    n_boot: int = config.N_BOOTSTRAP) -> pd.DataFrame:
    """Paired bootstrap of the Gini differences with the pre-registered decision rules."""
    rows = []
    for c in comparisons:
        if c.model not in preds or c.bench not in preds:
            continue
        both = _paired(preds, c.model, c.bench)
        y = both[config.TARGET].to_numpy(float)
        res = bootstrap_gini_difference(y, both["pd_a"].to_numpy(float),
                                        both["pd_b"].to_numpy(float), n_boot=n_boot,
                                        level=c.level)
        val = _paired(validation, c.model, c.bench)
        val_diff = (gini(val[config.TARGET], val["pd_a"]) - gini(val[config.TARGET], val["pd_b"]))
        raw_diff = gini(y, both["pd_raw_a"]) - gini(y, both["pd_raw_b"])
        significant = bool(res.point > 0 and res.low > 0)
        rows.append({
            "comparison": c.label, "kind": c.kind, "question": c.question, "n": len(both),
            "gini_model": gini(y, both["pd_a"]), "gini_bench": gini(y, both["pd_b"]),
            "difference": res.point, "ci_level": c.level, "ci_low": res.low,
            "ci_high": res.high, "resamples": res.n_boot,
            "difference_raw_pd": raw_diff, "validation_difference": val_diff,
            "success": significant if c.kind == "primary" else None,
            "significant": significant,
            "ci_excludes_zero": ("above" if res.low > 0 else "below" if res.high < 0 else "no"),
            "practical_relevance": (None if not significant
                                    else ("limited" if res.point < PRACTICAL_GINI else "yes")),
            "robust": (None if not significant else bool(val_diff >= 0)),
        })
    return pd.DataFrame(rows)


def validation_predictions(arms: tuple[str, ...] = PREDICT_ORDER) -> dict[str, pd.DataFrame]:
    """Stage A validation predictions; A1 restricted to the A5 sample is added as needed."""
    out = {}
    for a in arms:
        p = load_predictions(a)
        out[a] = p[p["split"] == "validation"].reset_index(drop=True)
    return out


def train_predictions(arms: tuple[str, ...] = PREDICT_ORDER) -> dict[str, pd.DataFrame]:
    out = {}
    for a in arms:
        p = load_predictions(a)
        out[a] = p[p["split"] == "train"].reset_index(drop=True)
    return out


def calibration_rows(preds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.concat([calibration_table(p[config.TARGET], p["pd"]).assign(model=ARMS[a].label)
                      for a, p in preds.items()], ignore_index=True)


def a1_on_a5_rows(preds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """A1 on exactly the test loans scored by TabPFN (for the A5 table row)."""
    return preds["a5"][["row"]].merge(preds["a1"], on="row", how="left", validate="1:1")


# --------------------------------------------------------------------------
# Stage B, secondary result on 2015
# --------------------------------------------------------------------------
def stage_b_2015(window: pd.DataFrame, test: pd.DataFrame) -> dict:
    """B0, B1, B2 on 2015: fitted on the 2010-2014 window with the rolling-origin base PD.

    ``test`` needs the target, ``pd_base`` (Part 1 raw PD), issue month and the macro.
    """
    fits = {"B1": stage_b.fit_level_model(window, ()),
            "B2": stage_b.fit_level_model(window, stage_b.MACRO)}
    pred = test[[stage_b.MONTH, config.TARGET, "pd_base"]].copy()
    pred["B0"] = pred["pd_base"]
    pred["B1"] = stage_b.predict_level_model(fits["B1"], test, ())
    pred["B2"] = stage_b.predict_level_model(fits["B2"], test, stage_b.MACRO)
    y = pred[config.TARGET].to_numpy(float)
    summary = pd.DataFrame([{
        "model": m, "loans": len(pred), "observed": y.mean(), "mean_pd": pred[m].mean(),
        "error": pred[m].mean() - y.mean(), "brier": brier(y, pred[m].to_numpy()),
        "log_loss": stage_b.log_loss(y, pred[m].to_numpy()),
    } for m in stage_b.MODELS])
    coefs = pd.DataFrame([{
        "model": name, "term": t, "coef": float(r.params[t]), "se_cluster": float(r.bse[t]),
        "p_value": float(r.pvalues[t]), "expected_sign": stage_b.EXPECTED_SIGN.get(t, 0),
        "obtained_sign": int(np.sign(r.params[t])), "loans": int(r.nobs),
        "months": int(window[stage_b.MONTH].nunique()),
    } for name, r in fits.items() for t in r.params.index])
    calib = pd.concat([calibration_table(pred[config.TARGET], pred[m]).assign(model=m)
                       for m in stage_b.MODELS], ignore_index=True)
    return {"summary": summary, "coefficients": coefs, "calibration": calib,
            "by_month": stage_b.by_period(pred, stage_b.MONTH)}


def stage_b_test_frame(a1_test: pd.DataFrame) -> pd.DataFrame:
    """2015 loans with the Part 1 raw PD (A1 ``pd_raw``) as base PD and the national macro.

    Built from the saved A1 test predictions, so the test is not read again.
    """
    frame = a1_test[["row", stage_b.MONTH, config.TARGET, "pd_raw"]] \
        .rename(columns={"pd_raw": "pd_base"}).sort_values("row").reset_index(drop=True)
    national = pd.read_parquet(config.MACRO_NATIONAL_PARQUET)[[macro.ISSUE_MONTH,
                                                               *stage_b.MACRO]]
    frame = frame.merge(national.rename(columns={macro.ISSUE_MONTH: stage_b.MONTH}),
                        on=stage_b.MONTH, how="left", validate="many_to_one")
    if frame[list(stage_b.MACRO)].isna().any().any():
        raise ValueError("Missing national macro values in 2015")
    return frame


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
NOTE = "TEST 2015, ALREADY OBSERVED IN PART 1"


def metrics(preds: dict[str, pd.DataFrame] | None = None, label: str = NOTE,
            out_prefix: str = "p2_test", with_stage_b: bool = True,
            tables_dir: Path = config.TABLES_DIR) -> dict:
    from pd_model.report import write_markdown_table

    preds = preds or load_test_predictions()
    arms = tuple(preds)
    table = arm_metrics(preds, train_predictions(arms))
    a1_same = a1_on_a5_rows(preds)
    extra = arm_metrics({"a1": a1_same}, {"a1": train_predictions(("a1",))["a1"]})
    extra["model"] = "A1 LightGBM on the A5 test sample"
    table = pd.concat([table, extra], ignore_index=True)
    val = validation_predictions(arms)
    comps = comparison_rows(preds, val)
    t = tables_dir
    write_markdown_table(table, t / f"{out_prefix}_metrics.md",
                         f"Stage A on the {label}: calibrated PD, 95% bootstrap CI of the Gini, "
                         "PSI of the PD against train")
    write_markdown_table(comps, t / f"{out_prefix}_comparisons.md",
                         f"Stage A on the {label}: paired bootstrap of Gini differences "
                         "(primary at 98.75%, Bonferroni for 4; others at 95%)")
    write_markdown_table(calibration_rows(preds), t / f"{out_prefix}_calibration.md",
                         f"Stage A on the {label}: calibration by decile")
    out = {"metrics": table, "comparisons": comps}
    if TIMING_FILE.exists() and out_prefix == "p2_test":
        timing = pd.DataFrame(json.loads(TIMING_FILE.read_text(encoding="utf-8"))).T
        write_markdown_table(timing.reset_index(names="arm"), t / "p2_test_timing.md",
                             "Test 2015: inference times (seconds) with the device")
    if with_stage_b:
        window = pd.read_parquet(stage_b.OUT_DIR / "base_pd_2010_2014.parquet")
        b = stage_b_2015(window, stage_b_test_frame(preds["a1"]))
        b["summary"]["part1_calibrated_mean_pd"] = PART1_CALIBRATED_MEAN_PD_2015
        write_markdown_table(b["summary"], t / "p2_stage_b_2015.md",
                             f"Stage B, secondary result on the {label}: mean PD vs observed")
        write_markdown_table(b["coefficients"], t / "p2_stage_b_2015_coefficients.md",
                             "Stage B coefficients on the 2010-2014 window (applied to 2015)")
        write_markdown_table(b["calibration"], t / "p2_stage_b_2015_calibration.md",
                             f"Stage B on the {label}: calibration by decile")
        write_markdown_table(b["by_month"], t / "p2_stage_b_2015_by_month.md",
                             f"Stage B on the {label}: observed rate and mean PD by issue month")
        out["stage_b"] = b
    summary = {"comparisons": comps.to_dict(orient="records"),
               "metrics": table.to_dict(orient="records")}
    if with_stage_b:
        summary["stage_b_2015"] = out["stage_b"]["summary"].to_dict(orient="records")
    if out_prefix == "p2_test":
        (FINAL_DIR / "results.json").write_text(json.dumps(summary, indent=2, default=str),
                                                encoding="utf-8")
    return out


# --------------------------------------------------------------------------
# Figure (from the saved results, the test is not read)
# --------------------------------------------------------------------------
FIGURE_FILE: Path = config.FIGURES_DIR / "p2_test_comparisons.png"
PRIMARY_COLOR: str = "#2b6cb0"
OTHER_COLOR: str = "#7f7f7f"


def plot_comparisons(comps: pd.DataFrame, path: Path = FIGURE_FILE) -> Path:
    """Gini differences with their CIs: primary at 98.75%, the others at 95%."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from pd_model.report import save_figure

    rows = comps.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.axvspan(-PRACTICAL_GINI, PRACTICAL_GINI, color="#eeeeee", linewidth=0, zorder=0)
    ax.axvline(0, color="#1a1a1a", linewidth=1, zorder=1)
    for i, r in rows.iterrows():
        primary = r["kind"] == "primary"
        color = PRIMARY_COLOR if primary else OTHER_COLOR
        ax.plot([r["ci_low"], r["ci_high"]], [i, i], color=color, linewidth=2, zorder=2)
        ax.plot(r["difference"], i, "o", color=color, markersize=8, zorder=3,
                markerfacecolor=color if primary else "white")
        d = r["difference"]
        ax.text(d, i + 0.28, f"{d:+.5f}" if abs(d) < 0.0005 else f"{d:+.4f}", ha="center",
                fontsize=8)
    n_other = int((rows["kind"] != "primary").sum())
    ax.axhline(n_other - 0.5, color="#bbbbbb", linewidth=0.8, linestyle="--")
    names = {"a1": "LightGBM", "a2": "LightGBM+macro", "a2s": "LightGBM+macro dev.",
             "a3": "TabM", "a4": "TabM+macro", "a5": "TabPFN", "a6": "FT-Transf.",
             "a7": "FT-Transf.+macro"}
    labels = []
    for c, n in zip(rows["comparison"], rows["n"], strict=True):
        a, b = c.split(" (")[0].split(" - ")
        label = f"{a} − {b}: {names[a.lower()]} vs {names[b.lower()]}"
        labels.append(label + (f" (n={n:,})" if n < 100_000 else ""))
    ax.set_yticks(range(len(rows)), labels)
    ax.set_ylim(-0.5, len(rows) - 0.3)
    ax.set_xlim(-0.045, 0.02)
    ax.set_xlabel("Gini difference on test 2015 (paired bootstrap, 1,000 resamples)")
    ax.plot([], [], "o-", color=PRIMARY_COLOR, label="primary, 98.75% CI (Bonferroni for 4)")
    ax.plot([], [], "o-", color=OTHER_COLOR, markerfacecolor="white",
            label="secondary / informative, 95% CI")
    ax.fill_between([], [], color="#eeeeee", label="|difference| < 0.01: limited relevance")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax.set_title("Only TabM beats the Part 1 LightGBM (+0.007 Gini); TabPFN on CPU is 0.025 "
                 "worse\nTest 2015 already observed in Part 1 (A1 only); TabPFN on a fixed "
                 "sample of 20,000 loans", fontsize=9.5, loc="right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.3)
    return save_figure(fig, path)


def figure(results_file: Path = FINAL_DIR / "results.json", path: Path = FIGURE_FILE) -> Path:
    comps = pd.DataFrame(json.loads(results_file.read_text(encoding="utf-8"))["comparisons"])
    return plot_comparisons(comps, path)


def dry_run(tables_dir: Path) -> dict:
    """The whole metrics path on the validation predictions, before touching the test."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    return metrics(validation_predictions(), label="validation 2014 (dry run)",
                   out_prefix="dryrun_p2", with_stage_b=False, tables_dir=tables_dir)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["freeze", "predict", "metrics", "dryrun", "figure"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dryrun-dir", type=Path, default=FINAL_DIR / "dryrun")
    args = parser.parse_args(argv)
    if args.step == "freeze":
        for k, v in write_freeze().items():
            print(v, k)
    elif args.step == "predict":
        def log(msg: str) -> None:
            line = f"[{time.strftime('%H:%M:%S')}] {msg}"
            print(line, flush=True)
            with (OUT_DIR / "logs" / "final_p2.log").open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        predict_test(resume=args.resume, log=log)
    elif args.step == "figure":
        print(figure())
    else:
        out = metrics() if args.step == "metrics" else dry_run(args.dryrun_dir)
        with pd.option_context("display.width", 250, "display.max_columns", 30):
            print(out["metrics"].to_string(index=False))
            print(out["comparisons"].to_string(index=False))
            if "stage_b" in out:
                print(out["stage_b"]["summary"].to_string(index=False))
                print(out["stage_b"]["coefficients"].to_string(index=False))


if __name__ == "__main__":
    main()

