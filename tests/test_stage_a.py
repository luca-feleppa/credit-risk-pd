"""Stage A building blocks on synthetic data: preprocessing, networks, samples, deviations."""

from __future__ import annotations

import ast
import inspect

import numpy as np
import pandas as pd
import pytest
import torch

from pd_model import config, foundation, macro, neural, stage_a


@pytest.fixture
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(config.SEED)
    n = 600
    x = rng.normal(size=n)
    df = pd.DataFrame({
        "income": np.exp(rng.normal(10, 1, n)),
        "score": x,
        "util": np.where(rng.random(n) < 0.2, np.nan, rng.random(n)),
        "flag_missing": rng.integers(0, 2, n).astype("int8"),
        "home": pd.Series(rng.choice(["RENT", "OWN", "MORTGAGE"], n), dtype="string"),
    })
    df["y"] = (rng.random(n) < 1 / (1 + np.exp(-(2 * x - 1.5)))).astype(int)
    return df


# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------
def test_preprocessor_roles_and_shapes(frame):
    X = frame.drop(columns="y")
    pre = neural.TabularPreprocessor.fit(X)
    assert pre.numeric == ["income", "score", "util"]
    assert pre.binary == ["flag_missing"]
    assert pre.categorical == ["home"] and pre.cardinalities == [4]
    x_num, x_cat = pre.transform(X)
    assert x_num.shape == (len(X), 4) and x_num.dtype == np.float32
    assert not np.isnan(x_num).any()  # missing -> 0 after the quantile transform
    assert set(np.unique(x_num[:, 3])) <= {0.0, 1.0}  # binaries untouched
    assert abs(float(np.median(x_num[:, 1]))) < 0.1  # quantile-normal numerics


def test_preprocessor_maps_unseen_category_to_extra_code(frame):
    X = frame.drop(columns="y")
    pre = neural.TabularPreprocessor.fit(X)
    new = X.head(2).copy()
    new["home"] = pd.Series(["OTHER", None], dtype="string").to_numpy()
    _, x_cat = pre.transform(new)
    assert list(x_cat[:, 0]) == [3, 3]


def test_preprocessor_uses_train_quantiles_only(frame):
    X = frame.drop(columns="y")
    pre = neural.TabularPreprocessor.fit(X)
    shifted = X.copy()
    shifted["score"] = shifted["score"] + 100  # far outside the train range
    x_num, _ = pre.transform(shifted)
    assert x_num[:, 1].min() > 4  # clipped at the top of the train distribution


# --------------------------------------------------------------------------
# Networks
# --------------------------------------------------------------------------
@pytest.mark.parametrize("spec", [
    neural.NetSpec("tabm", {"n_blocks": 1, "d_block": 16}, max_epochs=3, patience=2),
    neural.NetSpec("ftt", {}, max_epochs=2, patience=1),
], ids=["tabm", "ftt"])
def test_networks_train_and_predict_probabilities(frame, spec):
    X, y = frame.drop(columns="y"), frame["y"]
    pre = neural.TabularPreprocessor.fit(X)
    data = neural.Arrays.make(pre, X, y)
    fit = neural.fit_network(spec, pre, data, data, batch_size=128)
    assert 1 <= fit.best_epoch <= fit.epochs_run <= spec.max_epochs
    model = neural.NeuralPD(spec, list(X.columns), pre, fit.state_dict)
    p = model.predict_proba(X)
    assert p.shape == (len(X),) and ((p > 0) & (p < 1)).all()
    np.testing.assert_allclose(p, model.predict_proba(X))  # deterministic in eval mode


def test_tabm_learns_the_signal(frame):
    X, y = frame.drop(columns="y"), frame["y"]
    pre = neural.TabularPreprocessor.fit(X)
    data = neural.Arrays.make(pre, X, y)
    spec = neural.NetSpec("tabm", {"n_blocks": 1, "d_block": 32}, max_epochs=15, patience=15)
    fit = neural.fit_network(spec, pre, data, data, batch_size=64)
    assert fit.best_val_auc > 0.75


def test_device_defaults_to_cpu_and_cpu_runs_are_reproducible(frame, monkeypatch):
    monkeypatch.delenv("PD_TORCH_DEVICE", raising=False)
    assert neural.torch_device() == torch.device("cpu")
    assert neural.device_label().startswith("cpu")
    X, y = frame.drop(columns="y"), frame["y"]
    pre = neural.TabularPreprocessor.fit(X)
    data = neural.Arrays.make(pre, X, y)
    assert data.to(torch.device("cpu")) is data
    spec = neural.NetSpec("tabm", {"n_blocks": 1, "d_block": 16}, max_epochs=2, patience=2)
    runs = [neural.fit_network(spec, pre, data, data, batch_size=128) for _ in range(2)]
    monkeypatch.setenv("PD_TORCH_DEVICE", "cpu")
    runs.append(neural.fit_network(spec, pre, data, data, batch_size=128))
    for other in runs[1:]:
        for k, v in runs[0].state_dict.items():
            assert v.device.type == "cpu"
            assert torch.equal(v, other.state_dict[k])


def test_device_trials_save_compare_and_match_on_cpu(frame, monkeypatch, tmp_path):
    X, y = frame.drop(columns="y"), frame["y"]
    split = {"train": (X.iloc[:400], y.iloc[:400]), "validation": (X.iloc[400:], y.iloc[400:])}
    monkeypatch.setattr(stage_a, "stage_a_data", lambda macro_set: split)
    monkeypatch.setattr(stage_a, "OUT_DIR", tmp_path)
    monkeypatch.setattr(stage_a, "DEVICE_CHECK_FILE", tmp_path / "device_check.json")
    monkeypatch.setattr(stage_a, "_logger", lambda name: lambda msg: None)
    monkeypatch.setattr(neural, "tabm_specs", lambda: [neural.NetSpec(
        "tabm", {"n_blocks": 1, "d_block": 16}, max_epochs=2, patience=2)])
    monkeypatch.setenv("PD_TORCH_DEVICE", "cpu")
    for tag in ("ref", "other"):
        assert stage_a.device_run("a3", tag, epochs=2).exists()
    out = stage_a.device_compare("a3", "ref", "other")
    assert out["same_initial_weights"] and out["same_batch_order"]
    assert out["abs_auc_diff"] == 0 and out["pd_max_abs_diff"] == 0
    assert out["equivalent"]
    assert "a3_other_vs_ref" in (tmp_path / "device_check.json").read_text()


def test_predict_proba_slices_match_index_batches(frame):
    X = frame.drop(columns="y")
    pre = neural.TabularPreprocessor.fit(X)
    data = neural.Arrays.make(pre, X)
    torch.manual_seed(0)
    net = neural.TabMNet(pre.n_num, pre.cardinalities, n_blocks=1, d_block=8, k=4).eval()
    with torch.inference_mode():
        ref = torch.sigmoid(net(*data.batch(torch.arange(len(data))))).mean(dim=1).numpy()
    np.testing.assert_allclose(neural.predict_proba(net, data, batch_size=7), ref, rtol=1e-6)


def test_tabm_outputs_one_logit_per_member():
    net = neural.TabMNet(3, [4], n_blocks=1, d_block=8, k=5)
    out = net(torch.zeros(2, 3), torch.zeros(2, 1, dtype=torch.long))
    assert out.shape == (2, 5)


def test_grid_order_and_specs():
    specs = neural.tabm_specs()
    assert [s.label() for s in specs] == ["tabm_n_blocks2_d_block256", "tabm_n_blocks2_d_block512",
                                          "tabm_n_blocks3_d_block256", "tabm_n_blocks3_d_block512"]
    assert neural.ftt_specs()[0].max_epochs == config.FTT_MAX_EPOCHS
    assert neural.tabm_specs(50)[0].max_epochs == 50


# --------------------------------------------------------------------------
# TabPFN samples and encoding (no model download in tests)
# --------------------------------------------------------------------------
def test_context_and_train_eval_are_disjoint_and_stratified():
    rng = np.random.default_rng(0)
    y = pd.Series((rng.random(50_000) < 0.13).astype(int))
    context, evaluation = foundation.context_and_train_eval(y, n_context=5_000, n_eval=4_000)
    assert len(context) == 5_000 and len(evaluation) == 4_000
    assert not set(context) & set(evaluation)
    assert abs(y.iloc[context].mean() - y.mean()) < 0.002
    again, _ = foundation.context_and_train_eval(y, n_context=5_000, n_eval=4_000)
    np.testing.assert_array_equal(context, again)


def test_foundation_encoder(frame):
    X = frame.drop(columns="y")
    enc = foundation.FoundationEncoder.fit(X)
    assert enc.categorical_indices == [4]
    out = enc.transform(X.head(3))
    assert out.shape == (3, 5) and np.isfinite(out[:, 4]).all()


def test_foundation_predict_batch_default_and_override(frame, monkeypatch):
    calls = []

    class Stub:
        def predict_proba(self, x):
            calls.append(len(x))
            return np.column_stack([1 - x[:, 1] * 0, x[:, 1] * 0])

    X = frame.drop(columns="y")
    model = foundation.FoundationPD(foundation.FoundationEncoder.fit(X), Stub())
    monkeypatch.delenv("PD_TABPFN_PREDICT_BATCH", raising=False)
    assert foundation.predict_batch() == config.TABPFN_PREDICT_BATCH == 1_000
    model.predict_raw(X)
    assert calls == [600]
    calls.clear()
    monkeypatch.setenv("PD_TABPFN_PREDICT_BATCH", "250")
    assert len(model.predict_raw(X)) == 600 and calls == [250, 250, 100]


# --------------------------------------------------------------------------
# Deviations from the cross-state mean (addendum A.4)
# --------------------------------------------------------------------------
def test_state_deviation_is_value_minus_unweighted_state_mean():
    month = pd.Timestamp("2012-06-01")
    state = pd.DataFrame({macro.ISSUE_MONTH: [month] * 3, macro.STATE: ["CA", "NY", "TX"],
                          "state_ur": [10.0, 6.0, 5.0], "state_ur_chg12": [1.0, 0.0, -1.0],
                          "state_hpi_yoy": [np.nan, 2.0, 4.0]})
    means = stage_a.state_month_means(state)
    loans = pd.DataFrame({config.DATE_COL: [month, month]})
    cols = pd.DataFrame({"state_ur": [10.0, 10.0], "state_ur_chg12": [1.0, 1.0],
                         "state_hpi_yoy": [np.nan, 4.0]})
    out = stage_a.add_state_deviations(loans, cols, means)
    assert out["state_ur_dev"].tolist() == [3.0, 3.0]  # mean of 10, 6, 5 = 7 (not loan-weighted)
    assert np.isnan(out["state_hpi_yoy_dev"].iloc[0])
    assert out["state_hpi_yoy_dev"].iloc[1] == 1.0  # mean over states with a value


def test_macro_sets_never_include_addr_state():
    for cols in stage_a.MACRO_SETS.values():
        assert "addr_state" not in cols


def test_timing_table_always_states_the_device():
    grid_point = {"num_leaves": 15, "min_child_samples": 1000, "best_iteration": 9}
    t = pd.DataFrame([
        {"arm": "a2", "selected": grid_point},
        {"arm": "a3", "torch_threads": 8, "selected": "tabm_x"},
        {"arm": "a6", "device": "cpu (8 threads)", "predict_batch": 2048, "selected": "ftt"},
        {"arm": "a5", "predict_batch": 1000},
    ])
    out = stage_a.timing_table(t).set_index("arm")
    assert out["device"].str.startswith("cpu").all()
    assert out.loc["a2", "device"].startswith("cpu (LightGBM")
    assert out.loc["a2", "selected"] == "num_leaves=15, min_child_samples=1000, trees=9"
    assert out.loc["a3", "predict_batch"] == config.NN_PREDICT_BATCH
    assert out.loc["a6", "predict_batch"] == 2048 and out.loc["a5", "predict_batch"] == 1000
    assert pd.isna(out.loc["a2", "predict_batch"])


def test_stage_a_never_loads_the_test_set():
    tree = ast.parse(inspect.getsource(stage_a))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "load_splits":
            assert not any(k.arg == "include_test" for k in node.keywords)
            assert not node.args
