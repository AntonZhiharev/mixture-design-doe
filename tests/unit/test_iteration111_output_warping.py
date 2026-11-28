# Copyright 2026 Anton Zhiharev
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Iteration 111 — Блок 4: Output Warping / Robust GP (none/log/yeo_johnson/logit)."""
from __future__ import annotations

import json
import warnings

import numpy as np
import pytest

from src.apps.campaign import CampaignController
from src.apps.campaign_state import runner_from_state, runner_to_state
from src.apps.mixture_process_runner import MixtureProcessRunner
from src.core.schema import ProjectSchema, VariableBlock
from src.models.gp_expert import GPExpert
from src.models.output_warp import OutputWarp

warnings.filterwarnings("ignore")


def test_output_warp_invertibility_and_moments():
    y_pos = np.array([1.0, 5.0, 20.0, 100.0, 500.0])
    for kind, params in [
        ("none", None),
        ("log", None),
        ("yeo_johnson", None),
        ("logit", {"lo": 0.0, "hi": 600.0}),
    ]:
        w = OutputWarp(kind, params).fit(y_pos)
        z = w.forward(y_pos)
        y_back = w.inverse(z)
        assert np.allclose(y_back, y_pos, rtol=1e-3, atol=1e-3)
        mu, sd = w.inverse_moments(z, np.zeros_like(z))
        assert np.allclose(mu, y_back, rtol=1e-6, atol=1e-6)
        assert np.allclose(sd, 0.0, atol=1e-9)

    # Граничные значения для logit не уходят в ±inf, а прогноз строго в (lo, hi)
    w_lg = OutputWarp("logit", {"lo": 1.0, "hi": 5.0}).fit(np.array([1.0, 3.0, 5.0]))
    z_lg = w_lg.forward(np.array([1.0, 3.0, 5.0]))
    assert np.all(np.isfinite(z_lg))
    mu_lg, sd_lg = w_lg.inverse_moments(np.array([-10.0, 0.0, 10.0]), np.array([2.0, 1.5, 2.0]))
    assert np.all((mu_lg > 1.0) & (mu_lg < 5.0))
    assert np.all(sd_lg > 0.0)

    # Для log аналитическое среднее логнормального распределения совпадает с Гаусс–Эрмитом
    w_log = OutputWarp("log").fit(np.array([1.0, 10.0]))
    mu_z, sd_z = np.array([2.0]), np.array([0.4])
    mu_y, sd_y = w_log.inverse_moments(mu_z, sd_z)
    exact_mean = np.exp(2.0 + 0.5 * 0.4 ** 2)
    exact_std = np.sqrt((np.exp(0.4 ** 2) - 1.0) * np.exp(4.0 + 0.4 ** 2))
    assert float(mu_y[0]) == pytest.approx(exact_mean, rel=1e-5)
    assert float(sd_y[0]) == pytest.approx(exact_std, rel=1e-4)

    # Yeo–Johnson поддерживает отрицательные значения
    y_signed = np.array([-10.0, -2.0, 0.0, 3.5, 25.0])
    w_yj = OutputWarp("yeo_johnson").fit(y_signed)
    assert np.allclose(w_yj.inverse(w_yj.forward(y_signed)), y_signed, atol=1e-6)


def test_gp_expert_log_warping_beats_none_on_exponential_response():
    rng = np.random.default_rng(42)
    n = 36
    X = rng.dirichlet(np.ones(6), size=n)
    # Сильно скошенный экспоненциальный отклик в 6D с мультипликативным шумом
    y = np.exp(7.0 * X[:, 0] + 4.0 * X[:, 1] + 2.0 * X[:, 2]) * np.exp(
        rng.normal(0.0, 0.12, size=n))

    gp_none = GPExpert(mean_model="linear", seed=0, n_restarts=3, y_transform="none")
    gp_log = GPExpert(mean_model="linear", seed=0, n_restarts=3, y_transform="log")
    gp_yj = GPExpert(mean_model="linear", seed=0, n_restarts=3, y_transform="yeo_johnson")

    cv_none = gp_none.cv_scores(X, y, n_splits=5, seed=1)
    cv_log = gp_log.cv_scores(X, y, n_splits=5, seed=1)
    cv_yj = gp_yj.cv_scores(X, y, n_splits=5, seed=1)

    assert cv_log["r2"] > cv_none["r2"] + 0.05
    assert cv_log["rmse"] < cv_none["rmse"] * 0.7
    assert cv_yj["r2"] > cv_none["r2"] + 0.03

    # Все прогнозы log-модели строго положительны, state round-trip точен
    gp_log.fit(X, y)
    X_test = rng.dirichlet(np.ones(6), size=12)
    p1 = gp_log.predict(X_test)
    assert np.all(p1.mean > 0.0)
    assert np.all(p1.std > 0.0)
    gp_log2 = GPExpert.from_state(gp_log.to_state())
    p2 = gp_log2.predict(X_test)
    assert np.allclose(p1.mean, p2.mean, rtol=1e-6)
    assert np.allclose(p1.std, p2.std, rtol=1e-6)


def test_gp_expert_logit_respects_bounds_and_improves_bounded_response():
    rng = np.random.default_rng(7)
    n = 35
    X = rng.dirichlet([1.0, 1.0, 1.0], size=n)
    lin = 8.0 * X[:, 0] - 5.0 * X[:, 1] - 1.0
    y = 1.0 + 4.0 / (1.0 + np.exp(-lin))
    y = np.clip(y + rng.normal(0.0, 0.05, size=n), 1.0, 5.0)

    gp_lg = GPExpert(
        mean_model="linear", seed=0, n_restarts=3,
        y_transform="logit", y_transform_params={"lo": 1.0, "hi": 5.0},
    ).fit(X, y)
    X_ext = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    pred = gp_lg.predict(X_ext)
    assert np.all((pred.mean > 1.0) & (pred.mean < 5.0))
    assert np.all(pred.std >= 0.0)

    cv_none = GPExpert(mean_model="linear", seed=0, n_restarts=3).cv_scores(
        X, y, n_splits=5, seed=2)
    cv_lg = gp_lg.cv_scores(X, y, n_splits=5, seed=2)
    assert cv_lg["r2"] >= cv_none["r2"] - 0.02
    assert cv_lg["r2"] > 0.85


class _SkewedOracle:
    property_names = ["ts", "sq"]

    def evaluate(self, Xfull: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(Xfull, float))
        ts = np.exp(5.0 * X[:, 0] + 2.0 * X[:, 1] + 1.5 * X[:, 3])
        sq = 1.0 + 4.0 / (1.0 + np.exp(-(6.0 * X[:, 1] - 3.0 * X[:, 0])))
        return np.column_stack([ts, sq])


def test_runner_response_transforms_compare_and_persist():
    schema = ProjectSchema.mixture_process(
        VariableBlock.mixture(["A", "B", "C"], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
        VariableBlock.process(["T"], [160.0], [200.0]),
    )
    r = MixtureProcessRunner(
        schema, _SkewedOracle(),
        baseline=[0.34, 0.33, 0.33, 0.5],
        seed=5, n_restarts=2, gp_mean_model="linear",
    )
    X = r.propose_seed(24)
    r.commit_seed(X, r._measure(X))

    ctrl = CampaignController(r)
    cmp_ts = ctrl.compare_response_transforms("ts", n_splits=5, seed=0)
    by_kind = {row["y_transform"]: row for row in cmp_ts}
    assert set(by_kind) == {"none", "log", "yeo_johnson"}
    assert by_kind["log"]["r2"] > by_kind["none"]["r2"]

    cmp_sq = ctrl.compare_response_transforms(
        "sq", candidates=["none", {"kind": "logit", "lo": 1.0, "hi": 5.0}],
        n_splits=5, seed=0)
    assert [row["y_transform"] for row in cmp_sq] == ["none", "logit"]

    res = ctrl.set_response_transform("ts", "log")
    assert res["before"] == {"kind": "none"}
    assert res["after"] == {"kind": "log"}
    ctrl.set_response_transform("sq", "logit", lo=1.0, hi=5.0)
    assert r.surrogates["ts"].y_transform == "log"
    assert r.surrogates["sq"].y_transform == "logit"

    # Валидация ошибок
    with pytest.raises(ValueError):
        r.set_response_transform("sq", "logit")
    with pytest.raises(ValueError):
        r.set_response_transform("sq", "unknown_kind")
    with pytest.raises(KeyError):
        r.set_response_transform("no_prop", "log")

    # Round-trip через campaign_state
    raw = json.dumps(runner_to_state(r), allow_nan=False)
    r2 = runner_from_state(json.loads(raw), oracle=_SkewedOracle())
    assert r2.response_transform("ts") == {"kind": "log"}
    assert r2.response_transform("sq") == {"kind": "logit", "lo": 1.0, "hi": 5.0}
    assert r2.surrogates["ts"].y_transform == "log"
    assert r2.surrogates["sq"].y_transform == "logit"

    # Снятие трансформации
    r2.set_response_transform("ts", None)
    assert r2.response_transform("ts") == {"kind": "none"}
    assert r2.surrogates["ts"].y_transform == "none"
