# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Iteration 108 — SOTA GPExpert: per-axis scaling, y-standardization, DSP-MAP,
Ridge mean in high-D, kernel_features (B2a) и честная K-fold CV."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from src.apps import campaign_ui as ui
from src.apps.campaign_state import load_campaign
from src.models.gp_expert import GPExpert, _RidgeMean

warnings.filterwarnings("ignore")


class TestSotaGPExpert:
    def test_micro_additive_sensitivity_unblocked_by_scaling(self):
        rng = np.random.default_rng(7)
        n = 50
        raw = rng.uniform(0.1, 0.9, size=(n, 3))
        micro = rng.uniform(0.0002, 0.0012, size=(n, 1))
        macro = raw / raw.sum(axis=1, keepdims=True) * (1.0 - micro)
        X = np.hstack([macro, micro, rng.uniform(0.0, 1.0, size=(n, 1))])

        def truth(A):
            u = (A[:, 3] - 0.0002) / 0.0010
            return 10.0 * np.sin(2.5 * np.pi * u) + 2.0 * A[:, 0]

        y = truth(X) + rng.normal(0.0, 0.2, size=n)
        raw_t = rng.uniform(0.1, 0.9, size=(80, 3))
        micro_t = rng.uniform(0.0002, 0.0012, size=(80, 1))
        Xt = np.hstack([raw_t / raw_t.sum(axis=1, keepdims=True) * (1.0 - micro_t),
                        micro_t, rng.uniform(0.0, 1.0, size=(80, 1))])
        yt = truth(Xt)

        gp_old = GPExpert(mean_model="linear", n_restarts=3, seed=0,
                          scale_inputs=False, standardize_y=False,
                          use_dsp_prior=False, regularize_mean=False).fit(X, y)
        gp_new = GPExpert(mean_model="linear", n_restarts=3, seed=0).fit(X, y)

        rmse_old = float(np.sqrt(np.mean((gp_old.predict(Xt, return_std=False) - yt) ** 2)))
        rmse_new = float(np.sqrt(np.mean((gp_new.predict(Xt, return_std=False) - yt) ** 2)))
        assert rmse_new < rmse_old * 0.4, f"new={rmse_new:.3f} vs old={rmse_old:.3f}"

    def test_large_scale_y_does_not_clip_noise_at_100(self):
        rng = np.random.default_rng(13)
        X = rng.dirichlet(np.ones(4), size=50)
        y = 3000.0 + 500.0 * X[:, 0] - 400.0 * X[:, 1] + rng.normal(0.0, 40.0, size=50)
        gp = GPExpert(mean_model="linear", n_restarts=3, seed=0).fit(X, y)
        assert gp.noise_level > 300.0
        assert float(np.median(gp.predict(X[:10], return_std=True).std)) > 20.0

    def test_high_dim_uses_ridge_mean_and_roundtrips_state(self):
        rng = np.random.default_rng(21)
        X = rng.dirichlet(np.ones(16), size=55)
        y = 5.0 * X[:, 0] - 3.0 * X[:, 1] + 4.0 * (X[:, 2] ** 2) + rng.normal(0.0, 0.15, size=55)

        gp = GPExpert(mean_model="quadratic", n_restarts=2, seed=4).fit(X, y)
        assert isinstance(gp.mean_, _RidgeMean)
        gp2 = GPExpert.from_state(gp.to_state())
        Xt = rng.dirichlet(np.ones(16), size=12)
        p1, p2 = gp.predict(Xt, return_std=True), gp2.predict(Xt, return_std=True)
        np.testing.assert_allclose(p1.mean, p2.mean, atol=1e-7)
        np.testing.assert_allclose(p1.std, p2.std, atol=1e-7)

    def test_kernel_features_hook_b2a(self):
        rng = np.random.default_rng(31)
        X = rng.dirichlet(np.ones(4), size=40)
        y = np.sin(5.0 * (X[:, 0] + X[:, 1])) + rng.normal(0.0, 0.05, size=40)
        feat = lambda A: np.column_stack([A[:, 0] + A[:, 1], A[:, 2] + A[:, 3]])
        gp = GPExpert(mean_model="linear", n_restarts=2, seed=0,
                      kernel_features=feat).fit(X, y)
        assert gp.lengthscales.shape == (2,)
        gp2 = GPExpert.from_state(gp.to_state(), kernel_features=feat)
        Xt = rng.dirichlet(np.ones(4), size=10)
        np.testing.assert_allclose(gp.predict(Xt).mean, gp2.predict(Xt).mean, atol=1e-7)

    def test_honest_cv_scores_and_runner_report(self):
        r = ui.build_setup_runner(
            mixture_names=["A", "B", "C"], process_names=["T"],
            process_lower=[150.0], process_upper=[180.0],
            response_names=["y1", "y2"], seed=2, n_restarts=2,
        )
        X = r.propose_seed(30, seed=2)
        rng = np.random.default_rng(5)
        y1 = 10.0 * X[:, 0] + 4.0 * X[:, 3] + rng.normal(0.0, 0.2, size=len(X))
        y2 = 2.0 * X[:, 1] - 3.0 * X[:, 2] + rng.normal(0.0, 0.3, size=len(X))
        r.commit_seed(X, np.column_stack([y1, y2]))

        rep = r.surrogate_cv_report(n_splits=5, seed=0)
        assert len(rep) == 2
        for row in rep:
            assert row["n"] == 30 and row["n_splits"] == 5
            assert np.isfinite(row["rmse"]) and row["rmse"] > 0
            assert row["r2"] > 0.7
            assert 0.6 <= row["cov95"] <= 1.0
        with pytest.raises(KeyError, match="не найдены"):
            r.surrogate_cv_report(["no_such_prop"])


def test_real_doe561_cv_gain_if_present():
    proj_dir = Path("project_campaigns") / "Разработка рецептов для изделий из ПВХ"
    if not (proj_dir / "campaign.json").exists():
        pytest.skip("Локальный проект DOE_561 отсутствует.")
    runner = load_campaign("project_campaigns", "Разработка рецептов для изделий из ПВХ")
    rep = runner.surrogate_cv_report(
        ["SurfaceQuality", "ColorStrength", "rho", "HeatResistance"],
        n_splits=5, seed=42,
    )
    by_p = {r["property"]: r for r in rep}
    assert by_p["SurfaceQuality"]["r2"] > 0.30
    assert by_p["ColorStrength"]["r2"] > 0.75
    assert by_p["rho"]["r2"] > 0.80
    assert by_p["HeatResistance"]["r2"] > 0.15
    assert np.median([r["cov95"] for r in rep]) >= 0.80
