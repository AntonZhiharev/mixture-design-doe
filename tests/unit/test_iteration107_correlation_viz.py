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
"""Iteration 107 — матрицы корреляций, взаимодействия 1..4 порядка, linear screening."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from src.apps import campaign_screening as csx
from src.apps import campaign_ui as ui
from src.apps import campaign_viz as cviz

warnings.filterwarnings("ignore")


def _make_filled_runner(n: int = 36, seed: int = 13):
    r = ui.build_setup_runner(
        mixture_names=["A", "B", "C", "D"],
        process_names=["T", "Hz"],
        process_lower=[150.0, 40.0],
        process_upper=[180.0, 60.0],
        response_names=["y_lin", "y_quad_T", "y_inter3", "y_empty"],
        seed=seed, n_restarts=1,
    )
    r.n_blocks_start = 2
    X = r.propose_seed(n, seed=seed)
    blocks = r.seed_block_labels(X)
    pb = r.current_schema.process_block()
    T = np.array([pb.from_code(X[i, 4:])[0] for i in range(n)])
    Hz = np.array([pb.from_code(X[i, 4:])[1] for i in range(n)])
    Tc = (T - T.mean()) / T.std()
    Ac = (X[:, 0] - X[:, 0].mean()) / X[:, 0].std()
    Bc = (X[:, 1] - X[:, 1].mean()) / X[:, 1].std()
    Cc = (X[:, 2] - X[:, 2].mean()) / X[:, 2].std()

    rng = np.random.default_rng(seed)
    y_lin = 10.0 * X[:, 0] - 5.0 * X[:, 1] + 0.4 * T + np.where(blocks == 2, 6.0, 0.0)
    y_quad_T = 2.0 * (Tc ** 2) + rng.normal(0, 0.05, n)
    y_inter3 = 3.0 * Ac * Bc * Cc + rng.normal(0, 0.05, n)
    y_empty = np.full(n, np.nan)
    reasons = [{"y_empty": "не измерялось"} for _ in range(n)]
    r.commit_seed(X, np.column_stack([y_lin, y_quad_T, y_inter3, y_empty]),
                  missing_reasons=reasons)
    return r


class TestCorrelationMatrices:
    @pytest.mark.parametrize("method", ["pearson", "spearman"])
    def test_factors_responses_and_responses_matrices(self, method):
        r = _make_filled_runner()
        fr = cviz.correlation_matrix_factors_responses(
            r, method=method, include_block=True)
        assert list(fr.corr.index) == ["A", "B", "C", "D", "T", "Hz", "Блок"]
        # пустой отклик y_empty отброшен по умолчанию
        assert "y_empty" not in fr.corr.columns
        assert list(fr.corr.columns) == ["y_lin", "y_quad_T", "y_inter3"]
        assert fr.counts.loc["A", "y_lin"] == 36
        assert fr.corr.loc["Блок", "y_lin"] > 0.3
        assert fr.pvalues.loc["Блок", "y_lin"] < 0.05

        rr = cviz.correlation_matrix_responses(r, method=method)
        assert list(rr.corr.index) == list(rr.corr.columns)
        np.testing.assert_allclose(np.diag(rr.corr.to_numpy()), 1.0)
        np.testing.assert_allclose(rr.corr.to_numpy(), rr.corr.to_numpy().T)

        # Plotly-фигуры строятся без ошибок
        fig_fr = cviz.make_correlation_heatmap(fr, title="F x R")
        fig_rr = cviz.make_correlation_heatmap(rr, title="R x R")
        assert len(fig_fr.data) == 1
        assert len(fig_rr.data) == 1

    def test_invalid_method_raises(self):
        r = _make_filled_runner()
        with pytest.raises(ValueError, match="method"):
            cviz.correlation_matrix_factors_responses(r, method="kendall")


class TestHigherOrderCorrelations:
    def test_detects_pure_process_power_and_triple_interaction(self):
        r = _make_filled_runner(n=40)
        df_q = cviz.higher_order_correlations(
            r, "y_quad_T", factors=["A", "B", "T", "Hz"],
            max_degree=4, method="pearson", top_k=20)
        assert df_q.iloc[0]["term"] == "T^2"
        assert df_q.iloc[0]["degree"] == 2
        assert df_q.iloc[0]["r"] > 0.95
        assert df_q.iloc[0]["q_value"] < 1e-6

        df_3 = cviz.higher_order_correlations(
            r, "y_inter3", factors=["A", "B", "C", "T"],
            max_degree=4, method="pearson", top_k=30)
        assert df_3.iloc[0]["term"] == "A * B * C"
        assert df_3.iloc[0]["degree"] == 3
        assert df_3.iloc[0]["r"] > 0.95
        # чистого A^2 не должно быть (mixture-доли без чистых степеней)
        assert not any("^" in t and ("A^" in t or "B^" in t or "C^" in t)
                       for t in df_3["term"])

        fig = cviz.make_interactions_bar_chart(df_3, response="y_inter3")
        assert len(fig.data) == 1

    def test_combinatorial_guard_and_top_k_preset(self):
        r = _make_filled_runner()
        top3 = cviz.top_factors_by_first_order(r, "y_lin", k=3)
        assert len(top3) == 3
        with pytest.raises(ValueError, match="Слишком много термов"):
            cviz.higher_order_correlations(
                r, "y_lin", factors=["A", "B", "C", "D", "T", "Hz"],
                max_degree=4, max_terms=10)


class TestLinearScreeningExtension:
    def test_auto_and_linear_full_screening(self):
        r = _make_filled_runner(n=30)
        sm_lin = csx.fit_scheffe(r, "y_lin", model="linear")
        assert sm_lin.model == "linear"
        rep_full = csx.linear_full_screening(
            r, "y_lin", include_process=True, include_block=True)
        assert rep_full["summary"]["underdetermined"] is False
        assert rep_full["summary"]["r2"] > 0.99
        terms = {row["term"] for row in rep_full["coefficients"]}
        assert {"A", "B", "C", "D", "T", "Hz", "Блок_1"}.issubset(terms)
