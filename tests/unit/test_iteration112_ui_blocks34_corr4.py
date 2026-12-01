# Copyright 2026 Anton Zhiharev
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
"""Iteration 112 — UI Блоков 3–4 + матрица корреляций до 4-х факторов (термы × отклики)."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from src.apps import campaign as cv
from src.apps import campaign_ui as ui
from src.apps import campaign_viz as cviz
from src.optimize.desirability import DesirabilitySpec

warnings.filterwarnings("ignore")


def _make_rich_runner(n: int = 36, seed: int = 19):
    r = ui.build_setup_runner(
        mixture_names=["A", "B", "C", "D"],
        process_names=["T", "Hz"],
        process_lower=[150.0, 40.0],
        process_upper=[180.0, 60.0],
        response_names=["y_lin", "y_quad_T", "y_inter4", "y_skew"],
        seed=seed, n_restarts=1,
    )
    r.n_blocks_start = 2
    r.set_material_lots({"A": "LOT-A1", "B": "LOT-B1"})
    X = r.propose_seed(n, seed=seed)
    pb = r.current_schema.process_block()
    T = np.array([pb.from_code(X[i, 4:])[0] for i in range(n)])
    Tc = (T - T.mean()) / T.std()
    Ac = (X[:, 0] - X[:, 0].mean()) / X[:, 0].std()
    Bc = (X[:, 1] - X[:, 1].mean()) / X[:, 1].std()
    Cc = (X[:, 2] - X[:, 2].mean()) / X[:, 2].std()
    Dc = (X[:, 3] - X[:, 3].mean()) / X[:, 3].std()

    rng = np.random.default_rng(seed)
    y_lin = 10.0 * X[:, 0] - 5.0 * X[:, 1] + 0.3 * T + rng.normal(0, 0.1, n)
    y_quad_T = 2.5 * (Tc ** 2) + rng.normal(0, 0.05, n)
    y_inter4 = 4.0 * Ac * Bc * Cc * Dc + rng.normal(0, 0.05, n)
    y_skew = np.maximum(np.exp(3.0 * X[:, 0] + 1.5 * X[:, 1]) + rng.normal(0, 0.05, n), 0.5)
    r.commit_seed(
        X, np.column_stack([y_lin, y_quad_T, y_inter4, y_skew]),
        notes=["первый замес"] + [None] * (n - 1),
    )
    return r


class TestHigherOrderCorrelationMatrix:
    def test_matrix_detects_4th_order_term_and_builds_heatmap(self):
        r = _make_rich_runner(n=44)
        res = cviz.correlation_matrix_higher_order(
            r, factors=["A", "B", "C", "D", "T"],
            max_degree=4, min_degree=1, method="pearson", top_terms=30,
        )
        assert list(res.corr.columns) == ["y_lin", "y_quad_T", "y_inter4", "y_skew"]
        assert "A * B * C * D" in res.corr.index
        assert res.corr.loc["A * B * C * D", "y_inter4"] > 0.95
        assert res.pvalues.loc["A * B * C * D", "y_inter4"] < 1e-6
        assert "T^2" in res.corr.index
        assert res.corr.loc["T^2", "y_quad_T"] > 0.95
        assert not any(t.startswith(("A^", "B^", "C^", "D^")) for t in res.corr.index)

        fig = cviz.make_correlation_heatmap(res, title="Термы 1..4 × отклики")
        assert len(fig.data) == 1

    def test_matrix_respects_soft_excluded_outliers(self):
        r = _make_rich_runner(n=36)
        r.points[0].Y["y_lin"] = 50000.0
        r._rebuild_arrays()
        fr_dirty = cviz.correlation_matrix_factors_responses(
            r, method="pearson", respect_excluded=False)
        r.exclude_response(0, "y_lin", "искусственный выброс")
        fr_clean = cviz.correlation_matrix_factors_responses(
            r, method="pearson", respect_excluded=True)
        assert fr_clean.counts.loc["A", "y_lin"] == 35
        assert fr_dirty.counts.loc["A", "y_lin"] == 36
        assert abs(fr_clean.corr.loc["A", "y_lin"]) > abs(fr_dirty.corr.loc["A", "y_lin"]) + 0.2

        ho_clean = cviz.correlation_matrix_higher_order(
            r, factors=["A", "B", "T"], max_degree=3, respect_excluded=True)
        assert int(ho_clean.counts["y_lin"].iloc[0]) == 35

    def test_matrix_min_degree_filter_and_validation(self):
        r = _make_rich_runner(n=36)
        res_hi = cviz.correlation_matrix_higher_order(
            r, factors=["A", "B", "C", "D"], min_degree=3, max_degree=4)
        assert all(t.count("*") >= 2 for t in res_hi.corr.index)
        with pytest.raises(ValueError, match="min_degree"):
            cviz.correlation_matrix_higher_order(
                r, factors=["A", "B"], min_degree=4, max_degree=2)

    def test_phr_scale_drops_constant_background_component(self):
        from src.design.phr_sampler import PhrNode, PhrSpec

        spec = PhrSpec(nodes=[
            PhrNode("PVC", mode="fixed", value=100.0),
            PhrNode("Chalk", mode="absolute", lo=5.0, hi=90.0),
            PhrNode("Additive", mode="absolute", lo=0.5, hi=5.0),
            PhrNode("SA_bg", mode="fixed", value=0.1),
        ])
        r = ui.build_setup_runner(
            mixture_names=["PVC", "Chalk", "Additive", "SA_bg"],
            process_names=["T"],
            process_lower=[150.0],
            process_upper=[180.0],
            response_names=["rho"],
            seed=23, n_restarts=1,
        )
        r.set_phr_spec(spec)
        X = r.propose_seed(30, seed=23)
        P = spec.fractions_to_phr(X[:, :4])
        rng = np.random.default_rng(23)
        # Плотность линейно зависит от мела в phr; SA_bg = 0.1 phr (константа)
        rho = 1.35 + 0.005 * P[:, 1] + rng.normal(0.0, 0.005, len(X))
        r.commit_seed(X, rho[:, None])

        assert cviz.can_use_phr_scale(r) is True

        # В массовых долях SA_bg и PVC ложно коррелируют с rho из-за замыкания
        fr_frac = cviz.correlation_matrix_factors_responses(
            r, method="pearson", mixture_scale="fraction")
        assert fr_frac.mixture_scale == "fraction"
        assert "SA_bg" in fr_frac.corr.index
        assert abs(fr_frac.corr.loc["SA_bg", "rho"]) > 0.90

        # В phr (и по умолчанию 'auto') SA_bg и PVC — константы и исключаются
        fr_phr = cviz.correlation_matrix_factors_responses(
            r, method="pearson", mixture_scale="auto")
        assert fr_phr.mixture_scale == "phr"
        assert "SA_bg" not in fr_phr.corr.index
        assert "PVC" not in fr_phr.corr.index
        assert "Chalk" in fr_phr.corr.index
        assert fr_phr.corr.loc["Chalk", "rho"] > 0.98
        dropped_names = {nm for nm, _ in fr_phr.dropped_constants}
        assert {"PVC", "SA_bg"} == dropped_names

        # Матрица 1..4 порядка в phr тоже не включает константу SA_bg
        ho_phr = cviz.correlation_matrix_higher_order(
            r, max_degree=3, mixture_scale="phr")
        assert ho_phr.mixture_scale == "phr"
        assert not any("SA_bg" in t for t in ho_phr.corr.index)

        # Без phr_spec запрос mixture_scale="phr" даёт явный ValueError
        r_plain = _make_rich_runner(n=20)
        assert cviz.can_use_phr_scale(r_plain) is False
        with pytest.raises(ValueError, match="phr"):
            cviz.correlation_matrix_factors_responses(r_plain, mixture_scale="phr")


class TestBlock3And4PureUiHelpers:
    def test_excluded_and_notes_dataframes(self):
        r = _make_rich_runner(n=20)
        ctrl = cv.CampaignController(r)
        assert ui.excluded_report_dataframe(r).empty

        ctrl.exclude_point_response(0, "y_skew", "выброс прибора")
        edf = ui.excluded_report_dataframe(r)
        assert list(edf.columns) == [
            "№ опыта", "источник", "отклик", "сырое значение", "причина"]
        assert len(edf) == 1
        assert int(edf.iloc[0]["№ опыта"]) == 1
        assert edf.iloc[0]["отклик"] == "y_skew"
        assert edf.iloc[0]["причина"] == "выброс прибора"

        ctrl.set_point_note(1, "повышенный торк")
        ndf = ui.point_notes_dataframe(r)
        assert ndf.loc[0, "заметка"] == "первый замес"
        assert ndf.loc[1, "заметка"] == "повышенный торк"
        assert "A=LOT-A1" in ndf.loc[0, "лоты сырья"]

    def test_branch_card_and_region_helpers(self):
        r = _make_rich_runner(n=20)
        ctrl = cv.CampaignController(r)
        r.add_branch(
            "Профиль 1",
            {"y_lin": DesirabilitySpec("max", low=0.0, high=80.0)},
            branch_id="p1",
        )
        assert ui.branch_region_dataframe(r, "p1").empty
        assert "вся область проекта" in ui.branch_meta_caption(r, "p1")

        ctrl.update_branch_meta("p1", description="Фасадный лист", tags=["фасад", "экструзия"])
        ctrl.set_branch_region("p1", {"T": (155.0, 175.0)})
        cap = ui.branch_meta_caption(r, "p1")
        assert "Фасадный лист" in cap
        assert "`фасад`" in cap
        assert "T∈[155; 175]" in cap

        rdf = ui.branch_region_dataframe(r, "p1")
        assert len(rdf) == 1
        assert rdf.iloc[0]["переменная"] == "T"
        assert rdf.iloc[0]["ветка [min; max]"] == "[155; 175]"

    def test_response_transform_helpers(self):
        r = _make_rich_runner(n=24)
        ctrl = cv.CampaignController(r)
        assert ui.response_transforms_dataframe(r).empty
        assert (ui.format_transform_spec({"kind": "logit", "lo": 0.0, "hi": 100.0, "eps": 0.01})
                == "logit([0; 100], eps=0.01)")

        ctrl.set_response_transform("y_skew", "log")
        tdf = ui.response_transforms_dataframe(r)
        assert len(tdf) == 1
        assert tdf.iloc[0]["отклик"] == "y_skew"
        assert tdf.iloc[0]["трансформация"] == "log"

        rows = ctrl.compare_response_transforms("y_skew", n_splits=4, seed=0)
        cdf = ui.transform_comparison_dataframe(rows)
        assert list(cdf.columns) == [
            "трансформация", "n", "R² (CV)", "RMSE (CV)", "NLPD", "cov95", "покрытие"]
        assert set(cdf["трансформация"]) == {"none", "log", "yeo_johnson"}


class TestAppTestSmoke:
    def test_demo_app_renders_base_branches_analysis_schema_without_errors(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file("src/apps/streamlit_app.py", default_timeout=300).run()
        assert not at.exception

        r = ui.build_demo_campaign_runner(seed=7, n_seed=14)
        at.session_state["campaign_ctrl"] = cv.CampaignController(r)
        at.session_state["ws_phase"] = "branches"
        for tab in ("base", "branches", "screening", "evolution"):
            at.session_state["ws_tab"] = tab
            at.run()
            assert not at.exception, f"Ошибка на вкладке {tab}: {at.exception}"

