# Copyright 2026 Anton Zhiharev
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Iteration 110 — Блок 3: защита данных многопродуктовых веток и паспорта точек."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from src.apps.campaign import CampaignController
from src.apps.campaign_state import runner_from_state, runner_to_state
from src.apps.mixture_process_runner import (
    EXCLUDED_RESPONSES_TAG,
    MATERIAL_LOTS_TAG,
    POINT_NOTE_TAG,
    MixtureProcessRunner,
)
from src.core.schema import ProjectSchema, VariableBlock
from src.design.branches import Branch
from src.optimize.desirability import DesirabilitySpec

warnings.filterwarnings("ignore")


class _SyntheticOracle:
    property_names = ["y1", "y2"]

    def evaluate(self, Xfull: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(Xfull, float))
        a, b, c = X[:, 0], X[:, 1], X[:, 2]
        t_code = X[:, 3]
        y1 = 10.0 * a + 4.0 * b + 2.0 * c + 6.0 * t_code
        y2 = 2.0 * a + 12.0 * b + 3.0 * c - 5.0 * t_code
        return np.column_stack([y1, y2])


def _make_runner(seed: int = 7) -> MixtureProcessRunner:
    schema = ProjectSchema.mixture_process(
        VariableBlock.mixture(["A", "B", "C"], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
        VariableBlock.process(["T"], [160.0], [200.0]),
    )
    return MixtureProcessRunner(
        schema, _SyntheticOracle(),
        baseline=[0.34, 0.33, 0.33, 0.5],
        seed=seed, n_restarts=2, gp_mean_model="linear",
    )


def test_point_material_lots_snapshot_and_notes():
    r = _make_runner()
    r.set_material_lots({"A": "LOT-A1", "B": "LOT-B1"})
    X1 = r.propose_seed(8)
    Y1 = r._measure(X1)
    notes1 = [f"замес #{i + 1}" if i < 2 else None for i in range(len(X1))]
    r.commit_seed(X1, Y1, notes=notes1)

    assert r.points[0].origin_tag[MATERIAL_LOTS_TAG] == {"A": "LOT-A1", "B": "LOT-B1"}
    assert r.points[0].origin_tag[POINT_NOTE_TAG] == "замес #1"
    assert POINT_NOTE_TAG not in r.points[3].origin_tag

    r.set_material_lots({"A": "LOT-A2", "B": "LOT-B1"})
    X2 = r.propose_seed(3)
    r.commit_seed(X2, r._measure(X2))

    assert r.points[0].origin_tag[MATERIAL_LOTS_TAG]["A"] == "LOT-A1"
    assert r.points[-1].origin_tag[MATERIAL_LOTS_TAG]["A"] == "LOT-A2"

    res_n = r.set_point_note(3, "повышенное давление на головке")
    assert res_n["new"] == "повышенное давление на головке"
    assert r.points[3].origin_tag[POINT_NOTE_TAG] == "повышенное давление на головке"
    r.set_point_note(3, "")
    assert POINT_NOTE_TAG not in r.points[3].origin_tag

    r.set_point_material_lots(3, {"A": "LOT-A1-CORR"})
    assert r.points[3].origin_tag[MATERIAL_LOTS_TAG] == {"A": "LOT-A1-CORR"}
    with pytest.raises(KeyError):
        r.set_point_material_lots(3, {"UNKNOWN": "X"})


def test_soft_exclude_response_preserves_raw_y_and_improves_cv():
    r = _make_runner(seed=11)
    X = r.propose_seed(18)
    Y = r._measure(X)
    raw_outlier = 500.0
    Y[0, 0] = raw_outlier
    r.commit_seed(X, Y)

    cv_dirty = {row["property"]: row for row in r.surrogate_cv_report(n_splits=5, seed=0)}
    assert r.points[0].Y["y1"] == raw_outlier

    out = r.exclude_response(0, "y1", "сбой таймера прибора")
    assert out["raw_value"] == raw_outlier
    assert out["excluded"] is True
    assert r.points[0].Y["y1"] == raw_outlier
    assert r.Y[0, 0] == raw_outlier
    assert r.points[0].origin_tag[EXCLUDED_RESPONSES_TAG]["y1"] == "сбой таймера прибора"

    cov = r.surrogate_coverage()
    assert cov["y1"]["n_train"] == 17
    assert cov["y1"]["n_excluded"] == 1
    assert "n_excluded" not in cov["y2"]
    assert cov["y2"]["n_train"] == 18

    rep = r.excluded_responses_report()
    assert len(rep) == 1 and rep[0]["point_index"] == 0 and rep[0]["raw_value"] == raw_outlier

    cv_clean = {row["property"]: row for row in r.surrogate_cv_report(n_splits=5, seed=0)}
    assert cv_clean["y1"]["n"] == 17
    assert cv_clean["y1"]["r2"] > cv_dirty["y1"]["r2"] + 0.5
    assert cv_clean["y1"]["rmse"] < cv_dirty["y1"]["rmse"] * 0.2

    with pytest.raises(ValueError):
        r.exclude_response(1, "y1", "   ")
    with pytest.raises(KeyError):
        r.exclude_response(1, "no_such_prop", "причина")

    r.add_branch("b1", {"y1": DesirabilitySpec("max", low=5.0, high=20.0)}, branch_id="b1")
    ctrl = CampaignController(r)
    ctrl._rescore("b1")
    assert r.branches["b1"].best_point_index != 0

    inc = ctrl.include_point_response(0, "y1")
    assert inc["was_excluded"] is True
    assert EXCLUDED_RESPONSES_TAG not in r.points[0].origin_tag
    assert r.surrogate_coverage()["y1"]["n_train"] == 18


def test_per_branch_region_bounds_isolates_products():
    r = _make_runner(seed=5)
    X = r.propose_seed(16)
    r.commit_seed(X, r._measure(X))

    b1 = r.add_branch(
        "Продукт 1 (горячий)",
        {"y1": DesirabilitySpec("max", low=4.0, high=16.0)},
        budget=6, branch_id="p1",
        description="Высокая жёсткость", tags=["профиль", "экструзия"],
    )
    b2 = r.add_branch(
        "Продукт 2 (холодный)",
        {"y2": DesirabilitySpec("max", low=2.0, high=12.0)},
        budget=6, branch_id="p2",
        description="Термочувствительная плёнка", tags=["плёнка"],
        region_bounds={"T": (160.0, 175.0), "A": (0.10, 0.40)},
    )
    assert b1.region_bounds is None
    assert b2.region_bounds == {"T": (160.0, 175.0), "A": (0.10, 0.40)}
    assert r.current_schema.process_block().upper == (200.0,)

    res2 = r.optimize_xbest("p2", n_candidates=300, refine_iters=40, n_starts=2)
    real2 = r._coords_cur_to_real_dict(res2.x)
    assert 0.10 - 1e-6 <= real2["A"] <= 0.40 + 1e-6
    assert 160.0 - 1e-6 <= real2["T"] <= 175.0 + 1e-6

    prop2 = r.propose_points("p2", n_points=3, n_candidates=250)
    for row in prop2:
        rd = r._coords_cur_to_real_dict(row)
        assert 0.10 - 1e-6 <= rd["A"] <= 0.40 + 1e-6
        assert 160.0 - 1e-6 <= rd["T"] <= 175.0 + 1e-6

    res1 = r.optimize_xbest("p1", n_candidates=300, refine_iters=40, n_starts=2)
    real1 = r._coords_cur_to_real_dict(res1.x)
    assert real1["T"] > 185.0

    with pytest.raises(ValueError):
        r.set_branch_region("p2", {"T": (210.0, 220.0)})
    with pytest.raises(KeyError):
        r.set_branch_region("p2", {"NO_AXIS": (0.0, 1.0)})

    ctrl = CampaignController(r)
    ctrl.set_branch_region("p1", {"T": (160.0, 170.0)})
    assert r.branches["p1"].region_bounds == {"T": (160.0, 170.0)}
    if r.branches["p1"].x_best_real is not None:
        assert r.branches["p1"].x_best_real["T"] <= 170.0 + 1e-6
    ctrl.undo()
    assert r.branches["p1"].region_bounds is None


def test_x_best_real_survives_move_region_and_goal_snapshot_recorded():
    r = _make_runner(seed=13)
    r.set_material_lots({"A": "LOT-1"})
    X = r.propose_seed(12)
    r.commit_seed(X, r._measure(X))

    br = r.add_branch(
        "b1", {"y1": DesirabilitySpec("max", low=3.0, high=18.0)},
        budget=6, satisfy_at=0.99, branch_id="b1",
    )
    cand = r.propose_points("b1", n_points=2, n_candidates=200)
    r.commit_measured("b1", cand, r._measure(cand), notes=["опыт 1", "опыт 2"])

    assert br.x_best_real is not None
    assert br.best_point_index is not None
    t_real_before = br.x_best_real["T"]
    assert 160.0 <= t_real_before <= 200.0
    assert r.points[br.best_point_index].X["PROCESS"][0] == pytest.approx(t_real_before, abs=1e-6)

    assert len(br.history) == 1
    h0 = br.history[0]
    assert "goal_snapshot" in h0
    assert h0["goal_snapshot"]["goal"]["y1"]["kind"] == "max"
    assert h0["best_point_index"] == br.best_point_index

    r.move_region({"T": (170.0, 195.0)})
    assert r.branch_x_best_real("b1")["T"] == pytest.approx(t_real_before, abs=1e-9)
    ref = r._branch_reference_recipe("b1")
    t_ref_real = float(r.current_schema.process_block().from_code([ref[3]])[0])
    assert t_ref_real == pytest.approx(t_real_before, abs=1e-6)


def test_roundtrip_state_and_legacy_branch_compat():
    r = _make_runner(seed=19)
    r.set_material_lots({"A": "A-2026", "B": "B-2026"})
    X = r.propose_seed(12)
    r.commit_seed(X, r._measure(X), notes=["старт"] + [None] * 11)
    r.exclude_response(0, "y1", "ручной тест исключения")

    r.add_branch(
        "Продукт X", {"y1": DesirabilitySpec("max", low=4.0, high=16.0)},
        budget=5, branch_id="px",
        description="Карточка продукта X", tags=["тег1", "тег2"],
        region_bounds={"T": (165.0, 190.0)},
    )
    cand = r.propose_points("px", n_points=2, n_candidates=200)
    r.commit_measured("px", cand, r._measure(cand), notes=["b-note-1", "b-note-2"])

    st = runner_to_state(r)
    raw_json = json.dumps(st, allow_nan=False)
    r2 = runner_from_state(json.loads(raw_json), oracle=_SyntheticOracle())

    assert r2.points[0].origin_tag[MATERIAL_LOTS_TAG] == {"A": "A-2026", "B": "B-2026"}
    assert r2.points[0].origin_tag[POINT_NOTE_TAG] == "старт"
    assert r2.points[0].origin_tag[EXCLUDED_RESPONSES_TAG] == {"y1": "ручной тест исключения"}
    assert r2.surrogate_coverage()["y1"]["n_excluded"] == 1

    br2 = r2.branches["px"]
    assert br2.description == "Карточка продукта X"
    assert br2.tags == ["тег1", "тег2"]
    assert br2.region_bounds == {"T": (165.0, 190.0)}
    assert br2.x_best_real == pytest.approx(r.branches["px"].x_best_real)
    assert br2.best_point_index == r.branches["px"].best_point_index
    assert br2.history[0]["goal_snapshot"] == r.branches["px"].history[0]["goal_snapshot"]

    legacy_dict = {
        "id": "old", "name": "Legacy",
        "goal": {"y1": {"kind": "max", "low": 0.0, "high": 10.0}},
        "budget": 4, "spent": 1, "satisfy_at": 0.9, "status": "active",
        "x_best": [0.5, 0.3, 0.2, 0.5], "d_best": 0.4, "history": [],
    }
    b_old = Branch.from_state(legacy_dict)
    assert b_old.description == "" and b_old.tags == []
    assert b_old.region_bounds is None and b_old.x_best_real is None
    assert b_old.best_point_index is None
    r2.branches["old"] = b_old
    assert r2.branch_x_best_real("old")["T"] == pytest.approx(180.0, abs=1e-6)


def test_live_doe561_outlier_48_soft_exclude_readonly():
    """Проверка на живой базе DOE_561 (только в памяти, campaign.json не меняется)."""
    p = Path("project_campaigns/Разработка рецептов для изделий из ПВХ/campaign.json")
    if not p.exists():
        pytest.skip("Живой проект DOE_561 отсутствует локально")
    state = json.loads(p.read_text(encoding="utf-8"))
    r = runner_from_state(state)
    ts_vals = [(i, pt.Y.get("ThermalStability")) for i, pt in enumerate(r.points)
               if isinstance(pt.Y.get("ThermalStability"), (int, float))]
    idx_max, val_max = max(ts_vals, key=lambda kv: kv[1])
    assert val_max >= 2500.0

    # В рабочем campaign.json точка #48 уже может быть мягко исключена — для
    # честного сравнения с/без выброса в памяти сначала включаем её и снимаем warp.
    r.include_response(idx_max, "ThermalStability", refit=False)
    r.set_response_transform("ThermalStability", "none", refit=False)
    cv_before = r.surrogate_cv_report(["ThermalStability"], n_splits=5, seed=0)[0]
    r.exclude_response(idx_max, "ThermalStability", "выброс 3000 (предел прибора)")
    assert r.points[idx_max].Y["ThermalStability"] == val_max
    cv_after = r.surrogate_cv_report(["ThermalStability"], n_splits=5, seed=0)[0]
    assert cv_after["n"] == cv_before["n"] - 1
    assert cv_after["rmse"] < cv_before["rmse"]
