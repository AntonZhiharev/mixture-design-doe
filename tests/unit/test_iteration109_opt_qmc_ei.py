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
"""Iteration 109 — адаптивный (1+λ)-ES в optimize_desirability (20D) и
Batch Constrained qMC-EI + Kriging Believer в propose_batch_qmc_ei / propose_points."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from src.apps import campaign_ui as ui
from src.apps.campaign_state import load_campaign
from src.core.simplex import SimplexRegion
from src.design.branches import propose_batch_qmc_ei
from src.models.gp_expert import GPExpert
from src.optimize.desirability import (ChanceConstraint, DesirabilitySpec,
                                       optimize_desirability)

warnings.filterwarnings("ignore")


class TestAdaptiveOptimizer20D:
    def test_high_dim_simplex_plus_process_reaches_high_desirability(self):
        q, d = 10, 4
        reg = SimplexRegion(q=q)

        def pred_y1(X):
            X = np.atleast_2d(X)
            return 10.0 * X[:, 0] + 5.0 * X[:, 10] - 4.0 * (X[:, 11] - 0.7) ** 2

        def pred_y2(X):
            X = np.atleast_2d(X)
            return 8.0 * X[:, 1] + 6.0 * X[:, 12]

        specs = {
            "y1": DesirabilitySpec("max", low=2.0, high=9.0),
            "y2": DesirabilitySpec("max", low=1.0, high=8.0),
        }
        res = optimize_desirability(
            reg, {"y1": pred_y1, "y2": pred_y2}, specs,
            n_candidates=300, refine_iters=80, n_starts=3, seed=0,
            process_lower=[0.0] * d, process_upper=[1.0] * d,
        )
        assert res.refined is True
        assert res.d_overall > 0.80
        assert reg.is_feasible(res.x[:q])
        assert np.all((res.x[q:] >= -1e-9) & (res.x[q:] <= 1.0 + 1e-9))

    def test_real_doe561_20d_phr_optimizer_reaches_high_d(self):
        proj_dir = Path("project_campaigns") / "Разработка рецептов для изделий из ПВХ"
        if not (proj_dir / "campaign.json").exists():
            pytest.skip("Локальный проект DOE_561 отсутствует.")
        runner = load_campaign("project_campaigns", "Разработка рецептов для изделий из ПВХ")
        goal = {
            "SurfaceQuality": DesirabilitySpec("max", low=3.5, high=5.0, weight=2.0),
            "Gelation": DesirabilitySpec("target_range", low=40.0, target_low=55.0,
                                         target_high=70.0, high=85.0, weight=1.0),
            "HeatResistance": DesirabilitySpec("max", low=60.0, high=80.0, weight=1.5),
            "ColorStrength": DesirabilitySpec("max", low=40.0, high=90.0, weight=1.0),
        }
        runner.add_branch("bench_pvc", goal, budget=10, branch_id="__b109")
        runner.set_branch_chance("__b109", {"UVResistance": ChanceConstraint(y_max=10.0, alpha=0.1)})

        res = runner.optimize_xbest("__b109", n_candidates=400, refine_iters=80, n_starts=3)
        assert res.d_overall > 0.78
        assert res.binding_report["chance"]["UVResistance"]["satisfied_at_optimum"]

        batch = runner.propose_points("__b109", n_points=4, n_candidates=400, seed=7)
        assert batch.shape == (4, runner.dim)
        dists = [np.linalg.norm(batch[i] - batch[j])
                 for i in range(4) for j in range(i + 1, 4)]
        assert min(dists) > 1e-4


class TestConstrainedBatchQmcEI:
    def test_qmc_ei_respects_chance_constraints_and_feasibility(self):
        rng = np.random.default_rng(11)
        X = rng.dirichlet(np.ones(3), size=30)
        y_obj = 10.0 * X[:, 0] + 2.0 * X[:, 1] + rng.normal(0.0, 0.1, size=30)
        y_safe = 10.0 * X[:, 0] + rng.normal(0.0, 0.1, size=30)
        surs = {
            "obj": GPExpert(mean_model="linear", n_restarts=2, seed=0).fit(X, y_obj),
            "safe": GPExpert(mean_model="linear", n_restarts=2, seed=0).fit(X, y_safe),
        }
        cands = rng.dirichlet(np.ones(3), size=400)
        goal = {"obj": DesirabilitySpec("max", low=0.0, high=10.0)}
        cc = {"safe": ChanceConstraint(y_max=5.0, alpha=0.05)}

        chosen_cc, _ = propose_batch_qmc_ei(
            surs, goal, cands, n_points=3, d_best=0.2,
            chance_constraints=cc, n_mc=128, seed=42,
        )
        assert chosen_cc.shape == (3, 3)
        assert np.all(chosen_cc[:, 0] < 0.6)
        assert np.linalg.norm(chosen_cc[0] - chosen_cc[1]) > 0.02

    def test_runner_propose_points_supports_qmc_ei_and_blend(self):
        r = ui.build_setup_runner(
            mixture_names=["A", "B", "C"], process_names=["T"],
            process_lower=[150.0], process_upper=[180.0],
            response_names=["y1", "y2"], seed=1, n_restarts=2,
        )
        X = r.propose_seed(20, seed=1)
        rng = np.random.default_rng(3)
        y1 = 8.0 * X[:, 0] + 3.0 * X[:, 3] + rng.normal(0.0, 0.15, size=len(X))
        y2 = 6.0 * X[:, 1] + 2.0 * X[:, 2] + rng.normal(0.0, 0.15, size=len(X))
        r.commit_seed(X, np.column_stack([y1, y2]))
        r.add_branch("b1", {
            "y1": DesirabilitySpec("max", low=0.0, high=10.0),
            "y2": DesirabilitySpec("max", low=0.0, high=8.0),
        }, budget=10)

        p_ei = r.propose_points("b1", n_points=3, acquisition="qmc_ei", seed=5)
        p_bl = r.propose_points("b1", n_points=3, acquisition="blend", seed=5)
        assert p_ei.shape == (3, 4) and p_bl.shape == (3, 4)
        with pytest.raises(ValueError, match="acquisition"):
            r.propose_points("b1", n_points=2, acquisition="unknown")
