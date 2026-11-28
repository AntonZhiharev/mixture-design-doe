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
"""Iteration 106 — учёт блокирования в GPExpert и MixtureProcessRunner."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from src.apps import campaign_ui as ui
from src.models.gp_expert import GPExpert

warnings.filterwarnings("ignore")


def _synthetic_simplex(n: int = 40, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.exponential(1.0, size=(n, 3))
    mix = raw / raw.sum(axis=1, keepdims=True)
    proc = rng.uniform(0.0, 1.0, size=(n, 1))
    return np.hstack([mix, proc])


def _true_fn(X: np.ndarray) -> np.ndarray:
    return (10.0 * X[:, 0] + 20.0 * X[:, 1] + 5.0 * X[:, 2]
            + 8.0 * X[:, 0] * X[:, 1] + 4.0 * X[:, 3])


class TestGPExpertBlocking:
    def test_strong_block_shift_improves_loo_and_recovers_mean(self):
        X = _synthetic_simplex(40, seed=11)
        blocks = np.array([1 if i % 2 == 0 else 2 for i in range(len(X))], dtype=int)
        rng = np.random.default_rng(123)
        shift = np.where(blocks == 1, -7.5, +7.5)
        y = _true_fn(X) + shift + rng.normal(0.0, 0.25, size=len(X))

        gp_no = GPExpert(mean_model="quadratic", n_restarts=3, seed=0).fit(X, y)
        gp_bl = GPExpert(mean_model="quadratic", n_restarts=3, seed=0).fit(
            X, y, blocks=blocks)

        _, e2_no = gp_no.loo_scores()
        _, e2_bl = gp_bl.loo_scores()
        assert float(np.sqrt(e2_bl.mean())) < float(np.sqrt(e2_no.mean())) * 0.25

        assert gp_bl.block_effects_[1] == pytest.approx(-7.5, abs=0.5)
        assert gp_bl.block_effects_[2] == pytest.approx(+7.5, abs=0.5)
        assert sum(gp_bl.block_effects_.values()) == pytest.approx(0.0, abs=1e-10)
        assert gp_bl.block_stats_ is not None
        assert gp_bl.block_stats_["p_value"] < 1e-10

        X_test = _synthetic_simplex(20, seed=99)
        y_true = _true_fn(X_test)
        pred_mean = gp_bl.predict(X_test, return_std=False)
        assert np.sqrt(np.mean((pred_mean - y_true) ** 2)) < 1.0

        pred_b2 = gp_bl.predict(X_test, return_std=False, block=2)
        np.testing.assert_allclose(pred_b2 - pred_mean, gp_bl.block_effects_[2],
                                   atol=1e-12)
        with pytest.raises(KeyError, match="Блок 99"):
            gp_bl.predict(X_test, block=99)

    def test_backward_compatibility_none_and_single_block(self):
        X = _synthetic_simplex(24, seed=5)
        y = _true_fn(X) + np.random.default_rng(7).normal(0.0, 0.1, len(X))

        gp_none = GPExpert(mean_model="quadratic", n_restarts=2, seed=3).fit(X, y)
        gp_one = GPExpert(mean_model="quadratic", n_restarts=2, seed=3).fit(
            X, y, blocks=np.ones(len(X), dtype=int))

        assert gp_none.block_effects_ == {}
        assert gp_one.block_effects_ == {}
        assert gp_none.block_stats_ is None
        assert gp_one.block_stats_ is None

        p1 = gp_none.predict(X)
        p2 = gp_one.predict(X)
        np.testing.assert_array_equal(p1.mean, p2.mean)
        np.testing.assert_array_equal(p1.std, p2.std)

    def test_to_state_from_state_preserves_blocks(self):
        X = _synthetic_simplex(30, seed=19)
        blocks = np.array([1, 2, 3] * 10, dtype=int)
        shifts = {1: -5.0, 2: 0.0, 3: 5.0}
        y = _true_fn(X) + np.array([shifts[b] for b in blocks])
        gp = GPExpert(mean_model="linear", n_restarts=2, seed=4).fit(
            X, y, blocks=blocks)
        restored = GPExpert.from_state(gp.to_state())

        assert restored.block_effects_ == pytest.approx(gp.block_effects_)
        assert restored.block_stats_["p_value"] == pytest.approx(
            gp.block_stats_["p_value"])
        np.testing.assert_allclose(
            restored.predict(X[:5], return_std=False, block=3),
            gp.predict(X[:5], return_std=False, block=3),
            atol=1e-10,
        )

    def test_mismatched_blocks_length_raises(self):
        X = _synthetic_simplex(10, seed=1)
        y = _true_fn(X)
        with pytest.raises(ValueError, match="длина blocks"):
            GPExpert(n_restarts=1, seed=0).fit(X, y, blocks=[1, 2, 1])


class TestRunnerBlockedSurrogates:
    def test_runner_fits_blocked_gp_and_reports_block_effects(self):
        r = ui.build_setup_runner(
            mixture_names=["A", "B", "C"],
            process_names=["T"],
            process_lower=[150.0],
            process_upper=[180.0],
            response_names=["shifted", "clean"],
            seed=4, n_restarts=2,
        )
        r.n_blocks_start = 2
        X = r.propose_seed(30, seed=4)
        labels = r.seed_block_labels(X)
        rng = np.random.default_rng(10)
        base = 10.0 * X[:, 0] + 5.0 * X[:, 1] + 2.0 * X[:, 2] + 3.0 * X[:, 3]
        y_shifted = base + np.where(labels == 1, -6.0, +6.0) + rng.normal(0, 0.2, len(X))
        y_clean = base + rng.normal(0, 0.2, len(X))
        r.commit_seed(X, np.column_stack([y_shifted, y_clean]))

        rep = {row["property"]: row for row in r.block_effects_report()}
        assert set(rep.keys()) == {"shifted", "clean"}
        assert rep["shifted"]["n_blocks"] == 2
        assert rep["shifted"]["significant_005"] is True
        assert rep["shifted"]["effect_span"] == pytest.approx(12.0, abs=1.0)
        assert rep["clean"]["effect_span"] < 1.5
