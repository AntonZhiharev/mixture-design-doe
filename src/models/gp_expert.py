"""
models/gp_expert.py — M6 (single expert, K=1): GP with polynomial mean.

Configuration (REBUILD_SPEC M6 + kernel block):
  * mean function  = Scheffe polynomial (interpretable trend);
  * kernel         = Matern 5/2 ARD (models the *residuals*) + WhiteNoise;
  * hyperparameters by maximize marginal likelihood, multiple restarts (#9);
  * lower bounds on lengthscale (>= min inter-point distance, #11) and on
    noise (>= jitter 1e-6, #11) to avoid oscillation / noise over-fit.

Prediction returns an HONEST predictive std (kernel includes WhiteNoise, so the
test-point variance carries measurement noise).  RBF is available as the
"smooth" comparison option.

R reference: ``DiceKriging::km(covtype="matern5_2")`` / ``GauPro``;
compare mu(x*) and sigma^2(x*) at fixed hyperparameters (atol 1e-6).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    ConstantKernel, Matern, RBF, WhiteKernel,
)

from ..core.linalg import n_scheffe_params, scheffe_matrix, scheffe_term_names
from .scheffe import ScheffeModel

_ORDER_NAMES = {1: "linear", 2: "quadratic", 3: "cubic",
                4: "quartic", 5: "quintic"}
_NAME_ORDERS = {v: k for k, v in _ORDER_NAMES.items()}


class _ConstantMean:
    """Тренд-заглушка «среднее y» — последний уровень даунгрейда (n < q + запас).

    Честнее интерполирующего полинома: остатки остаются информативными,
    ядро GP учится на реальной вариации, σ не схлопывается в 0.
    """

    def __init__(self, value: float):
        self.value = float(value)

    def predict(self, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return np.full(X.shape[0], self.value)

    def to_state(self) -> dict:
        return {"model": "constant", "value": self.value}

    @classmethod
    def from_state(cls, d: dict) -> "_ConstantMean":
        return cls(d["value"])


def _min_pairwise_distance(X: np.ndarray) -> float:
    """Smallest Euclidean distance between distinct rows (for ℓ lower bound)."""
    n = X.shape[0]
    if n < 2:
        return 1e-2
    best = np.inf
    for i in range(n - 1):
        d = np.sqrt(((X[i + 1:] - X[i]) ** 2).sum(axis=1))
        m = d.min()
        if m < best:
            best = m
    return float(best) if np.isfinite(best) and best > 0 else 1e-3


@dataclass
class GPPrediction:
    mean: np.ndarray
    std: np.ndarray


class GPExpert:
    """Gaussian-process expert with a Scheffe-polynomial mean."""

    def __init__(self, mean_model: Union[str, int] = "quadratic",
                 kernel: str = "matern52", noise_floor: float = 1e-6,
                 n_restarts: int = 15, seed: Optional[int] = None,
                 names: Optional[Sequence[str]] = None,
                 mean_min_dof: int = 3):
        if kernel not in ("matern52", "rbf"):
            raise ValueError("kernel must be 'matern52' or 'rbf'.")
        self.mean_model = mean_model
        self.kernel = kernel
        self.noise_floor = noise_floor
        self.n_restarts = n_restarts
        self.seed = seed
        self.names = names
        # запас степеней свободы остатков тренда: тренд порядка m допускается
        # только при n ≥ p(m) + max(mean_min_dof, p(m)) — т.е. фактически
        # n ≥ 2·p(m). Фиксированный запас в 3 dof недостаточен: при q=6
        # quadratic (p=21) пускался уже при n=24 → 3 dof остатков, OLS почти
        # интерполирует, σ схлопывается (cov95≈0.24) и GP «уверенно врёт»
        # вплоть до n≈45 (iter30).
        self.mean_min_dof = int(mean_min_dof)
        self.mean_model_effective_: Union[str, int, None] = None
        self.mean_: Optional[ScheffeModel] = None
        self.gp_: Optional[GaussianProcessRegressor] = None
        self.block_effects_: Dict[int, float] = {}
        self.block_stats_: Optional[Dict[str, float]] = None
        self._blocks_train: Optional[np.ndarray] = None
        self._fitted = False

    # ------------------------------------------------------------------
    def _resolve_mean_model(self, n: int, q: int, *, n_block_params: int = 0
                            ) -> Union[str, int]:
        """Эффективный порядок тренда: даунгрейд, пока n < p(m) + p_blk + max(dof, p(m))."""
        req = self.mean_model
        req_order = (_NAME_ORDERS[req] if isinstance(req, str) and req in _NAME_ORDERS
                     else int(req))
        req_order = min(req_order, q)
        for m in range(req_order, 0, -1):
            p_m = n_scheffe_params(q, m)
            if n >= p_m + int(n_block_params) + max(self.mean_min_dof, p_m):
                return _ORDER_NAMES.get(m, m)
        return "constant"

    @staticmethod
    def _block_contrast_matrix(blocks: np.ndarray, uniq: list[int]) -> np.ndarray:
        """Взвешенные sum-to-zero контрасты блоков (n × (B-1)): Σ n_b · γ_b = 0.

        Для сбалансированных блоков (n_1 = ... = n_B) совпадает с обычным
        sum-to-zero (Σ γ_b = 0). Для несбалансированных (например, большой
        стартовый блок на 70 точек + малые раунд-блоки добора по 3–5 точек)
        не позволяет малым блокам перетягивать базовый уровень большой базы.
        """
        B = len(uniq)
        counts = np.array([int(np.sum(blocks == b)) for b in uniq], dtype=float)
        n_last = max(counts[-1], 1.0)
        idx_map = {b: j for j, b in enumerate(uniq)}
        Z = np.zeros((len(blocks), B - 1), dtype=float)
        for i, b in enumerate(blocks):
            j = idx_map[int(b)]
            if j < B - 1:
                Z[i, j] = 1.0
            else:
                for k in range(B - 1):
                    Z[i, k] = -counts[k] / n_last
        return Z

    def _build_scheffe_mean(self, X: np.ndarray, F_tr: np.ndarray,
                            y_adj: np.ndarray, beta_tr: np.ndarray,
                            eff: Union[str, int], p_blk: int) -> ScheffeModel:
        n, q = X.shape
        p_tr = F_tr.shape[1]
        sm = ScheffeModel(model=eff, names=self.names)
        sm.q = q
        sm.term_names = scheffe_term_names(q, eff, sm.names)
        sm.coefficients = np.asarray(beta_tr, dtype=float)
        sm._M = F_tr
        sm._n, sm._p = n, p_tr
        sm.fitted_values = F_tr @ sm.coefficients
        sm.residuals = y_adj - sm.fitted_values
        sm.sse = float(sm.residuals @ sm.residuals)
        sm.sst = float(((y_adj - y_adj.mean()) ** 2).sum())
        sm.df_resid = max(n - p_tr - p_blk, 0)
        sm.df_model = max(p_tr - 1, 1)
        sm.r2 = 1.0 - sm.sse / sm.sst if sm.sst > 0 else 1.0
        sm.adj_r2 = (1.0 - (sm.sse / sm.df_resid) / (sm.sst / (n - 1))
                     if sm.df_resid > 0 and sm.sst > 0 else float("nan"))
        sm.rmse = float(np.sqrt(sm.sse / sm.df_resid)) if sm.df_resid > 0 else 0.0
        sm.sigma2 = sm.sse / sm.df_resid if sm.df_resid > 0 else 0.0
        sm._fitted = True
        return sm

    # ------------------------------------------------------------------
    def _fit_mean_and_blocks(
        self, X: np.ndarray, y: np.ndarray,
        blocks: Optional[Sequence[int]] = None,
    ) -> Tuple[np.ndarray, Dict[int, float], Optional[Dict[str, float]], Optional[np.ndarray]]:
        """Оценить тренд Шеффе и опционально аддитивные эффекты блоков."""
        n, q = X.shape
        blk_arr: Optional[np.ndarray] = None
        uniq: list[int] = []
        if blocks is not None:
            blk_arr = np.asarray(list(blocks), dtype=int).ravel()
            if len(blk_arr) != n:
                raise ValueError(
                    f"GPExpert.fit: длина blocks ({len(blk_arr)}) ≠ n ({n}).")
            uniq = sorted(int(v) for v in set(blk_arr.tolist()))

        use_blocks = False
        n_bp = 0
        if len(uniq) >= 2:
            B = len(uniq)
            if n >= (1 + (B - 1)) + max(self.mean_min_dof, 1):
                use_blocks = True
                n_bp = B - 1

        eff = self._resolve_mean_model(n, q, n_block_params=n_bp)
        self.mean_model_effective_ = eff
        if eff != self.mean_model:
            warnings.warn(
                f"GPExpert: тренд '{self.mean_model}' не идентифицируем с запасом "
                f"при n={n}, q={q}"
                + (f", блоков={len(uniq)}" if use_blocks else "")
                + f" (нужно n ≥ p + max({self.mean_min_dof}, p), "
                f"т.е. ≥ 2p); использован тренд '{eff}'.", UserWarning,
                stacklevel=3)

        if not use_blocks:
            if eff == "constant":
                self.mean_ = _ConstantMean(float(y.mean()) if n else 0.0)
            else:
                self.mean_ = ScheffeModel(model=eff, names=self.names).fit(X, y)
            return y - self.mean_.predict(X), {}, None, None

        Z = self._block_contrast_matrix(blk_arr, uniq)
        F_tr = (np.ones((n, 1), dtype=float) if eff == "constant"
                else scheffe_matrix(X, eff))
        p_tr, p_blk = F_tr.shape[1], Z.shape[1]

        beta_red, _, _, _ = np.linalg.lstsq(F_tr, y, rcond=None)
        sse_red = float(np.sum((y - F_tr @ beta_red) ** 2))

        beta_full, _, _, _ = np.linalg.lstsq(np.hstack([F_tr, Z]), y, rcond=None)
        beta_tr_full, gamma_raw = beta_full[:p_tr], beta_full[p_tr:]

        counts = np.array([int(np.sum(blk_arr == b)) for b in uniq], dtype=float)
        last_eff = -float(np.dot(counts[:-1], gamma_raw) / max(counts[-1], 1.0))
        raw_vec = np.append(gamma_raw, last_eff)
        raw_shift = np.array([raw_vec[uniq.index(int(b))] for b in blk_arr], dtype=float)
        sse_full = float(np.sum((y - F_tr @ beta_tr_full - raw_shift) ** 2))

        df_num, df_den = int(p_blk), int(max(n - p_tr - p_blk, 0))
        if df_den > 0 and sse_full > 1e-30:
            f_stat = max(0.0, ((sse_red - sse_full) / df_num) / (sse_full / df_den))
            p_val = float(stats.f.sf(f_stat, df_num, df_den))
        elif df_den > 0 and sse_red > 1e-30 and sse_full <= 1e-30:
            f_stat, p_val = float("inf"), 0.0
        else:
            f_stat, p_val = float("nan"), float("nan")

        # Empirical Bayes / BLUP shrinkage (random block effect):
        # λ = max(0, 1 - 1/F) при F > 1 (и λ = 1 при идеальном сигнале F = inf).
        # Когда блок-сдвига нет (F <= 1), шум не вычитается (λ = 0);
        # при сильном сдвиге (F >> 1) λ -> 1 и блок вычитается практически полностью.
        # Вдобавок малые блоки (n_b << n_avg) сжимаются сильнее по дисперсии n_b.
        if np.isinf(f_stat):
            shrink_vec = np.ones(len(uniq), dtype=float)
        elif np.isfinite(f_stat) and f_stat > 1.0 and df_den > 0:
            ms_e = sse_full / df_den
            ms_b = max(0.0, (sse_red - sse_full) / df_num)
            # эффективный размер блока по ANOVA (n_0 для несбалансированных блоков)
            n_tot = float(n)
            n_0 = (n_tot - float(np.sum(counts ** 2)) / n_tot) / float(len(uniq) - 1)
            sigma2_b = max(0.0, (ms_b - ms_e) / max(n_0, 1.0))
            shrink_vec = (counts * sigma2_b) / (counts * sigma2_b + ms_e)
        else:
            shrink_vec = np.zeros(len(uniq), dtype=float)

        shrunk_vec = raw_vec * shrink_vec
        # Повторно центрируем по весам n_b, чтобы Σ n_b · eff_b = 0 точно
        shrunk_vec = shrunk_vec - float(np.dot(counts, shrunk_vec) / max(float(n), 1.0))
        block_effects = {int(b): float(v) for b, v in zip(uniq, shrunk_vec)}
        blk_shift = np.array([block_effects[int(b)] for b in blk_arr], dtype=float)

        # Пересчёт тренда Шеффе на y - blk_shift (при λ=0 совпадает с beta_red,
        # при λ=1 — с beta_tr_full)
        y_adj = y - blk_shift
        beta_tr, _, _, _ = np.linalg.lstsq(F_tr, y_adj, rcond=None)

        if eff == "constant":
            self.mean_ = _ConstantMean(float(beta_tr[0]))
        else:
            self.mean_ = self._build_scheffe_mean(
                X, F_tr, y_adj, beta_tr, eff, p_blk)

        resid = y_adj - self.mean_.predict(X)
        block_stats = {
            "n_blocks": len(uniq),
            "df_num": df_num,
            "df_den": df_den,
            "f_stat": float(f_stat),
            "p_value": float(p_val),
            "effect_span": float(max(block_effects.values()) - min(block_effects.values())),
            "raw_effect_span": float(raw_vec.max() - raw_vec.min()),
            "shrinkage_mean": float(shrink_vec.mean()),
            "sse_without_blocks": sse_red,
            "sse_with_blocks": sse_full,
        }
        return resid, block_effects, block_stats, blk_arr

    # ------------------------------------------------------------------
    def fit(self, X, y, blocks: Optional[Sequence[int]] = None) -> "GPExpert":
        X = np.atleast_2d(np.asarray(X, dtype=float))
        y = np.asarray(y, dtype=float).ravel()
        n, q = X.shape

        resid, blk_eff, blk_stats, blk_arr = self._fit_mean_and_blocks(
            X, y, blocks=blocks)
        self.block_effects_ = blk_eff
        self.block_stats_ = blk_stats
        self._blocks_train = blk_arr

        # --- kernel on residuals ---
        lb = max(_min_pairwise_distance(X), 1e-3)
        ub = 1e3
        ls0 = np.full(q, np.clip(np.sqrt(q) * lb, lb, ub))
        const = ConstantKernel(np.var(resid) + 1e-6, (1e-6, 1e6))
        if self.kernel == "matern52":
            base = Matern(length_scale=ls0, nu=2.5, length_scale_bounds=(lb, ub))
        else:
            base = RBF(length_scale=ls0, length_scale_bounds=(lb, ub))
        white = WhiteKernel(noise_level=max(np.var(resid) * 0.1, self.noise_floor),
                            noise_level_bounds=(self.noise_floor, 1e2))
        kernel = const * base + white

        gp = GaussianProcessRegressor(
            kernel=kernel, alpha=0.0, normalize_y=False,
            n_restarts_optimizer=self.n_restarts, random_state=self.seed,
        )
        gp.fit(X, resid)
        self.gp_ = gp
        self._X, self._resid = X, resid
        self._fitted = True
        return self

    # ------------------------------------------------------------------
    def predict(self, X, return_std: bool = True,
                block: Optional[int] = None):
        """Прогноз GP.

        По умолчанию (``block=None``) прогноз выдаётся на СРЕДНЕМ уровне без
        сдвига конкретного оператора/партии (sum-to-zero контраст = 0).
        Если передан ``block=<id>`` и такой блок оценивался при обучении —
        к среднему добавляется его оценённый сдвиг (для диагностики/сравнения
        с наблюдаемыми замерами конкретного блока). Неизвестный блок при явной
        передаче ``block`` — ``KeyError`` (A0.6).
        """
        self._check_fitted()
        X = np.atleast_2d(np.asarray(X, dtype=float))
        trend = self.mean_.predict(X)
        shift = 0.0
        if block is not None and self.block_effects_:
            b = int(block)
            if b not in self.block_effects_:
                raise KeyError(
                    f"Блок {b} не обучался в модели "
                    f"(известные блоки: {sorted(self.block_effects_.keys())}).")
            shift = float(self.block_effects_[b])
        if return_std:
            resid_mean, resid_std = self.gp_.predict(X, return_std=True)
            return GPPrediction(mean=trend + shift + resid_mean, std=resid_std)
        resid_mean = self.gp_.predict(X, return_std=False)
        return trend + shift + resid_mean

    # ------------------------------------------------------------------
    def loo_scores(self, indices: Optional[Sequence[int]] = None
                   ) -> Tuple[np.ndarray, np.ndarray]:
        """Leave-one-out на ФИКСИРОВАННЫХ гиперпараметрах (iter104).

        Закрытая форма Rasmussen & Williams §5.4.2: при ``α = K⁻¹r`` и
        ``r`` — остатках после тренда, LOO-прогноз для обучающей точки ``i``
        равен ``μ₋ᵢ = rᵢ − αᵢ/[K⁻¹]ᵢᵢ``, ``σ²₋ᵢ = 1/[K⁻¹]ᵢᵢ`` (``K`` включает
        WhiteKernel — дисперсия несёт шум измерения). Тренд Шеффе и
        гиперпараметры при этом НЕ переоцениваются — это приближение
        «честного» LOO, но оно стоит одного обращения матрицы, а не ``n``
        обучений, и его достаточно, чтобы сравнить две области обучения
        одного отклика (:meth:`MixtureProcessRunner.training_scope_diagnostics`).

        ``indices`` — какие обучающие точки оценивать (дефолт — все).
        Возвращает ``(log_density, sq_error)`` по этим точкам: логарифм
        предиктивной плотности наблюдения и квадрат ошибки среднего.
        """
        self._check_fitted()
        X = np.asarray(self._X, float)
        r = np.asarray(self._resid, float).ravel()
        idx = (np.arange(len(r)) if indices is None
               else np.asarray(list(indices), int))
        K = self.gp_.kernel_(X)
        K = K + 1e-12 * np.eye(len(r))          # численная страховка
        Kinv = np.linalg.inv(K)
        alpha = Kinv @ r
        diag = np.maximum(np.diag(Kinv), 1e-300)
        mu = r - alpha / diag
        var = 1.0 / diag
        err2 = (r[idx] - mu[idx]) ** 2
        logp = -0.5 * np.log(2.0 * np.pi * var[idx]) - err2 / (2.0 * var[idx])
        return np.asarray(logp, float), np.asarray(err2, float)

    # ------------------------------------------------------------------
    @property
    def lengthscales(self) -> np.ndarray:
        self._check_fitted()
        base = self.gp_.kernel_.k1.k2          # Const * base -> k1 ; base -> k2
        ls = np.atleast_1d(base.length_scale).astype(float)
        return ls

    @property
    def noise_level(self) -> float:
        self._check_fitted()
        return float(self.gp_.kernel_.k2.noise_level)

    @property
    def log_marginal_likelihood(self) -> float:
        self._check_fitted()
        return float(self.gp_.log_marginal_likelihood_value_)

    # ------------------------------------------------------------------
    def to_state(self) -> dict:
        """Serialisable state; refit-free reconstruction via fixed kernel."""
        self._check_fitted()
        state = {
            "mean_model": self.mean_model,
            "mean_model_effective": self.mean_model_effective_,
            "kernel": self.kernel,
            "noise_floor": self.noise_floor,
            "names": self.names,
            "scheffe": self.mean_.to_state(),
            "kernel_theta": np.asarray(self.gp_.kernel_.theta),
            "X_train": np.asarray(self._X),
            "resid_train": np.asarray(self._resid),
        }
        if self.block_effects_:
            state["block_effects"] = {int(k): float(v)
                                      for k, v in self.block_effects_.items()}
        if self.block_stats_ is not None:
            state["block_stats"] = dict(self.block_stats_)
        if self._blocks_train is not None:
            state["blocks_train"] = np.asarray(self._blocks_train, dtype=int)
        return state

    @classmethod
    def from_state(cls, d: dict) -> "GPExpert":
        obj = cls(mean_model=d["mean_model"], kernel=d["kernel"],
                  noise_floor=d.get("noise_floor", 1e-6), names=d.get("names"))
        obj.mean_model_effective_ = d.get("mean_model_effective", d["mean_model"])
        if d["scheffe"].get("model") == "constant":
            obj.mean_ = _ConstantMean.from_state(d["scheffe"])
        else:
            obj.mean_ = ScheffeModel.from_state(d["scheffe"])
        X = np.asarray(d["X_train"]); resid = np.asarray(d["resid_train"])
        q = X.shape[1]
        if d["kernel"] == "matern52":
            base = Matern(length_scale=np.ones(q), nu=2.5)
        else:
            base = RBF(length_scale=np.ones(q))
        kernel = ConstantKernel(1.0) * base + WhiteKernel(1.0)
        kernel = kernel.clone_with_theta(np.asarray(d["kernel_theta"]))
        gp = GaussianProcessRegressor(kernel=kernel, alpha=0.0,
                                      optimizer=None, normalize_y=False)
        gp.fit(X, resid)                       # no optimisation, just Cholesky
        obj.gp_ = gp
        obj._X, obj._resid = X, resid
        obj.block_effects_ = {int(k): float(v)
                              for k, v in (d.get("block_effects") or {}).items()}
        obj.block_stats_ = (dict(d["block_stats"])
                            if d.get("block_stats") is not None else None)
        obj._blocks_train = (np.asarray(d["blocks_train"], dtype=int)
                             if d.get("blocks_train") is not None else None)
        obj._fitted = True
        return obj

    # ------------------------------------------------------------------
    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("GPExpert is not fitted; call .fit() first.")
