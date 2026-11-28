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
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats
from scipy.optimize import minimize

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    ConstantKernel, Matern, RBF, WhiteKernel,
)
from sklearn.linear_model import RidgeCV

from ..core.linalg import n_scheffe_params, scheffe_matrix, scheffe_term_names
from .output_warp import OUTPUT_TRANSFORMS, OutputWarp
from .scheffe import ScheffeModel

_ORDER_NAMES = {1: "linear", 2: "quadratic", 3: "cubic",
                4: "quartic", 5: "quintic"}
_NAME_ORDERS = {v: k for k, v in _ORDER_NAMES.items()}


class _ConstantMean:
    """Тренд-заглушка «среднее y» — последний уровень даунгрейда (n < q + запас).

    Честнее интерполирующего полинома: остатки остаются информативными,
    ядро GP учится на реальной вариации, σ не схлопывается в 0.
    """

    def __init__(self, value: float, var_mean: float = 0.0):
        self.value = float(value)
        self.var_mean = float(max(var_mean, 0.0))

    def predict(self, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return np.full(X.shape[0], self.value)

    def predict_var(self, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return np.full(X.shape[0], self.var_mean)

    def to_state(self) -> dict:
        return {"model": "constant", "value": self.value,
                "var_mean": self.var_mean}

    @classmethod
    def from_state(cls, d: dict) -> "_ConstantMean":
        return cls(d["value"], var_mean=float(d.get("var_mean", 0.0)))


class _RidgeMean:
    """Регуляризованный линейный тренд (RidgeCV) на стандартизованных осях (iter108)."""

    def __init__(self, x_lo: np.ndarray, x_sp: np.ndarray,
                 x_mean: np.ndarray, intercept: float, coef: np.ndarray,
                 alpha: float, cov_scaled: np.ndarray, s2_resid: float,
                 n_train: int):
        self.x_lo = np.asarray(x_lo, dtype=float)
        self.x_sp = np.asarray(x_sp, dtype=float)
        self.x_mean = np.asarray(x_mean, dtype=float)
        self.intercept = float(intercept)
        self.coef = np.asarray(coef, dtype=float)
        self.alpha = float(alpha)
        self.cov_scaled = np.asarray(cov_scaled, dtype=float)
        self.s2_resid = float(max(s2_resid, 0.0))
        self.n_train = int(max(n_train, 1))

    @classmethod
    def fit_from_data(cls, X: np.ndarray, y: np.ndarray,
                      x_lo: np.ndarray, x_sp: np.ndarray) -> "_RidgeMean":
        X = np.atleast_2d(np.asarray(X, dtype=float))
        y = np.asarray(y, dtype=float).ravel()
        n, d = X.shape
        Xs = (X - x_lo) / x_sp
        x_mean = Xs.mean(axis=0)
        Xc = Xs - x_mean
        y_mean = float(y.mean())
        yc = y - y_mean
        if n >= 3:
            rg = RidgeCV(alphas=np.logspace(-2, 3, 25), fit_intercept=False).fit(Xc, yc)
            coef = np.asarray(rg.coef_, dtype=float).ravel()
            alpha_best = float(rg.alpha_)
        else:
            coef, alpha_best = np.zeros(d, dtype=float), 1.0
        resid = yc - Xc @ coef
        A = Xc.T @ Xc + alpha_best * np.eye(d)
        try:
            cov_scaled = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            cov_scaled = np.linalg.pinv(A)
        dof = max(float(n) - float(np.trace(Xc @ cov_scaled @ Xc.T)) - 1.0, 1.0)
        return cls(
            x_lo=x_lo, x_sp=x_sp, x_mean=x_mean,
            intercept=y_mean, coef=coef, alpha=alpha_best,
            cov_scaled=cov_scaled, s2_resid=float(np.sum(resid ** 2) / dof),
            n_train=n,
        )

    def predict(self, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return self.intercept + ((X - self.x_lo) / self.x_sp - self.x_mean) @ self.coef

    def predict_var(self, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        Xc = (X - self.x_lo) / self.x_sp - self.x_mean
        quad = np.sum((Xc @ self.cov_scaled) * Xc, axis=1)
        return np.maximum(self.s2_resid * (1.0 / self.n_train + quad), 0.0)

    def to_state(self) -> dict:
        return {
            "model": "ridge", "x_lo": self.x_lo, "x_sp": self.x_sp,
            "x_mean": self.x_mean, "intercept": self.intercept,
            "coef": self.coef, "alpha": self.alpha,
            "cov_scaled": self.cov_scaled, "s2_resid": self.s2_resid,
            "n_train": self.n_train,
        }

    @classmethod
    def from_state(cls, d: dict) -> "_RidgeMean":
        return cls(
            x_lo=np.asarray(d["x_lo"], dtype=float),
            x_sp=np.asarray(d["x_sp"], dtype=float),
            x_mean=np.asarray(d["x_mean"], dtype=float),
            intercept=float(d["intercept"]),
            coef=np.asarray(d["coef"], dtype=float),
            alpha=float(d["alpha"]),
            cov_scaled=np.asarray(d["cov_scaled"], dtype=float),
            s2_resid=float(d.get("s2_resid", 0.0)),
            n_train=int(d.get("n_train", 1)),
        )


def _make_dsp_map_optimizer(n_dims: int):
    """Dimension-scaled MAP-оптимизатор GP (Hvarfner et al., ICML 2024).

    Порядок theta для ``ConstantKernel * Matern/RBF(ARD) + WhiteKernel``:
    ``[log(const), log(ls_0), ..., log(ls_{D-1}), log(noise)]``.

    Приор накладывается ТОЛЬКО на ``log(ls_j) ~ N(√2 + 0.5·ln(D), 3)``
    (канонический Hvarfner 2024): шум и амплитуда остаются свободными,
    чтобы бесшумные/высокоточные отклики (например, гейт или плотность)
    не притягивались к искусственно большому шуму. Если L-BFGS-B проваливается
    в тривиальный чисто-шумовой минимум (``const < 1e-2``), делается страхующий
    перезапуск с ``ls=1.0, noise=1e-3``.
    """
    d = max(int(n_dims), 1)
    mu_ls = float(np.sqrt(2.0) + 0.5 * np.log(d))
    inv_var_ls = 1.0 / 3.0

    def _optimizer(obj_func, initial_theta, bounds):
        def _penalized(theta):
            nll, grad = obj_func(theta, eval_gradient=True)
            if not np.isfinite(nll):
                return 1e12, np.zeros_like(theta)
            if len(theta) == d + 2:
                diff = theta[1:1 + d] - mu_ls
                pen = 0.5 * float(np.sum(diff * diff) * inv_var_ls)
                g = np.array(grad, dtype=float)
                g[1:1 + d] += diff * inv_var_ls
                return float(nll + pen), g
            return float(nll), np.asarray(grad, dtype=float)

        res = minimize(
            _penalized, initial_theta, method="L-BFGS-B", jac=True, bounds=bounds,
        )
        best_x, best_f = res.x, float(res.fun)
        # Если L-BFGS-B сошёлся в чисто-шумовой или плоский локальный минимум
        # (const < 1e-2 или noise > 0.7 при всех ls ≈ exp(mu_ls)), делаем
        # страхующий перезапуск из умеренных ls=1.0 и малого шума 1e-3.
        if len(initial_theta) == d + 2:
            c_fit = float(np.exp(best_x[0]))
            n_fit = float(np.exp(best_x[-1]))
            if c_fit < 0.05 or n_fit > 0.7:
                lo_b = np.array([b[0] for b in bounds], dtype=float)
                hi_b = np.array([b[1] for b in bounds], dtype=float)
                th2 = np.clip(
                    np.concatenate([[0.0], np.zeros(d), [np.log(1e-3)]]),
                    lo_b, hi_b,
                )
                res2 = minimize(
                    _penalized, th2, method="L-BFGS-B", jac=True, bounds=bounds,
                )
                if np.isfinite(res2.fun) and float(res2.fun) < best_f:
                    best_x, best_f = res2.x, float(res2.fun)
        return best_x, best_f

    return _optimizer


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
    """Gaussian-process expert with a Scheffe/Ridge mean and DSP-MAP ARD kernel."""

    def __init__(self, mean_model: Union[str, int] = "quadratic",
                 kernel: str = "matern52", noise_floor: float = 1e-6,
                 n_restarts: int = 15, seed: Optional[int] = None,
                 names: Optional[Sequence[str]] = None,
                 mean_min_dof: int = 3,
                 scale_inputs: bool = True,
                 standardize_y: bool = True,
                 use_dsp_prior: bool = True,
                 regularize_mean: bool = True,
                 kernel_features: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                 y_transform: str = "none",
                 y_transform_params: Optional[Dict[str, Any]] = None):
        if kernel not in ("matern52", "rbf"):
            raise ValueError("kernel must be 'matern52' or 'rbf'.")
        yt = str(y_transform or "none").strip().lower()
        if yt not in OUTPUT_TRANSFORMS:
            raise ValueError(
                f"y_transform must be one of {OUTPUT_TRANSFORMS}, got '{y_transform}'.")
        self.mean_model = mean_model
        self.kernel = kernel
        self.noise_floor = noise_floor
        self.n_restarts = n_restarts
        self.seed = seed
        self.names = names
        self.mean_min_dof = int(mean_min_dof)
        # iter108 (SOTA GP): поосевая нормировка X, стандартизация y,
        # dimension-scaled MAP-приор (Hvarfner et al., ICML 2024),
        # Ridge-регуляризация тренда в высокой размерности и B2a-хук kernel_features.
        self.scale_inputs = bool(scale_inputs)
        self.standardize_y = bool(standardize_y)
        self.use_dsp_prior = bool(use_dsp_prior)
        self.regularize_mean = bool(regularize_mean)
        self.kernel_features = kernel_features
        # iter111 (Output Warping): обратимая трансформация отклика
        self.y_transform: str = yt
        self.y_transform_params: Dict[str, Any] = dict(y_transform_params or {})
        self.y_warp_: OutputWarp = OutputWarp(yt, self.y_transform_params)

        self.mean_model_effective_: Union[str, int, None] = None
        self.mean_: Optional[Union[ScheffeModel, _ConstantMean, _RidgeMean]] = None
        self.gp_: Optional[GaussianProcessRegressor] = None
        self.block_effects_: Dict[int, float] = {}
        self.block_stats_: Optional[Dict[str, float]] = None
        self._blocks_train: Optional[np.ndarray] = None
        self._x_lo_: Optional[np.ndarray] = None
        self._x_sp_: Optional[np.ndarray] = None
        self._y_scale_: float = 1.0
        self._y_shift_: float = 0.0
        self._X_scaled: Optional[np.ndarray] = None
        self._resid_scaled: Optional[np.ndarray] = None
        self._fitted = False

    def _transform_X_for_kernel(self, X: np.ndarray) -> np.ndarray:
        """Перевести X в пространство ядра (kernel_features + per-axis [0, 1])."""
        Z = (np.atleast_2d(np.asarray(self.kernel_features(X), dtype=float))
             if self.kernel_features is not None else X)
        if self._x_lo_ is not None and self._x_sp_ is not None:
            return (Z - self._x_lo_) / self._x_sp_
        return Z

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
            use_ridge = (self.regularize_mean and q >= 8 and n < 5 * q
                         and eff in ("linear", "constant"))
            if eff == "constant" and not use_ridge:
                v_m = float(np.var(y) / max(n, 1)) if n > 1 else 0.0
                self.mean_ = _ConstantMean(float(y.mean()) if n else 0.0,
                                           var_mean=v_m)
            elif use_ridge and n >= 10:
                x_lo = X.min(axis=0)
                x_sp = X.max(axis=0) - x_lo
                x_sp = np.where(x_sp > 1e-12, x_sp, 1.0)
                self.mean_ = _RidgeMean.fit_from_data(X, y, x_lo, x_sp)
            elif eff == "constant":
                v_m = float(np.var(y) / max(n, 1)) if n > 1 else 0.0
                self.mean_ = _ConstantMean(float(y.mean()) if n else 0.0,
                                           var_mean=v_m)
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

        # Пересчёт тренда на y - blk_shift (при λ=0 совпадает с beta_red,
        # при λ=1 — с beta_tr_full)
        y_adj = y - blk_shift
        use_ridge = (self.regularize_mean and q >= 8 and n < 5 * q
                     and eff in ("linear", "constant"))
        if use_ridge and n >= 10:
            x_lo = X.min(axis=0)
            x_sp = X.max(axis=0) - x_lo
            x_sp = np.where(x_sp > 1e-12, x_sp, 1.0)
            self.mean_ = _RidgeMean.fit_from_data(X, y_adj, x_lo, x_sp)
        elif eff == "constant":
            v_m = float(np.var(y_adj) / max(n, 1)) if n > 1 else 0.0
            self.mean_ = _ConstantMean(float(y_adj.mean()) if n else 0.0,
                                       var_mean=v_m)
        else:
            beta_tr, _, _, _ = np.linalg.lstsq(F_tr, y_adj, rcond=None)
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

        # iter111: обратимая трансформация отклика до тренда/блоков/GP
        self.y_warp_ = OutputWarp(self.y_transform, self.y_transform_params).fit(y)
        y_w = self.y_warp_.forward(y)

        resid, blk_eff, blk_stats, blk_arr = self._fit_mean_and_blocks(
            X, y_w, blocks=blocks)
        self.block_effects_ = blk_eff
        self.block_stats_ = blk_stats
        self._blocks_train = blk_arr

        # --- iter108: поосевое масштабирование входов (и опц. kernel_features) ---
        Z = (np.atleast_2d(np.asarray(self.kernel_features(X), dtype=float))
             if self.kernel_features is not None else X)
        d_k = Z.shape[1]
        if self.scale_inputs:
            x_lo = Z.min(axis=0)
            x_sp = Z.max(axis=0) - x_lo
            x_sp = np.where(x_sp > 1e-12, x_sp, 1.0)
            self._x_lo_, self._x_sp_ = x_lo, x_sp
            X_fit = (Z - x_lo) / x_sp
        else:
            self._x_lo_, self._x_sp_ = None, None
            X_fit = Z

        # --- iter108: стандартизация остатков y перед GP ---
        r_std = float(np.std(resid))
        r_mean = float(np.mean(resid))
        if self.standardize_y and r_std > 1e-12:
            self._y_scale_ = r_std
            self._y_shift_ = r_mean
            r_fit = (resid - r_mean) / r_std
        else:
            self._y_scale_ = 1.0
            self._y_shift_ = 0.0
            r_fit = resid

        # --- kernel on scaled residuals ---
        var_r = float(np.var(r_fit))
        if self.scale_inputs:
            lb, ub = 0.05, 1e3
            ls_init = float(min(np.sqrt(max(d_k, 1)), 2.5))
            ls0 = np.full(d_k, np.clip(ls_init, lb, ub))
        else:
            lb = max(_min_pairwise_distance(X_fit), 1e-3)
            ub = 1e3
            ls0 = np.full(d_k, np.clip(np.sqrt(d_k) * lb, lb, ub))

        if self.standardize_y and r_std > 1e-12:
            c_bounds = (1e-4, 1e2)
            nf_scaled = max(self.noise_floor / (self._y_scale_ ** 2), 1e-9)
            n_bounds = (min(nf_scaled, 1e-6), 2.0)
            c0 = float(np.clip(var_r if var_r > 0 else 1.0, c_bounds[0], c_bounds[1]))
            n0 = float(np.clip(max(var_r * 0.02, nf_scaled), n_bounds[0], n_bounds[1]))
        else:
            c_bounds = (1e-6, 1e6)
            n_bounds = (self.noise_floor, 1e2)
            c0 = float(np.clip(var_r + 1e-6, c_bounds[0], c_bounds[1]))
            n0 = float(np.clip(max(var_r * 0.1, self.noise_floor),
                               n_bounds[0], n_bounds[1]))

        const = ConstantKernel(c0, c_bounds)
        if self.kernel == "matern52":
            base = Matern(length_scale=ls0, nu=2.5, length_scale_bounds=(lb, ub))
        else:
            base = RBF(length_scale=ls0, length_scale_bounds=(lb, ub))
        white = WhiteKernel(noise_level=n0, noise_level_bounds=n_bounds)
        kernel = const * base + white

        use_map = (self.use_dsp_prior and self.scale_inputs
                   and self.standardize_y and r_std > 1e-12 and d_k >= 6)
        optimizer = (_make_dsp_map_optimizer(d_k) if use_map
                     else "fmin_l_bfgs_b")

        gp = GaussianProcessRegressor(
            kernel=kernel, alpha=1e-10, normalize_y=False,
            optimizer=optimizer,
            n_restarts_optimizer=self.n_restarts, random_state=self.seed,
        )
        gp.fit(X_fit, r_fit)
        self.gp_ = gp
        self._X, self._resid = X, resid
        self._X_scaled, self._resid_scaled = X_fit, r_fit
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
        X_k = self._transform_X_for_kernel(X)
        if return_std or self.y_warp_.kind != "none":
            resid_mean_s, resid_std_s = self.gp_.predict(X_k, return_std=True)
            resid_mean = resid_mean_s * self._y_scale_ + self._y_shift_
            var_gp = (resid_std_s * self._y_scale_) ** 2
            var_tr_fn = getattr(self.mean_, "predict_var", None)
            var_tr = var_tr_fn(X) if callable(var_tr_fn) else 0.0
            mu_w = trend + shift + resid_mean
            sd_w = np.sqrt(np.maximum(var_gp + var_tr, 0.0))
            if self.y_warp_.kind != "none":
                mu_y, sd_y = self.y_warp_.inverse_moments(mu_w, sd_w)
                return GPPrediction(mean=mu_y, std=sd_y) if return_std else mu_y
            return GPPrediction(mean=mu_w, std=sd_w)
        resid_mean_s = self.gp_.predict(X_k, return_std=False)
        resid_mean = resid_mean_s * self._y_scale_ + self._y_shift_
        return trend + shift + resid_mean

    # ------------------------------------------------------------------
    def loo_scores(self, indices: Optional[Sequence[int]] = None
                   ) -> Tuple[np.ndarray, np.ndarray]:
        """Leave-one-out на ФИКСИРОВАННЫХ гиперпараметрах (iter104/iter108)."""
        self._check_fitted()
        X_k = np.asarray(
            self._X_scaled if self._X_scaled is not None else self._X, float)
        r_s = np.asarray(
            self._resid_scaled if self._resid_scaled is not None else self._resid,
            float).ravel()
        scale = float(self._y_scale_)
        idx = (np.arange(len(r_s)) if indices is None
               else np.asarray(list(indices), int))
        K = self.gp_.kernel_(X_k)
        K = K + 1e-12 * np.eye(len(r_s))
        Kinv = np.linalg.inv(K)
        alpha = Kinv @ r_s
        diag = np.maximum(np.diag(Kinv), 1e-300)
        mu_s = r_s - alpha / diag
        var_s = 1.0 / diag
        err2 = ((r_s[idx] - mu_s[idx]) * scale) ** 2
        var = var_s[idx] * (scale ** 2)
        logp = -0.5 * np.log(2.0 * np.pi * var) - err2 / (2.0 * var)
        return np.asarray(logp, float), np.asarray(err2, float)

    def cv_scores(self, X, y, *, blocks: Optional[Sequence[int]] = None,
                  n_splits: int = 5, seed: Optional[int] = None
                  ) -> Dict[str, float]:
        """Честная K-fold кросс-валидация с полным переобучением тренда/блоков/GP (iter108)."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        y = np.asarray(y, dtype=float).ravel()
        n = len(y)
        k = int(min(max(2, n_splits), n))
        if n < 4:
            return {"n": n, "n_splits": 0, "rmse": float("nan"),
                    "r2": float("nan"), "nlpd": float("nan"),
                    "cov95": float("nan")}
        blk = (np.asarray(list(blocks), dtype=int).ravel()
               if blocks is not None else None)
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        order = rng.permutation(n)
        folds = np.array_split(order, k)
        y_true_list, mu_list, sd_list = [], [], []
        for te in folds:
            mask = np.ones(n, dtype=bool)
            mask[te] = False
            tr = np.flatnonzero(mask)
            sub = GPExpert(
                mean_model=self.mean_model, kernel=self.kernel,
                noise_floor=self.noise_floor,
                n_restarts=min(self.n_restarts, 3),
                seed=self.seed, names=self.names,
                mean_min_dof=self.mean_min_dof,
                scale_inputs=self.scale_inputs,
                standardize_y=self.standardize_y,
                use_dsp_prior=self.use_dsp_prior,
                regularize_mean=self.regularize_mean,
                kernel_features=self.kernel_features,
                y_transform=self.y_transform,
                y_transform_params=self.y_transform_params,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sub.fit(X[tr], y[tr], blocks=(blk[tr] if blk is not None else None))
            if blk is not None and sub.block_effects_:
                mu_te = np.empty(len(te), dtype=float)
                sd_te = np.empty(len(te), dtype=float)
                for j, idx_pt in enumerate(te):
                    b_id = int(blk[idx_pt])
                    pr = sub.predict(
                        X[idx_pt:idx_pt + 1], return_std=True,
                        block=(b_id if b_id in sub.block_effects_ else None),
                    )
                    mu_te[j] = float(pr.mean[0])
                    sd_te[j] = float(pr.std[0])
            else:
                pred = sub.predict(X[te], return_std=True)
                mu_te = np.asarray(pred.mean, dtype=float).ravel()
                sd_te = np.asarray(pred.std, dtype=float).ravel()
            y_true_list.append(y[te])
            mu_list.append(mu_te)
            sd_list.append(np.maximum(sd_te, 1e-12))
        yt = np.concatenate(y_true_list)
        mu = np.concatenate(mu_list)
        sd = np.concatenate(sd_list)
        err2 = (yt - mu) ** 2
        sst = float(np.sum((yt - yt.mean()) ** 2))
        rmse = float(np.sqrt(np.mean(err2)))
        r2 = (1.0 - float(np.sum(err2)) / sst) if sst > 1e-30 else float("nan")
        nlpd = float(np.mean(0.5 * np.log(2.0 * np.pi * sd ** 2) + 0.5 * err2 / (sd ** 2)))
        cov95 = float(np.mean(np.abs(yt - mu) <= 1.96 * sd))
        return {"n": int(n), "n_splits": int(k), "rmse": rmse,
                "r2": float(r2), "nlpd": nlpd, "cov95": cov95}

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
        return float(self.gp_.kernel_.k2.noise_level) * (float(self._y_scale_) ** 2)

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
            "scale_inputs": bool(self.scale_inputs),
            "standardize_y": bool(self.standardize_y),
            "use_dsp_prior": bool(self.use_dsp_prior),
            "regularize_mean": bool(self.regularize_mean),
            "y_scale": float(self._y_scale_),
            "y_shift": float(self._y_shift_),
        }
        if self._x_lo_ is not None and self._x_sp_ is not None:
            state["x_lo"] = np.asarray(self._x_lo_, dtype=float)
            state["x_sp"] = np.asarray(self._x_sp_, dtype=float)
        if self._X_scaled is not None and self.kernel_features is not None:
            state["X_scaled_train"] = np.asarray(self._X_scaled, dtype=float)
        if self.block_effects_:
            state["block_effects"] = {int(k): float(v)
                                      for k, v in self.block_effects_.items()}
        if self.block_stats_ is not None:
            state["block_stats"] = dict(self.block_stats_)
        if self._blocks_train is not None:
            state["blocks_train"] = np.asarray(self._blocks_train, dtype=int)
        if self.y_warp_.kind != "none":
            state["y_transform"] = self.y_warp_.kind
            state["y_warp"] = self.y_warp_.to_state()
        return state

    @classmethod
    def from_state(cls, d: dict, *,
                   kernel_features: Optional[Callable[[np.ndarray], np.ndarray]] = None
                   ) -> "GPExpert":
        # Обратная совместимость со старыми/golden-сейвами без ключей iter108:
        # если ключей масштабирования нет, восстанавливаем без масштабирования.
        has_x_scale = ("x_lo" in d and "x_sp" in d)
        has_y_scale = ("y_scale" in d)
        warp_d = d.get("y_warp")
        y_tf = str(d.get("y_transform", "none") or "none")
        y_tf_params = (dict(warp_d.get("params") or {})
                       if isinstance(warp_d, dict) else None)
        obj = cls(
            mean_model=d["mean_model"], kernel=d["kernel"],
            noise_floor=d.get("noise_floor", 1e-6), names=d.get("names"),
            scale_inputs=bool(d.get("scale_inputs", has_x_scale)),
            standardize_y=bool(d.get("standardize_y", has_y_scale)),
            use_dsp_prior=bool(d.get("use_dsp_prior", has_y_scale)),
            regularize_mean=bool(d.get("regularize_mean", False)),
            kernel_features=kernel_features,
            y_transform=y_tf,
            y_transform_params=y_tf_params,
        )
        if isinstance(warp_d, dict):
            obj.y_warp_ = OutputWarp.from_state(warp_d)
        obj.mean_model_effective_ = d.get("mean_model_effective", d["mean_model"])
        m_kind = d["scheffe"].get("model")
        if m_kind == "constant":
            obj.mean_ = _ConstantMean.from_state(d["scheffe"])
        elif m_kind == "ridge":
            obj.mean_ = _RidgeMean.from_state(d["scheffe"])
        else:
            obj.mean_ = ScheffeModel.from_state(d["scheffe"])

        X = np.asarray(d["X_train"], dtype=float)
        resid = np.asarray(d["resid_train"], dtype=float)
        obj._x_lo_ = np.asarray(d["x_lo"], dtype=float) if has_x_scale else None
        obj._x_sp_ = np.asarray(d["x_sp"], dtype=float) if has_x_scale else None
        obj._y_scale_ = float(d.get("y_scale", 1.0))
        obj._y_shift_ = float(d.get("y_shift", 0.0))

        if "X_scaled_train" in d:
            X_fit = np.asarray(d["X_scaled_train"], dtype=float)
        else:
            X_fit = obj._transform_X_for_kernel(X)
        r_fit = ((resid - obj._y_shift_) / obj._y_scale_
                 if abs(obj._y_scale_ - 1.0) > 0 or obj._y_shift_ != 0.0
                 else resid)

        d_k = X_fit.shape[1]
        if d["kernel"] == "matern52":
            base = Matern(length_scale=np.ones(d_k), nu=2.5)
        else:
            base = RBF(length_scale=np.ones(d_k))
        kernel = ConstantKernel(1.0) * base + WhiteKernel(1.0)
        kernel = kernel.clone_with_theta(np.asarray(d["kernel_theta"]))
        alpha_val = 1e-10 if (has_x_scale or has_y_scale) else 0.0
        gp = GaussianProcessRegressor(kernel=kernel, alpha=alpha_val,
                                      optimizer=None, normalize_y=False)
        gp.fit(X_fit, r_fit)                    # no optimisation, just Cholesky
        obj.gp_ = gp
        obj._X, obj._resid = X, resid
        obj._X_scaled, obj._resid_scaled = X_fit, r_fit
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
