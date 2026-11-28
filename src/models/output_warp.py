"""models/output_warp.py — iter111: обратимые трансформации отклика для GPExpert."""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy import stats

OUTPUT_TRANSFORMS = ("none", "log", "yeo_johnson", "logit")

_GH_X, _GH_W = np.polynomial.hermite.hermgauss(15)
_GH_SQRT2_X = np.sqrt(2.0) * _GH_X
_GH_W_NORM = _GH_W / np.sqrt(np.pi)


class OutputWarp:
    """Обратимая трансформация ``y ↔ z`` с 15-узловой квадратурой Гаусса–Эрмита."""

    def __init__(self, kind: str = "none",
                 params: Optional[Dict[str, Any]] = None):
        k = str(kind or "none").strip().lower()
        if k not in OUTPUT_TRANSFORMS:
            raise ValueError(
                f"Неизвестный y_transform '{kind}': допустимы {OUTPUT_TRANSFORMS}.")
        self.kind: str = k
        self.params: Dict[str, Any] = dict(params or {})
        self.shift_: float = 0.0
        self.lmbda_: float = 1.0
        self.lo_: float = 0.0
        self.hi_: float = 1.0
        self.eps_: float = 1e-3
        self._fitted: bool = False

    def fit(self, y: np.ndarray) -> "OutputWarp":
        y = np.asarray(y, dtype=float).ravel()
        if self.kind == "none":
            self._fitted = True
            return self
        if self.kind == "log":
            ymin = float(np.min(y)) if y.size else 1.0
            if "shift" in self.params and self.params["shift"] is not None:
                sh = float(self.params["shift"])
                if ymin <= sh:
                    raise ValueError(
                        f"y_transform='log': min(y)={ymin:.6g} ≤ shift={sh:.6g}.")
                self.shift_ = sh
            elif ymin > 0.0:
                self.shift_ = 0.0
            else:
                span = float(np.ptp(y)) if y.size > 1 else 1.0
                self.shift_ = ymin - max(1e-3 * span, 1e-6)
            self._fitted = True
            return self
        if self.kind == "yeo_johnson":
            if "lmbda" in self.params and self.params["lmbda"] is not None:
                self.lmbda_ = float(self.params["lmbda"])
            elif y.size >= 4 and float(np.std(y)) > 1e-12:
                try:
                    _, lam = stats.yeojohnson(y)
                    # [0.0, 2.0] — точная область без полюсов у обратного
                    # преобразования Yeo–Johnson на (-∞, +∞): при lam < 0
                    # у z >= 0 возникает вертикальная асимптота z = -1/lam,
                    # где E[g(Z)] для гауссовского Z расходится.
                    self.lmbda_ = float(np.clip(lam, 0.0, 2.0))
                except Exception:
                    self.lmbda_ = 1.0
            else:
                self.lmbda_ = 1.0
            self._fitted = True
            return self
        if self.kind == "logit":
            if "lo" not in self.params or "hi" not in self.params:
                raise ValueError(
                    "y_transform='logit' требует границы params={'lo': ..., 'hi': ...}.")
            lo = float(self.params["lo"])
            hi = float(self.params["hi"])
            if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
                raise ValueError(
                    f"y_transform='logit': требуется lo < hi, дано ({lo}, {hi}).")
            eps = float(self.params.get("eps", 1e-3))
            if not (0.0 < eps < 0.25):
                raise ValueError(
                    f"y_transform='logit': eps должен быть в (0, 0.25), дано {eps}.")
            self.lo_, self.hi_, self.eps_ = lo, hi, eps
            self._fitted = True
            return self

    def forward(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        if self.kind == "none":
            return y.copy()
        if self.kind == "log":
            return np.log(np.maximum(y - self.shift_, 1e-12))
        if self.kind == "yeo_johnson":
            return self._yj_forward(y, self.lmbda_)
        if self.kind == "logit":
            u = (y - self.lo_) / (self.hi_ - self.lo_)
            u = np.clip(u, self.eps_, 1.0 - self.eps_)
            return np.log(u / (1.0 - u))
        return y.copy()

    def inverse(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        if self.kind == "none":
            return z.copy()
        if self.kind == "log":
            return self.shift_ + np.exp(np.clip(z, -40.0, 40.0))
        if self.kind == "yeo_johnson":
            return self._yj_inverse(z, self.lmbda_)
        if self.kind == "logit":
            zc = np.clip(z, -40.0, 40.0)
            u = 1.0 / (1.0 + np.exp(-zc))
            return self.lo_ + (self.hi_ - self.lo_) * u
        return z.copy()

    def inverse_moments(self, mu_z: np.ndarray,
                        sd_z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Отобразить ``Z ~ N(mu_z, sd_z²)`` в физические ``(mean_y, std_y)``."""
        mu_z = np.asarray(mu_z, dtype=float).ravel()
        sd_z = np.maximum(np.asarray(sd_z, dtype=float).ravel(), 0.0)
        if self.kind == "none":
            return mu_z, sd_z
        Z = mu_z[:, None] + sd_z[:, None] * _GH_SQRT2_X[None, :]
        Y = self.inverse(Z)
        mean_y = Y @ _GH_W_NORM
        diff = Y - mean_y[:, None]
        var_y = np.maximum((diff * diff) @ _GH_W_NORM, 0.0)
        return mean_y, np.sqrt(var_y)

    @staticmethod
    def _yj_forward(y: np.ndarray, lam: float) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        out = np.empty_like(y, dtype=float)
        pos = y >= 0.0
        neg = ~pos
        if np.any(pos):
            yp = y[pos]
            out[pos] = (np.log1p(yp) if abs(lam) < 1e-12
                        else (np.power(yp + 1.0, lam) - 1.0) / lam)
        if np.any(neg):
            yn = y[neg]
            out[neg] = (-np.log1p(-yn) if abs(lam - 2.0) < 1e-12
                        else -(np.power(-yn + 1.0, 2.0 - lam) - 1.0) / (2.0 - lam))
        return out

    @staticmethod
    def _yj_inverse(z: np.ndarray, lam: float) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        out = np.empty_like(z, dtype=float)
        pos = z >= 0.0
        neg = ~pos
        if np.any(pos):
            zp = z[pos]
            if abs(lam) < 1e-12:
                out[pos] = np.expm1(np.clip(zp, -40.0, 40.0))
            else:
                base = np.maximum(lam * zp + 1.0, 1e-12)
                out[pos] = np.exp(np.clip(np.log(base) / lam, -40.0, 40.0)) - 1.0
        if np.any(neg):
            zn = z[neg]
            if abs(lam - 2.0) < 1e-12:
                out[neg] = -np.expm1(np.clip(-zn, -40.0, 40.0))
            else:
                base = np.maximum(-(2.0 - lam) * zn + 1.0, 1e-12)
                out[neg] = 1.0 - np.exp(
                    np.clip(np.log(base) / (2.0 - lam), -40.0, 40.0))
        return out

    def to_state(self) -> Dict[str, Any]:
        return {
            "kind": self.kind, "params": dict(self.params),
            "shift": float(self.shift_), "lmbda": float(self.lmbda_),
            "lo": float(self.lo_), "hi": float(self.hi_), "eps": float(self.eps_),
        }

    @classmethod
    def from_state(cls, d: Dict[str, Any]) -> "OutputWarp":
        obj = cls(kind=d.get("kind", "none"), params=d.get("params"))
        obj.shift_ = float(d.get("shift", 0.0))
        obj.lmbda_ = float(d.get("lmbda", 1.0))
        obj.lo_ = float(d.get("lo", 0.0))
        obj.hi_ = float(d.get("hi", 1.0))
        obj.eps_ = float(d.get("eps", 1e-3))
        obj._fitted = True
        return obj

        return self
