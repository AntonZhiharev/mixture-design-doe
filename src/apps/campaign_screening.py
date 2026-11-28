"""apps/campaign_screening.py — M3-минималка: интерпретируемый анализ скрининга.

После измеренного стартового дизайна (seed) ядро кампании обучает GP-суррогаты
(:class:`GPExpert`, канон §5/§12), но пользователю нужна БЫСТРАЯ интерпретируемая сводка
«что показали опыты»: какой компонент на какое свойство влияет и насколько модель
объясняет данные. Этот слой — перенос M3 из спецификации (REBUILD_SPEC §17, «3b»:
«M3 screening — Scheffé-fit + ARD на КАЖДОЕ свойство; сводка главных эффектов»).

Объём минималки (согласовано): анализ ведётся ТОЛЬКО по СОСТАВУ (mixture-доли,
Scheffé-quadratic) — процесс-оси здесь игнорируются; их роль остаётся за общими
GP-суррогатами. Слой ЧИСТЫЙ (без Streamlit): все функции тестируются напрямую
и возвращают либо ``pandas.DataFrame`` (для показа/Excel), либо JSON-сериализуемый
``dict`` (для UI и MCP-ассистента).

Переиспользуем проверенные M3-инструменты (decision #1 «перенос рабочих M1–M3»):
  * :class:`src.models.scheffe.ScheffeModel` — OLS Шеффе + ANOVA + p-values;
  * :func:`src.models.screening.significant_terms` — значимые термы (p < α);
  * :func:`src.models.screening.screen_components` — ARD-GP важность компонентов.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from ..core.linalg import n_scheffe_params
from ..models.scheffe import ScheffeModel
from ..models.screening import significant_terms, screen_components


# ----------------------------------------------------------------------
# Извлечение (состав, отклик) из ОБЩЕЙ базы кампании (mixture-only)
# ----------------------------------------------------------------------
def mixture_response(runner, prop: str) -> tuple[np.ndarray, np.ndarray]:
    """(Xmix, y) для свойства ``prop`` из общей базы: только mixture-доли + отклик.

    Берёт первые ``q`` координат составного ``runner.X`` (это mixture-доли Σ=1;
    процесс-оси идут после и здесь НЕ используются, объём минималки) и столбец
    ``runner.Y`` соответствующего свойства. Строки с не-измеренным (NaN) откликом
    выбрасываются (§13.7: новый отклик у старых точек = MISSING). ``prop`` вне
    схемы или пустая база — явный отказ (A0.6)."""
    if prop not in list(runner.property_names):
        raise KeyError(f"Свойство «{prop}» не объявлено в схеме "
                       f"({list(runner.property_names)}).")
    X = getattr(runner, "X", None)
    Y = getattr(runner, "Y", None)
    if X is None or Y is None or len(X) == 0:
        raise ValueError("Общая база пуста — сначала измерьте стартовый дизайн "
                         "(seed).")
    X = np.atleast_2d(np.asarray(X, float))
    Y = np.atleast_2d(np.asarray(Y, float))
    q = int(runner.current_schema.n_mixture)
    j = runner.prop_index[prop]
    Xmix = X[:, :q]
    y = Y[:, j]
    keep = ~np.isnan(y)
    return Xmix[keep], y[keep]


# ----------------------------------------------------------------------
# Фиты (переиспользуют M3-инструменты)
# ----------------------------------------------------------------------
def fit_scheffe(runner, prop: str, *, model: str = "quadratic") -> ScheffeModel:
    """Обучить :class:`ScheffeModel` (mixture-only) на свойстве ``prop`` (M3).

    Поддерживает ``model="linear"``, ``"quadratic"`` и ``"auto"`` (автоматически
    выбирает ``"linear"``, если для ``"quadratic"`` число параметров ``p >= n``).
    """
    Xmix, y = mixture_response(runner, prop)
    names = list(runner.current_schema.mixture_names)
    eff_model = model
    if model == "auto":
        q = len(names)
        p_quad = n_scheffe_params(q, 2)
        eff_model = "quadratic" if len(y) > p_quad else "linear"
    return ScheffeModel(model=eff_model, names=names).fit(Xmix, y)


def linear_full_screening(
    runner,
    prop: str,
    *,
    include_process: bool = True,
    include_block: bool = True,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """iter107: линейный OLS-скрининг «смесь (Шеффе linear) + процесс + блок».

    В отличие от квадратичной модели Шеффе (которая при q=18, n=70 имеет p=171 > n
    и вырождена), линейная модель ``[X_mix | X_proc_centered | Z_block]`` имеет
    ``p = q + d + (B-1)`` (23 параметра при 70 опытах) — полная идентифицируемость,
    честные t-статистики, p-values, R² и adj-R².
    """
    if prop not in list(runner.property_names):
        raise KeyError(f"Свойство «{prop}» не объявлено в схеме "
                       f"({list(runner.property_names)}).")
    X = getattr(runner, "X", None)
    Y = getattr(runner, "Y", None)
    if X is None or Y is None or len(X) == 0:
        raise ValueError("Общая база пуста — сначала измерьте стартовый дизайн.")
    X = np.atleast_2d(np.asarray(X, float))
    Y = np.atleast_2d(np.asarray(Y, float))
    j = runner.prop_index[prop]
    y_all = Y[:, j]
    keep = np.isfinite(y_all)
    n = int(keep.sum())
    if n < 3:
        raise ValueError(f"Для свойства «{prop}» измерено {n} точек (нужно ≥ 3).")

    sch = runner.current_schema
    mix_names = list(sch.mixture_names)
    proc_names = list(sch.process_names)
    q, d = len(mix_names), len(proc_names)

    Xk = X[keep]
    y = y_all[keep]
    cols_M = [Xk[:, :q]]
    term_names = list(mix_names)

    if include_process and d > 0:
        Xp = Xk[:, q:q + d].copy()
        pb = sch.process_block()
        if pb is not None:
            for i in range(n):
                Xp[i] = pb.from_code(Xp[i])
        Xp_c = Xp - Xp.mean(axis=0, keepdims=True)
        cols_M.append(Xp_c)
        term_names.extend(proc_names)

    if include_block:
        blocks = np.asarray(runner.point_blocks(), dtype=int)[keep]
        uniq = sorted(int(v) for v in set(blocks.tolist()))
        if len(uniq) >= 2:
            B = len(uniq)
            idx_map = {b: k for k, b in enumerate(uniq)}
            Z = np.zeros((n, B - 1), dtype=float)
            for i, b in enumerate(blocks):
                idx = idx_map[int(b)]
                if idx < B - 1:
                    Z[i, idx] = 1.0
                else:
                    Z[i, :] = -1.0
            cols_M.append(Z)
            term_names.extend([f"Блок_{b}" for b in uniq[:-1]])

    M = np.hstack(cols_M)
    p = M.shape[1]
    beta, _, _, _ = np.linalg.lstsq(M, y, rcond=None)
    y_hat = M @ beta
    resid = y - y_hat
    sse = float(resid @ resid)
    sst = float(((y - y.mean()) ** 2).sum())
    df_resid = max(n - p, 0)
    r2 = 1.0 - sse / sst if sst > 0 else 1.0
    adj_r2 = (1.0 - (sse / df_resid) / (sst / (n - 1))
              if df_resid > 0 and sst > 0 else float("nan"))
    sigma2 = sse / df_resid if df_resid > 0 else 0.0
    rmse = float(np.sqrt(sigma2)) if df_resid > 0 else 0.0

    try:
        cov = sigma2 * np.linalg.pinv(M.T @ M)
        se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    except np.linalg.LinAlgError:
        se = np.full(p, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_stat = beta / se
    p_vals = (2.0 * stats.t.sf(np.abs(t_stat), df=df_resid)
              if df_resid > 0 else np.full(p, np.nan))
    coef_df = pd.DataFrame({
        "term": term_names,
        "estimate": beta,
        "std_error": se,
        "t_stat": t_stat,
        "p_value": p_vals,
    })
    sig_df = coef_df[coef_df["p_value"] < float(alpha)].sort_values("p_value")
    return {
        "property": prop,
        "model": "linear_full",
        "include_process": bool(include_process),
        "include_block": bool(include_block),
        "summary": {
            "n": n, "p": p, "df_resid": df_resid,
            "r2": float(r2),
            "adj_r2": (float(adj_r2) if np.isfinite(adj_r2) else None),
            "rmse": float(rmse),
            "underdetermined": bool(n < p),
        },
        "coefficients": _records(coef_df),
        "significant_terms": _records(sig_df),
        "n_significant": int(len(sig_df)),
        "alpha": float(alpha),
    }


def component_importance(runner, prop: str, *, rel_threshold: float = 0.15,
                         n_restarts: int = 6, seed: Optional[int] = 0):
    """ARD-GP ранжирование компонентов по влиянию на ``prop`` (M3-скрининг)."""
    Xmix, y = mixture_response(runner, prop)
    names = list(runner.current_schema.mixture_names)
    return screen_components(Xmix, y, names=names, rel_threshold=rel_threshold,
                             n_restarts=n_restarts, seed=seed)


# ----------------------------------------------------------------------
# Сводный отчёт по свойству (JSON-сериализуемый — для UI и MCP)
# ----------------------------------------------------------------------
def _records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """DataFrame → список записей с НАТИВНЫМИ python-типами (JSON-safe; NaN→None)."""
    import json
    return json.loads(df.to_json(orient="records"))


def screening_report(runner, prop: str, *, alpha: float = 0.05,
                     model: str = "quadratic", rel_threshold: float = 0.15,
                     n_restarts: int = 6, seed: Optional[int] = 0
                     ) -> Dict[str, Any]:
    """M3-сводка по свойству ``prop`` (JSON-сериализуемый ``dict``).

    Содержит: имена компонентов; статистику фита (n, p, R², adj-R², RMSE, флаг
    недоопределённости n<p); таблицу коэффициентов Шеффе (оценка/SE/t/p);
    ANOVA (F-тест значимости регрессии); список значимых термов (p < ``alpha``);
    ARD-ранжирование компонентов (lengthscale/важность/active) и ``q_eff``.
    Всё анализируется ТОЛЬКО по составу (mixture-only, объём минималки)."""
    sm = fit_scheffe(runner, prop, model=model)
    sc = component_importance(runner, prop, rel_threshold=rel_threshold,
                              n_restarts=n_restarts, seed=seed)
    summ = sm.summary()
    summ["underdetermined"] = bool(summ["n"] < summ["p"])
    sig = significant_terms(sm, alpha=alpha)
    return {
        "property": prop,
        "model": model,
        "components": list(runner.current_schema.mixture_names),
        "summary": {k: (float(v) if isinstance(v, (int, float, np.floating))
                        and not isinstance(v, bool) else v)
                    for k, v in summ.items()},
        "coefficients": _records(sm.coefficient_table()),
        "anova": _records(sm.anova()),
        "alpha": float(alpha),
        "significant_terms": _records(sig),
        "n_significant": int(len(sig)),
        "component_ranking": _records(sc.table),
        "q_eff": int(sc.q_eff),
        "gp_loglik": float(sc.gp_loglik),
        "noise_level": float(sc.noise_level),
    }


# ----------------------------------------------------------------------
# Матрица влияний «компонент × свойство» — главный итог скрининга
# ----------------------------------------------------------------------
def influence_matrix(runner, properties: Optional[Sequence[str]] = None, *,
                     rel_threshold: float = 0.15, n_restarts: int = 6,
                     seed: Optional[int] = 0) -> pd.DataFrame:
    """ARD-важность компонентов на каждое свойство → матрица (компонент × свойство).

    Строки — компоненты смеси, столбцы — свойства; значение ∈ [0,1] (важность =
    нормированная обратная ARD-lengthscale, максимум по свойству = 1). Это главный
    итог скрининга «какой компонент на какое свойство влияет» одной таблицей.
    Свойства без измерений/с недостаточными данными пропускаются (столбец NaN)."""
    comps = list(runner.current_schema.mixture_names)
    props = list(properties) if properties is not None else list(
        runner.property_names)
    cols: Dict[str, np.ndarray] = {}
    for p in props:
        try:
            sc = component_importance(runner, p, rel_threshold=rel_threshold,
                                      n_restarts=n_restarts, seed=seed)
            imp = {c: float(v) for c, v in zip(sc.component_names, sc.importance)}
            cols[p] = np.array([imp.get(c, np.nan) for c in comps], float)
        except (ValueError, KeyError):
            cols[p] = np.full(len(comps), np.nan)
    return pd.DataFrame(cols, index=comps).round(4)


def screening_overview(runner, properties: Optional[Sequence[str]] = None, *,
                       rel_threshold: float = 0.15, n_restarts: int = 6,
                       seed: Optional[int] = 0) -> Dict[str, Any]:
    """Матрица влияний + R² по свойствам → JSON-сериализуемая сводка (UI/MCP)."""
    mat = influence_matrix(runner, properties, rel_threshold=rel_threshold,
                           n_restarts=n_restarts, seed=seed)
    r2: Dict[str, Any] = {}
    for p in list(mat.columns):
        try:
            r2[p] = float(fit_scheffe(runner, p).r2)
        except (ValueError, KeyError):
            r2[p] = None
    return {
        "components": list(mat.index),
        "properties": list(mat.columns),
        "importance": [[None if pd.isna(v) else float(v) for v in row]
                       for row in mat.to_numpy()],
        "r2": r2,
    }
