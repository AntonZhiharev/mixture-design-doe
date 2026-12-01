"""apps/campaign_viz.py — iter107: корреляционный анализ и взаимодействия 1..4 порядка.

Чистый слой (без Streamlit):
  * ``correlation_matrix_factors_responses`` — матрица (mixture + process [+ Блок]) × отклики
    с матрицами p-values и парных размеров выборки ``n``;
  * ``correlation_matrix_responses`` — матрица отклики × отклики (r, p, n);
  * ``higher_order_correlations`` — корреляции полиномиальных/производных термов
    выбранных факторов степени 1..4 с откликом (Pearson/Spearman, p-value,
    BH-FDR ``q_value``, защита от комбинаторного взрыва);
  * ``top_factors_by_first_order`` — пресет выбора топ-K факторов по |r| 1-го порядка;
  * ``make_correlation_heatmap`` и ``make_interactions_bar_chart`` — интерактивные
    фигуры Plotly для UI.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, combinations_with_replacement
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats


VALID_METHODS = ("pearson", "spearman")
VALID_MIXTURE_SCALES = ("auto", "phr", "fraction")
MAX_INTERACTION_TERMS = 20000
_CONST_REL_TOL = 1e-9
_CONST_ABS_TOL = 1e-12


@dataclass
class CorrelationMatrixResult:
    """Результат расчёта матрицы корреляций (r, p-values, парные n)."""

    corr: pd.DataFrame
    pvalues: pd.DataFrame
    counts: pd.DataFrame
    method: str
    mixture_scale: str = "fraction"
    dropped_constants: Tuple[Tuple[str, float], ...] = ()


def can_use_phr_scale(runner) -> bool:
    """Проверить, можно ли перевести mixture-координаты runner.X в phr."""
    X = getattr(runner, "X", None)
    spec = getattr(runner, "phr_spec", None)
    if spec is None or X is None or len(X) == 0:
        return False
    mix_names = list(runner.current_schema.mixture_names)
    if list(spec.component_names) != mix_names:
        return False
    X_arr = np.atleast_2d(np.asarray(X, dtype=float))
    try:
        spec.fractions_to_phr(X_arr[:, :len(mix_names)])
    except (ValueError, KeyError, TypeError):
        return False
    return True


def _resolve_mixture_scale(runner, mixture_scale: str) -> str:
    """Разрешить ``mixture_scale`` ('auto'|'phr'|'fraction') в 'phr' или 'fraction'."""
    if mixture_scale not in VALID_MIXTURE_SCALES:
        raise ValueError(
            f"mixture_scale должен быть из {VALID_MIXTURE_SCALES}, дано {mixture_scale!r}."
        )
    if mixture_scale == "fraction":
        return "fraction"
    if mixture_scale == "auto":
        return "phr" if can_use_phr_scale(runner) else "fraction"
    # mixture_scale == "phr"
    if not can_use_phr_scale(runner):
        raise ValueError(
            "Шкала 'phr' недоступна: у проекта нет согласованной phr_spec с якорем "
            "для текущих mixture-компонентов."
        )
    return "phr"


def _is_constant_series(arr: np.ndarray) -> Tuple[bool, float]:
    """Проверить, является ли вектор практически константой (с учётом погрешности округления)."""
    finite = arr[np.isfinite(arr)]
    if len(finite) == 0:
        return True, float("nan")
    mean_v = float(np.mean(finite))
    sd = float(np.std(finite))
    tol = max(_CONST_ABS_TOL, _CONST_REL_TOL * max(1.0, abs(mean_v)))
    return (sd <= tol), mean_v


def extract_factor_table(
    runner,
    *,
    include_block: bool = True,
    use_real_process: bool = True,
    mixture_scale: str = "auto",
    drop_constants: bool = True,
) -> Tuple[pd.DataFrame, str, Tuple[Tuple[str, float], ...]]:
    """Извлечь DataFrame факторов, фактическую шкалу смеси и список отброшенных констант."""
    X = getattr(runner, "X", None)
    if X is None or len(X) == 0:
        raise ValueError("Общая база пуста — сначала зафиксируйте измерения.")
    X = np.atleast_2d(np.asarray(X, dtype=float))
    sch = runner.current_schema
    mix_names = list(sch.mixture_names)
    proc_names = list(sch.process_names)
    q = len(mix_names)
    d = len(proc_names)

    scale = _resolve_mixture_scale(runner, mixture_scale)
    mix_mat = X[:, :q].copy()
    if scale == "phr":
        mix_mat = np.atleast_2d(
            np.asarray(runner.phr_spec.fractions_to_phr(mix_mat), dtype=float)
        )

    cols: Dict[str, np.ndarray] = {}
    dropped: List[Tuple[str, float]] = []
    for j, nm in enumerate(mix_names):
        vec = mix_mat[:, j]
        is_const, cval = _is_constant_series(vec)
        if drop_constants and is_const:
            dropped.append((nm, cval))
            continue
        cols[nm] = vec

    if d > 0:
        pb = sch.process_block()
        proc_mat = X[:, q:q + d].copy()
        if use_real_process and pb is not None:
            for i in range(len(proc_mat)):
                proc_mat[i] = pb.from_code(proc_mat[i])
        for j, nm in enumerate(proc_names):
            vec = proc_mat[:, j]
            is_const, cval = _is_constant_series(vec)
            if drop_constants and is_const:
                dropped.append((nm, cval))
                continue
            cols[nm] = vec

    if include_block:
        blocks = np.asarray(runner.point_blocks(), dtype=float)
        if len(blocks) == len(X) and len(set(blocks.tolist())) >= 2:
            cols["Блок"] = blocks

    return pd.DataFrame(cols), scale, tuple(dropped)


def _pairwise_corr(x: np.ndarray, y: np.ndarray, method: str) -> Tuple[float, float, int]:
    """Парная корреляция Пирсона или Спирмена с отбрасыванием NaN и констант."""
    mask = np.isfinite(x) & np.isfinite(y)
    n = int(mask.sum())
    if n < 3:
        return float("nan"), float("nan"), n
    xv = x[mask]
    yv = y[mask]
    if float(np.std(xv)) <= 1e-15 or float(np.std(yv)) <= 1e-15:
        return float("nan"), float("nan"), n
    if method == "pearson":
        res = stats.pearsonr(xv, yv)
        return float(res.statistic), float(res.pvalue), n
    res = stats.spearmanr(xv, yv)
    return float(res.statistic), float(res.pvalue), n


def _benjamini_hochberg(pvalues: np.ndarray) -> np.ndarray:
    """FDR-поправка Беньямини–Хохберга (q-values); NaN остаются NaN."""
    p = np.asarray(pvalues, dtype=float)
    q = np.full_like(p, np.nan, dtype=float)
    valid = np.flatnonzero(np.isfinite(p))
    m = len(valid)
    if m == 0:
        return q
    pv = p[valid]
    order = np.argsort(pv)
    ranked = pv[order]
    adj = np.empty(m, dtype=float)
    running = 1.0
    for k in range(m - 1, -1, -1):
        val = ranked[k] * m / float(k + 1)
        running = min(running, val)
        adj[k] = min(1.0, max(0.0, running))
    inv = np.empty(m, dtype=float)
    inv[order] = adj
    q[valid] = inv
    return q


def _extract_factor_table(
    runner,
    *,
    include_block: bool = True,
    use_real_process: bool = True,
    mixture_scale: str = "auto",
    drop_constants: bool = True,
) -> pd.DataFrame:
    """Извлечь DataFrame факторов активной базы: mixture + process [+ Блок]."""
    df_f, _, _ = extract_factor_table(
        runner,
        include_block=include_block,
        use_real_process=use_real_process,
        mixture_scale=mixture_scale,
        drop_constants=drop_constants,
    )
    return df_f


def _extract_response_table(
    runner,
    responses: Optional[Sequence[str]] = None,
    *,
    respect_excluded: bool = True,
) -> pd.DataFrame:
    """Извлечь DataFrame откликов активной базы (MISSING и мягко исключённые → NaN)."""
    Y = getattr(runner, "Y", None)
    if Y is None or len(Y) == 0:
        raise ValueError("Общая база пуста — сначала зафиксируйте измерения.")
    Y = np.atleast_2d(np.asarray(Y, dtype=float))
    all_props = list(runner.property_names)
    chosen = list(all_props) if responses is None else [str(r) for r in responses]
    for r in chosen:
        if r not in runner.prop_index:
            raise KeyError(f"Отклик «{r}» не найден в проекте ({all_props}).")

    pts = None
    if respect_excluded and hasattr(runner, "_migrated_points") and hasattr(runner, "_not_excluded_mask"):
        try:
            pts = runner._migrated_points()
            if len(pts) != len(Y):
                pts = None
        except Exception:  # noqa: BLE001
            pts = None

    cols: Dict[str, np.ndarray] = {}
    for r in chosen:
        arr = Y[:, runner.prop_index[r]].copy()
        if pts is not None:
            keep = np.asarray(runner._not_excluded_mask(pts, r), dtype=bool)
            if len(keep) == len(arr):
                arr[~keep] = np.nan
        cols[r] = arr
    return pd.DataFrame(cols)


def correlation_matrix_factors_responses(
    runner,
    *,
    method: str = "pearson",
    include_block: bool = True,
    responses: Optional[Sequence[str]] = None,
    drop_empty_responses: bool = True,
    respect_excluded: bool = True,
    mixture_scale: str = "auto",
    drop_constants: bool = True,
) -> CorrelationMatrixResult:
    """Матрица корреляций (факторы × отклики) + p-values + парные n."""
    if method not in VALID_METHODS:
        raise ValueError(f"method должен быть из {VALID_METHODS}, дано {method!r}.")
    df_f, scale, dropped = extract_factor_table(
        runner,
        include_block=include_block,
        mixture_scale=mixture_scale,
        drop_constants=drop_constants,
    )
    df_r = _extract_response_table(
        runner, responses=responses, respect_excluded=respect_excluded)
    if drop_empty_responses:
        keep_cols = [c for c in df_r.columns if int(np.isfinite(df_r[c]).sum()) >= 3]
        df_r = df_r[keep_cols]

    f_names = list(df_f.columns)
    r_names = list(df_r.columns)
    mat_r = np.full((len(f_names), len(r_names)), np.nan, dtype=float)
    mat_p = np.full((len(f_names), len(r_names)), np.nan, dtype=float)
    mat_n = np.zeros((len(f_names), len(r_names)), dtype=int)

    for i, fn in enumerate(f_names):
        xv = df_f[fn].to_numpy(dtype=float)
        for j, rn in enumerate(r_names):
            yv = df_r[rn].to_numpy(dtype=float)
            rv, pv, nv = _pairwise_corr(xv, yv, method)
            mat_r[i, j] = rv
            mat_p[i, j] = pv
            mat_n[i, j] = nv

    return CorrelationMatrixResult(
        corr=pd.DataFrame(mat_r, index=f_names, columns=r_names),
        pvalues=pd.DataFrame(mat_p, index=f_names, columns=r_names),
        counts=pd.DataFrame(mat_n, index=f_names, columns=r_names),
        method=method,
        mixture_scale=scale,
        dropped_constants=dropped,
    )


def correlation_matrix_responses(
    runner,
    *,
    method: str = "pearson",
    responses: Optional[Sequence[str]] = None,
    drop_empty_responses: bool = True,
    respect_excluded: bool = True,
) -> CorrelationMatrixResult:
    """Симметричная матрица корреляций (отклики × отклики) + p-values + парные n."""
    if method not in VALID_METHODS:
        raise ValueError(f"method должен быть из {VALID_METHODS}, дано {method!r}.")
    df_r = _extract_response_table(
        runner, responses=responses, respect_excluded=respect_excluded)
    if drop_empty_responses:
        keep_cols = [c for c in df_r.columns if int(np.isfinite(df_r[c]).sum()) >= 3]
        df_r = df_r[keep_cols]

    r_names = list(df_r.columns)
    m = len(r_names)
    mat_r = np.full((m, m), np.nan, dtype=float)
    mat_p = np.full((m, m), np.nan, dtype=float)
    mat_n = np.zeros((m, m), dtype=int)

    for i in range(m):
        xi = df_r[r_names[i]].to_numpy(dtype=float)
        for j in range(i, m):
            xj = df_r[r_names[j]].to_numpy(dtype=float)
            if i == j:
                n_ok = int(np.isfinite(xi).sum())
                mat_n[i, i] = n_ok
                if n_ok >= 3 and float(np.nanstd(xi)) > 1e-15:
                    mat_r[i, i] = 1.0
                    mat_p[i, i] = 0.0
            else:
                rv, pv, nv = _pairwise_corr(xi, xj, method)
                mat_r[i, j] = mat_r[j, i] = rv
                mat_p[i, j] = mat_p[j, i] = pv
                mat_n[i, j] = mat_n[j, i] = nv

    return CorrelationMatrixResult(
        corr=pd.DataFrame(mat_r, index=r_names, columns=r_names),
        pvalues=pd.DataFrame(mat_p, index=r_names, columns=r_names),
        counts=pd.DataFrame(mat_n, index=r_names, columns=r_names),
        method=method,
    )


def top_factors_by_first_order(
    runner,
    response: str,
    *,
    k: int = 8,
    method: str = "pearson",
    include_block: bool = True,
    mixture_scale: str = "auto",
    drop_constants: bool = True,
) -> List[str]:
    """Пресет: выбрать топ-K факторов с наибольшим |r| 1-го порядка к отклику."""
    res = correlation_matrix_factors_responses(
        runner, method=method, include_block=include_block,
        responses=[response], drop_empty_responses=False,
        mixture_scale=mixture_scale, drop_constants=drop_constants)
    col = res.corr[response].abs().dropna().sort_values(ascending=False)
    return list(col.index[: max(1, int(k))])


def _format_term_name(combo: Tuple[str, ...]) -> str:
    """Форматировать мультимножество факторов в имя терма (например ``T^2 * A``)."""
    counts: Dict[str, int] = {}
    order: List[str] = []
    for name in combo:
        if name not in counts:
            order.append(name)
            counts[name] = 0
        counts[name] += 1
    parts = [f"{nm}^{counts[nm]}" if counts[nm] > 1 else nm for nm in order]
    return " * ".join(parts)


def _generate_term_combos(
    factors: Sequence[str],
    proc_set: set,
    max_degree: int,
    *,
    min_degree: int = 1,
    max_terms: int = MAX_INTERACTION_TERMS,
) -> List[Tuple[str, ...]]:
    """Сгенерировать мультимножества факторов степеней ``min_degree..max_degree``.

    Для process-осей допускаются чистые и смешанные степени; для mixture-долей
    и блока — только кросс-произведения без повторений.
    """
    deg_min = int(min_degree)
    deg_max = int(max_degree)
    if deg_max < 1 or deg_max > 4:
        raise ValueError(f"max_degree должен быть в диапазоне 1..4, дано {max_degree}.")
    if deg_min < 1 or deg_min > deg_max:
        raise ValueError(
            f"min_degree должен быть в диапазоне 1..{deg_max}, дано {min_degree}.")

    term_combos: List[Tuple[str, ...]] = []
    seen_combos = set()
    for d in range(deg_min, deg_max + 1):
        for combo in combinations_with_replacement(factors, d):
            counts: Dict[str, int] = {}
            bad = False
            for nm in combo:
                counts[nm] = counts.get(nm, 0) + 1
                if counts[nm] > 1 and nm not in proc_set:
                    bad = True
                    break
            if bad or combo in seen_combos:
                continue
            seen_combos.add(combo)
            term_combos.append(combo)
            if len(term_combos) > int(max_terms):
                raise ValueError(
                    f"Слишком много термов (> {max_terms}) для {len(factors)} "
                    f"факторов и степени {deg_max}. Уменьшите число "
                    f"факторов (например до 8–10) или max_degree.")
    return term_combos


def higher_order_correlations(
    runner,
    response: str,
    factors: Optional[Sequence[str]] = None,
    *,
    max_degree: int = 4,
    method: str = "pearson",
    center: bool = True,
    top_k: int = 50,
    include_block: bool = True,
    max_terms: int = MAX_INTERACTION_TERMS,
    respect_excluded: bool = True,
    mixture_scale: str = "auto",
    drop_constants: bool = True,
) -> pd.DataFrame:
    """Корреляции термов факторов степени 1..``max_degree`` с откликом ``response``.

    Для process-осей допускаются чистые и смешанные степени (``T^2``, ``T^3``,
    ``T^4``, ``T^2 * A``); для mixture-компонентов и блока — кросс-произведения без
    повторений. Возвращает DataFrame (``term, degree, r, abs_r, p_value, q_value, n``).
    """
    if method not in VALID_METHODS:
        raise ValueError(f"method должен быть из {VALID_METHODS}, дано {method!r}.")
    deg_max = int(max_degree)
    if deg_max < 1 or deg_max > 4:
        raise ValueError(f"max_degree должен быть в диапазоне 1..4, дано {max_degree}.")

    df_f, _, _ = extract_factor_table(
        runner,
        include_block=include_block,
        mixture_scale=mixture_scale,
        drop_constants=drop_constants,
    )
    df_r = _extract_response_table(
        runner, responses=[response], respect_excluded=respect_excluded)
    y_all = df_r[response].to_numpy(dtype=float)
    valid = np.isfinite(y_all)
    n_obs = int(valid.sum())
    if n_obs < 4:
        raise ValueError(
            f"Для отклика «{response}» измерено {n_obs} точек (нужно ≥ 4).")

    if factors is None:
        sel = top_factors_by_first_order(
            runner, response, k=min(8, len(df_f.columns)),
            method=method, include_block=include_block,
            mixture_scale=mixture_scale, drop_constants=drop_constants)
    else:
        sel = [str(f) for f in factors]
    if not sel:
        raise ValueError("Не выбран ни один фактор для анализа взаимодействий.")
    missing_f = [f for f in sel if f not in df_f.columns]
    if missing_f:
        raise KeyError(
            f"Факторы не найдены в базе: {missing_f} (доступны: {list(df_f.columns)}).")

    proc_set = set(runner.current_schema.process_names)
    term_combos = _generate_term_combos(
        sel, proc_set, deg_max, min_degree=1, max_terms=max_terms)

    y = y_all[valid]
    vecs: Dict[str, np.ndarray] = {}
    for nm in sel:
        v = df_f[nm].to_numpy(dtype=float)[valid]
        if center:
            sd = float(np.std(v))
            v = (v - float(np.mean(v))) / sd if sd > 1e-15 else np.zeros_like(v)
        vecs[nm] = v

    rows: List[Dict[str, object]] = []
    for combo in term_combos:
        z = np.ones(n_obs, dtype=float)
        for nm in combo:
            z = z * vecs[nm]
        rv, pv, nv = _pairwise_corr(z, y, method)
        if not np.isfinite(rv):
            continue
        rows.append({
            "term": _format_term_name(combo),
            "degree": len(combo),
            "r": rv,
            "abs_r": abs(rv),
            "p_value": pv,
            "n": nv,
        })

    if not rows:
        return pd.DataFrame(
            columns=["term", "degree", "r", "abs_r", "p_value", "q_value", "n"])
    df_out = pd.DataFrame(rows)
    df_out["q_value"] = _benjamini_hochberg(df_out["p_value"].to_numpy(dtype=float))
    df_out = df_out.sort_values(
        by=["abs_r", "degree", "term"], ascending=[False, True, True]
    ).reset_index(drop=True)
    if top_k is not None and int(top_k) > 0:
        df_out = df_out.head(int(top_k)).reset_index(drop=True)
    return df_out[["term", "degree", "r", "abs_r", "p_value", "q_value", "n"]]


def correlation_matrix_higher_order(
    runner,
    factors: Optional[Sequence[str]] = None,
    *,
    max_degree: int = 4,
    min_degree: int = 1,
    method: str = "pearson",
    center: bool = True,
    responses: Optional[Sequence[str]] = None,
    drop_empty_responses: bool = True,
    include_block: bool = True,
    top_terms: int = 40,
    max_terms: int = MAX_INTERACTION_TERMS,
    respect_excluded: bool = True,
    mixture_scale: str = "auto",
    drop_constants: bool = True,
) -> CorrelationMatrixResult:
    """Матрица корреляций (термы 1..4 порядка × отклики) + p-values + парные n.

    Строки — полиномиальные и кросс-термы выбранных факторов до степени
    ``max_degree`` (до 4 факторов в произведении), отсортированные по
    максимальному ``|r|`` среди показанных откликов (верхние ``top_terms``).
    Если ``factors`` не заданы — берутся топ-6 факторов по среднему ``|r|``
    1-го порядка по всем откликам.
    """
    if method not in VALID_METHODS:
        raise ValueError(f"method должен быть из {VALID_METHODS}, дано {method!r}.")

    df_f, scale, dropped = extract_factor_table(
        runner,
        include_block=include_block,
        mixture_scale=mixture_scale,
        drop_constants=drop_constants,
    )
    df_r = _extract_response_table(
        runner, responses=responses, respect_excluded=respect_excluded)
    if drop_empty_responses:
        keep_cols = [c for c in df_r.columns if int(np.isfinite(df_r[c]).sum()) >= 4]
        df_r = df_r[keep_cols]

    r_names = list(df_r.columns)
    if not r_names:
        empty = pd.DataFrame()
        return CorrelationMatrixResult(
            corr=empty, pvalues=empty.copy(), counts=empty.copy(),
            method=method, mixture_scale=scale, dropped_constants=dropped)

    if factors is None:
        base_fr = correlation_matrix_factors_responses(
            runner, method=method, include_block=include_block,
            responses=r_names, drop_empty_responses=False,
            respect_excluded=respect_excluded,
            mixture_scale=scale, drop_constants=drop_constants)
        score = (base_fr.corr.abs().mean(axis=1, skipna=True)
                 .dropna().sort_values(ascending=False))
        sel = list(score.index[:min(6, len(score))])
    else:
        sel = [str(f) for f in factors]
    if not sel:
        raise ValueError("Не выбран ни один фактор для матрицы взаимодействий.")
    missing_f = [f for f in sel if f not in df_f.columns]
    if missing_f:
        raise KeyError(
            f"Факторы не найдены в базе: {missing_f} (доступны: {list(df_f.columns)}).")

    proc_set = set(runner.current_schema.process_names)
    term_combos = _generate_term_combos(
        sel, proc_set, max_degree, min_degree=min_degree, max_terms=max_terms)

    n_all = len(df_f)
    raw_vecs: Dict[str, np.ndarray] = {}
    for nm in sel:
        v = df_f[nm].to_numpy(dtype=float)
        if center:
            sd = float(np.nanstd(v))
            v = (v - float(np.nanmean(v))) / sd if sd > 1e-15 else np.zeros_like(v)
        raw_vecs[nm] = v

    term_names: List[str] = []
    term_vecs: List[np.ndarray] = []
    for combo in term_combos:
        z = np.ones(n_all, dtype=float)
        for nm in combo:
            z = z * raw_vecs[nm]
        if float(np.nanstd(z)) <= 1e-15:
            continue
        term_names.append(_format_term_name(combo))
        term_vecs.append(z)

    if not term_names:
        empty = pd.DataFrame(columns=r_names)
        return CorrelationMatrixResult(
            corr=empty, pvalues=empty.copy(), counts=empty.copy(),
            method=method, mixture_scale=scale, dropped_constants=dropped)

    n_t = len(term_names)
    n_r = len(r_names)
    mat_r = np.full((n_t, n_r), np.nan, dtype=float)
    mat_p = np.full((n_t, n_r), np.nan, dtype=float)
    mat_n = np.zeros((n_t, n_r), dtype=int)

    y_cols = [df_r[rn].to_numpy(dtype=float) for rn in r_names]
    for i, zv in enumerate(term_vecs):
        for j, yv in enumerate(y_cols):
            rv, pv, nv = _pairwise_corr(zv, yv, method)
            mat_r[i, j] = rv
            mat_p[i, j] = pv
            mat_n[i, j] = nv

    with np.errstate(all="ignore"):
        max_abs = np.nanmax(np.abs(mat_r), axis=1)
    keep_idx = [i for i in range(n_t) if np.isfinite(max_abs[i])]
    keep_idx.sort(key=lambda i: (-float(max_abs[i]), term_names[i]))
    if top_terms is not None and int(top_terms) > 0:
        keep_idx = keep_idx[:int(top_terms)]

    sel_names = [term_names[i] for i in keep_idx]
    return CorrelationMatrixResult(
        corr=pd.DataFrame(mat_r[keep_idx], index=sel_names, columns=r_names),
        pvalues=pd.DataFrame(mat_p[keep_idx], index=sel_names, columns=r_names),
        counts=pd.DataFrame(mat_n[keep_idx], index=sel_names, columns=r_names),
        method=method,
        mixture_scale=scale,
        dropped_constants=dropped,
    )


def make_correlation_heatmap(
    res: CorrelationMatrixResult,
    *,
    title: str = "Матрица корреляций",
    alpha_mark: float = 0.05,
):
    """Построить интерактивную тепловую карту Plotly (r с аннотацией значимости)."""
    import plotly.graph_objects as go

    z = res.corr.to_numpy(dtype=float)
    p = res.pvalues.to_numpy(dtype=float)
    n = res.counts.to_numpy(dtype=int)
    rows = list(res.corr.index)
    cols = list(res.corr.columns)

    text_mat: List[List[str]] = []
    hover_mat: List[List[str]] = []
    for i, rname in enumerate(rows):
        t_row: List[str] = []
        h_row: List[str] = []
        for j, cname in enumerate(cols):
            rv, pv, nv = z[i, j], p[i, j], n[i, j]
            if np.isfinite(rv):
                star = "*" if (np.isfinite(pv) and pv < alpha_mark) else ""
                t_row.append(f"{rv:.2f}{star}")
                h_row.append(
                    f"{rname} × {cname}<br>"
                    f"r ({res.method}) = {rv:+.3f}<br>"
                    f"p = {pv:.3g}<br>n = {nv}"
                )
            else:
                t_row.append("")
                h_row.append(f"{rname} × {cname}<br>нет данных (n={nv})")
        text_mat.append(t_row)
        hover_mat.append(h_row)

    fig = go.Figure(data=go.Heatmap(
        z=z,
        x=cols,
        y=rows,
        zmin=-1.0,
        zmax=1.0,
        colorscale="RdBu_r",
        text=text_mat,
        texttemplate="%{text}",
        textfont={"size": 10},
        hovertext=hover_mat,
        hoverinfo="text",
        colorbar={"title": f"r ({res.method})"},
    ))
    h_px = max(360, min(950, 26 * len(rows) + 150))
    fig.update_layout(
        title=title,
        height=h_px,
        margin={"l": 120, "r": 30, "t": 50, "b": 110},
        xaxis={"tickangle": -40},
        yaxis={"autorange": "reversed"},
    )
    return fig


def make_interactions_bar_chart(
    df: pd.DataFrame,
    *,
    response: str,
    method: str = "pearson",
    top_n: int = 25,
):
    """Построить горизонтальный bar-chart топ-термов взаимодействий (Plotly)."""
    import plotly.graph_objects as go

    sub = df.head(int(top_n)).iloc[::-1]
    colors = ["#c0392b" if v >= 0 else "#2980b9" for v in sub["r"]]
    hover = [
        f"{row.term} (степень {int(row.degree)})<br>"
        f"r ({method}) = {row.r:+.3f}<br>"
        f"p = {row.p_value:.3g}, q(FDR) = {row.q_value:.3g}<br>n = {int(row.n)}"
        for row in sub.itertuples(index=False)
    ]
    fig = go.Figure(data=go.Bar(
        x=sub["r"],
        y=sub["term"],
        orientation="h",
        marker_color=colors,
        hovertext=hover,
        hoverinfo="text",
    ))
    fig.update_layout(
        title=f"Топ-{len(sub)} термов (1..4 порядок) для «{response}» ({method})",
        xaxis={"title": f"r ({method})", "range": [-1.0, 1.0]},
        height=max(340, 24 * len(sub) + 110),
        margin={"l": 180, "r": 30, "t": 50, "b": 50},
    )
    return fig

