"""apps/excel_import.py — iter105: чистый импортёр откликов из Excel (.xlsx).

Читает рабочую книгу лаборатории (лист «Отклики» в формате по партиям или
плоскую таблицу), безопасно вычисляет простые арифметические формулы, если
кэшированные значения в файле отсутствуют (``openpyxl(..., data_only=True)``
возвращает ``None``), применяет per-column политики обработки пропусков и
строковых маркеров и собирает готовые ``(Y, covariates, missing_reasons)``
для передачи в ``CampaignController.commit_seed(...)``.

Модуль ЧИСТЫЙ (без Streamlit): тестируется напрямую, используется из UI
(``campaign_ui.render_seed_entry``) и из пакетных скриптов.
"""
from __future__ import annotations

import ast
import io
import operator
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import openpyxl


DEFAULT_RESPONSE_SHEET = "Отклики"
DEFAULT_EXP_COL = "№ опыта"
DEFAULT_MISSING_REASON = "не измерено (импорт из Excel)"

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_LAB_SUFFIX_RE = re.compile(r"\s*\(lab\)\s*$", re.IGNORECASE)
_COV_SUFFIX_RE = re.compile(r"\s*\(ковариата\)\s*$", re.IGNORECASE)
_MULTI_SPACE_RE = re.compile(r"\s+")

_META_COLS = frozenset({
    "№ опыта", "блок", "партия", "не измерено — причина",
})


@dataclass
class ColumnPolicy:
    """Политика обработки пропусков / строковых маркеров для одного отклика."""

    missing_markers: Tuple[str, ...] = ("n", "н/и", "na", "n/a", "-")
    missing_reason: str = DEFAULT_MISSING_REASON
    fill_value: Optional[float] = None
    empty_is_missing: bool = True


@dataclass
class ColumnSummary:
    """Статистика разбора одной колонки."""

    source_header: str
    target_name: str
    kind: str  # "response" | "covariate" | "ignored"
    n_numeric: int = 0
    n_formula: int = 0
    n_missing: int = 0
    n_filled: int = 0
    n_markers: int = 0
    unparsed_values: List[str] = field(default_factory=list)


@dataclass
class ExcelImportResult:
    """Результат разбора листа Excel под конкретный план опытов."""

    sheet_name: str
    exp_numbers: List[int]
    response_names: List[str]
    covariate_names: List[str]
    Y: np.ndarray
    covariates: Optional[List[Dict[str, float]]]
    missing_reasons: List[Dict[str, str]]
    matched_responses: Dict[str, str]
    matched_covariates: Dict[str, str]
    unmatched_headers: List[str]
    missing_in_excel: List[str]
    column_summaries: List[ColumnSummary]
    warnings: List[str]
    block_values: Optional[List[Optional[int]]] = None


def eval_excel_formula(expr: str) -> float:
    """Безопасно вычислить простую арифметическую формулу вида ``=53.7/80.5``.

    Разрешены только числовые константы, скобки, унарные ``+/-`` и бинарные
    ``+ - * / **``. Никаких имён, вызовов функций, ссылок на ячейки или ``eval``.
    """
    s = str(expr or "").strip()
    if not s.startswith("="):
        raise ValueError(f"Не формула: {expr!r}")
    body = s[1:].strip()
    if not body:
        raise ValueError("Пустая формула.")
    try:
        tree = ast.parse(body, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Синтаксическая ошибка в формуле {expr!r}: {exc}") from exc

    def _walk(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
                and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return float(_UNARY_OPS[type(node.op)](_walk(node.operand)))
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = _walk(node.left)
            right = _walk(node.right)
            if isinstance(node.op, ast.Div) and right == 0.0:
                raise ValueError(f"Деление на ноль в формуле {expr!r}.")
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError(f"Слишком большая степень в формуле {expr!r}.")
            return float(_BIN_OPS[type(node.op)](left, right))
        raise ValueError(
            f"Неподдерживаемая конструкция в формуле {expr!r}: "
            f"{type(node).__name__} (разрешена только простая арифметика чисел).")

    val = _walk(tree)
    if not np.isfinite(val):
        raise ValueError(f"Неконечный результат формулы {expr!r}: {val}.")
    return val


def normalize_column_header(raw_header: Any,
                            rename_map: Optional[Mapping[str, str]] = None
                            ) -> Tuple[str, str]:
    """Нормализовать заголовок колонки Excel → ``(clean_name, kind_hint)``.

    ``kind_hint`` ∈ ``{"lab", "covariate", "plain"}``:
      * ``"lab"`` — исходный заголовок оканчивался на ``(lab)``;
      * ``"covariate"`` — оканчивался на ``(ковариата)``;
      * ``"plain"`` — без служебного суффикса.
    """
    raw = "" if raw_header is None else str(raw_header)
    collapsed = _MULTI_SPACE_RE.sub(" ", raw.strip())
    rmap = dict(rename_map or {})
    if raw in rmap:
        return str(rmap[raw]).strip(), "plain"
    if collapsed in rmap:
        return str(rmap[collapsed]).strip(), "plain"

    kind = "plain"
    name = collapsed
    if _LAB_SUFFIX_RE.search(name):
        name = _LAB_SUFFIX_RE.sub("", name).strip()
        kind = "lab"
    elif _COV_SUFFIX_RE.search(name):
        name = _COV_SUFFIX_RE.sub("", name).strip()
        kind = "covariate"

    if name in rmap:
        return str(rmap[name]).strip(), kind
    return name, kind


def _is_int_exp_id(val: Any) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    if isinstance(val, int):
        return val > 0
    if isinstance(val, float):
        return np.isfinite(val) and val > 0 and float(val).is_integer()
    return False


def _is_empty_cell(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and np.isnan(val):
        return True
    if isinstance(val, str) and not val.strip():
        return True
    return False


def _parse_numeric_cell(raw_val: Any, cached_val: Any) -> Tuple[Optional[float], str]:
    """Разобрать ячейку (raw из data_only=False, cached из data_only=True)."""
    if isinstance(raw_val, str) and raw_val.strip().startswith("="):
        if (isinstance(cached_val, (int, float))
                and not isinstance(cached_val, bool)
                and np.isfinite(float(cached_val))):
            return float(cached_val), "formula"
        return eval_excel_formula(raw_val), "formula"

    if _is_empty_cell(raw_val):
        return None, "empty"

    if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
        fv = float(raw_val)
        return (fv, "number") if np.isfinite(fv) else (None, "empty")

    s = str(raw_val).strip()
    if not s:
        return None, "empty"
    try:
        fv = float(s.replace(",", "."))
        if np.isfinite(fv):
            return fv, "number"
    except ValueError:
        pass
    return None, "marker"


def _load_workbook_pair(source: Union[str, Path, bytes, BinaryIO]
                        ) -> Tuple[openpyxl.Workbook, openpyxl.Workbook]:
    if isinstance(source, (str, Path)):
        raw_bytes = Path(source).read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
    else:
        pos = source.tell() if hasattr(source, "tell") else None
        raw_bytes = source.read()
        if pos is not None and hasattr(source, "seek"):
            source.seek(pos)
    wb_raw = openpyxl.load_workbook(io.BytesIO(raw_bytes), data_only=False)
    wb_val = openpyxl.load_workbook(io.BytesIO(raw_bytes), data_only=True)
    return wb_raw, wb_val


def list_excel_sheets(source: Union[str, Path, bytes, BinaryIO]) -> List[str]:
    """Вернуть список имён листов книги ``.xlsx``."""
    wb_raw, wb_val = _load_workbook_pair(source)
    try:
        return list(wb_raw.sheetnames)
    finally:
        wb_raw.close()
        wb_val.close()


def _extract_sheet_rows(
    source: Union[str, Path, bytes, BinaryIO],
    sheet_name: Optional[str],
) -> Tuple[str, List[Tuple[Any, ...]], List[Tuple[Any, ...]]]:
    wb_raw, wb_val = _load_workbook_pair(source)
    try:
        if sheet_name is None:
            chosen = (DEFAULT_RESPONSE_SHEET
                      if DEFAULT_RESPONSE_SHEET in wb_raw.sheetnames
                      else wb_raw.sheetnames[0])
        else:
            if sheet_name not in wb_raw.sheetnames:
                raise KeyError(
                    f"Лист «{sheet_name}» не найден в книге "
                    f"(есть: {wb_raw.sheetnames}).")
            chosen = sheet_name
        raw_rows = list(wb_raw[chosen].iter_rows(values_only=True))
        val_rows = list(wb_val[chosen].iter_rows(values_only=True))
        return chosen, raw_rows, val_rows
    finally:
        wb_raw.close()
        wb_val.close()


def _parse_data_rows(
    chosen: str,
    raw_rows: List[Tuple[Any, ...]],
    val_rows: List[Tuple[Any, ...]],
) -> Tuple[List[Any], List[int], Optional[int], Dict[int, Tuple[Tuple[Any, ...], Tuple[Any, ...]]]]:
    if not raw_rows:
        raise ValueError(f"Лист «{chosen}» пуст.")
    header_idx = 0
    for r_i, row in enumerate(raw_rows):
        if any(str(c or "").strip().lower() == DEFAULT_EXP_COL.lower()
               for c in row):
            header_idx = r_i
            break
    headers_raw = list(raw_rows[header_idx])
    ncols = len(headers_raw)
    exp_col_indices = [
        c for c, h in enumerate(headers_raw)
        if str(h or "").strip().lower() == DEFAULT_EXP_COL.lower()
    ]
    if not exp_col_indices:
        raise ValueError(
            f"На листе «{chosen}» не найден столбец «{DEFAULT_EXP_COL}».")
    primary_exp = exp_col_indices[0]
    block_col = next(
        (c for c, h in enumerate(headers_raw)
         if str(h or "").strip().lower() == "блок"),
        None,
    )
    data_by_exp: Dict[int, Tuple[Tuple[Any, ...], Tuple[Any, ...]]] = {}
    for r_i in range(header_idx + 1, len(raw_rows)):
        r_raw = raw_rows[r_i]
        r_val = val_rows[r_i] if r_i < len(val_rows) else tuple([None] * ncols)
        if not r_raw or primary_exp >= len(r_raw):
            continue
        eid_raw = r_raw[primary_exp]
        if not _is_int_exp_id(eid_raw):
            continue
        eid = int(eid_raw)
        for dup_c in exp_col_indices[1:]:
            if dup_c < len(r_raw) and not _is_empty_cell(r_raw[dup_c]):
                if not _is_int_exp_id(r_raw[dup_c]) or int(r_raw[dup_c]) != eid:
                    raise ValueError(
                        f"Строка {r_i + 1}: расхождение номеров опыта между "
                        f"столбцами №{primary_exp + 1} ({eid}) и "
                        f"№{dup_c + 1} ({r_raw[dup_c]!r}).")
        if eid in data_by_exp:
            raise ValueError(f"Дублируется номер опыта #{eid} (строка {r_i + 1}).")
        data_by_exp[eid] = (r_raw, r_val)
    if not data_by_exp:
        raise ValueError(
            f"На листе «{chosen}» не найдено ни одной строки с целым «{DEFAULT_EXP_COL}».")
    return headers_raw, exp_col_indices, block_col, data_by_exp


def _map_columns(
    headers_raw: List[Any],
    exp_col_indices: List[int],
    props: List[str],
    covs: List[str],
    rename_map: Optional[Mapping[str, str]],
    warnings_list: List[str],
) -> Tuple[Dict[str, Tuple[int, str]], Dict[str, Tuple[int, str]], List[str], List[ColumnSummary]]:
    prop_lookup = {p.lower(): p for p in props}
    cov_lookup = {c.lower(): c for c in covs}
    resp_col_map: Dict[str, Tuple[int, str]] = {}
    cov_col_map: Dict[str, Tuple[int, str]] = {}
    unmatched_headers: List[str] = []
    ignored_summaries: List[ColumnSummary] = []

    for c_idx, h_raw in enumerate(headers_raw):
        if h_raw is None or not str(h_raw).strip():
            continue
        raw_str = str(h_raw)
        clean, kind_hint = normalize_column_header(raw_str, rename_map=rename_map)
        if clean.lower() in _META_COLS or c_idx in exp_col_indices:
            continue
        target_resp = prop_lookup.get(clean.lower())
        target_cov = cov_lookup.get(clean.lower())

        if kind_hint == "covariate" and target_cov is not None:
            if target_cov in cov_col_map:
                warnings_list.append(
                    f"Ковариата «{target_cov}» встречена дважды; использована первая.")
            else:
                cov_col_map[target_cov] = (c_idx, raw_str)
            continue
        if target_resp is not None:
            if target_resp in resp_col_map:
                warnings_list.append(
                    f"Отклик «{target_resp}» встречен дважды; использована первая.")
            else:
                resp_col_map[target_resp] = (c_idx, raw_str)
            continue
        if target_cov is not None:
            if target_cov not in cov_col_map:
                cov_col_map[target_cov] = (c_idx, raw_str)
            continue
        unmatched_headers.append(raw_str)
        ignored_summaries.append(ColumnSummary(
            source_header=raw_str, target_name=clean, kind="ignored"))
    return resp_col_map, cov_col_map, unmatched_headers, ignored_summaries


def _fill_responses_matrix(
    props: List[str],
    exp_order: List[int],
    data_by_exp: Dict[int, Tuple[Tuple[Any, ...], Tuple[Any, ...]]],
    resp_col_map: Dict[str, Tuple[int, str]],
    pol_map: Dict[str, ColumnPolicy],
    pol_default: ColumnPolicy,
    warnings_list: List[str],
) -> Tuple[np.ndarray, List[Dict[str, str]], List[str], List[ColumnSummary]]:
    n, P = len(exp_order), len(props)
    Y = np.full((n, P), np.nan, dtype=float)
    missing_reasons: List[Dict[str, str]] = [{} for _ in range(n)]
    missing_in_excel: List[str] = []
    summaries: List[ColumnSummary] = []

    for j, prop in enumerate(props):
        pol = pol_map.get(prop, pol_default)
        markers_lc = {m.strip().lower() for m in pol.missing_markers}
        reason_txt = str(pol.missing_reason or DEFAULT_MISSING_REASON).strip()
        if prop not in resp_col_map:
            missing_in_excel.append(prop)
            for i in range(n):
                if pol.fill_value is not None:
                    Y[i, j] = float(pol.fill_value)
                else:
                    missing_reasons[i][prop] = reason_txt
            summaries.append(ColumnSummary(
                source_header="(нет в файле)", target_name=prop, kind="response",
                n_missing=(0 if pol.fill_value is not None else n),
                n_filled=(n if pol.fill_value is not None else 0)))
            continue

        c_idx, raw_hdr = resp_col_map[prop]
        cs = ColumnSummary(source_header=raw_hdr, target_name=prop, kind="response")
        for i, eid in enumerate(exp_order):
            r_raw, r_val = data_by_exp[eid]
            c_raw = r_raw[c_idx] if c_idx < len(r_raw) else None
            c_val = r_val[c_idx] if c_idx < len(r_val) else None
            val, kind = _parse_numeric_cell(c_raw, c_val)
            if kind == "number":
                Y[i, j] = float(val)
                cs.n_numeric += 1
            elif kind == "formula":
                Y[i, j] = float(val)
                cs.n_formula += 1
            elif kind == "empty":
                if pol.fill_value is not None:
                    Y[i, j] = float(pol.fill_value)
                    cs.n_filled += 1
                else:
                    cs.n_missing += 1
                    missing_reasons[i][prop] = reason_txt
            elif kind == "marker":
                txt = str(c_raw).strip()
                if txt.lower() in markers_lc:
                    cs.n_markers += 1
                    if pol.fill_value is not None:
                        Y[i, j] = float(pol.fill_value)
                        cs.n_filled += 1
                    else:
                        cs.n_missing += 1
                        missing_reasons[i][prop] = reason_txt
                else:
                    cs.unparsed_values.append(f"#{eid}: {txt!r}")
                    cs.n_missing += 1
                    missing_reasons[i][prop] = reason_txt
        if cs.unparsed_values:
            warnings_list.append(
                f"Отклик «{prop}»: нечисловые значения вне списка маркеров "
                f"({len(cs.unparsed_values)} шт., напр. {cs.unparsed_values[:3]}) "
                f"— переведены в MISSING.")
        summaries.append(cs)
    return Y, missing_reasons, missing_in_excel, summaries


def import_responses_from_excel(
    source: Union[str, Path, bytes, BinaryIO],
    response_names: Sequence[str],
    *,
    expected_exp_numbers: Optional[Sequence[int]] = None,
    covariate_names: Optional[Sequence[str]] = None,
    sheet_name: Optional[str] = None,
    rename_map: Optional[Mapping[str, str]] = None,
    policies: Optional[Mapping[str, ColumnPolicy]] = None,
    default_policy: Optional[ColumnPolicy] = None,
    strict_exp_numbers: bool = True,
) -> ExcelImportResult:
    """Разобрать лист откликов Excel в массивы ``(Y, covariates, missing_reasons)``.

    Строки переупорядочиваются по ``expected_exp_numbers`` (если задано) или
    по возрастанию ``№ опыта``. Формулы вычисляются через :func:`eval_excel_formula`,
    если кэш ``data_only=True`` пуст.
    """
    props = [str(p) for p in response_names]
    covs = [str(c) for c in (covariate_names or [])]
    pol_default = default_policy or ColumnPolicy()
    pol_map = dict(policies or {})

    chosen, raw_rows, val_rows = _extract_sheet_rows(source, sheet_name)
    headers_raw, exp_col_indices, block_col_idx, data_by_exp = _parse_data_rows(
        chosen, raw_rows, val_rows)

    warnings_list: List[str] = []
    found_ids = sorted(data_by_exp.keys())
    if expected_exp_numbers is not None:
        exp_order = [int(x) for x in expected_exp_numbers]
        exp_set, found_set = set(exp_order), set(found_ids)
        missing_ids = sorted(exp_set - found_set)
        extra_ids = sorted(found_set - exp_set)
        if missing_ids or extra_ids:
            parts = []
            if missing_ids:
                parts.append(f"отсутствуют опыты: {missing_ids}")
            if extra_ids:
                parts.append(f"лишние опыты в файле: {extra_ids}")
            msg = (f"Несовпадение номеров опытов на листе «{chosen}»: "
                   + "; ".join(parts) + ".")
            if strict_exp_numbers:
                raise ValueError(msg)
            warnings_list.append(msg)
            exp_order = [e for e in exp_order if e in found_set]
    else:
        exp_order = found_ids

    resp_col_map, cov_col_map, unmatched_headers, ignored_summaries = _map_columns(
        headers_raw, exp_col_indices, props, covs, rename_map, warnings_list)

    Y, missing_reasons, missing_in_excel, resp_summaries = _fill_responses_matrix(
        props, exp_order, data_by_exp, resp_col_map, pol_map, pol_default,
        warnings_list)

    cov_rows: Optional[List[Dict[str, float]]] = None
    cov_summaries: List[ColumnSummary] = []
    if covs:
        cov_rows = [{} for _ in range(len(exp_order))]
        for cname in covs:
            if cname not in cov_col_map:
                cov_summaries.append(ColumnSummary(
                    source_header="(нет в файле)", target_name=cname,
                    kind="covariate", n_missing=len(exp_order)))
                continue
            c_idx, raw_hdr = cov_col_map[cname]
            cs = ColumnSummary(source_header=raw_hdr, target_name=cname,
                               kind="covariate")
            for i, eid in enumerate(exp_order):
                r_raw, r_val = data_by_exp[eid]
                c_raw = r_raw[c_idx] if c_idx < len(r_raw) else None
                c_val = r_val[c_idx] if c_idx < len(r_val) else None
                val, kind = _parse_numeric_cell(c_raw, c_val)
                if kind in ("number", "formula"):
                    cov_rows[i][cname] = float(val)
                    if kind == "number":
                        cs.n_numeric += 1
                    else:
                        cs.n_formula += 1
                else:
                    cs.n_missing += 1
            cov_summaries.append(cs)

    block_values: Optional[List[Optional[int]]] = None
    if block_col_idx is not None:
        block_values = []
        for eid in exp_order:
            r_raw, _ = data_by_exp[eid]
            bv = r_raw[block_col_idx] if block_col_idx < len(r_raw) else None
            block_values.append(int(bv) if _is_int_exp_id(bv) else None)

    return ExcelImportResult(
        sheet_name=chosen,
        exp_numbers=exp_order,
        response_names=props,
        covariate_names=covs,
        Y=Y,
        covariates=cov_rows,
        missing_reasons=missing_reasons,
        matched_responses={k: v[1] for k, v in resp_col_map.items()},
        matched_covariates={k: v[1] for k, v in cov_col_map.items()},
        unmatched_headers=unmatched_headers,
        missing_in_excel=missing_in_excel,
        column_summaries=resp_summaries + cov_summaries + ignored_summaries,
        warnings=warnings_list,
        block_values=block_values,
    )


def import_preview_rows(res: ExcelImportResult) -> List[Dict[str, Any]]:
    """Преобразовать сводку импорта в список строк для таблицы предпросмотра."""
    return [
        {
            "столбец Excel": cs.source_header,
            "цель в проекте": cs.target_name,
            "тип": cs.kind,
            "чисел": cs.n_numeric,
            "формул": cs.n_formula,
            "замен": cs.n_filled,
            "MISSING": cs.n_missing,
            "маркеров": cs.n_markers,
        }
        for cs in res.column_summaries
    ]


def format_missing_reasons_cell(reasons: Mapping[str, str]) -> str:
    """Сформировать текст ячейки ``MISSING_REASON_COL`` из словаря причин.

    Совместимо с :func:`campaign_ui.parse_missing_reasons` (round-trip без потерь).
    """
    if not reasons:
        return ""
    clean = {str(k): str(v).strip() for k, v in reasons.items() if str(v).strip()}
    if not clean:
        return ""
    uniq = set(clean.values())
    if len(uniq) == 1:
        val = next(iter(uniq))
        if ":" not in val and ";" not in val:
            return val
    return "; ".join(f"{k}: {v}" for k, v in clean.items())

