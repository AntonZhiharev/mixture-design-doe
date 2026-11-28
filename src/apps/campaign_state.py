"""apps/campaign_state.py — C2 (§17.6.1): персистентность кампании.

Сохранение / загрузка / удаление проекта-КАМПАНИИ поверх
:class:`MixtureProcessRunner` (движок §17), в отличие от старой персистентности
`PipelineRunner` (M1–M8, `src/core/state.py`), которая уходит вместе с M1–M8-UI.

Канон (`.clinerules`, REBUILD_SPEC §5/§12):
  * ОДНА модель физики на проект — суррогаты НЕ сериализуются: физика живёт в
    ИЗМЕРЕННЫХ точках общей базы (И-1), а суррогаты детерминированно
    ПЕРЕОБУЧАЮТСЯ из точек при загрузке (:meth:`MixtureProcessRunner.fit_surrogates`,
    те же seed/kernel/mean_model ⇒ воспроизводимо).
  * Ветка (:class:`Branch`) — контейнер намерения; сериализуется целиком
    (`Branch.to_state`): цели, бюджет, статус, история, экономика, x*/d_best.
  * A0.6 / чистота проводника: НЕ сериализуем молча то, что не восстановимо
    честно. Ценовая нога ветки держит callable ``price_fn`` — сериализуем ЛИШЬ
    те функции, что несут явный сериализуемый дескриптор ``price_spec``
    (см. :func:`linear_price_fn`); иначе — явный отказ, а не тихая потеря цены.

Формат на диске: ``root/<name>/campaign.json`` (JSON-native; MISSING кодируется
как null через ``DataPoint.to_dict``). Оракул кампании — :class:`ManualOracle`
(истину вносит пользователь; ``evaluate`` — лишь демо-заполнение), поэтому
восстанавливается из ``property_names`` без хранения кода.
"""
from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from ..core import project_ref as pref
from ..core.mass_units import DEFAULT_MASS_UNIT
from ..core.schema import DataPoint, ProjectSchema
from ..core.schema_evolution import SchemaHistory, point_from_legacy_code
from ..design.branches import Branch, ROLE_PRICE_INPUT
from ..design.linked_axes import ProcessLink
from ..design.phr_sampler import PhrSpec
from ..optimize.desirability import ChanceConstraint, DesirabilitySpec
from .mixture_process_runner import (MixtureProcessRunner, SCOPE_ACTIVE,
                                     TRAINING_SCOPES)


FORMAT_VERSION = "campaign-v1"
_STATE_FILE = "campaign.json"

#: iter76: ЧЕРНОВИК НАСТРОЕК несобранного проекта — значения полей формы
#: «🆕 Новый проект». До этого файла сохранить можно было только СОБРАННЫЙ
#: проект (campaign.json), и заполненная форма терялась при закрытии вкладки —
#: замкнутый круг «собрать не могу (ошибка), сохранить не могу (не собран)».
_SETUP_DRAFT_FILE = "setup_draft.json"

#: Ключи формы сетапа, которые НЕ идут в черновик: объекты конкретного ПРОГОНА
#: (PhrSpec-объект, numpy-план seed, состояние data_editor, кэш диагностики) —
#: они либо не JSON-сериализуемы, либо восстанавливаются из других полей, либо
#: относятся к текущему плану, а не к настройкам проекта.
_SETUP_DRAFT_SKIP = frozenset({
    "setup_seed_X", "setup_seed_Y", "setup_seed_df", "setup_seed_df_sig",
    "setup_seed_proc_bounds",
    "setup_seed_import_reasons", "setup_seed_import_covs",
    "setup_seed_xlsx_sheet", "setup_seed_xlsx_reason",
    "setup_phr_spec_obj", "setup_phr_tree",
    # iter81: кэш preflight стартового плана — состояние ПРОГОНА. Сам объект
    # не сериализуется, а текст ошибки без объекта показывал бы на экране
    # диагностику прошлой сессии как свежую (§2 — факт ≠ интерпретация).
    "setup_seed_pf", "setup_seed_pf_sig", "setup_seed_pf_err",
    # iter81: номера опытов в selectbox'ах карты навески и границ точки —
    # адрес строки ТЕКУЩЕГО плана. После загрузки план другой (или его нет), и
    # восстановленный номер либо ничего не значит, либо выпадает из options.
    "setup_weigh_row", "setup_bounds_row",
})

#: iter81: ключи формы сетапа, значение которых Streamlit ЗАПРЕЩАЕТ задавать
#: через ``session_state`` (у виджета ``writes_allowed=False``): ``st.button``,
#: ``st.download_button``, ``st.file_uploader``, ``st.data_editor``. Такой ключ
#: нельзя ни писать в черновик, ни возвращать префиллом — первый же рендер
#: падает ``StreamlitValueAssignmentNotAllowedError`` (живая сессия 12.08.2026:
#: загрузка проекта роняла приложение из-за ``setup_phr_file`` = None, который
#: положил в состояние пустой загрузчик JSON-спеки).
#:
#: Набор — ОДИН источник истины для записи черновика и для применения префилла;
#: тест iter81 сканирует ``campaign_ui``/``streamlit_app`` и требует, чтобы
#: каждый ключ ``setup_*`` неприсваиваемого виджета был здесь (иначе новый
#: виджет протёк бы тем же путём).
SETUP_UNSETTABLE_KEYS = frozenset({
    "setup_build", "setup_propose_seed", "setup_commit_seed",
    "setup_fill_demo", "setup_seed_dl", "setup_seed_editor",
    "setup_phr_file", "setup_phr_add_group", "setup_phr_add_single",
    "setup_phr_clear",
    # iter104: кнопки проектного гейта измеримости (блок добора области)
    "setup_gate_set", "setup_gate_clear",
    # iter105: импорт откликов из Excel (.xlsx) в render_seed_entry
    "setup_seed_xlsx", "setup_seed_xlsx_apply",
})

#: Те же неприсваиваемые виджеты с ДИНАМИЧЕСКИМ хвостом ключа (uid узла спеки,
#: версия схемы): кнопки ▲/▼/🗑 блока и таблица долей группы. Префикс
#: ``setup_phr_kids_`` покрывает и кэш DataFrame ``setup_phr_kids_df_*`` —
#: восстанавливать таблицу скаляром всё равно нельзя.
SETUP_UNSETTABLE_PREFIXES = ("setup_phr_up_", "setup_phr_dn_",
                             "setup_phr_del_", "setup_phr_kids_")


# ----------------------------------------------------------------------
# Ценовая нога ветки: сериализуемый дескриптор price_fn (A0.6 — честно или отказ)
# ----------------------------------------------------------------------
def linear_price_fn(prices: Sequence[float]) -> Callable[[Any], np.ndarray]:
    """Линейная цена состава ₽/кг = Σ(доля_i·цена_i) по mixture-долям.

    Возвращает callable ``Xc → цена состава`` (первые ``len(prices)`` координат
    составного вектора; процесс-оси на цену состава не влияют). В отличие от
    произвольного замыкания, помечает результат СЕРИАЛИЗУЕМЫМ дескриптором
    ``price_spec`` (``{"kind": "linear", "prices": [...]}``), чтобы ценовую ногу
    ветки можно было сохранить и честно восстановить (C2). Единый источник линейной
    ценовой ноги кампании — :func:`campaign_ui.make_linear_price_fn` делегирует сюда.
    """
    w = np.asarray(list(prices), float)

    def _fn(Xc):
        Xc = np.atleast_2d(np.asarray(Xc, float))
        q = min(w.shape[0], Xc.shape[1])
        return Xc[:, :q] @ w[:q]

    _fn.price_spec = {"kind": "linear", "prices": [float(v) for v in w]}
    return _fn


def price_fn_to_spec(price_fn: Any) -> Dict[str, Any]:
    """Сериализуемый дескриптор ценовой функции или явный отказ (A0.6).

    Читает атрибут ``price_spec`` функции (его вешает :func:`linear_price_fn`).
    Функцию без дескриптора сохранить нельзя — вместо тихой потери ценовой ноги
    поднимаем :class:`ValueError` с подсказкой (используйте ``linear_price_fn``
    или навесьте ``price_spec`` на свою функцию цены).
    """
    spec = getattr(price_fn, "price_spec", None)
    if not isinstance(spec, dict) or "kind" not in spec:
        raise ValueError(
            "Ценовую ногу ветки нельзя сериализовать: функция цены состава не "
            "несёт дескриптора price_spec. Соберите её через "
            "campaign_state.linear_price_fn(prices) (или навесьте атрибут "
            "price_spec={'kind': ..., ...}) — молчаливой потери цены нет (A0.6).")
    return dict(spec)


def price_fn_from_spec(spec: Dict[str, Any], *,
                       registry: Optional[Dict[str, Callable]] = None
                       ) -> Callable[[Any], np.ndarray]:
    """Восстановить ценовую функцию из дескриптора (обратное к :func:`price_fn_to_spec`).

    ``registry`` — необязательный словарь ``kind → builder(spec)`` для нестандартных
    ценовых ног; встроенный вид — ``linear``.
    """
    kind = spec.get("kind")
    if registry and kind in registry:
        return registry[kind](spec)
    if kind == "linear":
        return linear_price_fn(spec["prices"])
    raise ValueError(f"Неизвестный вид ценовой ноги '{kind}': передайте builder "
                     f"через registry={{'{kind}': ...}}.")


# ----------------------------------------------------------------------
# Runner ⇄ state (JSON-native)
# ----------------------------------------------------------------------
def _spec_to_dict(spec: DesirabilitySpec) -> Dict[str, Any]:
    return asdict(spec)


def _spec_from_dict(d: Dict[str, Any]) -> DesirabilitySpec:
    return DesirabilitySpec(**dict(d))


def _chance_to_dict(con: ChanceConstraint) -> Dict[str, Any]:
    """iter43: ``ChanceConstraint`` → JSON-safe словарь.

    ``±inf`` (односторонние ограничения — штатный случай ΔE ≤ max) пишется как
    ``null``: `json.dump` умеет писать нестандартный литерал ``Infinity``, но
    такой файл перестаёт быть валидным JSON для внешних читателей. ``None``
    восстанавливается обратно в ``∓inf`` (см. :func:`_chance_from_dict`).
    """
    return {
        "y_min": (float(con.y_min) if np.isfinite(con.y_min) else None),
        "y_max": (float(con.y_max) if np.isfinite(con.y_max) else None),
        "alpha": float(con.alpha),
    }


def _chance_from_dict(d: Dict[str, Any]) -> ChanceConstraint:
    """iter43: словарь → ``ChanceConstraint`` (``null`` → ``∓inf``)."""
    y_min = d.get("y_min", None)
    y_max = d.get("y_max", None)
    return ChanceConstraint(
        y_min=(-np.inf if y_min is None else float(y_min)),
        y_max=(np.inf if y_max is None else float(y_max)),
        alpha=float(d.get("alpha", 0.05)))


def _link_to_dict(lk: ProcessLink) -> Dict[str, Any]:
    """P3.3: ``ProcessLink`` → JSON-safe словарь (``±inf`` → ``null``).

    Тот же приём, что у :func:`_chance_to_dict`: литерал ``Infinity`` сделал
    бы файл невалидным JSON для внешних читателей.
    """
    return {
        "name": str(lk.name), "minuend": str(lk.minuend),
        "subtrahend": str(lk.subtrahend),
        "lo": (float(lk.lo) if np.isfinite(lk.lo) else None),
        "hi": (float(lk.hi) if np.isfinite(lk.hi) else None),
    }


def _region_move_to_dict(mv: Dict[str, Any]) -> Dict[str, Any]:
    """JSON-safe копия записи журнала движений области (deltas-кортежи → списки)."""

    out = dict(mv)
    deltas = out.get("deltas")
    if isinstance(deltas, dict):
        out["deltas"] = {k: [float(x) for x in v] for k, v in deltas.items()}
    return out


def runner_to_state(runner: MixtureProcessRunner, *,
                    draft: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Сериализовать состояние кампании в JSON-native словарь (без суррогатов).

    Сохраняет: полную схему проекта, историю версий + текущую версию/схему,
    baseline и GP-параметры, ОБЩУЮ базу точек (И-1), ветки целиком и ценовую
    конфигурацию (через сериализуемый дескриптор ``price_spec``), происхождение
    границ и журнал движений области. Суррогаты и numpy-кэши (X/Y/origin) —
    производные, восстанавливаются переобучением из точек при загрузке.

    ``draft`` — необязательный JSON-native черновик UI (например, предложенный,
    но ещё НЕ зафиксированный стартовый дизайн: ``{"seed_X": [[...]],
    "seed_Y": [[...|null]]}``). Без него проект, сохранённый до ``commit_seed``,
    терял стартовый план — пользователь видел «пустую» загрузку (A0.6).
    """
    branch_cost: Dict[str, Any] = {}
    for bid, cfg in (getattr(runner, "_branch_cost", {}) or {}).items():
        branch_cost[bid] = {
            "price_spec": price_fn_to_spec(cfg["price_fn"]),
            "cost_spec": _spec_to_dict(cfg["cost_spec"]),
            "cost_name": str(cfg.get("cost_name", "price")),
            "rho_property": str(cfg["rho_property"]),
        }
    # iter43 (§43.1): вероятностные ограничения ветки — dataclass без callable,
    # сериализуется целиком (в отличие от ценовой ноги отказ невозможен).
    branch_chance: Dict[str, Any] = {
        bid: {prop: _chance_to_dict(con) for prop, con in cons.items()}
        for bid, cons in (getattr(runner, "_branch_chance", {}) or {}).items()
        if cons}

    state: Dict[str, Any] = {

        "format": FORMAT_VERSION,
        "oracle": {"kind": "manual",
                   "property_names": list(runner.property_names)},
        "runner": {
            "full_schema": runner.full_schema.to_dict(),
            "current_schema": runner.current_schema.to_dict(),
            "current_schema_version": int(runner.current_schema_version),
            "schema_history": [s.to_dict() for s in runner.schema_history.versions],
            "baseline": [float(v) for v in np.asarray(runner.baseline, float)],
            "seed": int(runner.seed),
            "n_restarts": int(runner.n_restarts),
            "gp_mean_model": str(runner.gp_mean_model),
            "gp_kernel": str(runner.gp_kernel),
            "n_blocks_start": int(getattr(runner, "n_blocks_start", 1)),
            # blocking-метаданные (показ/Excel): фактор блокировки + имена блоков
            # (JSON-ключи — строки; при загрузке возвращаем int-номера).
            "block_factor": str(getattr(runner, "block_factor", "") or ""),
            "block_names": {str(int(k)): str(v) for k, v in
                            (getattr(runner, "block_names", {}) or {}).items()},
            "points": [p.to_dict() for p in runner.points],
            "branches": {bid: br.to_state()
                         for bid, br in runner.branches.items()},
            "branch_cost": branch_cost,
            # iter43 (§43.1): вероятностные ограничения ветки
            "branch_chance": branch_chance,
            # iter100: гейт измеримости ветки (feasibility-aware explore)
            "branch_gate": {bid: dict(g) for bid, g in
                            (getattr(runner, "_branch_gate", {}) or {}).items()
                            if g},
            # iter104: ПРОЕКТНЫЙ гейт измеримости (добор без ветки, дефолт
            # веток) и ОБЛАСТЬ ОБУЧЕНИЯ суррогатов по отклику (§16.2.1.5).
            # Без сериализации после load гейт «забыл» бы дыру снова, а добор
            # области молча шёл бы без множителя (A0.6).
            "project_gate": (dict(runner._project_gate)
                             if getattr(runner, "_project_gate", None) else None),
            "training_scope": {str(k): str(v) for k, v in
                               (getattr(runner, "_training_scope", {})
                                or {}).items()},
            # iter111: per-response обратимые трансформации откликов (Output Warping)
            "response_transforms": {
                str(k): dict(v) for k, v in
                (getattr(runner, "_response_transforms", {}) or {}).items()
                if v and str(v.get("kind", "none")) != "none"
            },
            "border_origin": dict(getattr(runner, "_border_origin", {}) or {}),

            # iter31: проектные функциональные группы (политика сэмплирования)
            "sampling_groups": [list(g) for g in
                                (getattr(runner, "sampling_groups", []) or [])],
            # iter40 (UI_REVISION_SPEC): политика кампании — phr-спека
            # (decode-слой iter33/38), метка кампании и обязательные 2D-пары
            # preflight (iter37 п.2/п.4). Без сериализации save/load молча
            # откатывал сэмплер/оптимизатор на бокс и терял метаданные
            # origin_tag новых точек (A0.6 — тихая потеря недопустима).
            "phr_spec": (runner.phr_spec.to_dicts()
                         if getattr(runner, "phr_spec", None) is not None
                         else None),
            "campaign_label": str(getattr(runner, "campaign_label", "") or ""),
            # P2.1: дискретные уровни process-осей (ФИЗИЧЕСКИЕ единицы).
            # Без сохранения после load план снова стал бы непрерывным, и
            # кампания молча начала бы предлагать недостижимые режимы (A0.6).
            "process_levels": {str(k): [float(v) for v in vals] for k, vals in
                               (getattr(runner, "process_levels", {}) or {}).items()},
            # P3.3: связанные process-оси (dT_head = A − B ∈ [lo, hi]).
            # Без сериализации save/load молча вернул бы независимые оси, и
            # кампания предлагала бы нереализуемые перепады (A0.6).
            "process_links": [_link_to_dict(lk) for lk in
                              (getattr(runner, "process_links", []) or [])],
            "preflight_pairs": [[list(a), list(b)] for a, b in
                                (getattr(runner, "preflight_pairs", []) or [])],
            # P2.3: паспорт кампании (CAMPAIGN_SPEC_PVC §3) — лоты сырья,
            # anchor-рецепты (phr), разрешение весов. Записывается ДО первого
            # замера; без сериализации save/load молча терял бы паспорт (A0.6).
            "material_lots": {str(k): str(v) for k, v in
                              (getattr(runner, "material_lots", {}) or {}).items()},
            "anchor_recipes": {str(rn): {str(c): float(v)
                                         for c, v in (rec or {}).items()}
                               for rn, rec in
                               (getattr(runner, "anchor_recipes", {}) or {}).items()},
            "weighing_step_g": float(getattr(runner, "weighing_step_g", 0.0) or 0.0),
            "grams_per_phr": float(getattr(runner, "grams_per_phr", 0.0) or 0.0),
            # P3.1: объявленные КОВАРИАТЫ базы (телеметрия прогона). Значения
            # per-point едут внутри origin_tag точек (points → to_dict) и
            # отдельного канала не требуют; без сериализации ОБЪЯВЛЕНИЯ
            # столбцы после load молча пропадали бы из таблиц (A0.6).
            "covariate_names": [str(n) for n in
                                (getattr(runner, "covariate_names", []) or [])],
            # iter75: ЭКОНОМИКА ПРОЕКТА (ρ-отклик + цены сырья + единицы +
            # роль ρ по умолчанию). Проектный уровень, не ветка: без
            # сериализации save/load молча вернул бы кампанию без
            # себестоимости, а ветки — к ручному вводу цен (A0.6).
            "economics_enabled": bool(getattr(runner, "economics_enabled",
                                              False)),
            "rho_property": str(getattr(runner, "rho_property", "") or ""),
            "rho_unit": str(getattr(runner, "rho_unit", "") or ""),
            "currency_unit": str(getattr(runner, "currency_unit", "") or ""),
            "mass_unit": str(getattr(runner, "mass_unit", "") or ""),
            "component_prices": {str(k): float(v) for k, v in
                                 (getattr(runner, "component_prices", {})
                                  or {}).items()},
            "rho_default_role": str(getattr(runner, "rho_default_role", "")
                                    or ""),
            # iter97: ЕДИНИЦА МАССЫ ОТВЕСА проекта (показ массы во всех
            # таблицах и листах Excel). Без сериализации выбор «граммы»
            # молча возвращался бы к килограммам после загрузки, и мелкие
            # навески снова печатались бы нулями (A0.6).
            "batch_mass_unit": str(getattr(runner, "batch_mass_unit", "")
                                   or ""),
            "region_moves": [_region_move_to_dict(m)
                             for m in getattr(runner, "_region_moves", []) or []],
            "drop_policy": str(getattr(runner, "_drop_policy", "exclude")),
        },
    }
    if draft:
        state["draft"] = dict(draft)
    return state


def _default_oracle(property_names: Sequence[str]):
    """Оракул кампании по умолчанию — :class:`ManualOracle` (истину вносит user).

    Ленивый импорт: держит модуль независимым от Streamlit на уровне загрузки
    (``campaign_ui`` тянет ``streamlit``). ``ManualOracle`` сам по себе — чистый
    numpy-класс (только ``property_names`` + демо-``evaluate``)."""
    from .campaign_ui import ManualOracle
    return ManualOracle(list(property_names))


def _schema_of_version(history: SchemaHistory, runner: MixtureProcessRunner,
                       point_dict: Dict[str, Any]) -> ProjectSchema:
    """Схема версии точки для перевода старого кода в физику (iter102).

    Версия ищется в истории; версия текущей схемы берётся из
    ``runner.current_schema`` — у неё АКТУАЛЬНЫЕ границы после move_region
    (история хранит тот же объект, но здесь это явно). Точка неизвестной
    версии — отказ: выдумывать границы для интерпретации кода нельзя (A0.6).
    """
    v = int(point_dict["schema_version"])
    if v == int(runner.current_schema_version):
        return runner.current_schema
    try:
        return history.get(v)
    except KeyError as exc:
        raise ValueError(
            f"Точка ссылается на версию схемы {v}, которой нет в истории "
            f"({[s.version for s in history.versions]}): сейв не согласован."
        ) from exc


def runner_from_state(state: Dict[str, Any], *, oracle: Any = None,
                      price_fn_registry: Optional[Dict[str, Callable]] = None
                      ) -> MixtureProcessRunner:
    """Восстановить :class:`MixtureProcessRunner` из словаря :func:`runner_to_state`.

    ``oracle`` — если не задан, реконструируется :class:`ManualOracle` из
    сохранённых ``property_names`` (кампания меряет вручную; ``evaluate`` — лишь
    демо-заполнение). ``price_fn_registry`` — билдеры нестандартных ценовых ног.
    Суррогаты ПЕРЕОБУЧАЮТСЯ из точек (если база непуста) — одна модель физики
    (§5/§12), воспроизводимо по seed/kernel/mean_model.
    """
    if state.get("format") != FORMAT_VERSION:
        raise ValueError(f"Неподдерживаемый формат кампании: {state.get('format')!r} "
                         f"(ожидался {FORMAT_VERSION!r}).")
    r = state["runner"]
    full_schema = ProjectSchema.from_dict(r["full_schema"])
    if oracle is None:
        oracle = _default_oracle(state["oracle"]["property_names"])

    runner = MixtureProcessRunner(
        full_schema, oracle,
        baseline=list(r["baseline"]),
        seed=int(r.get("seed", 0)),
        n_restarts=int(r.get("n_restarts", 4)),
        gp_mean_model=str(r.get("gp_mean_model", "quadratic")),
        gp_kernel=str(r.get("gp_kernel", "matern52")),
        n_blocks_start=int(r.get("n_blocks_start", 1)),
    )

    # История версий + текущая схема/версия — восстанавливаем ВЕРНО (move_region
    # мог сдвинуть границы без bump; сериализуем current_schema отдельно).
    history = SchemaHistory()
    for s in r["schema_history"]:
        history.add(ProjectSchema.from_dict(s))
    runner.schema_history = history
    runner.current_schema = ProjectSchema.from_dict(r["current_schema"])
    runner.current_schema_version = int(r["current_schema_version"])

    # iter102: PROCESS-координаты точки — в ФИЗИЧЕСКИХ единицах. Старый сейв
    # (без маркера ``process_units``) хранил код [0,1]; переводим его по
    # границам схемы ТОЙ версии, на которую точка ссылается — тем же
    # преобразованием, каким UI показывал её до iter102. Сейв в новом формате
    # читается дословно (идемпотентно по маркеру).
    runner.points = [
        point_from_legacy_code(d, _schema_of_version(history, runner, d))
        for d in r.get("points", [])]
    runner.branches = {bid: Branch.from_state(d)
                       for bid, d in r.get("branches", {}).items()}

    # Ценовая нога ветки — восстанавливаем price_fn из дескриптора и валидируем
    # через штатный set_branch_cost (проверит ветку и ρ-свойство).
    for bid, cfg in (r.get("branch_cost", {}) or {}).items():
        price_fn = price_fn_from_spec(cfg["price_spec"], registry=price_fn_registry)
        runner.set_branch_cost(
            bid, price_fn, _spec_from_dict(cfg["cost_spec"]),
            rho_property=str(cfg["rho_property"]),
            cost_name=str(cfg.get("cost_name", "price")))

    # iter43 (§43.1): вероятностные ограничения ветки — ШТАТНЫМ сеттером
    # (валидация имён откликов). Старые сейвы без ключа → ограничений нет.
    for bid, cons in (r.get("branch_chance", {}) or {}).items():
        runner.set_branch_chance(
            bid, {prop: _chance_from_dict(d) for prop, d in (cons or {}).items()})
    # iter104: область обучения суррогатов — ДО гейтов и напрямую в словарь:
    # сеттер гейта сам переводит гейт-отклик на историю (и переобучал бы
    # модели на каждом вызове), а суррогаты всё равно строятся один раз в
    # конце загрузки. Имена/значения валидируем здесь (A0.6).
    scopes = r.get("training_scope", {}) or {}
    for prop, scope in scopes.items():
        if str(prop) not in runner.property_names:
            raise ValueError(f"training_scope: отклик '{prop}' не среди "
                             f"свойств {list(runner.property_names)}.")
        if str(scope) not in TRAINING_SCOPES:
            raise ValueError(f"training_scope['{prop}']: область '{scope}' "
                             f"неизвестна ({TRAINING_SCOPES}).")
        if str(scope) != SCOPE_ACTIVE:
            runner._training_scope[str(prop)] = str(scope)
    # iter111: per-response трансформации откликов (восстанавливаем ДО fit_surrogates)
    r_tfs = r.get("response_transforms", {}) or {}
    for prop, cfg in r_tfs.items():
        if isinstance(cfg, dict) and str(cfg.get("kind", "none")) != "none":
            p_kw = {k: v for k, v in cfg.items() if k != "kind"}
            runner.set_response_transform(str(prop), str(cfg["kind"]),
                                          refit=False, **p_kw)
    # iter100: гейт измеримости ветки — штатным сеттером (валидация отклика).
    for bid, g in (r.get("branch_gate", {}) or {}).items():
        if g:
            runner.set_branch_gate(bid, str(g["response"]),
                                   float(g.get("threshold", 0.0)),
                                   str(g.get("direction", "ge")))
    # iter104: проектный гейт — штатным сеттером; старый сейв без ключа → нет.
    pg = r.get("project_gate")
    if pg:
        runner.set_project_gate(str(pg["response"]),
                                float(pg.get("threshold", 0.0)),
                                str(pg.get("direction", "ge")))

    runner.block_factor = str(r.get("block_factor", "") or "")

    runner.block_names = {int(k): str(v) for k, v in
                          (r.get("block_names", {}) or {}).items()}
    runner._border_origin = dict(r.get("border_origin", {}) or {})
    # iter31: проектные группы (старые сейвы без ключа → пусто)
    runner.sampling_groups = [list(g) for g in
                              (r.get("sampling_groups", []) or [])]
    # iter40: политика кампании — восстанавливаем ШТАТНЫМИ сеттерами
    # (валидация против полной схемы); старые сейвы без ключей → выключено.
    spec_dicts = r.get("phr_spec")
    if spec_dicts:
        runner.set_phr_spec(PhrSpec.from_dicts(spec_dicts))
    label = str(r.get("campaign_label", "") or "")
    if label:
        runner.set_campaign_label(label)
    pairs = r.get("preflight_pairs", []) or []
    if pairs:
        runner.set_preflight_pairs(pairs)
    # P2.1: уровни восстанавливаются ШТАТНЫМ сеттером (валидация имён и
    # границ); старый сейв без ключа → оси непрерывны, как и были.
    levels = r.get("process_levels", {}) or {}
    if levels:
        runner.set_process_levels(levels)
    # P3.3: связки — ШТАТНЫМ сеттером (валидация имён/полосы/конфликтов);
    # старый сейв без ключа → оси независимы, как и были.
    links = r.get("process_links", []) or []
    if links:
        runner.set_process_links(links)
    # P2.3: паспорт кампании — ШТАТНЫМИ сеттерами (валидация имён/значений);
    # старый сейв без ключей → паспорт пуст (лоты/anchor'ы/весы не заданы).
    lots = r.get("material_lots", {}) or {}
    if lots:
        runner.set_material_lots(lots)
    anchors = r.get("anchor_recipes", {}) or {}
    if anchors:
        runner.set_anchor_recipes(anchors)
    step_g = float(r.get("weighing_step_g", 0.0) or 0.0)
    gpp = float(r.get("grams_per_phr", 0.0) or 0.0)
    if step_g > 0 or gpp > 0:
        runner.set_weighing_resolution(step_g, gpp)
    # P3.1: ковариаты — ШТАТНЫМ сеттером (валидация имён); старый сейв без
    # ключа → столбцы не объявлены (значения в origin_tag точек целы).
    cov_names = r.get("covariate_names", []) or []
    if cov_names:
        runner.set_covariate_names(cov_names)
    # iter75: экономика проекта — ШТАТНЫМ сеттером (валидация ρ против откликов
    # и цен против компонентов). Старый сейв без ключа: ключа нет ⇒ экономика
    # ВЫКЛЮЧЕНА, а не «включена без ρ» — чужой проект не мутируем догадкой
    # (A0.6). Дефолт конструктора True рассчитан на НОВЫЙ проект, где форма
    # сетапа сразу задаёт ρ.
    if "economics_enabled" not in r:
        runner.set_project_economics(enabled=False)
    elif not bool(r.get("economics_enabled")):
        runner.set_project_economics(enabled=False)
    elif str(r.get("rho_property", "") or ""):
        runner.set_project_economics(
            enabled=True,
            rho_property=str(r.get("rho_property")),
            prices={str(k): float(v) for k, v in
                    (r.get("component_prices", {}) or {}).items()},
            rho_unit=str(r.get("rho_unit", "") or ""),
            currency_unit=str(r.get("currency_unit", "") or ""),
            mass_unit=str(r.get("mass_unit", "") or ""),
            rho_default_role=str(r.get("rho_default_role")
                                 or ROLE_PRICE_INPUT))
    else:
        # «Включена, но НЕ НАСТРОЕНА»: пользователь ещё не назвал ρ (проект
        # сохранён до заполнения блока экономики). Через сеттер это не провести
        # — он справедливо требует ρ; поэтому восстанавливаем ровно то же
        # состояние, что даёт конструктор, не выдавая его за настроенную ногу.
        runner.economics_enabled = True
        runner.rho_property = ""
        runner.component_prices = {}
        runner.rho_unit = str(r.get("rho_unit", "") or "")
        runner.currency_unit = str(r.get("currency_unit", "") or "")
        runner.mass_unit = str(r.get("mass_unit", "") or "")
        runner.rho_default_role = str(r.get("rho_default_role")
                                      or ROLE_PRICE_INPUT)
    # iter97: единица массы отвеса. Старый сейв без ключа ⇒ «кг» (прежнее
    # поведение выгрузок): подставлять другую единицу задним числом нельзя —
    # это сдвинуло бы числа в уже напечатанных нарядах. Неизвестное значение
    # в файле не валит загрузку проекта целиком: параметр относится к ПОКАЗУ,
    # и терять из-за него измеренную базу нельзя (А0.6 — сообщаем дефолтом).
    try:
        runner.set_batch_mass_unit(str(r.get("batch_mass_unit", "") or ""))
    except ValueError:
        runner.batch_mass_unit = DEFAULT_MASS_UNIT
    runner._region_moves = [dict(m) for m in r.get("region_moves", []) or []]
    runner._drop_policy = str(r.get("drop_policy", "exclude"))

    # Суррогаты — производные: переобучаем из точек (одна модель физики §5/§12).
    if runner.points:
        runner.fit_surrogates()
    return runner


# ----------------------------------------------------------------------
# Файловая персистентность: save / load / list / delete
# ----------------------------------------------------------------------
def _validate_name(name: str) -> str:
    """Имя КАТАЛОГА проекта; правило — одно, в ядре идентичности (iter77)."""
    try:
        return pref.validate_dirname(name)
    except ValueError:
        raise ValueError(f"Недопустимое имя проекта: {(name or '').strip()!r}") \
            from None


# ----------------------------------------------------------------------
# iter77: доступ ПО ССЫЛКЕ (ref) — имя больше не ключ
# ----------------------------------------------------------------------
def save_campaign_by_ref(runner: MixtureProcessRunner, root: str | Path,
                         ref: str, *, draft: Optional[Dict[str, Any]] = None
                         ) -> str:
    """Сохранить проект ПО ССЫЛКЕ: каталог берётся из идентичности."""
    return save_campaign(runner, root, pref.require_identity(root, ref).dirname,
                         draft=draft)


def load_campaign_by_ref(root: str | Path, ref: str, *, oracle: Any = None,
                         price_fn_registry: Optional[Dict[str, Callable]] = None
                         ) -> MixtureProcessRunner:
    """Загрузить проект ПО ССЫЛКЕ (переименование на это не влияет)."""
    return load_campaign(root, pref.require_identity(root, ref).dirname,
                         oracle=oracle, price_fn_registry=price_fn_registry)


def campaign_exists_by_ref(root: str | Path, ref: str) -> bool:
    """Есть ли у проекта СОБРАННЫЙ движок; неизвестная ссылка → ``False``.

    Отсутствие ссылки — не исключение: это штатный ответ «такого проекта нет»
    для UI, который спрашивает про выбранную строку списка.
    """
    ident = pref.find_by_ref(root, ref)
    return bool(ident) and campaign_exists(root, ident.dirname)


def save_setup_draft_by_ref(root: str | Path, ref: str,
                            fields: Dict[str, Any]) -> str:
    """Сохранить черновик формы НЕсобранного проекта по ссылке.

    Именно этот путь позволяет вязать данные к проекту ДО старта: ссылка у
    него уже есть (``project_ref.ensure_default_project``), а движка ещё нет.
    """
    return save_setup_draft(root, pref.require_identity(root, ref).dirname,
                            fields)


def load_setup_draft_by_ref(root: str | Path, ref: str
                            ) -> Optional[Dict[str, Any]]:
    return load_setup_draft(root, pref.require_identity(root, ref).dirname)


def load_campaign_draft_by_ref(root: str | Path, ref: str
                               ) -> Optional[Dict[str, Any]]:
    return load_campaign_draft(root, pref.require_identity(root, ref).dirname)


def delete_campaign_by_ref(root: str | Path, ref: str) -> bool:
    """Удалить проект ПО ССЫЛКЕ (админское действие — единственный способ
    прекратить жизнь проекта, в том числе не стартовавшего)."""
    return delete_campaign(root, pref.require_identity(root, ref).dirname)


def list_projects(root: str | Path) -> List["pref.ProjectIdentity"]:
    """Проекты каталога как ИДЕНТИЧНОСТИ (ссылка + имя + каталог).

    Замена ``list_campaigns`` для нового UI: список должен показывать имя, а
    выбирать проект — ссылкой. ``list_campaigns`` оставлен как есть (имена
    каталогов), чтобы не ломать существующие вызовы и тесты.
    """
    return pref.list_identities(root)


def save_campaign(runner: MixtureProcessRunner, root: str | Path,
                  name: str, *, draft: Optional[Dict[str, Any]] = None) -> str:
    """Сохранить проект (кампанию) в ``root/<name>/campaign.json``; вернуть путь.

    Каталог создаётся при необходимости; существующий файл перезаписывается
    (сохранение — идемпотентно по имени). ``draft`` — необязательный черновик
    UI (см. :func:`runner_to_state`): например, предложенный, но ещё не
    зафиксированный стартовый дизайн."""
    name = _validate_name(name)
    target = Path(root) / name
    target.mkdir(parents=True, exist_ok=True)
    # iter77: у сохранённого проекта ссылка есть ВСЕГДА. Здесь это уместно:
    # сохранение — явное действие человека, и именно с него проект начинает
    # существовать на диске (для несобранного ту же роль играет
    # save_setup_draft / ensure_default_project).
    pref.ensure_identity(root, name, label=name)
    path = target / _STATE_FILE
    state = runner_to_state(runner, draft=draft)
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    # iter76: черновик настроек относился к НЕсобранному проекту; после
    # сохранения собранного он устарел (источник истины — campaign.json,
    # форма префиллится из раннера). Оставить его — значит однажды загрузить
    # старые поля поверх новых.
    stale = target / _SETUP_DRAFT_FILE
    if stale.exists():
        stale.unlink()
    return str(path)


def load_campaign(root: str | Path, name: str, *, oracle: Any = None,
                  price_fn_registry: Optional[Dict[str, Callable]] = None
                  ) -> MixtureProcessRunner:
    """Загрузить проект по имени из ``root`` (обратное к :func:`save_campaign`)."""
    name = _validate_name(name)
    path = Path(root) / name / _STATE_FILE
    if not path.exists():
        raise FileNotFoundError(f"Проект '{name}' не найден в {root}.")
    state = json.loads(path.read_text(encoding="utf-8"))
    return runner_from_state(state, oracle=oracle,
                             price_fn_registry=price_fn_registry)


def load_campaign_draft(root: str | Path, name: str) -> Optional[Dict[str, Any]]:
    """Черновик UI сохранённого проекта (ключ ``draft``) или ``None``.

    Обратное к ``save_campaign(..., draft=...)``: возвращает словарь черновика
    (например, стартовый дизайн до фиксации) без реконструкции раннера."""
    name = _validate_name(name)
    path = Path(root) / name / _STATE_FILE
    if not path.exists():
        raise FileNotFoundError(f"Проект '{name}' не найден в {root}.")
    state = json.loads(path.read_text(encoding="utf-8"))
    draft = state.get("draft")
    return dict(draft) if isinstance(draft, dict) else None


def list_campaigns(root: str | Path) -> List[str]:
    """Имена сохранённых проектов в ``root``.

    Проект — каталог с ``campaign.json`` (собранный) ИЛИ с ``setup_draft.json``
    (iter76: черновик настроек, проект ещё не собран). Черновик должен быть
    виден в списке загрузки — иначе сохранённая до сборки форма недостижима.

    iter77: проектом считается и каталог, у которого пока есть только
    ИДЕНТИЧНОСТЬ (``project.json``) или одна переписка ассистента: к
    не стартовавшему проекту уже можно подвязать диалог и вложения, и он
    обязан быть виден — иначе всё это недостижимо до сборки.
    """
    return [i.dirname for i in pref.list_identities(root)]


def campaign_exists(root: str | Path, name: str) -> bool:
    """Есть ли у проекта СОБРАННОЕ состояние (``campaign.json``)."""
    return (Path(root) / _validate_name(name) / _STATE_FILE).exists()


# ----------------------------------------------------------------------
# iter76: черновик настроек НЕсобранного проекта (поля формы сетапа)
# ----------------------------------------------------------------------
def is_settable_setup_key(key: str) -> bool:
    """iter81: можно ли ПРИСВОИТЬ этому ключу значение через ``session_state``.

    ``False`` для ключей неприсваиваемых виджетов (:data:`SETUP_UNSETTABLE_KEYS`,
    :data:`SETUP_UNSETTABLE_PREFIXES`): у ``st.button`` / ``st.download_button`` /
    ``st.file_uploader`` / ``st.data_editor`` Streamlit поднимает
    ``StreamlitValueAssignmentNotAllowedError``. Чистая — один барьер и для
    записи черновика, и для применения префилла.
    """
    k = str(key)
    if k in SETUP_UNSETTABLE_KEYS:
        return False
    return not k.startswith(SETUP_UNSETTABLE_PREFIXES)


def settable_setup_fields(fields: Any) -> Dict[str, Any]:
    """Отфильтровать префилл формы до ключей, которым МОЖНО присвоить значение.

    Барьер на стороне ПРИМЕНЕНИЯ: черновики, сохранённые до iter81, уже несут
    на диске ключ неприсваиваемого виджета (``setup_phr_file: null`` от пустого
    загрузчика JSON-спеки) — при загрузке такого проекта форма падала
    ``StreamlitValueAssignmentNotAllowedError``. Чистить старые файлы не нужно:
    ключ отбрасывается при применении. Ключи вне ``setup_*`` не трогаем — их
    смысл задаёт вызывающая сторона (:func:`is_settable_setup_key` покрывает
    только форму сетапа).
    """
    return {str(k): v for k, v in dict(fields or {}).items()
            if is_settable_setup_key(k)}


def setup_draft_fields(state: Any) -> Dict[str, Any]:
    """Снимок полей формы «🆕 Новый проект» из ``session_state`` (чистая).

    Берутся все ключи ``setup_*`` со СКАЛЯРНЫМИ значениями (str/int/float/
    bool/None) — ровно то, что человек ввёл в форму и что можно честно
    вернуть через ``setup_prefill_pending``. Объекты прогона (numpy-план,
    PhrSpec, состояние редактора) исключены явно (:data:`_SETUP_DRAFT_SKIP`),
    как и ключи виджетов, которым Streamlit запрещает присваивать значение
    (:func:`is_settable_setup_key`) — иначе черновик сохранял бы то, что при
    загрузке роняет форму.
    """
    out: Dict[str, Any] = {}
    for k, v in dict(state or {}).items():
        key = str(k)
        if not key.startswith("setup_") or key in _SETUP_DRAFT_SKIP:
            continue
        if not is_settable_setup_key(key):
            continue
        if v is None or isinstance(v, (str, int, float, bool)):
            out[key] = v
    return out


def save_setup_draft(root: str | Path, name: str,
                     fields: Dict[str, Any]) -> str:
    """Сохранить черновик настроек в ``root/<name>/setup_draft.json``.

    Черновик — это «ссылка» несобранного проекта: каталог появляется с
    момента ввода имени, а не с момента сборки, поэтому рядом уже могут жить
    переписка ассистента (``assistant/``) и, позже, ``campaign.json``.
    """
    name = _validate_name(name)
    if not fields:
        raise ValueError("Черновик пуст: в форме «🆕 Новый проект» нет "
                         "заполненных полей — сохранять нечего.")
    target = Path(root) / name
    target.mkdir(parents=True, exist_ok=True)
    # iter77: черновик — это «проект до старта», и ссылка у него должна быть
    # (к ней привязаны переписка и вложения, собранные во время настройки).
    pref.ensure_identity(root, name, label=name)
    path = target / _SETUP_DRAFT_FILE
    path.write_text(json.dumps(dict(fields), ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return str(path)


def load_setup_draft(root: str | Path, name: str) -> Optional[Dict[str, Any]]:
    """Черновик настроек проекта или ``None`` (черновика нет — не ошибка)."""
    path = Path(root) / _validate_name(name) / _SETUP_DRAFT_FILE
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return dict(data) if isinstance(data, dict) else None


def delete_campaign(root: str | Path, name: str) -> bool:
    """Удалить сохранённый проект (каталог ``root/<name>``) целиком.

    Защита от ошибок (как ``pipeline_runner.delete_project``): анти-traversal по
    имени, целевой каталог обязан быть прямым потомком ``root`` и валидным
    проектом (наличие ``campaign.json``), иначе :class:`ValueError`. Возвращает
    ``True`` при удалении, ``False`` — если проекта нет."""
    name = _validate_name(name)
    root = Path(root).resolve()
    target = (root / name).resolve()
    if target.parent != root:
        raise ValueError(f"Проект вне каталога проектов: {target}")
    if not target.exists():
        return False
    # iter76: проектом считается и черновик настроек (setup_draft.json) —
    # несобранный, но сохранённый проект тоже должен удаляться штатно.
    # iter77: и проект, у которого пока есть ТОЛЬКО идентичность (project.json)
    # или одна переписка: не стартовавший проект живёт до удаления админом, а
    # значит должен этим удалением и убираться — иначе его нельзя убрать вовсе.
    if not pref.has_project_content(root, name):
        raise ValueError(f"'{name}' не похож на проект (нет {_STATE_FILE}, "
                         f"{_SETUP_DRAFT_FILE}, {pref.IDENTITY_FILE} и "
                         f"переписки) — удаление отклонено.")
    shutil.rmtree(target)
    return True
