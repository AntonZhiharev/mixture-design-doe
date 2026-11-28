"""apps/campaign.py — честный view-model кампании поверх MixtureProcessRunner.

Блок «Per-branch роли откликов и эволюция кампании» (ТЗ v1.1, REBUILD_SPEC
§16/§16.1). Это ШАГ 1: ЧИСТАЯ ЛОГИКА (без Streamlit) — read-model, который
превращает состояние ядра в честные, контекстно-однозначные данные для UI,
MCP `doe-introspect` и ассистента. Канон репозитория: сначала логика + тест,
потом UI.

Что обязан гарантировать этот слой (инварианты честности ТЗ):

  * **Тр-3.3 / П-3 — контекст ветки однозначен.** Role-tag — УСЛОВНАЯ правда,
    валидная только в контексте КОНКРЕТНОЙ ветки. Поэтому каждый репорт всегда
    несёт ``branch_id``/``branch_name`` и роли считаются строго для запрошенной
    ветки (``runner.response_role`` branch-local, Гр-3). Безконтекстных ролей
    модуль не отдаёт.
  * **П-1 / П-9 — XOR внутри ветки.** В ветке отклик несёт РОВНО одну роль;
    ``responses_by_role`` разбивает ВСЕ отклики оракула без потерь и дублей.
  * **И-5 / Гр-1 / П-6 — денежный канал role-aware.** Для ρ-отклика ценовой ноги
    канал помечается ``zeroed`` (роль OPTIMIZED ⇒ σ_ρ занулена) либо ``alive``
    (роль PRICE_INPUT ⇒ σ_ρ кормит деньги). Это читается из РЕАЛЬНОЙ атрибуции
    ядра (``price_channel_suppressed``), а не выдумывается тегом.
  * **§6 / Тр-6.3/6.6 — покрытие N/M.** Покрытие отклика берётся из ОБЩЕЙ базы
    (``runner.points``), которая НИКОГДА не урезается (И-1/П-11). Полное покрытие
    по недомеренному отклику не подразумевается: показываем честные N/M и флаг
    низкого покрытия (доля-порог переносим между откликами, Тр-6.4).
  * **§16.1 — объяснение «почему за ρ нет денег».** :func:`branch_money_explanation`
    отдаёт причину занулённого/живого денежного канала — для ассистента и MCP.

A0.6: модуль НИЧЕГО не меняет — он только ЧИТАЕТ состояние (read-only). Мутации
(смена роли, веса, spawn, undo) — отдельный слой следующих шагов.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..core.schema_evolution import (KNOWN_CONSTANT, evolve_schema,
                                      known_constant, migrate_point,
                                      point_in_region)
from ..design.branches import (ROLE_OPTIMIZED, ROLE_PRICE_INPUT, ROLE_REFERENCE,
                                ROLE_PRIORITY)
from ..optimize.desirability import Desirability, DesirabilitySpec
# iter75: единый источник СЕРИАЛИЗУЕМОЙ ценовой ноги (price_fn несёт price_spec,
# поэтому наследованная веткой цена переживает save/load). Импорт безопасен:
# campaign_state тянет mixture_process_runner, но НЕ campaign — цикла нет.
from . import campaign_state as cs
# iter98: желательность измеренных точек при непроведённых измерениях (NaN).
from .mixture_process_runner import (EXCLUDED_RESPONSES_TAG,
                                     measured_desirability)


# ----------------------------------------------------------------------
# Ярлыки ролей и денежного канала (для UI/MCP; единый источник — без копий)
# ----------------------------------------------------------------------
ROLE_LABELS_RU: Dict[str, str] = {
    ROLE_OPTIMIZED: "цель",            # нога качества d_i (оптимизируем)
    ROLE_PRICE_INPUT: "цена-вход",     # питает цену изделия (ρ ценовой ноги)
    ROLE_REFERENCE: "справочная",      # меряется, но ни цель, ни цена
}
ROLE_CODE_LABELS: Dict[str, str] = {
    ROLE_OPTIMIZED: "OPTIMIZED",
    ROLE_PRICE_INPUT: "PRICE_INPUT",
    ROLE_REFERENCE: "REFERENCE",
}

# Денежный канал ρ-отклика (И-5): занулён (ушёл в качество) / живой (кормит цену).
MONEY_ZEROED = "zeroed"
MONEY_ALIVE = "alive"

# Доля-порог достаточного покрытия (Тр-6.4): переносима между откликами; abs. N
# виден в N/M. Это ADVISORY-параметр view-model, ЯДРО им не трогается (Тр-6.5).
DEFAULT_COVERAGE_FRACTION = 0.5


# ----------------------------------------------------------------------
# Покрытие истории (§6): N измерено из M в ОБЩЕЙ базе (история не урезается)
# ----------------------------------------------------------------------
def response_coverage(runner) -> Dict[str, Dict[str, float]]:
    """``{отклик → {measured, total, fraction}}`` по ОБЩЕЙ базе (§6 / Тр-6.3).

    ``measured`` — число точек базы с КОНЕЧНЫМ измеренным значением отклика;
    ``total`` — размер общей базы (``len(runner.points)``); ``fraction`` =
    measured/total (0.0 при пустой базе). Поскольку история никогда не урезается
    (И-1/П-11), ``total`` равен полному числу снятых точек. Для отклика,
    введённого задним числом (+отклик, §6), у старых точек значения нет ⇒
    measured < total — частичное покрытие отображается честно, без фантома
    «полного покрытия» по недомеренному свойству.
    """
    points = list(getattr(runner, "points", []) or [])
    total = len(points)
    out: Dict[str, Dict[str, float]] = {}
    for name in runner.property_names:
        measured = 0
        for p in points:
            y = getattr(p, "Y", {}) or {}
            val = y.get(name, None)
            if val is None:
                continue
            try:
                if np.isfinite(float(val)):
                    measured += 1
            except (TypeError, ValueError):
                continue
        frac = (measured / total) if total > 0 else 0.0
        out[name] = {"measured": int(measured), "total": int(total),
                     "fraction": float(frac)}
    return out


# ----------------------------------------------------------------------
# Ценовая конфигурация ветки (read-only): какой отклик — ρ ценовой ноги
# ----------------------------------------------------------------------
def branch_price_config(runner, branch_id: str) -> Optional[Dict[str, str]]:
    """``{rho_property, cost_name}`` ценовой ноги ветки или ``None`` (нет цены).

    Читает конфигурацию ``set_branch_cost`` раннера (ветка без неё — чисто
    техническая, денежного канала нет). Возвращаемое — только имена (для UI/MCP),
    без callable.
    """
    cfg = (getattr(runner, "_branch_cost", {}) or {}).get(branch_id)
    if not cfg:
        return None
    return {"rho_property": str(cfg.get("rho_property")),
            "cost_name": str(cfg.get("cost_name", "price"))}


def branch_price_vector(runner, branch_id: str) -> Optional[List[float]]:
    """Вектор цен, по которому ветка СЕЙЧАС считает себестоимость (или ``None``).

    iter82: ветка наследует проектные цены ОДИН РАЗ, при рождении
    (``create_branch`` кладёт замыкание ``linear_price_fn`` в ``_branch_cost``) —
    это СНИМОК, а не ссылка на ``runner.component_prices``. Поэтому после правки
    проектных цен ветка продолжает считать по старым, и молчать об этом нельзя
    (A0.6). Читаем цены из сериализуемого дескриптора ``price_spec``; функция
    цены без дескриптора (или нелинейная) ⇒ ``None`` — «не знаю», а не нули.
    """
    cfg = (getattr(runner, "_branch_cost", {}) or {}).get(branch_id)
    if not cfg:
        return None
    spec = getattr(cfg.get("price_fn"), "price_spec", None)
    if not isinstance(spec, dict) or spec.get("kind") != "linear":
        return None
    return [float(v) for v in (spec.get("prices") or [])]


def project_economics_report(runner) -> Dict[str, Any]:
    """iter82: состояние ЭКОНОМИКИ ПРОЕКТА + расхождение цен по ветками (read-only).

    Отвечает на вопрос «по каким ценам сейчас считается себестоимость»: цены
    проекта (``component_prices``), цены КАЖДОЙ ветки с ценовой ногой и флаг
    ``stale`` — ветка считает по УСТАРЕВШЕМУ снимку (её вектор ≠ проектному).
    Без этого правка цен на живом проекте была бы молчаливой: новые ветки
    считали бы по новым ценам, старые — по старым, и никто бы этого не увидел.

    JSON-сериализуемо (для UI и MCP); ЯДРО не трогается.
    """
    enabled = bool(getattr(runner, "economics_enabled", False))
    rho = str(getattr(runner, "rho_property", "") or "")
    prices = {str(k): float(v)
              for k, v in (getattr(runner, "component_prices", {}) or {}).items()}
    mix_names = [str(n) for n in runner.current_schema.mixture_names]
    proj_vec = (list(runner.project_price_vector())
                if hasattr(runner, "project_price_vector") else [])
    branches: List[Dict[str, Any]] = []
    for bid in (getattr(runner, "branches", {}) or {}):
        pcfg = branch_price_config(runner, bid)
        if pcfg is None:
            continue
        vec = branch_price_vector(runner, bid)
        # «Устарела» — только когда ОБА вектора известны и различаются: у
        # нелинейной/непрозрачной цены (vec is None) сравнивать нечего.
        stale = bool(vec is not None and proj_vec
                     and [round(v, 12) for v in vec]
                     != [round(v, 12) for v in proj_vec])
        branches.append({
            "branch_id": str(bid),
            "branch_name": str(getattr(runner.branches[bid], "name", bid)),
            "rho_property": pcfg["rho_property"],
            "cost_name": pcfg["cost_name"],
            "prices": vec,
            "stale": stale,
            "money_channel": (MONEY_ZEROED
                              if runner.price_channel_suppressed(bid)
                              else MONEY_ALIVE),
        })
    return {
        "enabled": enabled,
        "configured": bool(enabled and rho and prices),
        "rho_property": rho,
        "rho_unit": str(getattr(runner, "rho_unit", "") or ""),
        "currency_unit": str(getattr(runner, "currency_unit", "") or ""),
        "mass_unit": str(getattr(runner, "mass_unit", "") or ""),
        "rho_default_role": str(getattr(runner, "rho_default_role", "") or ""),
        "mixture_names": mix_names,
        "prices": prices,
        "price_vector": [float(v) for v in proj_vec],
        # A0.6: «включено, но всё по нулю» — себестоимость тождественный нуль.
        "all_zero": bool(proj_vec) and not any(v > 0.0 for v in proj_vec),
        "branches": branches,
        "n_stale_branches": sum(1 for b in branches if b["stale"]),
        "n_points": len(getattr(runner, "points", []) or []),
    }


def _money_channel(response: str, rho_property: Optional[str],
                   suppressed: bool) -> Optional[str]:
    """Статус денежного канала ρ-отклика (И-5): ``zeroed``/``alive``/``None``.

    Имеет смысл ТОЛЬКО для отклика, который является ρ ценовой ноги ветки.
    ``suppressed`` (=``price_channel_suppressed`` ветки) ⇒ роль ρ = OPTIMIZED,
    σ_ρ-канал занулён (Гр-1) ⇒ ``zeroed``; иначе ρ = PRICE_INPUT, канал живой ⇒
    ``alive``. Для не-ρ откликов денежного канала нет ⇒ ``None``.
    """
    if rho_property is None or response != rho_property:
        return None
    return MONEY_ZEROED if suppressed else MONEY_ALIVE


# ----------------------------------------------------------------------
# Per-branch роль-репорт (контекст ветки однозначен — Тр-3.3)
# ----------------------------------------------------------------------
def branch_role_report(runner, branch_id: str, *,
                       coverage_fraction: float = DEFAULT_COVERAGE_FRACTION
                       ) -> Dict[str, Any]:
    """Честный role-репорт ветки (Тр-2/Тр-3/§6) — JSON-сериализуемый.

    Каждый отклик оракула получает свою роль В КОНТЕКСТЕ ИМЕННО ЭТОЙ ветки
    (Тр-3.3), ярлык, статус денежного канала (И-5) и покрытие N/M (§6). XOR
    честности (П-1/П-9) гарантируется приоритетом M2 в ядре — здесь он лишь
    отражается. ``coverage_fraction`` — доля-порог низкого покрытия (Тр-6.4/6.6).
    """
    if branch_id not in getattr(runner, "branches", {}):
        raise KeyError(f"Нет ветки '{branch_id}'.")
    br = runner.branches[branch_id]
    roles = runner.branch_roles(branch_id)
    by_role = runner.responses_by_role(branch_id)
    suppressed = bool(runner.price_channel_suppressed(branch_id))
    pcfg = branch_price_config(runner, branch_id)
    rho = pcfg["rho_property"] if pcfg else None
    cov = response_coverage(runner)

    responses: List[Dict[str, Any]] = []
    for name in runner.property_names:
        role = roles[name]
        spec = (br.goal or {}).get(name)
        c = cov[name]
        responses.append({
            "response": name,
            "role": role,
            "role_label": ROLE_LABELS_RU[role],
            "role_code": ROLE_CODE_LABELS[role],
            "in_goal": spec is not None,
            "desirability_kind": getattr(spec, "kind", None),
            "weight": (float(getattr(spec, "weight", 0.0))
                       if spec is not None else None),
            "feeds_price": (rho is not None and rho == name),
            "money_channel": _money_channel(name, rho, suppressed),
            "coverage_measured": c["measured"],
            "coverage_total": c["total"],
            "coverage_fraction": c["fraction"],
            "low_coverage": bool(c["fraction"] < float(coverage_fraction)),
        })

    return {
        "branch_id": branch_id,
        "branch_name": getattr(br, "name", branch_id),
        # Тр-3.3: линза ветки активна и однозначна — тег читается без догадок.
        "context_explicit": True,
        "has_price_leg": pcfg is not None,
        "rho_property": rho,
        "price_channel_suppressed": suppressed,
        "by_role": {r: list(by_role.get(r, [])) for r in ROLE_PRIORITY},
        "responses": responses,
        "coverage_fraction_threshold": float(coverage_fraction),
    }


# ----------------------------------------------------------------------
# §16.1 — объяснение «почему за ρ нет денег» (для ассистента/MCP)
# ----------------------------------------------------------------------
def branch_money_explanation(runner, branch_id: str, *,
                             compute_value: bool = True,
                             **econ_kwargs: Any) -> Dict[str, Any]:
    """Честное объяснение денежного канала ветки (И-5/Гр-1, §16.1) — read-only.

    Возвращает причину (``reason_code``) и человекочитаемый ``text``:

      * ``no_price_leg`` — у ветки нет ценовой ноги (``set_branch_cost`` не задан):
        чисто техническая ветка, денежного VoI-канала нет;
      * ``rho_optimized_zeroed`` — ρ носит роль OPTIMIZED (цель И питает цену):
        ценовой σ_ρ-разведочный канал ЗАНУЛЁН (двойной счёт одной δρ убран),
        денежная нога раунда = 0;
      * ``price_input_alive`` — ρ носит роль PRICE_INPUT: канал ЖИВОЙ, разведка ρ
        засчитывается деньгами.

    ``compute_value`` ⇒ при наличии суррогатов считает ``economic_value`` ветки
    (``runner.branch_economic_value``, read-only; ``**econ_kwargs`` пробрасываются
    туда). Метод НИЧЕГО не измеряет (A0.6).
    """
    if branch_id not in getattr(runner, "branches", {}):
        raise KeyError(f"Нет ветки '{branch_id}'.")
    pcfg = branch_price_config(runner, branch_id)
    suppressed = bool(runner.price_channel_suppressed(branch_id))
    name = getattr(runner.branches[branch_id], "name", branch_id)

    if pcfg is None:
        return {
            "branch_id": branch_id, "branch_name": name,
            "has_price_leg": False, "price_channel_suppressed": False,
            "rho_property": None, "reason_code": "no_price_leg",
            "economic_value": 0.0,
            "text": ("Ветка чисто техническая: ценовой ноги нет "
                     "(set_branch_cost не задан) — денежного VoI-канала нет, "
                     "стоп идёт на технических ногах (И-2)."),
        }

    rho = pcfg["rho_property"]
    economic_value: Optional[float] = None
    value_error: Optional[str] = None
    if compute_value and getattr(runner, "surrogates", None):
        try:
            economic_value = float(
                runner.branch_economic_value(branch_id, **econ_kwargs))
        except Exception as exc:  # noqa: BLE001 — объяснение не должно падать
            value_error = str(exc)

    if suppressed:
        reason = "rho_optimized_zeroed"
        text = (
            f"Отклик «{rho}» одновременно является целью качества и входом модели "
            "себестоимости изделия. Чтобы одна и та же неопределённость «{rho}» не "
            "учитывалась дважды, её информационная ценность засчитывается только в "
            "качественном критерии (desirability), а в денежном критерии остановки "
            "НЕ начисляется. Поэтому ожидаемый экономический эффект уточнения "
            "«{rho}» за раунд равен 0 ₽. Снижение себестоимости от выбора состава "
            "остаётся частью desirability, но отдельным денежным порогом остановки "
            "не является.").replace("«{rho}»", f"«{rho}»")
    else:
        reason = "price_input_alive"
        tail = (" Ожидаемый экономический эффект уточнения за плановый горизонт "
                f"≈ {economic_value:,.0f} ₽ (снижение себестоимости изделия × "
                "плановый объём выпуска)."
                if economic_value is not None else "")
        text = (
            f"Отклик «{rho}» входит только в модель себестоимости изделия "
            "(себестоимость = цена состава × «{rho}») и не является отдельной "
            "целью качества. Его информационная ценность УЧИТЫВАЕТСЯ в денежном "
            "критерии остановки: снижение неопределённости «{rho}» уменьшает "
            "ожидаемую себестоимость и засчитывается деньгами."
        ).replace("«{rho}»", f"«{rho}»") + tail


    out: Dict[str, Any] = {
        "branch_id": branch_id, "branch_name": name,
        "has_price_leg": True, "price_channel_suppressed": suppressed,
        "rho_property": rho, "reason_code": reason,
        "economic_value": economic_value, "text": text,
    }
    if value_error is not None:
        out["economic_value_error"] = value_error
    return out


# ----------------------------------------------------------------------
# Сводка кампании (для MCP/assistant-контекста и обзорного UI)
# ----------------------------------------------------------------------
def campaign_overview(runner, *, with_money: bool = False,
                      coverage_fraction: float = DEFAULT_COVERAGE_FRACTION,
                      **money_kwargs: Any) -> Dict[str, Any]:
    """JSON-сериализуемая сводка кампании: общая база + ветки с ролями (read-only).

    Для каждой ветки — статус/бюджет/d_best, обратный индекс ролей, флаг
    занулённого денежного канала (И-5) и список откликов с низким покрытием (§6).
    ``with_money`` добавляет объяснение денежного канала (см.
    :func:`branch_money_explanation`; ``**money_kwargs`` пробрасываются туда).
    Питает и UI-обзор, и контекст ассистента/MCP (§16.1).
    """
    points = list(getattr(runner, "points", []) or [])
    branches: List[Dict[str, Any]] = []
    for bid in getattr(runner, "branches", {}):
        br = runner.branches[bid]
        rep = branch_role_report(runner, bid, coverage_fraction=coverage_fraction)
        item: Dict[str, Any] = {
            "id": bid,
            "name": rep["branch_name"],
            "status": getattr(br, "status", None),
            "d_best": float(getattr(br, "d_best", 0.0)),
            "budget": int(getattr(br, "budget", 0)),
            "spent": int(getattr(br, "spent", 0)),
            "remaining": int(br.remaining()) if hasattr(br, "remaining") else None,
            "by_role": rep["by_role"],
            "has_price_leg": rep["has_price_leg"],
            "rho_property": rep["rho_property"],
            "price_channel_suppressed": rep["price_channel_suppressed"],
            "low_coverage_responses": [r["response"] for r in rep["responses"]
                                       if r["low_coverage"]],
        }
        if with_money:
            item["money"] = branch_money_explanation(runner, bid, **money_kwargs)
        branches.append(item)

    return {
        "property_names": list(runner.property_names),
        "n_points": len(points),
        "origin_counts": (runner.origin_counts()
                          if hasattr(runner, "origin_counts") else {}),
        "coverage_fraction_threshold": float(coverage_fraction),
        "branches": branches,
    }


# ----------------------------------------------------------------------
# §17.3 (Ш2) — Валидация «не хватает данных» ПЕРЕД пересчётом/argmax/стопом
# ----------------------------------------------------------------------
# A0.6 / чистота проводника: система НЕ считает молча на дырах. Перед любым
# пересчётом (re-score / M8-argmax / §4-стоп) единая проверка называет, ЧЕГО
# именно не хватает, и возвращает ``{ok, missing, text}``; UI показывает отказ и
# НЕ запускает пересчёт. Каждая ветка отказа именована (``code``) и воспроизводима
# (гейт-тест §17.7). Read-only: ничего не измеряет и не меняет (И-1).
READINESS_EMPTY_OBJECTIVE = "empty_objective"
READINESS_UNMEASURED_GOAL = "unmeasured_goal_properties"
READINESS_PRICE_LEG_INCOMPLETE = "price_leg_incomplete"
READINESS_MIGRATION_PENDING = "migration_pending"


def validate_branch_ready(runner, branch_id: str) -> Dict[str, Any]:
    """Готова ли ветка к пересчёту (§17.3) — единая проверка «не хватает данных».

    Возвращает ``{ok, branch_id, missing, text}``. ``missing`` — список
    ``{code, responses, text}`` по каждой обнаруженной дыре; ``ok = not missing``.
    Проверяются ЧЕТЫРЕ ветки отказа §17.3 (все накапливаются, а не первая-же):

      1. **пустой объектив** — у ветки нет ни одной цели ⇒ desirability/argmax и
         §4-стоп не определены;
      2. **недомеренные свойства** — свойства целей (и ρ ценовой ноги) без единого
         конечного измерения в ОБЩЕЙ базе (``runner.points`` не урезается, И-1);
      3. **неполная ценовая нога** — ``set_branch_cost`` объявлен, но ρ / функция
         цены состава / десирабилити цены отсутствуют;
      4. **несмигрированные точки** — в базе есть точки без валидной миграции к
         текущей схеме (§16.2: добавили ось/компонент без применимой политики).

    Read-only (A0.6): не измеряет и не меняет состояние. Пункт 4 читает сигнал
    ядра (``_migrated_points`` → ``RuntimeError``) и переводит его в мягкий отказ
    UI вместо сырого исключения.
    """
    if branch_id not in getattr(runner, "branches", {}):
        raise KeyError(f"Нет ветки '{branch_id}'.")
    br = runner.branches[branch_id]
    goal = dict(getattr(br, "goal", None) or {})
    prop_names = list(runner.property_names)
    cfg = (getattr(runner, "_branch_cost", {}) or {}).get(branch_id)
    missing: List[Dict[str, Any]] = []

    # (1) пустой объектив — без целей argmax/стоп/re-score не определены
    if not goal:
        missing.append({
            "code": READINESS_EMPTY_OBJECTIVE,
            "responses": [],
            "text": ("У ветки нет ни одной цели: desirability/argmax и §4-стоп "
                     "не определены — задайте хотя бы одну цель."),
        })

    # (3) ценовая нога объявлена, но неполна
    rho = None
    if cfg is not None:
        rho = cfg.get("rho_property")
        problems: List[str] = []
        if not rho or rho not in prop_names:
            problems.append("ρ-свойство не задано или не среди свойств оракула")
        if not callable(cfg.get("price_fn")):
            problems.append("функция цены состава (price_fn) не задана")
        if cfg.get("cost_spec") is None:
            problems.append("десирабилити цены (cost_spec) не задана")
        if problems:
            missing.append({
                "code": READINESS_PRICE_LEG_INCOMPLETE,
                "responses": ([rho] if rho else []),
                "text": ("Ценовая нога объявлена, но неполна: "
                         + "; ".join(problems) + "."),
            })

    # (2) нет измеренных откликов по свойствам целей (+ ρ ценовой ноги)
    required = set(goal)
    if rho and rho in prop_names:
        required.add(rho)
    if required:
        cov = response_coverage(runner)
        unmeasured = sorted(r for r in required
                            if int(cov.get(r, {}).get("measured", 0)) == 0)
        if unmeasured:
            missing.append({
                "code": READINESS_UNMEASURED_GOAL,
                "responses": unmeasured,
                "text": ("Нет ни одного измерения в общей базе по свойствам: "
                         + ", ".join(unmeasured)
                         + " — внесите Y (§17.2) до пересчёта."),
            })

    # (4) несмигрированные точки (§16.2): ядро сигналит сбой миграции RuntimeError
    try:
        runner._migrated_points()
    except RuntimeError as exc:
        missing.append({
            "code": READINESS_MIGRATION_PENDING,
            "responses": [],
            "text": ("В базе есть точки без валидной миграции к текущей схеме "
                     f"(§16.2): {exc}"),
        })

    ok = not missing
    if ok:
        text = "Ветка готова к пересчёту: данных достаточно."
    else:
        text = ("Не хватает данных для пересчёта:\n"
                + "\n".join(f"• {m['text']}" for m in missing))
    return {"ok": ok, "branch_id": branch_id, "missing": missing, "text": text}


# ======================================================================
# ШАГ 2 — Контроллер кампании: обратимые мутации (§4) + смена роли (§5) +
# undo-стек (§7). Поверх того же MixtureProcessRunner. Канон:

#
#   * Мутации меняют ОЦЕНКУ/АКТИВНЫЙ ПУЛ/ОБЪЕКТИВ, НЕ измеренную правду (И-1):
#     история (``runner.points``) не урезается ни одной операцией (П-11).
#   * Роль ВЫВОДИТСЯ из намерения (goal + ценовая нога), не хранится отдельно
#     (нет дубля состояния). Поэтому «смена роли» — это операция над намерением:
#     PRICE_INPUT→OPTIMIZED добавляет отклик в goal (нужен DesirabilitySpec),
#     OPTIMIZED→PRICE_INPUT убирает из goal (отклик остаётся ρ ценовой ноги).
#     Переключение OPTIMIZED↔PRICE_INPUT переключает денежный канал ρ
#     (И-5/Гр-1: ZEROED↔ALIVE) ТОЛЬКО в этой ветке (Тр-5.5/Гр-3).
#   * Каждая мутация: snapshot намерения → применить → per-branch RE-SCORE →
#     показать смещение M8-рекомендации x* (X→Y, Тр-4.2/Тр-5.3) → запись в undo.
#   * Атомарность В ПРЕДЕЛАХ ВЕТКИ (Тр-5.4): тег/объектив/оценка вместе; ДРУГИЕ
#     ветки не затрагиваются (общий пул разделяет измеренную правду, не атрибуцию).
#   * Undo (§7) откатывает ТОЛЬКО обратимую ИНТЕРПРЕТАЦИЮ (роли/веса/форма/цель).
#     Прогон раунда (новые измерения) в стек НЕ входит и ОБНУЛЯЕТ его (Тр-7.2/7.3):
#     дно стека = последний снятый раунд (измеренную правду откатить нельзя, И-1).
# ======================================================================
# Роли, между которыми разрешён осознанный switch в текущей итерации (REFERENCE —
# backlog §10): денежный канал ρ переключается именно между этими двумя.
SWITCHABLE_ROLES = (ROLE_OPTIMIZED, ROLE_PRICE_INPUT)

# Лёгкие параметры M8-argmax для показа смещения рекомендации x* (вызывается на
# каждую мутацию — глубокий мультистарт не нужен, точка не измеряется).
_XOPT_KW = dict(n_candidates=300, refine_iters=60, n_starts=2)


class CampaignController:
    """Обратимые мутации намерения ветки + undo поверх ``MixtureProcessRunner``.

    НЕ владеет данными — оборачивает существующий runner (одна модель физики на
    проект, общий пул, §5/§12). Все read-методы делегируют ШАГ-1 view-model.
    """

    def __init__(self, runner):
        self.runner = runner
        # стек снимков намерения для undo (§7); дно сбрасывается прогоном раунда.
        self._undo: List[Dict[str, Any]] = []

    # -- read-model (ШАГ 1) passthrough -------------------------------
    def role_report(self, branch_id: str, **kw) -> Dict[str, Any]:
        return branch_role_report(self.runner, branch_id, **kw)

    def money_explanation(self, branch_id: str, **kw) -> Dict[str, Any]:
        return branch_money_explanation(self.runner, branch_id, **kw)

    def overview(self, **kw) -> Dict[str, Any]:
        return campaign_overview(self.runner, **kw)

    def economics_report(self) -> Dict[str, Any]:
        """iter82: состояние экономики проекта + устаревшие цены веток (read-only)."""
        return project_economics_report(self.runner)

    # -- iter82: ПРАВКА ЦЕН НА ЖИВОМ ПРОЕКТЕ --------------------------
    def set_project_prices(self, prices: Dict[str, float], *,
                           apply_to_branches: bool = False,
                           branch_ids: Optional[List[str]] = None
                           ) -> Dict[str, Any]:
        """Изменить ЦЕНЫ СЫРЬЯ уже собранного проекта, не пересобирая его.

        Закупочная цена — факт, который меняется по ходу кампании (новый лот,
        новый поставщик), поэтому правка цен обязана быть штатной операцией
        ЖИВОГО проекта: до iter82 единственным путём была кнопка «🏗 Построить
        проект», а она создаёт НОВЫЙ раннер с ПУСТОЙ базой — то есть смена цены
        стоила всех измеренных опытов.

        Что делает и чего НЕ делает:

          * зовёт штатный :meth:`MixtureProcessRunner.set_project_economics`
            (вся валидация там: ρ среди откликов, полнота цен, знак) — меняются
            ТОЛЬКО ``component_prices``; ρ, единицы и роль ρ по умолчанию
            сохраняются как есть;
          * общая база (``runner.points``/``X``/``Y``) и схема НЕ трогаются:
            измеренная правда от цены сырья не зависит (И-1);
          * ``apply_to_branches`` переносит новые цены на УЖЕ созданные ветки
            (перезапись их ``_branch_cost`` через :meth:`set_branch_cost`) и
            переоценивает ``d_best`` каждой затронутой ветки. По умолчанию
            ВЫКЛЮЧЕНО: ценовая нога ветки — часть её истории, менять её задним
            числом молча нельзя (A0.6). Без переноса новые цены действуют только
            на ветки, созданные ПОСЛЕ правки, и отчёт помечает расхождение
            (``stale``).

        ``branch_ids`` — подмножество веток для переноса (``None`` = все с
        ценовой ногой). Предусловие: экономика проекта настроена (включена и ρ
        объявлена) — иначе цены некуда прикладывать, и это явный отказ, а не
        тихое включение экономики «за пользователя».

        Возвращает отчёт: цены до/после и что стало с ветками. Undo-стек НЕ
        используется: это правка ФАКТА проекта, а не обратимой интерпретации
        ветки (§7 про интерпретацию), поэтому стек обнуляется — иначе откат
        роли восстановил бы вместе с ней старую цену.
        """
        r = self.runner
        if not bool(getattr(r, "economics_enabled", False)) \
                or not str(getattr(r, "rho_property", "") or ""):
            raise ValueError(
                "Экономика проекта не настроена (нет ρ-отклика): менять цены "
                "не к чему. Сначала объявите плотность ρ и включите "
                "себестоимость (set_project_economics / форма сетапа).")
        before = dict(getattr(r, "component_prices", {}) or {})
        n_points_before = len(getattr(r, "points", []) or [])

        # Штатный сеттер: он же и валидатор (полнота цен, неизвестные имена).
        r.set_project_economics(
            enabled=True, rho_property=str(r.rho_property), prices=dict(prices),
            rho_unit=str(getattr(r, "rho_unit", "") or ""),
            currency_unit=str(getattr(r, "currency_unit", "") or ""),
            mass_unit=str(getattr(r, "mass_unit", "") or ""),
            rho_default_role=str(getattr(r, "rho_default_role", "")
                                 or ROLE_PRICE_INPUT))

        updated: List[Dict[str, Any]] = []
        if apply_to_branches:
            vec = r.project_price_vector()
            targets = ([str(b) for b in branch_ids] if branch_ids is not None
                       else list(getattr(r, "branches", {}) or {}))
            unknown = [b for b in targets if b not in (r.branches or {})]
            if unknown:
                raise KeyError(f"Нет веток {sorted(unknown)}.")
            for bid in targets:
                cfg = (getattr(r, "_branch_cost", {}) or {}).get(bid)
                if not cfg:
                    continue          # ветка техническая — цены ей не нужны
                d_before = float(r.branches[bid].d_best)
                r.set_branch_cost(bid, cs.linear_price_fn(vec),
                                  cfg["cost_spec"],
                                  rho_property=str(cfg["rho_property"]),
                                  cost_name=str(cfg["cost_name"]))
                self._rescore(bid)
                updated.append({
                    "branch_id": str(bid),
                    "branch_name": str(getattr(r.branches[bid], "name", bid)),
                    "d_best_before": d_before,
                    "d_best_after": float(r.branches[bid].d_best),
                })

        # И-1/П-11: правка цены — не измерение, история не меняется.
        assert len(getattr(r, "points", []) or []) == n_points_before
        # Снимки undo несут СТАРУЮ ценовую ногу ветки: оставленный стек вернул бы
        # её вместе с откатом роли (скрытая потеря новой цены, A0.6).
        self._undo.clear()
        report = project_economics_report(r)
        return {
            "op": "set_project_prices",
            "prices_before": before,
            "prices_after": dict(r.component_prices),
            "applied_to_branches": bool(apply_to_branches),
            "branches_updated": updated,
            "n_stale_branches": int(report["n_stale_branches"]),
            "n_points": int(report["n_points"]),
            "all_zero": bool(report["all_zero"]),
            "undo_available": bool(self._undo),
        }

    # -- §17.3 (Ш2) валидация готовности ветки к пересчёту (read-only) --
    def validate_ready(self, branch_id: str) -> Dict[str, Any]:
        """§17.3: единая проверка «не хватает данных» ПЕРЕД пересчётом/argmax/стопом.

        Тонкий проброс в :func:`validate_branch_ready` (read-only, A0.6). UI обязан
        вызывать её перед :meth:`run_round`/:meth:`commit_measured`/argmax и НЕ
        запускать пересчёт при ``ok == False`` — вместо молчаливого счёта на дырах
        показать перечень недостающего (``missing``/``text``)."""
        return validate_branch_ready(self.runner, branch_id)

    # -- snapshot / restore намерения ветки (для undo) ----------------

    def _snapshot(self, branch_id: str) -> Dict[str, Any]:
        br = self.runner.branches[branch_id]
        cost = (self.runner._branch_cost.get(branch_id)
                if hasattr(self.runner, "_branch_cost") else None)
        # iter43 (§43.1): вероятностные ограничения — тоже намерение ветки,
        # значит попадают в снимок undo (иначе откат правки целей оставил бы
        # прежний argmax-контекст и «рекомендация сместилась» врало бы).
        chance = (self.runner._branch_chance.get(branch_id)
                  if hasattr(self.runner, "_branch_chance") else None)
        # iter104: гейт измеримости ветки — тоже намерение (как chance)
        gate = (self.runner._branch_gate.get(branch_id)
                if hasattr(self.runner, "_branch_gate") else None)
        return {
            "goal": {k: replace(v) for k, v in (br.goal or {}).items()},
            "d_best": float(br.d_best),
            "x_best": (list(br.x_best) if br.x_best is not None else None),
            "x_best_real": (dict(br.x_best_real)
                            if getattr(br, "x_best_real", None) is not None
                            else None),
            "best_point_index": getattr(br, "best_point_index", None),
            "region_bounds": (dict(br.region_bounds)
                              if getattr(br, "region_bounds", None) is not None
                              else None),
            "cost": (dict(cost) if cost is not None else None),
            "chance": (dict(chance) if chance is not None else None),
            "gate": (dict(gate) if gate is not None else None),
        }

    def _restore(self, branch_id: str, snap: Dict[str, Any]) -> None:
        br = self.runner.branches[branch_id]
        br.goal = {k: replace(v) for k, v in snap["goal"].items()}
        br.d_best = float(snap["d_best"])
        br.x_best = (list(snap["x_best"]) if snap["x_best"] is not None else None)
        if "x_best_real" in snap:
            br.x_best_real = (dict(snap["x_best_real"])
                              if snap["x_best_real"] is not None else None)
        if "best_point_index" in snap:
            br.best_point_index = snap["best_point_index"]
        if "region_bounds" in snap:
            br.region_bounds = (dict(snap["region_bounds"])
                                if snap["region_bounds"] is not None else None)
        if hasattr(self.runner, "_branch_cost"):
            if snap["cost"] is not None:
                self.runner._branch_cost[branch_id] = dict(snap["cost"])
            else:
                self.runner._branch_cost.pop(branch_id, None)
        if hasattr(self.runner, "_branch_chance"):
            # старые снимки (до iter43) ключа не несут — трактуем как «не трогать»
            if "chance" in snap:
                if snap["chance"]:
                    self.runner._branch_chance[branch_id] = dict(snap["chance"])
                else:
                    self.runner._branch_chance.pop(branch_id, None)
        if hasattr(self.runner, "_branch_gate") and "gate" in snap:
            # iter104: восстанавливаем СЛОВАРЬ напрямую, не сеттером — область
            # обучения гейт-отклика (проектный факт) откату не подлежит.
            if snap["gate"]:
                self.runner._branch_gate[branch_id] = dict(snap["gate"])
            else:
                self.runner._branch_gate.pop(branch_id, None)


    # -- per-branch re-score (оценка под текущий объектив, не правда) --
    def _rescore(self, branch_id: str) -> None:
        """Пересчитать ``d_best``/``x_best`` ветки по ОБЩЕЙ базе под ТЕКУЩИЙ
        объектив (goal + цена + субобласть ветки). Меняется ОЦЕНКА, не Y (И-1)."""
        runner = self.runner
        br = runner.branches[branch_id]
        if not br.goal or runner.X is None or runner.Y is None \
                or len(runner.X) == 0:
            return
        # Активные точки и их исходные индексы в runner.points (для excluded и
        # субобласти ветки + записи best_point_index).
        act_indices: List[int] = []
        act_mig = []
        if getattr(runner, "points", None) and hasattr(runner, "schema_history"):
            for idx, src in enumerate(runner.points):
                old = runner.schema_history.get(src.schema_version)
                mig = migrate_point(src, old, runner.current_schema)
                if mig is None or not point_in_region(mig, runner.current_schema):
                    continue
                act_indices.append(idx)
                act_mig.append(mig)
        has_pts = len(act_mig) == len(runner.X)

        specs = dict(br.goal)
        meas = {}
        for n in br.goal:
            col = np.asarray(runner.Y[:, runner.prop_index[n]], float).copy()
            if has_pts:
                for k, pt in enumerate(act_mig):
                    if n in (pt.origin_tag.get(EXCLUDED_RESPONSES_TAG) or {}):
                        col[k] = np.nan
            meas[n] = col
        cfg = (runner._branch_cost.get(branch_id)
               if hasattr(runner, "_branch_cost") else None)
        if cfg is not None:
            pc = np.asarray(cfg["price_fn"](runner.X), float).ravel()
            rho_nm = cfg["rho_property"]
            rho = np.asarray(runner.Y[:, runner.prop_index[rho_nm]],
                             float).copy()
            if has_pts:
                for k, pt in enumerate(act_mig):
                    if rho_nm in (pt.origin_tag.get(EXCLUDED_RESPONSES_TAG) or {}):
                        rho[k] = np.nan
            meas[cfg["cost_name"]] = pc * rho
            specs[cfg["cost_name"]] = cfg["cost_spec"]
        # iter98: NaN (измерение не проводилось или мягкий выброс) ⇒ d = 0.
        d = measured_desirability(specs, meas)
        # iter110: если у ветки задана субобласть region_bounds, точки вне её
        # не могут стать рекордом этой ветки (но остаются у остальных веток).
        if has_pts and getattr(br, "region_bounds", None) \
                and hasattr(runner, "branch_region_schema"):
            br_sch = runner.branch_region_schema(branch_id)
            in_sub = np.asarray(
                [point_in_region(pt, br_sch) for pt in act_mig], dtype=bool)
            d = np.where(in_sub, d, 0.0)
        if d.size == 0:
            return
        bi = int(np.argmax(d))
        br.d_best = float(d[bi])
        if br.d_best > 0.0:
            br.x_best = runner._to_full(runner.X[bi]).tolist()
            if hasattr(runner, "_coords_cur_to_real_dict"):
                br.x_best_real = runner._coords_cur_to_real_dict(runner.X[bi])
            if has_pts:
                br.best_point_index = int(act_indices[bi])
        else:
            br.x_best = None
            br.x_best_real = None
            br.best_point_index = None
        br.refresh_status()

    def _x_opt(self, branch_id: str) -> Optional[List[float]]:
        """M8-argmax рецепт ветки (рекомендация x*) или ``None``, если не считается
        (пустой goal / нет суррогатов). Read-only: точка НЕ измеряется."""
        br = self.runner.branches[branch_id]
        if not br.goal or not getattr(self.runner, "surrogates", None):
            return None
        try:
            res = self.runner.optimize_xbest(branch_id, **_XOPT_KW)
            return [round(float(v), 4) for v in np.asarray(res.x, float).ravel()]
        except Exception:  # noqa: BLE001 — рекомендация необязательна
            return None

    # -- общий каркас обратимой мутации -------------------------------
    def _apply(self, op: str, branch_id: str, response: Optional[str],
               mutate_fn) -> Dict[str, Any]:
        if branch_id not in self.runner.branches:
            raise KeyError(f"Нет ветки '{branch_id}'.")
        n_hist_before = len(getattr(self.runner, "points", []) or [])
        role_before = (self.runner.response_role(branch_id, response)
                       if response else None)
        x_before = self._x_opt(branch_id)
        d_before = float(self.runner.branches[branch_id].d_best)

        snap = self._snapshot(branch_id)
        mutate_fn()                               # применяем намерение
        self._rescore(branch_id)                  # переоценка под новый объектив
        self._undo.append({"op": op, "branch_id": branch_id, "snap": snap})

        x_after = self._x_opt(branch_id)
        role_after = (self.runner.response_role(branch_id, response)
                      if response else None)
        # И-1/П-11: ни одна мутация не урезает историю.
        assert len(getattr(self.runner, "points", []) or []) == n_hist_before
        return self._result(op, branch_id, response, role_before, role_after,
                            d_before, x_before, x_after)

    def _result(self, op, branch_id, response, role_before, role_after,
                d_before, x_before, x_after) -> Dict[str, Any]:
        shift = None
        if (x_before is not None and x_after is not None
                and len(x_before) == len(x_after)):
            shift = float(np.linalg.norm(np.asarray(x_after)
                                         - np.asarray(x_before)))
        return {
            "op": op,
            "branch_id": branch_id,
            "response": response,
            "role_before": role_before,
            "role_after": role_after,
            "price_channel_suppressed":
                bool(self.runner.price_channel_suppressed(branch_id)),
            "d_best_before": d_before,
            "d_best_after": float(self.runner.branches[branch_id].d_best),
            # Тр-4.2/Тр-5.3: «рекомендация сместилась X→Y» (M8-argmax x*).
            "x_opt_before": x_before,
            "x_opt_after": x_after,
            "recommendation_shift": shift,
            "undo_available": bool(self._undo),
        }

    # -- §4 ярус-1: веса целей ----------------------------------------
    def set_weights(self, branch_id: str,
                    weights: Dict[str, float]) -> Dict[str, Any]:
        """Изменить веса целей ветки (ярус-1, re-score десирабилити)."""
        br = self.runner.branches[branch_id]
        for resp in weights:
            if resp not in (br.goal or {}):
                raise KeyError(f"'{resp}' не цель ветки '{branch_id}' "
                               f"(вес можно менять только у цели).")

        def _mut():
            for resp, w in weights.items():
                br.goal[resp] = replace(br.goal[resp], weight=float(w))

        return self._apply("set_weights", branch_id, None, _mut)

    # -- §4 ярус-1: форма десирабилити / TARGET / +цель над откликом ---
    def set_desirability(self, branch_id: str, response: str,
                         spec: DesirabilitySpec) -> Dict[str, Any]:
        """Задать/заменить десирабилити-спеку отклика (форма/TARGET; +цель).

        Если отклика ещё не было в goal — это +цель над ИЗМЕРЯЕМЫМ откликом
        (роль становится OPTIMIZED). Отклик обязан быть свойством оракула.
        """
        if response not in self.runner.property_names:
            raise KeyError(f"Отклик '{response}' не среди свойств оракула "
                           f"{list(self.runner.property_names)}.")
        br = self.runner.branches[branch_id]

        def _mut():
            br.goal[response] = spec

        return self._apply("set_desirability", branch_id, response, _mut)

    # -- §4 ярус-1: удалить цель --------------------------------------
    def delete_goal(self, branch_id: str, response: str) -> Dict[str, Any]:
        """Удалить цель из ветки (нога выпадает; история цела). Запрещено удалять
        ПОСЛЕДНЮЮ цель — ветке нужен объектив (иначе re-score/argmax не определены).
        """
        br = self.runner.branches[branch_id]
        if response not in (br.goal or {}):
            raise KeyError(f"'{response}' не цель ветки '{branch_id}'.")
        if len(br.goal) <= 1:
            raise ValueError("Нельзя удалить последнюю цель ветки — объектив "
                             "должен существовать (смените цель вместо удаления).")

        def _mut():
            del br.goal[response]

        return self._apply("delete_goal", branch_id, response, _mut)

    # -- iter43 (§43.2/§43.1): вероятностные ограничения ветки ---------
    def set_chance(self, branch_id: str,
                   constraints: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """iter43: задать/снять вероятностные ограничения ветки (обратимо, §7).

        ``constraints`` — ``{свойство: ChanceConstraint}``; ``None``/пусто снимает
        все. Ограничение — НЕ цель (это множитель ``clip(p/(1−α),0,1)`` к
        d_overall), поэтому ``goal`` и роли откликов НЕ меняются, а измеренный
        ``d_best`` остаётся тем же: эффект виден в argmax (``x_opt``/
        ``recommendation_shift``) и в ``binding_report``. Валидация имён — в
        :meth:`MixtureProcessRunner.set_branch_chance` (A0.6).
        """
        if branch_id not in self.runner.branches:
            raise KeyError(f"Нет ветки '{branch_id}'.")

        def _mut():
            self.runner.set_branch_chance(branch_id, constraints)

        return self._apply("set_chance", branch_id, None, _mut)


    # -- §5: смена роли (ветка × отклик), per-branch -------------------
    def switch_role(self, branch_id: str, response: str, to_role: str, *,
                    spec: Optional[DesirabilitySpec] = None) -> Dict[str, Any]:
        """Сменить роль ``response`` в ветке (§5) — переключает денежный канал ρ.

        Допустимы переходы между ``OPTIMIZED`` и ``PRICE_INPUT`` (REFERENCE —
        backlog). Предусловие: отклик — ρ ценовой ноги ветки (``feeds_price``),
        иначе денежного канала нет и переключать нечего (сначала задайте цену
        через ``set_branch_cost``). Переход:

          * ``PRICE_INPUT → OPTIMIZED`` — добавить отклик в goal (нужен ``spec``);
            канал ρ ZEROED (И-5/Гр-1);
          * ``OPTIMIZED → PRICE_INPUT`` — убрать отклик из goal (остаётся ρ
            ценовой ноги); канал ρ ALIVE.

        Атомарно в пределах ветки (Тр-5.4); другие ветки не затронуты (Гр-3).
        """
        if to_role not in SWITCHABLE_ROLES:
            raise ValueError(f"Сменить роль можно только между "
                             f"{SWITCHABLE_ROLES} (REFERENCE — backlog §10).")
        if branch_id not in self.runner.branches:
            raise KeyError(f"Нет ветки '{branch_id}'.")
        pcfg = branch_price_config(self.runner, branch_id)
        if pcfg is None or pcfg["rho_property"] != response:
            raise ValueError(
                f"'{response}' не ρ ценовой ноги ветки '{branch_id}': денежного "
                f"канала нет, переключать роль нечем. Сначала задайте цену "
                f"(set_branch_cost с rho_property='{response}').")
        role_now = self.runner.response_role(branch_id, response)
        if role_now == to_role:
            raise ValueError(f"Отклик '{response}' уже в роли '{to_role}'.")
        br = self.runner.branches[branch_id]

        if to_role == ROLE_OPTIMIZED:
            if spec is None:
                raise ValueError(
                    "Переход PRICE_INPUT→OPTIMIZED требует DesirabilitySpec "
                    "(вид/диапазон/вес цели для этого отклика).")

            def _mut():
                br.goal[response] = spec
        else:  # ROLE_PRICE_INPUT — убрать из goal, ρ остаётся ценовой ногой
            def _mut():
                br.goal.pop(response, None)

        return self._apply("switch_role", branch_id, response, _mut)

    # -- undo (§7) ----------------------------------------------------
    def can_undo(self) -> bool:
        return bool(self._undo)

    def undo(self) -> Dict[str, Any]:
        """Откатить последнюю обратимую мутацию (§7). Откатывает ИНТЕРПРЕТАЦИЮ
        (роль/веса/форму/цель), НЕ измеренную правду. Если стек пуст (дно =
        последний снятый раунд) — :class:`IndexError`."""
        if not self._undo:
            raise IndexError("Стек undo пуст: дно — последний снятый раунд "
                             "(измеренную правду откатить нельзя, И-1).")
        entry = self._undo.pop()
        bid = entry["branch_id"]
        self._restore(bid, entry["snap"])
        self._rescore(bid)
        return {
            "op": "undo", "undone": entry["op"], "branch_id": bid,
            "price_channel_suppressed":
                bool(self.runner.price_channel_suppressed(bid)),
            "d_best": float(self.runner.branches[bid].d_best),
            "undo_available": bool(self._undo),
        }

    # -- прогон раунда: ОБНУЛЯЕТ undo-стек (Тр-7.2/7.3) ----------------
    def run_round(self, branch_id: str, **kw) -> Dict[str, Any]:
        """Прогнать раунд ветки и ЗАПЕЧАТАТЬ дно undo: измеренная правда
        неоткатываема (И-1), стек обратимых настроек обнуляется (Тр-7.2/7.3)."""
        out = self.runner.run_branch_round(branch_id, **kw)
        self._undo.clear()
        return out

    def run_portfolio_round(self, total_slots: int, **kw) -> Dict[str, Any]:
        """Портфельный раунд (арбитр бюджета) + запечатывание дна undo."""
        out = self.runner.run_portfolio_round(total_slots, **kw)
        self._undo.clear()
        return out

    # -- §17.2 (Ш1) ручной оракул: предложить (read-only) → зафиксировать Y --
    def propose_points(self, branch_id: str, n_points: int = 2,
                       **kw) -> Any:
        """§17.2: предложить точки ветки БЕЗ измерения (read-only, база не меняется).

        Тонкий проброс в :meth:`MixtureProcessRunner.propose_points`. Ни общая база
        (``runner.points``), ни undo-стек НЕ трогаются: это лишь предложение
        кандидатов, которое пользователь затем измеряет и фиксирует через
        :meth:`commit_measured` (первая половина ручного цикла, A0.6).
        """
        return self.runner.propose_points(branch_id, n_points=n_points, **kw)

    def commit_measured(self, branch_id: str, X: Any, Y: Any, *,
                        covariates: Optional[Any] = None,
                        missing_reasons: Optional[Any] = None,
                        notes: Optional[Any] = None,
                        material_lots: Optional[Any] = None
                        ) -> Dict[str, Any]:
        """§17.2: зафиксировать ВНЕСЁННЫЕ Y предложенных точек ветки.

        Доливает измеренные точки в ОБЩУЮ базу (origin=branch:{id}, И-1) через
        :meth:`MixtureProcessRunner.commit_measured` и ЗАПЕЧАТЫВАЕТ дно undo:
        измеренная правда откату не подлежит (как :meth:`run_round`, Тр-7.2/7.3).
        Вторая половина ручного цикла «предложить → зафиксировать Y».
        ``covariates`` (P3.1) — необязательная per-point телеметрия прогона.
        ``missing_reasons`` (iter98) — причины непроведённых измерений (NaN в Y).
        ``notes`` / ``material_lots`` (iter110) — паспорт точек.
        """
        out = self.runner.commit_measured(branch_id, X, Y,
                                          covariates=covariates,
                                          missing_reasons=missing_reasons,
                                          notes=notes,
                                          material_lots=material_lots)
        self._undo.clear()
        return out

    # -- §17.4 (Ш3) ручной СТАРТОВЫЙ оракул: предложить seed → зафиксировать Y --
    def propose_seed(self, n: int = 12, **kw) -> Any:
        """§17.4: предложить стартовый seed-дизайн БЕЗ измерения (read-only).

        Проброс в :meth:`MixtureProcessRunner.propose_seed`. Первая половина
        ручного стартового цикла (ветки ещё нет): база и undo-стек не трогаются.
        """
        return self.runner.propose_seed(n, **kw)

    def commit_seed(self, X: Any, Y: Any, *,
                    covariates: Optional[Any] = None,
                    missing_reasons: Optional[Any] = None,
                    notes: Optional[Any] = None,
                    material_lots: Optional[Any] = None) -> Dict[str, Any]:
        """§17.4: зафиксировать ВНЕСЁННЫЕ Y стартового seed-дизайна.

        Проброс в :meth:`MixtureProcessRunner.commit_seed`: точки в ОБЩУЮ базу
        (origin "seed", И-1), суррогаты обучаются. Стартовые измерения — правда,
        поэтому дно undo запечатывается (как :meth:`commit_measured`).
        ``covariates`` (P3.1) — необязательная per-point телеметрия прогона.
        ``missing_reasons`` (iter98) — причины непроведённых измерений (NaN в Y).
        ``notes`` / ``material_lots`` (iter110) — паспорт точек.
        """
        out = self.runner.commit_seed(X, Y, covariates=covariates,
                                      missing_reasons=missing_reasons,
                                      notes=notes,
                                      material_lots=material_lots)
        self._undo.clear()
        return out

    # -- iter98: пометить измерение точки как НЕ ПРОВЕДЁННОЕ (с причиной) -----
    def mark_unmeasured_point(self, point_index: int,
                              reasons: Dict[str, str]) -> Dict[str, Any]:
        """iter98: перевести отклики точки в «не измерено» с причиной.

        Проброс в :meth:`MixtureProcessRunner.mark_unmeasured`. Меняет
        измеренную правду (значение → MISSING), поэтому — как
        :meth:`correct_measured_point`: все ветки переоцениваются, дно undo
        запечатывается.
        """
        out = self.runner.mark_unmeasured(point_index, reasons)
        for bid in list(getattr(self.runner, "branches", {}) or {}):
            self._rescore(bid)
        self._undo.clear()
        return out

    # -- iter104 (§16.2.1.5): проектный гейт измеримости + область обучения --
    def set_project_gate(self, response: Optional[str],
                         threshold: float = 0.0,
                         direction: str = "ge") -> Dict[str, Any]:
        """iter104: объявить/снять ГЕЙТ ИЗМЕРИМОСТИ ПРОЕКТА.

        Проброс в :meth:`MixtureProcessRunner.set_project_gate`. Проектный
        уровень (физика кампании, не намерение ветки), поэтому undo-стек
        веток не трогается. Объявление гейта переводит область обучения
        гейт-отклика на историю и переобучает модели — возвращает, что
        именно изменилось, чтобы UI сказал об этом прямо (A0.6).
        """
        r = self.runner
        scope_before = (r.training_scope(response)
                        if response is not None else None)
        r.set_project_gate(response, threshold, direction)
        gate = r.project_gate()
        return {
            "op": "set_project_gate",
            "gate": gate,
            "scope_before": scope_before,
            "scope_after": (r.training_scope(response)
                            if response is not None else None),
            "surrogate_fitted": bool(response is not None
                                     and response in r.surrogates),
            "coverage": (r.surrogate_coverage().get(response)
                         if response is not None else None),
        }

    def set_training_scope(self, response: str, scope: str) -> Dict[str, Any]:
        """iter104: задать область обучения суррогата отклика (``active`` /
        ``history``). Проброс в :meth:`MixtureProcessRunner.set_training_scope`
        (там валидация и переобучение). Проектный уровень — undo веток не
        трогается; ветки переоцениваются НЕ нужно: ``d_best`` считается по
        измеренным точкам активного пула, который от области обучения не
        зависит."""
        r = self.runner
        before = r.training_scope(response)
        r.set_training_scope(response, scope)
        return {"op": "set_training_scope", "response": str(response),
                "scope_before": before, "scope_after": r.training_scope(response),
                "coverage": r.surrogate_coverage().get(response)}

    def training_scope_diagnostics(self, response: str) -> Dict[str, Any]:
        """iter104: read-only LOO-сравнение областей обучения отклика
        (:meth:`MixtureProcessRunner.training_scope_diagnostics`)."""
        return self.runner.training_scope_diagnostics(response)

    def set_branch_gate(self, branch_id: str, response: Optional[str],
                        threshold: float = 0.0,
                        direction: str = "ge") -> Dict[str, Any]:
        """iter104 (UI 2.1): задать/снять гейт измеримости ВЕТКИ (обратимо, §7).

        Гейт ветки — намерение ветки (как chance-ограничение iter43): не
        цель, ``goal``/роли не меняются, измеренный ``d_best`` тот же; эффект
        — в explore-члене acquisition (iter100). Валидация — в
        :meth:`MixtureProcessRunner.set_branch_gate`. Побочный эффект
        объявления гейта (область обучения гейт-отклика → история) —
        проектный и откату НЕ подлежит: это факт о физике, а не намерение.
        """
        if branch_id not in self.runner.branches:
            raise KeyError(f"Нет ветки '{branch_id}'.")

        def _mut():
            self.runner.set_branch_gate(branch_id, response, threshold,
                                        direction)

        out = self._apply("set_branch_gate", branch_id, None, _mut)
        out["gate"] = self.runner.effective_branch_gate(branch_id)
        return out

    # -- P3.1 (UI_REVISION_SPEC): ковариаты базы (телеметрия при точке) -------
    def set_point_covariates(self, point_index: int,
                             values: Dict[str, Any]) -> Dict[str, Any]:
        """P3.1: записать/исправить ковариаты точки общей базы.

        Тонкий проброс в :meth:`MixtureProcessRunner.set_point_covariates`.
        Ковариаты — телеметрия прогона (столбцы базы, НЕ Y модели): суррогаты
        и оценки веток от них не зависят, поэтому undo-стек интерпретации НЕ
        трогается (в отличие от :meth:`correct_measured_point`, где меняется
        измеренная правда и все ветки переоцениваются)."""
        return self.runner.set_point_covariates(point_index, values)

    # -- §17.2.1 КОРРЕКЦИЯ ошибки ввода измеренных Y (правка опечатки) --------
    def correct_measured_point(self, point_index: int,
                               values: Dict[str, float]) -> Dict[str, Any]:
        """§17.2.1: исправить ошибку ВВОДА измеренных откликов точки общей базы.

        Тонкий проброс в :meth:`MixtureProcessRunner.correct_measured` (правится ТОЛЬКО ошибочно внесённое значение; координаты, происхождение и номер опыта сохраняются, И-1). После правки все ветки ПЕРЕОЦЕНИВАЮТСЯ (``_rescore``), дно undo ЗАПЕЧАТЫВАЕТСЯ (Тр-7.2/7.3)."""
        out = self.runner.correct_measured(point_index, values)
        for bid in list(getattr(self.runner, "branches", {}) or {}):
            self._rescore(bid)
        self._undo.clear()
        return out

    # -- iter110: паспорт точки и многопродуктовые ветки ----------------------
    def set_point_note(self, point_index: int,
                       note: Optional[str]) -> Dict[str, Any]:
        """iter110: записать/очистить заметку оператора по точке."""
        return self.runner.set_point_note(point_index, note)

    def set_point_material_lots(self, point_index: int,
                                lots: Optional[Dict[str, str]]) -> Dict[str, Any]:
        """iter110: записать/уточнить per-point снимок лотов сырья."""
        return self.runner.set_point_material_lots(point_index, lots)

    def exclude_point_response(self, point_index: int, response: str,
                               reason: str) -> Dict[str, Any]:
        """iter110: мягко исключить выброс (сырое Y сохраняется), пересчитать ветки."""
        out = self.runner.exclude_response(point_index, response, reason)
        for bid in list(getattr(self.runner, "branches", {}) or {}):
            self._rescore(bid)
        self._undo.clear()
        return out

    def include_point_response(self, point_index: int,
                               response: str) -> Dict[str, Any]:
        """iter110: вернуть мягко исключённую ячейку в обучение и пересчитать ветки."""
        out = self.runner.include_response(point_index, response)
        for bid in list(getattr(self.runner, "branches", {}) or {}):
            self._rescore(bid)
        self._undo.clear()
        return out

    def set_branch_region(self, branch_id: str,
                          bounds: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """iter110: задать/снять субобласть ветки в физике (обратимо через undo)."""
        if branch_id not in self.runner.branches:
            raise KeyError(f"Нет ветки '{branch_id}'.")

        def _mut():
            self.runner.set_branch_region(branch_id, bounds)

        out = self._apply("set_branch_region", branch_id, None, _mut)
        br = self.runner.branches[branch_id]
        out["region_bounds"] = (dict(br.region_bounds)
                                if br.region_bounds is not None else None)
        return out

    def update_branch_meta(self, branch_id: str, *,
                           name: Optional[str] = None,
                           description: Optional[str] = None,
                           tags: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        """iter110: обновить карточку продукта ветки (имя, описание, теги)."""
        br = self.runner.update_branch_meta(
            branch_id, name=name, description=description, tags=tags)
        return {"op": "update_branch_meta", "branch_id": branch_id,
                "name": br.name, "description": br.description,
                "tags": list(br.tags)}

    # -- iter111: Output Warping (проектный уровень) --------------------------
    def set_response_transform(self, response: str, kind: Optional[str],
                               **params: Any) -> Dict[str, Any]:
        """iter111: задать/снять трансформацию отклика (none/log/yeo_johnson/logit)."""
        return self.runner.set_response_transform(response, kind, **params)

    def compare_response_transforms(
        self, response: str,
        candidates: Optional[Sequence[Any]] = None, *,
        n_splits: int = 5, seed: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """iter111: read-only K-fold CV сравнение output warping для отклика."""
        return self.runner.compare_response_transforms(
            response, candidates=candidates, n_splits=n_splits, seed=seed)

    # -- §17.5 (Ш4) РУЧНОЕ создание ветки: мультицель + роли + ценовая нога --
    def _default_rho_goal_spec(self, rho: str) -> DesirabilitySpec:
        """iter75: дефолтная цель ``min`` по ρ, когда проект объявил её целевой.

        Диапазон берём из ИЗМЕРЕННЫХ значений ρ в общей базе (``[min, max]``
        измеренного столбца): desirability нужна монотонная шкала, и честный
        масштаб — тот, что уже увиден в опытах. Если ρ ещё не измерена (база
        пуста или ρ введена позже, §13.7 MISSING), диапазон объявить неоткуда —
        отдаём ``[0, 1]`` как ЯВНО условный: пользователь правит low/high в
        редакторе целей, а `validate_branch_ready` всё равно не пустит ветку в
        пересчёт без измерений (READINESS_UNMEASURED_GOAL).
        """
        lo, hi = 0.0, 1.0
        idx = getattr(self.runner, "prop_index", {}).get(rho)
        Y = getattr(self.runner, "Y", None)
        if idx is not None and Y is not None and len(Y):
            col = np.asarray(Y, float)[:, int(idx)]
            col = col[np.isfinite(col)]
            if col.size and float(col.max()) > float(col.min()):
                lo, hi = float(col.min()), float(col.max())
        return DesirabilitySpec("min", low=lo, high=hi, weight=1.0)

    def create_branch(self, name: str,
                      goals: Dict[str, DesirabilitySpec], *,
                      branch_id: Optional[str] = None,
                      budget: int = 10, satisfy_at: float = 0.9,
                      price_fn: Optional[Any] = None,
                      cost_spec: Optional[DesirabilitySpec] = None,
                      rho_property: Optional[str] = None,
                      cost_name: str = "price",
                      volume: Optional[float] = None,
                      cost_exp: Optional[float] = None,
                      horizon: Optional[float] = None,
                      sampling_groups: Optional[Any] = None,
                      gate: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """§17.5 (Ш4): ВРУЧНУЮ создать ветку на ОБЩЕМ пуле — цели + опц. ценовая нога.

        ``gate`` (iter104, UI 2.1) — собственный гейт измеримости ветки
        ``{"response", "threshold", "direction"}`` (см.
        :meth:`MixtureProcessRunner.set_branch_gate`); ``None`` — ветка
        наследует проектный гейт, если он объявлен
        (:meth:`MixtureProcessRunner.effective_branch_gate`). Валидация — в
        сеттере, ДО ``_rescore``; неверный гейт — ветка не создаётся вовсе
        (иначе осталась бы ветка без объявленного человеком гейта, A0.6).

        Замена авто-M7 (§17.0): пользователь сам объявляет намерение ветки —
        НЕСКОЛЬКО целей (``goals``: отклик → DesirabilitySpec, мультицель §16.3),
        роли выводятся из намерения ядром (цель ⇒ OPTIMIZED, ρ ценовой ноги без
        цели ⇒ PRICE_INPUT). Ценовая нога опциональна: если задан ``price_fn``, то
        ОБЯЗАТЕЛЬНЫ ``cost_spec`` и ``rho_property`` — иначе отказ (§17.3, A0.6: не
        собираем неполную цену молча). ``volume``/``cost_exp``/``horizon`` — экономика
        ветки для §4-стопа/§6-триады (необязательна). Модель физики общая (канон
        §5/§12): своей модели у ветки нет. После создания ветка переоценивается по
        ТЕКУЩЕЙ измеренной базе (``_rescore``); дно undo запечатывается — структурная
        веха, как раунд (Тр-7.2/7.3).
        """
        if not goals:
            raise ValueError("Ветке нужен хотя бы один объектив: задайте минимум "
                             "одну цель (отклик → desirability, §17.3).")
        unknown = set(goals) - set(self.runner.property_names)
        if unknown:
            raise KeyError(f"Цели ссылаются на неизвестные свойства {sorted(unknown)} "
                           f"(есть: {list(self.runner.property_names)}).")
        # iter104: гейт валидируем ДО add_branch — сеттер требует ветку, а
        # неверный гейт не должен оставить после себя созданную ветку.
        if gate is not None:
            g_resp = str(gate.get("response", ""))
            g_dir = str(gate.get("direction", "ge"))
            if g_resp not in self.runner.property_names:
                raise KeyError(f"Гейт '{g_resp}' не среди свойств оракула "
                               f"{list(self.runner.property_names)}.")
            if g_dir not in ("ge", "le"):
                raise ValueError(f"direction гейта: 'ge' | 'le', дано '{g_dir}'.")
        # iter75: экономика — атрибут ПРОЕКТА (ρ + цены сырья), ветка её
        # НАСЛЕДУЕТ. Если ветке не передали свою ногу, а проект экономику
        # объявил — собираем ногу из проектных ρ/цен: одно и то же сырьё не
        # может стоить разное в разных ветках одной кампании. cost_spec ветка
        # задаёт сама (порог себестоимости — её намерение, не факт проекта);
        # без порога наследование невозможно — это НЕ ошибка, ветка просто
        # остаётся технической (ceil цены не объявлен).
        inherited_price = False
        if price_fn is None and cost_spec is not None \
                and getattr(self.runner, "economics_enabled", False) \
                and getattr(self.runner, "rho_property", ""):
            prices = self.runner.project_price_vector()
            if prices:
                price_fn = cs.linear_price_fn(prices)
                rho_property = rho_property or self.runner.rho_property
                inherited_price = True

        has_price = price_fn is not None
        if has_price:
            if cost_spec is None or not rho_property:
                raise ValueError(
                    "Ценовая нога неполна (§17.3): при заданном price_fn нужны и "
                    "cost_spec (desirability цены), и rho_property (ρ-отклик).")
            if rho_property not in self.runner.property_names:
                raise KeyError(
                    f"ρ-свойство '{rho_property}' не среди свойств оракула "
                    f"{list(self.runner.property_names)}.")

        # iter75: если проект объявил ρ ЦЕЛЕВЫМ параметром (rho_default_role =
        # OPTIMIZED) и вызывающий не задал цель по ρ сам — добавляем её здесь,
        # ДО add_branch: роль выводится ядром из goal, значит цель обязана быть
        # в намерении ветки с рождения (иначе первый _rescore посчитал бы ρ
        # входом цены, и денежный канал не занулился бы, И-5). Спека цели по ρ —
        # min по измеренному разбросу: конкретные low/high задаёт пользователь
        # в редакторе целей, здесь нужен корректный ПО ЗНАКУ дефолт.
        goals = dict(goals)
        rho_goal_auto = False
        if has_price and str(getattr(self.runner, "rho_default_role", "")) \
                == ROLE_OPTIMIZED and rho_property not in goals:
            goals[str(rho_property)] = self._default_rho_goal_spec(
                str(rho_property))
            rho_goal_auto = True

        # iter31: группы сэмплирования — часть намерения ветки (None →
        # наследовать проектные); валидация имён — в add_branch (A0.6).
        br = self.runner.add_branch(name, dict(goals), budget=int(budget),
                                    satisfy_at=float(satisfy_at),
                                    branch_id=branch_id,
                                    sampling_groups=sampling_groups)
        if has_price:
            self.runner.set_branch_cost(br.id, price_fn, cost_spec,
                                        rho_property=str(rho_property),
                                        cost_name=str(cost_name))
        if volume is not None:
            br.volume = float(volume)
        if cost_exp is not None:
            br.cost_exp = float(cost_exp)
        if horizon is not None:
            br.horizon = float(horizon)
        if gate is not None:
            self.runner.set_branch_gate(br.id, str(gate["response"]),
                                        float(gate.get("threshold", 0.0)),
                                        str(gate.get("direction", "ge")))

        # переоценка под ТЕКУЩУЮ измеренную базу (если seed уже снят)
        self._rescore(br.id)
        # структурная веха: обратимая интерпретация до создания не откатывается.
        self._undo.clear()
        return {
            "op": "create_branch",
            "branch_id": br.id,
            "branch_name": br.name,
            "n_goals": len(br.goal or {}),
            # iter104: действующий гейт (собственный / проектный / нет)
            "gate": self.runner.effective_branch_gate(br.id),
            "has_price_leg": has_price,
            # iter75: откуда взялась цена (проектная экономика или своя нога
            # ветки) и добавлена ли цель по ρ автоматически — UI обязан это
            # показать, иначе пользователь не поймёт, почему у ветки есть цена,
            # которую он не вводил (A0.6).
            "price_leg_inherited": bool(inherited_price),
            "rho_goal_auto": bool(rho_goal_auto),
            "rho_property": (str(rho_property) if has_price else None),
            "price_channel_suppressed":
                bool(self.runner.price_channel_suppressed(br.id)),
            "d_best": float(br.d_best),
        }

    # ------------------------------------------------------------------
    # §16.2 — Фасад эволюции схемы кампании (штатная операция живого проекта)


    #
    # Тонкая обёртка над runner.augment_phase_*/move_region/evolve_schema:
    # выводит эволюцию схемы (добавление компонента смеси / процесс-переменной /
    # отклика, движение границ) в ЯВНЫЙ контракт кампании (ТЗ §16.2) и жёстко
    # требует политику миграции старых точек (A0.6 — миграция НЕ молча). Одна
    # модель физики (канон §5/§12), общая база НЕ урезается (И-1): всё делает
    # ядро; контроллер валидирует и делегирует. Эволюция схемы — структурная
    # веха: как прогон раунда, она ЗАПЕЧАТЫВАЕТ дно undo (обратимая
    # интерпретация до эволюции не откатывается сквозь смену версии, Тр-7.2/7.3).
    # Переменная/компонент обязаны быть объявлены в ПОЛНОЙ схеме проекта — модель
    # «прогрессивного раскрытия» (append совсем новой оси вне ядра, §16.6).
    # ------------------------------------------------------------------
    @staticmethod
    def _require_migration_policy(name: str, migration: Any) -> Dict[str, Any]:
        """A0.6: политика миграции старых точек ОБЯЗАНА быть задана явно.

        Принимает dict одной из политик ``schema_evolution`` (``known_constant``/
        ``unknown``/``recompute``). Молчаливого дефолта нет — добавление
        переменной без явной политики отвергается.
        """
        if not isinstance(migration, dict) or "policy" not in migration:
            raise ValueError(
                f"A0.6: добавление '{name}' требует ЯВНОЙ политики миграции "
                f"старых точек (known_constant(v) / unknown() / recompute(fn)) — "
                f"молчаливой миграции нет.")
        return dict(migration)

    def _declare_or_refuse(self, name: str, *, kind: str,
                           declared: Sequence[str], **decl: Any) -> None:
        """Объявить новую переменную в полной схеме ИЛИ отказать по-старому.

        iter94: состав проекта перестал быть приговором конструктора — новое имя
        дописывается в ПОЛНУЮ схему (``runner.declare_variables``) и дальше
        раскрывается штатным ``augment_phase_*``. Но у кампании с СИНТЕТИЧЕСКОЙ
        истиной (оракул со своей схемой) измерить новую переменную нечем, и там
        сохраняется прежний ``KeyError``: отказ по существу, а не молча неверные
        отклики.
        """
        try:
            self.runner.declare_variables(**decl)
        except ValueError as exc:
            raise KeyError(
                f"{kind} '{name}' не объявлен(а) в проекте {list(declared)} и "
                f"объявить нельзя: {exc}") from exc

    def add_process_var(self, name: str, migration: Dict[str, Any], *,
                        lower: Optional[float] = None,
                        upper: Optional[float] = None) -> Any:
        """§16.2: APPEND process-переменной как ШТАТНАЯ операция кампании (v+1).

        Делегирует ``runner.augment_phase_schema``. ``migration`` обязателен
        (A0.6): политика для старых точек, мерившихся БЕЗ этой оси (обычно
        ``known_constant(baseline)``). ``lower``/``upper`` переопределяют границы
        (иначе — из полной схемы). Общая база не урезается (И-1); версия растёт.
        """
        proc = (list(self.runner._full_proc.names)
                if getattr(self.runner, "_full_proc", None) else [])
        if name not in proc:
            # iter94: ось, не объявленную при рождении проекта, СНАЧАЛА объявляем
            # в полной схеме, а потом раскрываем штатным путём. Прежде здесь был
            # отказ, и единственным способом добавить ось оставалась пересборка
            # проекта — то есть потеря измеренной базы (нарушение И-1).
            if lower is None or upper is None:
                # KeyError (а не ValueError) — прежний контракт «такого имени в
                # проекте нет»: у объявленной оси границы берутся из полной
                # схемы, у НОВОЙ их взять негде, и выдумывать диапазон железа за
                # технолога нельзя.
                raise KeyError(
                    f"Ось '{name}' в проекте не объявлена ({proc}): чтобы ввести "
                    f"НОВУЮ ось, передайте её границы в реальных единицах "
                    f"(lower/upper) — диапазон железа называет технолог.")
            self._declare_or_refuse(name, kind="ось", declared=proc,
                                    process=[(name, float(lower), float(upper))])
            proc = list(self.runner._full_proc.names)
        mig = self._require_migration_policy(name, migration)
        bounds = ({name: (float(lower), float(upper))}
                  if lower is not None and upper is not None else None)
        out = self.runner.augment_phase_schema([name], migration={name: mig},
                                               bounds=bounds)
        self._undo.clear()
        return out

    def add_mixture_component(self, name: str,
                              migration: Optional[Dict[str, Any]] = None, *,
                              lower: Optional[float] = None,
                              upper: Optional[float] = None) -> Any:
        """§16.2: APPEND mixture-компонента как ШТАТНАЯ операция кампании (v+1).

        Делегирует ``runner.augment_phase_mixture``. Σ переопределяется
        (``A+B=1 → A+B+C=1``). Единственная Σ-совместимая политика миграции
        старых точек — ``known_constant(0.0)`` (грань симплекса C=0), поэтому при
        ``migration=None`` берётся именно она; иное отвергается (дефолт — не
        «молчаливый средний», а физически вынужденная грань, §15.0.4).
        """
        mix = (list(self.runner._full_mix.names)
               if getattr(self.runner, "_full_mix", None) else [])
        if name not in mix:
            # iter94: компонент, не объявленный при рождении проекта, СНАЧАЛА
            # объявляем в полной схеме (append в КОНЕЦ — то же правило, что у
            # migrate_point), а потом раскрываем штатным augment. Прежде здесь
            # был отказ, и добавить компонент можно было только пересборкой
            # проекта, то есть потеряв измеренную базу (нарушение И-1).
            self._declare_or_refuse(
                name, kind="компонент", declared=mix,
                mixture=[(name,
                          0.0 if lower is None else float(lower),
                          1.0 if upper is None else float(upper))])
            mix = list(self.runner._full_mix.names)
        if migration is None:
            mig = known_constant(0.0)
        else:
            mig = self._require_migration_policy(name, migration)
            if not (mig.get("policy") == KNOWN_CONSTANT
                    and float(mig.get("value", 1.0)) == 0.0):
                raise ValueError(
                    f"mixture-append '{name}': единственная Σ-совместимая "
                    f"политика — known_constant(0.0) (грань симплекса C=0, "
                    f"§15.0.4); дано {mig}.")
        bounds = ({name: (float(lower), float(upper))}
                  if lower is not None and upper is not None else None)
        out = self.runner.augment_phase_mixture([name], migration={name: mig},
                                                bounds=bounds)
        self._undo.clear()
        return out

    def add_response(self, spec, *, reason: Optional[str] = None) -> Any:
        """§16.2: ввести новый ОТКЛИК в схему (v+1); у старых точек Y[new]=MISSING.

        Две половины ОДНОЙ операции (iter99):
          1. измерительный контур — ``runner.declare_response``: отклик входит в
             ``property_names``/``prop_index``, у каждой снятой точки
             ``Y[new]=MISSING`` с причиной (``reason`` или «введён после опыта»),
             оракул обязан уметь его отдавать (ручной — да; синтетическая истина —
             явный отказ, A0.6). Идёт ПЕРВОЙ: если оракул откажет, схема остаётся
             нетронутой — полусостояние «схема знает, ядро нет» исключено (до
             iter99 фасад делал только шаг 2, и обещанное «у старых точек
             MISSING» не выполнялось: столбца не было ни в Y, ни в UI);
          2. схема — ``evolve_schema(add_responses=…)``: bump версии, change_log.

        Суррогат нового отклика появится, когда накопятся его измерения (учится
        только на измеренных, §13.7). База не урезается (И-1).
        """
        r = self.runner
        if str(spec.name) in list(r.property_names):
            raise ValueError(
                f"Отклик '{spec.name}' уже есть в проекте "
                f"({list(r.property_names)}).")
        r.declare_response(spec.name, reason=reason)
        new = evolve_schema(r.current_schema, add_responses=[spec])
        r.schema_history.add(new)
        r.current_schema = new
        r.current_schema_version = int(new.version)
        self._undo.clear()
        return new

    def remove_response(self, name: str) -> Any:
        """iter105: удалить ОТКЛИК из проекта на ПУСТОЙ базе (v+1).

        Синхронно обновляет измерительный контур (``runner.remove_response`` →
        оракул, ``property_names``, ``prop_index``, ``full_schema``,
        ``_training_scope``, ``_project_gate``, ``_branch_gate``) и схему
        (``evolve_schema(remove_responses=[name])``). На непустой базе —
        явный отказ (И-1).
        """
        r = self.runner
        nm = str(name).strip()
        r.remove_response(nm)
        new = evolve_schema(r.current_schema, remove_responses=[nm])
        r.schema_history.add(new)
        r.current_schema = new
        r.current_schema_version = int(new.version)
        self._undo.clear()
        return new

    def deactivate_variable(self, var: str, *, value: float = 0.0,
                            **kw) -> Any:
        """iter94: ВЫКЛЮЧИТЬ переменную из поиска, не удаляя её из схемы.

        Решение по существу вместо «удаления»: удалить компонент из схемы нельзя
        физически — ``migrate_point`` возвращает для удалённого компонента
        ``None``, то есть КАЖДАЯ старая точка стала бы негодной и измеренная база
        обесценилась бы. Поэтому «убрать компонент» выражается зажимом области в
        точку ``[value, value]`` (для компонента ``value=0`` — грань симплекса):

          * кандидаты плана перестают его варьировать (он больше не ось поиска);
          * анализ откликов не приписывает ему влияния — столбец константен;
          * общая база ЦЕЛА (И-1), точки вне новой области лишь исключаются из
            активного pool и ВОССТАНАВЛИВАЮТСЯ обратным расширением (§15.0.3.3).

        Это region-move: версия схемы НЕ растёт. Обратная операция — обычный
        :meth:`relax_bounds` с прежними границами.
        """
        kw.setdefault("intent", "deactivate")
        v = float(value)
        out = self.runner.move_region({var: (v, v)}, **kw)
        self._undo.clear()
        return out

    def relax_bounds(self, var: str, lower: float, upper: float,
                     **kw) -> Any:
        """§16.2: РАСШИРИТЬ область интереса по ``var`` (region-move, БЕЗ bump).

        Делегирует ``runner.move_region`` (примитив move_bounds классифицирует
        relax/restrict и проверяет симплекс-замкнутость). Это НЕ append-переменной:
        состав схемы тот же, версия не растёт (§15.2.4). hard-граница (A0.5) —
        :class:`RegionMoveError`. История цела; выпавшие точки восстановимы.
        """
        kw.setdefault("intent", "relax")
        out = self.runner.move_region({var: (float(lower), float(upper))}, **kw)
        self._undo.clear()
        return out

    def restrict_bounds(self, var: str, lower: float, upper: float,
                        **kw) -> Any:
        """§16.2: СУЗИТЬ область интереса по ``var`` (region-move, БЕЗ bump).

        Обёртка-близнец :meth:`relax_bounds` (тот же примитив; направление
        движения классифицирует move_bounds). Точки вне новой области легально
        исключаются из активного pool по ``policy`` (дефолт ``exclude``), но
        ОСТАЮТСЯ в истории (И-1). ``policy='error'`` запрещает потерю измеренной точки.
        """
        kw.setdefault("intent", "restrict")
        out = self.runner.move_region({var: (float(lower), float(upper))}, **kw)
        self._undo.clear()
        return out

    # -- §8: spawn ветки с НАСЛЕДОВАНИЕМ ролей -------------------------

    # Дефолт = наследование намерения родителя (валидный XOR копируется ⇒ ребёнок
    # честен by default, Тр-8.1). Наследование НЕ молчаливое: spawn отдаёт
    # обзорную сводку (Тр-8.1а) с пометкой «унаследовано как есть» vs «изменено
    # для ветки» (Тр-8.1б). Новый объектив ПЕРЕБИВАЕТ унаследованную роль
    # (Тр-8.1в): цель над ρ ⇒ ρ в ребёнке OPTIMIZED (канал цены ZEROED, И-5).
    def _merged_child_goal(self, parent_id: str,
                           new_goals: Optional[Dict[str, DesirabilitySpec]]
                           ) -> Dict[str, DesirabilitySpec]:
        """Цель ребёнка = копия цели родителя, перекрытая ``new_goals``."""
        parent = self.runner.branches[parent_id]
        goal = {k: replace(v) for k, v in (parent.goal or {}).items()}
        for resp, spec in (new_goals or {}).items():
            if resp not in self.runner.property_names:
                raise KeyError(f"Отклик '{resp}' не среди свойств оракула "
                               f"{list(self.runner.property_names)}.")
            goal[resp] = spec
        return goal

    def _spawn_summary(self, parent_id: str,
                       merged_goal: Dict[str, DesirabilitySpec],
                       new_goals: Optional[Dict[str, DesirabilitySpec]],
                       inherit_cost: bool) -> Dict[str, Any]:
        """Обзорная сводка ролей будущего ребёнка vs родитель (Тр-8.1а/б/в)."""
        parent_roles = self.runner.branch_roles(parent_id)
        pcfg = branch_price_config(self.runner, parent_id)
        rho = pcfg["rho_property"] if (pcfg and inherit_cost) else None
        child_suppressed = (rho is not None and rho in merged_goal)
        ng = set(new_goals or {})

        rows: List[Dict[str, Any]] = []
        any_changed = False
        for p in self.runner.property_names:
            rp = parent_roles[p]
            if p in merged_goal:
                rc = ROLE_OPTIMIZED
            elif rho is not None and p == rho:
                rc = ROLE_PRICE_INPUT
            else:
                rc = ROLE_REFERENCE
            overridden = p in ng
            role_changed = rp != rc
            if role_changed:
                change = "changed_by_objective"   # Тр-8.1в: объектив перебил роль
                any_changed = True
            elif overridden:
                change = "overridden_same_role"    # тронуто, но роль та же
            else:
                change = "inherited"               # унаследовано как есть
            rows.append({
                "response": p, "role_parent": rp, "role_child": rc,
                "overridden": overridden, "role_changed": role_changed,
                "change": change,
                "money_channel_child": _money_channel(p, rho, child_suppressed),
            })
        return {
            "parent_id": parent_id, "rho_property": rho,
            "inherit_cost": bool(inherit_cost),
            "any_role_changed_by_objective": any_changed,
            "responses": rows,
        }

    def preview_spawn(self, parent_id: str, *,
                      new_goals: Optional[Dict[str, DesirabilitySpec]] = None,
                      inherit_cost: bool = True) -> Dict[str, Any]:
        """Обзорная сводка наследования ролей БЕЗ создания ветки (Тр-8.1а).

        Кладёт перед пользователем, что унаследовано как есть и что перебито
        объективом ветки — для подтверждения «в один клик или правка». Ничего не
        меняет (A0.6)."""
        if parent_id not in self.runner.branches:
            raise KeyError(f"Нет родительской ветки '{parent_id}'.")
        merged = self._merged_child_goal(parent_id, new_goals)
        return self._spawn_summary(parent_id, merged, new_goals, inherit_cost)

    def spawn_branch(self, parent_id: str, child_name: str, *,
                     child_id: Optional[str] = None,
                     new_goals: Optional[Dict[str, DesirabilitySpec]] = None,
                     budget: Optional[int] = None,
                     satisfy_at: Optional[float] = None,
                     inherit_cost: bool = True) -> Dict[str, Any]:
        """Создать ветку-сиблинг на ОБЩЕМ пуле с наследованием ролей (§8).

        Цель = цель родителя, перекрытая ``new_goals`` (приоритет объектива,
        Тр-8.1в); ценовая нога наследуется (``inherit_cost``) — тот же ρ/цена, что
        делает ρ в ребёнке либо PRICE_INPUT (унаследовано), либо OPTIMIZED+ZEROED
        (если новый объектив ввёл цель над ρ). Возвращает ``review``-сводку
        (Тр-8.1а/б). Модель физики общая (канон §5/§12) — отдельной модели у
        ребёнка нет.
        """
        if parent_id not in self.runner.branches:
            raise KeyError(f"Нет родительской ветки '{parent_id}'.")
        parent = self.runner.branches[parent_id]
        merged = self._merged_child_goal(parent_id, new_goals)
        review = self._spawn_summary(parent_id, merged, new_goals, inherit_cost)

        child = self.runner.add_branch(
            child_name, merged,
            budget=int(budget if budget is not None else parent.budget),
            satisfy_at=float(satisfy_at if satisfy_at is not None
                             else parent.satisfy_at),
            branch_id=child_id)
        pcfg = (self.runner._branch_cost.get(parent_id)
                if hasattr(self.runner, "_branch_cost") else None)
        if inherit_cost and pcfg is not None:
            self.runner.set_branch_cost(
                child.id, pcfg["price_fn"], pcfg["cost_spec"],
                rho_property=pcfg["rho_property"], cost_name=pcfg["cost_name"])
        return {
            "op": "spawn", "parent_id": parent_id,
            "child_id": child.id, "child_name": child.name,
            "price_channel_suppressed":
                bool(self.runner.price_channel_suppressed(child.id)),
            "review": review,
        }
