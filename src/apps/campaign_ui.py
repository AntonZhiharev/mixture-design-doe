"""apps/campaign_ui.py — Streamlit-вкладка «Кампания» (ТЗ v1.1, §16/§16.1).

ШАГ 4: тонкий UI поверх :mod:`src.apps.campaign` (ШАГ 1–3). Канон «логика+тест,
потом UI» соблюдён: вся честность живёт в campaign-слое; здесь — только показ и
кнопки. Разделение:

  * ЧИСТЫЕ хелперы (``build_demo_campaign_runner``, ``role_table_dataframe``,
    ``spawn_review_dataframe``, ``goal_editor_dataframe``,
    ``workbench_points_dataframe``) НЕ зовут Streamlit — тестируются напрямую;
  * :func:`render_campaign` рисует вкладку через ``st`` (тест — headless AppTest).

UI работает с :class:`CampaignController` поверх ОТДЕЛЬНОГО
:class:`MixtureProcessRunner` (составная область mixture×process с ρ), который не
смешивается с pipeline-runner-ом M1–M8: это другая модель проекта (канон §5/§12,
одна модель физики на проект). Демо-оракул синтетический и детерминированный —
чтобы вкладку можно было запустить без реальной лаборатории.

A0.6: всё, что меняет состояние (смена роли, spawn, раунд, правка целей), делает
ТОЛЬКО явная кнопка пользователя; роли и денежный канал показываются read-only.
"""
from __future__ import annotations

import json
import math
import warnings
import zlib
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import streamlit as st


from ..core.mass_units import (DEFAULT_MASS_UNIT, MASS_UNIT_NAMES,
                               mass_column_label, mass_from_kg, mass_to_kg,
                               normalize_mass_unit)
from ..core.schema import ModelSpec, ProjectSchema, VariableBlock, is_missing
from ..core.simplex import parts_ranges_to_fraction_bounds
from ..optimize.desirability import (ChanceConstraint, DesirabilitySpec,
                                     hard_threshold_spec)
from ..apps.mixture_process_runner import (
    EXCLUDED_RESPONSES_TAG,
    MATERIAL_LOTS_TAG,
    MixtureProcessRunner,
    POINT_NOTE_TAG,
    SCOPE_ACTIVE,
    SCOPE_HISTORY,
)

from ..apps import campaign as cv
from ..apps import campaign_screening as csx
from ..apps import campaign_state as cs
from ..apps import workspace as wsx

# iter73: ЧИСТЫЕ подписи состояния ассистента/проекта (без Streamlit) — один
# источник формулировок для дока и для закладки «Старт».
from ..assistant import views as ai_views

from ..design.branches import ROLE_OPTIMIZED, ROLE_PRICE_INPUT
from ..design.blocking import blocking_diagnostics
from ..design.levels import levels_caption
from ..design.linked_axes import links_caption
from ..design.phr_sampler import PhrSpec, premix_required




# ----------------------------------------------------------------------
# Синтетический детерминированный оракул демо-кампании (без лаборатории)
# ----------------------------------------------------------------------
_DEMO_PRICE = {"A": 95.0, "B": 200.0, "C": 23.0}   # ₽/кг состава (известны)


class _DemoOracle:
    """Оракул демо: 3 свойства от составных координат ``[A,B,C,T,P]``.

    ``rho`` (плотность) — полноценный отклик (множитель цены изделия, §3); цена
    состава детерминирована (:func:`demo_price_fn`). Линейно-разнообразные функции
    достаточно богаты, чтобы роли/каналы было видно, и дёшевы для GP-фита.
    """

    property_names = ["strength", "gloss", "rho"]

    def evaluate(self, Xc) -> np.ndarray:
        Xc = np.atleast_2d(np.asarray(Xc, float))
        A, B, C = Xc[:, 0], Xc[:, 1], Xc[:, 2]
        T = Xc[:, 3] if Xc.shape[1] > 3 else np.zeros(len(Xc))
        P = Xc[:, 4] if Xc.shape[1] > 4 else np.zeros(len(Xc))
        strength = 6.0 * A + 5.0 * B + 4.0 * C + 3.0 * T
        gloss = 3.0 * A + 6.0 * B + 5.0 * C + 4.0 * P
        rho = 0.8 * A + 1.0 * B + 1.4 * C
        return np.column_stack([strength, gloss, rho])


def demo_price_fn(Xc) -> np.ndarray:
    """Цена состава ₽/кг = доли·цены компонентов (детерминирована, без процесса)."""
    Xc = np.atleast_2d(np.asarray(Xc, float))
    w = np.array([_DEMO_PRICE["A"], _DEMO_PRICE["B"], _DEMO_PRICE["C"]], float)
    return Xc[:, :3] @ w


def build_demo_campaign_runner(*, seed: int = 7, n_seed: int = 14
                               ) -> MixtureProcessRunner:
    """Собрать демо-кампанию: runner + общий пул + две КОНТРАСТНЫЕ ветки.

    Контраст под И-5/Гр-1 (виден в UI сразу):
      * ``premium`` — ρ НЕ цель, питает цену ⇒ роль PRICE_INPUT (канал ALIVE);
      * ``rho_focus`` — ρ в цели (min) И питает цену ⇒ роль OPTIMIZED (канал
        ZEROED): денежная нога занулена, двойной счёт δρ убран.
    Обе ветки имеют экономику (V/c_exp/H), чтобы объяснение §16.1 показывало ₽.
    """
    mix = VariableBlock.mixture(["A", "B", "C"])
    proc = VariableBlock.process(["T", "P"], lower=[0.0, 0.0], upper=[1.0, 1.0])
    model = ModelSpec(cross_level="full-cross", mixture_order="quadratic",
                      process_order="quadratic")
    schema = ProjectSchema.mixture_process(mix, proc, model=model)
    runner = MixtureProcessRunner(schema, _DemoOracle(),
                                  baseline=[1 / 3, 1 / 3, 1 / 3, 0.5, 0.5],
                                  seed=int(seed), n_restarts=2)
    runner.seed_initial(n=int(n_seed), seed=int(seed))

    price_spec = DesirabilitySpec("min", low=0.0, high=300.0, weight=0.5)
    runner.add_branch(
        "premium", {"strength": DesirabilitySpec("max", low=2.0, high=12.0),
                    "gloss": DesirabilitySpec("max", low=1.0, high=13.0)},
        budget=20, satisfy_at=1.1, branch_id="premium")
    runner.set_branch_cost("premium", demo_price_fn, price_spec,
                           rho_property="rho")
    runner.add_branch(
        "rho_focus", {"strength": DesirabilitySpec("max", low=2.0, high=12.0),
                      "rho": DesirabilitySpec("min", low=0.5, high=1.5)},
        budget=20, satisfy_at=1.1, branch_id="rho_focus")
    runner.set_branch_cost("rho_focus", demo_price_fn, price_spec,
                           rho_property="rho")
    for bid in ("premium", "rho_focus"):
        b = runner.branches[bid]
        b.volume, b.cost_exp, b.horizon = 1.0e4, 1.0e-3, 100.0
    return runner


# ----------------------------------------------------------------------
# §17.4 (Ш3b) — РЕАЛЬНЫЙ сетап: ручной оракул + сборка раннера из формы
# ----------------------------------------------------------------------
class ManualOracle:
    """Оракул РУЧНОГО сетапа (§17.4): несёт имена свойств; истинные Y — от пользователя.

    Реальная лаборатория меряет ВНЕ системы, поэтому :meth:`evaluate` НЕ выдаёт
    себя за настоящую истину — это лишь ДЕТЕРМИНИРОВАННЫЙ демо-генератор для кнопки
    «Заполнить тестовыми» (прогоны без лаборатории). Коэффициенты стабильно
    выводятся из имени свойства (``crc32`` — воспроизводимо между процессами), но
    это синтетика: реальные отклики всегда вносит пользователь (``commit_seed`` /
    ``commit_measured``, A0.6). ``evaluate`` принимает ПОЛНЫЙ составной вектор
    ``Xc`` (n×dim) — как того требует контракт раннера.
    """

    def __init__(self, property_names: Sequence[str]):
        self.property_names: List[str] = list(property_names)

    def declare_response(self, name: str) -> None:
        """iter99: протокол ввода нового отклика посреди кампании.

        Ручной оракул размерность откликов не фиксирует — истину вносит человек,
        поэтому новое имя просто дописывается в конец ``property_names`` (порядок
        столбцов Y старых точек не меняется). Синтетические истины этот метод
        НЕ реализуют, и :meth:`MixtureProcessRunner.declare_response` отказывает
        им явно (A0.6).
        """
        nm = str(name).strip()
        if not nm:
            raise ValueError("Имя отклика пустое.")
        if nm in self.property_names:
            raise ValueError(f"Отклик '{nm}' уже есть у оракула.")
        self.property_names.append(nm)

    def remove_response(self, name: str) -> None:
        """iter105: удалить отклик из ручного оракула (на пустой базе)."""
        nm = str(name).strip()
        if nm not in self.property_names:
            raise KeyError(f"Отклика '{nm}' нет у оракула ({self.property_names}).")
        if len(self.property_names) <= 1:
            raise ValueError("Нельзя удалить последний отклик проекта.")
        self.property_names = [p for p in self.property_names if p != nm]

    def evaluate(self, Xc) -> np.ndarray:
        Xc = np.atleast_2d(np.asarray(Xc, float))
        n, dim = Xc.shape
        cols: List[np.ndarray] = []
        for name in self.property_names:
            rng = np.random.default_rng(zlib.crc32(str(name).encode("utf-8")))
            w = rng.uniform(0.5, 2.0, size=dim)
            b = float(rng.uniform(0.0, 1.0))
            cols.append(Xc @ w + b)
        return np.column_stack(cols) if cols else np.empty((n, 0), float)


def is_manual_campaign(runner) -> bool:
    """True, если истину кампании вносит пользователь (:class:`ManualOracle`).

    P0: для таких кампаний авто-оракульные действия (прогон раунда демо-оракулом)
    скрываются — ``ManualOracle.evaluate`` лишь синтетический демо-генератор, и
    авто-раунд молча записал бы в РЕАЛЬНУЮ базу выдуманные Y (A0.6). Загруженные
    с диска кампании тоже manual (``campaign_state`` реконструирует ManualOracle).
    Чистая (без Streamlit)."""
    return isinstance(getattr(runner, "oracle", None), ManualOracle)


def build_setup_runner(*, mixture_names: Sequence[str],
                       process_names: Sequence[str],
                       process_lower: Sequence[float],
                       process_upper: Sequence[float],
                       response_names: Sequence[str],
                       mixture_lower: Optional[Sequence[float]] = None,
                       mixture_upper: Optional[Sequence[float]] = None,
                       baseline: Optional[Sequence[float]] = None,
                       seed: int = 0, n_restarts: int = 2
                       ) -> MixtureProcessRunner:
    """§17.4: собрать ``MixtureProcessRunner`` РЕАЛЬНОГО сетапа (ручной оракул).

    Составная область — симплекс {mixture} × куб {process} СРАЗУ (процесс-параметры
    с самого старта, §17.4); отклики — имена пользователя. Оракул —
    :class:`ManualOracle` (Y вносится вручную через seed/branch-циклы §17.2/§17.4;
    ``evaluate`` — лишь демо-заполнение). База ПУСТА, суррогатов нет: стартовый
    дизайн предлагается (``propose_seed``) и меряется пользователем
    (``commit_seed``). ``baseline`` по умолчанию — равномерная смесь (1/q) +
    середина каждого процесс-интервала.
    """
    mixture_names = [str(s) for s in mixture_names]
    process_names = [str(s) for s in process_names]
    response_names = [str(s) for s in response_names]
    if not mixture_names:
        raise ValueError("Нужен хотя бы один компонент смеси.")
    if not process_names:
        raise ValueError("Нужен хотя бы один процесс-параметр "
                         "(§17.4: процесс-параметры задаются сразу).")
    if not response_names:
        raise ValueError("Нужен хотя бы один отклик (свойство).")
    pl = [float(v) for v in process_lower]
    pu = [float(v) for v in process_upper]
    if len(pl) != len(process_names) or len(pu) != len(process_names):
        raise ValueError("Число границ процесса не совпадает с числом параметров "
                         f"({len(process_names)}).")
    # iter87: ВЫРОЖДЕННЫЕ границы оси — явный отказ, а не молчаливая сборка.
    # ``VariableBlock`` проверяет только ``lower <= upper``, поэтому «T_head =
    # 0…0» (граница не заполнена) собиралась молча: ось-константа не несёт
    # информации, план по ней ничего не варьирует, а технолог узнавал об этом
    # только по результатам. NaN ловится тем же сравнением (A0.6).
    degenerate = [nm for nm, lo, hi in zip(process_names, pl, pu)
                  if not (float(hi) > float(lo))]
    if degenerate:
        raise ValueError(
            "Границы процесс-осей не заданы (нижняя ≥ верхней): "
            + ", ".join(degenerate)
            + ". Задайте РЕАЛЬНЫЙ рабочий диапазон каждой оси "
              "(например, T_plast = 165…185 °C): ось с нулевым диапазоном — "
              "константа, план по ней ничего не изучает.")

    mix = VariableBlock.mixture(mixture_names, lower=mixture_lower,
                                upper=mixture_upper)
    proc = VariableBlock.process(process_names, lower=pl, upper=pu)
    model = ModelSpec(cross_level="full-cross", mixture_order="quadratic",
                      process_order="quadratic")
    schema = ProjectSchema.mixture_process(mix, proc, model=model)
    oracle = ManualOracle(response_names)
    if baseline is None:
        q = len(mixture_names)
        baseline = [1.0 / q] * q + [(lo + hi) / 2.0 for lo, hi in zip(pl, pu)]
    return MixtureProcessRunner(schema, oracle, baseline=list(baseline),
                                seed=int(seed), n_restarts=int(n_restarts))


def setup_coord_names(runner) -> List[str]:
    """Имена составных координат ТЕКУЩЕЙ схемы: mixture-компоненты + process-оси."""
    sch = runner.current_schema
    return list(sch.mixture_names) + list(sch.process_names)


def process_code_to_real(runner, X):
    """Составной ``X`` (процесс в коде [0,1]) → копия с процесс-осями в РЕАЛЬНЫХ
    единицах (замечание 2). Mixture-доли остаются как есть (они уже физические).

    Кандидаты плана и матрица ``runner.X`` живут в коде [0,1] по каждой
    процесс-оси ТЕКУЩЕЙ схемы; для показа и Excel пользователю нужны
    абсолютные величины (T=150…200 °C, а не 0…1). Денормализация —
    покомпонентная :meth:`VariableBlock.from_code` процесс-блока ТЕКУЩЕЙ схемы.
    Чистая (без Streamlit). iter102: сами ТОЧКИ базы (``DataPoint``) хранят
    физику; эта функция — про код кандидатов/матриц, не про точки."""
    X = np.atleast_2d(np.asarray(X, float)).copy()
    pb = runner.current_schema.process_block()
    q = len(runner.current_schema.mixture_names)
    if pb is not None:
        d = len(pb.names)
        if X.shape[1] >= q + d and d > 0:
            for i in range(len(X)):
                X[i, q:q + d] = pb.from_code(X[i, q:q + d])
    return X


def process_bounds_of(runner) -> Optional[Dict[str, List[float]]]:
    """Границы process-осей ТЕКУЩЕЙ схемы: ``{имя: [lo, hi]}`` или ``None``.

    iter102: снимок границ, при которых сгенерирован незафиксированный план
    (``setup_seed_X`` — код [0,1]). Без него код плана после движения границ
    читался бы под новые границы, и напечатанный в наряде режим T разъехался
    бы с тем, что зафиксирует ``commit_seed``. Чистая (без Streamlit)."""
    pb = runner.current_schema.process_block()
    if pb is None:
        return None
    return {str(n): [float(lo), float(hi)]
            for n, lo, hi in zip(pb.names, pb.lower, pb.upper)}


def recode_seed_plan(X, saved_bounds: Optional[Dict[str, List[float]]],
                     runner) -> Tuple[np.ndarray, int]:
    """Перекодировать код process-осей плана из ``saved_bounds`` в границы
    ТЕКУЩЕЙ схемы, СОХРАНЯЯ физику режима (iter102).

    Возвращает ``(X_recoded, n_outside)``: ``n_outside`` — число строк, чей
    физический режим лежит вне текущих границ (их код вышел за [0,1]; строки
    НЕ клипуются и НЕ выбрасываются — решение за человеком, A0.6). Без
    ``saved_bounds`` (старый черновик) план возвращается как есть с
    ``n_outside = 0``: выдумывать прежние границы нельзя. При равных границах
    — тождество. Чистая (без Streamlit)."""
    X = np.atleast_2d(np.asarray(X, float)).copy()
    pb = runner.current_schema.process_block()
    if pb is None or not saved_bounds:
        return X, 0
    q = len(runner.current_schema.mixture_names)
    d = len(pb.names)
    if X.shape[1] < q + d or d == 0:
        return X, 0
    names = list(pb.names)
    if any(nm not in saved_bounds for nm in names):
        # состав осей сменился — план принадлежит другой схеме, не трогаем
        return X, 0
    lo_old = np.array([float(saved_bounds[nm][0]) for nm in names])
    hi_old = np.array([float(saved_bounds[nm][1]) for nm in names])
    lo_new = np.asarray(pb.lower, float)
    hi_new = np.asarray(pb.upper, float)
    if np.allclose(lo_old, lo_new) and np.allclose(hi_old, hi_new):
        return X, 0
    from ..core.schema import VariableBlock
    old_block = VariableBlock.process(names, lower=lo_old, upper=hi_old)
    real = old_block.from_code(X[:, q:q + d])
    code_new = pb.to_code(real)
    outside = int(np.any((code_new < -1e-9) | (code_new > 1.0 + 1e-9),
                         axis=1).sum())
    X[:, q:q + d] = code_new
    return X, outside



def make_linear_price_fn(prices: Sequence[float]):
    """§17.5: ЦЕНА СОСТАВА ₽/кг из цен компонентов — линейная нога ρ (Ш4).

    Возвращает callable ``Xc → цена состава`` = Σ(доля_i·цена_i) по mixture-долям
    (первые ``len(prices)`` координат составного вектора; процесс-оси на цену
    состава не влияют, как в демо). Детерминирована и чиста (без Streamlit) —
    тестируется напрямую. Используется как ``composition_price_fn`` в
    :meth:`CampaignController.create_branch` (item-цена = состав·ρ, §3/§15.6).
    Единый источник — :func:`campaign_state.linear_price_fn`: результат несёт
    сериализуемый дескриптор ``price_spec``, поэтому ценовая нога переживает
    save/load кампании (C2, §17.6.1).
    """
    return cs.linear_price_fn(prices)


# ----------------------------------------------------------------------
# §17.4 — научная терминология UI (замена жаргона; единый источник ярлыков)
# ----------------------------------------------------------------------
# «Ценовая нога» — внутренний жаргон; в UI показываем операционный термин.
COST_MODEL_LABEL = "Модель себестоимости изделия (плотность ρ → ₽/изд)"
# Единицы по умолчанию (замечание 7): валюта и масса выносятся в подписи/Excel.
CURRENCY_UNIT = "₽"
#: Единица массы ПО УМОЛЧАНИЮ. iter97: перестала быть единственным источником
#: истины — теперь это лишь дефолт для проекта без выбранной единицы отвеса
#: (см. :func:`mass_unit_of` и :attr:`MixtureProcessRunner.batch_mass_unit`).
#: Имя сохранено: на него ссылаются подписи экономики и прежние тесты.
MASS_UNIT = DEFAULT_MASS_UNIT


def mass_unit_of(runner) -> str:
    """iter97: ЕДИНИЦА МАССЫ ОТВЕСА проекта — единый источник для показа.

    Читает :attr:`MixtureProcessRunner.batch_mass_unit`; отсутствие/пустое
    значение (старый проект, объект-заглушка в тестах) → ``кг``, то есть
    прежнее поведение выгрузок. Неизвестная единица в атрибуте тоже даёт
    дефолт: подпись таблицы не то место, где уместно валить показ базы —
    отказ на неверном вводе даёт сеттер раннера. Чистая (без Streamlit).
    """
    try:
        return normalize_mass_unit(getattr(runner, "batch_mass_unit", ""))
    except ValueError:
        return DEFAULT_MASS_UNIT

# iter75: экономика — блок СТАРТОВОЙ страницы (плотность ρ входит в экономику
# проекта по умолчанию, решение сессии 12.08.2026). Ярлыки — единый источник для
# формы сетапа, read-only показа в форме ветки и тестов формулировок.
PROJECT_ECON_LABEL = "💰 Экономика проекта — себестоимость изделия через плотность ρ"
RHO_DEFAULT_NAME = "rho"
RHO_ROLE_PRICE_LABEL = "вход себестоимости (ρ питает цену изделия)"
RHO_ROLE_TARGET_LABEL = "целевой параметр (ρ оптимизируется как цель)"
RHO_ROLE_LABELS = [RHO_ROLE_PRICE_LABEL, RHO_ROLE_TARGET_LABEL]


def rho_role_from_label(label: str) -> str:
    """Ярлык радиокнопки роли ρ → роль ядра (``ROLE_PRICE_INPUT``/``OPTIMIZED``)."""
    return (ROLE_OPTIMIZED if str(label) == RHO_ROLE_TARGET_LABEL
            else ROLE_PRICE_INPUT)


def rho_role_to_label(role: str) -> str:
    """Роль ядра → ярлык радиокнопки (обратная проекция для префилла)."""
    return (RHO_ROLE_TARGET_LABEL if str(role) == ROLE_OPTIMIZED
            else RHO_ROLE_PRICE_LABEL)


def ensure_rho_in_responses(responses: Sequence[str],
                            rho_name: str) -> List[str]:
    """iter75: дописать ρ в список откликов, если её там нет.

    По §3 плотность — ПОЛНОЦЕННЫЙ отклик: её измеряют, а не считают. Поэтому при
    включённой экономике ρ обязана стоять среди откликов проекта — иначе ценовую
    ногу не собрать (``set_project_economics`` откажет). Добавляем в КОНЕЦ, чтобы
    не сдвигать порядок уже введённых столбцов «(lab)». Чистая функция.
    """
    out = [str(s) for s in responses]
    rho = str(rho_name or "").strip()
    if rho and rho not in out:
        out.append(rho)
    return out


def parse_component_prices(text: str,
                           mixture_names: Sequence[str]) -> Dict[str, float]:
    """iter75: строка цен «через запятую» → ``{компонент: цена}``.

    Порядок значений = порядок компонентов. Число значений обязано совпасть с
    числом компонентов: недобор молча оставил бы часть сырья бесплатным (A0.6).

    iter85: ПУСТАЯ строка → ``{}`` («цены ещё не заданы»), а не отказ. Цена
    сырья приходит из снабжения позже, чем собирается проект, и гейт на сборке
    заставлял выбирать между задержкой опытов и выдуманными нулями. Пустой
    набор ценовой ноги не даёт вовсе (``set_project_economics`` оставит
    ``component_prices`` пустыми, себестоимость не считается) — это НЕ то же,
    что «все цены = 0», где сырьё объявлено бесплатным. Частичный ввод
    по-прежнему отказ: там нули действительно доопределились бы молча.

    Чистая функция (без Streamlit) — тестируется напрямую.
    """
    comps = [str(c) for c in mixture_names]
    vals = _parse_floats(text)
    if vals is not None and not vals:
        return {}
    if vals is None or len(vals) != len(comps):
        raise ValueError(
            f"Нужно {len(comps)} цен компонентов {comps} через запятую "
            f"(в том же порядке) — либо оставьте поле ПУСТЫМ, если цены пока "
            f"неизвестны: тогда себестоимость просто не считается, пока вы не "
            f"внесёте цены в «📋 Настройки проекта → 💰 Экономика проекта». "
            f"Частичный список недопустим: недостающие цены доопределились бы "
            f"нулём и занизили себестоимость молча.")
    return {c: float(v) for c, v in zip(comps, vals)}


def stale_prices_count(text: str, mixture_names: Sequence[str]) -> Optional[int]:
    """iter85: сколько цен лежит в поле, если это НЕ подходящий набор (иначе ``None``).

    Зачем: значение поля цен переживает смену состава — оно сохраняется в
    ``setup_draft.json`` и возвращается в форму через ``setup_prefill_pending``.
    Черновик ПВХ-проекта несёт ``setup_econ_prices = "0, 0, 0"`` (записано, когда
    в составе стояли дефолтные «A, B, C»), а компонентов в phr-спеке 18 — и
    сборка отказывала «Нужно 18 цен», хотя пользователь этих нулей уже не видел
    и не вводил. Никакой перезапуск приложения это не лечит: значение приходит
    с диска, а Streamlit при существующем ключе игнорирует новый ``value=``.

    Возвращает ЧИСЛО значений в поле, когда их непустой набор не совпадает с
    числом компонентов (⇒ поле устарело, его надо очистить и сказать об этом), и
    ``None``, когда поле пусто, нечисловое или согласовано с составом. Чистая
    функция (без Streamlit) — тестируется напрямую.
    """
    vals = _parse_floats(text)
    if not vals:                      # пусто или нечисловое — не «устарело»
        return None
    return None if len(vals) == len(list(mixture_names)) else len(vals)


def item_cost_formula_caption(currency: str, mass: str, rho_unit: str) -> str:
    """Подпись формулы себестоимости с ЕДИНЫМИ единицами массы (решение сессии).

    Цена состава в ``валюта/масса``, ρ в ``масса/изделие`` — одна и та же масса,
    поэтому произведение сразу даёт ``валюта/изделие`` без коэффициентов.
    """
    cur = str(currency or CURRENCY_UNIT)
    ms = str(mass or MASS_UNIT)
    ru = str(rho_unit or f"{ms}/изд")
    return (f"Себестоимость изделия = цена состава [{cur}/{ms}] × плотность ρ "
            f"[{ru}] = [{cur}/изд]. Единица массы в цене и в ρ — ОДНА И ТА ЖЕ, "
            f"поэтому пересчёт прямой, без переводных коэффициентов.")


def recommended_seed_size(q: int, d: int) -> int:
    """§17.4 (замечание 4): рекомендуемый размер стартового (скрининг) дизайна.

    Универсальная формула от числа компонентов смеси ``q`` и числа
    процесс-параметров ``d``. Первый этап — СКРИНИНГ: оцениваем главные эффекты и
    смесь-процессные взаимодействия кросс-модели «смесь-линейно × процесс-линейно»,
    число членов которой ``P = q·(1 + d)``. Добавляем ~50 % запаса на остаточную
    дисперсию/lack-of-fit: ``N = P + ⌈P/2⌉``, но не меньше ``q + d + 1`` (иначе
    даже главные эффекты не разрешимы). Пример: q=3, d=2 → P=9 → N=14.
    """
    q = int(q)
    d = int(d)
    if q < 1:
        raise ValueError("Нужен хотя бы один компонент смеси (q ≥ 1).")
    if d < 0:
        raise ValueError("Число процесс-параметров не может быть отрицательным.")
    p_terms = q * (1 + d)
    n = p_terms + math.ceil(p_terms / 2)
    return int(max(n, q + d + 1))


def mixture_amounts_to_fractions(amounts: Sequence[float]) -> np.ndarray:
    """Части (любые ≥0) → доли состава (Σ=1) нормировкой по сумме (замечание 1).

    Программа умеет хранить состав и в ЧАСТЯХ, и в ДОЛЯХ и переводить одно в
    другое: доли = части / Σ(части). Пустой/отрицательный/нулевой ввод — явный
    отказ (A0.6: не нормируем молча мусор)."""
    a = np.asarray(amounts, float).ravel()
    if a.size == 0:
        raise ValueError("Ожидается непустой вектор количеств компонентов.")
    if np.any(a < 0):
        raise ValueError("Количества компонентов не могут быть отрицательными.")
    s = float(a.sum())
    if s <= 0:
        raise ValueError("Сумма количеств должна быть положительной.")
    return a / s


def resolve_mixture_bounds(n: int, lower_txt: str, upper_txt: str, *,
                           mode: str = "fractions"):
    """Границы состава в ДОЛЯХ [0,1] из ввода в долях ИЛИ частях (замечание 1).

    ``mode='fractions'`` — границы уже доли; ``mode='parts'`` — части, переводятся
    в доли через :func:`mixture_utils.convert_parts_to_proportions` (нормировка по
    сумме верхних границ). Если границы не заданы (пусто) — возвращает
    ``(None, None)`` (полный симплекс). Число границ обязано совпасть с ``n``.
    """
    lo = _parse_floats(lower_txt)
    hi = _parse_floats(upper_txt)
    if not lo and not hi:
        return None, None
    if lo is None or hi is None:
        raise ValueError("Границы состава — числа через запятую.")
    if len(lo) != int(n) or len(hi) != int(n):
        raise ValueError(f"Границ состава должно быть по {int(n)} "
                         "(по числу компонентов смеси).")
    if mode == "parts":
        from ..utils.mixture_utils import convert_parts_to_proportions
        pairs = convert_parts_to_proportions(list(zip(lo, hi)))
        lo = [float(p[0]) for p in pairs]
        hi = [float(p[1]) for p in pairs]
    return lo, hi


# ----------------------------------------------------------------------
# C3 (§17.6.1) — выгрузка ОБЩЕЙ базы кампании + расход сырья (доли↔части)
# ----------------------------------------------------------------------
def campaign_base_dataframe(runner, *, batch_kg: Optional[float] = None
                            ) -> pd.DataFrame:
    """§17.6.1 (C3): ОБЩАЯ база кампании → таблица для показа/Excel (read-only).

    По строке на опыт общей базы (``runner.points``, И-1): сквозной «№ опыта»,
    человекочитаемый origin, составные координаты (mixture-доли + процесс в
    РЕАЛЬНЫХ единицах) и измеренные отклики по всем P. При заданном ``batch_kg``
    добавляются столбцы расхода сырья ``{компонент} ({кг})`` = доля·batch —
    сколько взвесить на партию (замечание 7: единицы нужны лаборатории). Пустая
    база → пустой DataFrame.
    """
    coord_names = setup_coord_names(runner)
    props = list(runner.property_names)
    X = getattr(runner, "X", None)
    if X is None or len(X) == 0:
        return pd.DataFrame()
    X = np.atleast_2d(np.asarray(X, float))
    Y = np.atleast_2d(np.asarray(getattr(runner, "Y", np.empty((len(X), 0))),
                                 float))
    origins = list(getattr(runner, "origin", []) or [])
    # blocking: метки партий (блоков) активных точек — порядок совпадает с X
    try:
        blocks = list(runner.point_blocks())
    except Exception:  # noqa: BLE001 — блоки не критичны для показа базы
        blocks = []
    has_block_names = bool(getattr(runner, "block_names", {}) or {})
    mix_names = list(runner.current_schema.mixture_names)
    mass_unit = mass_unit_of(runner)          # iter97: единица отвеса проекта
    n_mix = len(mix_names)
    # Показ процесса в АБСОЛЮТНЫХ единицах (замечание 2): mixture-доли не трогаем,
    # процесс-оси денормализуем из внутреннего кода [0,1]. Расход сырья — по долям.
    Xreal = process_code_to_real(runner, X)

    # P3.1: ковариаты (телеметрия прогона) — столбцы базы, НЕ отклики модели;
    # выравнены с X (порядок активных точек, как point_blocks).
    cov_names = list(getattr(runner, "covariate_names", []) or [])
    covs: List[Dict[str, float]] = []
    if cov_names:
        try:
            covs = list(runner.active_point_covariates())
        except Exception:  # noqa: BLE001 — ковариаты не критичны для показа
            covs = []
    # iter98: причины непроведённых измерений — по АКТИВНЫМ точкам (тот же
    # порядок, что X/Y). Ячейка «н/и (причина)» вместо пустоты.
    reasons_by_row: List[Dict[str, str]] = []
    try:
        reasons_by_row = list(runner.active_point_missing_reasons())
    except Exception:  # noqa: BLE001 — причины не критичны для показа
        reasons_by_row = []

    rows: List[Dict[str, Any]] = []
    for i in range(len(X)):
        row: Dict[str, Any] = {"№ опыта": i + 1}
        og = origins[i] if i < len(origins) else ""
        row["источник"] = origin_label(runner, og)
        row["Блок"] = int(blocks[i]) if i < len(blocks) else 1
        if has_block_names:
            row["Партия"] = block_display(runner, row["Блок"])
        for j, cn in enumerate(coord_names[:X.shape[1]]):
            row[cn] = round(float(Xreal[i, j]), 4)

        if batch_kg is not None and float(batch_kg) > 0:
            # iter97: масса — в ЕДИНИЦЕ ОТВЕСА проекта (г/кг/т), а не всегда
            # в килограммах: при замесе 10 кг мелкие компоненты в кг после
            # округления вырождались в нули.
            for j, cn in enumerate(mix_names):
                row[mass_column_label(cn, mass_unit)] = mass_from_kg(
                    float(X[i, j]) * float(batch_kg), mass_unit)
        for k, pn in enumerate(props):
            if k >= Y.shape[1]:
                row[f"{pn} (изм.)"] = np.nan
                continue
            v = float(Y[i, k])
            if np.isfinite(v):
                row[f"{pn} (изм.)"] = round(v, 4)
            else:
                # iter98: непроведённое измерение — явная пометка с причиной
                rs = reasons_by_row[i] if i < len(reasons_by_row) else {}
                row[f"{pn} (изм.)"] = unmeasured_cell(rs.get(pn, ""))
        for cn in cov_names:
            v = (covs[i].get(cn) if i < len(covs) else None)
            row[f"{cn} (ковариата)"] = (round(float(v), 4)
                                        if v is not None else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def measured_responses_editor_df(runner) -> pd.DataFrame:
    """§17.2.1: общая база → таблица-редактор ИЗМЕРЕННЫХ откликов (правка ошибок ввода).

    Строка на точку ``runner.points`` В ПОРЯДКЕ базы (индекс строки = «№ опыта» − 1
    = ``point_index`` для :meth:`MixtureProcessRunner.correct_measured`): сквозной
    номер, человекочитаемый источник и ТЕКУЩЕЕ измеренное значение каждого свойства
    (по ``property_names``). Редактируются только столбцы-отклики; координаты и
    происхождение неизменны (И-1). Чистый хелпер (без Streamlit) — тестируется
    напрямую и служит эталоном сравнения «старое↔новое» для коррекции."""
    props = list(runner.property_names)
    rows: List[Dict[str, Any]] = []
    for i, p in enumerate(getattr(runner, "points", []) or []):
        y = getattr(p, "Y", {}) or {}
        og = (p.origin_tag.get("origin", "seed")
              if getattr(p, "origin_tag", None) else "seed")
        row: Dict[str, Any] = {"№ опыта": i + 1,
                               "источник": origin_label(runner, og)}
        for pn in props:
            val = y.get(pn, None)
            try:
                row[pn] = float(val) if val is not None else None
            except (TypeError, ValueError):
                row[pn] = None
        rows.append(row)
    return pd.DataFrame(rows)


def covariates_editor_df(runner) -> pd.DataFrame:
    """P3.1: общая база → таблица-редактор КОВАРИАТ (телеметрии прогона).

    Строка на точку ``runner.points`` В ПОРЯДКЕ базы (индекс строки =
    «№ опыта» − 1 = ``point_index`` для
    :meth:`MixtureProcessRunner.set_point_covariates`): сквозной номер,
    человекочитаемый источник и текущее значение каждой ОБЪЯВЛЕННОЙ ковариаты
    (``None`` = телеметрия не снята — честная пустая ячейка, не 0.0).
    Двойник :func:`measured_responses_editor_df` для ковариат: редактируются
    только столбцы-ковариаты; координаты и Y не трогаются (И-1). Чистая
    (без Streamlit) — тестируется напрямую."""
    cov_names = list(getattr(runner, "covariate_names", []) or [])
    covs = (runner.point_covariates()
            if hasattr(runner, "point_covariates") else [])
    rows: List[Dict[str, Any]] = []
    for i, p in enumerate(getattr(runner, "points", []) or []):
        og = (p.origin_tag.get("origin", "seed")
              if getattr(p, "origin_tag", None) else "seed")
        row: Dict[str, Any] = {"№ опыта": i + 1,
                               "источник": origin_label(runner, og)}
        vals = covs[i] if i < len(covs) else {}
        for cn in cov_names:
            v = vals.get(cn)
            row[cn] = float(v) if v is not None else None
        rows.append(row)
    return pd.DataFrame(rows)


#: iter98: суффикс столбца-причины «почему отклик не измерен» в таблицах ввода
#: откликов (seed/добор). Один столбец на точку, текст свободный: «Opacity:
#: образец не получен (SQ=1); Gloss60: то же».
MISSING_REASON_COL = "не измерено — причина"
#: iter98: как показывается непроведённое измерение в таблицах базы/Excel.
UNMEASURED_LABEL = "н/и"


def unmeasured_cell(reason: str = "") -> str:
    """iter98: текст ячейки для НЕ ПРОВЕДЁННОГО измерения (чистая).

    «н/и (образец не получен: SQ=1)» — а не пустая ячейка и не 0: пустота
    читается как «забыли ввести», ноль — как измерение (A0.6).
    """
    reason = str(reason or "").strip()
    return f"{UNMEASURED_LABEL} ({reason})" if reason else UNMEASURED_LABEL


def parse_missing_reasons(text: Any, props: Sequence[str]) -> Dict[str, str]:
    """iter98: разобрать ячейку причин в ``{отклик: причина}`` (чистая).

    Формат ячейки — пары ``отклик: причина`` через ``;`` (или перенос
    строки): ``"Opacity: образец не получен (SQ=1); Gloss60: то же"``.
    Специальный случай — текст БЕЗ имени отклика (``"образец не получен"``):
    считается общей причиной и возвращается под ключом ``"*"``; вызывающий
    код раздаёт её всем пустым откликам строки. Имена сравниваются без
    учёта регистра, отдаются в написании ``props``. Пустая ячейка → ``{}``.
    """
    if text is None:
        return {}
    if isinstance(text, float) and np.isnan(text):
        return {}
    s = str(text).strip()
    if not s:
        return {}
    lookup = {p.lower(): p for p in props}
    out: Dict[str, str] = {}
    general: List[str] = []
    for chunk in (c.strip() for c in s.replace("\n", ";").split(";")):
        if not chunk:
            continue
        if ":" in chunk:
            head, tail = chunk.split(":", 1)
            key = lookup.get(head.strip().lower())
            if key is not None:
                out[key] = tail.strip()
                continue
        general.append(chunk)
    if general:
        out["*"] = "; ".join(general)
    return out


def missing_reason_rows_from_editor(edited, props: Sequence[str],
                                    *, col: str = MISSING_REASON_COL,
                                    lab_suffix: str = " (lab)"
                                    ) -> Optional[List[Dict[str, str]]]:
    """iter98: собрать per-point причины «не измерено» из таблицы-редактора.

    Для каждой строки: пустые ячейки ``{отклик}{lab_suffix}`` — это
    непроведённые измерения; им раздаются причины из столбца ``col``
    (:func:`parse_missing_reasons`): именованная — своему отклику, общая
    (``"*"``) — всем пустым без своей. Возвращает список длиной в число строк
    (вход ``missing_reasons=`` для ``commit_seed``/``commit_measured``) или
    ``None``, если столбца причин в таблице нет (прежнее поведение).
    Проверку «у каждой пустой ячейки есть причина» делает РАННЕР (канон
    iter52: правила в UI не дублируются) — здесь только сборка.
    """
    if col not in edited.columns:
        return None
    out: List[Dict[str, str]] = []
    for _, row in edited.iterrows():
        parsed = parse_missing_reasons(row.get(col), props)
        general = parsed.pop("*", "")
        reasons: Dict[str, str] = {}
        for p in props:
            lab = f"{p}{lab_suffix}"
            if lab not in edited.columns:
                continue
            v = row[lab]
            empty = (v is None or (isinstance(v, float) and np.isnan(v))
                     or (isinstance(v, str) and not v.strip()))
            if not empty:
                continue
            txt = parsed.get(p) or general
            if txt:
                reasons[p] = txt
        # именованная причина у ЗАПОЛНЕННОГО отклика — оставляем: раннер
        # ответит противоречием (A0.6), молча выбрасывать нельзя
        for p, txt in parsed.items():
            reasons.setdefault(p, txt)
        out.append(reasons)
    return out


def excluded_report_dataframe(runner) -> pd.DataFrame:
    """iter112: мягко исключённые выбросы базы одной таблицей (чистая)."""
    cols = ["№ опыта", "источник", "отклик", "сырое значение", "причина"]
    rep = (runner.excluded_responses_report()
           if hasattr(runner, "excluded_responses_report") else [])
    rows = [{
        "№ опыта": int(r["point_index"]) + 1,
        "источник": origin_label(runner, r.get("origin", "seed")),
        "отклик": r["response"],
        "сырое значение": (round(float(r["raw_value"]), 4)
                           if r.get("raw_value") is not None else np.nan),
        "причина": r.get("reason", ""),
    } for r in rep]
    return pd.DataFrame(rows, columns=cols)


def point_notes_dataframe(runner) -> pd.DataFrame:
    """iter112: паспорт точек — заметки оператора и снимок лотов сырья (чистая)."""
    cols = ["№ опыта", "источник", "заметка", "лоты сырья"]
    rows: List[Dict[str, Any]] = []
    for i, pt in enumerate(getattr(runner, "points", []) or []):
        tag = getattr(pt, "origin_tag", None) or {}
        og = tag.get("origin", "seed")
        note = str(tag.get(POINT_NOTE_TAG, "") or "")
        lots = tag.get(MATERIAL_LOTS_TAG) or {}
        lots_txt = (", ".join(f"{k}={v}" for k, v in sorted(lots.items()))
                    if isinstance(lots, Mapping) and lots else "")
        rows.append({
            "№ опыта": i + 1,
            "источник": origin_label(runner, og),
            "заметка": note,
            "лоты сырья": lots_txt,
        })
    return pd.DataFrame(rows, columns=cols)


def branch_region_dataframe(runner, branch_id: str) -> pd.DataFrame:
    """iter112: таблица per-branch субобласти ``region_bounds`` в физике (чистая)."""
    cols = ["переменная", "проект [min; max]", "ветка [min; max]"]
    br = runner.branches[branch_id]
    rb = br.region_bounds or {}
    if not rb:
        return pd.DataFrame(columns=cols)
    proj_map: Dict[str, Tuple[float, float]] = {}
    for blk in runner.current_schema.blocks:
        for nm, lo, hi in zip(blk.names, blk.lower, blk.upper):
            proj_map[nm] = (float(lo), float(hi))
    rows = []
    for var, (blo, bhi) in rb.items():
        plo, phi = proj_map.get(var, (np.nan, np.nan))
        rows.append({
            "переменная": var,
            "проект [min; max]": (f"[{plo:g}; {phi:g}]"
                                  if np.isfinite(plo) else "—"),
            "ветка [min; max]": f"[{float(blo):g}; {float(bhi):g}]",
        })
    return pd.DataFrame(rows, columns=cols)


def branch_meta_caption(runner, branch_id: str) -> str:
    """iter112: подпись карточки продукта ветки (описание, теги, субобласть)."""
    br = runner.branches[branch_id]
    parts: List[str] = []
    if getattr(br, "description", ""):
        parts.append(f"Описание: {br.description}")
    tags = list(getattr(br, "tags", []) or [])
    if tags:
        parts.append("Теги: " + ", ".join(f"`{t}`" for t in tags))
    rb = getattr(br, "region_bounds", None) or {}
    if rb:
        rb_txt = ", ".join(f"{k}∈[{v[0]:g}; {v[1]:g}]" for k, v in rb.items())
        parts.append(f"Субобласть ветки: {rb_txt}")
    else:
        parts.append("Субобласть ветки: вся область проекта")
    return " · ".join(parts)


#: iter112: подписи видов Output Warping (Блок 4 / iter111)
TRANSFORM_KIND_LABELS: Dict[str, str] = {
    "none": "none (без трансформации)",
    "log": "log (положительный отклик / тяжёлый хвост)",
    "yeo_johnson": "yeo_johnson (автоподбор λ ∈ [0, 2])",
    "logit": "logit (ограниченная шкала [lo, hi])",
}


def format_transform_spec(cfg: Mapping[str, Any]) -> str:
    """iter112: человекочитаемая подпись конфигурации ``y_transform``."""
    kind = str((cfg or {}).get("kind", "none"))
    if kind == "logit":
        lo = cfg.get("lo")
        hi = cfg.get("hi")
        eps = cfg.get("eps")
        tail = f", eps={eps:g}" if eps is not None else ""
        return f"logit([{lo:g}; {hi:g}]{tail})"
    if kind == "log" and cfg.get("shift") is not None:
        return f"log(shift={float(cfg['shift']):g})"
    if kind == "yeo_johnson" and cfg.get("lmbda") is not None:
        return f"yeo_johnson(λ={float(cfg['lmbda']):g})"
    return kind


def response_transforms_dataframe(runner) -> pd.DataFrame:
    """iter112: сводная таблица активных трансформаций откликов (read-only)."""
    cols = ["отклик", "трансформация"]
    tmap = (runner.response_transforms()
            if hasattr(runner, "response_transforms") else {})
    rows = [{"отклик": k, "трансформация": format_transform_spec(v)}
            for k, v in tmap.items()]
    return pd.DataFrame(rows, columns=cols)


def transform_comparison_dataframe(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """iter112: форматировать результат ``compare_response_transforms`` для UI."""
    cols = ["трансформация", "n", "R² (CV)", "RMSE (CV)", "NLPD", "cov95", "покрытие"]
    out: List[Dict[str, Any]] = []
    for r in rows or []:
        k = str(r.get("y_transform", "none"))
        p = dict(r.get("y_transform_params") or {})
        label = format_transform_spec({"kind": k, **p})
        cov95 = r.get("cov95")
        out.append({
            "трансформация": label,
            "n": int(r.get("n", 0)),
            "R² (CV)": (round(float(r["r2"]), 4)
                        if r.get("r2") is not None and np.isfinite(r["r2"]) else np.nan),
            "RMSE (CV)": (round(float(r["rmse"]), 4)
                          if r.get("rmse") is not None and np.isfinite(r["rmse"]) else np.nan),
            "NLPD": (round(float(r["nlpd"]), 4)
                     if r.get("nlpd") is not None and np.isfinite(r["nlpd"]) else np.nan),
            "cov95": (round(float(cov95), 3)
                      if cov95 is not None and np.isfinite(cov95) else np.nan),
            "покрытие": ("ok" if cov95 is not None and np.isfinite(cov95)
                         and 0.85 <= float(cov95) <= 0.99 else "—"),
        })
    return pd.DataFrame(out, columns=cols)


def missing_report_dataframe(runner) -> pd.DataFrame:
    """iter98: непроведённые измерения базы одной таблицей (чистая).

    Строка на пару (опыт, отклик): «№ опыта», «источник», «отклик»,
    «причина». Пустой отчёт → пустой DataFrame с этими же столбцами — чтобы
    подпись «непроведённых измерений нет» опиралась на факт, а не на
    отсутствие таблицы.
    """
    cols = ["№ опыта", "источник", "отклик", "причина"]
    rep = (runner.missing_report()
           if hasattr(runner, "missing_report") else [])
    rows = [{"№ опыта": r["experiment"],
             "источник": origin_label(runner, r["origin"]),
             "отклик": r["response"],
             "причина": r["reason"] or "(причина не записана)"}
            for r in rep]
    return pd.DataFrame(rows, columns=cols)


def surrogate_coverage_caption(runner) -> str:
    """iter98: подпись «на чём обучена модель каждого свойства» (чистая).

    Свойства с пропусками перечисляются явно: «Opacity: модель на 14 из 20
    опытов (6 не измерено)». Без пропусков — одна строка про полноту.
    Свойство без единого измерения названо отдельно — модели у него НЕТ,
    и оптимизатор по нему не считает (A0.6).
    """
    cov = (runner.surrogate_coverage()
           if hasattr(runner, "surrogate_coverage") else {})
    if not cov:
        return ""
    partial = [(n, c) for n, c in cov.items() if int(c.get("n_missing", 0))]
    unfitted = [n for n, c in cov.items() if not c.get("fitted")]
    # iter104: свойства, чья модель учится на ВСЕЙ истории (не на активной
    # области) — сказать об этом явно, иначе «n_base» у них не совпадёт с
    # числом активных точек и подпись будет выглядеть противоречивой.
    on_history = [n for n, c in cov.items() if c.get("scope") == "history"]
    if not partial and not unfitted:
        n_base = next(iter(cov.values())).get("n_base", 0)
        txt = (f"Модели всех свойств обучены на полной базе "
               f"({n_base} опытов, непроведённых измерений нет).")
        return txt + _scope_suffix(on_history, cov)
    parts = []
    for n, c in partial:
        if c.get("fitted"):
            parts.append(f"{n}: модель на {c['n_train']} из {c['n_base']} "
                         f"опытов ({c['n_missing']} не измерено)")
    txt = ("Модели свойств учатся только на измеренных точках. "
           + "; ".join(parts) + ("." if parts else ""))
    if unfitted:
        txt += (f" Без единого измерения — {', '.join(unfitted)}: модели нет, "
                f"цели по этим свойствам считать не из чего.")
    return txt + _scope_suffix(on_history, cov)


def _scope_suffix(on_history: Sequence[str], cov: Mapping[str, Any]) -> str:
    """iter104: хвост подписи про область обучения «история» (пусто — нет)."""
    if not on_history:
        return ""
    return (" Область обучения «вся история» (включая точки вне текущей "
            "области): " + ", ".join(
                f"{n} ({cov[n]['n_train']} из {cov[n]['n_base']})"
                for n in on_history) + ".")


def project_gate_caption(runner) -> str:
    """iter104: подпись о проектном гейте измеримости (чистая).

    Гейт объявлен и суррогат обучен — «добор учитывает P(измеримо|x)»;
    объявлен, но не измерен — предупреждение (добор откажет, A0.6); не
    объявлен — как включить и зачем (только если в базе есть пропуски —
    иначе гейт не нужен и подсказка была бы шумом).
    """
    gate = (runner.project_gate()
            if hasattr(runner, "project_gate") else None)
    cov = (runner.surrogate_coverage()
           if hasattr(runner, "surrogate_coverage") else {})
    if gate:
        sign = "≥" if gate["direction"] == "ge" else "≤"
        c = cov.get(gate["response"], {})
        head = (f"Гейт измеримости проекта: «{gate['response']}» {sign} "
                f"{gate['threshold']:g}.")
        if c.get("fitted"):
            return (head + f" Модель гейта обучена на {c.get('n_train', 0)} "
                    f"из {c.get('n_base', 0)} опытов всей истории; добор "
                    f"области взвешивает кандидатов на P(измеримо|x).")
        return (head + " Гейт ещё не измерен ни разу — множитель измеримости "
                "вывести нечем; добор области откажет до первых замеров гейта.")
    n_missing = sum(int(c.get("n_missing", 0)) for c in cov.values())
    if n_missing == 0:
        return ""
    return (f"В базе {n_missing} непроведённых измерений, а гейт измеримости "
            "проекта не объявлен: добор области и explore веток не знают, где "
            "образец не получается, и будут тратить точки в неизмеримой зоне. "
            "Объявите гейт — отклик «образец получен» и его порог.")


#: iter104: подписи направления гейта в UI ↔ код ядра
GATE_DIRECTION_LABELS: Dict[str, str] = {"ge": "≥ (не ниже порога)",
                                         "le": "≤ (не выше порога)"}


def gate_direction_code(label: str) -> str:
    """iter104: подпись направления гейта из UI → ``'ge'``/``'le'`` (чистая).
    Неизвестная подпись — ``ValueError`` (не угадываем)."""
    for code, lab in GATE_DIRECTION_LABELS.items():
        if label == lab or label == code:
            return code
    raise ValueError(f"Направление гейта: {list(GATE_DIRECTION_LABELS.values())}, "
                     f"дано '{label}'.")


def gate_default_threshold(runner, response: str) -> float:
    """iter104: дефолт порога гейта для формы — медиана ИЗМЕРЕННЫХ значений
    отклика по всей базе (чистая; нет измерений → 0.0). Это подсказка для
    поля ввода, не решение: порог называет технолог."""
    vals = [float(p.Y[response]) for p in getattr(runner, "points", [])
            if response in p.Y and not is_missing(p.Y[response])]
    if not vals:
        return 0.0
    return float(np.median(np.asarray(vals, float)))


def branch_gate_caption(runner, branch_id: str) -> str:
    """iter104: подпись о действующем гейте измеримости ветки (чистая).

    Три состояния: собственный гейт; унаследован проектный; гейта нет
    (тогда — есть ли пропуски в базе, из-за которых он нужен).
    """
    g = (runner.effective_branch_gate(branch_id)
         if hasattr(runner, "effective_branch_gate") else None)
    if g:
        sign = "≥" if g["direction"] == "ge" else "≤"
        src = ("собственный гейт ветки" if g.get("source") == "branch"
               else "проектный гейт (по умолчанию)")
        txt = (f"Гейт измеримости — {src}: «{g['response']}» {sign} "
               f"{g['threshold']:g}; explore-точки взвешены на P(измеримо|x).")
        br = runner.branches.get(branch_id)
        if br is not None and g["response"] not in (br.goal or {}):
            txt += (f" В целях ветки «{g['response']}» нет — argmax гейта не "
                    "видит; добавьте цель-порог по нему (§16.2.1).")
        return txt
    cov = (runner.surrogate_coverage()
           if hasattr(runner, "surrogate_coverage") else {})
    n_missing = sum(int(c.get("n_missing", 0)) for c in cov.values())
    if n_missing:
        return (f"Гейта измеримости у ветки нет, а в базе {n_missing} "
                "непроведённых измерений: explore-точки могут уходить в "
                "неизмеримую зону. Задайте гейт ниже или проектный на «Старте».")
    return "Гейта измеримости нет (в базе нет пропусков — он и не нужен)."


def training_scope_caption(diag: Mapping[str, Any]) -> str:
    """iter104: подпись к LOO-диагностике области обучения (чистая).

    ``diag`` — ответ :meth:`MixtureProcessRunner.training_scope_diagnostics`.
    """
    resp = diag.get("response", "")
    now = diag.get("scope_now", "active")
    now_ru = "активная область" if now == "active" else "вся история"
    head = (f"«{resp}»: сейчас модель учится на «{now_ru}» "
            f"(активных точек {diag.get('n_active', 0)}, вне области "
            f"{diag.get('n_outside', 0)}).")
    helps = diag.get("history_helps")
    if helps is None:
        return head + " " + str(diag.get("note", ""))
    a, h = diag.get("active", {}), diag.get("history", {})
    nums = (f" LOO на активных точках — активная область: RMSE "
            f"{a.get('loo_rmse', float('nan')):.3g}, log p "
            f"{a.get('loo_logp', float('nan')):.3g}; вся история: RMSE "
            f"{h.get('loo_rmse', float('nan')):.3g}, log p "
            f"{h.get('loo_logp', float('nan')):.3g}.")
    return head + nums + " " + str(diag.get("note", ""))


def covariate_rows_from_editor(edited, names: Sequence[str],
                               *, suffix: str = " (ковариата)"
                               ) -> List[Dict[str, float]]:
    """P3.1: собрать per-point строки ковариат из таблицы-редактора (чистая).

    ``edited`` — DataFrame редактора (seed/workbench) со столбцами
    ``{имя}{suffix}``; NaN/пустые ячейки ПРОПУСКАЮТСЯ (телеметрия не снята —
    допустимо, в отличие от откликов «(lab)», где пустых быть не может).
    Возвращает список словарей длиной в число строк — вход ``covariates=``
    для ``commit_seed``/``commit_measured``. Валидацию имён/чисел делает
    ШТАТНЫЙ раннер (канон iter52: правила в UI не дублируются)."""
    out: List[Dict[str, float]] = []
    for _, row in edited.iterrows():
        vals: Dict[str, float] = {}
        for nm in names:
            col = f"{nm}{suffix}"
            if col not in edited.columns:
                continue
            v = row[col]
            if v is None or (isinstance(v, float) and np.isnan(v)):
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if np.isfinite(fv):
                vals[nm] = fv
        out.append(vals)
    return out


def campaign_base_excel_bytes(runner, *, batch_kg: Optional[float] = None
                              ) -> bytes:
    """§17.6.1 (C3): ОБЩАЯ база кампании → xlsx-байты (для кнопки скачивания).

    Лист «База опытов» = :func:`campaign_base_dataframe` (с расходом сырья, если
    задан ``batch_kg``). Чистый хелпер (без Streamlit) — тестируется напрямую;
    возвращает готовые к отдаче байты .xlsx (openpyxl)."""
    import io
    df = campaign_base_dataframe(runner, batch_kg=batch_kg)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        (df if not df.empty else pd.DataFrame({"инфо": ["база пуста"]})).to_excel(
            xw, sheet_name="База опытов", index=False)
    buf.seek(0)
    return buf.getvalue()


def seed_design_dataframe(runner, Xs, Ys=None, *, batch_kg: Optional[float] = None
                          ) -> pd.DataFrame:
    """§17.4 (C3): предложенный СТАРТОВЫЙ дизайн → таблица для показа/Excel.

    По строке на предложенную seed-точку: будущий «№ опыта» (база пока пуста ⇒
    1…N), заблокированные составные координаты (mixture-доли + процесс в РЕАЛЬНЫХ
    единицах) и столбцы откликов ``{свойство} (lab)`` (пустые — места под ручной
    ввод в лаборатории, либо уже внесённые ``Ys``). При заданном ``batch_kg``
    добавляются столбцы расхода сырья ``{компонент} ({кг})`` = доля·batch —
    сколько взвесить на опыт (замечание 7). Чистый хелпер — тестируется напрямую.
    """
    coord_names = setup_coord_names(runner)
    props = list(runner.property_names)
    cov_names_seed = list(getattr(runner, "covariate_names", []) or [])
    Xs = np.atleast_2d(np.asarray(Xs, float))
    ncoord = Xs.shape[1]
    mix_names = list(runner.current_schema.mixture_names)
    mass_unit = mass_unit_of(runner)          # iter97: единица отвеса проекта
    Ya = np.atleast_2d(np.asarray(Ys, float)) if Ys is not None else None
    # Показ процесса в АБСОЛЮТНЫХ единицах (замечание 2): mixture-доли не трогаем,
    # процесс-оси денормализуем из внутреннего кода [0,1]. Расход сырья считаем по
    # ДОЛЯМ (mixture), поэтому берём их из исходного Xs (real == code для mixture).
    Xreal = process_code_to_real(runner, Xs)

    # blocking: оптимальные метки партий стартового дизайна (детерминированы по
    # seed раннера ⇒ при commit_seed точки получат ЭТИ ЖЕ метки)
    seed_blocks = None
    if int(getattr(runner, "n_blocks_start", 1)) > 1 and len(Xs):
        try:
            seed_blocks = np.asarray(runner.seed_block_labels(Xs), int)
        except Exception:  # noqa: BLE001 — блоки не критичны для показа
            seed_blocks = None

    has_block_names = bool(getattr(runner, "block_names", {}) or {})
    nums = list(experiment_index(len(runner.points), len(Xs)))
    rows: List[Dict[str, Any]] = []
    for i in range(len(Xs)):
        row: Dict[str, Any] = {"№ опыта": nums[i]}
        if seed_blocks is not None:
            row["Блок"] = int(seed_blocks[i])
            if has_block_names:
                row["Партия"] = block_display(runner, int(seed_blocks[i]))
        for j, cn in enumerate(coord_names[:ncoord]):
            row[cn] = round(float(Xreal[i, j]), 4)
        if batch_kg is not None and float(batch_kg) > 0:
            # iter97: масса отвеса — в единице проекта (см. mass_unit_of).
            for j, cn in enumerate(mix_names):
                row[mass_column_label(cn, mass_unit)] = mass_from_kg(
                    float(Xs[i, j]) * float(batch_kg), mass_unit)
        for k, pn in enumerate(props):
            row[f"{pn} (lab)"] = (round(float(Ya[i, k]), 4)
                                  if Ya is not None and k < Ya.shape[1]
                                  else np.nan)
        # iter98: столбец причин «не измерено» — заполняется ТОЛЬКО когда
        # ячейка отклика оставлена пустой (образец не получен и т.п.).
        row[MISSING_REASON_COL] = ""
        # P3.1: места под ТЕЛЕМЕТРИЮ прогона (объявленные ковариаты) —
        # заполняются при измерении; пустые ячейки допустимы (не отклик).
        for cn in cov_names_seed:
            row[f"{cn} (ковариата)"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)



def block_display(runner, b: int) -> str:
    """Отображаемое имя блока: пользовательское имя или номер (чистая).

    Имена блоков (:attr:`MixtureProcessRunner.block_names`) — метаданные показа
    (оператор / партия сырья / смена): помогают понять ПРИНЦИП блокировки, на
    математику не влияют. Нет имени → строка с номером."""
    names = getattr(runner, "block_names", {}) or {}
    nm = str(names.get(int(b), "")).strip()
    return nm if nm else str(int(b))


def seed_blocking_caption(runner, Xs) -> str:
    """Iteration 28+: ВИДИМАЯ сводка блокировки стартового дизайна (подпись).

    Blocking был «невидим»: при ``n_blocks_start == 1`` (дефолт) таблица
    намеренно не несёт столбца «Блок», и в UI не оставалось НИ ОДНОГО
    упоминания блокировки — пользователь не знал, что она есть и как её
    включить. Возвращает строку-подпись под seed-таблицей:

      * 1 партия  — подсказка, что blocking выключен и как включить;
      * nb > 1    — размеры партий и цена блокировки (потеря D-информации
        модельных термов, :func:`design.blocking.blocking_diagnostics`).

    Чистая (без Streamlit) — тестируется напрямую.
    """
    nb = max(1, int(getattr(runner, "n_blocks_start", 1)))
    Xs = np.atleast_2d(np.asarray(Xs, float))
    if nb <= 1 or len(Xs) == 0:
        return ("🧱 Блокировка выключена: весь стартовый план — ОДНА партия "
                "(столбца «Блок» нет). Если опыты нельзя поставить одной "
                "партией / за один день — увеличьте «Партий (блоков)» выше: "
                "план оптимально разобьётся на партии и появится столбец "
                "«Блок».")
    factor = str(getattr(runner, "block_factor", "") or "").strip()
    factor_txt = f" Фактор блокировки: {factor}." if factor else ""
    try:
        lab = np.asarray(runner.seed_block_labels(Xs), int)
        q = len(runner.current_schema.mixture_names)
        diag = blocking_diagnostics(
            Xs[:, :q], lab, model=getattr(runner, "gp_mean_model", "quadratic"))
        sizes = ", ".join(
            f"блок {b} «{block_display(runner, b)}»: {c} оп."
            if block_display(runner, b) != str(b) else f"блок {b}: {c} оп."
            for b, c in sorted(diag["block_sizes"].items()))
        return (f"🧱 Блокировка включена: {nb} партий ({sizes}); потеря "
                f"D-информации модельных термов ≈ {diag['d_loss_pct']:.1f}% "
                "(метки — в столбце «Блок»; показ = фиксация: при "
                f"commit_seed точки получат ЭТИ ЖЕ блоки).{factor_txt}")
    except Exception:  # noqa: BLE001 — подпись не должна ломать seed-цикл
        return (f"🧱 Блокировка включена: {nb} партий — метки в столбце "
                "«Блок».")


def base_blocking_caption(runner) -> str:
    """Iteration 28+: сводка блокировки ОБЩЕЙ базы кампании (подпись).

    Показывается под таблицей общей базы: сколько партий (блоков), их размеры
    и цена блокировки по :meth:`MixtureProcessRunner.blocking_summary`.
    Одна партия / пустая база → пустая строка (подпись не показывается).
    Чистая (без Streamlit) — тестируется напрямую."""
    try:
        bs = runner.blocking_summary()
        if int(bs.get("n_blocks", 0)) <= 1:
            return ""
        sizes = ", ".join(
            f"блок {b} «{block_display(runner, b)}»: {c} оп."
            if block_display(runner, b) != str(b) else f"блок {b}: {c} оп."
            for b, c in sorted(bs["block_sizes"].items()))
        loss = bs.get("d_loss_pct")
        loss_txt = (f"; потеря D-информации ≈ {float(loss):.1f}%"
                    if loss is not None and np.isfinite(float(loss)) else "")
        factor = str(getattr(runner, "block_factor", "") or "").strip()
        factor_txt = f" Фактор блокировки: {factor}." if factor else ""
        return (f"🧱 Партии (блоки) базы: {bs['n_blocks']} ({sizes}){loss_txt}. "
                f"Каждый добор ветки автоматически получает НОВЫЙ блок.{factor_txt}")
    except Exception:  # noqa: BLE001 — подпись не должна ломать показ базы
        return ""


def seed_preflight_caption(report) -> str:
    """iter32: однострочная сводка preflight-диагностики seed-плана (подпись).

    ``report`` — :class:`src.design.preflight.PreflightReport` (гейты
    ОТНОСИТЕЛЬНЫЕ к reference-пулу той же области, см. модуль). Зелёная строка —
    план информативен; жёлтая — перечисляет причины провала. Read-only и БЕЗ
    блокировки (A0.6): решение фиксировать план остаётся за пользователем.
    Чистая (без Streamlit) — тестируется напрямую."""
    if report.passed:
        return (f"🔎 Проверка плана: план информативен (rank {report.rank}/"
                f"{report.rank_ref}, cond ×{report.cond / max(report.cond_ref, 1e-12):.1f} "
                f"от эталонного набора точек области).")
    return "⚠️ Проверка плана: " + "; ".join(report.failures)


def preflight_details_dataframe(report) -> pd.DataFrame:
    """iter32: таблица проверок preflight для показа (чистая, без Streamlit).

    Строки — :meth:`PreflightReport.rows` (проверка / значение плана / допуск /
    ОК); допуски относительные к reference-пулу области (см. design/preflight).
    """
    return pd.DataFrame(report.rows())


def seed_consumption_dataframe(runner, Xs, batch_kg: float) -> pd.DataFrame:
    """Аудит 13.08.2026: расход сырья плана ОТДЕЛЬНОЙ таблицей (лист Excel).

    Раньше расход шёл дублирующими колонками «{компонент} (кг)» в основном
    листе (при q≈18 — вторая копия всех компонентов, нечитаемо), а ИТОГА по
    компонентам на весь план не было вовсе — заказать сырьё по файлу было
    нельзя. Здесь: строка = опыт (кг = доля·размер пробы), последняя строка
    «Итого на план» = сумма по каждому компоненту + столбец «Σ (кг)».
    Чистая (без Streamlit)."""
    kg = float(batch_kg)
    if kg <= 0:
        return pd.DataFrame()
    Xs = np.atleast_2d(np.asarray(Xs, float))
    mix_names = list(runner.current_schema.mixture_names)
    mass_unit = mass_unit_of(runner)          # iter97: единица отвеса проекта
    nums = list(experiment_index(len(getattr(runner, "points", []) or []),
                                 len(Xs)))
    rows: List[Dict[str, Any]] = []
    for i in range(len(Xs)):
        row: Dict[str, Any] = {"№ опыта": str(nums[i])}
        for j, cn in enumerate(mix_names):
            row[mass_column_label(cn, mass_unit)] = mass_from_kg(
                float(Xs[i, j]) * kg, mass_unit)
        row[mass_column_label("Σ", mass_unit)] = mass_from_kg(
            float(Xs[i, :len(mix_names)].sum()) * kg, mass_unit)
        rows.append(row)
    total: Dict[str, Any] = {"№ опыта": "Итого на план"}
    for j, cn in enumerate(mix_names):
        total[mass_column_label(cn, mass_unit)] = mass_from_kg(
            float(Xs[:, j].sum()) * kg, mass_unit)
    total[mass_column_label("Σ", mass_unit)] = mass_from_kg(
        float(Xs[:, :len(mix_names)].sum()) * kg, mass_unit)
    rows.append(total)
    return pd.DataFrame(rows)


#: iter87: имя листа Excel с планом, РАЗЛОЖЕННЫМ ПО ПАРТИЯМ (блокам).
SHEET_PLAN_BY_BLOCK = "План по партиям"

#: iter97: имя листа Excel с ОТКЛИКАМИ (рабочая форма лаборатории).
SHEET_RESPONSES = "Отклики"


def _group_rows_by_block(runner, base: pd.DataFrame) -> pd.DataFrame:
    """iter97: разложить таблицу плана ПО ПАРТИЯМ (общая механика двух листов).

    Выделено из :func:`seed_plan_by_block_dataframe`, потому что ТУ ЖЕ
    группировку требует лист «Отклики» (:func:`seed_responses_dataframe`):
    оператор и лаборатория читают один и тот же наряд, и разъезд их форматов
    (в одном листе шапка партии, в другом — плоский список) заставлял бы
    сверять строки глазами.

    Требует столбец ``Блок`` во входной таблице; строки идут блок за блоком, а
    внутри блока — по возрастанию «№ опыта» (ключ точки в общей базе, он НЕ
    перенумеровывается). Перед каждой партией — строка-заголовок, после —
    «Итого по партии». Пустая таблица или отсутствие «Блок» ⇒ пустой
    DataFrame: группировать нечего. Чистая (без Streamlit).
    """
    if base.empty or "Блок" not in base.columns:
        return pd.DataFrame()
    # Столбцы строк-разделителей — ТЕКСТОВЫЕ: в числовой колонке пустая строка
    # превращается в NaN, и оператор читал бы «NaN» в шапке партии. Приводим
    # весь лист к object, значения опытов при этом сохраняются как есть.
    base = base.astype(object)
    cols = list(base.columns)
    key = "№ опыта"
    out_rows: List[Dict[str, Any]] = []
    for b in sorted({int(v) for v in base["Блок"]}):
        part = base[base["Блок"] == b].sort_values(key, kind="stable")
        name = block_display(runner, b)
        title = (f"Партия {b} «{name}»" if name != str(b) else f"Партия {b}")
        head: Dict[str, Any] = {c: "" for c in cols}
        head[key] = f"{title} — {len(part)} оп."
        out_rows.append(head)
        for _, r in part.iterrows():
            out_rows.append({c: r[c] for c in cols})
        tail: Dict[str, Any] = {c: "" for c in cols}
        tail[key] = f"Итого по партии {b}: {len(part)} оп."
        out_rows.append(tail)
    return pd.DataFrame(out_rows, columns=cols)


def seed_plan_by_block_dataframe(runner, Xs, Ys=None, *,
                                 batch_kg: Optional[float] = None
                                 ) -> pd.DataFrame:
    """iter87: тот же стартовый план, но СГРУППИРОВАННЫЙ ПО ПАРТИЯМ (блокам).

    Мотивация (технолог 13.08.2026): план выгружался в порядке генерации, а
    ставится он ПАРТИЯМИ — оператору приходилось выбирать строки своей партии
    глазами по столбцу «Блок». Здесь строки идут блок за блоком, а внутри блока
    — по возрастанию номера опыта.

    Инвариант: «№ опыта» — КЛЮЧ точки в общей базе (:func:`experiment_index`) и
    здесь не перенумеровывается: та же точка в основном листе, в «Расходе
    сырья», в «Навеске» и в базе кампании носит один и тот же номер. Меняется
    ТОЛЬКО порядок и группировка строк.

    Перед каждой партией — строка-заголовок («№ опыта» = ``«Партия 1 «Драло» —
    5 оп.»``, координаты пустые), после — строка ``«Итого по партии»`` с числом
    опытов. Так лист читается как наряд-задание и печатается по партиям.

    iter97 (запрос технолога 14.08.2026): при заданном ``batch_kg`` состав
    компонентов идёт НАВЕСКОЙ — доля × вес замеса в единице отвеса проекта
    (:func:`mass_unit_of`), а не долями Шеффе. Причина: с этого листа
    развешивают, и доля «0,0187» требовала ручного умножения на вес замеса у
    каждой из ~19 позиций — там и рождались ошибки. Доли остаются на листе
    «Стартовый дизайн» (полный снимок плана), процесс-оси здесь — в реальных
    единицах, как и были. ``batch_kg`` не задан ⇒ прежнее поведение (доли):
    без веса замеса навеску считать нечем, а подставлять «1 кг» значило бы
    выдать доли за граммы.

    iter97: столбцы откликов и ковариат с этого листа УБРАНЫ — они уехали на
    отдельный лист «Отклики» (:func:`seed_responses_dataframe`). Наряд на
    развеску и форма для лаборатории — разные документы: первый печатают в
    цех, второй заполняют по результатам измерений.

    Блокировка выключена (``n_blocks_start <= 1``) или план пуст ⇒ ПУСТОЙ
    DataFrame: группировать нечего, и отдельный лист не создаётся (честнее, чем
    лист-двойник основного). Чистая — тестируется без Streamlit."""
    base = seed_design_dataframe(runner, Xs, Ys, batch_kg=batch_kg)
    if base.empty or "Блок" not in base.columns:
        return pd.DataFrame()
    props = list(runner.property_names)
    cov_names = list(getattr(runner, "covariate_names", []) or [])
    drop = ([f"{p} (lab)" for p in props] + [f"{c} (ковариата)"
                                             for c in cov_names]
            + [MISSING_REASON_COL])
    mass_unit = mass_unit_of(runner)
    weigh = batch_kg is not None and float(batch_kg) > 0
    if weigh:
        # Навеска ЗАМЕНЯЕТ долю: две колонки на компонент («A» и «A (кг)») при
        # q≈19 дают 38 столбцов, и оператор всё равно смотрит только в массу.
        drop += list(runner.current_schema.mixture_names)
    # Порядок важен: сначала УБРАТЬ колонки долей, и только потом переименовать
    # массовые в имена компонентов — иначе drop унёс бы уже переименованную
    # навеску (столбцы стали бы одноимёнными).
    base = base.drop(columns=[c for c in drop if c in base.columns])
    if weigh:
        base = base.rename(
            columns={mass_column_label(cn, mass_unit): cn
                     for cn in runner.current_schema.mixture_names})
    return _group_rows_by_block(runner, base)


def seed_responses_dataframe(runner, Xs, Ys=None) -> pd.DataFrame:
    """iter97: ОТКЛИКИ стартового плана отдельной таблицей (лист «Отклики»).

    Запрос технолога 14.08.2026: отклики нужно отделить от наряда на развеску
    и заполнять по образцу «Плана по партиям». Причина разделения — разные
    документы и разные руки: наряд с навесками печатают в цех и по нему
    развешивают, а сюда лаборатория вписывает измеренные свойства. Пока и то и
    другое жило в одном листе, строка тянулась на ~40 столбцов, и колонки
    «(lab)» оказывались за краем печатной страницы.

    Формат — ТОТ ЖЕ, что у :func:`seed_plan_by_block_dataframe`
    (:func:`_group_rows_by_block`): партия за партией, шапка «Партия N …»,
    строка «Итого по партии», номера опытов СОХРАНЕНЫ (ключ точки в общей
    базе — по нему лист сверяется с нарядом). Столбцы: «№ опыта», Блок/Партия,
    ``{свойство} (lab)`` (пустые — места под ручной ввод либо уже внесённые
    ``Ys``) и ``{ковариата} (ковариата)`` — условия прогона (P3.1).

    Координат состава здесь НЕТ намеренно: они в наряде, а дублирование дало
    бы два места правды об одном опыте. Блокировка выключена ⇒ группировки
    нет, и лист остаётся ПЛОСКИМ списком опытов (не пустым: отклики нужны
    всегда, в отличие от разбиения по партиям). Чистая (без Streamlit).
    """
    base = seed_design_dataframe(runner, Xs, Ys)
    if base.empty:
        return pd.DataFrame()
    props = list(runner.property_names)
    cov_names = list(getattr(runner, "covariate_names", []) or [])
    keep = (["№ опыта"]
            + [c for c in ("Блок", "Партия") if c in base.columns]
            + [f"{p} (lab)" for p in props]
            + [MISSING_REASON_COL]
            + [f"{c} (ковариата)" for c in cov_names])
    resp = base[[c for c in keep if c in base.columns]]
    if "Блок" not in resp.columns:
        # Одна партия — группировать нечего: плоский список опытов честнее
        # единственной шапки «Партия 1», которая ничего не разделяет.
        return resp.reset_index(drop=True)
    return _group_rows_by_block(runner, resp)


def seed_design_excel_bytes(runner, Xs, Ys=None, *,
                            batch_kg: Optional[float] = None,
                            spec: Optional[PhrSpec] = None,
                            delta_phr: Optional[float] = None,
                            grams_per_phr: Optional[float] = None) -> bytes:
    """§17.4 (C3): предложенный стартовый дизайн → xlsx-байты (кнопка скачивания).

    Лист «Стартовый дизайн» = :func:`seed_design_dataframe` БЕЗ колонок расхода
    (аудит 13.08.2026: дублирующие «{компонент} (кг)» делали лист нечитаемым);
    пустые «(lab)» — места под ручной ввод откликов.

    iter87: при включённой блокировке добавляется лист «План по партиям»
    (:func:`seed_plan_by_block_dataframe`) — тот же план, разложенный по блокам
    (партия = единица постановки опытов), с СОХРАНЁННЫМИ номерами опытов: номер
    — ключ точки в общей базе и одинаков во всех листах. Расход сырья при заданном
    ``batch_kg`` — ОТДЕЛЬНЫЙ лист «Расход сырья»
    (:func:`seed_consumption_dataframe`) с итогами по компонентам на весь план.
    Чистый хелпер (без Streamlit) — тестируется напрямую; отдаёт байты .xlsx.

    iter97 (запрос технолога 14.08.2026): на листе «План по партиям» состав при
    заданном ``batch_kg`` — уже НАВЕСКА (доля × вес замеса) в единице отвеса
    проекта, готовая к весам; отклики уехали на СВОЙ лист «Отклики»
    (:func:`seed_responses_dataframe`) в том же формате «партия за партией».
    Лист «Стартовый дизайн» не тронут — он остаётся полным снимком плана
    (доли + процесс + «(lab)» + ковариаты).

    iter42.4: при активной phr-спеке и заданном ``delta_phr`` добавляется ЛИСТ
    «Навеска» (:func:`seed_weighing_dataframe`) — phr nominal/actual, граммы,
    премикс и нарушения по каждому опыту. Отдельный лист, а не 3·q колонок
    в основном: при q≈19 широкая таблица нечитаема.

    ЕДИНЫЙ МАСШТАБ МАССЫ (решение технолога 13.08.2026): если задан
    ``batch_kg``, граммы листа «Навеска» считаются от РАЗМЕРА ПРОБЫ
    (``batch_grams_per_phr(spec, batch_kg)``), а не от переданного
    ``grams_per_phr`` (вес замеса из паспорта) — иначе в одном файле жили два
    разных масштаба массы. ``delta_phr`` (сетка actual) при этом не
    пересчитывается: δ — свойство весов и зафиксированного плана."""
    import io
    df = seed_design_dataframe(runner, Xs, Ys)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        (df if not df.empty else pd.DataFrame({"инфо": ["дизайн пуст"]})).to_excel(
            xw, sheet_name="Стартовый дизайн", index=False)
        # iter87: ПАРТИИ — единица постановки опытов, поэтому тот же план идёт
        # вторым листом, разложенный по блокам (номера опытов — те же ключи).
        # Блокировка выключена ⇒ группировать нечего, листа нет.
        # iter97: при заданном размере пробы состав на этом листе — уже НАВЕСКА
        # (доля × вес замеса) в единице отвеса проекта: с него развешивают.
        by_block = seed_plan_by_block_dataframe(runner, Xs, Ys,
                                                batch_kg=batch_kg)
        if not by_block.empty:
            by_block.to_excel(xw, sheet_name=SHEET_PLAN_BY_BLOCK, index=False)
        # iter97: ОТКЛИКИ — отдельный лист по образцу «Плана по партиям»
        # (шапка партии, номера опытов, итоги). Наряд на развеску и форма
        # лаборатории — разные документы (см. seed_responses_dataframe).
        resp_df = seed_responses_dataframe(runner, Xs, Ys)
        if not resp_df.empty:
            resp_df.to_excel(xw, sheet_name=SHEET_RESPONSES, index=False)
        if batch_kg is not None and float(batch_kg) > 0:
            cons = seed_consumption_dataframe(runner, Xs, float(batch_kg))
            if not cons.empty:
                cons.to_excel(xw, sheet_name="Расход сырья", index=False)
        if spec is not None and delta_phr is not None:
            gpp_eff = grams_per_phr
            if batch_kg is not None and float(batch_kg) > 0:
                try:
                    gpp_eff = batch_grams_per_phr(spec, float(batch_kg))
                except ValueError:
                    gpp_eff = grams_per_phr
            wdf = seed_weighing_dataframe(runner, spec, Xs, float(delta_phr),
                                          grams_per_phr=gpp_eff)
            if not wdf.empty:
                wdf.to_excel(xw, sheet_name="Навеска", index=False)
    buf.seek(0)
    return buf.getvalue()


def branch_recipe_dataframe(runner, branch_id, *, batch_kg: Optional[float] = None,
                            n_candidates: int = 2000, refine_iters: int = 200,
                            n_starts: int = 5) -> pd.DataFrame:
    """§17.6.1 (C3): рекомендованный РЕЦЕПТ ветки x* → одна строка (показ/Excel).

    Запускает M8-argmax (:meth:`MixtureProcessRunner.optimize_xbest`) по ОБЩИМ
    суррогатам (GP, :class:`GPExpert`): максимум desirability целей ветки над
    составной областью.
    Строка несёт: имя ветки, состав-доли + процесс в РЕАЛЬНЫХ единицах (замечание
    2), предсказанные свойства целей ``{свойство} (прогноз)``, итог ``d_overall`` и
    по-целевые ``d[{свойство}]``; при ``batch_kg`` — расход сырья на пробу. Чистый
    хелпер (без Streamlit) — тестируется напрямую."""
    res = runner.optimize_xbest(branch_id, n_candidates=int(n_candidates),
                                refine_iters=int(refine_iters),
                                n_starts=int(n_starts))
    return _recipe_row_dataframe(runner, branch_id, res, batch_kg=batch_kg)


def _recipe_row_dataframe(runner, branch_id, res, *,
                          batch_kg: Optional[float] = None) -> pd.DataFrame:
    """iter43: строка рецепта из ГОТОВОГО ``DesirabilityResult`` (общая часть).

    Выделено из :func:`branch_recipe_dataframe`, чтобы
    :func:`branch_recipe_with_binding` собирал ту же таблицу БЕЗ повторного
    прогона M8-argmax (иначе binding-отчёт стоил бы второй оптимизации)."""
    coord_names = setup_coord_names(runner)
    mix_names = list(runner.current_schema.mixture_names)
    x = np.atleast_2d(np.asarray(res.x, float))
    xr = process_code_to_real(runner, x)[0]  # процесс → реальные единицы
    row: Dict[str, Any] = {"ветка": runner.branches[branch_id].name}
    for j, cn in enumerate(coord_names[:x.shape[1]]):
        row[cn] = round(float(xr[j]), 4)
    if batch_kg is not None and float(batch_kg) > 0:
        # iter97: масса отвеса — в единице проекта (см. mass_unit_of).
        mass_unit = mass_unit_of(runner)
        for j, cn in enumerate(mix_names):
            row[mass_column_label(cn, mass_unit)] = mass_from_kg(
                float(x[0, j]) * float(batch_kg), mass_unit)
    for pn, val in (res.properties or {}).items():
        row[f"{pn} (прогноз)"] = round(float(val), 4)
    row["d_overall"] = round(float(res.d_overall), 4)
    for pn, dv in (res.d_individual or {}).items():
        row[f"d[{pn}]"] = round(float(dv), 4)
    return pd.DataFrame([row])



def branch_recipe_with_binding(runner, branch_id, *,
                               batch_kg: Optional[float] = None,
                               n_candidates: int = 2000,
                               refine_iters: int = 200, n_starts: int = 5):
    """iter43.3 (§43.3): рецепт ветки x* + ``binding_report`` ОДНИМ прогоном.

    :func:`branch_recipe_dataframe` возвращает только таблицу (её сигнатура и
    Excel-выгрузка не меняются), а binding-отчёт нужен рядом — иначе пришлось бы
    гонять M8-argmax дважды. Возвращает ``(df, binding_report)``; отчёт —
    ``DesirabilityResult.binding_report`` (veto-статистика целей + chance).
    Чистая (без Streamlit)."""
    res = runner.optimize_xbest(branch_id, n_candidates=int(n_candidates),
                               refine_iters=int(refine_iters),
                               n_starts=int(n_starts))
    df = _recipe_row_dataframe(runner, branch_id, res, batch_kg=batch_kg)
    return df, dict(res.binding_report or {})


def binding_report_dataframe(report: Mapping[str, Any]) -> pd.DataFrame:
    """iter43.3 (§43.3): ``binding_report`` → таблица «что связывает оптимум».

    Строки — ограничения ДВУХ типов (колонка «тип»):

    * ``veto (цель)`` — desirability-цель: ``% пула`` = доля точек глобального
      пула с ``d_i = 0`` (порог допустимости), «в x*» = ``d_i`` в оптимуме;
    * ``вероятностное Pr`` — chance-ограничение: ``% пула`` = доля точек с
      ``Pr < 1−α``, «в x*» = вероятность в оптимуме, «порог» = ``1−α``.

    «выполнено в x*»: для цели — ``d_i > 0``; для chance — ``Pr ≥ 1−α`` (флаг
    ядра ``satisfied_at_optimum``). Чистая (без Streamlit)."""
    rows: List[Dict[str, Any]] = []
    for name, st_ in (report.get("specs") or {}).items():
        d_at = float(st_.get("d_at_optimum", 0.0))
        rows.append({
            "ограничение": name,
            "тип": "veto (цель)",
            "% пула под биндингом": round(100.0 * float(
                st_.get("frac_veto", 0.0)), 1),
            "в x*": round(d_at, 4),
            "порог": "d > 0",
            "выполнено в x*": "да" if d_at > 0.0 else "нет",
        })
    for name, ch in (report.get("chance") or {}).items():
        alpha = float(ch.get("alpha", 0.05))
        rows.append({
            "ограничение": name,
            "тип": "вероятностное Pr",
            "% пула под биндингом": round(100.0 * float(
                ch.get("frac_below", 0.0)), 1),
            "в x*": round(float(ch.get("prob_at_optimum", 0.0)), 4),
            "порог": round(1.0 - alpha, 4),
            "выполнено в x*": ("да" if ch.get("satisfied_at_optimum")
                               else "нет"),
        })
    return pd.DataFrame(rows)


def binding_report_caption(report: Mapping[str, Any]) -> str:
    """iter43.3 (§43.3): подпись «оптимум не найден» vs «оптимум ЗАПРЕЩЁН».

    CAMPAIGN_SPEC_PVC §7 требует различать две принципиально разные ситуации:

    * **оптимум ЗАПРЕЩЁН** — ограничение нарушено на ВСЁМ пуле (100 % точек под
      биндингом): допустимой области в этой геометрии нет — ослаблять
      ограничение или расширять область, добор точек не поможет;
    * **оптимум НЕ НАЙДЕН** — допустимые точки в пуле есть, но x* их не достиг:
      это вопрос поиска (n_candidates / refine / мультистарт), не постановки.

    Если все ограничения выполнены в x* — зелёная строка. Чистая (без
    Streamlit)."""
    n_pool = int(report.get("n_pool", 0) or 0)
    unmet: List[str] = []
    forbidden: List[str] = []
    for name, st_ in (report.get("specs") or {}).items():
        if float(st_.get("d_at_optimum", 0.0)) <= 0.0:
            unmet.append(name)
        if float(st_.get("frac_veto", 0.0)) >= 1.0 - 1e-12:
            forbidden.append(name)
    for name, ch in (report.get("chance") or {}).items():
        if not ch.get("satisfied_at_optimum", True):
            unmet.append(name)
        if float(ch.get("frac_below", 0.0)) >= 1.0 - 1e-12:
            forbidden.append(name)
    if forbidden:
        return (f"⛔ Оптимум ЗАПРЕЩЁН: {', '.join(sorted(set(forbidden)))} "
                f"нарушено во ВСЁМ пуле ({n_pool} точек) — допустимой области "
                "в этой геометрии нет. Ослабьте ограничение или расширьте "
                "область; добор точек не поможет (CAMPAIGN_SPEC_PVC §7).")
    if unmet:
        return (f"⚠️ Оптимум НЕ НАЙДЕН: {', '.join(sorted(set(unmet)))} не "
                f"выполнено в x*, но допустимые точки в пуле есть ({n_pool}) — "
                "это вопрос поиска: увеличьте пул кандидатов / итерации "
                "уточнения / число стартов (CAMPAIGN_SPEC_PVC §7).")
    return (f"✅ Все ограничения выполнены в x* (пул {n_pool} точек): оптимум "
            "лежит в допустимой области.")


def branch_recipe_excel_bytes(runner, branch_id, *,
                              batch_kg: Optional[float] = None,

                              n_candidates: int = 2000, refine_iters: int = 200,
                              n_starts: int = 5) -> bytes:
    """§17.6.1 (C3): рекомендованный рецепт ветки → xlsx-байты (кнопка скачивания).

    Лист «Рецепт» = :func:`branch_recipe_dataframe`. Чистый хелпер (без Streamlit)
    — тестируется напрямую; отдаёт готовые байты .xlsx (openpyxl)."""
    import io
    df = branch_recipe_dataframe(runner, branch_id, batch_kg=batch_kg,
                                 n_candidates=n_candidates,
                                 refine_iters=refine_iters, n_starts=n_starts)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        df.to_excel(xw, sheet_name="Рецепт", index=False)
    buf.seek(0)
    return buf.getvalue()



# ----------------------------------------------------------------------
# Чистые таблицы для показа (без Streamlit) — тестируемы напрямую
# ----------------------------------------------------------------------



_MONEY_RU = {cv.MONEY_ZEROED: "занулён (ZEROED)", cv.MONEY_ALIVE: "живой (ALIVE)",
             None: "—"}
_CHANGE_RU = {"inherited": "унаследовано как есть",
              "overridden_same_role": "тронуто, роль та же",
              "changed_by_objective": "изменено новой целью ветки"}

# Легенда §4-стопа: причина остановки раунда (двойной критерий §4/§6).
_STOP_RU: Dict[Optional[str], str] = {
    None: "▶ продолжать (есть куда и выгодно)",
    "ceil_reached": "🎯 потолок достигнут (ceil_reached)",
    "stagnation": "🛑 прогресс встал (stagnation)",
    "not_economical": "💸 невыгодно (not_economical)",
}

# Подсказка к полю «Значимость цели» (ядровый вес взвеш. геом-среднего d_i).
# Только текст UI — сам параметр в ядре остаётся ``DesirabilitySpec.weight``.
_WEIGHT_HELP = (
    "Значимость цели — её относительный приоритет в компромиссе между откликами. "
    "Итог ветки = взвешенное геометрическое среднее желательностей d_i: "
    "d_overall = (Π d_i^w)^(1/Σw). Больше значимость → оптимум сильнее тянется "
    "выполнить именно эту цель, жертвуя другими. Важны только ОТНОШЕНИЯ "
    "значимостей (равные = равная важность; умножить все на число — без эффекта). "
    "Не спасает от veto: если хоть одна d_i=0, итог=0 при любой значимости."
)



def role_table_dataframe(report: Dict[str, Any]) -> pd.DataFrame:
    """Role-репорт ветки → таблица для показа (контекст ветки уже зашит в report)."""
    rows = []
    for r in report["responses"]:
        rows.append({
            "отклик": r["response"],
            "роль": r["role_label"],
            "код": r["role_code"],
            "в цели": "да" if r["in_goal"] else "—",
            # Колонка строго строковая: у целей — число, у нецелевых — «—».
            # Смешение float/str ломает Arrow-сериализацию st.dataframe (варнинг
            # «Serialization … unsuccessful» и авто-приведение типа колонки «вес»).
            "вес": (f'{float(r["weight"]):g}' if r["weight"] is not None else "—"),
            "ден. канал ρ": _MONEY_RU.get(r["money_channel"], "—"),

            "покрытие": f'{r["coverage_measured"]}/{r["coverage_total"]}',
            "низк. покрытие": "⚠️" if r["low_coverage"] else "",
        })
    return pd.DataFrame(rows)


def spawn_review_dataframe(review: Dict[str, Any]) -> pd.DataFrame:
    """Review-сводка наследования ролей при spawn → таблица (Тр-8.1а/б/в)."""
    rows = []
    for r in review["responses"]:
        rows.append({
            "отклик": r["response"],
            "роль родителя": r["role_parent"],
            "роль ребёнка": r["role_child"],
            "изменение": _CHANGE_RU.get(r["change"], r["change"]),
            "ден. канал ρ (ребёнок)": _MONEY_RU.get(r["money_channel_child"], "—"),
        })
    return pd.DataFrame(rows)


def goal_editor_dataframe(runner, branch_id: str) -> pd.DataFrame:
    """Текущие цели ветки → таблица (§16.3): отклик, вид, диапазон, target, вес.

    Ветка — это НАБОР целей (мультицель): каждая цель несёт свой вид
    (``min``/``max``/``target``/``target_range``), диапазон ``[low, high]``
    (и ``target`` для target-типа; для плато P2.2 в колонке target показан
    диапазон ``[target_low, target_high]``) и вес геом-среднего. Читает
    ``branch.goal`` (read-only)."""
    br = runner.branches[branch_id]
    rows = []
    for resp, spec in (br.goal or {}).items():
        if spec.kind == "target_range":
            # P2.2: плато-таргет — в target-колонке диапазон, не точка
            tgt_show = (f"[{round(float(spec.target_low), 4)}, "
                        f"{round(float(spec.target_high), 4)}] (плато)")
        elif spec.target is not None:
            tgt_show = round(float(spec.target), 4)
        else:
            tgt_show = "—"
        rows.append({
            "цель (отклик)": resp,
            "вид": spec.kind,
            "low": round(float(spec.low), 4),
            "high": round(float(spec.high), 4),
            "target": tgt_show,
            "вес": round(float(spec.weight), 4),
        })
    return pd.DataFrame(rows)


def workbench_points_dataframe(runner, result: Dict[str, Any]) -> pd.DataFrame:
    """Долитые за раунд точки → таблица измеренных откликов (§16.4).

    ``result`` — выхлоп ``run_branch_round`` (через ``CampaignController.run_round``):
    берём ``y_new`` (n×P, порядок ``property_names``) и помечаем origin-тегом ветки
    (И-1: точки уже в общей базе, здесь только показ)."""
    y = np.atleast_2d(np.asarray(result.get("y_new"), float))
    if y.size == 0:
        return pd.DataFrame()
    cols = list(runner.property_names)
    df = pd.DataFrame(y[:, [runner.prop_index[c] for c in cols]], columns=cols)
    df.insert(0, "origin", f"branch:{result.get('branch')}")
    # blocking добора: только что залитые точки — последние в базе, их партия =
    # последний (максимальный) блок общей базы
    try:
        bl = list(runner.point_blocks())
        if len(bl) >= len(df):
            df.insert(1, "Блок", [int(b) for b in bl[-len(df):]])
            if getattr(runner, "block_names", {}) or {}:
                df.insert(2, "Партия", [block_display(runner, int(b))
                                        for b in bl[-len(df):]])
    except Exception:  # noqa: BLE001 — блок не критичен для показа
        pass
    return df


def experiment_index(base_count: int, n: int) -> pd.Index:
    """Сквозные 1-based номера опытов проекта для ``n`` новых точек.

    «Номер опыта» = позиция точки в ЕДИНОЙ общей базе (``runner.points``),
    куда опыты добавляются по порядку (seed, затем commit'ы веток). Для ещё
    не залитых предложенных точек это их БУДУЩИЕ номера: если в базе уже
    ``base_count`` опытов, новые получат ``base_count+1 … base_count+n``.
    Возвращает именованный (``«№ опыта»``) индекс для показа в таблицах.
    """
    start = int(base_count) + 1
    return pd.Index(range(start, start + int(n)), name="№ опыта")


def origin_label(runner, origin: str) -> str:
    """Человекочитаемый ярлык origin-тега для ПОКАЗА (сам тег не меняется).

    Origin-тег точки в общей базе каноничен и завязан на id ветки
    (``"seed"`` / ``"M2"`` / ``"branch:{id}"``, И-1): id стабилен, а имя ветки
    можно переименовать, поэтому в ДАННЫХ хранится id. Для таблиц UI подменяем
    ``"branch:{id}"`` на ``"{имя} ({id})"``; прочие теги — как есть.
    """
    if isinstance(origin, str) and origin.startswith("branch:"):
        bid = origin.split(":", 1)[1]
        br = runner.branches.get(bid)
        if br is not None:
            return f"{br.name} ({bid})"
    return str(origin)



# ----------------------------------------------------------------------
# Streamlit-рендер вкладки (тест — headless AppTest)
# ----------------------------------------------------------------------

def get_campaign_controller() -> Optional["cv.CampaignController"]:
    """Контроллер демо-кампании из session_state (или ``None``, если не создан)."""
    return st.session_state.get("campaign_ctrl")


def publish_ui_focus(section: str, **fields) -> None:
    """iter65 (ASSISTANT_SPEC): сообщить доку ассистента, ГДЕ сейчас пользователь.

    Док стоит в правой колонке и виден на каждом шаге; чтобы вопрос «объясни
    эту ось» имел смысл, ему нужен ФАКТ о месте — шаг потока, узел спеки,
    выбранная ветка. Пишем обычный словарь в ``st.session_state['ui_focus']``:
    поток не должен импортировать слой ассистента ради одной записи, а разбор
    словаря — чистая функция ``assistant.context.focus_from_state`` (её и
    проверяет тест).

    Страница показывает несколько секций сразу, поэтому фокусом объявляется
    САМАЯ КОНКРЕТНАЯ из активных: пока база пуста — стартовый дизайн, дальше —
    выбранная ветка. Ручной селектор узла в доке лишь уточняет этот факт.
    """
    focus = {"section": str(section)}
    focus.update({k: v for k, v in fields.items()
                  if v not in (None, "", [], ())})
    st.session_state["ui_focus"] = focus


def _flash(msg: str, kind: str = "success") -> None:
    """P0: отложенное уведомление — переживает ``st.rerun`` мутации.

    Мутации состояния завершаются ``st.rerun()`` (иначе таблицы ВЫШЕ кнопки
    показывали устаревшее состояние до следующего клика), а rerun стирает вывод
    текущего прогона. Сообщение складывается в session_state и показывается в
    начале следующего прогона (:func:`_show_flashes`)."""
    st.session_state.setdefault("camp_flash", []).append((str(kind), str(msg)))


def _show_flashes() -> None:
    """Показать и очистить отложенные уведомления (:func:`_flash`)."""
    for kind, msg in st.session_state.pop("camp_flash", []):
        getattr(st, kind, st.info)(msg)


def _invalidate_branch_caches() -> None:
    """P0: сбросить кеши дорогих расчётов после мутаций состояния.

    Кеши результатов (₽-объяснение канала ρ, рецепт x*) живут под ключами
    ``cache_*`` в session_state; после смены целей/весов/ролей/точек они
    устаревают и должны пересчитываться по кнопке заново."""
    for k in [k for k in st.session_state if str(k).startswith("cache_")]:
        st.session_state.pop(k, None)


def campaign_assistant_overview(
        ctrl: Optional["cv.CampaignController"] = None) -> Optional[Dict[str, Any]]:
    """Сводка кампании для ассистента/MCP (§16.1) или ``None``, если кампании нет.

    Берёт контроллер из ``session_state`` (либо переданный) и отдаёт
    ``campaign_overview`` с объяснением денежного канала ρ (``with_money=True``),
    но БЕЗ дорогого econ-MC (``compute_value=False``) — нужны роли, занулённый/
    живой канал и причина «почему за ρ есть/нет денег» (``reason_code``/``text``),
    а не точная ₽-оценка. Read-only (A0.6); ошибки гасятся в ``None``, чтобы мост
    к ассистенту/Cline никогда не ронял основной UI.
    """
    ctrl = ctrl if ctrl is not None else get_campaign_controller()
    if ctrl is None:
        return None
    try:
        return ctrl.overview(with_money=True, compute_value=False)
    except Exception:  # noqa: BLE001 — мост не должен ломать UI
        return None


def _rho_of(runner, branch_id: str) -> Optional[str]:
    pcfg = cv.branch_price_config(runner, branch_id)
    return pcfg["rho_property"] if pcfg else None


def _parse_names(text: str) -> List[str]:
    """Разобрать имена через запятую/точку-с-запятой в список (без пустых)."""
    return [t.strip() for t in str(text).replace(";", ",").split(",") if t.strip()]


def _parse_floats(text: str) -> Optional[List[float]]:
    """Разобрать числа через запятую/точку-с-запятой; ``None`` при нечисловом вводе."""
    try:
        return [float(v) for v in str(text).replace(";", ",").split(",")
                if str(v).strip()]
    except ValueError:
        return None


def parse_sampling_groups(text: str) -> List[List[str]]:
    """iter31: разобрать функциональные группы компонентов из текста.

    Формат: одна СТРОКА = одна группа, имена компонентов через запятую
    (пустые строки игнорируются). Валидацию имён/непересечения делает движок
    (``set_mixture_sampling_groups`` / ``add_branch``) — явные ошибки (A0.6).
    Чистая (без Streamlit) — тестируется напрямую.
    """
    groups: List[List[str]] = []
    for line in str(text).splitlines():
        names = _parse_names(line)
        if names:
            groups.append(names)
    return groups


def sampling_groups_to_text(groups) -> str:
    """iter31: группы → текст формы (обратное к :func:`parse_sampling_groups`)."""
    return "\n".join(", ".join(g) for g in (groups or []))


# ----------------------------------------------------------------------
# iter52 / P2.1-UI (UI_REVISION_SPEC) — ДИСКРЕТНЫЕ УРОВНИ process-осей в UI.
# Ядро (iter51) умеет проецировать план и argmax на сетку уровней, но задать
# сетку было НЕЧЕМ: из интерфейса «rotor_rpm: 400, 900» не вводилось, в
# паспорте не показывалось — политика кампании существовала только в коде.
# Хелперы ниже ЧИСТЫЕ (без Streamlit); нормализацию (сортировка, дубли,
# границы оси) делает ШТАТНЫЙ ``runner.set_process_levels`` (A0.6).
# ----------------------------------------------------------------------
def parse_process_levels(text: str) -> Dict[str, List[float]]:
    """iter52/P2.1-UI: разобрать дискретные уровни process-осей из текста формы.

    Формат: одна СТРОКА = одна ось, ``имя: уровень, уровень…`` в РЕАЛЬНЫХ
    единицах (``rotor_rpm: 400, 900``). Пустые строки игнорируются; ось без
    строки остаётся НЕПРЕРЫВНОЙ (выключать сетку надо отсутствием строки, а
    не пустым списком — иначе «уровней нет» неотличимо от «оси нет в сетке»).

    Здесь ловится только СИНТАКСИС (с номером строки). Смысловая валидация —
    имя оси против схемы, попадание уровня в границы, дубли и сортировка —
    остаётся за штатным :meth:`MixtureProcessRunner.set_process_levels`
    (единый источник правил, A0.6). Чистая (без Streamlit) — round-trip с
    :func:`process_levels_to_text`.
    """
    out: Dict[str, List[float]] = {}
    for ln, line in enumerate(str(text or "").splitlines(), start=1):
        if not line.strip():
            continue
        if ":" not in line:
            raise ValueError(
                f"Строка {ln}: ожидается «ось: уровень, уровень…» "
                f"(нет разделителя «:»): {line.strip()!r}.")
        name, rhs = line.split(":", 1)
        nm = name.strip()
        if not nm:
            raise ValueError(f"Строка {ln}: пустое имя оси: {line.strip()!r}.")
        vals = _parse_floats(rhs)
        if vals is None:
            raise ValueError(
                f"Строка {ln}: уровни оси «{nm}» — числа через запятую "
                f"(получено {rhs.strip()!r}).")
        if not vals:
            raise ValueError(
                f"Строка {ln}: у оси «{nm}» не задано ни одного уровня. "
                "Чтобы ось осталась непрерывной, не упоминайте её вовсе.")
        if nm in out:
            raise ValueError(
                f"Строка {ln}: ось «{nm}» указана повторно — перечислите все "
                "её уровни в ОДНОЙ строке.")
        out[nm] = vals
    return out


def process_levels_to_text(levels) -> str:
    """iter52: уровни → текст формы (обратное к :func:`parse_process_levels`)."""
    return "\n".join(
        f"{nm}: " + ", ".join(f"{float(v):g}" for v in vals)
        for nm, vals in (levels or {}).items())


def seed_levels_caption(runner, Xs) -> str:
    """iter52/P2.1-UI: подпись «план стоит на достижимых режимах» (чистая).

    Пусто (нет дискретных осей) → ПУСТАЯ строка: подпись «все оси непрерывны»
    у каждой таблицы плана была бы шумом (в паспорте кампании это состояние
    показывается явно). Если сетки заданы — перечисляем оси и проверяем сам
    план: точки вне сетки означают, что уровни задали ПОСЛЕ построения плана
    (например, загрузили проект и добавили политику) — это сигнал пересчитать
    план, а не повод блокировать фиксацию (A0.6).
    """
    levels = dict(getattr(runner, "process_levels", {}) or {})
    if not levels:
        return ""
    head = "⚙️ " + levels_caption(levels)
    X = np.atleast_2d(np.asarray(Xs, float))
    if X.size == 0:
        return head
    try:
        off = int(np.count_nonzero(
            np.abs(runner.snap_process_axes(X) - X).max(axis=1) > 1e-9))
    except (ValueError, IndexError):
        return head
    if off == 0:
        return (f"{head} Все {len(X)} точек плана стоят на уровнях — "
                "лаборатория поставит ровно то, что в таблице.")
    return (f"{head} ⚠️ {off} из {len(X)} точек ВНЕ сетки: уровни заданы "
            "после построения плана. Предложите план заново, иначе оператор "
            "поставит ближайший достижимый режим, а модель будет учиться на "
            "координатах из таблицы (A0.6 — не блокируем, но предупреждаем).")


# ----------------------------------------------------------------------
# P3.3 (UI_REVISION_SPEC) — связанные process-оси: чистые парсеры формы.
# Здесь ловится только СИНТАКСИС строки; смысловая валидация (имена осей,
# lo<hi, пересечение с достижимым диапазоном, ось не в двух связках,
# конфликт с уровнями) — за штатным ``runner.set_process_links`` (A0.6).
# ----------------------------------------------------------------------
def parse_process_links(text: str) -> List[Dict[str, Any]]:
    """P3.3: разобрать СВЯЗКИ process-осей из текста формы.

    Формат: одна СТРОКА = одна связка, ``имя: осьA - осьB : lo, hi`` в
    РЕАЛЬНЫХ единицах (``dT_head: T_adapter - T_plast : 10, 60``). Границу
    можно открыть звёздочкой (``*, 60`` — только верхний предел). Пустые
    строки игнорируются. Разность парсится по ОДНОМУ дефису — имена осей с
    дефисом этим каналом не задать (явная ошибка с подсказкой).

    Чистая (без Streamlit); round-trip с :func:`process_links_to_text`.
    Возвращает список словарей для
    :meth:`MixtureProcessRunner.set_process_links`.
    """
    out: List[Dict[str, Any]] = []
    for ln, line in enumerate(str(text or "").splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split(":")
        if len(parts) != 3:
            raise ValueError(
                f"Строка {ln}: ожидается «имя: осьA - осьB : lo, hi» "
                f"(два разделителя «:»): {line.strip()!r}.")
        name = parts[0].strip()
        if not name:
            raise ValueError(f"Строка {ln}: пустое имя производной величины: "
                             f"{line.strip()!r}.")
        expr = parts[1]
        sides = expr.split("-")
        if len(sides) != 2 or not sides[0].strip() or not sides[1].strip():
            raise ValueError(
                f"Строка {ln}: разность «{expr.strip()}» должна иметь вид "
                f"«осьA - осьB» (ровно один «-»; имена осей с дефисом этим "
                f"каналом задать нельзя).")
        a, b = sides[0].strip(), sides[1].strip()
        toks = [t.strip() for t in parts[2].split(",")]
        if len(toks) != 2:
            raise ValueError(
                f"Строка {ln}: полоса «{parts[2].strip()}» — два значения "
                f"через запятую («lo, hi»; открытая сторона — «*»).")
        bounds: List[Optional[float]] = []
        for t in toks:
            if t in ("*", ""):
                bounds.append(None)
                continue
            try:
                bounds.append(float(t))
            except ValueError:
                raise ValueError(
                    f"Строка {ln}: граница {t!r} не число (и не «*»).")
        out.append({"name": name, "minuend": a, "subtrahend": b,
                    "lo": bounds[0], "hi": bounds[1]})
    return out


def process_links_to_text(links) -> str:
    """P3.3: связки → текст формы (обратное к :func:`parse_process_links`).

    Принимает и ``ProcessLink``, и словари сериализации; ``±inf``/``None``
    пишется звёздочкой (открытая сторона полосы).
    """
    def _b(v) -> str:
        if v is None:
            return "*"
        v = float(v)
        return f"{v:g}" if np.isfinite(v) else "*"

    lines = []
    for lk in (links or []):
        if isinstance(lk, dict):
            nm, a, b = lk.get("name"), lk.get("minuend"), lk.get("subtrahend")
            lo, hi = lk.get("lo"), lk.get("hi")
        else:
            nm, a, b, lo, hi = (lk.name, lk.minuend, lk.subtrahend,
                                lk.lo, lk.hi)
        lines.append(f"{nm}: {a} - {b} : {_b(lo)}, {_b(hi)}")
    return "\n".join(lines)


def seed_links_caption(runner, Xs) -> str:
    """P3.3: подпись «план реализуем по связкам осей» (чистая).

    Пусто (связок нет) → ПУСТАЯ строка (как :func:`seed_levels_caption` —
    подпись у каждой таблицы была бы шумом; в паспорте состояние показано
    явно). Иначе — перечень связок + проверка реализуемости самого плана
    (:meth:`linked_axes_report`): точки вне полосы означают, что связки
    задали ПОСЛЕ построения плана — сигнал пересчитать, а не блокировка
    (A0.6).
    """
    links = list(getattr(runner, "process_links", []) or [])
    if not links:
        return ""
    head = "🔗 " + links_caption(links)
    X = np.atleast_2d(np.asarray(Xs, float))
    if X.size == 0:
        return head
    try:
        reports = runner.linked_axes_report(X)
    except (ValueError, IndexError):
        return head
    if not reports:
        return head          # обе оси связки вне текущей фазы
    off = int(sum(r["n_off"] for r in reports))
    if off == 0:
        return (f"{head} Все {len(X)} точек плана реализуемы — разности "
                "осей в полосе железа.")
    return (f"{head} ⚠️ {off} наруш. полосы в плане: связки заданы после "
            "построения плана. Предложите план заново, иначе оператор "
            "поставит достижимый перепад, а модель будет учиться на "
            "координатах из таблицы (A0.6 — не блокируем, но предупреждаем).")



# ----------------------------------------------------------------------
# iter41 (UI_REVISION_SPEC §41) — чистые хелперы phr-спеки и паспорта
# кампании (без Streamlit, тестируются напрямую)
# ----------------------------------------------------------------------
_MODE_PHR = "phr-спека (JSON)"


def parse_phr_spec_json(text: str) -> PhrSpec:
    """iter41.1: разобрать phr-спеку из JSON-текста формы/файла.

    Формат — список узлов :meth:`PhrSpec.from_dicts` (тот же, что
    :meth:`PhrSpec.to_dicts` → входит в ``spec_hash``). Ошибки формата
    JSON заворачиваются в человекочитаемый ``ValueError``; ошибки
    КОНСТРУКТОРА спеки (циклы, ссылки, пустые пересечения) — наружу как
    есть: они уже человекочитаемы и указывают на узел (A0.6).
    """
    s = str(text or "").strip()
    if not s:
        raise ValueError("Пустой ввод: вставьте JSON-список узлов phr-спеки "
                         "(формат PhrSpec.from_dicts).")
    try:
        data = json.loads(s)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Некорректный JSON (строка {exc.lineno}, позиция {exc.colno}): "
            f"{exc.msg}.") from exc
    if isinstance(data, dict):
        # iter46/B6: обёртка схемы v2 {"spec_version": 2, "nodes": [...]};
        # объект БЕЗ 'nodes' — это не обёртка, а ошибка формата (например,
        # один узел объектом вместо списка) — прежнее понятное сообщение.
        if "nodes" not in data:
            raise ValueError(
                "Ожидался JSON-СПИСОК узлов ([{...}, ...]) или обёртка "
                "{\"spec_version\": 2, \"nodes\": [...]}, получен объект "
                f"с ключами {sorted(data)}.")
        return PhrSpec.from_dicts(data)
    if not isinstance(data, list):
        raise ValueError("Ожидался JSON-СПИСОК узлов ([{...}, ...]) или "
                         "обёртка {\"spec_version\": 2, \"nodes\": [...]}, "
                         f"получен {type(data).__name__}.")
    if not all(isinstance(d, dict) for d in data):
        raise ValueError("Каждый узел спеки должен быть JSON-объектом "
                         "{\"name\": ..., \"mode\"/\"role\": ...}.")
    return PhrSpec.from_dicts(data)


def phr_spec_summary_dataframe(spec: PhrSpec) -> pd.DataFrame:
    """iter41.1 (+iter50/P1.3): сводка узлов спеки — узел / РОЛЬ / режим /
    lo / hi / ref / cap_to / cap_ratio / min_phr / max_phr / scale /
    «компонент смеси?» (лист DAG).

    Для ``fixed``-узлов lo=hi=value (честный вырожденный интервал);
    у ``share_closure`` диапазон ПРОИЗВОДНЫЙ (iter46/B2).

    iter50/P1.3: роль (:meth:`PhrSpec.role_of` — тот же источник, что и
    сериализация), технологические лимиты ``min_phr``/``max_phr``
    (iter45/B1) и шкала оси ``scale`` (iter47/B5) были невидимы из UI:
    пользователь не мог сверить с таблицей кампании ни «CPE ≥ 3 phr», ни
    «TiO₂ по логу» — а это ЧАСТЬ ГЕОМЕТРИИ и часть ``spec_hash``.
    ``min_phr``/``max_phr`` отсутствуют как ``NaN`` (числовая колонка), а
    не «—»: пустая ячейка не должна выглядеть как значение.

    Чистая (без Streamlit) — тестируется напрямую."""
    leaves = set(spec.component_names)
    rows: List[Dict[str, Any]] = []
    for nd in spec.nodes:
        if nd.mode == "fixed":
            lo, hi = float(nd.value), float(nd.value)
        elif nd.mode == "share_closure":
            # iter46/B2: у closure диапазон ПРОИЗВОДНЫЙ [1−φᵁ, 1−φᴸ] —
            # показываем его, а не сентинель (0, 0)
            lo, hi = map(float, spec.share_base_bounds(nd.name))
        else:
            lo, hi = float(nd.lo), float(nd.hi)
        rows.append({
            "узел": nd.name, "роль": spec.role_of(nd.name),
            "режим": nd.mode, "lo": lo, "hi": hi,
            "ref": nd.ref or "",
            "cap_to": ", ".join(nd.cap_refs),
            "cap_ratio": float(nd.cap_ratio) if nd.cap_refs else np.nan,
            "min_phr": (np.nan if nd.min_phr is None else float(nd.min_phr)),
            "max_phr": (np.nan if nd.max_phr is None else float(nd.max_phr)),
            "scale": str(nd.scale),
            "компонент смеси": nd.name in leaves,
        })
    return pd.DataFrame(rows)


def phr_spec_policy_caption(spec: PhrSpec) -> str:
    """iter50/P1.3: одна строка о ГЕОМЕТРИЧЕСКОЙ политике спеки —
    схема, q/dim_z, ``group_order``, лог-оси, узлы с техлимитами, хеш.

    Всё перечисленное входит в ``spec_hash`` (iter46–48), но до iter50 в
    интерфейсе не показывалось: две спеки с разным приоритетом групп или
    разной шкалой оси выглядели одинаково, а планы давали разные. Чистая
    (без Streamlit)."""
    log_axes = [nd.name for nd in spec.nodes if nd.scale == "log"]
    limited = [nd.name for nd in spec.nodes
               if nd.min_phr is not None or nd.max_phr is not None]
    order = list(getattr(spec, "group_order", []) or [])
    parts = [f"схема v{int(getattr(spec, 'schema_version', 1))}",
             f"компонентов q={spec.q}", f"z-осей {spec.dim_z}"]
    parts.append("приоритет групп (group_order): " + (" → ".join(order)
                 if order else "не задан"))
    parts.append("лог-оси (сэмплинг по ln phr): "
                 + (", ".join(log_axes) if log_axes else "нет"))
    parts.append("техлимиты min/max_phr: "
                 + (", ".join(limited) if limited else "нет"))
    return (" · ".join(parts)
            + f". spec_hash {spec.spec_hash()[:12]}… — всё перечисленное "
              "входит в отпечаток: смена шкалы, лимита или порядка групп "
              "меняет хеш и геометрию плана.")


# --- iter50/P1.3: блок «эффективные границы точки» (контракт iter49/B7) ---
# Метки active контракта — «что именно ограничивает точку». Словарь нужен
# для подписи: сырые метки стабильны (часть контракта ядра, на них опираются
# тесты), а лаборанту нужен русский смысл.
ACTIVE_LABEL_RU: Dict[str, str] = {
    "fixed": "фиксированное значение узла",
    "range": "заявленный интервал спеки",
    "derived": "производный диапазон замыкания (closure)",
    "window": "окно тотала группы (phr-лимиты членов)",
    "cap": "динамический потолок cap_ratio·Σ(cap_to) в ЭТОЙ точке",
    "min_phr": "технологический минимум узла (phr)",
    "max_phr": "технологический лимит узла (phr)",
    "partners": "партнёры по группе (Σφ = 1)",
}

_COORD_KIND = {
    "fixed": "phr", "absolute": "phr", "ratio_to": "коэффициент",
    "share_of": "доля", "share_free": "доля", "share_closure": "доля",
    "share_simplex": "доля",
}


def point_bounds_dataframe(spec: PhrSpec, x_fractions: Sequence[float], *,
                           delta_phr: Optional[float] = None
                           ) -> pd.DataFrame:
    """iter50/P1.3: ЭФФЕКТИВНЫЕ границы каждого узла В ЭТОЙ ТОЧКЕ.

    Вход — состав в ДОЛЯХ (как его отдаёт движок: строка seed-плана, x*
    ветки); phr восстанавливается :meth:`PhrSpec.fractions_to_phr`, всё
    остальное берётся из контракта ядра :meth:`PhrSpec.point_report`
    (iter49/B7) — геометрия в UI НЕ дублируется.

    | колонка | смысл |
    |---|---|
    | узел / роль | структура спеки (:meth:`PhrSpec.role_of`) |
    | координата | в чём измеряется узел: phr / доля / коэффициент |
    | значение | значение координаты в точке |
    | phr | значение узла в phr (у тоталов — сумма детей) |
    | lo / hi | эффективные границы координаты В ЭТОЙ точке |
    | активна lo / активна hi | КАКОЕ ограничение задало границу |
    | в границах | ✓ / ✗ (номинал внутри эффективных границ) |

    Зачем: условные границы §4 спеки (немонотонная ``hi_φ(T)``) из
    интерфейса не сверялись вообще — «почему план не даёт такую точку»
    оставалось без ответа. Нарушения НЕ блокируют (A0.6): это диагностика.

    Чистая (без Streamlit) — тестируется напрямую."""
    p_nom = spec.fractions_to_phr(np.asarray(x_fractions, dtype=float).ravel())
    rep = spec.point_report(p_nom, delta_phr=delta_phr)
    rows: List[Dict[str, Any]] = []
    for nm, b in rep.effective_bounds.items():
        inside = (b.lo - 1e-6) <= b.coord <= (b.hi + 1e-6) and b.lo <= b.hi
        rows.append({
            "узел": nm,
            "роль": spec.role_of(nm),
            "координата": _COORD_KIND.get(b.mode, b.mode),
            "значение": round(float(b.coord), 6),
            "phr": round(float(b.phr), 4),
            "lo": round(float(b.lo), 6),
            "hi": round(float(b.hi), 6),
            "активна lo": b.active_lo,
            "активна hi": b.active_hi,
            "в границах": "✓" if inside else "✗",
        })
    return pd.DataFrame(rows)


def point_bounds_caption(df: pd.DataFrame) -> str:
    """iter50/P1.3: подпись под таблицей эффективных границ — расшифровка
    ТОЛЬКО тех меток ``active``, которые в этой точке реально встретились
    (глоссарий на восемь строк никто не читает), и счётчик узлов вне
    границ. Чистая (без Streamlit)."""
    if df is None or df.empty:
        return "Точка не разобрана: таблица границ пуста."
    labels: List[str] = []
    for col in ("активна lo", "активна hi"):
        for v in df[col]:
            if v not in labels:
                labels.append(str(v))
    gloss = "; ".join(f"{lab} — {ACTIVE_LABEL_RU.get(lab, lab)}"
                      for lab in labels)
    bad = int((df["в границах"] == "✗").sum())
    tail = ("все узлы внутри эффективных границ"
            if bad == 0 else
            f"⚠️ вне границ: {bad} узл. — точка не принадлежит геометрии "
            f"спеки (диагностика, фиксация не блокируется, A0.6)")
    return (f"Границы посчитаны ДЛЯ ЭТОЙ точки (контракт ядра, iter49/B7): "
            f"cap/окно тотала/партнёры зависят от самой точки. "
            f"Метки: {gloss}. {tail}.")



def phr_spec_fraction_dataframe(spec: PhrSpec) -> pd.DataFrame:
    """iter41.1: интервалы phr компонентов (:meth:`PhrSpec.phr_intervals`)
    и рассчитанные ДОЛИ для mixture-блока (:meth:`PhrSpec.fraction_bounds`)
    — аналог таблицы режима «Массовые части». Индекс = компоненты смеси."""
    iv = spec.phr_intervals()
    lo, hi = spec.fraction_bounds()
    return pd.DataFrame(
        {"phr lo": [iv[nm][0] for nm in spec.component_names],
         "phr hi": [iv[nm][1] for nm in spec.component_names],
         "доля L": np.round(lo, 6), "доля U": np.round(hi, 6)},
        index=list(spec.component_names))


def weighing_delta_phr(step_g: float, grams_per_phr: float) -> float:
    """iter42.2: разрешение навески δ в phr из ПАРАМЕТРОВ ЛАБОРАТОРИИ.

    ``δ = шаг весов (г) / (г на 1 phr)``. Пример CAMPAIGN_SPEC_PVC §5:
    весы 0.1 г при загрузке 5 г на 1 phr → δ = 0.02 phr. Оба аргумента
    строго положительны: нулевой шаг весов означал бы бесконечное
    разрешение (правило премикса выродилось бы), нулевая загрузка —
    неопределённый перевод г → phr. Чистая (без Streamlit)."""
    step = float(step_g)
    gpp = float(grams_per_phr)
    if step <= 0:
        raise ValueError("Шаг весов должен быть > 0 г (иначе разрешение "
                         "навески не определено).")
    if gpp <= 0:
        raise ValueError("Загрузка «г на 1 phr» должна быть > 0 (иначе "
                         "перевод граммов в phr не определён).")
    return step / gpp


#: iter83: минимум шагов весов на навеску, ниже которого дозировка «грубая».
#: 20 шагов ⇒ относительная погрешность ≥ 5% — тот же порог, что у правила
#: премикса (:func:`premix_required`, threshold=0.05), только в другой
#: проекции: премикс смотрит на РАБОЧИЙ ДИАПАЗОН оси, а этот порог — на саму
#: НАВЕСКУ. Ось может иметь широкий диапазон (премикс не нужен) и при этом
#: мизерную нижнюю дозу, которую весы не берут — это разные отказы.
BATCH_MIN_STEPS = 20

#: Вердикты хелпера навески (от худшего к лучшему): порядок задаёт приоритет
#: показа в предупреждении при сборке проекта.
BATCH_VERDICT_IMPOSSIBLE = "невозможно"
BATCH_VERDICT_COARSE = "грубо"
BATCH_VERDICT_PREMIX = "премикс"
BATCH_VERDICT_OK = "ок"
BATCH_VERDICT_ZERO = "низ 0"
BATCH_VERDICT_ORDER = (BATCH_VERDICT_IMPOSSIBLE, BATCH_VERDICT_COARSE,
                       BATCH_VERDICT_PREMIX, BATCH_VERDICT_ZERO,
                       BATCH_VERDICT_OK)


def batch_sigma_phr(spec: PhrSpec) -> Tuple[float, float]:
    """iter83: статический интервал Σphr спеки по ЛИСТЬЯМ (``lo``, ``hi``).

    Суммируются именно ЛИСТЬЯ (``component_names``), а не все узлы
    ``phr_intervals()``: узел-тотал группы равен сумме своих детей, и сложение
    всех узлов подряд считало бы группы дважды. Число нужно и хелперу
    навески, и подписям UI, и тестам — поэтому отдельная функция.

    **iter84:** сама сумма считается ЯДРОМ (:meth:`PhrSpec.sigma_phr_bounds`),
    здесь остаётся только имя, привычное слою UI. Причина переноса: то же
    число независимо считал инструмент ассистента, и там жила ошибка двойного
    счёта тоталов групп — окно технолога и ответ помощника показывали разные
    Σphr. Одна геометрия обязана давать одно число.
    Чистая (без Streamlit)."""
    return spec.sigma_phr_bounds()


def batch_grams_per_phr(spec: PhrSpec, batch_kg: float) -> float:
    """iter83: ``г на 1 phr`` из ВЕСА ЗАМЕСА — то, что просит ядро.

    Пользователь вводит вес одного замеса рецепта (кг) — величину, которую в
    цехе действительно знают. Ядру (:meth:`MixtureProcessRunner.
    set_weighing_resolution`) нужен масштаб ``г/phr``: он один на кампанию,
    иначе ``δ_phr`` не определён. Перевод идёт по ВЕРХУ Σphr спеки::

        г/phr = вес_замеса_г / Σphr_max

    Почему по верху: Σphr от рецепта к рецепту плавает (границы узлов
    независимы), а масштаб обязан быть ОДИН. Верх Σphr даёт наименьший
    ``г/phr`` ⇒ наибольшую ``δ_phr`` ⇒ самую осторожную оценку разрешения:
    если навеска берётся при таком масштабе, она берётся на всём плане.
    Занижать ``δ`` опаснее — это молча обещало бы точность, которой нет.

    Чистая (без Streamlit). ``batch_kg > 0``.
    """
    kg = float(batch_kg)
    if kg <= 0:
        raise ValueError("Вес одного замеса рецепта должен быть > 0 кг "
                         "(иначе перевод навески в граммы не определён).")
    _, sigma_hi = batch_sigma_phr(spec)
    if sigma_hi <= 0:
        raise ValueError("Суммарный phr компонентов спеки не положителен — "
                         "перевод веса замеса в «г на 1 phr» не определён.")
    return kg * 1000.0 / sigma_hi


def batch_kg_from_grams_per_phr(spec: Optional[PhrSpec],
                                grams_per_phr: Any) -> float:
    """iter83: ОБРАТНЫЙ перевод «г на 1 phr» → вес замеса, кг.

    Нужен префиллу формы: раннер хранит масштаб ядра, а поле показывает вес
    замеса. Точное обращение :func:`batch_grams_per_phr` (тот же верх Σphr),
    поэтому «собрать проект → загрузить → собрать снова» не сдвигает паспорт.

    ``0.0`` («не задано») возвращается, когда переводить нечем или нечего: нет
    спеки (Σphr неизвестна), масштаб не задан/не число, вырожденная спека.
    Выдумывать вес замеса в этих случаях нельзя — в поле попало бы
    правдоподобное, но неверное число. Чистая (без Streamlit)."""
    if spec is None:
        return 0.0
    try:
        gpp = float(grams_per_phr)
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(gpp) or gpp <= 0:
        return 0.0
    _, sigma_hi = batch_sigma_phr(spec)
    if sigma_hi <= 0:
        return 0.0
    return gpp * sigma_hi / 1000.0


def batch_weighing_report(spec: PhrSpec, batch_kg: float, step_g: float, *,
                          min_steps: int = BATCH_MIN_STEPS) -> pd.DataFrame:
    """iter83: ДОСТИЖИМ ЛИ ОТВЕС при этом весе замеса и этих весах.

    Маршрут расчёта — тот, которым думает технолог (решение 12.08.2026):
    массовые части спеки → массовые ДОЛИ (:meth:`PhrSpec.fraction_bounds`) →
    граммы через вес замеса → сравнение с ценой деления весов::

        навеска_min_г = доля_L · вес_замеса_г

    ``г/phr`` в этой цепочке не участвует: он нужен ядру для ``δ_phr``, но
    вводить его человеку незачем — и оценка навески ЧЕРЕЗ него систематически
    завышает мелкость варьируемых осей (Σphr_max недостижим: у групп сумма
    долей = 1, у capped-осей работает потолок).

    Доли берутся по БОКСУ ``fraction_bounds`` (без сэмплирования): бокс
    СОДЕРЖИТ образ decode, то есть его низ ≤ фактического минимума доли ⇒
    расчётная навеска ≤ фактической. Ошибка в безопасную сторону: хелпер
    может перестраховаться, но не пропустит невзвешиваемый компонент.

    Вердикты: ``невозможно`` (навеска меньше цены деления), ``грубо``
    (меньше ``min_steps`` шагов), ``премикс`` (:func:`premix_required` по
    РАБОЧЕМУ ДИАПАЗОНУ оси), ``низ 0`` (доля_L = 0 — компонент может
    отсутствовать, отвес не нормируется), ``ок`` (прямая навеска).

    A0.6: это ДИАГНОСТИКА. Ничего не блокируется и не подгоняется — решение
    (премикс, другой замес, другие весы) за технологом.

    Чистая (без Streamlit) — тестируется напрямую.
    """
    kg = float(batch_kg)
    step = float(step_g)
    if kg <= 0:
        raise ValueError("Вес одного замеса рецепта должен быть > 0 кг.")
    if step <= 0:
        raise ValueError("Цена деления весов должна быть > 0 г.")
    batch_g = kg * 1000.0
    iv = spec.phr_intervals()
    lo_x, hi_x = spec.fraction_bounds()
    delta = step / batch_grams_per_phr(spec, kg)
    rows: List[Dict[str, Any]] = []
    for j, nm in enumerate(spec.component_names):
        x_lo = float(lo_x[j])
        grams = x_lo * batch_g
        p_lo, p_hi = float(iv[nm][0]), float(iv[nm][1])
        wide = p_hi > p_lo + 1e-9
        steps: Optional[float]
        err: Optional[float]
        if x_lo <= 0.0:
            # Низ диапазона = 0: компонент МОЖЕТ отсутствовать. Отвес по нулю
            # не нормируется (шагов ∞, погрешность ∞) — это не отказ весов, и
            # вердикт «невозможно» здесь был бы ложной тревогой.
            verdict = BATCH_VERDICT_ZERO
            steps = err = None
        else:
            steps = grams / step
            err = 100.0 * step / grams
            if grams < step:
                verdict = BATCH_VERDICT_IMPOSSIBLE
            elif steps < float(min_steps):
                verdict = BATCH_VERDICT_COARSE
            elif wide and premix_required(delta, p_lo, p_hi):
                verdict = BATCH_VERDICT_PREMIX
            else:
                verdict = BATCH_VERDICT_OK
        rows.append({
            "компонент": nm,
            "доля L": round(x_lo, 6),
            "доля U": round(float(hi_x[j]), 6),
            "навеска min, г": round(grams, 4),
            "шагов весов": None if steps is None else round(steps, 1),
            "погрешность, %": None if err is None else round(err, 3),
            "phr lo": round(p_lo, 4),
            "phr hi": round(p_hi, 4),
            "вердикт": verdict,
        })
    return pd.DataFrame(rows)


def batch_weighing_problems(df: pd.DataFrame) -> Dict[str, List[str]]:
    """iter83: проблемные компоненты по вердиктам — ``{вердикт: [имена]}``.

    Только «плохие» вердикты (``невозможно`` / ``грубо`` / ``премикс``);
    пустой словарь = отвес достижим везде. Отдельная функция, чтобы подпись,
    предупреждение при сборке проекта и тесты читали ОДИН источник.
    Чистая (без Streamlit)."""
    out: Dict[str, List[str]] = {}
    if df is None or df.empty:
        return out
    for verdict in (BATCH_VERDICT_IMPOSSIBLE, BATCH_VERDICT_COARSE,
                    BATCH_VERDICT_PREMIX):
        names = [str(v) for v in df.loc[df["вердикт"] == verdict, "компонент"]]
        if names:
            out[verdict] = names
    return out


def batch_weighing_caption(spec: PhrSpec, batch_kg: float, step_g: float, *,
                           min_steps: int = BATCH_MIN_STEPS) -> str:
    """iter83: подпись под таблицей навески — масштаб, Σphr и проблемные оси.

    Проблемы называются ИМЕНАМИ (не «3 компонента»): технолог должен видеть,
    что именно не взвешивается, иначе предупреждение — шум, а не действие.
    Чистая (без Streamlit)."""
    df = batch_weighing_report(spec, batch_kg, step_g, min_steps=min_steps)
    s_lo, s_hi = batch_sigma_phr(spec)
    gpp = batch_grams_per_phr(spec, batch_kg)
    delta = float(step_g) / gpp
    parts = [f"Замес {float(batch_kg):g} кг при цене деления "
             f"{float(step_g):g} г: Σphr спеки {s_lo:.4g}…{s_hi:.4g} ⇒ "
             f"масштаб {gpp:.4g} г на 1 phr (по верху Σphr — осторожная "
             f"оценка), δ = {delta:.4g} phr."]
    problems = batch_weighing_problems(df)
    for verdict, text in (
            (BATCH_VERDICT_IMPOSSIBLE,
             "НЕ взвешиваются (навеска меньше цены деления)"),
            (BATCH_VERDICT_COARSE,
             f"взвешиваются грубо (меньше {int(min_steps)} шагов весов)"),
            (BATCH_VERDICT_PREMIX, "требуют премикса")):
        if verdict in problems:
            parts.append(f"⚠️ {text}: {', '.join(problems[verdict])}.")
    if not problems:
        parts.append("Все компоненты берутся прямой навеской.")
    parts.append("Диагностика: ничего не блокируется (A0.6) — решение "
                 "(премикс, другой замес, другие весы) за вами.")
    return " ".join(parts)


def recipe_weighing_dataframe(spec: PhrSpec, x_fractions: Sequence[float],
                              delta_phr: float, *,
                              grams_per_phr: Optional[float] = None
                              ) -> pd.DataFrame:
    """iter42.3: карта НАВЕСКИ одного рецепта — nominal / actual / премикс.

    Вход — состав в ДОЛЯХ (как его отдаёт движок: seed-план, x* ветки);
    phr восстанавливается :meth:`PhrSpec.fractions_to_phr` по fixed-якорю
    спеки. Всё остальное берётся из контракта ядра
    :meth:`PhrSpec.point_report` (iter49) — логика навески не дублируется:

    | колонка | источник |
    |---|---|
    | компонент | ``spec.component_names`` |
    | phr nominal | ``fractions_to_phr(x)`` |
    | phr actual | ``quantize_recipe(p, δ).p_actual`` (внутри point_report) |
    | граммы actual | ``p_actual · г/phr`` (если задана загрузка) |
    | премикс | ``premix_required`` по ``phr_intervals``; «—» = неприменимо |
    | нарушение | строки ``violations``, относящиеся к этому узлу |

    ⚠️ Дозируйте и фиксируйте ФАКТИЧЕСКИЕ значения (actual): модель должна
    видеть actual, а не nominal (CAMPAIGN_SPEC_PVC §5). Нарушения НЕ
    блокируют — это диагностика (A0.6), решение за пользователем.

    Чистая (без Streamlit) — тестируется напрямую."""
    p_nom = spec.fractions_to_phr(np.asarray(x_fractions, dtype=float).ravel())
    rep = spec.point_report(p_nom, delta_phr=float(delta_phr))
    actual = rep.phr_actual
    rows: List[Dict[str, Any]] = []
    for j, nm in enumerate(spec.component_names):
        pm = rep.premix.get(nm)
        row: Dict[str, Any] = {
            "компонент": nm,
            "phr nominal": round(float(p_nom[j]), 4),
            "phr actual": round(float(actual[j]), 4),
        }
        if grams_per_phr is not None and float(grams_per_phr) > 0:
            row["граммы actual"] = round(
                float(actual[j]) * float(grams_per_phr), 4)
        row["премикс"] = "—" if pm is None else ("да" if pm else "нет")
        row["нарушение"] = "; ".join(
            v.split(": ", 1)[1] if ": " in v else v
            for v in rep.violations if v.startswith(f"{nm}: "))
        rows.append(row)
    return pd.DataFrame(rows)


def weighing_caption(spec: PhrSpec, delta_phr: float) -> str:
    """iter42.3: подпись под картой навески — δ, сколько осей требует
    премикса и обязательное требование фиксировать actual."""
    iv = spec.phr_intervals()
    need = [nm for nm in spec.component_names
            if iv[nm][1] > iv[nm][0] + 1e-9
            and premix_required(float(delta_phr), *iv[nm])]
    part = (f"премикс нужен для {len(need)} осей ({', '.join(need)})"
            if need else "все оси читаются прямой навеской")
    return (f"δ = {float(delta_phr):g} phr · {part}. Дозируйте и фиксируйте "
            f"ФАКТИЧЕСКИЕ значения (actual): модель должна видеть actual, "
            f"а не nominal (CAMPAIGN_SPEC_PVC §5).")


def snap_design_to_grid(spec: PhrSpec, X, delta_phr: float) -> np.ndarray:
    """iter42.4: снап ПЛАНА к δ-сетке весов — фиксируется ACTUAL, не nominal.

    Вход — составной план ``X`` (n × (q+d)): первые ``spec.q`` столбцов —
    mixture-ДОЛИ, остальные (процесс) НЕ трогаются. Каждая строка идёт
    ``доли → phr (fractions_to_phr) → quantize_recipe(δ).p_actual → доли``.

    Зачем ДО фиксации: лаборант физически навесит кратное шагу весов, и если
    зафиксировать номинал, модель будет учиться на координатах, которых в
    стакане не было (CAMPAIGN_SPEC_PVC §5). Операция ИДЕМПОТЕНТНА: точка,
    уже стоящая на δ-сетке, не двигается — поэтому безопасно применять на
    каждом прогоне UI. Чистая (без Streamlit)."""
    X = np.atleast_2d(np.asarray(X, dtype=float)).copy()
    q = int(spec.q)
    if X.shape[1] < q:
        raise ValueError(
            f"snap_design_to_grid: в плане {X.shape[1]} координат, а спека "
            f"описывает {q} компонентов смеси.")
    for i in range(len(X)):
        p_nom = spec.fractions_to_phr(X[i, :q])
        p_act = spec.quantize_recipe(p_nom, float(delta_phr)).p_actual
        X[i, :q] = spec.to_fractions(p_act)
    return X


def seed_weighing_dataframe(runner, spec: PhrSpec, X, delta_phr: float, *,
                            grams_per_phr: Optional[float] = None
                            ) -> pd.DataFrame:
    """iter42.4: карта навески ВСЕГО плана в ДЛИННОМ формате (показ/Excel).

    Строка = «опыт × компонент» (а не 3·q колонок на опыт: при q≈19 широкая
    таблица нечитаема и в Excel, и на экране). Колонки: «№ опыта» +
    результат :func:`recipe_weighing_dataframe` по этой строке плана.
    Номера опытов — БУДУЩИЕ номера в общей базе (:func:`experiment_index`).
    Чистая (без Streamlit)."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    nums = list(experiment_index(len(getattr(runner, "points", []) or []),
                                 len(X)))
    frames: List[pd.DataFrame] = []
    for i in range(len(X)):
        df = recipe_weighing_dataframe(spec, X[i, :spec.q], delta_phr,
                                       grams_per_phr=grams_per_phr)
        df.insert(0, "№ опыта", nums[i])
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------------
# iter41.4 (расширение §41.1) — ИЕРАРХИЧЕСКИЙ ручной ввод спеки.
#
# Рецептура в лаборатории мыслится группами («стабилизатор 3.5…5 phr, внутри
# PF711 60…100 %»), а не плоским списком узлов DAG. Дерево ввода — ПЛОСКИЙ
# список блоков верхнего уровня, каждый из которых либо ГРУППА (узел-тотал +
# доли-дети share_of), либо ОДИНОЧНЫЙ узел (absolute / fixed / ratio_to).
# Порядок блоков и порядок детей задаёт пользователь: он входит в spec_hash
# (перестановка узлов — другая мера сэмплера, iter35), поэтому кнопки ▲/▼ —
# не косметика, а часть спецификации.
#
# Дерево JSON-native (списки/словари/числа/строки) — переживает session_state
# и сериализацию. Все функции ниже ЧИСТЫЕ (без Streamlit).
# ----------------------------------------------------------------------
PHR_TOTAL_MODES = ("absolute", "fixed")
PHR_SINGLE_MODES = ("absolute", "fixed", "ratio_to")


def phr_group_block(name: str, *, total_mode: str = "absolute",
                    lo: float = 0.0, hi: float = 0.0, value: float = 0.0,
                    children: Optional[Sequence[Mapping[str, Any]]] = None
                    ) -> Dict[str, Any]:
    """iter41.4: блок-ГРУППА дерева ввода (узел-тотал + доли-дети).

    ``total_mode='absolute'`` — тотал группы phr ∈ [lo, hi] (наполнитель
    5…25 phr); ``'fixed'`` — тотал константа (смола = 100). Дети —
    словари ``{"name", "lo", "hi"}`` с ДОЛЯМИ группы (0…1)."""
    return {"kind": "group", "name": str(name), "total_mode": str(total_mode),
            "lo": float(lo), "hi": float(hi), "value": float(value),
            "children": [dict(c) for c in (children or [])]}


def phr_single_block(name: str, *, mode: str = "absolute", lo: float = 0.0,
                     hi: float = 0.0, value: float = 0.0, ref: str = "",
                     cap_to: Any = "", cap_ratio: float = 0.0,
                     scale: str = "linear") -> Dict[str, Any]:
    """iter41.4: блок-ОДИНОЧНЫЙ узел дерева ввода (компонент вне групп).

    ``absolute`` — phr ∈ [lo, hi] (опц. динамический потолок ``cap_to`` /
    ``cap_ratio``); ``fixed`` — константа; ``ratio_to`` — коэффициент
    [lo, hi] к узлу ``ref`` (SBM = 0.02…0.09 × Σ стабилизатора).

    iter56/P3.2: ``scale`` — шкала сэмплинга absolute-оси (``linear`` |
    ``log``, iter47/B5); доступна только в схеме v2."""
    return {"kind": "single", "name": str(name), "mode": str(mode),
            "lo": float(lo), "hi": float(hi), "value": float(value),
            "ref": str(ref or ""), "cap_to": cap_to,
            "cap_ratio": float(cap_ratio),
            "scale": str(scale or "linear")}


def _phr_cap_refs(raw: Any) -> List[str]:
    """iter41.4: ``cap_to`` из формы → список имён.

    Принимает список/кортеж ИЛИ строку через запятую (``"DINP, ESO"``) —
    оба канала дают ОДИН И ТОТ ЖЕ набор ссылок, иначе ввод строкой давал
    бы другой spec_hash, чем ввод списком."""
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return [str(s).strip() for s in raw if str(s).strip()]
    return _parse_names(str(raw))


def validate_phr_tree(tree: Sequence[Mapping[str, Any]], *,
                      schema_version: int = 1) -> None:
    """iter41.4: проверить дерево ввода ДО конструктора :class:`PhrSpec`.

    Ловит то, что конструктор поймать не может или сообщит невнятно:

    * пустое дерево, неизвестный ``kind``/режим, пустые имена;
    * дубли имён (узел-тотал и компонент — одно пространство имён);
    * **группа без детей** — конструктор молча сделает её ЛИСТОМ, то есть
      компонентом смеси: тихая порча состава (A0.6 — не молчим);
    * ``ratio_to`` без ссылки, ``cap_ratio`` без ``cap_to`` и наоборот,
      ``lo > hi``.

    iter56/P3.2: ``schema_version`` — целевая схема сериализации.
    v1 ОТВЕРГАЕТ v2-фичи (closure-пометка, техлимиты min/max phr,
    ``scale='log'``) явной ошибкой: молча выброшенное поле — потерянное
    намерение (A0.6). v2 проверяет то, что конструктор УВИДЕТЬ не может:
    доли L/U у closure-компонента (в схему они не попадают — диапазон
    производный) и min > max техлимитов.

    Ошибки конструктора (циклы, Σдолей, неизвестные ссылки, состав ролей
    k=2/k≥3) остаются за :meth:`PhrSpec.from_dicts` — здесь их не
    дублируем (канон iter52: второй набор правил разошёлся бы с ядром)."""
    if not tree:
        raise ValueError("Спека пуста: добавьте хотя бы один узел "
                         "(группу или компонент).")
    seen: List[str] = []

    def _claim(name: str, where: str) -> None:
        nm = str(name or "").strip()
        if not nm:
            raise ValueError(f"{where}: пустое имя узла.")
        if nm in seen:
            raise ValueError(f"{where}: имя '{nm}' уже занято — имена узлов "
                             "(групп и компонентов) должны быть уникальны.")
        seen.append(nm)

    for i, blk in enumerate(tree, start=1):
        kind = str(blk.get("kind", ""))
        name = str(blk.get("name", "") or "").strip()
        where = f"Блок {i} ('{name}')" if name else f"Блок {i}"
        if kind == "group":
            _claim(name, where)
            tm = str(blk.get("total_mode", ""))
            if tm not in PHR_TOTAL_MODES:
                raise ValueError(f"{where}: тотал группы — 'absolute' или "
                                 f"'fixed', получено '{tm}'.")
            if tm == "absolute" and float(blk.get("lo", 0.0)) > float(
                    blk.get("hi", 0.0)):
                raise ValueError(f"{where}: нижняя граница тотала больше "
                                 "верхней.")
            children = list(blk.get("children") or [])
            if not children:
                raise ValueError(
                    f"{where}: группа без компонентов. Такой узел станет "
                    "обычным компонентом смеси (лист DAG) — добавьте "
                    "компоненты или сделайте его одиночным узлом.")
            for j, ch in enumerate(children, start=1):
                cw = f"{where}, компонент {j}"
                _claim(ch.get("name", ""), cw)
                if float(ch.get("lo", 0.0)) > float(ch.get("hi", 0.0)):
                    raise ValueError(f"{cw}: доля L больше доли U.")
                closure = bool(ch.get("closure", False))
                mn = ch.get("min_phr", None)
                mx = ch.get("max_phr", None)
                if int(schema_version) == 1:
                    if closure:
                        raise ValueError(
                            f"{cw}: пометка closure доступна только в "
                            "схеме v2 (роли) — переключите схему спеки.")
                    if mn is not None or mx is not None:
                        raise ValueError(
                            f"{cw}: техлимиты min/max phr доступны только "
                            "в схеме v2 (роли) — переключите схему спеки.")
                    continue
                if closure and (float(ch.get("lo", 0.0)) != 0.0
                                or float(ch.get("hi", 0.0)) != 0.0):
                    raise ValueError(
                        f"{cw}: у closure-компонента доли L/U не задаются "
                        "— диапазон ПРОИЗВОДНЫЙ [1−φᵁ, 1−φᴸ] от партнёра "
                        "(B8); очистите значения (0).")
                if (mn is not None and mx is not None
                        and float(mn) > float(mx)):
                    raise ValueError(f"{cw}: min phr больше max phr.")
        elif kind == "single":
            _claim(name, where)
            md = str(blk.get("mode", ""))
            if md not in PHR_SINGLE_MODES:
                raise ValueError(f"{where}: режим — один из "
                                 f"{list(PHR_SINGLE_MODES)}, получено '{md}'.")
            if md in ("absolute", "ratio_to") and float(
                    blk.get("lo", 0.0)) > float(blk.get("hi", 0.0)):
                raise ValueError(f"{where}: нижняя граница больше верхней.")
            if md == "ratio_to" and not str(blk.get("ref", "") or "").strip():
                raise ValueError(f"{where}: режим ratio_to требует ссылку на "
                                 "узел (поле «к узлу»).")
            caps = _phr_cap_refs(blk.get("cap_to", ""))
            ratio = float(blk.get("cap_ratio", 0.0) or 0.0)
            if caps and md != "absolute":
                raise ValueError(f"{where}: динамический потолок (cap_to) "
                                 "допустим только для absolute.")
            if caps and ratio <= 0:
                raise ValueError(f"{where}: задан cap_to, но cap_ratio ≤ 0.")
            if ratio > 0 and not caps:
                raise ValueError(f"{where}: задан cap_ratio, но не указан "
                                 "cap_to (узел или список узлов).")
            scale = str(blk.get("scale", "linear") or "linear")
            if scale not in ("linear", "log"):
                raise ValueError(f"{where}: неизвестная шкала '{scale}' "
                                 "(допустимо: linear, log).")
            if scale == "log":
                if int(schema_version) == 1:
                    raise ValueError(
                        f"{where}: scale='log' доступен только в схеме v2 "
                        "(роли) — переключите схему спеки.")
                if md != "absolute":
                    raise ValueError(
                        f"{where}: scale='log' допустим только для "
                        "absolute (лог-шкала — свойство собственной "
                        "phr-оси).")
        else:
            raise ValueError(f"{where}: неизвестный тип блока '{kind}' "
                             "(ожидается 'group' или 'single').")


def phr_tree_to_dicts(tree: Sequence[Mapping[str, Any]], *,
                      schema_version: int = 1,
                      group_order: Optional[Sequence[str]] = None
                      ) -> List[Dict[str, Any]] | Dict[str, Any]:
    """iter41.4: дерево ввода → представление формата
    :meth:`PhrSpec.from_dicts`.

    Порядок результата = порядок блоков; внутри группы сначала идёт
    узел-тотал, затем его дети в порядке таблицы. Именно этот порядок
    попадёт в ``spec_hash``. Перед разворотом вызывается
    :func:`validate_phr_tree`.

    iter56/P3.2: ``schema_version=2`` — сериализация в РОЛИ нового
    контракта (iter46/B6): дети группы при k=2 — SHARE_FREE +
    SHARE_CLOSURE (кто closure — пометка ``closure`` ребёнка), при k≠2 —
    SHARE_SIMPLEX (closure-пометка эмитится как есть и отвергается
    конструктором с внятным объяснением — состав ролей НЕ дублируем,
    канон iter52); техлимиты ``min_phr``/``max_phr`` и ``scale``
    прокидываются. Непустой ``group_order`` заворачивает результат в
    обёртку ``{"spec_version": 2, "group_order": [...], "nodes": [...]}``
    (iter48/B4 — порядок групп входит в отпечаток); с v1 ``group_order``
    несовместим (ролей GROUP_TOTAL в legacy нет) — явная ошибка."""
    validate_phr_tree(tree, schema_version=schema_version)
    go = [str(g) for g in (group_order or [])]
    if int(schema_version) == 1:
        if go:
            raise ValueError(
                "group_order поддерживается только схемой v2 (роли): "
                "в legacy-схеме v1 роли GROUP_TOTAL нет (iter48/B4).")
        out: List[Dict[str, Any]] = []
        for blk in tree:
            name = str(blk["name"]).strip()
            if str(blk.get("kind")) == "group":
                if str(blk.get("total_mode")) == "fixed":
                    out.append({"name": name, "mode": "fixed",
                                "value": float(blk.get("value", 0.0))})
                else:
                    out.append({"name": name, "mode": "absolute",
                                "lo": float(blk.get("lo", 0.0)),
                                "hi": float(blk.get("hi", 0.0))})
                for ch in blk.get("children") or []:
                    out.append({"name": str(ch["name"]).strip(),
                                "mode": "share_of", "of": name,
                                "lo": float(ch.get("lo", 0.0)),
                                "hi": float(ch.get("hi", 0.0))})
                continue
            md = str(blk.get("mode"))
            if md == "fixed":
                out.append({"name": name, "mode": "fixed",
                            "value": float(blk.get("value", 0.0))})
            elif md == "ratio_to":
                out.append({"name": name, "mode": "ratio_to",
                            "to": str(blk.get("ref", "")).strip(),
                            "lo": float(blk.get("lo", 0.0)),
                            "hi": float(blk.get("hi", 0.0))})
            else:
                node: Dict[str, Any] = {"name": name, "mode": "absolute",
                                        "lo": float(blk.get("lo", 0.0)),
                                        "hi": float(blk.get("hi", 0.0))}
                caps = _phr_cap_refs(blk.get("cap_to", ""))
                if caps:
                    node["cap_to"] = caps[0] if len(caps) == 1 else caps
                    node["cap_ratio"] = float(blk.get("cap_ratio", 0.0))
                out.append(node)
        return out
    # --- схема v2 (роли, iter56/P3.2) ---
    nodes: List[Dict[str, Any]] = []
    for blk in tree:
        name = str(blk["name"]).strip()
        if str(blk.get("kind")) == "group":
            children = list(blk.get("children") or [])
            members = [str(c["name"]).strip() for c in children]
            if str(blk.get("total_mode")) == "fixed":
                nodes.append({"name": name, "role": "GROUP_TOTAL_FIXED",
                              "value": float(blk.get("value", 0.0)),
                              "members": members})
            else:
                nodes.append({"name": name, "role": "GROUP_TOTAL",
                              "range": [float(blk.get("lo", 0.0)),
                                        float(blk.get("hi", 0.0))],
                              "members": members})
            k = len(children)
            for ch in children:
                cn = str(ch["name"]).strip()
                if bool(ch.get("closure", False)):
                    d: Dict[str, Any] = {"name": cn,
                                         "role": "SHARE_CLOSURE",
                                         "group": name}
                else:
                    d = {"name": cn,
                         "role": "SHARE_FREE" if k == 2 else "SHARE_SIMPLEX",
                         "group": name,
                         "share_range": [float(ch.get("lo", 0.0)),
                                         float(ch.get("hi", 0.0))]}
                if ch.get("min_phr", None) is not None:
                    d["min_phr"] = float(ch["min_phr"])
                if ch.get("max_phr", None) is not None:
                    d["max_phr"] = float(ch["max_phr"])
                nodes.append(d)
            continue
        md = str(blk.get("mode"))
        if md == "fixed":
            nodes.append({"name": name, "role": "FIXED",
                          "value": float(blk.get("value", 0.0))})
        elif md == "ratio_to":
            nodes.append({"name": name, "role": "RATIO_TO",
                          "reference": str(blk.get("ref", "")).strip(),
                          "range": [float(blk.get("lo", 0.0)),
                                    float(blk.get("hi", 0.0))]})
        else:
            caps = _phr_cap_refs(blk.get("cap_to", ""))
            d = {"name": name,
                 "role": "ABSOLUTE_CAPPED" if caps else "ABSOLUTE",
                 "range": [float(blk.get("lo", 0.0)),
                           float(blk.get("hi", 0.0))]}
            if str(blk.get("scale", "linear") or "linear") == "log":
                d["scale"] = "log"
            if caps:
                d["cap_to"] = caps          # v2: cap_to — всегда СПИСОК
                d["cap_ratio"] = float(blk.get("cap_ratio", 0.0))
            nodes.append(d)
    if go:
        return {"spec_version": 2, "group_order": go, "nodes": nodes}
    return nodes


def phr_tree_from_spec(spec: PhrSpec) -> List[Dict[str, Any]]:
    """iter41.4: спека → дерево ввода (обратное к
    :func:`phr_tree_to_dicts`).

    Нужно для префилла формы после загрузки проекта: узел, на который
    ссылаются share-дети, становится ГРУППОЙ; сами дети уходят внутрь
    неё; остальные узлы — одиночные. Порядок сохраняется, поэтому
    round-trip даёт ТОТ ЖЕ ``spec_hash``.

    iter56/P3.2: поддержана и схема v2 (роли) — закрыт хвост iter46,
    когда дерево было legacy-only и единственным каналом ввода спеки
    кампании оставался JSON. У v2 проекция требует, чтобы члены группы
    шли в спеке СРАЗУ ЗА своим тоталом: дерево форсирует именно такой
    порядок узлов при обратной сборке, и иная раскладка молча изменила
    бы ``spec_hash`` на round-trip (A0.6 — явная ошибка с советом
    использовать канал «JSON / файл», а не тихая смена отпечатка).
    ``group_order`` — свойство спеки целиком, в дерево не входит
    (его отражает поле формы; см. ``spec.group_order``)."""
    if getattr(spec, "schema_version", 1) == 2:
        kids_v2: Dict[str, List[Any]] = {}
        for nd in spec.nodes:
            if nd.mode in ("share_free", "share_closure", "share_simplex"):
                kids_v2.setdefault(nd.ref, []).append(nd)
        tree: List[Dict[str, Any]] = []
        nodes = list(spec.nodes)
        i = 0
        while i < len(nodes):
            nd = nodes[i]
            if nd.name in kids_v2:
                members = kids_v2[nd.name]
                expect = [m.name for m in members]
                actual = [n.name for n in nodes[i + 1:i + 1 + len(members)]]
                if actual != expect:
                    raise ValueError(
                        f"Группа '{nd.name}': члены {expect} идут в спеке "
                        f"не сразу за тоталом (далее: {actual}) — такой "
                        "порядок узлов не проецируется в дерево без "
                        "изменения spec_hash; правьте спеку каналом "
                        "«JSON / файл».")
                children = [{"name": m.name, "lo": float(m.lo),
                             "hi": float(m.hi), "min_phr": m.min_phr,
                             "max_phr": m.max_phr,
                             "closure": m.mode == "share_closure"}
                            for m in members]
                tree.append(phr_group_block(
                    nd.name,
                    total_mode="fixed" if nd.mode == "fixed" else "absolute",
                    lo=float(nd.lo), hi=float(nd.hi), value=float(nd.value),
                    children=children))
                i += 1 + len(members)
                continue
            if nd.mode in ("share_free", "share_closure", "share_simplex"):
                raise ValueError(
                    f"Узел '{nd.name}': член группы '{nd.ref}' идёт в "
                    "спеке ДО своего тотала — такой порядок узлов не "
                    "проецируется в дерево без изменения spec_hash; "
                    "правьте спеку каналом «JSON / файл».")
            tree.append(phr_single_block(
                nd.name, mode=nd.mode, lo=float(nd.lo), hi=float(nd.hi),
                value=float(nd.value), ref=nd.ref or "",
                cap_to=list(nd.cap_refs), cap_ratio=float(nd.cap_ratio),
                scale=str(nd.scale or "linear")))
            i += 1
        return tree
    kids: Dict[str, List[Dict[str, Any]]] = {}
    for nd in spec.nodes:
        if nd.mode == "share_of":
            kids.setdefault(nd.ref, []).append(
                {"name": nd.name, "lo": float(nd.lo), "hi": float(nd.hi)})
    tree = []
    for nd in spec.nodes:
        if nd.mode == "share_of":
            continue
        if nd.name in kids:
            tree.append(phr_group_block(
                nd.name,
                total_mode="fixed" if nd.mode == "fixed" else "absolute",
                lo=float(nd.lo), hi=float(nd.hi), value=float(nd.value),
                children=kids[nd.name]))
            continue
        tree.append(phr_single_block(
            nd.name, mode=nd.mode, lo=float(nd.lo), hi=float(nd.hi),
            value=float(nd.value), ref=nd.ref or "",
            cap_to=list(nd.cap_refs), cap_ratio=float(nd.cap_ratio)))
    return tree


def phr_tree_move(tree: Sequence[Mapping[str, Any]], index: int, delta: int
                  ) -> List[Dict[str, Any]]:
    """iter41.4: переместить блок верхнего уровня (кнопки ▲/▼).

    Возвращает НОВЫЙ список (исходный не мутируется). Выход за границы —
    список без изменений: край списка не ошибка пользователя."""
    items = [dict(b) for b in tree]
    j = int(index) + int(delta)
    if not (0 <= int(index) < len(items)) or not (0 <= j < len(items)):
        return items
    items[int(index)], items[j] = items[j], items[int(index)]
    return items


def phr_children_dataframe(block: Mapping[str, Any], *,
                           schema_version: int = 1) -> pd.DataFrame:
    """iter41.4: дети группы → таблица редактора (компонент / доля L / U).

    iter56/P3.2: в схеме v2 добавляются колонки ``min phr`` / ``max phr``
    (техлимиты узла в phr; NaN = не задан — нуль выглядел бы значением,
    канон iter50) и ``closure`` (зависимый член k=2-группы без z-оси)."""
    v2 = int(schema_version) == 2
    rows = []
    for c in (block.get("children") or []):
        r: Dict[str, Any] = {"компонент": str(c.get("name", "")),
                             "доля L": float(c.get("lo", 0.0)),
                             "доля U": float(c.get("hi", 1.0))}
        if v2:
            mn = c.get("min_phr", None)
            mx = c.get("max_phr", None)
            r["min phr"] = float(mn) if mn is not None else np.nan
            r["max phr"] = float(mx) if mx is not None else np.nan
            r["closure"] = bool(c.get("closure", False))
        rows.append(r)
    if not rows:
        r = {"компонент": "", "доля L": 0.0, "доля U": 1.0}
        if v2:
            r.update({"min phr": np.nan, "max phr": np.nan,
                      "closure": False})
        rows = [r]
    return pd.DataFrame(rows)


def phr_children_from_dataframe(df, *, schema_version: int = 1
                                ) -> List[Dict[str, Any]]:
    """iter41.4: таблица редактора → дети группы (порядок строк сохраняется).

    Строки с пустым именем отбрасываются — это «пустой хвост» динамического
    редактора, а не ошибка ввода. iter56/P3.2: в схеме v2 читаются
    колонки ``min phr`` / ``max phr`` (NaN/пусто → None — «лимита нет»)
    и ``closure``."""
    v2 = int(schema_version) == 2
    out: List[Dict[str, Any]] = []
    for _, r in pd.DataFrame(df).iterrows():
        nm = str(r.get("компонент", "") or "").strip()
        if not nm:
            continue
        try:
            lo = float(r.get("доля L", 0.0) or 0.0)
            hi = float(r.get("доля U", 0.0) or 0.0)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Компонент '{nm}': доли должны быть числами "
                             "(0…1).") from exc
        ch: Dict[str, Any] = {"name": nm, "lo": lo, "hi": hi}
        if v2:
            mn = r.get("min phr", None)
            mx = r.get("max phr", None)
            try:
                ch["min_phr"] = (None if mn is None or pd.isna(mn)
                                 else float(mn))
                ch["max_phr"] = (None if mx is None or pd.isna(mx)
                                 else float(mx))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Компонент '{nm}': техлимиты min/max phr должны быть "
                    "числами (phr) или пустыми.") from exc
            ch["closure"] = bool(r.get("closure", False))
        out.append(ch)
    return out


def parse_preflight_pairs(text: str) -> List[Tuple[List[str], List[str]]]:
    """iter41.2: разобрать обязательные 2D-пары из текста формы.

    Формат: одна СТРОКА = одна пара, стороны через ``|``, ось-сумма —
    имена через запятую (``T | PMPlus_8, DL_531``). Пустые строки
    игнорируются. Ошибки формата — явный ``ValueError`` с номером строки;
    валидацию ИМЁН против схемы делает :meth:`set_preflight_pairs` (A0.6).
    Чистая (без Streamlit) — round-trip c :func:`preflight_pairs_to_text`.
    """
    pairs: List[Tuple[List[str], List[str]]] = []
    for ln, line in enumerate(str(text or "").splitlines(), start=1):
        if not line.strip():
            continue
        sides = line.split("|")
        if len(sides) != 2:
            raise ValueError(
                f"Строка {ln}: ожидается «осьA | осьB» (ровно один "
                f"разделитель «|»): {line.strip()!r}.")
        a, b = _parse_names(sides[0]), _parse_names(sides[1])
        if not a or not b:
            raise ValueError(
                f"Строка {ln}: пустая сторона пары: {line.strip()!r}.")
        pairs.append((a, b))
    return pairs


def preflight_pairs_to_text(pairs) -> str:
    """iter41.2: пары → текст формы (обратное к :func:`parse_preflight_pairs`)."""
    return "\n".join(f"{', '.join(a)} | {', '.join(b)}"
                     for a, b in (pairs or []))


def parse_material_lots(text: str) -> Dict[str, str]:
    """P2.3: разобрать ЛОТЫ СЫРЬЯ из текста формы (паспорт кампании).

    Формат: одна СТРОКА = один компонент, «компонент: лот» (первое «:» —
    разделитель, лот может содержать пробелы/дефисы). Пустые строки
    игнорируются. Здесь ловится только СИНТАКСИС (с номером строки);
    валидацию имён против схемы делает штатный ``set_material_lots``
    (канон iter52: второй набор правил в UI разошёлся бы с ядром, A0.6).
    Чистая (без Streamlit) — round-trip с :func:`material_lots_to_text`.
    """
    out: Dict[str, str] = {}
    for ln, line in enumerate(str(text or "").splitlines(), start=1):
        if not line.strip():
            continue
        if ":" not in line:
            raise ValueError(
                f"Строка {ln}: ожидается «компонент: лот» (разделитель "
                f"«:»): {line.strip()!r}.")
        nm, lot = line.split(":", 1)
        nm, lot = nm.strip(), lot.strip()
        if not nm or not lot:
            raise ValueError(
                f"Строка {ln}: пустое имя компонента или лота: "
                f"{line.strip()!r}.")
        if nm in out:
            raise ValueError(
                f"Строка {ln}: компонент '{nm}' указан дважды — лот "
                f"компонента должен быть один.")
        out[nm] = lot
    return out


def material_lots_to_text(lots) -> str:
    """P2.3: лоты → текст формы (обратное к :func:`parse_material_lots`)."""
    return "\n".join(f"{nm}: {lot}" for nm, lot in (lots or {}).items())


def parse_anchor_recipes(text: str) -> Dict[str, Dict[str, float]]:
    """P2.3: разобрать ANCHOR-РЕЦЕПТЫ (phr) из текста формы.

    Формат: одна СТРОКА = один рецепт — «имя: комп=phr, комп=phr, …»
    (как референсный anchor CAMPAIGN_SPEC_PVC §3: ``anchor_main:
    PVC_67=70, PVC_71=30, DINP=10``). Первое «:» отделяет имя; пары —
    через запятую, значение — числом после «=». Здесь только СИНТАКСИС
    (номер строки в ошибке); имена компонентов и диапазоны значений
    проверяет штатный ``set_anchor_recipes``. Чистая (без Streamlit) —
    round-trip с :func:`anchor_recipes_to_text`.
    """
    out: Dict[str, Dict[str, float]] = {}
    for ln, line in enumerate(str(text or "").splitlines(), start=1):
        if not line.strip():
            continue
        if ":" not in line:
            raise ValueError(
                f"Строка {ln}: ожидается «имя: комп=phr, комп=phr…» "
                f"(разделитель «:»): {line.strip()!r}.")
        rname, rest = line.split(":", 1)
        rname = rname.strip()
        if not rname:
            raise ValueError(f"Строка {ln}: пустое имя anchor-рецепта.")
        if rname in out:
            raise ValueError(
                f"Строка {ln}: anchor-рецепт '{rname}' указан дважды.")
        rec: Dict[str, float] = {}
        for tok in rest.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if "=" not in tok:
                raise ValueError(
                    f"Строка {ln}: ожидается «комп=phr», дано {tok!r}.")
            comp, val = tok.split("=", 1)
            comp = comp.strip()
            if not comp:
                raise ValueError(
                    f"Строка {ln}: пустое имя компонента в {tok!r}.")
            if comp in rec:
                raise ValueError(
                    f"Строка {ln}: компонент '{comp}' в рецепте "
                    f"'{rname}' указан дважды.")
            try:
                rec[comp] = float(val)
            except ValueError:
                raise ValueError(
                    f"Строка {ln}: доза '{comp}' не число: {val.strip()!r}.")
        if not rec:
            raise ValueError(
                f"Строка {ln}: anchor-рецепт '{rname}' пуст — укажите "
                f"хотя бы один «комп=phr».")
        out[rname] = rec
    return out


def anchor_recipes_to_text(recipes) -> str:
    """P2.3: anchor-рецепты → текст (обратное к :func:`parse_anchor_recipes`)."""
    return "\n".join(
        f"{rn}: " + ", ".join(f"{c}={float(v):g}" for c, v in rec.items())
        for rn, rec in (recipes or {}).items())


def parse_covariate_names(text: str) -> List[str]:
    """P3.1: разобрать ОБЪЯВЛЕНИЕ ковариат базы из текста формы.

    Формат: имена через запятую / точку-с-запятой / перенос строки
    (``SME, Die_Pressure, торк``). Здесь только СИНТАКСИС (пустые
    отбрасываются); дубли, коллизии с откликами/координатами схемы ловит
    ШТАТНЫЙ :meth:`MixtureProcessRunner.set_covariate_names` (канон iter52:
    второй набор правил в UI разошёлся бы с ядром, A0.6). Чистая (без
    Streamlit) — round-trip с :func:`covariate_names_to_text`."""
    out: List[str] = []
    for line in str(text or "").splitlines():
        out.extend(_parse_names(line))
    return out


def covariate_names_to_text(names) -> str:
    """P3.1: ковариаты → текст формы (обратное к :func:`parse_covariate_names`)."""
    return ", ".join(str(n) for n in (names or []))


def setup_mixture_names(field_names: Sequence[str],
                        spec: Optional[PhrSpec]) -> List[str]:
    """iter41.1: имена компонентов при сборке проекта.

    При АКТИВНОЙ phr-спеке имена берутся из ``spec.component_names``
    (поле «Компоненты смеси» игнорируется) — иначе рассинхрон имён, и
    раннер молча (warning) откатится на бокс-сэмплер. Без спеки — имена
    из поля формы. Чистая (без Streamlit) — тестируется напрямую."""
    if spec is not None:
        return list(spec.component_names)
    return [str(s) for s in field_names]


def campaign_passport_dataframe(runner) -> pd.DataFrame:
    """iter41.3 (+iter52/P2.1-UI, +P2.3): паспорт кампании — phr-спека (q,
    dim_z, hash-префикс 12 симв.), метка, обязательные 2D-пары, ДИСКРЕТНЫЕ
    уровни process-осей, ПОРЯДОК ГРУПП спеки, лоты сырья, anchor-рецепты и
    разрешение весов. «—» = политика не задана (видимость по A0.6, ничего
    не скрываем). Чистая (без Streamlit)."""
    spec = getattr(runner, "phr_spec", None)
    if spec is not None:
        spec_val = (f"q={spec.q}, dim_z={spec.dim_z}, "
                    f"hash {spec.spec_hash()[:12]}…")
    else:
        spec_val = "—"
    label = str(getattr(runner, "campaign_label", "") or "")
    pairs = getattr(runner, "preflight_pairs", []) or []
    pairs_val = preflight_pairs_to_text(pairs).replace("\n", " ; ")
    # iter52: сетка режимов — такая же политика кампании, как метка и пары
    # (что умеет железо), и точно так же обязана быть видна после загрузки.
    levels_val = process_levels_to_text(
        getattr(runner, "process_levels", {}) or {}).replace("\n", " ; ")
    # P3.3: связанные оси — политика «что умеет железо», как уровни.
    links_val = process_links_to_text(
        getattr(runner, "process_links", []) or []).replace("\n", " ; ")
    # P2.3: group_order — READ-ONLY из активной спеки (единый источник —
    # PhrSpec, iter48/B4: порядок входит в spec_hash; отдельного поля в
    # раннере нет — дубль состояния разошёлся бы с отпечатком).
    order = list(getattr(spec, "group_order", []) or []) if spec else []
    # P2.3: лоты сырья / anchor-рецепты / разрешение весов (CAMPAIGN_SPEC_PVC
    # §3: «записать ДО первого замера»).
    lots_val = material_lots_to_text(
        getattr(runner, "material_lots", {}) or {}).replace("\n", " ; ")
    anchors = getattr(runner, "anchor_recipes", {}) or {}
    anchors_val = " ; ".join(f"{rn} ({len(rec)} комп.)"
                             for rn, rec in anchors.items())
    step_g = float(getattr(runner, "weighing_step_g", 0.0) or 0.0)
    gpp = float(getattr(runner, "grams_per_phr", 0.0) or 0.0)
    weigh_val = (f"шаг {step_g:g} г · {gpp:g} г/phr · "
                 f"δ = {step_g / gpp:g} phr" if step_g > 0 and gpp > 0 else "")
    # P3.1: объявленные ковариаты базы (телеметрия прогона) — политика
    # кампании, обязана быть видна после загрузки (как метка/пары/уровни).
    cov_val = covariate_names_to_text(
        getattr(runner, "covariate_names", []) or [])
    return pd.DataFrame([
        {"параметр": "phr-спека (decode-слой)", "значение": spec_val},
        {"параметр": "метка кампании", "значение": label or "—"},
        {"параметр": "обязательные 2D-пары", "значение": pairs_val or "—"},
        {"параметр": "дискретные уровни process-осей",
         "значение": levels_val or "—"},
        {"параметр": "связанные process-оси (разности)",
         "значение": links_val or "—"},
        {"параметр": "порядок групп (group_order)",
         "значение": (" → ".join(order) if order else "—")},
        {"параметр": "лоты сырья", "значение": lots_val or "—"},
        {"параметр": "anchor-рецепты (phr)", "значение": anchors_val or "—"},
        {"параметр": "разрешение весов (δ)", "значение": weigh_val or "—"},
        {"параметр": "ковариаты базы (телеметрия)",
         "значение": cov_val or "—"},
    ])



# ----------------------------------------------------------------------
# iter41.4 — Streamlit-часть иерархического ввода спеки
# ----------------------------------------------------------------------
_PHR_SRC_TREE = "Иерархия (ручной ввод)"
_PHR_SRC_JSON = "JSON / файл"
# iter56/P3.2: схема сериализации дерева — v1 (legacy share_of) или v2
# (роли нового контракта). Схема входит в spec_hash: v1 и v2 одной и той
# же геометрии дают РАЗНЫЕ отпечатки (и разную меру: у v1 каждая доля со
# своей z-осью, у v2 closure/последний simplex-член — производные).
_PHR_SCHEMA_V1 = "v1 (legacy: share_of)"
_PHR_SCHEMA_V2 = "v2 (роли: closure/simplex)"


def _phr_uid(block: Dict[str, Any], fallback: int) -> str:
    """Стабильный идентификатор блока для ключей виджетов.

    Ключи виджетов НЕЛЬЗЯ привязывать к индексу: после ▲/▼ Streamlit
    вернул бы в переставленные блоки старые значения (state живёт по
    ключу). Поэтому каждому блоку выдаётся ``_uid``, переживающий
    перестановку. Служебное поле игнорируется :func:`phr_tree_to_dicts`."""
    uid = str(block.get("_uid", "") or "")
    if not uid:
        uid = f"{fallback}_{abs(zlib.crc32(str(block.get('name', '')).encode()))}"
        block["_uid"] = uid
    return uid


def _render_phr_json_input(key_prefix: str) -> Optional[PhrSpec]:
    """iter41.1: канал «JSON / файл» — uploader (приоритет) + textarea."""
    st.caption(
        "JSON-список узлов в формате PhrSpec.from_dicts "
        "(absolute / share_of / ratio_to / fixed) — тот же формат, что "
        "to_dicts (входит в spec_hash). Поле «Компоненты смеси» выше "
        "ИГНОРИРУЕТСЯ: имена берутся из спеки (листья DAG).")
    up = st.file_uploader("JSON-файл спеки (опц.)", type=["json"],
                          key=f"{key_prefix}_phr_file")
    txt = st.text_area("phr-спека (JSON)", value="", height=220,
                       key=f"{key_prefix}_phr_json")
    if up is not None:
        st.caption("Используется загруженный файл "
                   "(текстовое поле игнорируется).")
        try:
            src = up.getvalue().decode("utf-8")
        except UnicodeDecodeError:
            st.error("Файл спеки не в UTF-8 — сохраните JSON в UTF-8.")
            return None
    else:
        src = txt
    try:
        return parse_phr_spec_json(src)
    except ValueError as exc:
        st.error(str(exc))
        return None


def _render_phr_group_block(blk: Dict[str, Any], uid: str,
                            key_prefix: str,
                            schema_version: int = 1) -> None:
    """iter41.4: поля ГРУППЫ — имя, тотал (absolute/fixed) и таблица долей.

    iter56/P3.2: в схеме v2 таблица детей получает колонки ``min phr`` /
    ``max phr`` (техлимиты, пусто = нет) и ``closure`` (зависимый член
    k=2-группы; у k≥3 все члены — SHARE_SIMPLEX, closure не помечается)."""
    gc = st.columns([3, 2, 2, 2])
    blk["name"] = gc[0].text_input(
        "Имя группы", value=str(blk.get("name", "")),
        key=f"{key_prefix}_phr_gname_{uid}",
        placeholder="например: FILLER.total")
    blk["total_mode"] = gc[1].selectbox(
        "Тотал группы", list(PHR_TOTAL_MODES),
        index=list(PHR_TOTAL_MODES).index(
            str(blk.get("total_mode", "absolute"))),
        key=f"{key_prefix}_phr_gmode_{uid}",
        help="absolute — суммарный phr группы в диапазоне [lo, hi]; "
             "fixed — константа (смола = 100 phr).")
    if str(blk["total_mode"]) == "fixed":
        blk["value"] = gc[2].number_input(
            "phr (константа)", value=float(blk.get("value", 0.0)), step=1.0,
            format="%.4f", key=f"{key_prefix}_phr_gval_{uid}")
    else:
        blk["lo"] = gc[2].number_input(
            "phr lo", value=float(blk.get("lo", 0.0)), step=0.5,
            format="%.4f", key=f"{key_prefix}_phr_glo_{uid}")
        blk["hi"] = gc[3].number_input(
            "phr hi", value=float(blk.get("hi", 0.0)), step=0.5,
            format="%.4f", key=f"{key_prefix}_phr_ghi_{uid}")

    st.caption("Компоненты группы и их ДОЛИ группы (0…1). Сумма нижних ≤ 1 ≤ "
               "сумма верхних — иначе конструктор спеки откажет. Порядок "
               "строк = порядок узлов (входит в spec_hash)."
               + (" v2: closure — зависимый член k=2-группы (доли L/U "
                  "оставьте 0 — диапазон производный); min/max phr — "
                  "техлимиты узла в phr (пусто = нет)."
                  if int(schema_version) == 2 else ""))
    # dkey несёт версию схемы: при переключении v1↔v2 кэш таблицы со старым
    # составом колонок должен пересобраться, а не показывать урезанный вид.
    dkey = f"{key_prefix}_phr_kids_df_{uid}_v{int(schema_version)}"
    if dkey not in st.session_state:
        st.session_state[dkey] = phr_children_dataframe(
            blk, schema_version=schema_version)
    edited = st.data_editor(st.session_state[dkey], num_rows="dynamic",
                            width="stretch", hide_index=True,
                            key=f"{key_prefix}_phr_kids_{uid}_v"
                                f"{int(schema_version)}")
    try:
        blk["children"] = phr_children_from_dataframe(
            edited, schema_version=schema_version)
    except ValueError as exc:
        st.error(str(exc))


def _render_phr_single_block(blk: Dict[str, Any], uid: str,
                             key_prefix: str,
                             schema_version: int = 1) -> None:
    """iter41.4: поля ОДИНОЧНОГО узла (absolute / fixed / ratio_to).

    iter56/P3.2: в схеме v2 у absolute-узла доступна шкала сэмплинга
    ``scale`` (linear | log, iter47/B5)."""
    sc = st.columns([3, 2, 2, 2])
    blk["name"] = sc[0].text_input(
        "Имя компонента", value=str(blk.get("name", "")),
        key=f"{key_prefix}_phr_sname_{uid}", placeholder="например: DINP")
    blk["mode"] = sc[1].selectbox(
        "Режим", list(PHR_SINGLE_MODES),
        index=list(PHR_SINGLE_MODES).index(str(blk.get("mode", "absolute"))),
        key=f"{key_prefix}_phr_smode_{uid}",
        help="absolute — phr в [lo, hi]; fixed — константа; ratio_to — "
             "коэффициент [lo, hi] к другому узлу (SBM = 0.02…0.09 × "
             "Σ стабилизатора).")
    md = str(blk["mode"])
    if md == "fixed":
        blk["value"] = sc[2].number_input(
            "phr (константа)", value=float(blk.get("value", 0.0)), step=0.1,
            format="%.4f", key=f"{key_prefix}_phr_sval_{uid}")
        return
    lo_label = "коэф. lo" if md == "ratio_to" else "phr lo"
    hi_label = "коэф. hi" if md == "ratio_to" else "phr hi"
    blk["lo"] = sc[2].number_input(
        lo_label, value=float(blk.get("lo", 0.0)), step=0.05, format="%.4f",
        key=f"{key_prefix}_phr_slo_{uid}")
    blk["hi"] = sc[3].number_input(
        hi_label, value=float(blk.get("hi", 0.0)), step=0.05, format="%.4f",
        key=f"{key_prefix}_phr_shi_{uid}")
    if md == "ratio_to":
        blk["ref"] = st.text_input(
            "К узлу (ratio_to)", value=str(blk.get("ref", "")),
            key=f"{key_prefix}_phr_sref_{uid}",
            placeholder="например: STAB.total")
        return
    cc = st.columns([3, 2])
    caps_now = _phr_cap_refs(blk.get("cap_to", ""))
    blk["cap_to"] = cc[0].text_input(
        "Динамический потолок: узлы (через запятую, опц.)",
        value=", ".join(caps_now), key=f"{key_prefix}_phr_scap_{uid}",
        help="Потолок по СУММЕ указанных узлов (фазе): "
             "hi_eff = min(hi, cap_ratio · Σ value). Пример: DINP, ESO.")
    blk["cap_ratio"] = cc[1].number_input(
        "cap_ratio", value=float(blk.get("cap_ratio", 0.0)), step=0.01,
        format="%.4f", key=f"{key_prefix}_phr_scapr_{uid}")
    if int(schema_version) == 2:
        blk["scale"] = st.selectbox(
            "Шкала оси (v2)", ["linear", "log"],
            index=(1 if str(blk.get("scale", "linear")) == "log" else 0),
            key=f"{key_prefix}_phr_sscale_{uid}",
            help="log — сэмплинг равномерен по ln phr (iter47/B5: вся "
                 "информация сатурирующих осей TiO2/УФ — в нижней декаде); "
                 "требует lo > 0. Шкала входит в spec_hash.")


def _render_phr_tree_input(key_prefix: str) -> Optional[PhrSpec]:
    """iter41.4: канал «Иерархия» — группы с компонентами + одиночные узлы.

    Дерево живёт в ``session_state[f"{key_prefix}_phr_tree"]`` и правится
    на месте; порядок блоков меняют кнопки ▲/▼ (он входит в ``spec_hash``).
    Возвращает спеку или ``None``, если ввод пока невалиден (ошибка уже
    показана пользователю)."""
    tkey = f"{key_prefix}_phr_tree"
    tree: List[Dict[str, Any]] = st.session_state.setdefault(tkey, [])
    st.caption(
        "Рецептура вводится как в лаборатории: ГРУППА (суммарный phr) → "
        "компоненты группы в ДОЛЯХ, плюс одиночные компоненты вне групп. "
        "Поле «Компоненты смеси» выше ИГНОРИРУЕТСЯ — имена берутся отсюда. "
        "Порядок узлов входит в spec_hash: переставляйте кнопками ▲/▼.")
    # iter56/P3.2: выбор схемы сериализации — контракт кампании, а не
    # косметика: v1 и v2 дают разные z-оси (у v2 closure без оси) и разные
    # отпечатки. Дерево одной геометрии в v1 и v2 — РАЗНЫЕ спеки.
    sv_label = st.radio(
        "Схема спеки", [_PHR_SCHEMA_V1, _PHR_SCHEMA_V2],
        key=f"{key_prefix}_phr_schema", horizontal=True,
        help="v1 — legacy share_of: каждая доля со своей z-осью (пары "
             "(φ, 1−φ) коллинеарны). v2 — роли нового контракта: k=2 → "
             "free+closure, k≥3 → simplex (замыкание без z-оси), техлимиты "
             "min/max phr, scale='log', group_order. Схема входит в "
             "spec_hash — v1 и v2 дают РАЗНЫЕ отпечатки.")
    sv = 2 if sv_label == _PHR_SCHEMA_V2 else 1
    group_order: List[str] = []
    if sv == 2:
        go_text = st.text_input(
            "group_order — приоритет GROUP_TOTAL-групп (через запятую, опц.)",
            key=f"{key_prefix}_phr_group_order",
            placeholder="например: FILLER.total, SOFT.total",
            help="ТОЧНАЯ перестановка множества GROUP_TOTAL-групп "
                 "(CAMPAIGN_SPEC_PVC §1, iter48/B4) — приоритет осей "
                 "кампании; входит в spec_hash. Пусто — не задан. "
                 "Валидацию делает конструктор спеки.")
        group_order = _parse_names(go_text)

    ac = st.columns([2, 2, 1])
    if ac[0].button("➕ Группа", key=f"{key_prefix}_phr_add_group",
                    width="stretch"):
        tree.append(phr_group_block(f"группа{len(tree) + 1}"))
        st.session_state[tkey] = tree
        st.rerun()
    if ac[1].button("➕ Компонент вне групп",
                    key=f"{key_prefix}_phr_add_single",
                    width="stretch"):
        tree.append(phr_single_block(f"компонент{len(tree) + 1}"))
        st.session_state[tkey] = tree
        st.rerun()
    if ac[2].button("🧹", key=f"{key_prefix}_phr_clear",
                    help="Очистить спеку целиком"):
        st.session_state[tkey] = []
        for k in [k for k in st.session_state
                  if str(k).startswith(f"{key_prefix}_phr_kids_df_")]:
            st.session_state.pop(k, None)
        st.rerun()

    if not tree:
        st.info("Спека пуста: добавьте первую группу (например, "
                "«RESIN.total» = 100 phr) или одиночный компонент.")
        return None

    for i, blk in enumerate(tree):
        uid = _phr_uid(blk, i)
        is_group = str(blk.get("kind")) == "group"
        hc = st.columns([6, 1, 1, 1])
        hc[0].markdown(f"**{i + 1}. {'📦 группа' if is_group else '🔹 узел'} "
                       f"— {blk.get('name', '')}**")
        if hc[1].button("▲", key=f"{key_prefix}_phr_up_{uid}",
                        disabled=(i == 0)):
            st.session_state[tkey] = phr_tree_move(tree, i, -1)
            st.rerun()
        if hc[2].button("▼", key=f"{key_prefix}_phr_dn_{uid}",
                        disabled=(i == len(tree) - 1)):
            st.session_state[tkey] = phr_tree_move(tree, i, +1)
            st.rerun()
        if hc[3].button("🗑", key=f"{key_prefix}_phr_del_{uid}"):
            st.session_state[tkey] = [b for j, b in enumerate(tree) if j != i]
            for k in [k for k in st.session_state if str(k).startswith(
                    f"{key_prefix}_phr_kids_df_{uid}")]:
                st.session_state.pop(k, None)
            st.rerun()
        if is_group:
            _render_phr_group_block(blk, uid, key_prefix, sv)
        else:
            _render_phr_single_block(blk, uid, key_prefix, sv)
        st.divider()

    st.session_state[tkey] = tree
    try:
        dicts = phr_tree_to_dicts(tree, schema_version=sv,
                                  group_order=group_order)
    except ValueError as exc:      # ошибки дерева (пустая группа, дубли…)
        st.error(str(exc))
        return None
    try:
        return PhrSpec.from_dicts(dicts)
    except ValueError as exc:      # ошибки конструктора (Σдолей, ссылки…)
        st.error(str(exc))
        return None


def render_composition_bounds(names: Sequence[str], *, key_prefix: str = "setup"):
    """§17.4 (замечание 1): ограничения состава — «Доли (0…1)» ИЛИ «Массовые части
    (база = 100)». Возвращает ``(lower, upper)`` в ДОЛЯХ или ``(None, None)``.

    Форма-близнец сайдбара pipeline (`streamlit_app._composition_bounds`):
    экспандер с радио «Способ ввода» и попарными полями ``L·X`` / ``U·X`` по
    каждому компоненту (а не «через запятую»). В режиме «Массовые части» базовый
    компонент = 100 частей, остальные задаются диапазоном частей → доли считает
    каноничная :func:`core.simplex.parts_ranges_to_fraction_bounds` (tightest box,
    та же математика, что в pipeline). Пустой список компонентов — ``(None, None)``.
    """
    q = len(names)
    if q == 0:
        return None, None
    # NB: без st.expander — форма зовётся ВНУТРИ экспандера сетапа, а Streamlit
    # запрещает вложенные экспандеры; используем контейнер с заголовком.
    st.markdown("**📐 Ограничения состава (опц.)**")
    with st.container():
        mode = st.radio(
            "Способ ввода",
            ["Доли (0…1)", "Массовые части (база = 100)", _MODE_PHR],
            key=f"{key_prefix}_comp_mode",
            help="«Массовые части»: базовый компонент = 100 частей, остальные "
                 "задаются диапазоном частей, а доли (и плавающий диапазон доли "
                 "базы) считаются автоматически. «Доли»: границы доли каждого "
                 "компонента 0…1. «phr-спека (JSON)»: DAG-спека parts/phr "
                 "(decode-слой iter33) — имена компонентов и границы долей "
                 "возьмутся из спеки.")
        spec_key = f"{key_prefix}_phr_spec_obj"
        if mode == _MODE_PHR:
            # iter41.1/41.4: два РАВНОПРАВНЫХ канала одной и той же спеки —
            # иерархический ручной ввод (по умолчанию) и JSON/файл. Оба
            # сходятся в PhrSpec, дальше показ и возврат общие.
            src_mode = st.radio(
                "Ввод спеки", [_PHR_SRC_TREE, _PHR_SRC_JSON],
                key=f"{key_prefix}_phr_src", horizontal=True,
                help="«Иерархия» — задать группы и компоненты руками (порядок "
                     "узлов меняется кнопками ▲/▼). «JSON / файл» — вставить "
                     "или загрузить готовую спеку в формате "
                     "PhrSpec.from_dicts.")
            spec = (_render_phr_tree_input(key_prefix)
                    if src_mode == _PHR_SRC_TREE
                    else _render_phr_json_input(key_prefix))
            if spec is None:
                st.session_state[spec_key] = None
                return None, None
            st.session_state[spec_key] = spec
            st.caption(f"Компоненты смеси из спеки ({spec.q}): "
                       f"{', '.join(spec.component_names)} · z-осей: "
                       f"{spec.dim_z}.")
            st.dataframe(phr_spec_summary_dataframe(spec),
                         width="stretch", hide_index=True)
            # iter50/P1.3: политика геометрии (роли уже в таблице выше) —
            # порядок групп, лог-оси и техлимиты входят в spec_hash, но были
            # не видны: две «одинаковые» спеки давали разные планы.
            st.caption(phr_spec_policy_caption(spec))
            st.caption("Интервалы phr компонентов и рассчитанные ДОЛИ для "
                       "mixture-блока схемы (fraction_bounds):")

            st.dataframe(phr_spec_fraction_dataframe(spec),
                         width="stretch")
            st.code(spec.spec_hash(), language=None)
            st.caption("spec_hash активной спеки: зафиксируйте хеш и лоты "
                       "сырья ДО первого замера (CAMPAIGN_SPEC_PVC §3) — "
                       "задним числом не восстанавливается.")
            lo_arr, hi_arr = spec.fraction_bounds()
            return lo_arr.tolist(), hi_arr.tolist()
        st.session_state[spec_key] = None
        if mode.startswith("Доли"):
            st.caption("Доли каждого компонента (0…1). Сумма нижних ≤ 1 ≤ сумма "
                       "верхних. Оставьте 0…1, если ограничений нет.")
            lower: List[float] = []
            upper: List[float] = []
            for i in range(q):
                cc = st.columns(2)
                lo_i = cc[0].number_input(
                    f"L · {names[i]}", min_value=0.0, max_value=1.0, value=0.0,
                    step=0.01, format="%.4f", key=f"{key_prefix}_lo_{q}_{i}")
                hi_i = cc[1].number_input(
                    f"U · {names[i]}", min_value=0.0, max_value=1.0, value=1.0,
                    step=0.01, format="%.4f", key=f"{key_prefix}_hi_{q}_{i}")
                lower.append(float(lo_i))
                upper.append(float(hi_i))
            nontrivial = any(l > 0 for l in lower) or any(u < 1 for u in upper)
            return (lower, upper) if nontrivial else (None, None)

        # --- режим массовых частей (база = 100) ---
        base_i = st.selectbox(
            "Базовый компонент (= 100 частей)", list(range(q)),
            format_func=lambda i: names[i], key=f"{key_prefix}_base_{q}")
        st.caption("Диапазон массовых частей для остальных компонентов "
                   "(база фиксирована = 100 частей):")
        pmin = [0.0] * q
        pmax = [0.0] * q
        for i in range(q):
            if i == base_i:
                pmin[i] = pmax[i] = 100.0
                st.markdown(f"**{names[i]}** — база: 100 частей (фиксировано)")
                continue
            cc = st.columns(2)
            pmin[i] = cc[0].number_input(
                f"min частей · {names[i]}", min_value=0.0, value=0.0, step=1.0,
                key=f"{key_prefix}_pmin_{q}_{i}")
            pmax[i] = cc[1].number_input(
                f"max частей · {names[i]}", min_value=0.0, value=100.0, step=1.0,
                key=f"{key_prefix}_pmax_{q}_{i}")
        try:
            lo_arr, hi_arr = parts_ranges_to_fraction_bounds(pmin, pmax)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Не удалось пересчитать части в доли: {exc}")
            return None, None
        tbl = pd.DataFrame(
            {"min частей": pmin, "max частей": pmax,
             "доля L": np.round(lo_arr, 4), "доля U": np.round(hi_arr, 4)},
            index=list(names)[:q])
        st.caption("Рассчитанные диапазоны долей для алгоритма:")
        st.dataframe(tbl, width="stretch")
        return lo_arr.tolist(), hi_arr.tolist()


#: iter87: дефолтные границы process-осей — ПО ИМЕНИ, а не по позиции.
#: Только шаблонные имена дефолтного поля «Процесс-параметры» (``T, P``):
#: демо-пример «собрать проект в два клика» остаётся рабочим, а ось с
#: собственным именем (``T_head``) дефолта НЕ получает — прежняя позиционная
#: таблица выдавала ей «1…5» и проект собирался молча в нерабочей области.
PROCESS_BOUND_DEFAULTS: Dict[str, Tuple[float, float]] = {
    "T": (150.0, 200.0),
    "P": (1.0, 5.0),
}


def process_bound_keys(name: str, *, key_prefix: str = "setup"):
    """iter87: ключи виджетов границ ОДНОЙ process-оси — ``(нижняя, верхняя)``.

    Ключ привязан к ИМЕНИ оси, а не к её позиции и числу осей. Прежняя схема
    ``{prefix}_plo_{d}_{i}`` несла в себе ``d`` = ЧИСЛО осей: добавление пятой
    оси меняло идентичность виджетов всех четырёх, Streamlit создавал их
    заново со дефолтом, и введённые технологом границы (165…185 °C) молча
    заменялись шаблонными — а старые ключи оставались в ``session_state`` и
    уезжали в ``setup_draft.json`` (живой отказ 13.08.2026).

    Один источник истины для формы, префилла из раннера и пакета проекта.
    Чистая — тестируется без Streamlit."""
    return f"{key_prefix}_plo_{name}", f"{key_prefix}_phi_{name}"


def legacy_process_bound_keys(index: int, count: int, *,
                              key_prefix: str = "setup"):
    """iter87: ПРЕЖНИЕ (позиционные) ключи границ — ``(нижняя, верхняя)``.

    Формат ``{prefix}_plo_{d}_{i}`` (``d`` — число осей, ``i`` — позиция) лежит
    в уже сохранённых на диске ``setup_draft.json`` и в проектах, выгруженных до
    iter87. Читаем его как ФОЛБЭК при префилле, чтобы загрузка старого проекта
    не показывала дефолты вместо настроек (A0.6), но НЕ пишем."""
    return (f"{key_prefix}_plo_{count}_{index}",
            f"{key_prefix}_phi_{count}_{index}")


def migrate_process_bound_fields(fields: Mapping[str, Any], *,
                                 key_prefix: str = "setup"
                                 ) -> Dict[str, Any]:
    """iter87: перевести ПОЗИЦИОННЫЕ ключи границ префилла в ключи по имени оси.

    ``fields`` — словарь полей формы (черновик с диска или префилл пакета).
    Имена осей берутся из того же словаря (``{prefix}_proc``), поэтому перевод
    возможен ровно тогда, когда позиционному ключу есть КОМУ соответствовать:
    ``d`` в ключе обязан совпадать с числом осей в поле имён, иначе значения
    относятся к другому составу осей и переносить их — выдумывать факт (§2),
    такие ключи просто отбрасываются.

    Новые (именные) ключи в ``fields`` приоритетны: если они есть, позиционный
    дубль игнорируется. Возвращает НОВЫЙ словарь; вход не мутируется. Чистая —
    тестируется без Streamlit."""
    src = dict(fields or {})
    names = _parse_names(str(src.get(f"{key_prefix}_proc", "") or ""))
    out: Dict[str, Any] = {}
    legacy: Dict[str, Any] = {}
    for k, v in src.items():
        key = str(k)
        if (key.startswith(f"{key_prefix}_plo_")
                or key.startswith(f"{key_prefix}_phi_")):
            legacy[key] = v
            continue
        out[key] = v
    # именные ключи (иначе — с точным префиксом плюс имя оси) оставляем как есть
    for i, nm in enumerate(names):
        k_lo, k_hi = process_bound_keys(nm, key_prefix=key_prefix)
        old_lo, old_hi = legacy_process_bound_keys(i, len(names),
                                                   key_prefix=key_prefix)
        for new_key, old_key in ((k_lo, old_lo), (k_hi, old_hi)):
            if new_key in legacy:
                out[new_key] = legacy[new_key]
            elif old_key in legacy:
                out[new_key] = legacy[old_key]
    # именные ключи осей, которых нет в поле имён (переименование оси в проекте):
    # сохраняем — они безвредны и не мешают, в отличие от позиционных.
    for key, v in legacy.items():
        tail = key.split("_", 2)[-1]
        if tail and not tail[0].isdigit() and key not in out:
            out[key] = v
    return out


def unknown_process_axis_names(names: Sequence[str], levels_text: str,
                               links_text: str) -> List[str]:
    """iter87: имена осей из полей «уровни»/«связки», которых НЕТ среди осей.

    Уровни (``T_mix: 95, 110``) и связки (``dT_head: T_head - T_plast : …``)
    ссылаются на process-оси ПО ИМЕНИ. Пока имя оси и имя в этих полях совпадают,
    штатные сеттеры раннера валидируют всё сами — но их отказ приходит только на
    «🏗 Построить проект», уже после заполнения формы. Здесь то же расхождение
    называется РАНЬШЕ и без блокировки (A0.6): человек видит, что `T_mix` в
    уровнях не соответствует ни одной оси, до сборки.

    Синтаксически битые строки игнорируются — их разбор и сообщения принадлежат
    ``parse_process_levels`` / ``parse_process_links``. Порядок результата
    детерминирован (уровни, затем связки), дубли убраны. Чистая — без Streamlit.
    """
    known = {str(n) for n in names}
    out: List[str] = []
    try:
        used = list(parse_process_levels(levels_text).keys())
    except ValueError:
        used = []
    try:
        # parse_process_links отдаёт СЛОВАРИ для set_process_links
        # ({name, minuend, subtrahend, lo, hi}), а не объекты ProcessLink.
        for lk in parse_process_links(links_text):
            used.extend([lk.get("minuend", ""), lk.get("subtrahend", "")])
    except ValueError:
        pass
    for nm in used:
        nm = str(nm).strip()
        if nm and nm not in known and nm not in out:
            out.append(nm)
    return out


def render_process_bounds(names: Sequence[str], *, key_prefix: str = "setup"):
    """§17.4 (замечание 2): границы процесс-параметров — попарные поля L/U на КАЖДЫЙ
    параметр в РЕАЛЬНЫХ единицах (интерфейс-близнец ограничений состава).

    Заменяет ввод «через запятую»: для каждого параметра — своя строка с нижней и
    верхней РЕАЛЬНОЙ границей (T=150…200 °C, P=1…5 бар); понятнее и меньше ошибок.
    Нормировку в код [0,1] делает движок сам. Возвращает ``(lower, upper)``
    списками реальных величин или ``(None, None)``, если параметров нет.

    iter87 (живой отказ 13.08.2026), ДВЕ правки:

    * ключ виджета — по ИМЕНИ оси (:func:`process_bound_keys`), а не по позиции
      и числу осей: границы `T_plast` больше не сбрасываются, когда рядом
      добавили или убрали другую ось;
    * дефолт — ПО ИМЕНИ оси (:data:`PROCESS_BOUND_DEFAULTS`), а не по позиции.
      Прежние ``{0: (150,200), 1: (1,5)}`` выдавали ВТОРОЙ оси «1…5»
      независимо от смысла: у проекта ПВХ на этом месте стоит `T_head`, и
      «T_head = 1…5 °C» — не температура, а мусор, который собирался молча.
      Теперь шаблонное значение получают только шаблонные имена формы
      (``T``, ``P`` — то, что стоит в дефолтном «Процесс-параметры»), то есть
      демо-пример остаётся работоспособным. Ось с собственным именем приходит
      с ``0…0`` и ВИДИМЫМ требованием заполнить диапазон; сборку вырожденной
      оси отвергает :func:`build_setup_runner`.
    """
    d = len(names)
    if d == 0:
        return None, None
    st.markdown("**⚙️ Границы процесс-параметров (реальные единицы)**")
    st.caption("Для каждого параметра — нижняя и верхняя РЕАЛЬНАЯ граница "
               "(например, T_plast = 165…185 °C, P = 1…5 бар). Нормировку в "
               "код [0,1] программа делает сама (замечание 2). Своя ось "
               "приходит с нулевым диапазоном намеренно: шаблонное значение "
               "молча увело бы проект в нерабочую область.")
    lower: List[float] = []
    upper: List[float] = []
    empty: List[str] = []
    for i in range(d):
        k_lo, k_hi = process_bound_keys(names[i], key_prefix=key_prefix)
        dlo, dhi = PROCESS_BOUND_DEFAULTS.get(str(names[i]), (0.0, 0.0))
        cc = st.columns([1, 2, 2])
        cc[0].markdown(f"**{names[i]}**")
        lo_i = cc[1].number_input(
            f"нижняя · {names[i]}", value=float(dlo), step=1.0, format="%.4f",
            key=k_lo)
        hi_i = cc[2].number_input(
            f"верхняя · {names[i]}", value=float(dhi), step=1.0, format="%.4f",
            key=k_hi)
        lower.append(float(lo_i))
        upper.append(float(hi_i))
        if not (float(hi_i) > float(lo_i)):
            empty.append(str(names[i]))
    if empty:
        st.warning(
            "Не заданы границы осей: " + ", ".join(empty)
            + ". Проект не соберётся, пока у каждой оси нет РЕАЛЬНОГО "
              "рабочего диапазона (нижняя < верхняя).")
    return lower, upper


def setup_prefill_from_runner(runner) -> Dict[str, Any]:
    """C2 (§17.6.1): значения формы сетапа из ЗАГРУЖЕННОГО проекта.

    Обратная проекция «раннер → ключи виджетов формы "🆕 Новый проект"»: имена
    компонентов/процесс-параметров/откликов, границы долей (режим «Доли (0…1)» —
    массовые части не сериализуются, честно показываем рассчитанные доли),
    реальные границы процесс-осей и seed раннера. Без неё форма после загрузки
    проекта показывала дефолты («A, B, C», 0…1, 150…200), и пользователь видел
    «настройки не подтянулись» (A0.6). Чистая (без Streamlit) — тестируется
    напрямую; применяется отложенно через ключ ``setup_prefill_pending``
    (Streamlit запрещает менять ключ виджета, созданного в том же прогоне).
    """
    sch = runner.current_schema
    mix = list(sch.mixture_names)
    proc = list(sch.process_names)
    q, d = len(mix), len(proc)
    out: Dict[str, Any] = {
        "setup_mix": ", ".join(mix),
        "setup_resp": ", ".join(str(p) for p in runner.property_names),
        "setup_proc": ", ".join(proc),
        "setup_seed": int(getattr(runner, "seed", 0)),
        "setup_comp_mode": "Доли (0…1)",
    }
    mb = sch.mixture_block()
    if mb is not None:
        for i in range(q):
            out[f"setup_lo_{q}_{i}"] = float(mb.lower[i])
            out[f"setup_hi_{q}_{i}"] = float(mb.upper[i])
    pb = sch.process_block()
    if pb is not None:
        for i in range(d):
            # iter87: ключ по ИМЕНИ оси — границы не привязаны к их числу.
            k_lo, k_hi = process_bound_keys(proc[i])
            out[k_lo] = float(pb.lower[i])
            out[k_hi] = float(pb.upper[i])
    # iter31: функциональные группы компонентов (проектная политика)
    out["setup_groups"] = sampling_groups_to_text(
        getattr(runner, "sampling_groups", []) or [])
    # blocking: число партий + фактор/имена блоков (виджеты seed-секции)
    out["setup_seed_blocks"] = int(getattr(runner, "n_blocks_start", 1))
    out["setup_block_factor"] = str(getattr(runner, "block_factor", "") or "")
    for b, nm in (getattr(runner, "block_names", {}) or {}).items():
        out[f"setup_block_name_{int(b)}"] = str(nm)
    # iter41.3: паспорт кампании (метка + обязательные 2D-пары) — политика
    # записывается ДО первого замера и обязана отражаться после загрузки.
    out["setup_campaign_label"] = str(
        getattr(runner, "campaign_label", "") or "")
    out["setup_preflight_pairs"] = preflight_pairs_to_text(
        getattr(runner, "preflight_pairs", []) or [])
    # P2.3: паспорт кампании — лоты/anchor'ы/весы обязаны отражаться в форме
    # после загрузки (иначе повторная сборка проекта молча стёрла бы паспорт).
    out["setup_material_lots"] = material_lots_to_text(
        getattr(runner, "material_lots", {}) or {})
    out["setup_anchor_recipes"] = anchor_recipes_to_text(
        getattr(runner, "anchor_recipes", {}) or {})
    out["setup_pass_weigh_step"] = float(
        getattr(runner, "weighing_step_g", 0.0) or 0.0)
    # iter83: раннер хранит масштаб «г на 1 phr», а ПОЛЕ формы — вес замеса
    # (кг). Возвращаем обратный перевод по спеке проекта, иначе после загрузки
    # в поле «вес замеса» лежало бы число другой размерности (169 «кг» вместо
    # 25). Без спеки Σphr неизвестна — оставляем 0 («не задано»), а не
    # правдоподобную выдумку.
    out["setup_pass_weigh_gpp"] = batch_kg_from_grams_per_phr(
        getattr(runner, "phr_spec", None),
        getattr(runner, "grams_per_phr", 0.0))
    # iter97: единица массы отвеса — тоже политика проекта: без префилла
    # повторная сборка из формы молча вернула бы килограммы, и мелкие навески
    # снова превратились бы в нули в выгрузках.
    out["setup_batch_mass_unit"] = mass_unit_of(runner)
    # iter52/P2.1-UI: дискретные уровни process-осей — политика кампании,
    # которую после загрузки обязана показывать и ФОРМА (иначе повторная
    # сборка проекта молча вернула бы непрерывные оси).
    out["setup_process_levels"] = process_levels_to_text(
        getattr(runner, "process_levels", {}) or {})
    # P3.3: связки осей — политика кампании; без префилла повторная сборка
    # проекта молча вернула бы независимые оси.
    out["setup_process_links"] = process_links_to_text(
        getattr(runner, "process_links", []) or [])
    # P3.1: объявленные ковариаты базы — тоже политика кампании: без
    # префилла повторная сборка проекта молча стёрла бы объявление.
    out["setup_covariates"] = covariate_names_to_text(
        getattr(runner, "covariate_names", []) or [])
    # iter75: экономика проекта (ρ, цены сырья, единицы, роль ρ) — без префилла
    # повторная сборка проекта из формы молча стёрла бы себестоимость.
    econ_on = bool(getattr(runner, "economics_enabled", False))
    out["setup_econ_on"] = econ_on
    if econ_on:
        out["setup_econ_rho"] = str(getattr(runner, "rho_property", "")
                                    or RHO_DEFAULT_NAME)
        out["setup_econ_cur"] = str(getattr(runner, "currency_unit", "")
                                    or CURRENCY_UNIT)
        out["setup_econ_mass"] = str(getattr(runner, "mass_unit", "")
                                     or MASS_UNIT)
        out["setup_econ_rho_unit"] = str(getattr(runner, "rho_unit", "") or "")
        out["setup_econ_rho_role"] = rho_role_to_label(
            str(getattr(runner, "rho_default_role", "") or ""))
        prices = dict(getattr(runner, "component_prices", {}) or {})
        if prices:
            out["setup_econ_prices"] = ", ".join(
                f"{float(prices.get(nm, 0.0)):g}" for nm in mix)

    # iter41.3: активная phr-спека → режим «phr-спека (JSON)» с каноническим
    # JSON to_dicts (round-trip: parse_phr_spec_json(json).spec_hash() == hash).
    spec = getattr(runner, "phr_spec", None)
    if spec is not None:
        out["setup_comp_mode"] = _MODE_PHR
        out["setup_phr_json"] = json.dumps(spec.to_dicts(),
                                           ensure_ascii=False, indent=2)
        # iter41.4: то же самое деревом — чтобы иерархический канал показывал
        # загруженную спеку, а не пустую форму (round-trip сохраняет hash).
        # iter56/P3.2: дерево проецирует ОБЕ схемы (закрыт хвост iter46);
        # схема и group_order префиллятся своими полями формы.
        ver = int(getattr(spec, "schema_version", 1))
        out["setup_phr_schema"] = (_PHR_SCHEMA_V2 if ver == 2
                                   else _PHR_SCHEMA_V1)
        if ver == 2:
            out["setup_phr_group_order"] = ", ".join(
                getattr(spec, "group_order", []) or [])
        try:
            out["setup_phr_tree"] = phr_tree_from_spec(spec)
        except ValueError:
            # Непроецируемый порядок узлов v2 (члены группы не сразу за
            # тоталом): дерево не префиллим — канал JSON выше остаётся
            # полным источником истины, spec_hash не трогаем (A0.6).
            pass
    return out


def project_settings_dataframe(runner) -> pd.DataFrame:
    """Сводка настроек ТЕКУЩЕГО проекта: переменная / тип / границы L…U /
    уровни.

    Показывается после сборки/загрузки проекта, чтобы пользователь видел, какие
    доли компонентов и реальные границы процесс-параметров действуют в движке
    (единый источник истины — ``runner.current_schema``, а не поля формы).

    iter52/P2.1-UI: колонка «уровни» помечает ДИСКРЕТНЫЕ process-оси
    (``rotor_rpm: 400, 900``) — иначе строка «400…900» читалась бы как
    непрерывный интервал, хотя план и оптимум выдаются только на сетке.
    У компонентов смеси ячейка пустая (правило неприменимо), у непрерывных
    process-осей — явное «непрерывная».

    Чистая (без Streamlit) — тестируется напрямую."""
    rows: List[Dict[str, Any]] = []
    sch = runner.current_schema
    levels = dict(getattr(runner, "process_levels", {}) or {})
    mb = sch.mixture_block()
    if mb is not None:
        for nm, lo, hi in zip(mb.names, mb.lower, mb.upper):
            rows.append({"переменная": str(nm), "тип": "компонент смеси (доля)",
                         "нижняя": float(lo), "верхняя": float(hi),
                         "уровни": ""})
    pb = sch.process_block()
    if pb is not None:
        for nm, lo, hi in zip(pb.names, pb.lower, pb.upper):
            lv = levels.get(str(nm))
            rows.append({"переменная": str(nm),
                         "тип": "процесс-параметр (реальные единицы)",
                         "нижняя": float(lo), "верхняя": float(hi),
                         "уровни": (", ".join(f"{float(v):g}" for v in lv)
                                    if lv else "непрерывная")})
    return pd.DataFrame(rows)



def project_economics_dataframe(runner) -> pd.DataFrame:
    """iter82: цены сырья ДЕЙСТВУЮЩЕГО проекта — компонент / цена.

    Читает движок (``component_prices``), а не поля формы: после загрузки
    проекта именно здесь видно, по каким ценам считается себестоимость. До
    iter82 экономики в панели «📋 Настройки проекта» не было вовсе — цены
    существовали только в форме сетапа, и на живом проекте их было не увидеть.

    Чистая (без Streamlit) — тестируется напрямую.
    """
    rep = cv.project_economics_report(runner)
    cur = rep["currency_unit"] or CURRENCY_UNIT
    mass = rep["mass_unit"] or MASS_UNIT
    rows: List[Dict[str, Any]] = []
    for nm in rep["mixture_names"]:
        rows.append({"компонент": str(nm),
                     f"цена, {cur}/{mass}": float(rep["prices"].get(nm, 0.0))})
    return pd.DataFrame(rows)


def branch_prices_dataframe(runner) -> pd.DataFrame:
    """iter82: по каким ценам считает КАЖДАЯ ветка с ценовой ногой.

    Ветка наследует цены проекта ОДИН РАЗ, при рождении (снимок в
    ``_branch_cost``), поэтому после правки цен возможен разнобой: колонка
    «цены» показывает вектор ветки, «актуальность» — совпадает ли он с
    проектным. Молчать об этом нельзя (A0.6). Чистая (без Streamlit).
    """
    rep = cv.project_economics_report(runner)
    rows: List[Dict[str, Any]] = []
    for b in rep["branches"]:
        rows.append({
            "ветка": b["branch_name"],
            "id": b["branch_id"],
            "ρ": b["rho_property"],
            "цены": (", ".join(f"{v:g}" for v in b["prices"])
                     if b["prices"] is not None
                     else "не линейная (не читается)"),
            "актуальность": ("устарели" if b["stale"] else "как в проекте"),
            "ден. канал ρ": _MONEY_RU.get(b["money_channel"], "—"),
        })
    return pd.DataFrame(rows)


def price_edit_message(out: Mapping[str, Any], *, currency: str = CURRENCY_UNIT,
                       mass: str = MASS_UNIT) -> str:
    """iter82: человеческий отчёт о правке цен (что изменилось и что с ветками).

    Чистая функция (без Streamlit): ``out`` — результат
    :meth:`CampaignController.set_project_prices`. Показывает ИМЕННО изменённые
    позиции (старое → новое), судьбу веток и, если перенос не делали, сколько
    веток осталось на старых ценах — иначе правка выглядела бы «применилось
    везде», хотя это не так (A0.6).
    """
    before = dict(out.get("prices_before") or {})
    after = dict(out.get("prices_after") or {})
    changed = [f"{k}: {float(before.get(k, 0.0)):g} → {float(after[k]):g}"
               for k in after
               if float(before.get(k, float("nan"))) != float(after[k])]
    parts = ["Цены сырья обновлены"
             + (f" ({currency}/{mass}): " + "; ".join(changed) if changed
                else ": значения не изменились")]
    upd = list(out.get("branches_updated") or [])
    if out.get("applied_to_branches"):
        if upd:
            parts.append(
                "Ветки переведены на новые цены: "
                + "; ".join(f"{u['branch_name']} (d_best "
                            f"{u['d_best_before']:.3f} → "
                            f"{u['d_best_after']:.3f})" for u in upd))
        else:
            parts.append("Веток с ценовой ногой нет — переносить было нечего.")
    elif int(out.get("n_stale_branches") or 0):
        parts.append(
            f"Уже созданные ветки ({out['n_stale_branches']} шт.) продолжают "
            "считать по СТАРЫМ ценам: новые цены подхватят только новые ветки.")
    if out.get("all_zero"):
        parts.append("Внимание: все цены нулевые — себестоимость тождественно "
                     "нулевая.")
    parts.append(f"База опытов не изменилась: {int(out.get('n_points') or 0)} "
                 "точек.")
    return " ".join(parts)


def render_project_economics(runner) -> None:
    """iter82: блок «💰 Экономика проекта» на ЖИВОМ проекте — показ и ПРАВКА цен.

    Зачем: закупочная цена меняется по ходу кампании (новый лот, новый
    поставщик), а до iter82 единственным путём была кнопка «🏗 Построить
    проект» — она собирает НОВЫЙ раннер с ПУСТОЙ базой, то есть смена цены
    стоила всех измеренных опытов. Здесь цены правятся ШТАТНЫМ
    :meth:`CampaignController.set_project_prices`: база опытов не трогается.

    A0.6: перенос новых цен на УЖЕ созданные ветки — отдельная галочка с
    предупреждением (переписывает их ценовую ногу и меняет d_best), а не
    молчаливый побочный эффект.
    """
    rep = cv.project_economics_report(runner)
    st.caption(f"{PROJECT_ECON_LABEL}:")
    if not rep["enabled"]:
        st.caption("Экономика проекта ВЫКЛЮЧЕНА: ветки чисто технические, "
                   "денежный критерий остановки не применяется. Включить можно "
                   "только пересборкой проекта (форма «🆕 Новый проект»).")
        return
    # iter85: «нет ρ» и «нет цен» — РАЗНЫЕ состояния, и лечатся по-разному.
    # ρ — отклик: объявить её на непустой базе нельзя без домера плотности у
    # снятых точек, поэтому это по-прежнему дело пересборки. А цены — факт
    # снабжения: они вносятся ЗДЕСЬ в любой момент, в том числе ПЕРВЫЙ раз.
    # До iter85 панель при пустых ценах отсылала в форму «🆕 Новый проект», а
    # форма без цен не собирала проект — получался замкнутый круг.
    if not rep["rho_property"]:
        st.caption("Экономика включена, но ρ-отклик не объявлен: "
                   "себестоимость не считается. Плотность — измеряемый отклик, "
                   "поэтому объявить её можно только в форме «🆕 Новый проект» "
                   "(на снятых точках её пришлось бы домерять).")
        return
    if not rep["prices"]:
        st.warning(
            "Цены сырья пока НЕ заданы: себестоимость не считается, ветки "
            "рождаются техническими (денежный стоп §4 не применяется). Это не "
            "нули — нуль означал бы «сырьё бесплатно». Введите цены ниже: база "
            "опытов и схема при этом не затрагиваются.")
    cur = rep["currency_unit"] or CURRENCY_UNIT
    mass = rep["mass_unit"] or MASS_UNIT
    st.caption(
        f"ρ = «{rep['rho_property']}» "
        f"({rho_role_to_label(rep['rho_default_role'])}), цены в {cur}/{mass}. "
        + item_cost_formula_caption(cur, mass, rep["rho_unit"]))
    if rep["all_zero"]:
        st.warning("Все цены сырья нулевые: себестоимость тождественно "
                   "нулевая, денежный критерий не работает.")
    st.dataframe(project_economics_dataframe(runner),
                 width="stretch", hide_index=True)
    if rep["branches"]:
        st.dataframe(branch_prices_dataframe(runner),
                     width="stretch", hide_index=True)
    if rep["n_stale_branches"]:
        st.warning(
            f"Ветки считают себестоимость по УСТАРЕВШИМ ценам: "
            f"{rep['n_stale_branches']} шт. Ветка наследует цены один раз, при "
            f"создании — чтобы перевести её на текущие, отметьте перенос ниже "
            f"и примените цены заново.")

    with st.form("proj_prices_form"):
        st.caption(
            ("Ввод цен ДЕЙСТВУЮЩЕГО проекта (сейчас они не заданы): база опытов"
             if not rep["prices"] else
             "Правка цен ДЕЙСТВУЮЩЕГО проекта: база опытов")
            + f" ({rep['n_points']} точек) и схема не затрагиваются — "
              f"измеренные свойства от цены сырья не зависят.")
        txt = st.text_input(
            f"Цены компонентов {rep['mixture_names']}, {cur}/{mass} "
            "(через запятую)",
            # iter85: цен нет ⇒ поле ПУСТОЕ. Предзаполнять нулями нельзя:
            # «0» означает «сырьё бесплатно», и один клик «Применить» тихо
            # превратил бы «не знаю» в заниженную себестоимость (A0.6).
            value=(", ".join(f"{float(rep['prices'].get(nm, 0.0)):g}"
                             for nm in rep["mixture_names"])
                   if rep["prices"] else ""),
            key="proj_prices_txt",
            help="В том же порядке, что компоненты. Значение нужно для КАЖДОГО "
                 "компонента: пропуск, доопределённый нулём, тихо занижает "
                 "себестоимость и уводит оптимум к дорогому сырью. Пустое поле "
                 "— «цены не заданы»: себестоимость не считается (уже заданные "
                 "цены при этом снимаются).")
        to_branches = st.checkbox(
            "Перенести новые цены на уже созданные ветки",
            value=False, key="proj_prices_to_branches",
            help="Ценовая нога ветки — часть её истории, поэтому по умолчанию "
                 "ветки НЕ переписываются: новые цены подхватят только ветки, "
                 "созданные после правки. С галочкой ветки переводятся на "
                 "текущие цены и их d_best пересчитывается (измеренные отклики "
                 "при этом не меняются, И-1).")
        if st.form_submit_button("💾 Применить цены"):
            ctrl = get_campaign_controller()
            if ctrl is None:      # pragma: no cover — панель живёт при проекте
                st.error("Проекта в сессии нет: применять цены некуда.")
                return
            try:
                prices = parse_component_prices(txt, rep["mixture_names"])
                out = ctrl.set_project_prices(
                    prices, apply_to_branches=bool(to_branches))
            except (ValueError, KeyError) as exc:
                st.error(str(exc))
            else:
                _flash(price_edit_message(out, currency=cur, mass=mass))
                st.rerun()


def render_project_settings(runner) -> None:
    """📋 Панель «настройки проекта» (читает движок, не форму).

    C2: после загрузки проекта именно здесь видно, что доли компонентов,
    границы процесс-параметров и отклики ПОДТЯНУЛИСЬ (двойник формы сетапа,
    но по фактическому состоянию раннера)."""
    with st.expander("📋 Настройки проекта"):
        st.caption(
            f"Отклики: {', '.join(runner.property_names)} · схема v"
            f"{int(runner.current_schema_version)} · зерно ГСЧ проекта = "
            f"{int(getattr(runner, 'seed', 0))} · общая база: "
            f"{len(runner.points)} точек. Границы ниже — те, по которым "
            "реально работает движок (сохраняются и загружаются с проектом).")
        groups = getattr(runner, "sampling_groups", []) or []
        if groups:
            st.caption("Функциональные группы (стратификация суммы ниши, "
                       "iter31): "
                       + " · ".join("{" + ", ".join(g) + "}" for g in groups))
        # iter52/P2.1-UI: дискретные оси — политика кампании «что умеет
        # железо»; тут состояние показывается ЯВНО (в т.ч. «все непрерывны»),
        # чтобы после загрузки было видно, действует сетка или нет.
        st.caption(levels_caption(getattr(runner, "process_levels", {}) or {}))
        # P3.3: связанные оси — то же правило видимости, что у уровней.
        st.caption(links_caption(getattr(runner, "process_links", []) or []))
        st.dataframe(project_settings_dataframe(runner),
                     width="stretch", hide_index=True)
        # iter82: ЭКОНОМИКА — единственное место, где цены живого проекта видны
        # и правятся без пересборки (пересборка обнулила бы базу опытов).
        render_project_economics(runner)
        # iter41.3: паспорт кампании — phr-спека / метка / пары (read-only).

        st.caption("🪪 Паспорт кампании (CAMPAIGN_SPEC_PVC §3):")
        st.dataframe(campaign_passport_dataframe(runner),
                     width="stretch", hide_index=True)
        spec = getattr(runner, "phr_spec", None)
        if spec is not None:
            st.code(spec.spec_hash(), language=None)
            st.caption("spec_hash активной phr-спеки (полный hex) — сверяйте "
                       "с зафиксированным в документации кампании.")
            # iter50/P1.3: геометрия спеки видна и ПОСЛЕ загрузки проекта —
            # роли/техлимиты/шкалы/порядок групп, а не только хеш.
            st.caption(phr_spec_policy_caption(spec))
            st.dataframe(phr_spec_summary_dataframe(spec),
                         width="stretch", hide_index=True)



#: iter90: раскрытость формы «🆕 Новый проект» — СОСТОЯНИЕ приложения, а не
#: производная от «есть ли проект». Прежний вызов
#: ``st.expander(..., expanded=ctrl is None)`` держал раскрытость только в
#: браузере, привязанной к ПОЗИЦИИ узла в дереве элементов, и пересчитывал
#: дефолт на каждом прогоне: первое же изменение дерева после сборки проекта
#: (отложенное ``st.info`` смены фазы, см. ``decide_tab``) перемонтировало
#: экспандер и захлопывало форму прямо под руками технолога — внешне «страница
#: перезагрузилась» (живой отказ 13.08.2026: правка ВЕРХНЕЙ границы
#: процесс-оси). Ключ НЕ ``setup_*`` намеренно: это состояние ИНТЕРФЕЙСА, ему
#: нечего делать в черновике проекта (``setup_draft_fields`` берёт ``setup_*``).
SETUP_FORM_OPEN_KEY = "ui_setup_form_open"

#: Отложенная раскрытость формы (аналог ``setup_prefill_pending``): пишется в
#: обработчиках, когда виджет экспандера УЖЕ создан в текущем прогоне
#: (Streamlit запрещает менять ключ созданного виджета), применяется в начале
#: ``render_setup_form`` следующего прогона — все такие обработчики завершаются
#: ``st.rerun``, поэтому для человека это происходит в момент его действия.
SETUP_FORM_OPEN_PENDING = "ui_setup_form_open_pending"


def _supports_stateful_expander() -> bool:
    """Умеет ли установленный Streamlit ``st.expander(key=…, on_change=…)``.

    Стейтфул-экспандер (раскрытость как состояние виджета) есть в 1.58;
    ``requirements.txt`` заявляет минимум 1.28 — на старой сборке форма
    откатывается к прежнему поведению (см. :func:`setup_expander_kwargs`).
    """
    try:
        import inspect
        params = inspect.signature(st.expander).parameters
        return "key" in params and "on_change" in params
    except (ValueError, TypeError):  # pragma: no cover — экзотические сборки
        return False


def setup_expander_kwargs(*, stateful: bool, fallback_expanded: bool
                          ) -> Dict[str, Any]:
    """Аргументы экспандера формы сетапа (чистая — тестируется без Streamlit).

    * ``stateful=True`` → раскрытостью владеет ключ
      :data:`SETUP_FORM_OPEN_KEY` в ``session_state`` (``on_change="rerun"``
      делает экспандер виджетом): состояние переживает сдвиг дерева элементов
      и НЕ пересчитывается из «есть ли проект» на каждом прогоне. ``expanded``
      передаётся КОНСТАНТОЙ: он входит в идентичность виджета (element_id),
      и меняющееся значение пересоздавало бы виджет со сбросом состояния —
      ровно тот дефект, который здесь чинится.
    * ``stateful=False`` (старый Streamlit) → прежнее поведение iter72:
      ``expanded`` от ``fallback_expanded`` (пустая сессия — форма открыта,
      проект есть — свёрнута).
    """
    if not stateful:
        return {"expanded": bool(fallback_expanded)}
    return {"expanded": True, "key": SETUP_FORM_OPEN_KEY,
            "on_change": "rerun"}


def render_setup_form() -> None:

    """§17.4 (Ш3b): форма РЕАЛЬНОГО сетапа — mixture + процесс + отклики.


    По кнопке строит :class:`MixtureProcessRunner` (:class:`ManualOracle`, пустая
    база) и кладёт :class:`CampaignController` в ``session_state`` под тем же
    ключом, что и демо-кампания (главный поток §17 — один движок). Реального
    оракула нет: стартовые отклики вносит пользователь в ручном seed-цикле ниже.

    UX (iter72): форма живёт на закладке «🌱 Старт» рабочей области, рядом с
    панелью «📁 Проект» — сайдбар упразднён, левая колонка целиком отдана
    ассистенту (эскиз пользователя). Кнопка «🏗 Построить проект» — ВНУТРИ
    формы (это её submit: собирает раннер из введённых полей), поэтому не
    висит отдельной сиротой на странице.
    """
    # C2: отложенный префилл формы из ЗАГРУЖЕННОГО проекта — применяем ДО
    # инстанцирования виджетов формы (ключ кладёт загрузчик панели «📁 Проект»;
    # менять session_state виджета можно только до его создания в прогоне).
    # iter81: и ТОЛЬКО те ключи, которым присваивать РАЗРЕШЕНО. Черновик,
    # сохранённый до iter81, несёт на диске ключ пустого загрузчика спеки
    # (setup_phr_file: null) — без фильтра загрузка такого проекта роняла всё
    # приложение StreamlitValueAssignmentNotAllowedError.
    _pending = st.session_state.pop("setup_prefill_pending", None)
    if _pending:
        # iter87: границы process-осей переехали на ключи ПО ИМЕНИ оси. Все
        # четыре источника префилла (панель загрузки, черновик с диска, две
        # кнопки дока) идут через эту точку, поэтому перевод старого
        # позиционного формата делаем ровно здесь — иначе загрузка проекта,
        # сохранённого до iter87, показала бы пустые границы вместо настроек.
        _pending = migrate_process_bound_fields(_pending)
        for _k, _v in cs.settable_setup_fields(_pending).items():
            st.session_state[_k] = _v
        # iter85: поле цен переживает СМЕНУ СОСТАВА — оно лежит в
        # setup_draft.json и возвращается ЭТИМ ЖЕ префиллом. Черновик
        # ПВХ-проекта нёс «0, 0, 0» от дефолтных «A, B, C», а компонентов в
        # спеке 18 — сборка отказывала «Нужно 18 цен», хотя этих нулей
        # пользователь не вводил и на экране не видел. Перезапуск приложения не
        # помогал: значение приходит с ДИСКА, а Streamlit при существующем ключе
        # игнорирует новый value=. Поэтому сверяем здесь, ДО инстанцирования
        # виджета, и чистим — но НЕ молча (сообщение у блока экономики, A0.6).
        #
        # ВАЖНО: только для значений ПРЕФИЛЛА. Частичный ввод, сделанный
        # человеком в этом сеансе, чистить нельзя — он обязан приводить к
        # ЯВНОМУ отказу сборки, иначе «95, 200» на трёх компонентах молча
        # превратилось бы в «цены не заданы» (тест поймал именно это).
        _stale_n = stale_prices_count(
            str(_pending.get("setup_econ_prices", "") or ""),
            setup_mixture_names(
                _parse_names(st.session_state.get("setup_mix", "")),
                st.session_state.get("setup_phr_spec_obj")))
        if _stale_n is not None:
            st.session_state["setup_econ_prices"] = ""
            st.session_state["setup_econ_prices_stale_n"] = int(_stale_n)
    # iter90: раскрытость формы — состояние ВИДЖЕТА (ключ + on_change), а не
    # производная «есть ли проект». Прежний expanded=(ctrl is None) жил только
    # в браузере и был привязан к ПОЗИЦИИ узла: первый же сдвиг дерева после
    # сборки/загрузки (одноразовые сообщения decide_tab / camp_loaded_msg)
    # перемонтировал экспандер и захлопывал форму под руками технолога —
    # выглядело как перезагрузка страницы (живой отказ 13.08.2026: правка
    # верхней границы процесс-оси). Отложенное значение кладут загрузчики
    # проекта (SETUP_FORM_OPEN_PENDING) — сам виджет в их прогоне уже создан.
    _stateful = _supports_stateful_expander()
    _open_pending = st.session_state.pop(SETUP_FORM_OPEN_PENDING, None)
    if _stateful:
        if _open_pending is not None:
            st.session_state[SETUP_FORM_OPEN_KEY] = bool(_open_pending)
        elif SETUP_FORM_OPEN_KEY in st.session_state:
            # ПИН (само-присваивание, как campaign_name в main): переводит
            # ключ из widget-state в app-state. Без пина Streamlit чистит
            # состояние виджета между прогонами, и значение снова считалось
            # бы от дефолта — форма опять захлопывалась бы после сборки.
            st.session_state[SETUP_FORM_OPEN_KEY] = \
                bool(st.session_state[SETUP_FORM_OPEN_KEY])
        else:
            # Первый прогон сессии: пустая сессия — форма открыта (это вход
            # в работу), проект уже есть — свёрнута. Дальше — состояние.
            st.session_state[SETUP_FORM_OPEN_KEY] = \
                get_campaign_controller() is None
    with st.expander("🆕 Новый проект — настройка области опытов (§17.4)",
                     **setup_expander_kwargs(
                         stateful=_stateful,
                         fallback_expanded=get_campaign_controller() is None)):
        st.caption(
            "Область задаётся сразу целиком: состав смеси (сумма долей = 1) × "
            "диапазоны процесс-параметров в реальных единицах. Отклики "
            "(свойства) измеряются вручную — расчётного симулятора для реального "
            "проекта нет (кнопка «Заполнить тестовыми значениями» в стартовом "
            "плане оставлена для проверки хода работы без лаборатории, A0.6).")
        mix_txt = st.text_input("Компоненты смеси (через запятую)",
                                value="A, B, C", key="setup_mix")
        resp_txt = st.text_input("Отклики / свойства (через запятую)",
                                 value="strength, gloss, rho", key="setup_resp")

        # Замечание 1: ограничения состава — форма «Доли / Массовые части» с
        # попарными полями L·X / U·X по каждому компоненту (форма-близнец сайдбара
        # pipeline). Части → доли каноничной parts_ranges_to_fraction_bounds.
        mix_live = _parse_names(mix_txt)
        mlo, mhi = render_composition_bounds(mix_live, key_prefix="setup")
        # iter41.1: активная phr-спека (разобрана формой выше) и признак режима.
        phr_mode = str(st.session_state.get("setup_comp_mode", "")) == _MODE_PHR
        phr_spec_live: Optional[PhrSpec] = (
            st.session_state.get("setup_phr_spec_obj") if phr_mode else None)

        # iter31: функциональные группы — априорное химическое знание «эти
        # компоненты — одна ниша». Включает стратифицированное сэмплирование по
        # СУММЕ группы: без него равномерная выборка не достаёт края диапазона
        # суммарной дозы ниши (Beta-концентрация), план не покрывает главную ось.
        # iter41.1: при активной phr-спеке группы к сэмплингу НЕ применяются
        # (_phase_candidates идёт phr-путём) — поле скрыто с подписью.
        if phr_mode:
            groups_txt = ""
            st.caption("Функциональные группы (iter31) в режиме phr-спеки не "
                       "применяются: сэмплинг кандидатов идёт decode-путём "
                       "спеки (iter33), стратификация групп — только для "
                       "box-режимов.")
        else:
            groups_txt = st.text_area(
                "Функциональные группы компонентов (опц.)", value="",
                key="setup_groups",
                help="Одна строка = одна группа: имена компонентов через "
                     "запятую (например, конкурирующие пластификаторы одной "
                     "ниши). Стартовый дизайн будет равномерно покрывать "
                     "СУММАРНУЮ дозу каждой группы, а не только середину "
                     "диапазона. Группы не должны пересекаться. Пусто — без "
                     "группировки.")

        proc_txt = st.text_input("Процесс-параметры (через запятую)",
                                 value="T, P", key="setup_proc")
        # Замечание 2: границы процесса — попарные поля L/U на каждый параметр в
        # РЕАЛЬНЫХ единицах (форма-близнец ограничений состава), а не «через
        # запятую» — понятнее и меньше ошибок. Нормировку в код [0,1] движок
        # делает сам.
        proc_live = _parse_names(proc_txt)
        plo, phi = render_process_bounds(proc_live, key_prefix="setup")

        # iter52/P2.1-UI: ДИСКРЕТНЫЕ уровни process-осей (что умеет железо).
        # Ядро (iter51) снапит и план, и argmax на сетку — но задать её было
        # нечем: план предлагал 673 об/мин, оператор ставил 900 (A0.6).
        levels_txt = st.text_area(
            "Дискретные уровни process-осей (опц.)", value="",
            key="setup_process_levels",
            help="Одна строка = одна ось: «имя: уровень, уровень…» в РЕАЛЬНЫХ "
                 "единицах (например, «rotor_rpm: 400, 900» — две передачи "
                 "экструдера). Ось без строки остаётся НЕПРЕРЫВНОЙ. И план, и "
                 "рекомендованный оптимум будут выдаваться ТОЛЬКО в этих "
                 "режимах — иначе лаборатория ставит ближайший достижимый, а "
                 "модель учится на другом значении.")

        # P3.3: связанные оси — производная величина = разность двух осей с
        # полосой реализуемости по железу (dT_head = T_адаптер − T_пласт).
        links_txt = st.text_area(
            "Связанные process-оси (опц.)", value="",
            key="setup_process_links",
            help="Одна строка = одна связка: «имя: осьA - осьB : lo, hi» в "
                 "РЕАЛЬНЫХ единицах (например, «dT_head: T_adapter - "
                 "T_plast : 10, 60» — перепад в голове экструдера, который "
                 "держит нагреватель). Открытая сторона — «*». И план, и "
                 "оптимум будут выдаваться только с реализуемой разностью; "
                 "ось не может одновременно быть в связке и на дискретных "
                 "уровнях.")

        # iter87: рассинхрон ИМЁН — уровни/связки ссылаются на ось, которой в
        # поле осей нет. Штатные сеттеры отвергнут это при сборке, но сказать
        # надо РАНЬШЕ: на живом проекте (13.08.2026) поле осей и блок границ
        # разошлись, и человек не понимал, почему форма выглядит «чужой».
        _unknown = unknown_process_axis_names(proc_live, levels_txt, links_txt)
        if _unknown:
            st.warning(
                "В уровнях/связках упомянуты оси, которых нет в поле "
                "«Процесс-параметры»: " + ", ".join(_unknown)
                + f". Текущие оси: {', '.join(proc_live) or '—'}. Проект с "
                  "таким расхождением не соберётся — поправьте имя оси или "
                  "уберите строку.")

        # iter75: ЭКОНОМИКА ПРОЕКТА — плотность ρ входит в экономику проекта ПО
        # УМОЛЧАНИЮ (решение сессии 12.08.2026), поэтому объявляется ЗДЕСЬ, на
        # стартовой странице, а не выбирается заново в каждой ветке: закупочная
        # цена сырья — факт проекта. Отключается ЯВНО галкой; ρ так же явно
        # переводится в ЦЕЛЕВОЙ параметр (роли §5 — ядро умеет switch_role).
        st.markdown(f"**{PROJECT_ECON_LABEL}**")
        econ_on = st.checkbox(
            "Учитывать себестоимость изделия (плотность ρ + цены сырья)",
            value=True, key="setup_econ_on",
            help="Включено по умолчанию: себестоимость — штатная часть проекта. "
                 "Снятие галочки ЯВНО выключает экономику: ветки будут чисто "
                 "техническими, денежный стоп (§4) не применяется.")
        econ_rho = RHO_DEFAULT_NAME
        econ_prices_txt = ""
        econ_rho_unit = ""
        econ_cur = CURRENCY_UNIT
        econ_mass = MASS_UNIT
        econ_role_label = RHO_ROLE_PRICE_LABEL
        if econ_on:
            uc = st.columns([2, 1, 1])
            econ_rho = uc[0].text_input(
                "Отклик плотности ρ", value=RHO_DEFAULT_NAME,
                key="setup_econ_rho",
                help="Плотность — ПОЛНОЦЕННЫЙ отклик (§3): её измеряют в "
                     "лаборатории, как глянец или прочность. Если этого имени "
                     "нет в списке откликов выше, оно будет добавлено "
                     "автоматически — и появится столбцом в стартовом плане.")
            econ_cur = uc[1].text_input(
                "Валюта", value=CURRENCY_UNIT, key="setup_econ_cur",
                help="Обозначение денежной единицы (₽, $, €…) — идёт в подписи "
                     "цен, экономики и в Excel-выгрузку.")
            econ_mass = uc[2].text_input(
                "Единица массы", value=MASS_UNIT, key="setup_econ_mass",
                help="ОДНА единица массы и для цены сырья, и для плотности ρ: "
                     "тогда пересчёт в себестоимость прямой, без переводных "
                     "коэффициентов.")
            st.caption(item_cost_formula_caption(econ_cur, econ_mass, ""))
            pc2 = st.columns([3, 2])
            # iter85: имена — из ТОГО ЖЕ источника, что и сборка проекта
            # (setup_mixture_names): в режиме phr-спеки текстовое поле
            # «Компоненты смеси» игнорируется, компоненты берутся из спеки.
            # Раньше подпись и дефолт строились по текстовому полю, а гейт
            # сборки требовал цены по спеке — с 18-компонентной спекой форма
            # просила «3 цены», а сборка отказывала «нужно 18», и ввести
            # правильное число было нельзя.
            econ_comps = setup_mixture_names(mix_live, phr_spec_live)
            econ_prices_txt = pc2[0].text_input(
                f"Цены компонентов {econ_comps}, {econ_cur}/{econ_mass} "
                "(через запятую; пусто — цены пока неизвестны)",
                value="",
                key="setup_econ_prices",
                help="В том же порядке, что компоненты выше. Либо цена для "
                     "КАЖДОГО компонента, либо ПУСТО: частичный список — "
                     "отказ, потому что пропуск, доопределённый нулём, тихо "
                     "занижает себестоимость и уводит оптимум к дорогому "
                     "сырью. Пустое поле — законное «цены ещё не заданы»: "
                     "проект собирается, себестоимость не считается, цены "
                     "вносятся позже в «📋 Настройки проекта → 💰 Экономика "
                     "проекта» БЕЗ пересборки и без потери опытов.")
            econ_rho_unit = pc2[1].text_input(
                f"Единица ρ", value=f"{econ_mass}/изд", key="setup_econ_rho_unit",
                help="Как подписана плотность в таблицах ввода: масса изделия в "
                     "той же единице массы (например «кг/изд»). На арифметику не "
                     "влияет — только на подписи.")
            # A0.6: «включено, но все цены нулевые» — себестоимость тождественно
            # ноль, желательность цены всегда 1, экономика не работает. Молчать
            # об этом нельзя: пользователь будет считать, что цена учтена.
            _pv = _parse_floats(econ_prices_txt)
            if _pv is not None and _pv and not any(v > 0 for v in _pv):
                st.warning(
                    "Все цены сырья нулевые: себестоимость выйдет тождественно "
                    "нулевой, и денежный критерий работать не будет. Введите "
                    "реальные цены или снимите галочку выше.")
            # iter85: пустое поле — законное «цены ещё не заданы». Состояние
            # видимое (A0.6): проект соберётся, но себестоимость считаться не
            # начнёт, и ветки до ввода цен будут техническими. Это НЕ нули:
            # нуль означал бы «сырьё бесплатно» и участвовал бы в расчёте.
            elif _pv is not None and not _pv:
                st.info(
                    "Цены сырья пока не заданы — так можно: проект соберётся, "
                    "но себестоимость считаться не будет, а ветки, созданные "
                    "до ввода цен, останутся техническими. Внесите цены позже "
                    "в «📋 Настройки проекта → 💰 Экономика проекта» — без "
                    "пересборки проекта и без потери измеренных опытов.")
            # iter85: поле было очищено выше, потому что несло цены ПОД ДРУГОЙ
            # состав (сохранённый черновик). Молчать нельзя: пользователь имеет
            # право знать, что его прежний ввод отброшен и почему.
            _stale_was = st.session_state.pop("setup_econ_prices_stale_n", None)
            if _stale_was is not None:
                st.warning(
                    f"Поле цен очищено: в нём лежало {int(_stale_was)} значений "
                    f"под ПРЕЖНИЙ состав, а компонентов сейчас "
                    f"{len(econ_comps)} (значение сохранялось в черновике "
                    f"проекта вместе с формой). Введите цены заново по текущему "
                    f"составу либо оставьте поле пустым и внесите их позже.")
            econ_role_label = st.radio(
                "Роль ρ по умолчанию в новых ветках", RHO_ROLE_LABELS,
                index=0, key="setup_econ_rho_role",
                help="«Вход себестоимости» — ρ уточняется ради точной цены "
                     "(денежный канал разведки ЖИВОЙ). «Целевой параметр» — ρ "
                     "становится целью ветки (например, минимизировать массу "
                     "изделия); денежный канал при этом зануляется, чтобы одна "
                     "и та же польза не считалась дважды. Роль каждой ветки "
                     "можно поменять позже в её карточке.")

        # iter41.2: паспорт кампании — записать ДО первого замера

        # (CAMPAIGN_SPEC_PVC §3: задним числом не восстанавливается).
        st.markdown("**🪪 Паспорт кампании (опц., CAMPAIGN_SPEC_PVC §3)**")
        st.caption("Заполните ДО первого замера: метаданные точек задним "
                   "числом не восстанавливаются.")
        label_txt = st.text_input(
            "Метка кампании", value="", key="setup_campaign_label",
            help="Записывается в происхождение каждой новой точки (вместе с "
                 "отпечатком активной phr-спеки и номером партии) — без неё "
                 "сдвиг между партиями при поэтапном расширении не отделить.")
        pairs_txt = st.text_area(
            "Обязательные 2D-пары", value="", key="setup_preflight_pairs",
            help="Проверка совместного покрытия пар при проверке плана. Одна "
                 "строка = пара, стороны через «|», ось-сумма — имена через "
                 "запятую. В режиме phr-спеки можно указывать имя ГРУППЫ "
                 "(например, FILLER) — она развернётся в сумму членов "
                 "(iter76). Например:\n"
                 "UV_CSFCP | TiO2_BLR895\n"
                 "T | PMPlus_8, DL_531")
        # P2.3: лоты сырья, anchor-рецепты и разрешение весов — часть
        # паспорта (CAMPAIGN_SPEC_PVC §3: записать ДО первого замера).
        lots_txt = st.text_area(
            "Лоты сырья (опц.)", value="", key="setup_material_lots",
            help="Партия (лот) сырья каждого компонента: одна строка = "
                 "«компонент: лот» (например, «TiO2_BLR895: L-2408-17»). "
                 "Постфактум не восстановить, какая партия стояла за точкой "
                 "— лотовый дрейф припишется составу.")
        anchors_txt = st.text_area(
            "Anchor-рецепты, phr (опц.)", value="",
            key="setup_anchor_recipes",
            help="Реперные производственные рецепты в phr: одна строка = "
                 "«имя: комп=phr, комп=phr, …» (например, «anchor_main: "
                 "PVC_67=70, PVC_71=30, DINP=10»). Против anchor'а сверяется "
                 "round-trip спеки и дрейф между фазами.")
        # iter83: пара «весы + замес». Раньше вторым полем просили «г на 1 phr»
        # — величину, которой в цехе не оперируют: чтобы её назвать, надо
        # сначала перебрать варианты рецептов и посмотреть, при каком вводе
        # базового компонента выходит нужный масштаб. Спрашиваем то, что
        # известно (вес замеса), а «г/phr» для ядра считаем сами
        # (batch_grams_per_phr) — он остаётся ВНУТРЕННИМ масштабом δ.
        pwc = st.columns(2)
        pass_step = pwc[0].number_input(
            "Цена деления весов, г (паспорт)", min_value=0.0, value=0.0,
            step=0.01, format="%.4f", key="setup_pass_weigh_step",
            help="Дискретность лабораторных весов, на которых развешивают "
                 "компоненты. 0 у ОБОИХ полей = не задано; заполнено ОДНО из "
                 "двух — явная ошибка (разрешение навески не определимо).")
        pass_batch = pwc[1].number_input(
            "Вес одного замеса рецепта, кг (паспорт)", min_value=0.0,
            value=0.0, step=0.5, format="%.4f", key="setup_pass_weigh_gpp",
            help="Полная масса одного замеса. Из неё и цены деления весов "
                 "считается достижимость навески КАЖДОГО компонента: "
                 "массовые доли спеки × вес замеса = граммы. При сборке "
                 "проекта покажем, что не взвешивается и где нужен премикс.")
        # iter97: ЕДИНИЦА МАССЫ ОТВЕСА — один раз на проект, дальше тащится во
        # ВСЕ таблицы и листы Excel. Раньше единица была константой «кг» в коде
        # UI, и при замесе 10 кг мелкие компоненты (UV 0,05 phr ≈ 2 г) после
        # округления печатались нулями, а лист «Навеска» жил в граммах — в
        # одном файле два масштаба массы.
        batch_unit = st.selectbox(
            "Единица массы отвеса (для всех таблиц и выгрузок)",
            MASS_UNIT_NAMES,
            index=MASS_UNIT_NAMES.index(DEFAULT_MASS_UNIT),
            key="setup_batch_mass_unit",
            help="В чём показывать массу компонентов везде: план по партиям, "
                 "расход сырья, база опытов, рецепт ветки. Внутри проект "
                 "считает в килограммах — это единица ПОКАЗА, на математику "
                 "и на δ навески она не влияет. Для мелких добавок (0,05 phr) "
                 "берите граммы: в килограммах они округляются в нули. Это НЕ "
                 "единица цены сырья — та задаётся в блоке экономики выше.")
        # P3.1: ковариаты базы — телеметрия прогона (M(t)/SME, Die_Pressure,
        # торк, вытяжка, наработка вала): столбцы базы, НЕ отклики модели.
        cov_txt = st.text_input(
            "Условия прогона — дополнительные показания (опц.)", value="",
            key="setup_covariates",
            help="Имена через запятую (например: SME, Die_Pressure, торк, "
                 "вытяжка, наработка_вала). Это СТОЛБЦЫ общей базы, а не "
                 "отклики: в модели свойств не входят, в целях не участвуют, но "
                 "записываются при каждом замере — задним числом эти показания "
                 "не восстановить. Значения вносятся в таблицах стартового "
                 "плана и рабочего стола (пустые ячейки допустимы).")

        seed_v = st.number_input(

            "Зерно ГСЧ проекта", value=1, step=1, key="setup_seed",
            help="Зерно генератора случайных чисел движка проекта: фиксирует "
                 "воспроизводимость стартового плана и внутренних перезапусков "
                 "оптимизатора. Одно и то же значение → тот же результат; на "
                 "состав и границы НЕ влияет.")
        if st.button("🏗 Построить проект", key="setup_build"):
            try:
                mix = _parse_names(mix_txt)
                proc = _parse_names(proc_txt)
                resp = _parse_names(resp_txt)
                # plo/phi уже собраны формой render_process_bounds выше (реальные
                # единицы, попарно L/U). Пустой список процесс-параметров → форма
                # вернула (None, None); build_setup_runner отвергнет пустой proc.
                if plo is None or phi is None:
                    raise ValueError("Добавьте хотя бы один процесс-параметр "
                                     "и задайте его границы (§17.4).")
                # mlo/mhi уже посчитаны формой render_composition_bounds выше
                # (доли; None — полный симплекс; в режиме phr-спеки —
                # fraction_bounds спеки).
                if phr_mode and phr_spec_live is None:
                    raise ValueError(
                        "Режим «phr-спека (JSON)»: спека не разобрана — "
                        "исправьте JSON (ошибка показана в форме выше).")
                # iter41.1: имена компонентов — из спеки (поле игнорируется),
                # иначе рассинхрон имён и молчаливый откат на бокс-сэмплер.
                mix = setup_mixture_names(mix, phr_spec_live)
                # iter75: ρ обязана быть ОТКЛИКОМ (§3) — дописываем её ДО сборки
                # раннера, иначе столбца «ρ (lab)» не будет в стартовом плане, а
                # добавление отклика потом оставит MISSING у снятых точек (§13.7).
                if econ_on:
                    resp = ensure_rho_in_responses(resp, econ_rho)

                runner = build_setup_runner(
                    mixture_names=mix, process_names=proc,
                    process_lower=plo, process_upper=phi,
                    response_names=resp, mixture_lower=mlo, mixture_upper=mhi,
                    seed=int(seed_v))
                if phr_spec_live is not None:
                    # iter41.1: decode-слой активен — кандидаты пойдут
                    # phr-путём; группы iter31 в этом режиме не применяются.
                    runner.set_phr_spec(phr_spec_live)
                else:
                    # iter31: проектные функциональные группы (валидация —
                    # движком)
                    runner.set_mixture_sampling_groups(
                        parse_sampling_groups(groups_txt))
                # iter41.2: паспорт кампании — ДО первого замера (валидация
                # имён пар — штатным set_preflight_pairs, A0.6).
                if str(label_txt).strip():
                    runner.set_campaign_label(str(label_txt).strip())
                runner.set_preflight_pairs(parse_preflight_pairs(pairs_txt))
                # P2.3: паспорт — лоты/anchor'ы/весы. Синтаксис ловят чистые
                # парсеры (номер строки), имена валидируют ШТАТНЫЕ сеттеры.
                runner.set_material_lots(parse_material_lots(lots_txt))
                runner.set_anchor_recipes(parse_anchor_recipes(anchors_txt))
                # iter83: человек ввёл ВЕС ЗАМЕСА (кг), ядру нужен масштаб
                # «г на 1 phr» — считаем его сами по спеке. Без активной спеки
                # Σphr неизвестна, и перевод невозможен: это явный отказ, а не
                # молчаливый пропуск половины паспорта (A0.6).
                batch_kg = float(pass_batch)
                step_g = float(pass_step)
                if batch_kg > 0 and phr_spec_live is None:
                    raise ValueError(
                        "Вес замеса задан, но phr-спеки нет: перевести "
                        "массовые доли в граммы нечем (нужна геометрия "
                        "рецепта). Либо включите режим «phr-спека (JSON)», "
                        "либо обнулите оба поля весов.")
                runner.set_weighing_resolution(
                    step_g,
                    0.0 if batch_kg <= 0
                    else batch_grams_per_phr(phr_spec_live, batch_kg))
                # iter97: единица массы отвеса — ШТАТНЫМ сеттером (валидация
                # обозначения там же, A0.6): проект собирается с ОДНОЙ
                # единицей показа для всех таблиц и листов Excel.
                runner.set_batch_mass_unit(batch_unit)
                # iter52/P2.1-UI: дискретные уровни — ПОСЛЕ сборки схемы
                # (валидация имён/границ — штатным set_process_levels, A0.6).
                levels_now = parse_process_levels(levels_txt)
                runner.set_process_levels(levels_now)
                # P3.3: связки — ПОСЛЕ уровней (сеттеры проверяют конфликт
                # осей «уровни × связка» в обе стороны, A0.6).
                links_now = parse_process_links(links_txt)
                runner.set_process_links(links_now)
                # P3.1: ковариаты базы — валидация имён (дубли, коллизии с
                # откликами/осями) ШТАТНЫМ set_covariate_names (A0.6).
                runner.set_covariate_names(parse_covariate_names(cov_txt))
                # iter75: экономика проекта — ШТАТНЫМ сеттером (валидация ρ
                # против откликов и полноты цен). Выключено ⇒ явное enabled=False,
                # а не молчаливый пропуск: ветки станут техническими осознанно.
                if econ_on:
                    runner.set_project_economics(
                        enabled=True, rho_property=econ_rho,
                        prices=parse_component_prices(econ_prices_txt, mix),
                        rho_unit=econ_rho_unit, currency_unit=econ_cur,
                        mass_unit=econ_mass,
                        rho_default_role=rho_role_from_label(econ_role_label))
                else:
                    runner.set_project_economics(enabled=False)
                st.session_state["campaign_ctrl"] = cv.CampaignController(runner)

                for k in ("setup_seed_X", "setup_seed_Y",
                          "setup_seed_df", "setup_seed_df_sig",
                          "setup_seed_proc_bounds"):
                    st.session_state.pop(k, None)
                st.success(
                    f"Проект собран: смесь {mix} × процесс {proc}, отклики {resp}."
                    + (f" phr-спека активна (hash "
                       f"{phr_spec_live.spec_hash()[:12]}…)."
                       if phr_spec_live is not None else "")
                    + (f" {levels_caption(runner.process_levels)}"
                       if levels_now else "")
                    + (f" {links_caption(runner.process_links)}"
                       if links_now else "")
                    # iter75: экономика видна в подтверждении — пользователь
                    # должен убедиться, что ρ попала в отклики и роль та.
                    + (f" Экономика: ρ = «{runner.rho_property}» "
                       f"({rho_role_to_label(runner.rho_default_role)}), "
                       f"цены в {runner.currency_unit}/{runner.mass_unit}."
                       if runner.economics_enabled and runner.rho_property
                       else " Экономика проекта выключена (ветки будут "
                            "техническими).")
                    + " База пуста — предложите и измерьте стартовый план "
                      "опытов ниже.")
                # iter83: ДОСТИЖИМОСТЬ ОТВЕСА — проверяем СРАЗУ при сборке, а
                # не когда план уже предложен: если самый малый компонент
                # весами не берётся, это меняет решение о премиксе и, возможно,
                # о самом весе замеса. Показываем и таблицу, и подпись с
                # именами; сборку НЕ отменяем — она уже состоялась (A0.6).
                if phr_spec_live is not None and batch_kg > 0 and step_g > 0:
                    wdf = batch_weighing_report(phr_spec_live, batch_kg,
                                                step_g)
                    problems = batch_weighing_problems(wdf)
                    txt = batch_weighing_caption(phr_spec_live, batch_kg,
                                                 step_g)
                    (st.warning if problems else st.info)(txt)
                    with st.expander(
                            "⚖️ Достижимость навески по компонентам "
                            "(вес замеса × цена деления весов)",
                            expanded=bool(problems)):
                        st.dataframe(wdf, width="stretch", hide_index=True)

            except (ValueError, KeyError) as exc:
                st.error(str(exc))


def _render_project_gate_block(ctrl: "cv.CampaignController") -> bool:
    """iter104 (UI 2.4): ПРОЕКТНЫЙ гейт измеримости для добора области.

    Форма «гейт-отклик + порог + направление → объявить / снять» поверх
    :meth:`CampaignController.set_project_gate`; подпись состояния —
    :func:`project_gate_caption`. Возвращает, применять ли множитель
    измеримости к ближайшему добору (гейт объявлен и галочка не снята).
    Всё мутирующее — по кнопке (A0.6). Ключи ``setup_gate_*`` —
    присваиваемые виджеты (входят в черновик проекта штатно).
    """
    runner = ctrl.runner
    props = list(runner.property_names)
    gate = runner.project_gate()
    with st.expander("🚧 Гейт измеримости проекта — добор области учитывает "
                     "P(образец получен | x)", expanded=gate is None):
        st.caption(
            "Гейт — отклик «образец получен» (оценка поверхности, экструдат "
            "вышел) и порог: ниже него зависимые отклики не снимаются "
            "(«н/и» в базе). Добор области (кнопка «Предложить план» при "
            "непустой базе) взвешивает кандидатов на P(измеримо|x) из модели "
            "гейта — иначе после сужения области к кромке точки уходят в "
            "неизмеримую зону (REBUILD_SPEC §16.2.1.4). Объявленный гейт "
            "учится на ВСЕЙ истории проекта, включая точки вне текущей "
            "области (§16.2.1.5), и служит гейтом по умолчанию для новых "
            "веток.")
        cap = project_gate_caption(runner)
        if cap:
            (st.info if gate else st.warning)(cap)
        gc = st.columns([2, 1, 2, 1])
        default_resp = (gate["response"] if gate and gate["response"] in props
                        else props[0])
        g_resp = gc[0].selectbox(
            "Гейт-отклик", props, index=props.index(default_resp),
            key="setup_gate_resp",
            help="Отклик, измеримый ВСЕГДА, по которому видно, получился ли "
                 "образец.")
        g_thr = gc[1].number_input(
            "Порог", value=float(gate["threshold"] if gate and
                                 gate["response"] == g_resp
                                 else gate_default_threshold(runner, g_resp)),
            step=0.1, format="%.4g", key="setup_gate_thr",
            help="Дефолт — медиана измеренных значений отклика (подсказка, не "
                 "решение).")
        dir_labels = list(GATE_DIRECTION_LABELS.values())
        dir_default = (GATE_DIRECTION_LABELS[gate["direction"]]
                       if gate else dir_labels[0])
        g_dir = gc[2].selectbox("Измеримо, когда отклик", dir_labels,
                                index=dir_labels.index(dir_default),
                                key="setup_gate_dir")
        if gc[3].button("Объявить гейт", key="setup_gate_set"):
            try:
                out = ctrl.set_project_gate(str(g_resp), float(g_thr),
                                            gate_direction_code(g_dir))
                cov = out.get("coverage") or {}
                msg = (f"Гейт проекта: «{g_resp}» "
                       f"{'≥' if out['gate']['direction'] == 'ge' else '≤'} "
                       f"{g_thr:g}.")
                if out["scope_before"] != out["scope_after"]:
                    msg += (f" Модель «{g_resp}» переведена на область "
                            f"обучения «вся история» "
                            f"({cov.get('n_train', 0)} из "
                            f"{cov.get('n_base', 0)} опытов).")
                if not out["surrogate_fitted"]:
                    msg += (" Гейт ещё не измерен — множитель заработает "
                            "после первых замеров.")
                _flash(msg)
                st.rerun()
            except (ValueError, KeyError, RuntimeError) as exc:
                st.error(str(exc))
        if gate is not None:
            rc = st.columns([1, 3])
            if rc[0].button("Снять гейт", key="setup_gate_clear"):
                ctrl.set_project_gate(None)
                _flash("Гейт проекта снят: добор области пойдёт без "
                       "множителя измеримости. Область обучения модели "
                       "гейта не менялась (отдельное решение).")
                st.rerun()
            use = rc[1].checkbox(
                "Учитывать гейт при ближайшем доборе (P(измеримо|x) × maximin)",
                value=True, key="setup_gate_use",
                help="Снятие галочки — добор голым maximin, как без гейта; "
                     "сам гейт остаётся объявленным.")
            return bool(use)
    return False


def render_seed_entry(ctrl: "cv.CampaignController", *,
                      augment: bool = False) -> None:
    """§17.4: ручной СТАРТОВЫЙ цикл «предложить seed → внести Y → зафиксировать».

    Пока стартовый дизайн не измерен (база пуста), это единственная активная
    секция вкладки: ``propose_seed`` (read-only) → таблица ввода Y (по всем P) →
    ``commit_seed`` (доливает в общую базу origin=seed, обучает суррогаты).
    «Заполнить тестовыми» берёт Y из демо-оракула (``_measure``) — ЯВНОЕ действие
    (A0.6). Составные координаты заблокированы; правятся только столбцы «(lab)».

    ``augment=True`` (iter104, UI 2.4) — тот же цикл на НЕПУСТОЙ базе: ДОБОР
    точек текущей области без ветки (``propose_seed`` → ``propose_augment``,
    maximin от существующих точек, iter37) — после сужения области к кромке
    или раскрытия компонента. Здесь же объявляется проектный гейт
    измеримости, и добор взвешивает кандидатов на ``P(измеримо|x)``
    (§16.2.1.4/5). Точки уходят в базу тем же ``commit_seed`` (источник
    «стартовый план», партия — следующая за существующими).
    """
    runner = ctrl.runner
    props = list(runner.property_names)
    coord_names = setup_coord_names(runner)
    if augment:
        st.markdown("### ➕ Добор точек области без ветки — ручной ввод "
                    "откликов (§16.2.1.4)")
        st.caption(
            f"Отклики проекта: {', '.join(props)}. План ПРИСТЁГИВАЕТСЯ к "
            f"{len(runner.points)} точкам базы (заполняет дыры текущей "
            "области, а не дублирует её); при объявленном гейте измеримости "
            "кандидаты взвешиваются на P(образец получен | x). Внесите "
            "измеренные значения и зафиксируйте — точки попадут в ОБЩУЮ базу "
            "(И-1), модели переобучатся.")
    else:
        # iter65: пока база пуста, это ЕДИНСТВЕННАЯ активная секция — значит,
        # пользователь именно здесь, и док ассистента должен спрашивать про seed.
        publish_ui_focus("seed")
        st.markdown("### 🌱 Стартовый план опытов — ручной ввод откликов (§17.4)")
        st.caption(
            f"Отклики проекта: {', '.join(props)}. Предложите N точек по области "
            "«состав × процесс», внесите измеренные значения по каждому свойству и "
            "зафиксируйте — точки попадут в ОБЩУЮ базу (источник «стартовый план»), "
            "модели свойств обучатся (И-1).")
    # Замечание 4: рекомендуемый N скрининга считаем от q компонентов и d
    # процесс-параметров — предлагаем сразу как значение по умолчанию.
    q = len(runner.current_schema.mixture_names)
    d = len(runner.current_schema.process_names)
    rec_n = recommended_seed_size(q, d)
    sc = st.columns([1, 1, 1, 1])
    seed_n = sc[0].number_input(
        "Точек в доборе" if augment else "Точек в стартовом плане",
        min_value=2, max_value=200,
        value=(6 if augment else int(rec_n)), step=1, key="setup_seed_n",
        help=("Сколько точек долить в текущую область (maximin от существующих "
              "точек — новые заполняют дыры относительно базы)." if augment else
              f"Рекомендация для скрининга: N = q·(1+d) + ⌈q·(1+d)/2⌉ = {rec_n} "
              f"(q={q} компонентов, d={d} процесс-параметров) — число членов "
              "кросс-модели «смесь-линейно × процесс-линейно» плюс ~50% запаса на "
              "остаточную дисперсию. Значение можно изменить вручную."))

    seed_design = sc[1].number_input(
        "зерно ГСЧ (воспроизводимость)", value=1, step=1,
        key="setup_seed_design",
        help="Зерно генератора случайных чисел для построения стартового "
             "плана. Одно и то же значение → тот же набор точек "
             "(воспроизводимо); другое значение → другой случайный вариант. "
             "На число точек в плане не влияет.")

    # P0-багфикс «+/− срабатывает со второго клика»: НЕ передаём value= вместе
    # с key — меняющийся default конфликтует со state виджета, и Streamlit
    # проглатывает первое нажатие. Ключ инициализируется ОДИН раз из раннера
    # (до создания виджета), дальше состоянием владеет сам ключ.
    if "setup_seed_blocks" not in st.session_state:
        st.session_state["setup_seed_blocks"] = int(
            getattr(runner, "n_blocks_start", 1))
    nb_blocks = sc[2].number_input(
        "Партий (блоков)", min_value=1, max_value=20, step=1,
        key="setup_seed_blocks",
        help="Разбиение стартового плана на партии: если опыты нельзя "
             "поставить одной партией / за один день, план оптимально делится "
             "на блоки (обмен точками по блочному D-критерию) — влияние партии "
             "учитывается моделью и не искажает оценки состава. 1 — без "
             "разбиения. Новые точки веток автоматически попадают в НОВУЮ "
             "партию.")
    runner.n_blocks_start = max(1, int(nb_blocks))

    # iter104 (UI 2.4): ДОБОР без ветки учитывает измеримость через ПРОЕКТНЫЙ
    # гейт. На пустой базе множитель не применяется (нечем), поэтому блок —
    # только при непустой базе (добор области, staged-кампания).
    use_gate = _render_project_gate_block(ctrl) if runner.points else False

    if sc[3].button("📐 Предложить добор" if augment
                    else "📐 Предложить стартовый план",
                    key="setup_propose_seed"):
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", UserWarning)
                X = np.asarray(ctrl.propose_seed(
                    int(seed_n), seed=int(seed_design),
                    feasibility=(None if use_gate else False)), float)
            for w in caught:
                if issubclass(w.category, UserWarning):
                    st.warning(str(w.message))
        except (ValueError, KeyError, RuntimeError) as exc:
            st.error(str(exc))
            return
        st.session_state["setup_seed_X"] = X
        # iter102: границы process-осей, под которые сгенерирован код плана
        # (для перекодировки при движении границ до фиксации и для сейва).
        st.session_state["setup_seed_proc_bounds"] = process_bounds_of(runner)
        st.session_state.pop("setup_seed_Y", None)
        # Новый дизайн — сброс состояния редактора Y (иначе data_editor наложит
        # СТАРЫЕ правки ячеек на новые строки); кнопка выше редактора, поэтому
        # виджет ещё не создан в этом прогоне и ключ можно чистить.
        st.session_state.pop("setup_seed_editor", None)
        st.session_state.pop("setup_seed_df", None)
        st.session_state.pop("setup_seed_df_sig", None)

    # Названия блоков (опц.): фактор блокировки + имя каждой партии — чтобы был
    # понятен ПРИНЦИП блокировки (оператор / партия сырья / рабочая смена).
    # Метаданные показа/Excel; на оптимальное разбиение не влияют; персистятся
    # в campaign.json (block_factor / block_names).
    nb_now = int(getattr(runner, "n_blocks_start", 1))
    if nb_now > 1:
        with st.expander("🧱 Названия партий (блоков) — что их различает (опц.)"):
            st.caption(
                "Блок — группа опытов, поставленных в одинаковых условиях "
                "(одна партия сырья / один оператор / одна смена). Назовите "
                "фактор и сами партии — имена попадут в таблицы и Excel "
                "(столбец «Партия»); на расчёт блокировки они не влияют.")
            bf = st.text_input(
                "Что различает партии (фактор блокировки)",
                value=str(getattr(runner, "block_factor", "") or ""),
                key="setup_block_factor",
                placeholder="например: оператор / партия сырья / рабочая смена")
            runner.block_factor = bf.strip()
            names_now = dict(getattr(runner, "block_names", {}) or {})
            ncols = st.columns(min(nb_now, 4))
            new_names: Dict[int, str] = {}
            for b in range(1, nb_now + 1):
                nm = ncols[(b - 1) % len(ncols)].text_input(
                    f"Имя блока {b}", value=str(names_now.get(b, "")),
                    key=f"setup_block_name_{b}",
                    placeholder=f"например: смена {b}")
                if nm.strip():
                    new_names[b] = nm.strip()
            runner.block_names = new_names

    Xs = st.session_state.get("setup_seed_X")
    if Xs is None:
        return
    Xs = np.atleast_2d(np.asarray(Xs, float))

    # iter42.2/42.4: слой НАВЕСКИ — только при активной phr-спеке, имена которой
    # совпадают с mixture-компонентами текущей фазы (иначе доли не той спеки).
    spec_w: Optional[PhrSpec] = getattr(runner, "phr_spec", None)
    if spec_w is not None and (list(spec_w.component_names)
                               != list(runner.current_schema.mixture_names)):
        spec_w = None
    delta_phr: Optional[float] = None
    gpp_val: Optional[float] = None
    if spec_w is not None:
        with st.expander("⚖️ Навеска (phr → граммы): шаг весов, премикс, "
                         "фактические доли", expanded=True):
            st.caption(
                "Пересчёт навески (CAMPAIGN_SPEC_PVC §5): доли плана "
                "переводятся в phr по опорному компоненту спеки, округляются "
                "до шага весов и фиксируются как ФАКТИЧЕСКИЕ — модель должна "
                "учиться на том, что реально взвесили, а не на расчётном "
                "плане. Задайте параметры лаборатории:")
            wc = st.columns(2)
            # P2.3: дефолты слоя навески — из ПАСПОРТА кампании (если задан):
            # разрешение весов записывается при сетапе и переживает load, а
            # прежние 0.1/5.0 остаются фолбэком для кампаний без паспорта.
            step_g = wc[0].number_input(
                "Цена деления весов, г", min_value=0.0,
                value=float(getattr(runner, "weighing_step_g", 0.0) or 0.1),
                step=0.01, format="%.4f", key="setup_weigh_step",
                help="Дискретность лабораторных весов. 0 — слой навески "
                     "выключен (план фиксируется как nominal). Дефолт — из "
                     "паспорта кампании (P2.3), если он задан.")
            # iter84 (хвост iter83 «а»): поле спрашивает ВЕС ЗАМЕСА, а не
            # «г на 1 phr». Величину «г на 1 phr» в цехе не знают — чтобы её
            # назвать, технолог должен сначала перебрать рецепты и выбрать тот,
            # где ввод компонента максимален (формулировка сессии 12.08.2026:
            # «реально так никто не делает»). Здесь замес относится к КОНКРЕТНОЙ
            # загрузке смесителя и переопределяет паспортный дефолт — поэтому
            # поле осталось, но говорит на языке цеха.
            #
            # Ключ `setup_weigh_gpp` СОХРАНЁН: он присваивается при загрузке
            # проекта (`campaign_state`, не входит в SETUP_UNSETTABLE_KEYS), и
            # переименование потеряло бы значение в сохранённых проектах.
            # Семантика ЗНАЧЕНИЯ сменилась — в нём кг, как и в паспортном поле.
            batch_default = batch_kg_from_grams_per_phr(
                spec_w, getattr(runner, "grams_per_phr", 0.0))
            batch_kg_in = wc[1].number_input(
                "Вес одного замеса рецепта, кг", min_value=0.0,
                value=float(batch_default or 25.0),
                step=0.5, format="%.4f", key="setup_weigh_gpp",
                help="Сколько килограммов весит один замес этой загрузки. "
                     "Масштаб «г на 1 phr» программа считает сама по спеке "
                     "(по верху Σphr — осторожная оценка), из него получается "
                     "δ_phr = цена деления / (г на 1 phr). Дефолт — из паспорта "
                     "кампании (P2.3), если он задан.")
            # Перевод «вес замеса → г/phr» делает тот же хелпер, что и паспорт
            # (iter83): два разных пути к одному числу разошлись бы, и δ в
            # seed-цикле отличалась бы от δ при сборке проекта.
            gpp: float = 0.0
            if float(batch_kg_in) > 0:
                try:
                    gpp = batch_grams_per_phr(spec_w, float(batch_kg_in))
                except ValueError as exc:
                    st.error(str(exc))
                    gpp = 0.0
                else:
                    s_lo, s_hi = batch_sigma_phr(spec_w)
                    st.caption(
                        f"Σphr спеки {s_lo:.4g}…{s_hi:.4g} ⇒ масштаб "
                        f"{gpp:.4g} г на 1 phr (по верху Σphr — осторожная "
                        f"оценка разрешения).")
            if float(step_g) > 0 and float(gpp) > 0:
                try:
                    delta_phr = weighing_delta_phr(step_g, gpp)
                    gpp_val = float(gpp)
                except ValueError as exc:
                    st.error(str(exc))
                    delta_phr = None
            else:
                st.caption("Пересчёт в граммы выключен (цена деления весов или "
                           "вес замеса = 0): план фиксируется как расчётный "
                           "(nominal).")
            if delta_phr is not None:
                Xs_snap = snap_design_to_grid(spec_w, Xs, delta_phr)
                moved = float(np.abs(Xs_snap - Xs).max()) if len(Xs) else 0.0
                if moved > 0:
                    st.session_state["setup_seed_X"] = Xs_snap
                    Xs = Xs_snap
                st.caption(
                    weighing_caption(spec_w, delta_phr)
                    + (f" План ПРИВЕДЁН к шагу весов (макс. сдвиг доли "
                       f"{moved:.2e}) — фиксируется фактическая навеска."
                       if moved > 0 else
                       " План уже кратен шагу весов — фиксируется фактическая "
                       "навеска."))
                nums_w = list(experiment_index(len(runner.points), len(Xs)))
                sel_w = st.selectbox("Карта навески для опыта №", nums_w,
                                     key="setup_weigh_row")
                i_sel = nums_w.index(sel_w)
                wdf_one = recipe_weighing_dataframe(
                    spec_w, Xs[i_sel, :spec_w.q], delta_phr,
                    grams_per_phr=gpp_val)
                st.dataframe(wdf_one, width="stretch",
                             hide_index=True)
                bad = [v for v in wdf_one["нарушение"] if str(v).strip()]
                if bad:
                    st.warning(
                        "Навеска этого опыта выходит за геометрию спеки "
                        f"({len(bad)} узл.) — см. колонку «нарушение». "
                        "Фиксация НЕ блокируется (A0.6): решение за вами "
                        "(премикс, другая загрузка, пересчёт плана).")

        # iter50/P1.3: «эффективные границы точки» — ОТДЕЛЬНЫЙ блок, доступный
        # и БЕЗ δ (навеска — про весы, границы — про геометрию: cap, окно
        # тотала, партнёры зависят от самой точки, §4 спеки).
        with st.expander("🔎 Эффективные границы точки (контракт ядра, "
                         "iter49/B7)"):
            st.caption(
                "«Почему план не даёт такую точку» — ответ ядра ПО ЭТОЙ точке: "
                "какие границы действуют на каждый узел и КАКОЕ ограничение их "
                "задало (заявленный интервал / потолок cap / окно тотала / "
                "техлимит phr / партнёры по группе). Только просмотр, ничего "
                "не блокирует (A0.6).")
            nums_b = list(experiment_index(len(runner.points), len(Xs)))
            sel_b = st.selectbox("Границы для опыта №", nums_b,
                                 key="setup_bounds_row")
            try:
                bdf_pt = point_bounds_dataframe(
                    spec_w, Xs[nums_b.index(sel_b), :spec_w.q],
                    delta_phr=delta_phr)
                st.dataframe(bdf_pt, width="stretch",
                             hide_index=True)
                st.caption(point_bounds_caption(bdf_pt))
            except ValueError as exc:
                st.error(f"Границы точки не рассчитаны: {exc}")

    if st.button("🧪 Заполнить тестовыми значениями (симулятор)",
                 key="setup_fill_demo",
                 help="Подставляет отклики из тестового симулятора вместо "
                      "лаборатории — для проверки хода работы, не для реальных "
                      "данных."):

        st.session_state["setup_seed_Y"] = np.vstack(
            [runner._measure(np.asarray(x, float)) for x in Xs])
        st.session_state.pop("setup_seed_editor", None)
        st.session_state.pop("setup_seed_df", None)
        st.session_state.pop("setup_seed_df_sig", None)

    # iter105: импорт откликов из Excel (.xlsx) — лист «Отклики» (или плоский).
    # Чистая логика в excel_import.py; здесь только загрузка, предпросмотр
    # маппинга и явная кнопка «Применить в таблицу» (A0.6 — ничего не фиксирует
    # автоматически: значения ложатся в редактор, фиксирует кнопка ниже).
    with st.expander("📥 Загрузить отклики из Excel (.xlsx)"):
        st.caption(
            "Загрузите заполненный файл лаборатории (лист «Отклики» или "
            "плоский лист со столбцом «№ опыта»). Строки автоматически "
            "выровняются по номерам опытов текущего плана; простые формулы "
            "вида «=a/b» вычисляются безопасно.")
        up_xlsx = st.file_uploader(
            "Файл откликов (.xlsx)", type=["xlsx"], key="setup_seed_xlsx")
        if up_xlsx is not None:
            from . import excel_import as exi
            xlsx_bytes = up_xlsx.getvalue()
            try:
                sheets = exi.list_excel_sheets(xlsx_bytes)
                def_idx = (sheets.index(exi.DEFAULT_RESPONSE_SHEET)
                           if exi.DEFAULT_RESPONSE_SHEET in sheets else 0)
                sh_pick = st.selectbox(
                    "Лист книги", sheets, index=def_idx,
                    key="setup_seed_xlsx_sheet")
                def_reason = st.text_input(
                    "Причина по умолчанию для пустых ячеек / маркеров «n»",
                    value=exi.DEFAULT_MISSING_REASON,
                    key="setup_seed_xlsx_reason")
                exp_nums = list(experiment_index(len(runner.points), len(Xs)))
                cov_names_imp = list(getattr(runner, "covariate_names", []) or [])
                imp_res = exi.import_responses_from_excel(
                    xlsx_bytes, props,
                    expected_exp_numbers=exp_nums,
                    covariate_names=cov_names_imp,
                    sheet_name=sh_pick,
                    default_policy=exi.ColumnPolicy(
                        missing_reason=def_reason.strip()
                        or exi.DEFAULT_MISSING_REASON),
                )
                st.dataframe(
                    pd.DataFrame(exi.import_preview_rows(imp_res)),
                    width="stretch", hide_index=True)
                if imp_res.unmatched_headers:
                    st.info(
                        "Колонки Excel вне схемы проекта (пропущены): "
                        + ", ".join(imp_res.unmatched_headers))
                if imp_res.missing_in_excel:
                    st.info(
                        "Отклики проекта без столбца в Excel (будут MISSING): "
                        + ", ".join(imp_res.missing_in_excel))
                for w_txt in imp_res.warnings:
                    st.warning(w_txt)
                if st.button("📥 Применить импорт в таблицу откликов",
                             key="setup_seed_xlsx_apply"):
                    st.session_state["setup_seed_Y"] = imp_res.Y
                    st.session_state["setup_seed_import_reasons"] = [
                        exi.format_missing_reasons_cell(r)
                        for r in imp_res.missing_reasons
                    ]
                    st.session_state["setup_seed_import_covs"] = imp_res.covariates
                    st.session_state.pop("setup_seed_editor", None)
                    st.session_state.pop("setup_seed_df", None)
                    st.session_state.pop("setup_seed_df_sig", None)
                    st.rerun()
            except (ValueError, KeyError, OSError) as exc:
                st.error(f"Ошибка чтения Excel: {exc}")

    # Замечание 7: размер ПРОБЫ (партии) — добавляет столбцы расхода сырья
    # {компонент} (кг) = доля·batch, чтобы понимать, сколько взвесить на опыт.
    mix_names = list(runner.current_schema.mixture_names)
    # iter97: поле «Размер пробы» — в ЕДИНИЦЕ ОТВЕСА проекта. Внутри всё
    # считается в килограммах (batch_kg), поэтому введённое значение сразу
    # переводится: иначе «10» в граммах уехало бы в расчёт как 10 кг.
    seed_mass_unit = mass_unit_of(runner)
    batch = st.number_input(
        f"Размер пробы, {seed_mass_unit}/опыт (для расхода сырья и Excel)",
        min_value=0.0, value=0.0, step=0.1, key="setup_seed_batch",
        help="0 — только состав в долях; >0 — добавит столбцы расхода сырья "
             f"({seed_mass_unit}) = доля компонента × размер пробы "
             "(замечание 7); в Excel расход уходит ОТДЕЛЬНЫМ листом «Расход "
             "сырья» с итогами по компонентам на весь план, лист «План по "
             "партиям» показывает состав уже НАВЕСКОЙ (iter97), а лист "
             "«Навеска» считает граммы от ЭТОГО размера пробы (единый масштаб "
             "массы, решение 13.08.2026). Единица — «Единица массы отвеса» из "
             "настроек проекта. На сам дизайн (координаты) не влияет — только "
             "показ и выгрузка.")
    batch_kg = mass_to_kg(float(batch), seed_mass_unit) if batch > 0 else None
    mass_cols = ([mass_column_label(c, seed_mass_unit) for c in mix_names]
                 if batch_kg is not None else [])

    Ys = st.session_state.get("setup_seed_Y")
    lab_cols = [f"{p} (lab)" for p in props]
    # Единый источник таблицы (показ = редактор = Excel): чистый хелпер строит
    # «№ опыта» + заблокированные координаты (+ расход сырья) + столбцы «(lab)».
    #
    # БАГФИКС (пропадающие значения): вход data_editor обязан быть СТАБИЛЬНЫМ
    # между прогонами. Раньше df пересобирался КАЖДЫЙ rerun с уже внесённым
    # черновиком Y — для Streamlit изменившиеся данные = НОВЫЙ виджет, и свежая
    # (ещё не запечённая в df) правка сбрасывалась: первая введённая ячейка в
    # каждой следующей колонке «исчезала», повторный ввод принимался. Теперь df
    # кэшируется по сигнатуре (дизайн Xs + размер пробы) и пересобирается только
    # при её смене / явном заполнении (демо-кнопка, новый дизайн, загрузка
    # проекта) — черновик Y вливается в кэш в этот момент, правки не теряются.
    sig = (Xs.tobytes(), Xs.shape, batch_kg,
           int(getattr(runner, "n_blocks_start", 1)),
           tuple(sorted((getattr(runner, "block_names", {}) or {}).items())),
           # P3.1: смена объявленных ковариат меняет состав столбцов таблицы
           tuple(getattr(runner, "covariate_names", []) or []))
    if (st.session_state.get("setup_seed_df_sig") != sig
            or "setup_seed_df" not in st.session_state):
        df_new = seed_design_dataframe(runner, Xs, Ys, batch_kg=batch_kg)
        # iter105: если Y пришли из импорта Excel — влить причины пропусков и
        # ковариаты в свежесобранный DataFrame редактора.
        imp_reasons = st.session_state.pop("setup_seed_import_reasons", None)
        if imp_reasons and len(imp_reasons) == len(df_new) \
                and MISSING_REASON_COL in df_new.columns:
            df_new[MISSING_REASON_COL] = list(imp_reasons)
        imp_covs = st.session_state.pop("setup_seed_import_covs", None)
        if imp_covs and len(imp_covs) == len(df_new):
            for cn in (getattr(runner, "covariate_names", []) or []):
                col_c = f"{cn} (ковариата)"
                if col_c in df_new.columns:
                    df_new[col_c] = [
                        (float(row[cn]) if row and cn in row else np.nan)
                        for row in imp_covs
                    ]
        st.session_state["setup_seed_df"] = df_new
        st.session_state["setup_seed_df_sig"] = sig
        # Пересборка входа → чистим состояние виджета (мы выше редактора по
        # коду, он ещё не создан в этом прогоне — ключ чистить безопасно).
        st.session_state.pop("setup_seed_editor", None)
    df = st.session_state["setup_seed_df"]
    cov_names_ui = list(getattr(runner, "covariate_names", []) or [])
    st.caption("Координаты точек заблокированы; заполняются только столбцы "
               "«свойство (lab)» — вручную или кнопкой «Заполнить тестовыми "
               "значениями»"
               + (" и «… (ковариата)» — условия прогона, пустые ячейки "
                  "допустимы (P3.1)" if cov_names_ui else "")
               + ". Если измерение НЕ ПРОВОДИЛОСЬ (образец не получен, "
               f"поверхность негодная) — оставьте ячейку пустой и впишите "
               f"причину в «{MISSING_REASON_COL}»: «Opacity: образец не "
               f"получен (SurfaceQuality=1); Gloss60: то же» или одну общую "
               f"причину для всех пустых. Пустая ячейка без причины не "
               f"фиксируется:")
    blk_cols = [c for c in ("Блок", "Партия") if c in df.columns]
    edited = st.data_editor(df, width="stretch", height=320,
                            hide_index=True,
                            disabled=["№ опыта", *blk_cols,
                                      *coord_names[:Xs.shape[1]],
                                      *mass_cols],
                            key="setup_seed_editor")
    # Iteration 28+: blocking должен быть ВИДЕН всегда — и когда включён
    # (размеры партий + цена блокировки), и когда выключен (как включить).
    st.caption(seed_blocking_caption(runner, Xs))
    # iter52/P2.1-UI: пометка дискретных осей у ПЛАНА — иначе колонка
    # «rotor_rpm» читается как непрерывная, а лаборатория ставит уровень.
    _lv_txt = seed_levels_caption(runner, Xs)
    if _lv_txt:
        st.caption(_lv_txt)
    # P3.3: реализуемость связок осей — та же логика, что у уровней.
    _lk_txt = seed_links_caption(runner, Xs)
    if _lk_txt:
        st.caption(_lk_txt)

    # iter32: preflight-диагностика предложенного плана (read-only, A0.6 —
    # НЕ блокирует commit). Кэш по сигнатуре дизайна: reference-пул и SVD
    # пересчитываются только при смене предложенных точек.
    pf_sig = (Xs.tobytes(), Xs.shape)
    if st.session_state.get("setup_seed_pf_sig") != pf_sig:
        try:
            st.session_state["setup_seed_pf"] = runner.preflight(Xs)
        except Exception as exc:  # noqa: BLE001 — диагностика не ломает seed-цикл
            st.session_state["setup_seed_pf"] = None
            st.session_state["setup_seed_pf_err"] = str(exc)
        st.session_state["setup_seed_pf_sig"] = pf_sig
    pf = st.session_state.get("setup_seed_pf")
    if pf is not None:
        st.caption(seed_preflight_caption(pf))
        with st.expander("🔎 Проверка плана до опытов: подробности"):
            st.caption(
                "Проверки ОТНОСИТЕЛЬНЫЕ: план сравнивается с равномерным "
                "эталонным набором точек ЭТОЙ ЖЕ области (классические "
                "абсолютные пороги cond<30 / VIF<5 в долях Шеффе неприменимы). "
                "Непройденная проверка — сигнал пересмотреть план ДО "
                "измерений; фиксация плана не блокируется.")
            st.dataframe(preflight_details_dataframe(pf),
                         width="stretch", hide_index=True)
    elif st.session_state.get("setup_seed_pf_err"):
        st.caption("🔎 Проверка плана недоступна: "
                   + str(st.session_state["setup_seed_pf_err"]))
    # C2: черновик Y из редактора живёт в session_state (setup_seed_Y), чтобы
    # частично внесённые отклики можно было сохранить в проект ДО фиксации
    # (commit_seed) и восстановить при загрузке. NaN допустимы (пустые ячейки).
    try:
        st.session_state["setup_seed_Y"] = np.column_stack(
            [np.asarray(edited[c], float) for c in lab_cols])
    except (KeyError, TypeError, ValueError):
        pass
    # Для Excel ниже берём СВЕЖИЙ черновик (включая правки текущего прогона).
    Ys = st.session_state.get("setup_seed_Y", Ys)

    # C3: сохранить ПЛАН стартового эксперимента в Excel (ещё до фиксации) —
    # экспортируем внесённые в редакторе значения (пустые «(lab)» — под ручной
    # ввод в лаборатории), с расходом сырья, если задан размер пробы.
    st.download_button(
        "⬇️ Сохранить план в Excel (.xlsx)",
        data=seed_design_excel_bytes(runner, Xs, Ys, batch_kg=batch_kg,
                                     spec=spec_w, delta_phr=delta_phr,
                                     grams_per_phr=gpp_val),
        file_name="seed_design.xlsx", key="setup_seed_dl",
        mime="application/vnd.openxmlformats-officedocument."
             "spreadsheetml.sheet")

    if st.button("💾 Зафиксировать стартовый план и отклики",
                 key="setup_commit_seed"):

        try:
            Y = np.column_stack([np.asarray(edited[c], float) for c in lab_cols])
            if np.isnan(Y).all():
                raise ValueError(
                    "Ни одного измеренного отклика: заполните столбцы «… (lab)» "
                    "— вручную в таблице или кнопкой «🧪 Заполнить тестовыми "
                    "значениями». План без измерений зафиксировать нельзя.")
            # P3.1: телеметрия прогона из столбцов «(ковариата)» — NaN
            # пропускаются (не снята); валидация имён/чисел — раннером.
            covs_seed = (covariate_rows_from_editor(edited, cov_names_ui)
                         if cov_names_ui else None)
            # iter98: пустые «(lab)» = измерение не проводилось — причина из
            # столбца причин; проверку «у каждой пустой есть причина» делает
            # раннер (отказ текстом, A0.6).
            reasons_seed = missing_reason_rows_from_editor(edited, props)
            out = ctrl.commit_seed(Xs, Y, covariates=covs_seed,
                                   missing_reasons=reasons_seed)

            for k in ("setup_seed_X", "setup_seed_Y",
                      "setup_seed_df", "setup_seed_df_sig",
                      "setup_seed_proc_bounds"):
                st.session_state.pop(k, None)
            # P0: уведомление через _flash — st.success перед st.rerun не
            # доживал до глаз пользователя (rerun стирает вывод прогона).
            n_miss = int(out.get("n_missing", 0))
            _flash(
                f"Стартовый план зафиксирован: +{out['added']} точек (источник "
                f"«стартовый план»), общая база = {out['n_base']}, модели "
                "свойств обучены"
                + (f"; непроведённых измерений: {n_miss} (с причинами, в "
                   f"модели не входят)" if n_miss else "")
                + ". Дальше — создание веток (Ш4, §17.5).")
            # База стала непустой → сразу перерисовать вкладку, чтобы открылось
            # создание веток (§17.5) без второго клика (иначе ранний return в
            # render_campaign держит seed-секцию до следующего взаимодействия).
            st.rerun()
        except (ValueError, KeyError) as exc:
            st.error(str(exc))



# ----------------------------------------------------------------------
# Чистые хелперы черновика целей ветки (без Streamlit — тестируются напрямую)
# ----------------------------------------------------------------------
# ----------------------------------------------------------------------
# iter43 (UI_REVISION_SPEC §43.2): виды целей в UI. Первые три — «сырые»
# DesirabilitySpec (min/max/target), последние два — ПОРОГИ на предсказанное
# СРЕДНЕЕ, собираемые через :func:`hard_threshold_spec` (ramp = ШУМ ИЗМЕРЕНИЯ
# отклика, iter39 замечание 1: узкий ramp = плоский нуль без градиента возврата).
# ----------------------------------------------------------------------
GOAL_KIND_GE = "порог ≥"
GOAL_KIND_LE = "порог ≤"
# P2.2 (UI_REVISION_SPEC): плато-таргет — d=1 на [target_low, target_high],
# рампы к 0 на low/high (двусторонний таргет-ДИАПАЗОН, а не пик в точке).
GOAL_KIND_RANGE = "target-диапазон"
GOAL_KINDS: List[str] = ["max", "min", "target", GOAL_KIND_RANGE,
                         GOAL_KIND_GE, GOAL_KIND_LE]

_THRESHOLD_KINDS = {GOAL_KIND_GE: "ge", GOAL_KIND_LE: "le"}

# Подсказка к «СКО шума измерения» (ширина ramp порога, iter39/§43.2).
_NOISE_SD_HELP = (
    "СКО шума измерения этого отклика (повторяемость метода). Порог реализуется "
    "не «обрывом», а НАКЛОНОМ шириной в один шум: d=1 в допустимой области, d=0 "
    "глубже порога на величину шума. Так у оптимизатора остаётся направление "
    "возврата в допустимую область (нулевая ширина даёт плоский нуль и «слепой» "
    "refine), а veto остаётся практически жёстким — различить «на пороге» и «чуть "
    "ниже» точнее шума измерения всё равно нельзя."
)

# Подсказка к плато-таргету (P2.2 UI_REVISION_SPEC).
_RANGE_HELP = (
    "Плато-таргет: внутри [плато от, плато до] желательность d=1 — все значения "
    "допуска РАВНОХОРОШИ (пример: желатинизация 60–70 %). Вне плато d линейно "
    "спадает к 0 на краях low/high. Точечный target здесь не годится: пик "
    "предпочёл бы середину допуска и тянул бы оптимум от его дешёвого края."
)

# Подсказка к вероятностному ограничению (chance-constraint, §43.2).
_CHANCE_HELP = (
    "Вероятностное ограничение: требуем, чтобы отклик попадал в допуск НЕ в "
    "среднем, а с заданной вероятностью — Pr(y в допуске) ≥ 1−α. Учитывает "
    "неопределённость модели (σ прогноза), поэтому «в среднем проходит, но "
    "разброс велик» уже не считается выполненным. Это НЕ цель: множитель к "
    "итоговому d_overall (роль отклика не меняется)."
)


def build_goal_spec(kind: str, *, low: Optional[float] = None,
                    high: Optional[float] = None,
                    target: Optional[float] = None,
                    weight: float = 1.0,
                    threshold: Optional[float] = None,
                    noise_sd: Optional[float] = None,
                    target_low: Optional[float] = None,
                    target_high: Optional[float] = None) -> DesirabilitySpec:
    """iter43 (§43.2) + P2.2: UI-вид цели → :class:`DesirabilitySpec` (чистый билдер).

    ``max``/``min``/``target`` — прямая сборка спеки по ``low``/``high``
    (+``target``). ``«порог ≥»``/``«порог ≤»`` — :func:`hard_threshold_spec`
    (порог на предсказанное СРЕДНЕЕ, ramp = ``noise_sd``): результат — обычный
    ``DesirabilitySpec``, поэтому он сериализуется и переживает save/load штатно,
    без нового вида в ядре. ``«target-диапазон»`` (P2.2) — плато-таргет
    ``kind='target_range'`` ядра: d=1 на ``[target_low, target_high]``, рампы
    к 0 на ``low``/``high``. Нехватка обязательных полей — явный ``ValueError``
    (A0.6: неполную цель молча не собираем).
    """
    if kind in _THRESHOLD_KINDS:
        if threshold is None:
            raise ValueError(f"Вид «{kind}» требует значение порога.")
        if noise_sd is None or float(noise_sd) <= 0.0:
            raise ValueError(
                f"Вид «{kind}» требует СКО шума измерения > 0 (ширина наклона): "
                f"нулевая ширина даёт плоский нуль без направления возврата.")
        return hard_threshold_spec(float(threshold), float(noise_sd),
                                   _THRESHOLD_KINDS[kind], weight=float(weight))
    if kind == GOAL_KIND_RANGE:
        if low is None or high is None:
            raise ValueError(f"Вид «{kind}» требует low и high (края рамп).")
        if target_low is None or target_high is None:
            raise ValueError(
                f"Вид «{kind}» требует границы плато «плато от»/«плато до» "
                f"(low < плато от < плато до < high).")
        return DesirabilitySpec("target_range", low=float(low),
                                high=float(high),
                                target_low=float(target_low),
                                target_high=float(target_high),
                                weight=float(weight))
    if kind not in ("max", "min", "target"):
        raise ValueError(f"Неизвестный вид цели '{kind}' (есть: {GOAL_KINDS}).")
    if low is None or high is None:
        raise ValueError(f"Вид «{kind}» требует low и high.")
    return DesirabilitySpec(kind, low=float(low), high=float(high),
                            target=(float(target) if kind == "target"
                                    and target is not None else None),
                            weight=float(weight))


def draft_add_goal(draft: Sequence[Dict[str, Any]], *, resp: str, kind: str,
                   low: Optional[float] = None, high: Optional[float] = None,
                   weight: float = 1.0,
                   target: Optional[float] = None,
                   threshold: Optional[float] = None,
                   noise_sd: Optional[float] = None,
                   target_low: Optional[float] = None,
                   target_high: Optional[float] = None) -> List[Dict[str, Any]]:
    """Добавить цель в черновик ветки (§17.5). Возвращает НОВЫЙ список.

    Цель по одному и тому же отклику НЕ дублируется: повторное добавление того же
    ``resp`` ЗАМЕНЯЕТ прежнюю запись (иначе при создании ветки дубли молча
    схлопнулись бы в ``goals[resp]`` — тихая потеря, A0.6). ``target`` хранится
    только для вида ``target``.

    iter43 (§43.2): для порогов (``«порог ≥»``/``«порог ≤»``) хранятся СЫРЫЕ
    входы ``threshold``/``noise_sd``, а не готовая спека — черновик остаётся
    редактируемым и объяснимым; спека собирается на фиксации
    (:func:`draft_goal_specs` → :func:`build_goal_spec`). Валидность вида
    проверяется сразу (сборкой), чтобы ошибка всплыла при добавлении, а не при
    создании ветки.
    """
    entry = {"resp": resp, "kind": kind,
             "low": (float(low) if low is not None else None),
             "high": (float(high) if high is not None else None),
             "weight": float(weight),
             "target": (float(target) if kind == "target" and target is not None
                        else None),
             "threshold": (float(threshold) if kind in _THRESHOLD_KINDS
                           and threshold is not None else None),
             "noise_sd": (float(noise_sd) if kind in _THRESHOLD_KINDS
                          and noise_sd is not None else None),
             "target_low": (float(target_low) if kind == GOAL_KIND_RANGE
                            and target_low is not None else None),
             "target_high": (float(target_high) if kind == GOAL_KIND_RANGE
                             and target_high is not None else None)}
    build_goal_spec(**{k: v for k, v in entry.items() if k != "resp"})  # валидация
    out = [dict(g) for g in draft]
    for i, g in enumerate(out):
        if g["resp"] == resp:
            out[i] = entry
            return out
    out.append(entry)
    return out


def draft_goal_specs(draft: Sequence[Dict[str, Any]]
                     ) -> Dict[str, DesirabilitySpec]:
    """iter43: черновик целей → ``{отклик: DesirabilitySpec}`` для создания ветки.

    Единственная точка сборки спек из черновика (UI больше не собирает их
    инлайном): порог превращается в ``hard_threshold_spec`` здесь.
    """
    out: Dict[str, DesirabilitySpec] = {}
    for g in draft:
        out[g["resp"]] = build_goal_spec(
            g["kind"], low=g.get("low"), high=g.get("high"),
            target=g.get("target"), weight=float(g.get("weight", 1.0)),
            threshold=g.get("threshold"), noise_sd=g.get("noise_sd"),
            target_low=g.get("target_low"), target_high=g.get("target_high"))
    return out


def draft_goal_text(entry: Mapping[str, Any]) -> str:
    """iter43: человекочитаемая строка одной цели черновика (для списка в UI)."""
    kind = entry["kind"]
    if kind in _THRESHOLD_KINDS:
        body = (f"{kind} {entry.get('threshold')} "
                f"(наклон = шум {entry.get('noise_sd')})")
    elif kind == GOAL_KIND_RANGE:
        body = (f"плато [{entry.get('target_low')}, {entry.get('target_high')}] "
                f"(рампы от {entry.get('low')} до {entry.get('high')})")
    elif kind == "target":
        body = (f"target [{entry.get('low')}, {entry.get('high')}], "
                f"пик {entry.get('target')}")
    else:
        body = f"{kind} [{entry.get('low')}, {entry.get('high')}]"
    return (f"**{entry['resp']}** — {body}, "
            f"значимость {entry.get('weight', 1.0)}")


def draft_add_chance(draft: Sequence[Dict[str, Any]], *, resp: str,
                     y_min: Optional[float] = None,
                     y_max: Optional[float] = None,
                     alpha: float = 0.05) -> List[Dict[str, Any]]:
    """iter43 (§43.2): добавить/заменить вероятностное ограничение в черновике.

    ``None`` у границы = «не ограничено» (``∓inf``): штатный односторонний случай
    ``Pr(y ≤ y_max) ≥ 1−α``. Валидность проверяется сразу конструктором
    :class:`ChanceConstraint` (α∈(0,1), y_min<y_max, хотя бы одна граница
    конечна) — ошибка всплывает при добавлении, а не при оптимизации.
    """
    entry = {"resp": resp,
             "y_min": (float(y_min) if y_min is not None else None),
             "y_max": (float(y_max) if y_max is not None else None),
             "alpha": float(alpha)}
    _chance_from_entry(entry)                       # валидация (A0.6)
    out = [dict(c) for c in draft]
    for i, c in enumerate(out):
        if c["resp"] == resp:
            out[i] = entry
            return out
    out.append(entry)
    return out


def draft_remove_chance(draft: Sequence[Dict[str, Any]],
                        index: int) -> List[Dict[str, Any]]:
    """iter43: убрать ограничение по индексу (идемпотентно, как у целей)."""
    out = [dict(c) for c in draft]
    if 0 <= index < len(out):
        del out[index]
    return out


def _chance_from_entry(entry: Mapping[str, Any]) -> ChanceConstraint:
    """Запись черновика → :class:`ChanceConstraint` (``None`` → ``∓inf``)."""
    return ChanceConstraint(
        y_min=(-np.inf if entry.get("y_min") is None else float(entry["y_min"])),
        y_max=(np.inf if entry.get("y_max") is None else float(entry["y_max"])),
        alpha=float(entry.get("alpha", 0.05)))


def draft_chance_constraints(draft: Sequence[Dict[str, Any]]
                             ) -> Dict[str, ChanceConstraint]:
    """iter43: черновик ограничений → ``{отклик: ChanceConstraint}`` для раннера."""
    return {c["resp"]: _chance_from_entry(c) for c in draft}


def chance_editor_dataframe(runner, branch_id: str) -> pd.DataFrame:
    """iter43 (§43.2): вероятностные ограничения ветки → таблица ОТДЕЛЬНЫМ блоком.

    Показывается НЕ вместе с целями: chance-ограничение — множитель к d_overall
    (Pr(y∈допуск) ≥ 1−α), а не нога качества; смешивать его с целями в одной
    таблице значит врать про роль отклика (§5). Пустой набор → пустая таблица.
    """
    rows = []
    for prop, con in (runner.branch_chance(branch_id) or {}).items():
        rows.append({
            "ограничение (отклик)": prop,
            "y_min": ("—" if not np.isfinite(con.y_min)
                      else round(float(con.y_min), 4)),
            "y_max": ("—" if not np.isfinite(con.y_max)
                      else round(float(con.y_max), 4)),
            "α": round(float(con.alpha), 4),
            "требование": f"Pr(y в допуске) ≥ {1.0 - float(con.alpha):.3f}",
        })
    return pd.DataFrame(rows)



def draft_remove_goal(draft: Sequence[Dict[str, Any]],
                      index: int) -> List[Dict[str, Any]]:
    """Убрать цель по индексу из черновика ветки. Возвращает НОВЫЙ список.

    Индекс вне диапазона — список возвращается без изменений (идемпотентно).
    """
    out = [dict(g) for g in draft]
    if 0 <= index < len(out):
        del out[index]
    return out


def render_branch_creation(ctrl: "cv.CampaignController") -> None:
    """§17.5 (Ш4): ВРУЧНУЮ создать ветку — мультицель + роли + ценовая нога.


    Замена авто-M7 (§17.0): пользователь объявляет намерение ветки сам. Цели
    набираются по одной в session_state (мультицель §16.3, каждая — вид/диапазон/
    вес); опционально включается ценовая нога (ρ-отклик + цены компонентов →
    ``make_linear_price_fn`` + desirability цены) и экономика (V/c_exp/H). Роли
    выводятся ядром из намерения (цель ⇒ OPTIMIZED, ρ без цели ⇒ PRICE_INPUT).
    Всё мутирующее — по кнопке (A0.6); логика/валидация — в
    :meth:`CampaignController.create_branch` (§17.3).
    """
    runner = ctrl.runner
    props = list(runner.property_names)
    mix_names = list(runner.current_schema.mixture_names)
    draft: List[Dict[str, Any]] = st.session_state.setdefault(
        "camp_new_goals", [])

    with st.expander("➕ Создать ветку вручную (§17.5 — цели/роли/ценовая нога)",
                     expanded=not list(runner.branches)):
        st.caption(
            "Ветка — контейнер НАМЕРЕНИЯ (канон §5/§12): несколько целей "
            "(мультицель §16.3) + опц. ценовая нога ρ. Модели у ветки нет — "
            "физика общая. Роли выводятся из намерения: цель ⇒ OPTIMIZED, ρ "
            "ценовой ноги без цели ⇒ PRICE_INPUT (И-5).")
        c = st.columns([2, 2, 1])
        name = c[0].text_input("Имя ветки",
                               value=f"branch{len(runner.branches) + 1}",
                               key="camp_nb_name")
        budget = c[1].number_input(
            "Бюджет ветки (число опытов)", min_value=1, max_value=200,
            value=20, step=1, key="camp_nb_budget",
            help="Максимум лабораторных опытов (точек добора), которые ветка "
                 "может потратить на достижение цели: 1 слот = 1 измеренная "
                 "точка. По исчерпании бюджета ветка останавливается.")
        satisfy = c[2].number_input(
            "Порог достаточности ceil (d_overall)", min_value=0.1,
            value=1.0, step=0.1, key="camp_nb_ceil",
            help="Уровень общей желательности d_overall (0…1+), по достижении "
                 "которого цель считается выполненной и раунды можно "
                 "останавливать (технический критерий §4).")


        # --- набор целей (мультицель) ---
        st.markdown("**🎯 Цели ветки (добавляйте по одной — мультицель §16.3)**")
        st.caption(
            "Ниже — конструктор ОДНОЙ цели. Настройте параметры и нажмите "
            "«➕ Добавить цель в ветку»: цель войдёт в ветку ТОЛЬКО после нажатия "
            "(до этого черновик пуст). Повторное добавление того же отклика "
            "ЗАМЕНЯЕТ прежнюю цель; удалить цель поштучно — кнопкой 🗑 ниже.")
        gc = st.columns([2, 2, 2, 2, 2])
        ng_resp = gc[0].selectbox("Цель (отклик)", props, key="camp_nb_resp")
        # iter43-хвост + P2.2: ПОЛНЫЙ набор видов и в форме создания ветки
        # (пороги/плато раньше задавались только в редакторе после создания).
        ng_kind = gc[1].selectbox("вид", GOAL_KINDS, key="camp_nb_kind")
        ng_lo = gc[2].number_input("low", value=0.0, step=0.5, key="camp_nb_lo")
        ng_hi = gc[3].number_input("high", value=10.0, step=0.5, key="camp_nb_hi")
        ng_w = gc[4].number_input("Значимость цели", min_value=0.01, value=1.0,
                                  step=0.5, key="camp_nb_w", help=_WEIGHT_HELP)

        ng_tgt = ng_tl = ng_th = ng_thr = ng_noise = None
        if ng_kind == "target":
            ng_tgt = st.number_input(
                "target (для вида target; low<target<high)",
                value=5.0, step=0.5, key="camp_nb_tgt")
        elif ng_kind == GOAL_KIND_RANGE:
            prc = st.columns(2)
            ng_tl = prc[0].number_input(
                "плато от (target_low)", value=60.0, step=0.5,
                key="camp_nb_tlo", help=_RANGE_HELP)
            ng_th = prc[1].number_input(
                "плато до (target_high)", value=70.0, step=0.5,
                key="camp_nb_thi", help=_RANGE_HELP)
        elif ng_kind in _THRESHOLD_KINDS:
            prc = st.columns(2)
            ng_thr = prc[0].number_input(
                "порог", value=10.0, step=0.5, key="camp_nb_thr")
            ng_noise = prc[1].number_input(
                "СКО шума измерения", min_value=1e-9, value=0.5, step=0.1,
                key="camp_nb_noise", help=_NOISE_SD_HELP)
        ac = st.columns([2, 2])
        if ac[0].button("➕ Добавить цель в ветку", key="camp_nb_add_goal"):
            try:
                st.session_state["camp_new_goals"] = draft_add_goal(
                    draft, resp=ng_resp, kind=ng_kind, low=float(ng_lo),
                    high=float(ng_hi), weight=float(ng_w),
                    target=(float(ng_tgt) if ng_tgt is not None else None),
                    target_low=(float(ng_tl) if ng_tl is not None else None),
                    target_high=(float(ng_th) if ng_th is not None else None),
                    threshold=(float(ng_thr) if ng_thr is not None else None),
                    noise_sd=(float(ng_noise) if ng_noise is not None
                              else None))
                draft = st.session_state["camp_new_goals"]
            except ValueError as exc:
                st.error(str(exc))
        if ac[1].button("🧹 Очистить цели", key="camp_nb_clear_goals"):
            st.session_state["camp_new_goals"] = []
            draft = []
        if draft:
            st.caption("Цели ветки (черновик) — 🗑 удаляет цель поштучно:")
            for i, g in enumerate(draft):
                rc = st.columns([9, 1])
                # P2.2: единый формат строки для всех видов (плато/пороги)
                rc[0].markdown(f"{i + 1}. {draft_goal_text(g)}")

                if rc[1].button("🗑", key=f"camp_nb_del_goal_{i}"):
                    st.session_state["camp_new_goals"] = draft_remove_goal(draft, i)
                    st.rerun()
        else:
            st.caption("Пока ни одной цели — ветке нужна минимум одна цель "
                       "(§17.3).")


        # --- модель себестоимости изделия — замечания 6, 7; iter75 ---
        # iter75: ρ и цены сырья — ПРОЕКТНЫЕ (стартовая страница). Здесь ветка их
        # только НАСЛЕДУЕТ и задаёт своё намерение: порог себестоимости и роль ρ.
        # Ручной ввод цен в ветке оставлен ТОЛЬКО как фолбэк для проектов, где
        # экономика выключена/не настроена (старые сейвы) — иначе одно и то же
        # сырьё стоило бы разное в разных ветках одной кампании.
        econ_ok = bool(getattr(runner, "economics_enabled", False)) and \
            bool(getattr(runner, "rho_property", ""))
        st.markdown(f"**💰 {COST_MODEL_LABEL} (§3/§15.6)**")
        rho_prop = None
        prices_txt = ""
        cost_hi = 300.0
        cur_unit = str(getattr(runner, "currency_unit", "") or CURRENCY_UNIT)
        mass_unit_now = str(getattr(runner, "mass_unit", "") or MASS_UNIT)
        if econ_ok:
            rho_prop = str(runner.rho_property)
            st.caption(item_cost_formula_caption(
                cur_unit, mass_unit_now,
                str(getattr(runner, "rho_unit", "") or "")))
            prices_now = dict(getattr(runner, "component_prices", {}) or {})
            st.caption(
                f"Наследуется из экономики ПРОЕКТА (стартовая страница): "
                f"ρ = «{rho_prop}», роль по умолчанию — "
                f"{rho_role_to_label(str(getattr(runner, 'rho_default_role', '')))}"
                f"; цены {cur_unit}/{mass_unit_now}: "
                + ", ".join(f"{nm} = {float(prices_now.get(nm, 0.0)):g}"
                            for nm in mix_names)
                + ". Цены сырья — факт проекта, в ветке они не переопределяются.")
            use_price = st.checkbox(
                "Включить себестоимость в цели этой ветки", value=True,
                key="camp_nb_use_price",
                help="Снятие галочки делает ЭТУ ветку чисто технической "
                     "(себестоимость не входит в её желательность), проектную "
                     "экономику это не отключает.")
            if use_price:
                cost_hi = st.number_input(
                    f"Верхний порог себестоимости, {cur_unit}/изд (выше → d=0)",
                    min_value=0.0, value=300.0, step=10.0,
                    key="camp_nb_cost_hi",
                    help="Порог — намерение ВЕТКИ (сколько готовы платить за "
                         "изделие в этом продукте), поэтому задаётся здесь, а "
                         "не в проекте.")
        else:
            st.caption(
                "Экономика проекта не настроена (стартовая страница → блок "
                f"«{PROJECT_ECON_LABEL}»). Здесь можно задать ценовую ногу "
                "только для этой ветки — но лучше настроить проектную, иначе "
                "цены сырья разойдутся между ветками.")
            use_price = st.checkbox(
                "Учитывать себестоимость изделия (ρ-отклик + цены компонентов)",
                key="camp_nb_use_price")
        if use_price and not econ_ok:
            uc = st.columns([1, 2])
            cur_unit = uc[0].text_input(
                "Валюта", value=CURRENCY_UNIT, key="camp_nb_cur",
                help="Обозначение денежной единицы (₽, $, €…). Используется в "
                     "подписях цен, экономики и в Excel-выгрузке.")
            rho_prop = uc[1].selectbox(
                "Плотность ρ (отклик — вход себестоимости)", props,
                key="camp_nb_rho")
            pc = st.columns([3, 2])
            prices_txt = pc[0].text_input(
                f"Цены компонентов {mix_names}, {cur_unit}/{MASS_UNIT} "
                "(через запятую)",
                value=", ".join(["100"] * len(mix_names)), key="camp_nb_prices")
            cost_hi = pc[1].number_input(
                f"Верхний порог себестоимости, {cur_unit}/изд (выше → d=0)",
                min_value=0.0, value=300.0, step=10.0, key="camp_nb_cost_hi")
        st.markdown("**📈 Экономика ветки (опц., для двойного стопа §4/§6)**")
        st.caption(
            "Нужна, чтобы взвесить пользу уточнения против стоимости опытов "
            f"(денежный критерий остановки). Все суммы — в валюте «{cur_unit}».")
        ec = st.columns(3)
        vol = ec[0].number_input(
            "Объём выпуска V, изд/период", min_value=0.0, value=0.0,
            step=100.0, key="camp_nb_vol",
            help="Плановый выпуск изделий за один период. Масштабирует денежный "
                 "эффект снижения себестоимости (эффект = Δсебестоимости × V).")
        cexp = ec[1].number_input(
            f"Стоимость одного опыта, {cur_unit}/опыт", min_value=0.0, value=0.0,
            step=10.0, key="camp_nb_cexp",
            help="Во сколько обходится один лабораторный опыт (реагенты, время). "
                 "Сравнивается с денежной пользой уточнения: если опыт дороже "
                 "ожидаемой пользы — срабатывает экономический стоп.")
        hor = ec[2].number_input(
            "Горизонт планирования H, периодов", min_value=0.0, value=0.0,
            step=1.0, key="camp_nb_hor",
            help="Сколько периодов выпуска учитываем при оценке эффекта: денежная "
                 "польза накапливается за H периодов.")

        # iter31: функциональные группы ветки — ЭМПИРИЧЕСКОЕ знание из
        # скрининга («эти компоненты — одна ниша для цели ветки»). По умолчанию
        # наследуются проектные группы; override — намерение конкретной ветки.
        st.markdown("**🧩 Функциональные группы ветки (опц., iter31)**")
        proj_groups = getattr(runner, "sampling_groups", []) or []
        st.caption(
            "Пулы кандидатов ветки будут равномерно покрывать СУММАРНУЮ дозу "
            "каждой группы (стратификация суммы ниши). По умолчанию — "
            + ("наследуются проектные группы: "
               + " · ".join("{" + ", ".join(g) + "}" for g in proj_groups)
               if proj_groups else "проектных групп нет, стратификация выключена")
            + ". Задайте свои, если скрининг показал нишу для целей этой ветки.")
        use_groups = st.checkbox(
            "Задать группы для этой ветки (переопределить проектные)",
            key="camp_nb_use_groups")
        br_groups_txt = ""
        if use_groups:
            br_groups_txt = st.text_area(
                f"Группы (одна строка = одна группа; компоненты: {mix_names})",
                value="", key="camp_nb_groups",
                help="Имена компонентов через запятую, одна группа на строку. "
                     "Пусто при включённой галочке — явно БЕЗ стратификации "
                     "(отключает и проектные группы для этой ветки).")

        # iter104 (UI 2.1): ГЕЙТ ИЗМЕРИМОСТИ ветки — explore-член acquisition
        # × P(измеримо|x) (iter100). По умолчанию наследуется проектный гейт
        # (если объявлен); override — намерение конкретной ветки.
        st.markdown("**🚧 Гейт измеримости ветки (опц., iter100)**")
        proj_gate = runner.project_gate() if hasattr(runner, "project_gate") \
            else None
        n_miss_all = sum(int(c.get("n_missing", 0))
                         for c in runner.surrogate_coverage().values())
        st.caption(
            "Explore-точки ветки взвешиваются на P(образец получен | x) из "
            "модели гейта — без этого σ зависимых откликов (за кромкой они не "
            "мерились) тянет explore в неизмеримую зону. Гейт не заменяет "
            "цель: чтобы argmax держался измеримой стороны, гейт-отклик должен "
            "быть и в целях ветки порогом (канон §16.2.1). "
            + (f"По умолчанию — проектный гейт «{proj_gate['response']}» "
               f"{'≥' if proj_gate['direction'] == 'ge' else '≤'} "
               f"{proj_gate['threshold']:g}."
               if proj_gate else
               ("Проектный гейт не объявлен" + (
                   f", а в базе {n_miss_all} непроведённых измерений — задайте "
                   "гейт здесь или на закладке «Старт» (добор области)."
                   if n_miss_all else "; без пропусков в базе гейт не нужен."))))
        use_gate = st.checkbox(
            "Задать собственный гейт для этой ветки"
            + (" (переопределить проектный)" if proj_gate else ""),
            key="camp_nb_use_gate")
        br_gate: Optional[Dict[str, Any]] = None
        if use_gate:
            gcol = st.columns([2, 1, 2])
            g_default = (proj_gate["response"] if proj_gate
                         and proj_gate["response"] in props else props[0])
            g_resp = gcol[0].selectbox("Гейт-отклик", props,
                                       index=props.index(g_default),
                                       key="camp_nb_gate_resp")
            g_thr = gcol[1].number_input(
                "Порог", value=float(proj_gate["threshold"] if proj_gate and
                                     proj_gate["response"] == g_resp
                                     else gate_default_threshold(runner, g_resp)),
                step=0.1, format="%.4g", key="camp_nb_gate_thr")
            dir_labels = list(GATE_DIRECTION_LABELS.values())
            g_dir = gcol[2].selectbox(
                "Измеримо, когда отклик", dir_labels,
                index=dir_labels.index(GATE_DIRECTION_LABELS[
                    proj_gate["direction"] if proj_gate else "ge"]),
                key="camp_nb_gate_dir")
            br_gate = {"response": str(g_resp), "threshold": float(g_thr),
                       "direction": gate_direction_code(g_dir)}
            if not any(g.get("resp") == g_resp for g in draft):
                st.warning(
                    f"Гейт-отклик «{g_resp}» не входит в цели ветки: множитель "
                    "чинит explore, но argmax (рекомендация x*) гейта не "
                    "увидит и может уйти за кромку. Добавьте цель по "
                    f"«{g_resp}» видом «порог» (§16.2.1).")

        if st.button("🌿 Создать ветку", key="camp_nb_create"):
            try:
                if not draft:
                    raise ValueError("Добавьте хотя бы одну цель (§17.3).")
                # iter43/P2.2: ЕДИНАЯ точка сборки спек из черновика —
                # инлайн-сборка не знала порогов и плато (упала бы на них).
                goals = draft_goal_specs(draft)
                price_fn = cost_spec = None
                if use_price:
                    cost_spec = DesirabilitySpec("min", low=0.0,
                                                 high=float(cost_hi), weight=0.5)
                    # iter75: при настроенной проектной экономике price_fn НЕ
                    # собираем здесь — его подставит create_branch из проектных
                    # цен (одна цена сырья на кампанию). Форма ветки даёт только
                    # порог себестоимости.
                    if not econ_ok:
                        prices = _parse_floats(prices_txt)
                        if prices is None or len(prices) != len(mix_names):
                            raise ValueError(
                                f"Нужно {len(mix_names)} цен компонентов "
                                f"{mix_names} (через запятую).")
                        price_fn = make_linear_price_fn(prices)
                out = ctrl.create_branch(
                    str(name), goals, budget=int(budget),
                    satisfy_at=float(satisfy), price_fn=price_fn,
                    cost_spec=cost_spec, rho_property=rho_prop,
                    volume=(float(vol) if vol > 0 else None),
                    cost_exp=(float(cexp) if cexp > 0 else None),
                    horizon=(float(hor) if hor > 0 else None),
                    sampling_groups=(parse_sampling_groups(br_groups_txt)
                                     if use_groups else None),
                    gate=br_gate)
                st.session_state["camp_new_goals"] = []
                _invalidate_branch_caches()
                # iter104: какой гейт действует у ветки (свой / проектный /
                # нет) — сказать прямо, иначе неясно, учитывается ли измеримость.
                eg = out.get("gate")
                gate_txt = (
                    f"; гейт {'собственный' if eg['source'] == 'branch' else 'проектный'}"
                    f": {eg['response']} {'≥' if eg['direction'] == 'ge' else '≤'} "
                    f"{eg['threshold']:g}" if eg else "; гейта измеримости нет")
                _flash(
                    f"Ветка «{out['branch_name']}» (`{out['branch_id']}`) создана: "
                    f"{out['n_goals']} цел.{gate_txt}, ценовая нога = "
                    f"{out['has_price_leg']}"
                    + (f" (ρ={out['rho_property']}, канал занулён="
                       f"{out['price_channel_suppressed']}"
                       # iter75: откуда цена и не добавлена ли цель по ρ сама —
                       # иначе пользователь не поймёт, что за цель он не вводил.
                       + (", цены наследованы из проекта"
                          if out.get("price_leg_inherited") else "")
                       + (", цель по ρ добавлена по проектной политике"
                          if out.get("rho_goal_auto") else "")
                       + ")"
                       if out['has_price_leg'] else "")
                    + f"; d_best={out['d_best']:.3f}.")
                st.rerun()
            except (ValueError, KeyError) as exc:
                st.error(str(exc))


def _render_branch_card_and_region(ctrl: "cv.CampaignController", bsel: str) -> None:
    """iter112 (Блок 3 / iter110): карточка продукта ветки и per-branch субобласть."""
    runner = ctrl.runner
    br = runner.branches[bsel]
    rb_cur: Dict[str, Tuple[float, float]] = dict(br.region_bounds or {})
    n_rb = len(rb_cur)
    title = (f"🏷 Карточка продукта и субобласть ветки ({n_rb} огр.)"
             if n_rb else "🏷 Карточка продукта и субобласть ветки")
    with st.expander(title):
        st.markdown("**Карточка продукта**")
        m1, m2 = st.columns([1.2, 2.0])
        new_name = m1.text_input(
            "Название ветки", value=str(br.name), key=f"camp_br_name_{bsel}")
        new_tags_txt = m2.text_input(
            "Теги (через запятую)",
            value=", ".join(list(br.tags or [])),
            placeholder="профиль, фасад, экструзия",
            key=f"camp_br_tags_{bsel}")
        new_desc = st.text_area(
            "Описание продукта / требования",
            value=str(br.description or ""),
            height=70,
            key=f"camp_br_desc_{bsel}")
        if st.button("💾 Сохранить карточку ветки", key=f"camp_br_meta_save_{bsel}"):
            try:
                tags_list = [t.strip() for t in new_tags_txt.replace(";", ",").split(",")
                             if t.strip()]
                ctrl.update_branch_meta(
                    bsel, name=new_name, description=new_desc, tags=tags_list)
                _flash(f"Карточка ветки «{new_name}» (`{bsel}`) обновлена.")
                st.rerun()
            except (ValueError, KeyError) as exc:
                st.error(str(exc))

        st.markdown("**📐 Субобласть ветки (`region_bounds`, в физике)**")
        st.caption(
            "Локальные границы поиска ТОЛЬКО для этой ветки (другие ветки и "
            "область проекта не затрагиваются). Действует при предложении точек, "
            "поиске x* и re-score; обратимо через «Отменить последнюю настройку».")
        rb_df = branch_region_dataframe(runner, bsel)
        if rb_df.empty:
            st.caption("Субобласть ветки не задана — используется вся область проекта.")
        else:
            st.dataframe(rb_df, width="stretch", hide_index=True)

        proj_bounds: Dict[str, Tuple[float, float]] = {}
        for blk in runner.current_schema.blocks:
            for nm, lo, hi in zip(blk.names, blk.lower, blk.upper):
                proj_bounds[nm] = (float(lo), float(hi))
        all_axes = list(proj_bounds.keys())
        if all_axes:
            rc = st.columns([2, 1.5, 1.5])
            ax = rc[0].selectbox("Переменная", all_axes, key=f"camp_br_rb_ax_{bsel}")
            def_lo, def_hi = rb_cur.get(ax, proj_bounds[ax])
            step_v = 0.01 if ax in set(runner.current_schema.mixture_names) else 1.0
            in_lo = float(rc[1].number_input(
                "min (ветка)", value=float(def_lo), step=step_v, format="%.5g",
                key=f"camp_br_rb_lo_{bsel}_{ax}"))
            in_hi = float(rc[2].number_input(
                "max (ветка)", value=float(def_hi), step=step_v, format="%.5g",
                key=f"camp_br_rb_hi_{bsel}_{ax}"))
            bc1, bc2, bc3 = st.columns(3)
            if bc1.button("➕ Задать/обновить границу", key=f"camp_br_rb_set_{bsel}"):
                try:
                    updated = dict(rb_cur)
                    updated[ax] = (in_lo, in_hi)
                    ctrl.set_branch_region(bsel, updated)
                    _invalidate_branch_caches()
                    _flash(
                        f"Субобласть ветки «{br.name}»: `{ax}` → [{in_lo:g}; {in_hi:g}].")
                    st.rerun()
                except (ValueError, KeyError) as exc:
                    st.error(str(exc))
            if ax in rb_cur and bc2.button("✖ Убрать эту ось", key=f"camp_br_rb_rm_{bsel}"):
                try:
                    updated = dict(rb_cur)
                    updated.pop(ax, None)
                    ctrl.set_branch_region(bsel, updated or None)
                    _invalidate_branch_caches()
                    _flash(f"Ограничение ветки по `{ax}` снято.")
                    st.rerun()
                except (ValueError, KeyError) as exc:
                    st.error(str(exc))
            if rb_cur and bc3.button("🗑 Сбросить субобласть", key=f"camp_br_rb_clear_{bsel}"):
                try:
                    ctrl.set_branch_region(bsel, None)
                    _invalidate_branch_caches()
                    _flash(f"Субобласть ветки «{br.name}» сброшена (используется область проекта).")
                    st.rerun()
                except (ValueError, KeyError) as exc:
                    st.error(str(exc))


def _render_branch_gate_editor(ctrl: "cv.CampaignController", bsel: str) -> None:
    """iter104 (UI 2.1): задать/снять собственный гейт ЖИВОЙ ветки.

    Поверх :meth:`CampaignController.set_branch_gate` (обратимо, §7 — как
    chance-ограничения iter43). Компактно, в popover (фолбэк — экспандер);
    ключи привязаны к ветке. Всё мутирующее — по кнопке (A0.6).
    """
    runner = ctrl.runner
    props = list(runner.property_names)
    own = runner.branch_gate(bsel)
    proj = runner.project_gate()
    box = (st.popover("🚧 Гейт ветки") if hasattr(st, "popover")
           else st.expander("🚧 Гейт ветки"))
    with box:
        st.caption("Собственный гейт переопределяет проектный только для этой "
                   "ветки; «снять» возвращает проектный (если объявлен).")
        seed_g = own or proj
        g_default = (seed_g["response"] if seed_g and seed_g["response"] in props
                     else props[0])
        g_resp = st.selectbox("Гейт-отклик", props, index=props.index(g_default),
                              key=f"camp_wb_gate_resp_{bsel}")
        g_thr = st.number_input(
            "Порог", value=float(seed_g["threshold"] if seed_g and
                                 seed_g["response"] == g_resp
                                 else gate_default_threshold(runner, g_resp)),
            step=0.1, format="%.4g", key=f"camp_wb_gate_thr_{bsel}")
        dir_labels = list(GATE_DIRECTION_LABELS.values())
        g_dir = st.selectbox(
            "Измеримо, когда отклик", dir_labels,
            index=dir_labels.index(GATE_DIRECTION_LABELS[
                seed_g["direction"] if seed_g else "ge"]),
            key=f"camp_wb_gate_dir_{bsel}")
        bc = st.columns(2)
        if bc[0].button("Задать гейт ветки", key=f"camp_wb_gate_set_{bsel}"):
            try:
                out = ctrl.set_branch_gate(bsel, str(g_resp), float(g_thr),
                                           gate_direction_code(g_dir))
                _invalidate_branch_caches()
                _flash(f"Гейт ветки «{runner.branches[bsel].name}»: "
                       f"{g_resp} {'≥' if out['gate']['direction'] == 'ge' else '≤'} "
                       f"{g_thr:g}. Отменить — «Отменить последнюю настройку».")
                st.rerun()
            except (ValueError, KeyError, RuntimeError) as exc:
                st.error(str(exc))
        if own and bc[1].button("Снять гейт ветки",
                                key=f"camp_wb_gate_clear_{bsel}"):
            ctrl.set_branch_gate(bsel, None)
            _invalidate_branch_caches()
            _flash("Собственный гейт ветки снят"
                   + (f"; действует проектный «{proj['response']}»." if proj
                      else "; гейта измеримости у ветки нет."))
            st.rerun()


def render_workbench(ctrl: "cv.CampaignController", bsel: str) -> None:
    """§17.5 (Ш5): рабочий стол ветки на РУЧНОМ цикле §17.2 (предложить → Y → долить).

    Замена авто-оракула (`run_branch_round`) реальным лабораторным циклом:
    ``validate_ready`` (§17.3 гейт) → ``propose_points`` (read-only) → таблица
    ввода измеренных Y по всем P → ``commit_measured`` (долив в общую базу
    origin=branch:{id}, переобучение суррогатов, §4-стоп). «Заполнить тестовыми»
    (демо-оракул ``_measure``) остаётся ЯВНОЙ кнопкой (A0.6). Составные координаты
    заблокированы; правятся только столбцы «свойство (lab)». Ключи session_state
    привязаны к ветке — смена ветки не тащит чужих кандидатов.
    """
    runner = ctrl.runner
    props = list(runner.property_names)
    coord_names = setup_coord_names(runner)
    kx, ky = f"camp_wb_X_{bsel}", f"camp_wb_Y_{bsel}"
    with st.expander("🛠 Рабочий стол ветки — новые опыты вручную "
                     "(§17.2/§16.4)", expanded=True):
        st.caption(
            "Реальный лабораторный цикл (§17.2): предложить N точек (только "
            "расчёт, база не меняется) → внести измеренные отклики по всем "
            "свойствам → добавить точки в ОБЩУЮ базу (источник — эта ветка, "
            "И-1) → переобучить модели свойств → пересчитать рецепт x* и d_best "
            "→ проверка остановки (§4). Расчёт идёт только по нажатию кнопки "
            "(A0.6); после добавления точек прежние настройки ветки отменить "
            "уже нельзя.")
        br_now = runner.branches[bsel]
        st.caption(f"Ветка «{br_now.name}»: бюджет {br_now.budget}, потрачено "
                   f"{br_now.spent}, осталось {br_now.remaining()}, "
                   f"d_best={br_now.d_best:.3f}, статус {br_now.status}.")
        # iter104 (UI 2.1): действующий гейт измеримости ветки — виден и
        # правится здесь (обратимо, §7), не только в форме создания.
        st.caption(branch_gate_caption(runner, bsel))
        _render_branch_gate_editor(ctrl, bsel)

        # §17.6.1 (C3): рекомендованный РЕЦЕПТ ветки x* + скачивание в Excel.
        # M8-argmax по ОБЩИМ GP-суррогатам дорогой → считаем ТОЛЬКО по
        # кнопке (A0.6), результат кешируем в session_state (df + готовые
        # xlsx-байты), чтобы rerun не пересчитывал оптимизацию.
        st.markdown("**📋 Рекомендованный рецепт ветки (x*) — по общим "
                    "моделям свойств**")
        st.caption(
            "Итог ветки одной строкой: рецепт-состав + процесс в РЕАЛЬНЫХ единицах, "
            "предсказанные свойства целей, общий d_overall и по-целевые d[·]. "
            "Считается по кнопке (M8-argmax дорогой); при размере пробы > 0 "
            "добавляется расход сырья на пробу.")
        # iter97: единица — та же, что во всём проекте (mass_unit_of); ввод
        # переводится в килограммы, потому что арифметика рецепта в кг.
        rec_mass_unit = mass_unit_of(runner)
        rec_batch = st.number_input(
            f"Размер пробы, {rec_mass_unit}/опыт (для расхода сырья и Excel)",
            min_value=0.0, value=0.0, step=0.1, key=f"camp_wb_recipe_batch_{bsel}")
        rkey = f"cache_recipe_{bsel}"
        if st.button("📋 Рассчитать рецепт ветки (x*)",
                     key=f"camp_wb_recipe_btn_{bsel}"):
            import io
            try:
                bk = (mass_to_kg(float(rec_batch), rec_mass_unit)
                      if float(rec_batch) > 0 else None)
                # iter43.3: рецепт + binding_report ОДНИМ прогоном argmax
                df_rec, brep = branch_recipe_with_binding(
                    runner, bsel, batch_kg=bk)
                buf = io.BytesIO()
                with pd.ExcelWriter(buf, engine="openpyxl") as xw:
                    df_rec.to_excel(xw, sheet_name="Рецепт", index=False)
                st.session_state[rkey] = (df_rec, buf.getvalue(), brep)
            except (ValueError, KeyError, RuntimeError) as exc:
                st.session_state.pop(rkey, None)
                st.error(f"Не удалось рассчитать рецепт ветки: {exc}")
        cached_rec = st.session_state.get(rkey)
        if cached_rec is not None:
            df_rec, xls_bytes, brep = cached_rec
            st.dataframe(df_rec, width="stretch", hide_index=True)
            st.download_button(
                "⬇️ Скачать рецепт ветки в Excel (.xlsx)", data=xls_bytes,
                file_name=f"branch_{bsel}_recipe.xlsx",
                key=f"camp_wb_recipe_dl_{bsel}",
                mime="application/vnd.openxmlformats-officedocument."
                     "spreadsheetml.sheet")
            # iter43.3 (§43.3): binding_report ОБЯЗАТЕЛЕН к просмотру — без
            # него «оптимум не найден» неотличим от «оптимум запрещён».
            st.caption(binding_report_caption(brep))
            bdf = binding_report_dataframe(brep)
            if not bdf.empty:
                st.caption("Что ограничивает оптимум (запреты целей + "
                           "вероятностные ограничения; % — доля точек в наборе "
                           "кандидатов, где ограничение активно):")
                st.dataframe(bdf, width="stretch", hide_index=True)


        # §17.3 (Ш2) гейт: перед предложением/пересчётом — проверка полноты данных
        ready = ctrl.validate_ready(bsel)

        if not ready["ok"]:
            st.error("Не хватает данных для новых точек (§17.3):\n"
                     + ready["text"])

        wc = st.columns([1, 1, 1])
        wb_n = wc[0].number_input("Сколько точек предложить", min_value=1,
                                  max_value=20, value=3, step=1,
                                  key=f"camp_wb_n_{bsel}")
        wb_expl = wc[1].slider("Доля точек на разведку области", 0.0, 1.0, 0.3,
                               0.05, key=f"camp_wb_expl_{bsel}",
                               help="0 — все точки около текущего оптимума; "
                                    "1 — все точки на разведку неизученных "
                                    "участков области.")
        if wc[2].button("📐 Предложить точки (база не меняется)",
                        key=f"camp_wb_propose_{bsel}", disabled=not ready["ok"]):
            X = np.asarray(ctrl.propose_points(bsel, n_points=int(wb_n),
                                               explore_frac=float(wb_expl),
                                               n_candidates=200), float)
            st.session_state[kx] = X
            st.session_state.pop(ky, None)

        # P0: сводка ПОСЛЕДНЕГО долива живёт в session_state — переживает
        # st.rerun и остаётся видимой до следующего раунда этой ветки.
        last = st.session_state.get(f"camp_wb_last_{bsel}")
        if last is not None:
            # NB: без вложенного st.expander — рабочий стол сам живёт в
            # экспандере, а Streamlit запрещает вложенные экспандеры.
            st.success(last["msg"])
            st.caption("Измеренные отклики добавленных точек (по всем "
                       "свойствам):")
            st.dataframe(last["points"], width="stretch",
                         hide_index=True)
            st.caption("Сводка источников общей базы:")
            st.dataframe(last["origins"], width="stretch",
                         hide_index=True)
            st.caption(last["stop"])

        Xs = st.session_state.get(kx)
        if Xs is None:
            return
        Xs = np.atleast_2d(np.asarray(Xs, float))
        if Xs.shape[0] == 0:
            st.info("Бюджет ветки исчерпан — предложить нечего.")
            return

        if st.button("🧪 Заполнить тестовыми значениями (симулятор)",
                     key=f"camp_wb_fill_{bsel}",
                     help="Подставляет отклики из тестового симулятора вместо "
                          "лаборатории — для проверки хода работы, не для "
                          "реальных данных."):
            st.session_state[ky] = np.vstack(
                [runner._measure(np.asarray(x, float)) for x in Xs])

        Ys = st.session_state.get(ky)
        df = pd.DataFrame(np.round(Xs, 4), columns=coord_names[:Xs.shape[1]])
        lab_cols = [f"{p} (lab)" for p in props]
        for j, col in enumerate(lab_cols):
            df[col] = (np.round(np.asarray(Ys, float)[:, j], 4)
                       if Ys is not None else np.nan)
        # iter98: причина «не измерено» — для пустых «(lab)».
        df[MISSING_REASON_COL] = ""
        # P3.1: столбцы под телеметрию прогона (объявленные ковариаты) —
        # заполняются при измерении; пустые ячейки допустимы (не отклик).
        wb_cov_names = list(getattr(runner, "covariate_names", []) or [])
        for cn in wb_cov_names:
            df[f"{cn} (ковариата)"] = np.nan
        # Сквозная нумерация: предложенные точки ещё не залиты — показываем их
        # будущие номера в общей базе (len(points)+1 … +N). Явный read-only
        # столбец (st.data_editor игнорирует кастомный индекс — см. seed выше).
        df.insert(0, "№ опыта",
                  list(experiment_index(len(runner.points), len(df))))
        st.caption("Предложенные точки: координаты заблокированы, заполняются "
                   "только столбцы «свойство (lab)» — вручную или кнопкой "
                   "тестовых значений"
                   + (" и «… (ковариата)» — условия прогона (P3.1)"
                      if wb_cov_names else "")
                   + f". Непроведённое измерение — пустая ячейка + причина в "
                   f"«{MISSING_REASON_COL}» («Opacity: образец не получен "
                   f"(SurfaceQuality=1)»); без причины не фиксируется:")
        edited = st.data_editor(df, width="stretch", height=280,
                                hide_index=True,
                                disabled=["№ опыта", *coord_names[:Xs.shape[1]]],
                                key=f"camp_wb_editor_{bsel}")

        if st.button("💾 Добавить измеренные точки в базу",
                     key=f"camp_wb_commit_{bsel}"):
            try:
                d_before = float(br_now.d_best)
                Y = np.column_stack([np.asarray(edited[c], float)
                                     for c in lab_cols])
                if np.isnan(Y).all():
                    raise ValueError(
                        "Ни одного измеренного отклика: заполните столбцы "
                        "«… (lab)» — вручную или кнопкой «🧪 Заполнить "
                        "тестовыми значениями». Раунд без измерений в базу "
                        "не добавляется.")
                # P3.1: телеметрия прогона из столбцов «(ковариата)»
                covs_wb = (covariate_rows_from_editor(edited, wb_cov_names)
                           if wb_cov_names else None)
                # iter98: причины непроведённых измерений (пустые «(lab)»)
                reasons_wb = missing_reason_rows_from_editor(edited, props)
                res = ctrl.commit_measured(bsel, Xs, Y, covariates=covs_wb,
                                           missing_reasons=reasons_wb)

                st.session_state.pop(kx, None)
                st.session_state.pop(ky, None)
                wdf = workbench_points_dataframe(runner, res)
                if not wdf.empty:
                    # Те же сквозные номера, что точки получили в общей базе:
                    # последние len(wdf) опытов проекта — явным столбцом (единый
                    # вид с редакторами выше, без служебного индекса).
                    wdf.insert(0, "№ опыта", list(experiment_index(
                        len(runner.points) - len(wdf), len(wdf))))
                    # origin-тег канонично хранится как branch:{id}; для показа —
                    # человекочитаемое «Имя (id)» (см. origin_label).
                    wdf["origin"] = [origin_label(runner, o) for o in wdf["origin"]]
                    wdf = wdf.rename(columns={"origin": "ветка"})
                oc = pd.DataFrame(
                    [{"источник": origin_label(runner, k), "точек": v}
                     for k, v in runner.origin_counts().items()])
                # §4-стоп (двойной): технический И экономический, читает роль ρ
                delta_d = float(res["d_best"]) - d_before
                dec = runner.branch_stop_decision(
                    bsel, delta_d=delta_d, ceil=br_now.satisfy_at,
                    n_round=int(res["added"]) or 1, n_candidates=200,
                    n_mc=128, seed=0)
                # P0: сводка раунда — в session_state (переживает st.rerun и
                # остаётся видимой), а rerun сразу обновляет капшены/таблицы
                # ВЫШЕ по странице (бюджет, d_best, роли, база).
                st.session_state[f"camp_wb_last_{bsel}"] = {
                    "msg": (f"Добавлено {res['added']} точек "
                            f"(источник — ветка {bsel}); d_best {d_before:.3f} → "
                            f"{res['d_best']:.3f} (не убывает); "
                            f"общая база = {res['n_base']} точек."),
                    "points": wdf,
                    "origins": oc,
                    "stop": (
                        f"Решение об остановке (§4): "
                        f"**{_STOP_RU.get(dec.reason, dec.reason)}** "
                        f"(Δd={delta_d:+.4f}, d_best={res['d_best']:.3f}, "
                        f"ceil={br_now.satisfy_at:.3f}, "
                        f"econ_red_flag={dec.econ_red_flag})."),
                }
                _invalidate_branch_caches()
                st.rerun()
            except (ValueError, KeyError, RuntimeError) as exc:
                st.error(str(exc))


def render_schema_evolution(ctrl: "cv.CampaignController") -> None:
    """§17.6 / §16.2 (Ш6): эволюция схемы В ЛЮБОЙ МОМЕНТ + пересчёт (UI).

    Штатная операция живого проекта: добавить процесс-переменную / компонент
    смеси / отклик, подвинуть границы области. Миграция старых точек — по ЯВНОЙ
    политике (A0.6: молчаливой миграции нет). Всё делегируется фасаду
    :class:`CampaignController` (логика/валидация там); общая база не урезается
    (И-1), версия схемы растёт (кроме region-move). Read/rare-write — по кнопке.
    """
    from ..core.schema_evolution import known_constant

    runner = ctrl.runner
    full_proc = (list(runner._full_proc.names)
                 if getattr(runner, "_full_proc", None) else [])
    full_mix = (list(runner._full_mix.names)
                if getattr(runner, "_full_mix", None) else [])
    cur_proc = list(runner.current_schema.process_names)
    cur_mix = list(runner.current_schema.mixture_names)
    hidden_proc = [p for p in full_proc if p not in cur_proc]
    hidden_mix = [m for m in full_mix if m not in cur_mix]

    with st.expander("🧬 Эволюция схемы (§16.2 — раскрыть ось/отклик, подвинуть "
                     "границы)"):
        st.caption(
            "Живой проект меняется ЗДЕСЬ, а не пересборкой: добавить компонент "
            "или процесс-ось (в том числе СОВСЕМ новые, iter94), ввести отклик, "
            "подвинуть границы, выключить компонент из поиска. Миграция старых "
            "точек — по ЯВНОЙ политике (A0.6); база не урезается (И-1), версия "
            "растёт. Пересборка в форме «🆕 Новый проект» — другое действие: она "
            "создаёт проект с ПУСТОЙ базой.")

        # --- добавить процесс-ось: объявленную ИЛИ СОВСЕМ НОВУЮ (iter94) ---
        st.markdown("**➕ Добавить процесс-ось** (объявленную или новую)")
        st.caption(
            "Имя из списка — раскрытие объявленной оси (границы берутся из "
            "полной схемы). Новое имя — ось ОБЪЯВЛЯЕТСЯ в проекте, и тогда "
            "нужны её границы в реальных единицах: их называет технолог, "
            "система диапазон железа не выдумывает. База опытов в обоих "
            "случаях ЦЕЛА (И-1).")
        pc = st.columns([2, 2, 2, 2])
        pv = pc[0].text_input("имя оси", value=(hidden_proc[0] if hidden_proc
                                                else ""),
                              key="camp_ev_proc",
                              help=f"объявлены, но не в игре: {hidden_proc}"
                                   if hidden_proc else
                                   "все объявленные оси уже в игре — "
                                   "введите новое имя")
        pconst = pc[1].number_input("значение у старых точек (миграция)",
                                    value=0.0, step=0.1, key="camp_ev_proc_c",
                                    help="Реальные единицы: при каком значении "
                                         "этой оси фактически мерились уже "
                                         "снятые точки (A0.6 — молчаливой "
                                         "миграции нет).")
        p_lo = pc[2].number_input("нижняя (для НОВОЙ оси)", value=0.0,
                                  step=1.0, key="camp_ev_proc_lo")
        p_hi = pc[3].number_input("верхняя (для НОВОЙ оси)", value=0.0,
                                  step=1.0, key="camp_ev_proc_hi")
        if st.button("➕ Добавить процесс-ось", key="camp_ev_proc_btn"):
            try:
                nm = str(pv).strip()
                if not nm:
                    raise ValueError("Задайте имя процесс-оси.")
                known = nm in set(full_proc)
                ctrl.add_process_var(
                    nm, known_constant(float(pconst)),
                    lower=None if known else float(p_lo),
                    upper=None if known else float(p_hi))
                st.success(
                    (f"Ось «{nm}» раскрыта" if known
                     else f"Ось «{nm}» ОБЪЯВЛЕНА и введена в игру "
                          f"[{p_lo:g}; {p_hi:g}]")
                    + f" (миграция known_constant={pconst:g}); версия схемы "
                      f"поднята, база опытов цела.")
            except (ValueError, KeyError, RuntimeError) as exc:
                st.error(str(exc))

        # --- добавить компонент смеси: объявленный ИЛИ НОВЫЙ (iter94) ---
        st.markdown("**➕ Добавить компонент смеси** (грань симплекса C=0)")
        st.caption(
            "Новый компонент дописывается в КОНЕЦ состава; старые точки "
            "мигрируют на грань симплекса C=0 — единственное значение, при "
            "котором Σ сходится (A+B+0 = A+B). Измеренные опыты сохраняются.")
        mc = st.columns([3, 2, 2, 2])
        mv = mc[0].text_input("имя компонента",
                              value=(hidden_mix[0] if hidden_mix else ""),
                              key="camp_ev_mix",
                              help=f"объявлены, но не в игре: {hidden_mix}"
                                   if hidden_mix else
                                   "все объявленные компоненты уже в игре — "
                                   "введите новое имя")
        m_lo = mc[1].number_input("нижняя доля", value=0.0, step=0.01,
                                  key="camp_ev_mix_lo")
        m_hi = mc[2].number_input("верхняя доля", value=1.0, step=0.01,
                                  key="camp_ev_mix_hi")
        if mc[3].button("➕ Добавить компонент", key="camp_ev_mix_btn"):
            try:
                nm = str(mv).strip()
                if not nm:
                    raise ValueError("Задайте имя компонента.")
                known = nm in set(full_mix)
                ctrl.add_mixture_component(
                    nm, lower=None if known else float(m_lo),
                    upper=None if known else float(m_hi))
                st.success(
                    (f"Компонент «{nm}» раскрыт" if known
                     else f"Компонент «{nm}» ОБЪЯВЛЕН и введён в состав "
                          f"[{m_lo:g}; {m_hi:g}]")
                    + " (миграция known_constant(0.0), грань симплекса); "
                      "версия поднята, база опытов цела.")
            except (ValueError, KeyError, RuntimeError) as exc:
                st.error(str(exc))

        # --- ввести новый отклик ---
        st.markdown("**➕ Ввести новый отклик** (у старых точек Y=MISSING)")
        rc = st.columns([3, 2])
        new_resp = rc[0].text_input("имя отклика", value="", key="camp_ev_resp")
        if rc[1].button("➕ Добавить отклик", key="camp_ev_resp_btn"):
            try:
                from ..core.schema import ResponseSpec
                if not new_resp.strip():
                    raise ValueError("Задайте имя отклика.")
                out = ctrl.add_response(ResponseSpec(name=new_resp.strip()))
                # iter99: отклик вошёл и в схему, и в измерительный контур
                # (столбец Y, лист «Отклики», ветки) — говорим об этом прямо.
                st.success(
                    f"Отклик «{new_resp.strip()}» введён (версия схемы "
                    f"{out.version}); у {len(ctrl.runner.points)} снятых точек "
                    f"значение «не измерено» с причиной, столбец появился в "
                    f"листе «Отклики» — его можно мерить на новых точках и "
                    f"ставить целью ветки (§13.7).")
            except (ValueError, KeyError, TypeError, RuntimeError) as exc:
                st.error(str(exc))

        # --- подвинуть границы (region-move, без bump) ---
        st.markdown("**↔ Подвинуть границы области** (relax/restrict, без bump)")
        bc = st.columns([2, 2, 2, 2])
        axes = cur_mix + cur_proc
        mv_ax = bc[0].selectbox("ось", axes, key="camp_ev_bound_ax")
        mv_lo = bc[1].number_input("нижняя", value=0.0, step=0.05,
                                   key="camp_ev_bound_lo")
        mv_hi = bc[2].number_input("верхняя", value=1.0, step=0.05,
                                   key="camp_ev_bound_hi")
        mv_intent = bc[3].selectbox("намерение", ["relax", "restrict"],
                                    key="camp_ev_bound_intent")
        # iter94: «убрать компонент» — это ДЕАКТИВАЦИЯ, а не удаление из схемы.
        # Удаление обесценило бы базу: migrate_point для удалённого компонента
        # возвращает None, то есть каждая старая точка стала бы негодной.
        st.caption(
            "«Выключить из поиска» = зажать ось в точку: компонент/режим "
            "перестаёт варьироваться в планах и не получает влияния в анализе, "
            "но измеренные точки ОСТАЮТСЯ в истории и вернутся в работу при "
            "обратном расширении границ. Удаления из схемы нет намеренно — оно "
            "сделало бы негодной каждую снятую точку.")
        dz = st.columns([3, 2, 3])
        off_val = dz[0].number_input(
            "значение, на котором фиксируем", value=0.0, step=0.01,
            key="camp_ev_off_val",
            help="Для компонента смеси — 0 (грань симплекса). Для процесс-оси — "
                 "рабочее значение в реальных единицах.")
        # iter102: незафиксированный план (setup_seed_X) хранит process-код под
        # границы момента генерации. Движение process-границы обязано
        # перекодировать его с сохранением ФИЗИКИ режима — иначе таблица
        # навески молча покажет другие T, чем напечатаны в наряде.
        if st.session_state.get("setup_seed_X") is not None \
                and mv_ax in cur_proc:
            st.info(
                "В сессии есть НЕЗАФИКСИРОВАННЫЙ стартовый план: при движении "
                f"границ «{mv_ax}» его строки будут перекодированы так, чтобы "
                "физический режим (реальные единицы) остался прежним; строки, "
                "вышедшие за новые границы, будут посчитаны и показаны.")

        def _recode_pending_plan() -> None:
            Xp = st.session_state.get("setup_seed_X")
            if Xp is None:
                return
            saved = st.session_state.get("setup_seed_proc_bounds")
            Xn, n_out = recode_seed_plan(Xp, saved, ctrl.runner)
            st.session_state["setup_seed_X"] = Xn
            st.session_state["setup_seed_proc_bounds"] = process_bounds_of(
                ctrl.runner)
            for k in ("setup_seed_df", "setup_seed_df_sig"):
                st.session_state.pop(k, None)
            if n_out:
                st.warning(
                    f"У {n_out} строк незафиксированного плана режим лежит "
                    "ВНЕ новых границ (код вне [0,1]); физика сохранена, "
                    "решение по ним — за вами (расширить границы назад или "
                    "снять строки).")

        if dz[1].button("⏸ Выключить из поиска", key="camp_ev_off_btn"):
            try:
                _pb_before = process_bounds_of(ctrl.runner)
                if st.session_state.get("setup_seed_X") is not None \
                        and "setup_seed_proc_bounds" not in st.session_state:
                    st.session_state["setup_seed_proc_bounds"] = _pb_before
                ctrl.deactivate_variable(mv_ax, value=float(off_val))
                _recode_pending_plan()
                st.success(
                    f"«{mv_ax}» выключен(а) из поиска: зафиксирован(а) на "
                    f"{off_val:g}. Версия схемы не менялась (region-move), "
                    f"история опытов цела — вернуть можно движением границ.")
            except (ValueError, KeyError, RuntimeError) as exc:
                st.error(str(exc))
        if st.button("↔ Применить движение границ", key="camp_ev_bound_btn"):
            try:
                _pb_before = process_bounds_of(ctrl.runner)
                if st.session_state.get("setup_seed_X") is not None \
                        and "setup_seed_proc_bounds" not in st.session_state:
                    st.session_state["setup_seed_proc_bounds"] = _pb_before
                if mv_intent == "relax":
                    ctrl.relax_bounds(mv_ax, float(mv_lo), float(mv_hi))
                else:
                    ctrl.restrict_bounds(mv_ax, float(mv_lo), float(mv_hi))
                _recode_pending_plan()
                st.success(f"Границы «{mv_ax}» → [{mv_lo}, {mv_hi}] ({mv_intent}); "
                           "область обновлена (история цела, И-1).")
            except (ValueError, KeyError, RuntimeError) as exc:
                st.error(str(exc))

        # --- iter104 (§16.2.1.5): область обучения моделей по отклику ---
        if runner.points:
            _render_training_scope_block(ctrl)
            _render_response_transforms_block(ctrl)


def _render_response_transforms_block(ctrl: "cv.CampaignController") -> None:
    """iter112 (Блок 4 / iter111): Output Warping — выбор y_transform и CV-сравнение."""
    runner = ctrl.runner
    props = list(runner.property_names)
    if not props:
        return

    st.markdown("**📈 Трансформации откликов (Output Warping, iter111)**")
    tdf = response_transforms_dataframe(runner)
    st.caption(
        "Нелинейное преобразование отклика перед обучением GP-суррогата с "
        "точным обращением моментов (15-узловая квадратура Гаусса–Эрмита). "
        "Полезно для тяжёлых хвостов (`log`, `yeo_johnson`) и ограниченных шкал "
        "(`logit` на `[lo, hi]`). CV-сравнение запускается по кнопке (5-fold CV)."
    )
    if not tdf.empty:
        st.dataframe(tdf, width="stretch", hide_index=True)

    c1, c2 = st.columns([2, 2])
    wt_resp = c1.selectbox("Отклик (трансформация)", props, key="camp_ev_wt_resp")
    cur_cfg = runner.response_transform(wt_resp)
    cur_kind = str(cur_cfg.get("kind", "none"))
    kinds = list(TRANSFORM_KIND_LABELS.keys())
    wt_kind = c2.selectbox(
        "Трансформация",
        kinds,
        index=(kinds.index(cur_kind) if cur_kind in kinds else 0),
        format_func=lambda k: TRANSFORM_KIND_LABELS.get(k, k),
        key=f"camp_ev_wt_kind_{wt_resp}",
    )

    extra_params: Dict[str, Any] = {}
    logit_lo = float(cur_cfg.get("lo", 0.0)) if cur_kind == "logit" else 0.0
    logit_hi = float(cur_cfg.get("hi", 100.0)) if cur_kind == "logit" else 100.0
    logit_eps = float(cur_cfg.get("eps", 0.01)) if cur_kind == "logit" else 0.01
    if wt_kind == "logit":
        lc = st.columns(3)
        logit_lo = float(lc[0].number_input(
            "lo (нижняя граница шкалы)", value=logit_lo, step=1.0,
            key=f"camp_ev_wt_lo_{wt_resp}"))
        logit_hi = float(lc[1].number_input(
            "hi (верхняя граница шкалы)", value=logit_hi, step=1.0,
            key=f"camp_ev_wt_hi_{wt_resp}"))
        logit_eps = float(lc[2].number_input(
            "eps (отступ от границ)", min_value=1e-4, max_value=0.24,
            value=logit_eps, step=0.005, format="%.4f",
            key=f"camp_ev_wt_eps_{wt_resp}"))
        extra_params = {"lo": logit_lo, "hi": logit_hi, "eps": logit_eps}

    bc1, bc2, bc3 = st.columns([1.2, 1.4, 1.4])
    if bc1.button("💾 Применить трансформацию", key="camp_ev_wt_apply"):
        try:
            with st.spinner(f"Переобучение модели «{wt_resp}» ({wt_kind})…"):
                out = ctrl.set_response_transform(wt_resp, wt_kind, **extra_params)
            _invalidate_branch_caches()
            _flash(
                f"«{wt_resp}»: трансформация "
                f"{format_transform_spec(out['before'])} → "
                f"{format_transform_spec(out['after'])}; модель переобучена.")
            st.rerun()
        except (ValueError, KeyError, RuntimeError) as exc:
            st.error(str(exc))

    inc_logit_cv = bc2.checkbox(
        "Включить logit в CV", value=(wt_kind == "logit" or cur_kind == "logit"),
        key=f"camp_ev_wt_cv_logit_{wt_resp}",
        help="Добавит logit(lo, hi, eps) к стандартному набору none / log / yeo_johnson.")
    if bc3.button("🔍 Сравнить по 5-fold CV", key="camp_ev_wt_cv_btn"):
        try:
            cands: Optional[List[Any]] = None
            if inc_logit_cv:
                # Берём стандартные кандидаты + указанный logit
                i_p = runner.prop_index[wt_resp]
                y_col = runner.Y[:, i_p] if runner.Y is not None and len(runner.Y) else np.array([])
                y_fin = y_col[np.isfinite(y_col)]
                cands = ["none"]
                if y_fin.size > 0 and float(np.min(y_fin)) > 0.0:
                    cands.append("log")
                cands.append("yeo_johnson")
                cands.append({"kind": "logit", "lo": logit_lo, "hi": logit_hi, "eps": logit_eps})
            with st.spinner(f"Честная 5-fold CV трансформаций для «{wt_resp}»…"):
                rows = ctrl.compare_response_transforms(
                    wt_resp, candidates=cands, n_splits=5, seed=0)
            st.session_state["camp_ev_wt_cv_out"] = {"response": wt_resp, "rows": rows}
        except (ValueError, KeyError, RuntimeError) as exc:
            st.session_state.pop("camp_ev_wt_cv_out", None)
            st.error(str(exc))

    cv_out = st.session_state.get("camp_ev_wt_cv_out")
    if cv_out and cv_out.get("response") == wt_resp:
        df_cmp = transform_comparison_dataframe(cv_out["rows"])
        st.caption(f"5-fold CV сравнение для «{wt_resp}» (выше R², ниже RMSE/NLPD, cov95 ≈ 0.90–0.95):")
        st.dataframe(df_cmp, width="stretch", hide_index=True)


def _render_training_scope_block(ctrl: "cv.CampaignController") -> None:
    """iter104: ОБЛАСТЬ ОБУЧЕНИЯ суррогата по отклику + LOO-подсказка.

    После сужения области точки за границей выпадают из активного пула и из
    обучения моделей. Здесь технолог решает по каждому отклику, учить ли
    модель на всей истории (та же физика снаружи — польза на кромке) или на
    активной области (снаружи другой режим — чужие точки искривят модель).
    Подсказка — read-only LOO на активных точках
    (:meth:`CampaignController.training_scope_diagnostics`), считается по
    кнопке (две модели на отклик — не бесплатно). Мутация — по кнопке (A0.6).
    """
    runner = ctrl.runner
    props = list(runner.property_names)
    st.markdown("**🧠 Область обучения моделей свойств** (после сужения "
                "области, §16.2.1.5)")
    scopes = runner.training_scopes()
    n_out = len(runner.points) - len(runner._migrated_points())
    st.caption(
        f"Точек вне текущей области: {n_out} из {len(runner.points)}. "
        "«Активная область» — модель учится только на точках внутри границ "
        "(как прежде); «вся история» — и на точках снаружи. История помогает, "
        "если снаружи та же физика (сужение — область интереса), и вредит, "
        "если снаружи другой режим (сырьё, оборудование, температура). "
        "Гейт-отклик учится на истории всегда (объявление гейта). "
        "Сейчас на истории: "
        + (", ".join(n for n, s in scopes.items() if s == SCOPE_HISTORY)
           or "никто") + ".")
    tc = st.columns([2, 2, 1, 1])
    ts_resp = tc[0].selectbox("Отклик", props, key="camp_ev_scope_resp")
    scope_labels = {SCOPE_ACTIVE: "активная область", SCOPE_HISTORY: "вся история"}
    now = scopes.get(ts_resp, SCOPE_ACTIVE)
    ts_scope_label = tc[1].selectbox(
        "Область обучения", list(scope_labels.values()),
        index=list(scope_labels).index(now), key="camp_ev_scope_val")
    ts_scope = [k for k, v in scope_labels.items() if v == ts_scope_label][0]
    if tc[2].button("Применить", key="camp_ev_scope_set"):
        try:
            out = ctrl.set_training_scope(ts_resp, ts_scope)
            cov = out.get("coverage") or {}
            st.success(
                f"«{ts_resp}»: область обучения "
                f"{scope_labels[out['scope_before']]} → "
                f"{scope_labels[out['scope_after']]}; модель переобучена на "
                f"{cov.get('n_train', 0)} из {cov.get('n_base', 0)} опытов.")
        except (ValueError, KeyError, RuntimeError) as exc:
            st.error(str(exc))
    if tc[3].button("LOO-проверка", key="camp_ev_scope_diag",
                    help="Сравнить две модели отклика (актив vs история) "
                         "leave-one-out на активных точках. Считается по "
                         "кнопке — две модели."):
        try:
            with st.spinner("LOO: две модели отклика…"):
                diag = ctrl.training_scope_diagnostics(ts_resp)
            st.session_state["camp_ev_scope_diag_out"] = diag
        except (ValueError, KeyError, RuntimeError) as exc:
            st.session_state.pop("camp_ev_scope_diag_out", None)
            st.error(str(exc))
    diag = st.session_state.get("camp_ev_scope_diag_out")
    if diag and diag.get("response") == ts_resp:
        helps = diag.get("history_helps")
        (st.info if helps is None else (st.success if helps else st.warning))(
            training_scope_caption(diag))


def render_screening_analysis(ctrl: "cv.CampaignController") -> None:
    """M3-минималка (UI): интерпретируемый анализ скрининга после измеренного seed.

    Показывает «что дали опыты» ДО построения веток: (1) сводную матрицу влияний
    «компонент × свойство» (ARD-важность 0…1) и (2) детальный разбор выбранного
    свойства — Scheffé-quadratic по составу: R²/adj-R²/RMSE/q_eff, коэффициенты,
    ANOVA, значимые термы и bar-chart важности компонентов. Анализ — ТОЛЬКО по
    составу (mixture-only, объём минималки); физика в целом остаётся за общими
    GP-суррогатами (канон §5/§12). Дорогие ARD-фиты считаются ТОЛЬКО по кнопке
    (A0.6), результат кешируется в session_state; вся математика — в чистом слое
    :mod:`campaign_screening` (тестируется без Streamlit).
    """
    runner = ctrl.runner
    props = list(runner.property_names)
    with st.expander("📊 Влияние компонентов на свойства "
                     "(модель Шеффе + оценка важности)"):
        st.caption(
            "Сводка сразу после измеренного стартового плана: какой компонент на "
            "какое свойство влияет (важность 0…1) и насколько квадратичная "
            "модель Шеффе по составу объясняет данные (R²). Процесс здесь не "
            "участвует — его учитывают общие модели свойств (GP). Расчёт идёт "
            "по кнопке: он длительный.")

        # --- сводная матрица влияний (главный итог скрининга) ---
        if st.button("📊 Рассчитать матрицу влияний (компонент × свойство)",
                     key="camp_m3_overview_btn"):
            with st.spinner("Оценка важности компонентов по каждому свойству…"):
                try:
                    st.session_state["camp_m3_matrix"] = csx.influence_matrix(
                        runner, n_restarts=4, seed=0)
                except (ValueError, KeyError, RuntimeError) as exc:
                    st.session_state.pop("camp_m3_matrix", None)
                    st.error(f"Не удалось построить матрицу влияний: {exc}")
        mat = st.session_state.get("camp_m3_matrix")
        if mat is not None:
            st.caption("Важность компонентов (0…1; максимум по свойству = 1) "
                       "— чем ближе к 1, тем сильнее компонент влияет на свойство:")
            st.dataframe(mat, width="stretch")

        # --- детальный разбор одного свойства ---
        st.markdown("**🔬 Разбор свойства (модель Шеффе / линейная модель)**")
        rc1, rc2 = st.columns([2, 1])
        prop = rc1.selectbox("Свойство", props, key="camp_m3_prop")
        m3_model = rc2.selectbox(
            "Модель", ["auto", "linear", "quadratic", "linear + процесс + блок"],
            key="camp_m3_model",
            help="auto: квадратичная Шеффе при n > p, иначе линейная. "
                 "«linear + процесс + блок» включает процесс-оси и партии.")
        if st.button("🔬 Разобрать свойство (модель + ANOVA + важность)",
                     key="camp_m3_fit_btn"):
            with st.spinner(f"Подгонка модели и оценка важности для «{prop}»…"):
                try:
                    if m3_model == "linear + процесс + блок":
                        st.session_state["camp_m3_report"] = csx.linear_full_screening(
                            runner, prop, include_process=True, include_block=True)
                    else:
                        st.session_state["camp_m3_report"] = csx.screening_report(
                            runner, prop, model=m3_model, n_restarts=4, seed=0)
                except (ValueError, KeyError, RuntimeError) as exc:
                    st.session_state.pop("camp_m3_report", None)
                    st.error(f"Не удалось разобрать свойство: {exc}")
        rep = st.session_state.get("camp_m3_report")
        if rep is not None and rep.get("property") in props:
            s = rep["summary"]
            mc = st.columns(4)
            mc[0].metric("R²", f"{s['r2']:.3f}")
            adj = s.get("adj_r2")
            mc[1].metric("adj-R²",
                         f"{adj:.3f}" if isinstance(adj, (int, float)) else "—")
            mc[2].metric("RMSE", f"{s['rmse']:.3g}")
            mc[3].metric("q_eff" if "q_eff" in rep else "df_resid",
                         rep.get("q_eff", s.get("df_resid", "—")))
            if s.get("underdetermined"):
                st.warning("Опытов меньше, чем коэффициентов модели (n < p): "
                           "R² в этом случае вводит в заблуждение — переключите "
                           "модель на «linear» или «linear + процесс + блок».")
            st.caption(f"Свойство «{rep['property']}» — коэффициенты ({rep['model']}):")
            st.dataframe(pd.DataFrame(rep["coefficients"]),
                         width="stretch", hide_index=True)
            if "anova" in rep:
                st.caption("ANOVA (значимость регрессии в целом, F-тест):")
                st.dataframe(pd.DataFrame(rep["anova"]),
                             width="stretch", hide_index=True)
            if "component_ranking" in rep:
                rank = pd.DataFrame(rep["component_ranking"])
                if not rank.empty and "importance" in rank.columns:
                    st.caption("Важность компонентов (0…1):")
                    st.bar_chart(rank.set_index("component")["importance"])
            st.caption(f"Значимых термов (p < {rep['alpha']}): "
                       f"{rep['n_significant']}.")
            if rep["n_significant"]:
                st.dataframe(pd.DataFrame(rep["significant_terms"]),
                             width="stretch", hide_index=True)

    _render_correlation_analysis(runner)


def _render_correlation_analysis(runner) -> None:
    """iter107/113: интерактивные матрицы корреляций и взаимодействия 1..4 порядка."""
    from . import campaign_viz as cviz

    if getattr(runner, "X", None) is None or len(runner.X) < 3:
        return

    with st.expander("🔥 Матрицы корреляций и взаимодействия 1..4 порядка",
                     expanded=True):
        phr_avail = cviz.can_use_phr_scale(runner)
        c1, c2, c3 = st.columns([1.2, 1.3, 1.0])
        method = c1.radio(
            "Метод корреляции", ["pearson", "spearman"],
            format_func=lambda m: (
                "Пирсон (линейная)" if m == "pearson" else "Спирмен (ранговая)"),
            horizontal=True, key="camp_corr_method")
        if phr_avail:
            mix_scale = c2.radio(
                "Шкала смеси", ["phr", "fraction"],
                format_func=lambda s: (
                    "phr (на 100 ч. базы)" if s == "phr" else "Массовые доли"),
                horizontal=True, key="camp_corr_mix_scale")
        else:
            mix_scale = "fraction"
            c2.caption("Шкала смеси: массовые доли (phr-спека не задана)")
        inc_block = c3.checkbox(
            "Включать «Блок» в матрицу факторов", value=True,
            key="camp_corr_inc_block")

        scale_label = "phr" if mix_scale == "phr" else "доли"

        try:
            df_fac_all, eff_scale, dropped_consts = cviz.extract_factor_table(
                runner, include_block=inc_block, mixture_scale=mix_scale,
                drop_constants=True)
            all_factors = list(df_fac_all.columns)
        except (ValueError, KeyError) as exc:
            st.warning(f"Факторы недоступны: {exc}")
            return

        if dropped_consts:
            unit = " phr" if eff_scale == "phr" else ""
            const_txt = ", ".join(f"{nm} = {val:.4g}{unit}" for nm, val in dropped_consts)
            st.info(
                f"Исключены константные факторы в шкале «{scale_label}»: {const_txt}."
            )

        try:
            res_fr = cviz.correlation_matrix_factors_responses(
                runner, method=method, include_block=inc_block,
                mixture_scale=mix_scale)
            if not res_fr.corr.empty:
                fig_fr = cviz.make_correlation_heatmap(
                    res_fr,
                    title=(
                        f"Корреляции: факторы ({scale_label}) × отклики "
                        f"({method}; * p < 0.05)"
                    ))
                st.plotly_chart(fig_fr, width="stretch")
        except (ValueError, KeyError) as exc:
            st.warning(f"Матрица факторы × отклики недоступна: {exc}")

        try:
            res_rr = cviz.correlation_matrix_responses(runner, method=method)
            if len(res_rr.corr.columns) >= 2:
                fig_rr = cviz.make_correlation_heatmap(
                    res_rr,
                    title=f"Корреляции: отклики × отклики ({method}; * p < 0.05)")
                st.plotly_chart(fig_rr, width="stretch")
        except (ValueError, KeyError) as exc:
            st.warning(f"Матрица отклики × отклики недоступна: {exc}")

        st.markdown("**🧩 Матрица корреляций до 4-х факторов (термы 1..4 порядка × отклики)**")
        measured_props = [
            p for p in runner.property_names
            if int(np.isfinite(runner.Y[:, runner.prop_index[p]]).sum()) >= 4
        ]
        if not measured_props:
            st.caption("Нет откликов с ≥ 4 измерениями для анализа взаимодействий.")
            return

        hm1, hm2, hm3, hm4 = st.columns([1, 1, 1, 1])
        hm_max_deg = hm1.slider(
            "Макс. порядок (матрица)", min_value=1, max_value=4, value=4,
            step=1, key="camp_corr_ho_max_deg")
        hm_min_deg = hm2.slider(
            "Мин. порядок (матрица)", min_value=1, max_value=int(hm_max_deg),
            value=1, step=1, key="camp_corr_ho_min_deg")
        hm_top_terms = hm3.number_input(
            "Показать топ-термов", min_value=5, max_value=100, value=35,
            step=5, key="camp_corr_ho_top_terms")
        hm_preset_k = hm4.number_input(
            "Авто-факторов", min_value=2, max_value=min(10, max(2, len(all_factors))),
            value=min(6, max(2, len(all_factors))), step=1,
            key="camp_corr_ho_preset_k")

        # Пресет по умолчанию — топ-K факторов по среднему |r| 1-го порядка
        default_ho_facs = all_factors[:int(hm_preset_k)]
        try:
            _bfr = cviz.correlation_matrix_factors_responses(
                runner, method=method, include_block=inc_block,
                responses=measured_props, drop_empty_responses=False,
                mixture_scale=mix_scale)
            _sc = _bfr.corr.abs().mean(axis=1, skipna=True).dropna().sort_values(ascending=False)
            if not _sc.empty:
                default_ho_facs = list(_sc.index[:int(hm_preset_k)])
        except (ValueError, KeyError):
            pass

        hm_facs = st.multiselect(
            "Факторы для матрицы 1..4 порядка (до 4-х в произведении; ≤ 8 факторов для 4-го порядка)",
            options=all_factors,
            default=[f for f in default_ho_facs if f in all_factors],
            key=f"camp_corr_ho_facs_{int(hm_preset_k)}_{int(inc_block)}_{mix_scale}",
        )
        hm_resps = st.multiselect(
            "Отклики (столбцы матрицы; пусто = все измеренные)",
            options=measured_props,
            default=[],
            key="camp_corr_ho_resps",
        )
        if hm_facs:
            try:
                res_ho = cviz.correlation_matrix_higher_order(
                    runner,
                    factors=hm_facs,
                    max_degree=int(hm_max_deg),
                    min_degree=int(hm_min_deg),
                    method=method,
                    responses=(hm_resps or measured_props),
                    include_block=inc_block,
                    top_terms=int(hm_top_terms),
                    mixture_scale=mix_scale,
                )
                if not res_ho.corr.empty:
                    fig_ho = cviz.make_correlation_heatmap(
                        res_ho,
                        title=(
                            f"Матрица корреляций термов ({int(hm_min_deg)}..{int(hm_max_deg)} "
                            f"порядок, {scale_label}) × отклики ({method}; * p < 0.05)"
                        ),
                    )
                    st.plotly_chart(fig_ho, width="stretch")
                else:
                    st.caption("Нет невырожденных термов для выбранных факторов.")
            except (ValueError, KeyError) as exc:
                st.warning(str(exc))

        st.markdown("**🎯 Детальный разбор взаимодействий 1..4 порядка для одного отклика**")
        ic1, ic2, ic3 = st.columns([2, 1, 1])
        resp_pick = ic1.selectbox("Отклик", measured_props, key="camp_inter_resp")
        max_deg = ic2.slider(
            "Макс. порядок", min_value=1, max_value=4, value=4, step=1,
            key="camp_inter_deg")
        preset_k = ic3.number_input(
            "Топ-K факторов (пресет)", min_value=2, max_value=12, value=8,
            step=1, key="camp_inter_topk")

        default_facs = cviz.top_factors_by_first_order(
            runner, resp_pick, k=int(preset_k), method=method,
            include_block=inc_block, mixture_scale=mix_scale)
        chosen_facs = st.multiselect(
            "Факторы (по умолчанию топ-K по 1-му порядку; ≤ 10 для 4-го порядка)",
            options=all_factors,
            default=[f for f in default_facs if f in all_factors],
            key=f"camp_inter_facs_{resp_pick}_{int(preset_k)}_{mix_scale}",
        )
        st.caption(
            "⚠️ Множественное тестирование: при большом числе комбинаций "
            "высокие корреляции возникают случайно. Ориентируйтесь на "
            "q-value (FDR Беньямини–Хохберга), а не только на сырой p-value.")
        if chosen_facs:
            try:
                df_int = cviz.higher_order_correlations(
                    runner, resp_pick, factors=chosen_facs,
                    max_degree=int(max_deg), method=method,
                    include_block=inc_block, top_k=50,
                    mixture_scale=mix_scale)
                if not df_int.empty:
                    fig_bar = cviz.make_interactions_bar_chart(
                        df_int, response=resp_pick, method=method, top_n=25)
                    st.plotly_chart(fig_bar, width="stretch")
                    st.dataframe(df_int, width="stretch", hide_index=True)
                else:
                    st.caption("Нет невырожденных термов для выбранных факторов.")
            except (ValueError, KeyError) as exc:
                st.warning(str(exc))

    if hasattr(runner, "block_effects_report"):
        brep = [r for r in runner.block_effects_report() if r["n_blocks"] >= 2]
        if brep:
            with st.expander("🧱 Блок-эффекты в GP-суррогатах (по партиям)"):
                st.caption(
                    "Оценённые аддитивные сдвиги партий (sum-to-zero) и F-тест "
                    "их значимости. Прогноз моделей по умолчанию очищен от сдвига "
                    "конкретного оператора/партии.")
                bdf = pd.DataFrame([
                    {
                        "свойство": r["property"],
                        "n": r["n_train"],
                        "блоков": r["n_blocks"],
                        "размах сдвига": round(r["effect_span"], 4),
                        "F": (round(r["f_stat"], 2) if r["f_stat"] is not None else None),
                        "p-value": (round(r["p_value"], 5) if r["p_value"] is not None else None),
                        "значим (p<0.05)": r["significant_005"],
                    }
                    for r in brep
                ])
                st.dataframe(bdf, width="stretch", hide_index=True)


def _tab_row(keys: Sequence[str], labels: Mapping[str, str], current: str, *,
             key_prefix: str) -> str:
    """Ряд закладок (эскиз iter69) → ключ, который выбрал человек.

    Закладки нарисованы КНОПКАМИ в ряд, а не ``segmented_control``/``radio``,
    по двум причинам. Во-первых, состояние виджета с ключом переживает
    перерисовку и «залипает»: если закладка стала недоступна (проект пересобран,
    точки исчезли), виджет продолжал бы возвращать её, споря с логикой
    доступности. Кнопка же — событие, а истина о выбранной закладке хранится
    там, где решается: в ``session_state`` рабочей области. Во-вторых,
    ``segmented_control`` появился в Streamlit 1.40, а в ``requirements.txt``
    заявлен минимум 1.28 — кнопки работают везде.

    Активная закладка выделена ``type="primary"``; возвращается КЛЮЧ (подписи
    человеческие и меняются).
    """
    opts = [str(k) for k in keys]
    if not opts:
        return ""
    picked = str(current) if str(current) in opts else opts[0]
    cols = st.columns(len(opts))
    for i, k in enumerate(opts):
        if cols[i].button(labels.get(k, k), key=f"{key_prefix}_{k}",
                          type=("primary" if k == picked else "secondary"),
                          width="stretch"):
            picked = k
    return picked


def _branch_tabs(bids: Sequence[str], labels: Mapping[str, str],
                 current: str) -> str:
    """Второй ряд закладок — ВЕТКИ проекта (зелёный ряд на эскизе)."""
    return _tab_row(bids, labels, current, key_prefix="camp_branch_tab")


def render_workspace(ctrl: Optional["cv.CampaignController"], *,
                     overview_renderer: Optional[Any] = None,
                     project_renderer: Optional[Any] = None) -> None:
    """Закладки рабочей области + содержимое активной закладки (iter69).

    Ряд закладок и подпись состояния рисуются ПЕРВЫМИ — над содержимым, чтобы
    закладки были видны сразу при входе на экран.

    iter88 (запрос технолога): содержимое активной закладки БОЛЬШЕ не запирается
    в окно фиксированной высоты. iter69 обёртывал его в
    ``st.container(height=WORKSPACE_HEIGHT)``, чтобы ответ ассистента не двигал
    таблицу, но длинные панели (форма сетапа на 18 компонентов, план на 135
    опытов, рабочий стол ветки) приходилось читать через щель 760 px, имея рядом
    ещё и внешний скролл. Теперь рабочая область — обычная страница с одним
    скроллом; аргументы контейнера считает чистая
    :func:`workspace.workspace_box_kwargs` (там же переключатель обратно).

    Логика доступности закладок — чистая (:func:`workspace.tab_states`), здесь
    только показ и роутинг.
    """
    runner = getattr(ctrl, "runner", None) if ctrl is not None else None
    n_points = len(runner.points) if runner is not None else 0
    n_branches = len(getattr(runner, "branches", {}) or {}) if runner else 0
    states = wsx.tab_states(has_project=ctrl is not None, n_points=n_points,
                            n_branches=n_branches)
    labels = {s.key: s.title for s in states}
    ok = [s.key for s in states if s.enabled]

    # Смена фазы проекта (собрали / измерили seed / создали ветку) открывает
    # следующий шаг сама: иначе человек, нажавший «Построить проект» с закладки
    # «Обзор», остался бы на обзоре и решил, что кнопка не сработала.
    decision = wsx.decide_tab(st.session_state.get("ws_tab"),
                              prev_phase=st.session_state.get("ws_phase"),
                              has_project=ctrl is not None,
                              n_points=n_points, n_branches=n_branches)
    active = decision.key
    st.session_state["ws_phase"] = decision.phase
    st.session_state["ws_tab"] = active
    if decision.notice:
        # A0.6: переключение закладки не должно быть молчаливым.
        st.info(decision.notice)
    picked = _tab_row(ok, labels, active, key_prefix="ws_tab")
    if picked != active:
        st.session_state["ws_tab"] = picked
        st.rerun()

    off = [s for s in states if not s.enabled]
    if off:
        st.caption("Пока недоступно: "
                   + "; ".join(f"{s.title} — {s.why}" for s in off))

    tab = wsx.TABS_BY_KEY.get(active)
    if tab is not None and tab.blurb:
        st.caption(tab.blurb)

    box = st.container(**wsx.workspace_box_kwargs(
        supports_height=_supports_container_height()))
    with box:
        _render_workspace_body(ctrl, active,
                               overview_renderer=overview_renderer,
                               project_renderer=project_renderer)


def _supports_container_height() -> bool:
    """Умеет ли установленный Streamlit контейнер ФИКСИРОВАННОЙ высоты.

    ``st.container(height=…)`` появился в 1.29. При текущем
    :data:`workspace.WORKSPACE_SCROLL` = ``False`` (iter88) высота не передаётся
    вообще, и ответ этой проверки ни на что не влияет; она нужна, чтобы возврат
    к окну iter69 (флаг в ``True``) не падал на старом Streamlit.
    """
    try:
        import inspect
        return "height" in inspect.signature(st.container).parameters
    except (TypeError, ValueError):  # pragma: no cover — экзотические сборки
        return False


def _render_workspace_body(ctrl: Optional["cv.CampaignController"], key: str, *,
                           overview_renderer: Optional[Any] = None,
                           project_renderer: Optional[Any] = None) -> None:
    """Содержимое активной закладки. Один вход — один шаг потока §17."""
    if key == "overview":
        if overview_renderer is not None:
            overview_renderer()
        else:
            st.caption("Обзор ассистента подключается приложением "
                       "(`streamlit_app`) — здесь он не задан.")
        return
    if key == "start":
        # iter72: «Старт» работает и БЕЗ собранного проекта — здесь он
        # собирается (сетап) и открывается (панель «📁 Проект»).
        render_start_panel(ctrl, project_renderer=project_renderer)
        return
    if ctrl is None:
        st.info("Соберите проект на закладке «🌱 Старт» (форма «🆕 Новый "
                "проект») или создайте демо-проект — кнопка «🧪 Демо» в "
                "заголовке (тестовый симулятор {A,B,C}×{T,P}).")
        return
    if key == "base":
        publish_ui_focus("base")
        render_base_panel(ctrl)
    elif key == "branches":
        render_branches_panel(ctrl)
    elif key == "screening":
        publish_ui_focus("screening")
        render_screening_analysis(ctrl)
    elif key == "evolution":
        publish_ui_focus("evolution")
        render_schema_evolution(ctrl)
    else:  # pragma: no cover — resolve_tab не отдаёт неизвестных ключей
        st.warning(f"Закладка «{key}» не реализована.")


def render_campaign(*, overview_renderer: Optional[Any] = None,
                    project_renderer: Optional[Any] = None) -> None:
    """Рабочая область проекта (iter69): шапка + ЗАКЛАДКИ вместо простыни.

    Раньше все шаги потока §17 рисовались друг под другом одной страницей, и
    рабочая область делила скролл документа с диалогом ассистента: любой ответ
    уводил экран, а таблицу приходилось искать заново. Теперь шаги разложены по
    закладкам (:mod:`src.apps.workspace`), видна ровно одна, и она живёт в
    контейнере фиксированной высоты со СВОИМ скроллом.

    ``overview_renderer`` — функция показа закладки «🤖 Обзор» (чат-обзор
    кампании из ``streamlit_app``). ``project_renderer`` — панель «📁 Проект»
    (сохранить/загрузить/удалить) для закладки «🌱 Старт» (iter72: сайдбар
    упразднён). Оба передаются аргументами, чтобы поток не импортировал
    приложение (иначе получился бы цикл импорта).
    """
    # UX: демо-кнопки — компактно в ЗАГОЛОВКЕ (popover справа от подзаголовка;
    # для старых Streamlit без st.popover — фолбэк-экспандер), а не отдельным
    # широким блоком посреди страницы.
    hdr = st.columns([5, 1])
    hdr[0].subheader("🧬 Рабочая область проекта")
    _ctrl_now = get_campaign_controller()
    with hdr[1]:
        if hasattr(st, "popover"):
            _demo_box = st.popover("🧪 Демо")
        else:  # pragma: no cover — старые Streamlit без st.popover
            _demo_box = st.expander("🧪 Демо", expanded=_ctrl_now is None)

    # P0: уведомления мутаций (переживают st.rerun) — показ в начале прогона.
    _show_flashes()

    # P0: демо-проект — с явным подтверждением, если кампания уже есть
    # (раньше кнопка молча ЗАТИРАЛА текущую кампанию одним кликом).
    with _demo_box:
        st.caption("Демо-проект (тестовый симулятор {A,B,C}×{T,P}) — готовый "
                   "проект для знакомства с интерфейсом: заполненная база "
                   "опытов + две контрастные ветки (premium: ρ=PRICE_INPUT, "
                   "канал живой; rho_focus: ρ=OPTIMIZED, канал занулён).")
        if _ctrl_now is not None:
            st.warning("Проект уже есть в сессии: создание демо ЗАМЕНИТ его. "
                       "Несохранённые изменения пропадут — сначала сохраните "
                       "проект (панель «📁 Проект» на закладке «🌱 Старт»).")
            demo_ok = st.checkbox(
                "Понимаю: заменить текущий проект демо-проектом",
                key="camp_create_confirm")
        else:
            demo_ok = True
        if st.button("🧬 Создать / сбросить демо-проект", key="camp_create",
                     disabled=not demo_ok):
            with st.spinner("Сборка демо-проекта (база опытов + 2 ветки)…"):
                runner = build_demo_campaign_runner()
                st.session_state["campaign_ctrl"] = cv.CampaignController(runner)
            _flash("Демо-проект создан: ветки **premium** (ρ=PRICE_INPUT, "
                   "канал живой) и **rho_focus** (ρ=OPTIMIZED, канал занулён).")
            st.rerun()

    ctrl = get_campaign_controller()
    # iter69: рабочая область — ЗАКЛАДКИ в контейнере фиксированной высоты
    # (диалог с ассистентом скроллится отдельно и страницу больше не уводит).
    render_workspace(ctrl, overview_renderer=overview_renderer,
                     project_renderer=project_renderer)


def render_start_panel(ctrl: Optional["cv.CampaignController"], *,
                       project_renderer: Optional[Any] = None) -> None:
    """Закладка «🌱 Старт»: проект (сетап/сохранить/загрузить) + seed.

    iter72: это ВХОД в проект — закладка доступна всегда (сайдбар упразднён,
    эскиз пользователя). Сверху панель «📁 Проект» (``project_renderer`` из
    ``streamlit_app`` — сохранить/загрузить/удалить; аргументом, чтобы поток
    не импортировал приложение), затем форма сетапа «🆕 Новый проект».

    Пока база пуста, seed-цикл — единственный рабочий шаг (§17.4): предложить
    план → внести измеренные Y → зафиксировать. После фиксации закладка
    остаётся справочной: видно сводку настроек движка и что seed уже снят.
    """
    # iter73: СОСТОЯНИЕ ПРОЕКТА — первой строкой, ДО всех экспандеров. Раньше
    # «есть проект или нет» читалось по косвенным признакам: поле «Имя проекта»
    # показывало `my_project` всегда, раскрытость формы сетапа выглядела как
    # «уже заполнял», а единственная явная надпись стояла НИЖЕ длинной формы.
    # Из-за этого человек нажимал «Применить» у ассистента, не зная, что
    # применять некуда (наблюдалось в живой сессии 11.08.2026).
    _runner_now = getattr(ctrl, "runner", None) if ctrl is not None else None
    _status = ai_views.project_status_caption(
        _runner_now, project=str(st.session_state.get("campaign_name", "") or ""))
    (st.success if _runner_now is not None else st.warning)(_status)
    # Подсказка после принятия пакета проекта ассистентом: поля формы заполнены,
    # но проект ещё НЕ собран — молчать об этом нельзя (иначе исходный отказ
    # «нажал, и ничего не изменилось» повторится уже здесь).
    if st.session_state.get("camp_project_pkg_msg"):
        st.info(st.session_state.pop("camp_project_pkg_msg"))

    if project_renderer is not None:
        project_renderer()          # 📁 Проект: сохранить/загрузить/удалить
    render_setup_form()             # 🆕 Новый проект — реальный сетап (§17.4)
    # Кнопка «🏗 Построить проект» живёт ВНУТРИ формы выше и могла только что
    # положить контроллер в session_state — перечитываем, иначе seed-секция
    # появлялась бы лишь со СЛЕДУЮЩЕГО прогона (переданный ctrl снят до формы).
    ctrl = get_campaign_controller()
    if ctrl is None:
        st.info("Проекта в сессии нет: соберите его формой «🆕 Новый проект» "
                "выше, загрузите сохранённый (панель «📁 Проект») или "
                "создайте демо-проект — кнопка «🧪 Демо» в заголовке.")
        return
    runner = ctrl.runner
    # C2: read-only сводка настроек ДЕЙСТВУЮЩЕГО проекта (из движка) — видно,
    # что доли компонентов/границы процесса/отклики подтянулись после загрузки.
    render_project_settings(runner)
    if len(runner.points) == 0:
        render_seed_entry(ctrl)
        return
    st.success(f"Стартовый план измерен: общая база = {len(runner.points)} "
               "точек, модели свойств обучены (И-1). Дальше — закладка "
               "«🌿 Ветки».")
    _blk = base_blocking_caption(runner)
    if _blk:
        st.caption(_blk)
    # iter104 (UI 2.4): ДОБОР ОБЛАСТИ БЕЗ ВЕТКИ — тот же seed-цикл на непустой
    # базе (после сужения области к кромке / раскрытия компонента), с
    # проектным гейтом измеримости. По умолчанию скрыт (штатный путь после
    # seed — ветки); переключатель, а не экспандер: внутри секции свои
    # экспандеры (навеска, границы точки, preflight), а вложенных Streamlit
    # не допускает. Ключ ``ui_*`` — состояние интерфейса, не черновик проекта.
    if st.checkbox("➕ Добор точек области без ветки (после сужения области "
                   "или нового компонента, §16.2.1.4)",
                   key="ui_show_augment"):
        render_seed_entry(ctrl, augment=True)


def render_base_panel(ctrl: "cv.CampaignController") -> None:
    """Закладка «📚 База опытов»: выгрузка, коррекция откликов, ковариаты.

    Всё, что относится к УЖЕ измеренным точкам проекта: Excel-выгрузка общей
    базы (C3, §17.6.1), исправление опечаток ввода откликов (§17.2.1) и
    телеметрия прогона (ковариаты, P3.1). Координаты не редактируются нигде —
    измеренная правда не переписывается (И-1).
    """
    runner = ctrl.runner

    # C3 (§17.6.1): выгрузка ОБЩЕЙ базы опытов кампании в Excel (+ расход сырья).

    with st.expander("⬇️ Выгрузить общую базу опытов в Excel (C3)",
                     expanded=True):
        # iter97: единица массы — параметр проекта, а не константа слоя UI.
        base_mass_unit = mass_unit_of(runner)
        st.caption(
            "Общая база всех измеренных опытов (И-1): № опыта, источник, состав "
            "(доли) + процесс (реальные единицы) и измеренные отклики. Укажите "
            f"размер партии ({base_mass_unit}) — добавится расход каждого "
            "компонента на опыт, чтобы понимать, сколько сырья взвесить "
            "(замечание 7).")
        bc = st.columns([1, 2])
        batch = bc[0].number_input(
            f"Размер партии, {base_mass_unit}/опыт", min_value=0.0, value=0.0,
            step=0.1, key="camp_base_batch",
            help="0 — только состав в долях; >0 — добавит столбцы расхода сырья "
                 f"({base_mass_unit}) = доля компонента × размер партии "
                 "(единица — «Единица массы отвеса» из настроек проекта).")
        batch_kg = (mass_to_kg(float(batch), base_mass_unit)
                    if batch > 0 else None)
        base_df = campaign_base_dataframe(runner, batch_kg=batch_kg)
        st.dataframe(base_df, width="stretch", hide_index=True)
        _blk_txt = base_blocking_caption(runner)
        if _blk_txt:
            st.caption(_blk_txt)
        # iter98: на чём обучена модель каждого свойства (пропуски видны)
        _cov_txt = surrogate_coverage_caption(runner)
        if _cov_txt:
            st.caption(_cov_txt)
        st.download_button(
            "⬇️ Скачать .xlsx",
            data=campaign_base_excel_bytes(runner, batch_kg=batch_kg),
            file_name="campaign_base.xlsx", key="camp_base_dl",
            mime="application/vnd.openxmlformats-officedocument."
                 "spreadsheetml.sheet")

    # iter98: НЕПРОВЕДЁННЫЕ измерения — отдельный список с причинами и
    # операция «пометить как не измерено» (обратная к коррекции опечатки).
    _miss_df = missing_report_dataframe(runner)
    with st.expander(f"🚫 Непроведённые измерения ({len(_miss_df)})"):
        st.caption(
            "Ячейка «н/и (причина)» в базе — измерение НЕ ПРОВОДИЛОСЬ "
            "(например, образец не получен на экструдере: SurfaceQuality "
            "ниже 4, и оптику с бугристой поверхности не снимали). Такие "
            "значения в модель свойства не входят (она учится только на "
            "измеренных точках), а опыт с непроверенной целью не считается "
            "лучшим в ветке. Ничем не подменяются: ноль или «худшее значение» "
            "отравили бы модель (§13.7).")
        if _miss_df.empty:
            st.caption("Непроведённых измерений в базе нет.")
        else:
            st.dataframe(_miss_df, width="stretch", hide_index=True)
        st.markdown("**Пометить измерение как не проведённое**")
        st.caption(
            "Если число внесено по ошибке (например, оптика снята с негодного "
            "образца) — переведите отклик в «не измерено» с причиной. "
            "Координаты и № опыта сохраняются (И-1), модели переобучаются.")
        n_pts = len(getattr(runner, "points", []) or [])
        if n_pts:
            _mu_num = st.number_input("№ опыта", min_value=1,
                                      max_value=n_pts, value=1, step=1,
                                      key="camp_mu_num")
            _mu_props = st.multiselect("Отклики", list(runner.property_names),
                                       key="camp_mu_props")
            _mu_reason = st.text_input(
                "Причина (обязательна)", key="camp_mu_reason",
                placeholder="образец не получен: SurfaceQuality=1")
            if st.button("🚫 Пометить как не измерено", key="camp_mu_apply"):
                try:
                    if not _mu_props:
                        raise ValueError("Выберите хотя бы один отклик.")
                    out = ctrl.mark_unmeasured_point(
                        int(_mu_num) - 1,
                        {p: _mu_reason for p in _mu_props})
                    _invalidate_branch_caches()
                    _flash(f"Опыт №{int(_mu_num)}: отклики "
                           f"{', '.join(out['changed'])} помечены как не "
                           f"измеренные. Модели переобучены, ветки "
                           f"пересчитаны.")
                    st.rerun()
                except (ValueError, KeyError, IndexError, RuntimeError) as exc:
                    st.error(str(exc))

    # iter112 (Блок 3 / iter110): МЯГКОЕ ИСКЛЮЧЕНИЕ ВЫБРОСОВ + ЗАМЕТКИ ТОЧЕК
    _excl_df = excluded_report_dataframe(runner)
    with st.expander(f"🚩 Мягкое исключение выбросов ({len(_excl_df)})"):
        st.caption(
            "В отличие от «не измерено», сырое число в базе НЕ удаляется (И-1) — "
            "помеченная ячейка пропускается при обучении GP, в CV, в корреляциях "
            "и в подсчёте d_best ветки. Исключение обратимо в один клик.")
        if _excl_df.empty:
            st.caption("Исключённых выбросов в базе нет.")
        else:
            st.dataframe(_excl_df, width="stretch", hide_index=True)

        n_pts = len(getattr(runner, "points", []) or [])
        if n_pts:
            st.markdown("**Исключить ячейку как выброс**")
            ex1, ex2 = st.columns([1, 2])
            _ex_num = ex1.number_input(
                "№ опыта", min_value=1, max_value=n_pts, value=1, step=1,
                key="camp_excl_num")
            _ex_resp = ex2.selectbox(
                "Отклик", list(runner.property_names), key="camp_excl_resp")
            _ex_reason = st.text_input(
                "Причина исключения (обязательна)", key="camp_excl_reason",
                placeholder="выброс 3000 (предел прибора)")
            eb1, eb2 = st.columns(2)
            if eb1.button("🚩 Исключить выброс", key="camp_excl_apply"):
                try:
                    out = ctrl.exclude_point_response(
                        int(_ex_num) - 1, str(_ex_resp), str(_ex_reason))
                    _invalidate_branch_caches()
                    _flash(
                        f"Опыт №{int(_ex_num)}, «{_ex_resp}» "
                        f"(сырое={out['raw_value']:g}) мягко исключён из обучения. "
                        f"Модели переобучены, ветки пересчитаны.")
                    st.rerun()
                except (ValueError, KeyError, IndexError, RuntimeError) as exc:
                    st.error(str(exc))
            if not _excl_df.empty and eb2.button(
                "♻️ Вернуть в обучение", key="camp_excl_restore",
                help="Снимает флаг исключения с выбранной пары (№ опыта, отклик)."
            ):
                try:
                    out = ctrl.include_point_response(
                        int(_ex_num) - 1, str(_ex_resp))
                    _invalidate_branch_caches()
                    if out.get("was_excluded"):
                        _flash(
                            f"Опыт №{int(_ex_num)}, «{_ex_resp}» возвращён в "
                            f"обучение. Модели переобучены, ветки пересчитаны.")
                        st.rerun()
                    else:
                        st.info("Эта ячейка не была помечена как выброс.")
                except (ValueError, KeyError, IndexError, RuntimeError) as exc:
                    st.error(str(exc))

    with st.expander("📝 Паспорт точек — заметки оператора и лоты сырья"):
        st.caption(
            "Заметки оператора и снимок партий сырья (`material_lots`) на момент "
            "опыта. Редактирование заметок не трогает координаты, отклики и модели (И-1).")
        notes_df = point_notes_dataframe(runner)
        edited_notes = st.data_editor(
            notes_df, width="stretch", hide_index=True,
            disabled=["№ опыта", "источник", "лоты сырья"],
            key="camp_notes_editor")
        if st.button("💾 Сохранить заметки точек", key="camp_notes_save"):
            try:
                n_upd = 0
                for ridx in range(len(edited_notes)):
                    ov = str(notes_df.iloc[ridx]["заметка"] or "").strip()
                    nv_raw = edited_notes.iloc[ridx]["заметка"]
                    nv = "" if pd.isna(nv_raw) else str(nv_raw).strip()
                    if nv != ov:
                        ctrl.set_point_note(ridx, nv or None)
                        n_upd += 1
                if n_upd:
                    _flash(f"Заметки обновлены у {n_upd} опытов (модели не тронуты).")
                    st.rerun()
                else:
                    st.info("Изменений заметок не обнаружено.")
            except (ValueError, IndexError, RuntimeError) as exc:
                st.error(str(exc))

    # §17.2.1: КОРРЕКЦИЯ ошибки ввода измеренных откликов (правка опечатки Y).
    with st.expander("✏️ Исправить измеренные отклики (коррекция ошибок ввода, "
                     "§17.2.1)"):
        st.caption(
            "Опечатку/ошибку ВВОДА отклика можно исправить: правятся только "
            "значения откликов, состав и «№ опыта» сохраняются (И-1 — история не "
            "урезается и не переупорядочивается). После сохранения модели "
            "свойств переобучаются, ветки пересчитываются. Координаты не "
            "редактируются.")
        props_corr = list(runner.property_names)
        edit_df = measured_responses_editor_df(runner)
        edited_corr = st.data_editor(
            edit_df, width="stretch", hide_index=True,
            disabled=["№ опыта", "источник"], key="camp_correct_editor")
        if st.button("💾 Сохранить исправления откликов", key="camp_correct_save"):
            try:
                n_fixed = 0
                for ridx in range(len(edited_corr)):
                    changes: Dict[str, float] = {}
                    for pn in props_corr:
                        ov = edit_df.iloc[ridx][pn]
                        nv = edited_corr.iloc[ridx][pn]
                        if pd.isna(nv):
                            continue
                        if pd.isna(ov) or not np.isclose(float(ov), float(nv)):
                            changes[pn] = float(nv)
                    if changes:
                        ctrl.correct_measured_point(ridx, changes)
                        n_fixed += 1
                if n_fixed:
                    _invalidate_branch_caches()
                    _flash(f"Исправлено опытов: {n_fixed}. Модели свойств "
                           "переобучены, ветки пересчитаны (И-1).")
                    st.rerun()
                else:
                    st.info("Изменений не обнаружено — редактировать нечего.")
            except (ValueError, KeyError, IndexError, RuntimeError) as exc:
                st.error(str(exc))

    # P3.1: КОВАРИАТЫ базы (телеметрия прогона) — отдельный редактор:
    # значения можно внести/исправить и ПОСЛЕ фиксации точки (телеметрия
    # снимается на прогоне и часто вносится позже откликов лаборатории).
    if list(getattr(runner, "covariate_names", []) or []):
        with st.expander("📈 Условия прогона — дополнительные показания "
                         "(ковариаты, P3.1)"):
            st.caption(
                "Столбцы базы, которые НЕ являются откликами модели: показания "
                "прогона (SME, Die_Pressure, торк…) в модели свойств не входят "
                "и в цели не участвуют, но объясняют, при каких условиях "
                "получена точка. Пустая ячейка = «не снято» (допустимо); при "
                "сохранении модели НЕ переобучаются — координаты и отклики не "
                "меняются (И-1).")
            cov_names_base = list(runner.covariate_names)
            cov_df = covariates_editor_df(runner)
            edited_cov = st.data_editor(
                cov_df, width="stretch", hide_index=True,
                disabled=["№ опыта", "источник"], key="camp_cov_editor")
            if st.button("💾 Сохранить условия прогона", key="camp_cov_save"):
                try:
                    n_upd = 0
                    for ridx in range(len(edited_cov)):
                        changes: Dict[str, Any] = {}
                        for cn in cov_names_base:
                            ov = cov_df.iloc[ridx][cn]
                            nv = edited_cov.iloc[ridx][cn]
                            if pd.isna(nv) and pd.isna(ov):
                                continue
                            if pd.isna(nv):
                                changes[cn] = None      # стереть значение
                            elif pd.isna(ov) or not np.isclose(float(ov),
                                                               float(nv)):
                                changes[cn] = float(nv)
                        if changes:
                            ctrl.set_point_covariates(ridx, changes)
                            n_upd += 1
                    if n_upd:
                        _flash(f"Условия прогона обновлены у {n_upd} опытов "
                               "(координаты, отклики и модели не тронуты, "
                               "P3.1).")
                        st.rerun()
                    else:
                        st.info("Изменений не обнаружено.")
                except (ValueError, KeyError, IndexError) as exc:
                    st.error(str(exc))


def render_branches_panel(ctrl: "cv.CampaignController") -> None:
    """Закладка «🌿 Ветки»: второй ряд закладок (сами ветки) + работа с веткой.

    Ветка — линза контекста (Тр-3.3): роли откликов валидны только внутри неё,
    поэтому выбор ветки стоит ПЕРВЫМ рядом закладок, а всё остальное (роли,
    цели, рабочий стол, рецепт x*, undo, spawn) рисуется в этом контексте.
    Выбор человека хранится в ``camp_branch`` — том же ключе, что читал прежний
    селектор: и ``ui_focus`` (iter65), и тесты продолжают его видеть.
    """
    runner = ctrl.runner

    # §17.5 (Ш4): ручное создание веток — доступно после измеренного seed.
    render_branch_creation(ctrl)

    bids = list(runner.branches)
    if not bids:
        st.info("Стартовый план измерен, модели свойств обучены (общая база = "
                f"{len(runner.points)} точек). Создайте ветку в форме "
                "«➕ Создать ветку вручную» выше (Ш4, §17.5).")
        publish_ui_focus("branch")
        return

    # --- ряд закладок ВЕТОК (эскиз iter69): линза контекста Тр-3.3 --------
    labels = wsx.branch_labels(runner.branches)
    bsel = wsx.resolve_branch(st.session_state.get("camp_branch"), bids)
    picked = _branch_tabs(bids, labels, bsel)
    if picked != bsel:
        # Клик по закладке ветки = смена линзы: кладём выбор в тот же ключ,
        # который читают ui_focus и остальной UI, и перерисовываем контекст.
        st.session_state["camp_branch"] = picked
        st.rerun()
    st.session_state["camp_branch"] = bsel
    # iter65: самый конкретный контекст — ВЫБРАННАЯ ветка (её линза определяет
    # и роли, и рабочий стол ниже).
    publish_ui_focus("branch", branch=bsel)

    def _branch_label(bid: str) -> str:
        """Подпись ветки «Имя (id)» — для селекторов родителя/spawn ниже."""
        return labels.get(str(bid), str(bid))

    rep = ctrl.role_report(bsel)
    st.caption(f"Выбрана ветка **{rep['branch_name']}** (`{bsel}`). Роли "
               "откликов действуют ТОЛЬКО внутри этой ветки; при переходе на "
               "другую ветку роли будут другими.")
    st.caption(branch_meta_caption(runner, bsel))
    st.dataframe(role_table_dataframe(rep), width="stretch")

    # iter112 (Блок 3 / iter110): карточка продукта ветки + per-branch region_bounds
    _render_branch_card_and_region(ctrl, bsel)

    with st.expander("💰 Почему за ρ есть/нет денег (§16.1)"):
        # P0: MC-оценка (n_mc=128) раньше считалась на КАЖДЫЙ rerun страницы
        # (любой клик по любому виджету) — теперь только по кнопке + кеш
        # (сбрасывается _invalidate_branch_caches после мутаций ветки).
        st.caption("Объяснение денежного канала ρ (MC-оценка) считается по "
                   "кнопке и кешируется до следующего изменения ветки.")
        mkey = f"cache_money_{bsel}"
        if st.button("💰 Объяснить денежный канал ρ",
                     key=f"camp_money_btn_{bsel}"):
            with st.spinner("MC-оценка денежного канала ρ…"):
                try:
                    st.session_state[mkey] = ctrl.money_explanation(
                        bsel, n_candidates=200, n_mc=128, seed=0)["text"]
                except (ValueError, KeyError, RuntimeError) as exc:
                    st.session_state.pop(mkey, None)
                    st.error(f"Не удалось оценить денежный канал: {exc}")
        if st.session_state.get(mkey):
            st.markdown(st.session_state[mkey])

    # --- §16.3: мультицелевой редактор ветки (несколько целей/диапазонов/весов)
    with st.expander("🎯 Редактор целей ветки (§16.3 — мультицель)"):
        st.caption(
            "Ветка — это НАБОР целей: несколько откликов, каждый со своим видом "
            "(min/max/target), диапазоном и весом (снято ограничение «одна ветка — "
            "одна цель»). Цель над откликом делает его роль OPTIMIZED (§16.0); "
            "удаление ПОСЛЕДНЕЙ цели запрещено — ветке нужна хотя бы одна цель. "
            "Правки можно отменить (кнопка «Отменить последнюю настройку», §7); "
            "измеренные данные они не меняют (И-1).")
        st.dataframe(goal_editor_dataframe(runner, bsel), width="stretch")

        st.markdown("**➕/✏️ Задать или заменить цель над откликом**")
        gc = st.columns([2, 2, 2, 2, 2])
        g_resp = gc[0].selectbox("Цель (отклик)", list(runner.property_names),
                                 key="camp_goal_resp")

        g_kind = gc[1].selectbox("вид", GOAL_KINDS, key="camp_goal_kind")
        g_lo = gc[2].number_input("low", value=0.0, step=0.5, key="camp_goal_lo")
        g_hi = gc[3].number_input("high", value=10.0, step=0.5, key="camp_goal_hi")
        g_w = gc[4].number_input("Значимость цели", min_value=0.01, value=1.0,
                                 step=0.5, key="camp_goal_w", help=_WEIGHT_HELP)

        g_tgt = g_tl = g_th = g_thr = g_noise = None
        if g_kind == "target":
            g_tgt = st.number_input(
                "target (только для вида target; low<target<high)",
                value=5.0, step=0.5, key="camp_goal_tgt")
        elif g_kind == GOAL_KIND_RANGE:
            prc = st.columns(2)
            g_tl = prc[0].number_input(
                "плато от (target_low)", value=60.0, step=0.5,
                key="camp_goal_tlo", help=_RANGE_HELP)
            g_th = prc[1].number_input(
                "плато до (target_high)", value=70.0, step=0.5,
                key="camp_goal_thi", help=_RANGE_HELP)
        elif g_kind in _THRESHOLD_KINDS:
            prc = st.columns(2)
            g_thr = prc[0].number_input(
                "порог", value=10.0, step=0.5, key="camp_goal_thr")
            g_noise = prc[1].number_input(
                "СКО шума измерения", min_value=1e-9, value=0.5, step=0.1,
                key="camp_goal_noise", help=_NOISE_SD_HELP)
        if st.button("💾 Задать / заменить цель", key="camp_goal_set"):
            try:
                # iter43/P2.2: сборка ЕДИНЫМ билдером (пороги/плато включ.)
                spec = build_goal_spec(
                    g_kind, low=float(g_lo), high=float(g_hi),
                    target=(float(g_tgt) if g_tgt is not None else None),
                    weight=float(g_w),
                    threshold=(float(g_thr) if g_thr is not None else None),
                    noise_sd=(float(g_noise) if g_noise is not None else None),
                    target_low=(float(g_tl) if g_tl is not None else None),
                    target_high=(float(g_th) if g_th is not None else None))
                res = ctrl.set_desirability(bsel, g_resp, spec)
                shift = res["recommendation_shift"]
                _invalidate_branch_caches()
                _flash(
                    f"Цель «{g_resp}» ({g_kind}) задана; d_best "
                    f"{res['d_best_before']:.3f} → {res['d_best_after']:.3f}"
                    + (f"; рекомендация x* сместилась на ≈{shift:.3f}."
                       if shift is not None else "; x* пересчитана."))
                st.rerun()
            except (ValueError, KeyError) as exc:
                st.error(str(exc))

        goals_now = list(runner.branches[bsel].goal or {})
        if goals_now:
            st.markdown("**⚖️ Значимость целей (относительный приоритет в "
                        "геом-среднем d_i)**")
            wcols = st.columns(len(goals_now))
            new_w: Dict[str, float] = {}
            for i, resp in enumerate(goals_now):
                cur_w = float(runner.branches[bsel].goal[resp].weight)
                new_w[resp] = wcols[i].number_input(
                    f"Значимость «{resp}»", min_value=0.01, value=cur_w,
                    step=0.5, key=f"camp_goal_w_{resp}", help=_WEIGHT_HELP)

            if st.button("⚖️ Применить веса", key="camp_goal_weights"):
                try:
                    res = ctrl.set_weights(
                        bsel, {r: float(v) for r, v in new_w.items()})
                    _invalidate_branch_caches()
                    _flash(f"Веса обновлены; d_best → "
                           f"{res['d_best_after']:.3f} (re-score, И-1).")
                    st.rerun()
                except (ValueError, KeyError) as exc:
                    st.error(str(exc))

            st.markdown("**🗑 Удалить цель** (последняя — отказ)")
            dc = st.columns([3, 2])
            del_resp = dc[0].selectbox("цель на удаление", goals_now,
                                       key="camp_goal_del_sel")
            if dc[1].button("🗑 Удалить цель", key="camp_goal_del"):
                try:
                    ctrl.delete_goal(bsel, del_resp)
                    _invalidate_branch_caches()
                    _flash(f"Цель «{del_resp}» удалена (роль → REFERENCE).")
                    st.rerun()
                except (ValueError, KeyError) as exc:
                    st.error(str(exc))

    # --- §17.5 (Ш5): рабочий стол ветки на РУЧНОМ цикле §17.2 (не авто-оракул)
    render_workbench(ctrl, bsel)

    # --- смена роли ρ (§5) ----------------------------------------------

    st.markdown("**🔁 Сменить роль ρ (§5) — переключает денежный канал**")
    rho = _rho_of(runner, bsel)
    if rho is None:
        st.caption("У ветки нет ценовой ноги — переключать роль ρ нечем.")
    else:
        cur = runner.response_role(bsel, rho)
        target = ROLE_PRICE_INPUT if cur == ROLE_OPTIMIZED else ROLE_OPTIMIZED
        st.caption(f"ρ = «{rho}»: текущая роль **{cur}** → станет **{target}** "
                   f"(канал {'ALIVE' if target == ROLE_PRICE_INPUT else 'ZEROED'}).")
        if target == ROLE_OPTIMIZED:
            cc = st.columns(3)
            cc[0].selectbox("вид цели", ["min", "max", "target"],
                            key="camp_sw_kind")
            cc[1].number_input("low", value=0.5, key="camp_sw_lo")
            cc[2].number_input("high", value=1.5, key="camp_sw_hi")
        if st.button(f"Сменить роль ρ → {target}", key="camp_do_switch"):
            try:
                spec = None
                if target == ROLE_OPTIMIZED:
                    kind = st.session_state.get("camp_sw_kind", "min")
                    lo = float(st.session_state.get("camp_sw_lo", 0.5))
                    hi = float(st.session_state.get("camp_sw_hi", 1.5))
                    tgt = (lo + hi) / 2.0 if kind == "target" else None
                    spec = DesirabilitySpec(kind, low=lo, high=hi, target=tgt)
                res = ctrl.switch_role(bsel, rho, target, spec=spec)
                shift = res["recommendation_shift"]
                _invalidate_branch_caches()
                _flash(
                    f"Роль ρ: {res['role_before']} → {res['role_after']}; "
                    f"канал занулён = {res['price_channel_suppressed']}; "
                    + (f"рекомендация x* сместилась на ≈{shift:.3f}."
                       if shift is not None else "рекомендация x* пересчитана."))
                st.rerun()
            except (ValueError, KeyError) as exc:
                st.error(str(exc))

    # --- отмена настройки (§7) + прогон раунда (закрывает отмену) -------
    cu = st.columns(2)
    if ctrl.can_undo():
        if cu[0].button("↩️ Отменить последнюю настройку (§7)", key="camp_undo"):
            u = ctrl.undo()
            _invalidate_branch_caches()
            _flash(f"Отменено «{u['undone']}» в ветке {u['branch_id']} "
                   f"(можно отменить ещё: {u['undo_available']}).", kind="info")
            st.rerun()
    else:
        cu[0].caption("Отменять нечего: настройки после последнего измерения не "
                      "менялись (измеренные данные не отменяются, И-1).")
    # P0: авто-раунд зовёт симулятор движка; в РУЧНОМ проекте (ManualOracle) это
    # записало бы в реальную базу СИНТЕТИЧЕСКИЕ Y — кнопка скрыта (A0.6).
    if is_manual_campaign(runner):
        cu[1].caption("Автоматический раунд недоступен: отклики этого проекта "
                      "вносятся ВРУЧНУЮ — используйте «🛠 Рабочий стол ветки» "
                      "выше (предложить точки → внести отклики → добавить в "
                      "базу).")
    elif cu[1].button("▶ Прогнать раунд ветки (тестовый симулятор; после этого "
                      "настройки уже не отменить, Тр-7.2/7.3)",
                      key="camp_run_round"):
        try:
            ctrl.run_round(bsel, n_points=2, explore_frac=0.2, n_candidates=150)
            _invalidate_branch_caches()
            _flash("Раунд выполнен: новые измерения добавлены в общую базу, "
                   "прежние настройки отменить уже нельзя.")
            st.rerun()
        except (ValueError, KeyError, RuntimeError) as exc:
            st.error(str(exc))

    # --- дочерняя ветка (§8) с наследованием ролей ----------------------
    st.markdown("**🌱 Создать дочернюю ветку (§8) — наследование ролей + "
                "сводка изменений**")
    # NB: локальная переменная НЕ «cs» — иначе затеняется модуль campaign_state.
    spc = st.columns([2, 2, 2])
    parent = spc[0].selectbox("Исходная ветка", bids, key="camp_spawn_parent",
                              format_func=_branch_label)
    cname = spc[1].text_input("Имя дочерней ветки", value="child",
                              key="camp_spawn_name")
    over = spc[2].checkbox("новая цель над ρ (перебьёт роль, Тр-8.1в)",
                           key="camp_spawn_over")
    prho = _rho_of(runner, parent)
    new_goals = ({prho: DesirabilitySpec("min", low=0.5, high=1.5)}
                 if over and prho else None)

    if st.button("👁 Предпросмотр наследования (без создания)",
                 key="camp_spawn_preview"):
        rev = ctrl.preview_spawn(parent, new_goals=new_goals)
        st.dataframe(spawn_review_dataframe(rev), width="stretch")
        if rev["any_role_changed_by_objective"]:
            st.warning("Новая цель ветки перебила унаследованную роль ρ — канал "
                       "цены будет занулён (И-5).")
    if st.button("🌱 Создать дочернюю ветку", key="camp_do_spawn"):
        try:
            cid = f"{parent}_child{len(bids)}"
            res = ctrl.spawn_branch(parent, cname, child_id=cid,
                                    new_goals=new_goals)
            _invalidate_branch_caches()
            # P0: review-сводка — в session_state (переживает st.rerun); rerun
            # нужен, чтобы селектор веток/таблицы сразу увидели ребёнка.
            st.session_state["camp_spawn_last"] = res["review"]
            _flash(
                f"Ветка «{res['child_name']}» создана (`{res['child_id']}`); "
                f"канал ρ занулён = {res['price_channel_suppressed']}.")
            st.rerun()
        except (ValueError, KeyError) as exc:
            st.error(str(exc))
    if st.session_state.get("camp_spawn_last") is not None:
        st.caption("Сводка наследования ролей последней дочерней ветки:")
        st.dataframe(spawn_review_dataframe(st.session_state["camp_spawn_last"]),
                     width="stretch")
