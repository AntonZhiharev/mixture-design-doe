"""
apps/mixture_process_runner.py — runner ветвящегося поиска над mixture×process
(REBUILD_SPEC §5/§12/§13.8 + §14/§15, forward-путь).

Канон (§5/§12): ОДНА модель физики на проект — словарь общих суррогатов
``surrogates: property → GPExpert`` на СОСТАВНЫХ координатах ``[x..., z_code...]``.
Ветка (:class:`Branch`) — контейнер намерения без своей модели; все ветки читают
общий словарь суррогатов и дописывают измеренные точки в ОДНУ общую базу с
origin-тегами. Новая точка меряется по ВСЕМ P свойствам (оракул).

ПОЭТАПНОЕ РАСКРЫТИЕ ПЕРЕМЕННЫХ (§15.1.1) — ДВА РАЗНЫХ механизма, БЕЗ маски:

  * **+process (T, P)** — APPEND В СХЕМУ (:meth:`augment_phase_schema`):
    process-переменная попадает в process-блок текущей схемы, ``schema_version``
    инкрементится, политика миграции старых точек = ``known-constant(baseline)``
    (точки фазы k-1 мерились при baseline этого параметра — это полноценные
    данные, не MISSING). Старые точки переиспользуются как fixed.
  * **+mixture (C)** — APPEND В СХЕМУ (:meth:`augment_phase_mixture`, §15.0.4):
    C — полноценный новый компонент симплекса (Σ переопределяется
    ``A+B=1 → A+B+C=1``), ``schema_version`` инкрементится. Старые
    2-компонентные точки мигрируют на ГРАНЬ ``known-constant(0.0)`` (а НЕ на
    внутренний baseline — отличие от process). Это ОТМЕНЯЕТ прежний
    region-expansion для C (Предусловие 2 снято в §15.0.4).
  * **атомарно «схема+схема»** (:meth:`augment_phase_atomic`, §15.1.5): один
    target несёт И append-process, И append-mixture; ОДИН bump, обе причины в
    ``change_log`` (``append_param`` + ``append_mixture``).


Старого mask+baseline пути (`set_free`/`_masked_candidates`) больше НЕТ: свобода
фазы кодируется САМОЙ схемой (членство в process-блоке) и её bounds (mixture).
Закрытый параметр не «маскируется» — его просто нет в текущей схеме; при измерении
полная физическая координата достраивается baseline'ом для оракула, а точка
хранит координаты ТЕКУЩЕЙ схемы. Общий GP всегда видит точки, мигрированные к
текущей схеме (§13.7 ``select_fixed_rows``: baseline уходит в ``known-constant``).

M8-argmax (§15.1.4): ``x_best`` ветки — argmax desirability по суррогату
(``optimize_desirability`` — мультистарт + локальное уточнение, со стоимостным
членом), а НЕ «лучшая измеренная точка». В каждом branch-раунде последняя из
``n_points`` точек — это exploit-предложение M8-argmax (внутри бюджета раунда),
остальные — acquisition; так argmax давит рецепт к границе/вершине.

Ручной оракул (§17.2): измерение расщеплено на :meth:`propose_points` (предложить
кандидатов БЕЗ измерения — read-only) и :meth:`commit_measured` (дописать
ВНЕСЁННЫЕ Y в общую базу). :meth:`run_branch_round` — тонкая обёртка над ними для
синтетического/автопрогона.

Runner ORACLE-AGNOSTIC: оракул — любой объект с ``property_names`` и
``evaluate(Xc)->(n,P)`` (синтетическая истина в тестах или реальная лаборатория),
где ``Xc`` — ПОЛНЫЙ физический составной вектор ``[x..., z_code_full...]``.
"""
from __future__ import annotations

import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..core.schema import (MISSING, MIXTURE, PROCESS, DataPoint, ProjectSchema,
                           VariableBlock, composite_matrix, is_missing)
from ..core.simplex import SimplexRegion
from ..core.mass_units import DEFAULT_MASS_UNIT, normalize_mass_unit

from ..core.schema_evolution import (SchemaHistory, evolve_schema,
                                     known_constant,
                                     migrate_point, point_in_region)
from ..design.move_bounds import (move_bounds, handle_dropped_fixed,
                                  RegionMove, RegionMoveError,
                                  POLICY_EXCLUDE, POLICY_ERROR, POLICY_BOUNDARY,
                                  BORDER_HARD, BORDER_SOFT, boundary_hits,
                                  _var_bounds)
from ..models.gp_expert import GPExpert
from ..models.output_warp import OUTPUT_TRANSFORMS, OutputWarp
from ..design.blocking import assign_blocks_start, blocking_diagnostics
from ..design.block_model import build_model_terms, model_matrix
from ..design.augmented import build_moments
from ..design.preflight import (PreflightReport, PreflightThresholds,
                                preflight_design)
from ..design.phr_sampler import PhrSpec
from ..design.levels import (levels_to_code, normalize_levels,
                             snap_matrix_to_levels)
from ..design.linked_axes import (ProcessLink, normalize_links,
                                  snap_pair_to_band)
from ..design.branches import (Branch, branch_scores, propose_by_score,
                               propose_batch_qmc_ei,
                               allocate_budget, gate_feasibility,
                               ROLE_OPTIMIZED, ROLE_PRICE_INPUT, ROLE_REFERENCE,
                               ROLE_PRIORITY)
from ..optimize.desirability import (ChanceConstraint, Desirability,
                                     DesirabilitySpec,
                                     DesirabilityResult, optimize_desirability,
                                     make_item_cost_fn)


#: iter98: ключ ``origin_tag`` точки с причинами НЕПРОВЕДЁННЫХ измерений
#: ``{отклик: "почему не измерено"}`` — рядом с ``covariates``/``block``.
MISSING_REASONS_TAG = "missing_reasons"

#: iter110: ключи паспорта точки в ``DataPoint.origin_tag`` (строго аддитивно):
#:   * ``material_lots`` — снимок партий сырья на момент фиксации опыта;
#:   * ``note`` — текстовая заметка оператора/технолога;
#:   * ``excluded_responses`` — мягкий флаг выброса ``{отклик: причина}``:
#:     сырое число в ``DataPoint.Y`` сохраняется, но суррогаты, CV и
#:     ``measured_desirability`` пропускают помеченную ячейку.
MATERIAL_LOTS_TAG = "material_lots"
POINT_NOTE_TAG = "note"
EXCLUDED_RESPONSES_TAG = "excluded_responses"

#: iter104: ОБЛАСТЬ ОБУЧЕНИЯ суррогата отклика (REBUILD_SPEC §16.2.1.5).
#: ``active`` — активный пул (точки внутри текущей области, как ``X``/``Y``);
#: ``history`` — вся история проекта, мигрированная к текущей схеме, включая
#: точки, выпавшие из области после ``move_region``. Гейт измеримости описывает
#: физику «образец получен», а не область интереса, поэтому по умолчанию
#: учится на истории; остальные отклики — явный выбор технолога.
SCOPE_ACTIVE = "active"
SCOPE_HISTORY = "history"
TRAINING_SCOPES = (SCOPE_ACTIVE, SCOPE_HISTORY)


def measured_desirability(specs: Mapping[str, DesirabilitySpec],
                          measured: Mapping[str, np.ndarray]) -> np.ndarray:
    """iter98: желательность ИЗМЕРЕННЫХ точек при частично пустых откликах.

    ``measured`` — ``{отклик: столбец}`` со ``NaN`` там, где измерение не
    проводилось. Точка, у которой хотя бы один отклик цели НЕ измерен,
    получает ``d = 0``: её нельзя объявить лучшей (``d_best``), потому что
    цель по ней не проверена. Это НЕ подстановка «плохого значения» в
    модель — суррогаты учатся отдельно, на измеренных (:meth:`fit_surrogates`);
    это лишь запрет считать непроверенное рекордом. Для оптимизатора по
    суррогату (argmax/acquisition) функция не используется — там NaN нет.

    Все точки с полными измерениями считаются штатным
    :class:`Desirability` (числа совпадают с прежним поведением).
    """
    names = list(specs)
    cols = {n: np.atleast_1d(np.asarray(measured[n], float)).ravel()
            for n in names}
    n = len(next(iter(cols.values()))) if cols else 0
    out = np.zeros(n, float)
    if n == 0:
        return out
    complete = np.ones(n, bool)
    for c in cols.values():
        complete &= np.isfinite(c)
    if np.any(complete):
        sub = {k: v[complete] for k, v in cols.items()}
        out[complete] = np.asarray(Desirability(specs).overall(sub),
                                   float).ravel()
    return out


def _expand_delta(schema, var, side, new_bound):
    """(lower, upper) для расширения границы ``var`` в сторону ``side`` (§15.6 §6).

    Берёт текущие bounds переменной и двигает ТОЛЬКО упёршуюся сторону к
    ``new_bound`` (другая остаётся прежней) — формат дельты для ``move_bounds``.
    """
    mb = schema.mixture_block()
    names = list(mb.names)
    if var not in names:
        raise KeyError(f"'{var}' не mixture-компонент текущей схемы.")
    j = names.index(var)
    lo, hi = float(mb.lower[j]), float(mb.upper[j])
    if side == "lower":
        return (float(new_bound), hi)
    return (lo, float(new_bound))


class MixtureProcessRunner:
    """Ветвящийся активный поиск над составной областью (симплекс × куб).

    Конструируется с ПОЛНОЙ (финальной) схемой проекта (mixture + полный
    process-блок); ``begin_phase`` задаёт стартовую ОГРАНИЧЕННУЮ фазу (v1), далее
    фаза растёт через ``augment_phase_*`` / ``expand_region_mixture``.
    """

    def __init__(self, schema: ProjectSchema, oracle: Any, *,
                 baseline: Optional[Sequence[float]] = None,
                 seed: int = 0, n_restarts: int = 4,
                 gp_mean_model: str = "quadratic", gp_kernel: str = "matern52",
                 n_blocks_start: int = 1):
        self.full_schema = schema
        self.oracle = oracle
        self.property_names: List[str] = list(oracle.property_names)
        self.prop_index = {n: i for i, n in enumerate(self.property_names)}

        self._full_mix = schema.mixture_block()
        self._full_proc = schema.process_block()
        self.q_full = int(schema.n_mixture)
        self.d_full = int(schema.n_process)
        self.dim_full = self.q_full + self.d_full

        self.seed = int(seed)
        self.n_restarts = int(n_restarts)
        self.gp_mean_model = gp_mean_model
        self.gp_kernel = gp_kernel
        # blocking: число партий (блоков) СТАРТОВОГО дизайна (1 = без блоков)
        self.n_blocks_start = max(1, int(n_blocks_start))
        # blocking-метаданные (показ/Excel; на математику не влияют):
        #   block_factor — ЧТО различает партии (оператор / партия сырья / смена);
        #   block_names  — имена конкретных блоков {номер: имя} (опц.).
        self.block_factor: str = ""
        self.block_names: Dict[int, str] = {}

        # baseline ПОЛНЫХ составных координат (mixture-доли + process-КОД [0,1]).
        if baseline is not None:
            self.baseline = np.asarray(baseline, float).ravel()
            if self.baseline.size != self.dim_full:
                raise ValueError(f"baseline длины {self.baseline.size}, "
                                 f"ожидалось {self.dim_full}.")
        else:
            mix = (np.full(self.q_full, 1.0 / self.q_full)
                   if self.q_full else np.empty(0))
            proc = (np.full(self.d_full, 0.5) if self.d_full else np.empty(0))
            self.baseline = np.concatenate([mix, proc])


        # текущая фаза = полная схема по умолчанию (если begin_phase не вызван)
        self.current_schema: ProjectSchema = schema
        self.schema_history = SchemaHistory.start(schema)
        self.current_schema_version: int = int(schema.version)

        # общая база (ведущая) + производные numpy-кэши + общая модель + ветки
        self.points: List[DataPoint] = []
        self.X: Optional[np.ndarray] = None
        self.Y: Optional[np.ndarray] = None
        self.origin: List[str] = []
        self.surrogates: Dict[str, GPExpert] = {}
        self.branches: Dict[str, Branch] = {}
        # §15.6 §3: опциональная ЦЕНОВАЯ цель ветки (цена за изделие как min).
        # Хранится в runner (а не в Branch): держит callable composition_price_fn
        # и имя ρ-свойства; cost_fn собирается на лету из ТЕКУЩИХ суррогатов
        # (ρ̂ меняется каждый раунд). {branch_id: {price_fn, cost_spec, cost_name,
        # rho_property}}. Пусто ⇒ ветка чисто техническая (обратная совместимость).
        self._branch_cost: Dict[str, Dict[str, Any]] = {}
        # iter43 (UI_REVISION_SPEC §43.1): ВЕРОЯТНОСТНЫЕ ограничения ветки
        # ``Pr(y∈[y_min,y_max]) ≥ 1−α`` (:class:`ChanceConstraint`). Хранятся в
        # runner по образцу ценовой ноги (политика раннера, НЕ во frozen-схеме и
        # НЕ в ``Branch``: канон контейнера намерения не трогаем, §5/§12).
        # {branch_id: {property: ChanceConstraint}}. Подставляются в
        # ``optimize_xbest`` автоматически — иначе ограничение, заданное из UI,
        # молча не участвовало бы в argmax (A0.6).
        self._branch_chance: Dict[str, Dict[str, ChanceConstraint]] = {}
        # iter100 (§16.2.1 «чёрная дыра»): ГЕЙТ ИЗМЕРИМОСТИ ветки — отклик
        # «образец получен» и его порог. Explore-член acquisition умножается
        # на P(измеримо|x)=Φ((μ_gate−thr)/σ_gate) из ОБЩЕГО суррогата гейта:
        # без этого σ зависимых откликов (за кромкой они не мерились вовсе)
        # тянет explore-слоты в неизмеримую зону. Политика раннера, как
        # ``_branch_chance``: {branch_id: {"response", "threshold", "direction"}}.
        self._branch_gate: Dict[str, Dict[str, Any]] = {}
        # iter104: ПРОЕКТНЫЙ гейт измеримости — тот же словарь {"response",
        # "threshold", "direction"}, но на уровне кампании: добор области без
        # ветки (``propose_seed(feasibility=)``) и дефолт для гейта новой ветки.
        # Гейт — свойство физики проекта (образец получен / не получен), а не
        # намерения ветки; ветка может переопределить его своим.
        self._project_gate: Optional[Dict[str, Any]] = None
        # iter104 (§16.2.1.5): ОБЛАСТЬ ОБУЧЕНИЯ суррогата по отклику
        # {отклик: SCOPE_ACTIVE | SCOPE_HISTORY}; отсутствие ключа = active.
        # После restrict активный пул теряет точки вне области; для гейта это
        # означает потерю ВСЕГО отрицательного класса (точки дыры несут
        # измеренный гейт и MISSING по зависимым откликам) — суррогат гейта
        # «забывает дыру» (iter103, точность 1.00 → 0.79). Поэтому гейт учится
        # на истории; для остальных откликов история — явный выбор технолога
        # (та же физика снаружи области — польза; другой режим — вред: общие
        # гиперпараметры GP искривятся под чужие точки).
        self._training_scope: Dict[str, str] = {}
        # iter111: per-response обратимая трансформация отклика (Output Warping)
        # {отклик: {"kind": "log"|"yeo_johnson"|"logit", ...params}}; отсутствие = none.
        self._response_transforms: Dict[str, Dict[str, Any]] = {}

        # §15.0.3: после движения границ области (move_region) точки, выпавшие из
        # НОВОЙ области, легально исключаются из активного pool по политике
        # ``exclude`` (но ОСТАЮТСЯ в self.points — история ≠ активный pool,
        # движение обратимо). Журнал движений области (интроспекция/обратимость).
        self._region_moves: List[Dict[str, Any]] = []

        self._drop_policy: str = POLICY_EXCLUDE
        # §15.6 §6 / A0.5: происхождение границ (hard/soft). ДЕФОЛТ — soft (можно
        # двигать). hard (физика/закон/бюджет) двигать НЕЛЬЗЯ. Храним отдельно от
        # frozen-схемы (политика, не состояние модели): {var: "hard"|"soft"}.
        self._border_origin: Dict[str, str] = {}
        # iter31: ПРОЕКТНЫЕ функциональные группы mixture-компонентов (априорное
        # химическое знание «эти компоненты — одна ниша»). Политика раннера, НЕ
        # frozen-схема (аналог _border_origin): включает стратифицированное
        # сэмплирование по сумме группы в _phase_candidates (seed + все ветки).
        # Ветка может переопределить своим намерением (Branch.sampling_groups).
        self.sampling_groups: List[List[str]] = []
        # iter33 (этап A decode-слоя, DECODE_LAYER_PROPOSAL): опциональный
        # phr/DAG-сэмплер кандидатов. ПОЛИТИКА раннера (как sampling_groups):
        # если задан и его компоненты совпадают с mixture-компонентами текущей
        # фазы, mixture-часть пулов кандидатов сэмплится в z-пространстве
        # спеки и декодируется в доли (Σ=1 конструкцией). None → прежний
        # путь бит-в-бит.
        self.phr_spec: Optional[PhrSpec] = None
        # iter37 (скрин-аудит 05.08.2026, п.2): метка кампании. Пишется в
        # origin_tag каждой точки вместе с хешом активной phr-спеки —
        # постфактум фазу/кампанию к точке не привязать, а без индикатора
        # блочный дрейф β припишется новому компоненту. Пусто — без метки.
        self.campaign_label: str = ""
        # iter37 (п.4): ОБЯЗАТЕЛЬНЫЕ 2D-пары осей кампании (политика раннера,
        # как sampling_groups): preflight проверяет покрытие каждой пары
        # относительно reference-пула. Элемент: (оси_A, оси_B), где ось —
        # список имён координат (сумма списка, напр. Σ_ACR = [PMPlus_8, DL_531]).
        self.preflight_pairs: List[Tuple[List[str], List[str]]] = []
        # P2.1 (UI_REVISION_SPEC): ДИСКРЕТНЫЕ УРОВНИ process-осей — политика
        # раннера (как sampling_groups/phr_spec), НЕ frozen-схема: сетка
        # уровней принадлежит КАМПАНИИ (какое железо доступно), а не модели
        # отклика, и меняется без bump'а версии схемы. Значения — в
        # ФИЗИЧЕСКИХ единицах (400/900 об/мин); в код [0,1] переводятся на
        # лету по границам ТЕКУЩЕЙ схемы. Пусто — все оси непрерывны.
        self.process_levels: Dict[str, List[float]] = {}
        # P3.3 (UI_REVISION_SPEC): СВЯЗАННЫЕ process-оси — производная
        # величина = РАЗНОСТЬ двух осей с полосой реализуемости по железу
        # (dT_head = T_адаптер − T_пласт ∈ [lo, hi]). Политика раннера (как
        # process_levels, НЕ frozen-схема): «что умеет железо» меняется без
        # bump'а версии. Полоса — в ФИЗИЧЕСКИХ единицах. Пусто — оси
        # независимы (прежнее поведение бит-в-бит).
        self.process_links: List[ProcessLink] = []
        # P2.3 (UI_REVISION_SPEC): ПАСПОРТ КАМПАНИИ (CAMPAIGN_SPEC_PVC §3) —
        # лоты сырья по компонентам, anchor-рецепты (производственные, phr)
        # и разрешение весов лаборатории (шаг весов, г / загрузка, г на
        # 1 phr). Политика раннера (как campaign_label): записывается ДО
        # первого замера и задним числом не восстанавливается; влияет на
        # интерпретацию данных (какая партия сырья стояла за точкой), а не
        # на геометрию — потому НЕ frozen-схема. 0.0 у весов = «не задано»
        # (слой навески в UI берёт свои поля как раньше).
        self.material_lots: Dict[str, str] = {}
        self.anchor_recipes: Dict[str, Dict[str, float]] = {}
        self.weighing_step_g: float = 0.0
        self.grams_per_phr: float = 0.0
        # P3.1 (UI_REVISION_SPEC): КОВАРИАТЫ БАЗЫ — телеметрия прогона,
        # записываемая ПРИ ТОЧКЕ (M(t)/SME, Die_Pressure, торк, вытяжка,
        # наработка вала). Это СТОЛБЦЫ общей базы, НЕ отклики модели: в Y и
        # суррогаты не входят (телеметрия — не свойство продукта и не несёт
        # желательности), но фиксируются при замере — постфактум телеметрию
        # прогона не восстановить (как campaign_label/лоты). covariate_names
        # — ПОЛИТИКА кампании (объявленные столбцы, как block_factor);
        # значения живут per-point в ``origin_tag["covariates"]`` (переживают
        # миграцию схемы и сериализацию точек без отдельного канала).
        self.covariate_names: List[str] = []
        # iter75: ЭКОНОМИКА ПРОЕКТА — плотность ρ и цены компонентов (§3/§15.6).
        # Канон §3: ρ — ПОЛНОЦЕННОЕ GP-свойство проекта, а закупочная цена
        # компонента — факт проекта, НЕ намерения ветки: одно и то же сырьё не
        # может стоить разное в разных ветках одной кампании. Поэтому ρ и цены
        # живут ЗДЕСЬ (проектный уровень), а V/c_exp/H остаются атрибутами
        # ветки (REBUILD_SPEC §2). Ветка лишь наследует эту ногу и решает,
        # ρ у неё «вход себестоимости» (PRICE_INPUT) или ЦЕЛЬ (OPTIMIZED).
        #
        # ЕДИНИЦЫ (решение сессии 12.08.2026): масса цены и масса ρ — ОДНА И ТА
        # ЖЕ единица. price_изд = price_состав [вал/масса] · ρ [масса/изд]
        # ⇒ [вал/изд] без переводных коэффициентов (см. price_per_item).
        # economics_enabled=True по умолчанию: себестоимость входит в проект
        # ПО УМОЛЧАНИЮ, отключается ЯВНО (A0.6 — не молча).
        self.economics_enabled: bool = True
        self.rho_property: str = ""
        self.rho_unit: str = ""
        self.currency_unit: str = ""
        self.mass_unit: str = ""
        self.component_prices: Dict[str, float] = {}
        # Роль ρ по умолчанию для НОВЫХ веток: PRICE_INPUT (ρ питает цену) или
        # OPTIMIZED (ρ — целевой параметр, денежный канал зануляется, И-5).
        self.rho_default_role: str = ROLE_PRICE_INPUT
        # iter97: ЕДИНИЦА МАССЫ ОТВЕСА — параметр ПРОЕКТА (см. core/mass_units).
        # Внутри всё считается в килограммах; это единица ПОКАЗА, одна для
        # всех таблиц и листов Excel (план, расход сырья, база, рецепт ветки).
        # Отдельна от ``mass_unit`` экономики: там единица цены и ρ обязана
        # быть общей (иначе себестоимость требует коэффициентов), а отвес в
        # цехе удобно вести в граммах при цене за килограмм.
        self.batch_mass_unit: str = DEFAULT_MASS_UNIT


    # ------------------------------------------------------------------
    # размеры текущей фазы
    # ------------------------------------------------------------------
    @property
    def q(self) -> int:
        """Число mixture-компонентов ТЕКУЩЕЙ схемы (растёт при append C, §15.0.4).

        Фазо-зависим: в фазе 1 симплекс РЕАЛЬНО 2-компонентный {A,B} (C
        отсутствует), после ``augment_phase_mixture(["C"])`` — 3-компонентный.
        """
        return int(self.current_schema.n_mixture)

    @property
    def d(self) -> int:
        """Число process-координат ТЕКУЩЕЙ схемы (растёт при append)."""
        return int(self.current_schema.n_process)


    @property
    def dim(self) -> int:
        return self.q + self.d

    # ------------------------------------------------------------------
    # Стартовая ограниченная фаза (v1) — заменяет старый mask-путь
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # РАСШИРЕНИЕ ОБЪЯВЛЕННОЙ ВСЕЛЕННОЙ (iter94): full_schema — не приговор
    # ------------------------------------------------------------------
    def _check_declaration(self, mix_add: Sequence[Tuple[str, float, float]],
                           proc_add: Sequence[Tuple[str, float, float]]) -> None:
        """Проверить объявление новых переменных ДО правки полной схемы (A0.6).

        Отдельным методом, чтобы отказ случался ЦЕЛИКОМ: полусостояние
        «mixture дописан, process отвергнут» оставило бы вселенную и baseline
        рассогласованными.
        """
        if not mix_add and not proc_add:
            raise ValueError("declare_variables: не задано ни одной переменной.")
        names = [nm for nm, _, _ in list(mix_add) + list(proc_add)]
        if len(set(names)) != len(names):
            raise ValueError(f"Дубли имён внутри объявления: {names}.")
        taken = set(self.full_schema.mixture_names)
        taken |= set(self.full_schema.process_names)
        taken |= set(self.property_names)
        taken |= set(getattr(self, "covariate_names", []) or [])
        dup = [nm for nm in names if nm in taken]
        if dup:
            raise ValueError(
                f"Имена {dup} в проекте уже заняты (компонент, ось, отклик или "
                f"ковариата). Переменные различаются ИМЕНЕМ — одноимённые "
                f"столбцы сделали бы базу неразличимой.")
        for nm, lo, hi in proc_add:
            if not (hi > lo):
                raise ValueError(
                    f"Ось '{nm}': границы [{lo}, {hi}] выродились (нижняя ≥ "
                    f"верхней). Ось-константа не несёт информации — план по ней "
                    f"ничего не варьирует.")
        # Оракул синтетической истины несёт СВОЮ схему и набор термов: измерить
        # переменную, которой в его схеме нет, он не может (вернул бы Y другой
        # физики). Ручной оракул кампании (ManualOracle) размерность не фиксирует:
        # истину вносит человек, поэтому расширение для него законно.
        if getattr(self.oracle, "schema", None) is not None:
            raise ValueError(
                "Оракул проекта привязан к ФИКСИРОВАННОЙ схеме и новые "
                "переменные измерять не умеет: объявление отклонено, чтобы не "
                "получить отклики другой физики. Расширение доступно кампании с "
                "ручным вводом откликов (истину вносит человек).")

    def declare_variables(self, *,
                          mixture: Sequence[Tuple[str, float, float]] = (),
                          process: Sequence[Tuple[str, float, float]] = ()
                          ) -> ProjectSchema:
        """ОБЪЯВИТЬ новые переменные в ПОЛНОЙ схеме проекта (без bump версии).

        Прежде состав вселенной фиксировался конструктором: ``full_schema``
        присваивалась один раз, а ``augment_phase_*`` умел только РАСКРЫВАТЬ
        объявленное. Поэтому компонент, о котором не подумали при рождении
        проекта, было некуда добавить — и единственным путём оставалась
        пересборка с потерей измеренной базы (чего канон И-1 не допускает).

        Имена дописываются в КОНЕЦ соответствующего блока полной схемы — тем же
        правилом, которым живёт ``migrate_point`` (старые координаты = ПРЕФИКС
        новых, :mod:`core.schema_evolution`). Поэтому миграцию точек менять не
        потребовалось: объявление НИЧЕГО не вводит в игру, оно лишь расширяет
        вселенную. Ввод в игру — по-прежнему ``augment_phase_*`` с ЯВНОЙ
        политикой миграции (A0.6).

        ``baseline`` продлевается согласованно: новый mixture-компонент получает
        ``0.0`` (грань симплекса — та же величина, что политика миграции старых
        точек, §15.0.4), новая process-ось — ``0.5`` в коде (середина интервала).
        ВАЖНО: mixture-значение вставляется ПЕРЕД process-частью, потому что
        baseline — один вектор ``[mix(q_full), proc(d_full)]``; дописывание в
        конец сдвинуло бы process-координаты и молча испортило бы измерение.

        Оракул, привязанный к ФИКСИРОВАННОЙ схеме (синтетическая истина в
        тестах), новую переменную мерить не умеет — такое расширение отвергается
        явно, а не даёт молча неверные Y.
        """
        mix_add = [(str(nm), float(lo), float(hi)) for nm, lo, hi in mixture]
        proc_add = [(str(nm), float(lo), float(hi)) for nm, lo, hi in process]
        self._check_declaration(mix_add, proc_add)


        blocks = list(self.full_schema.blocks)
        baseline = list(np.asarray(self.baseline, float).ravel())
        mix_base = list(baseline[:self.q_full])
        proc_base = list(baseline[self.q_full:self.q_full + self.d_full])

        if mix_add:
            mb = self.full_schema.mixture_block()
            new_mb = VariableBlock.mixture(
                ([] if mb is None else list(mb.names)) + [p[0] for p in mix_add],
                lower=([] if mb is None else list(mb.lower)) + [p[1] for p in mix_add],
                upper=([] if mb is None else list(mb.upper)) + [p[2] for p in mix_add])
            blocks = ([b for b in blocks if not b.is_mixture] + [new_mb]
                      if mb is None
                      else [new_mb if b.is_mixture else b for b in blocks])
            # Грань симплекса: новый компонент входит в baseline нулём, поэтому
            # Σ mixture-части не меняется (A+B+0 = A+B).
            mix_base += [0.0] * len(mix_add)
        if proc_add:
            pb = self.full_schema.process_block()
            new_pb = VariableBlock.process(
                ([] if pb is None else list(pb.names)) + [p[0] for p in proc_add],
                lower=([] if pb is None else list(pb.lower)) + [p[1] for p in proc_add],
                upper=([] if pb is None else list(pb.upper)) + [p[2] for p in proc_add])
            blocks = ([b for b in blocks if not b.is_process] + [new_pb]
                      if pb is None
                      else [new_pb if b.is_process else b for b in blocks])
            proc_base += [0.5] * len(proc_add)

        # Полная схема — НЕ версия фазы: version/responses/model/migration
        # сохраняются как есть (объявление не меняет ни состав игры, ни модель).
        self.full_schema = ProjectSchema(
            version=self.full_schema.version, blocks=tuple(blocks),
            responses=self.full_schema.responses, model=self.full_schema.model,
            migration=dict(self.full_schema.migration),
            change_log=tuple(self.full_schema.change_log))
        self._full_mix = self.full_schema.mixture_block()
        self._full_proc = self.full_schema.process_block()
        self.q_full = int(self.full_schema.n_mixture)
        self.d_full = int(self.full_schema.n_process)
        self.dim_full = self.q_full + self.d_full
        self.baseline = np.asarray(mix_base + proc_base, float)
        return self.full_schema

    def declare_response(self, name: str, *,
                         reason: Optional[str] = None) -> Dict[str, Any]:
        """iter99: ВВЕСТИ новый ОТКЛИК в измерительный контур посреди кампании.

        До iter99 «добавить отклик» существовало только наполовину: фасад
        (``CampaignController.add_response``) и UI поднимали версию схемы и
        писали ``ResponseSpec`` в ``schema.responses``, но ``property_names`` /
        ``prop_index`` раннера задавались один раз из оракула и не росли.
        Итог: схема знала про отклик, а ``commit_*`` отвергал строку Y с лишним
        столбцом, ветка на новый отклик не создавалась, в таблицах UI столбца не
        было — обещанное «у старых точек Y=MISSING» не выполнялось.

        Контракт (симметричен :meth:`declare_variables`, iter94):
          * имя не занято (компонент / ось / отклик / ковариата — одноимённые
            столбцы сделали бы базу неразличимой);
          * оракул ОБЯЗАН уметь отдавать новый отклик — протокол
            ``oracle.declare_response(name)``. Ручной оракул кампании
            (истину вносит человек) его реализует; синтетическая истина с
            фиксированным набором свойств — нет, и объявление отвергается
            явно, а не даёт молча Y другой физики (A0.6);
          * у КАЖДОЙ уже снятой точки ``Y[name] = MISSING`` с причиной в
            ``origin_tag["missing_reasons"]`` (§13.7 / iter98: пропуск без
            причины неотличим от забытого ввода) — ``reason`` или текст по
            умолчанию «отклик введён после проведения опыта»;
          * суррогат нового отклика появится, когда накопятся его измерения
            (:meth:`fit_surrogates` пропускает свойство без единого замера);
            общая база не урезается (И-1).

        Версию схемы метод НЕ поднимает — это дело фасада
        (``evolve_schema(add_responses=…)``): раннер отвечает за измерительный
        контур, схема — за состав/область/модель. Возвращает
        ``{response, P, n_backfilled, reason}``.
        """
        nm = str(name).strip()
        if not nm:
            raise ValueError("declare_response: имя отклика пустое.")
        taken = set(self.full_schema.mixture_names)
        taken |= set(self.full_schema.process_names)
        taken |= set(self.property_names)
        taken |= set(getattr(self, "covariate_names", []) or [])
        if nm in taken:
            raise ValueError(
                f"Имя '{nm}' в проекте уже занято (компонент, ось, отклик или "
                f"ковариата). Отклики различаются ИМЕНЕМ — одноимённые столбцы "
                f"сделали бы базу неразличимой.")
        hook = getattr(self.oracle, "declare_response", None)
        if not callable(hook):
            raise ValueError(
                f"Оракул проекта ({type(self.oracle).__name__}) не умеет "
                f"отдавать новые отклики: набор его свойств фиксирован "
                f"{list(self.property_names)}. Объявление '{nm}' отклонено, чтобы "
                f"не получить молча отклики другой физики. Ввод отклика посреди "
                f"кампании доступен проекту с ручным вводом откликов (истину "
                f"вносит человек).")
        hook(nm)
        if nm not in list(getattr(self.oracle, "property_names", [])):
            raise RuntimeError(
                f"Оракул принял отклик '{nm}', но не отдаёт его в property_names "
                f"— контракт declare_response нарушен.")

        self.property_names.append(nm)
        self.prop_index = {n: i for i, n in enumerate(self.property_names)}
        why = str(reason or "").strip() or (
            f"отклик «{nm}» введён после проведения опыта")
        for p in self.points:
            p.Y[nm] = MISSING
            stored = dict(p.origin_tag.get(MISSING_REASONS_TAG, {}) or {})
            stored[nm] = why
            p.origin_tag[MISSING_REASONS_TAG] = stored
        self.refit_if_possible()
        return {"response": nm, "P": len(self.property_names),
                "n_backfilled": len(self.points), "reason": why}

    def remove_response(self, name: str) -> Dict[str, Any]:
        """iter105: удалить отклик из измерительного контура НА ПУСТОЙ БАЗЕ.

        На непустой базе (``len(self.points) > 0``) — явный отказ (И-1:
        измеренная история не урезается). Также проверяет:
          * отклик присутствует в ``property_names`` (иначе ``KeyError``);
          * нельзя удалить последний оставшийся отклик;
          * нельзя удалить ``rho_property`` при включённой экономике проекта;
          * нельзя удалить отклик, используемый в целях/ценовой ноге/шанс-
            ограничениях существующей ветки;
          * оракул обязан реализовывать ``remove_response(name)``.

        При удалении очищает ссылки на отклик в ``_training_scope``,
        ``_project_gate``, ``_branch_gate`` и ``full_schema.responses``
        (синхронизацию ``current_schema``/``schema_history`` делает фасад
        :meth:`CampaignController.remove_response`, а сам раннер синхронизирует
        ``full_schema`` и ``current_schema.responses``, если фасад не вызывался).
        """
        nm = str(name).strip()
        if not nm:
            raise ValueError("remove_response: имя отклика пустое.")
        if nm not in self.property_names:
            raise KeyError(
                f"Отклик '{nm}' не среди свойств проекта "
                f"({list(self.property_names)}).")
        if len(self.points) > 0:
            raise ValueError(
                f"Нельзя удалить отклик '{nm}' при непустой базе "
                f"({len(self.points)} точек): история измерений не урезается "
                f"(инвариант И-1). Удаление отклика допустимо только до "
                f"фиксации первых опытов.")
        if len(self.property_names) <= 1:
            raise ValueError(
                f"Нельзя удалить последний отклик проекта '{nm}': нужен хотя "
                f"бы один отклик.")
        if (bool(getattr(self, "economics_enabled", False))
                and str(getattr(self, "rho_property", "") or "") == nm):
            raise ValueError(
                f"Нельзя удалить отклик '{nm}': он задан как отклик плотности "
                f"(rho_property) при включённой экономике проекта. Сначала "
                f"смените rho_property или выключите экономику.")
        for bid, br in (self.branches or {}).items():
            if nm in (getattr(br, "goal", None) or {}):
                raise ValueError(
                    f"Нельзя удалить отклик '{nm}': он входит в цели ветки "
                    f"'{bid}'.")
            cost_cfg = (self._branch_cost or {}).get(bid)
            if cost_cfg and cost_cfg.get("rho_property") == nm:
                raise ValueError(
                    f"Нельзя удалить отклик '{nm}': он используется как "
                    f"rho_property ценовой ноги ветки '{bid}'.")
            if nm in ((self._branch_chance or {}).get(bid) or {}):
                raise ValueError(
                    f"Нельзя удалить отклик '{nm}': он используется в "
                    f"вероятностном ограничении ветки '{bid}'.")
        hook = getattr(self.oracle, "remove_response", None)
        if not callable(hook):
            raise ValueError(
                f"Оракул проекта ({type(self.oracle).__name__}) не поддерживает "
                f"удаление откликов (remove_response).")
        hook(nm)
        if nm in list(getattr(self.oracle, "property_names", [])):
            raise RuntimeError(
                f"Оракул не удалил отклик '{nm}' из property_names — "
                f"контракт remove_response нарушен.")

        self.property_names = [p for p in self.property_names if p != nm]
        self.prop_index = {n: i for i, n in enumerate(self.property_names)}
        self.surrogates.pop(nm, None)
        if hasattr(self, "_surrogate_n_train"):
            self._surrogate_n_train.pop(nm, None)
        self._training_scope.pop(nm, None)
        if self._project_gate and self._project_gate.get("response") == nm:
            self._project_gate = None
        for bid in list(self._branch_gate.keys()):
            if (self._branch_gate.get(bid) or {}).get("response") == nm:
                self._branch_gate.pop(bid, None)
        if any(r.name == nm for r in self.full_schema.responses):
            self.full_schema = ProjectSchema(
                version=self.full_schema.version,
                blocks=self.full_schema.blocks,
                responses=tuple(r for r in self.full_schema.responses
                                if r.name != nm),
                model=self.full_schema.model,
                migration=dict(self.full_schema.migration),
                change_log=self.full_schema.change_log)
        return {"removed": nm, "P": len(self.property_names),
                "property_names": list(self.property_names)}

    def begin_phase(self, mixture_free: Sequence[str],
                    process_free: Sequence[str] = ()
                    ) -> "MixtureProcessRunner":
        """Задать СТАРТОВУЮ ограниченную фазу (схема v1).

        ``mixture_free`` (§15.0.4) — имена варьируемых mixture-компонентов; фаза 1
        РЕАЛЬНО содержит ТОЛЬКО их (остальные ОТСУТСТВУЮТ, а не заперты на
        baseline — C появится append'ом в фазе 2). Должны быть ПРЕФИКСОМ полного
        состава симплекса (append новых компонентов идёт в КОНЕЦ, как process).
        ``process_free`` — имена process-переменных, ПРИСУТСТВУЮЩИХ в v1 (тоже
        ПРЕФИКС полного process-порядка); отсутствующие достраиваются baseline'ом
        при измерении.
        """
        if self._full_mix is None:
            raise ValueError("begin_phase требует mixture-блок в схеме.")
        free = set(mixture_free)
        names = list(self._full_mix.names)
        full_lo = list(self._full_mix.lower)
        full_hi = list(self._full_mix.upper)
        free_names = [nm for nm in names if nm in free]
        if free_names != names[:len(free_names)]:
            raise ValueError(
                "mixture_free должен быть ПРЕФИКСОМ полного состава симплекса "
                "(append mixture-компонента идёт в КОНЕЦ).")
        idx = [names.index(nm) for nm in free_names]
        mix_block = VariableBlock.mixture(
            free_names, lower=[full_lo[i] for i in idx],
            upper=[full_hi[i] for i in idx])


        proc_open = self._ordered_process(process_free)
        blocks: List[VariableBlock] = [mix_block]
        if proc_open:
            idx = [self._full_proc.names.index(nm) for nm in proc_open]
            blocks.append(VariableBlock.process(
                proc_open,
                lower=[self._full_proc.lower[j] for j in idx],
                upper=[self._full_proc.upper[j] for j in idx]))

        v1 = ProjectSchema(version=1, blocks=tuple(blocks),
                           responses=self.full_schema.responses,
                           model=self.full_schema.model)
        self.current_schema = v1
        self.schema_history = SchemaHistory.start(v1)
        self.current_schema_version = 1
        self.points = []
        self.surrogates = {}
        self._rebuild_arrays()
        return self

    def _ordered_process(self, names: Sequence[str]) -> List[str]:
        """Имена process-переменных в каноническом (полном) порядке."""
        if self._full_proc is None:
            return []
        order = list(self._full_proc.names)
        return [nm for nm in order if nm in set(names)]

    # ------------------------------------------------------------------
    # Раскрытие фаз: append-process / relax-mixture / атомарно (§15.1.1)
    # ------------------------------------------------------------------
    def augment_phase_schema(self, process_vars: Sequence[str], *,
                             migration=None, bounds=None
                             ) -> ProjectSchema:
        """§14: APPEND process-переменных в схему (``version+1``).

        Политика миграции старых точек по каждому добавленному параметру =
        ``known-constant(baseline)`` (§15.1.2): точки прежних фаз мерились при
        baseline этого параметра ⇒ валидны для расширенной модели (не MISSING).
        Старые точки переиспользуются как fixed; общая база переживает фазу.
        """
        add = self._process_append_spec(process_vars, bounds=bounds)
        mig = (dict(migration) if migration is not None
               else self._process_migration(process_vars))
        new = evolve_schema(self.current_schema, add_process=add, migration=mig)
        self.schema_history.add(new)
        self.current_schema = new
        self.current_schema_version = int(new.version)
        # iter94: пустая база — законное состояние (проект собран, план не снят):
        # операция схемы не должна падать из-за отсутствия суррогатов.
        self.refit_if_possible()
        return new

    def augment_phase_mixture(self, mixture_vars: Sequence[str], *,
                              migration=None, bounds=None
                              ) -> ProjectSchema:
        """§15.0.4: APPEND mixture-компонента(ов) C в схему (``version+1``).

        Заменяет прежний region-expansion (Предусловие 2 отменено для C): C —
        полноценный новый компонент симплекса (Σ переопределяется
        ``A+B=1 → A+B+C=1``), а не релаксация bounds. Старые (2-компонентные)
        точки мигрируют на ГРАНЬ симплекса ``known-constant(0.0)`` — единственное
        значение, при котором Σ сходится (A+B+0=1 ⟺ A+B=1). ОТЛИЧИЕ от
        process-append: РЕАЛЬНАЯ доля, не code-baseline куба.
        """
        add = self._mixture_append_spec(mixture_vars, bounds=bounds)
        mig = (dict(migration) if migration is not None
               else self._mixture_migration(mixture_vars))
        new = evolve_schema(self.current_schema, add_mixture=add, migration=mig)
        self.schema_history.add(new)
        self.current_schema = new
        self.current_schema_version = int(new.version)
        self.refit_if_possible()          # iter94: пустая база — не сбой
        return new

    def augment_phase_atomic(self, process_vars: Sequence[str],
                             mixture_vars: Sequence[str]) -> ProjectSchema:
        """§15.1.5 + §15.0.4: атомарная фаза «схема+схема» — ОДИН target, ОДИН bump.

        Несёт И append-process (T/P), И append-mixture (C) в ОДНОЙ новой версии;
        обе причины — в ``change_log`` (``append_param`` + ``append_mixture``).
        Миграции различают оси: process → ``known-constant(baseline-код)``,
        mixture → ``known-constant(0.0)`` (грань симплекса).
        """
        add_p = self._process_append_spec(process_vars)
        add_m = self._mixture_append_spec(mixture_vars)
        mig = self._process_migration(process_vars)
        mig.update(self._mixture_migration(mixture_vars))
        new = evolve_schema(self.current_schema, add_process=add_p,
                            add_mixture=add_m, migration=mig)
        self.schema_history.add(new)
        self.current_schema = new
        self.current_schema_version = int(new.version)
        self.refit_if_possible()          # iter94: пустая база — не сбой
        return new

    # ------------------------------------------------------------------
    # Движение границ ОБЛАСТИ (§15.0.3) — НЕ эволюция схемы (без bump)
    # ------------------------------------------------------------------
    def move_region(self, deltas: Mapping[str, "tuple"], *,
                    policy: str = POLICY_EXCLUDE,
                    intent: Optional[str] = None) -> RegionMove:
        """Подвинуть границы СУЩЕСТВУЮЩИХ компонентов через примитив move_bounds.

        Это REGION-операция (§15.0.3 / §15.2.4): ``schema_version`` НЕ растёт —
        состав схемы тот же, меняется лишь область (bounds). Версионные bump'ы —
        дело ``augment_phase_*`` (append переменной). Примитив :func:`move_bounds`
        классифицирует движение (relax/restrict/shift; rebalance → NotImplemented)
        и проверяет инварианты симплекс-замкнутости ДО применения.

        Точки общей базы НЕ удаляются (``self.points`` = история). После сужения
        выпавшие из новой области точки легально исключаются из активного pool
        (политика ``exclude``, см. :meth:`_migrated_points`), но восстановятся при
        обратном расширении (обратимость, §15.0.3.3). Для ``policy=error`` движение
        отклоняется, если хоть одна точка с измеренным Y выпадает (без потерь
        данных); ``boundary`` (проекция) для точек с измеренным Y запрещён.

        ``intent`` — необязательная пометка ЗАЧЕМ двигаем (economy/physical/ROI),
        пишется в журнал ``_region_moves``; примитив от неё не зависит.

        A0.5/A0.6: движение границы с происхождением ``hard`` ЗАПРЕЩЕНО (физика/
        закон/бюджет) — :class:`RegionMoveError`. Происхождение задаётся
        :meth:`set_border_origin` (дефолт ``soft``). Система не двигает молча:
        денежную триаду для ``soft``-упора готовит :meth:`border_money_triad`.
        """
        for var in deltas:
            if self.border_origin(var) == BORDER_HARD:
                raise RegionMoveError(
                    f"граница '{var}' помечена как hard (A0.5): движение запрещено "
                    f"по происхождению. Снимите hard-метку осознанно через "
                    f"set_border_origin('{var}', 'soft'), если это действительно "
                    f"мягкое ограничение.")
        move = move_bounds(self.current_schema, dict(deltas))

        # policy=error / boundary: проверить судьбу КАЖДОЙ активной точки заранее,
        # чтобы запретить молчаливую потерю (или запрещённую Y-проекцию) ДО
        # подмены области. handle_dropped_fixed поднимет RegionMoveError сам.
        if policy in (POLICY_ERROR, POLICY_BOUNDARY):
            for p in self._migrated_points():
                handle_dropped_fixed(p, move.region_after, policy=policy)

        self._drop_policy = policy
        self.current_schema = move.region_after
        # История хранит АКТУАЛЬНОЕ определение текущей версии (область после
        # движения) — миграция старых точек bounds-агностична (migrate_point не
        # читает old.bounds), поэтому замена объекта версии безопасна и нужна,
        # чтобы _mixture_region/_phase_candidates видели новую область.
        self.schema_history.versions = [
            move.region_after if s.version == move.region_after.version else s
            for s in self.schema_history.versions]
        self._region_moves.append({
            "move_type": move.move_type, "deltas": dict(deltas),
            "intent": intent, "policy": policy,
            "version": int(self.current_schema_version)})
        self.refit_if_possible()          # iter94: пустая база — не сбой
        return move

    # ------------------------------------------------------------------
    # §15.6 §6 / A0.5 — происхождение границ (hard/soft) + денежная триада
    # ------------------------------------------------------------------
    def border_origin(self, var: str) -> str:
        """Происхождение границы переменной (дефолт ``soft`` — можно двигать)."""
        return self._border_origin.get(var, BORDER_SOFT)

    def set_border_origin(self, var: str, origin: str) -> None:
        """Пометить границу ``var`` как ``hard`` (нельзя двигать) или ``soft``.

        A0.5: hard = физика/закон/бюджет. A0.6: метка — ОСОЗНАННОЕ решение
        пользователя; пометив hard, он запрещает молчаливое движение этой оси.
        """
        if origin not in (BORDER_HARD, BORDER_SOFT):
            raise ValueError(f"origin должен быть '{BORDER_SOFT}'|'{BORDER_HARD}', "
                             f"дано '{origin}'.")
        self._border_origin[var] = origin

    def border_money_triad(self, branch_id: str, var: str, side: str,
                           new_bound: float, composition_price_fn, *,
                           rho_property: str = "rho",
                           n_experiments: int = 10,
                           horizon: Optional[float] = None,
                           n_candidates: int = 400):
        """Денежная триада §6 для упора оптимума ветки в ``soft``-границу ``var``.

        Сравнивает лучшую цену изделия В ТЕКУЩЕЙ области с лучшей ожидаемой ценой
        ЗА расширенной границей (``var`` до ``new_bound``); экономия за период =
        ``Δprice_изд · V`` ветки, цена добычи = ``N · c_exp``, окупаемость
        сравнивается с горизонтом ветки (override на раунд через ``horizon``).

        ``hard``-граница ⇒ :class:`economic_stop.HardBoundaryError` (триада не
        предлагается, A0.5). Возвращает :class:`economic_stop.MoneyTriad`.

        ``composition_price_fn(Xc)`` — цена состава ₽/кг (зависит от состава);
        ``rho_property`` — имя GP-свойства плотности в общих суррогатах (§3).
        Это ПРЕДЛОЖЕНИЕ пользователю (A0.6): метод НЕ двигает границу.
        """
        from ..optimize.economic_stop import (boundary_signal,
                                               expected_price_improvement)
        if branch_id not in self.branches:
            raise KeyError(f"Нет ветки '{branch_id}'.")
        if rho_property not in self.surrogates:
            raise KeyError(f"Нет суррогата плотности '{rho_property}'. "
                           f"ρ должно быть полноценным GP-свойством (§3).")
        br = self.branches[branch_id]

        def _best_price(region_schema):
            reg = region_schema.mixture_block().as_simplex_region()
            mix = reg.random_points(int(n_candidates), seed=self.seed + 909)
            mix = np.atleast_2d(mix)
            if self.d > 0:
                rng = np.random.default_rng(self.seed + 910)
                proc = rng.uniform(0.0, 1.0, size=(mix.shape[0], self.d))
                Xc = np.hstack([mix, proc])
            else:
                Xc = mix
            pc = np.asarray(composition_price_fn(Xc), float).ravel()
            pred = self.surrogates[rho_property].predict(Xc)
            price = pc * np.asarray(pred.mean, float).ravel()
            return float(price.min()), Xc, pc, np.asarray(pred.std, float).ravel()

        price_cur, _, _, _ = _best_price(self.current_schema)
        # область ЗА границей: тот же примитив, но без применения движения
        widened = move_bounds(self.current_schema,
                              {var: _expand_delta(self.current_schema, var, side,
                                                  float(new_bound))}).region_after
        price_new, Xc_n, pc_n, sd_n = _best_price(widened)
        ei_price = float(expected_price_improvement(
            pc_n, self.surrogates[rho_property].predict(Xc_n).mean, sd_n,
            price_best=price_cur, seed=self.seed + 911).max())
        delta = max(price_cur - price_new, ei_price)

        H = br.resolve_horizon(horizon)
        return boundary_signal(
            var, side, self.border_origin(var),
            delta_price_item=delta, volume=br.volume,
            n_experiments=int(n_experiments), cost_exp=br.cost_exp, horizon=H)

    def flat_axis_at_border(self, branch_id: str, var: str, side: str,
                            new_bound: float, *, n_samples: int = 21,
                            cost_fn=None, cost_spec=None, cost_name: str = "cost",
                            tol: float = 1e-9):
        """A0.7-детектор: вырождена ли ось ``var`` для цели ветки (objective-gap).

        Строит ``objective_fn(t) -> d_overall`` ТЕКУЩЕЙ постановки ветки: варьирует
        ТОЛЬКО ось ``var`` (mixture-компонент с пропорциональной перенормировкой
        Σ=1 или process-координату), всё прочее держит у M8-оптимума ветки, и
        считает desirability через РЕАЛЬНУЮ :class:`Desirability` по ОБЩИМ
        суррогатам. Если задан ``cost_fn`` (``price_изд`` с ρ, §3), он входит как
        ``min``-свойство — тогда flat-статус честно ПЕРЕОЦЕНИВАЕТСЯ с ценой/ρ
        (§3 «Следствие»: ось, плоская без ρ, может стать не-плоской с ρ(...,P)).

        Возвращает :class:`economic_stop.FlatAxisResult`: ``flat`` ⇒ ось
        неидентифицируема, репортится ``objective_gap`` (Δd за границей), ``x_gap``
        = ``None`` (двигать переменную нечего, A0.7). Это ДИАГНОСТИКА (read-only).
        """
        from ..optimize.economic_stop import detect_flat_axis
        if branch_id not in self.branches:
            raise KeyError(f"Нет ветки '{branch_id}'.")
        if not self.surrogates:
            self.fit_surrogates()
        br = self.branches[branch_id]
        x_opt = np.asarray(self.optimize_xbest(branch_id).x, float).ravel()

        names = list(self.current_schema.mixture_names)
        proc_names = list(self.current_schema.process_names)
        if var in names:
            axis = names.index(var)                 # mixture-компонент
            lo, hi = _var_bounds(self.current_schema, var)
        elif var in proc_names:
            axis = self.q + proc_names.index(var)    # process в коде [0,1]
            lo, hi = 0.0, 1.0
        else:
            raise KeyError(f"'{var}' нет в текущей схеме (mixture/process).")

        is_mixture = var in names
        specs = dict(br.goal)
        if cost_fn is not None:
            from ..optimize.desirability import DesirabilitySpec
            specs[cost_name] = (cost_spec if cost_spec is not None
                                else DesirabilitySpec("min", low=0.0, high=1.0))
        desir = Desirability(specs)

        def _set_axis(t: float) -> np.ndarray:
            x = x_opt.copy()
            if is_mixture and self.q > 1:
                t = float(np.clip(t, 0.0, 1.0))
                others = [k for k in range(self.q) if k != axis]
                rest = float(x[others].sum())
                x[axis] = t
                if rest > 1e-12:
                    x[others] *= (1.0 - t) / rest
                else:
                    x[others] = (1.0 - t) / max(len(others), 1)
            else:
                x[axis] = float(t)
            return x

        def objective_fn(ts) -> np.ndarray:
            ts = np.atleast_1d(np.asarray(ts, float))
            X = np.vstack([_set_axis(t) for t in ts])
            props = {n: self.surrogates[n].predict(X).mean for n in br.goal}
            if cost_fn is not None:
                props[cost_name] = np.asarray(cost_fn(X), float).ravel()
            return desir.overall(props)

        samples = np.linspace(lo, hi, int(n_samples))
        border_value = hi if side == "upper" else lo
        return detect_flat_axis(var, objective_fn, samples,
                                border_value=float(border_value),
                                beyond_value=float(new_bound), tol=float(tol))



    # -- вспомогательные построители схем -------------------------------
    def _process_append_spec(self, process_vars, bounds=None):
        out = []
        for nm in self._ordered_process(process_vars):
            j = self._full_proc.names.index(nm)
            if bounds and nm in bounds:
                lo, hi = bounds[nm]
            else:
                lo, hi = self._full_proc.lower[j], self._full_proc.upper[j]
            out.append((nm, float(lo), float(hi)))
        return out

    def _process_migration(self, process_vars):
        mig = {}
        for nm in self._ordered_process(process_vars):
            j = self._full_proc.names.index(nm)
            lo, hi = self._full_proc.lower[j], self._full_proc.upper[j]
            code = float(self.baseline[self.q_full + j])
            real = lo + code * (hi - lo)          # known-constant хранит РЕАЛ
            mig[nm] = known_constant(real)
        return mig

    def _ordered_mixture(self, names: Sequence[str]) -> List[str]:
        """Имена mixture-компонентов в каноническом (полном) порядке."""
        order = list(self._full_mix.names)
        return [nm for nm in order if nm in set(names)]

    def _mixture_append_spec(self, mixture_vars, bounds=None):
        out = []
        for nm in self._ordered_mixture(mixture_vars):
            i = self._full_mix.names.index(nm)
            if bounds and nm in bounds:
                lo, hi = bounds[nm]
            else:
                lo, hi = self._full_mix.lower[i], self._full_mix.upper[i]
            out.append((nm, float(lo), float(hi)))
        return out

    def _mixture_migration(self, mixture_vars):
        # §15.0.4: грань симплекса C=0 — РЕАЛЬНАЯ доля (не code-трансформ куба)
        return {nm: known_constant(0.0)
                for nm in self._ordered_mixture(mixture_vars)}

    # ------------------------------------------------------------------
    # Полный физический вектор для оракула / хранение точки (§15.1.2)
    # ------------------------------------------------------------------
    def _to_full(self, coords_cur: np.ndarray) -> np.ndarray:
        """Координаты ТЕКУЩЕЙ схемы → ПОЛНЫЙ физический вектор для оракула.

        Mixture (q) копируется как есть; текущие process-координаты — ПРЕФИКС
        полного process-блока, недостающие достраиваются baseline'ом.
        """
        coords_cur = np.asarray(coords_cur, float).ravel()
        q_cur = self.q
        mix_cur = coords_cur[:q_cur]
        proc_cur = coords_cur[q_cur:]
        # mixture: отсутствующие компоненты достраиваются ГРАНЬЮ симплекса 0
        # (§15.0.4), НЕ baseline — оракул считает истину при C=0 (Σ сходится:
        # A+B+0=1). process: недостающие — baseline (внутренняя точка куба).
        mix_full = np.zeros(self.q_full)
        mix_full[:mix_cur.size] = mix_cur
        proc_full = self.baseline[self.q_full:self.q_full + self.d_full].copy()
        if proc_cur.size:
            # iter102: код текущей фазы → ФИЗИКА (границы текущей схемы) → код
            # ПОЛНОЙ схемы. После move_region по process-оси границы фазы ≠
            # границам полной схемы, и прямое копирование кода отдавало бы
            # оракулу другой режим. При равных границах — тождество.
            proc_full[:proc_cur.size] = self._full_proc.to_code(
                self._proc_code_to_real(proc_cur))[:proc_cur.size]
        return np.concatenate([mix_full, proc_full])

    # ------------------------------------------------------------------
    # iter102: PROCESS — физика в точке, код [0,1] лишь под конкретную схему
    # ------------------------------------------------------------------
    def _proc_code_to_real(self, proc_code: np.ndarray) -> np.ndarray:
        """Код process-осей ТЕКУЩЕЙ схемы → физические единицы (n или d)."""
        pb = self.current_schema.process_block()
        if pb is None:
            return np.asarray(proc_code, float)
        return pb.from_code(np.asarray(proc_code, float))

    def _proc_real_to_code(self, proc_real: np.ndarray) -> np.ndarray:
        """Физические единицы process-осей → код ТЕКУЩЕЙ схемы."""
        pb = self.current_schema.process_block()
        if pb is None:
            return np.asarray(proc_real, float)
        return pb.to_code(np.asarray(proc_real, float))

    def _from_full_process(self, proc_full_code: np.ndarray) -> np.ndarray:
        """Код process-осей ПОЛНОЙ схемы → код ТЕКУЩЕЙ (префикс ``d`` осей).

        Обратное к :meth:`_to_full` по process-части: через физику, чтобы
        границы фазы (после move_region) и полной схемы не путались.
        """
        if self.d == 0 or self._full_proc is None:
            return np.empty(0)
        real = self._full_proc.from_code(np.asarray(proc_full_code, float))
        return self._proc_real_to_code(real[:self.d])

    def _measure(self, coords_cur: np.ndarray) -> np.ndarray:
        """Измерить набор current-координат оракулом (ПО ВСЕМ P свойствам)."""
        Xc = np.atleast_2d(coords_cur)
        full = np.vstack([self._to_full(r) for r in Xc])
        return np.atleast_2d(self.oracle.evaluate(full))

    def _coords_cur_to_real_dict(self, coords_cur: np.ndarray) -> Dict[str, float]:
        """iter110: вектор текущей схемы → словарь физических значений ``{var: val}``.

        Mixture-компоненты — доли (как есть; отсутствующие из полной схемы — 0.0),
        process-оси — физические единицы через ``pb.from_code`` (независимо от
        последующих ``move_region``).
        """
        coords_cur = np.asarray(coords_cur, float).ravel()
        out: Dict[str, float] = {}
        mix_cur = coords_cur[:self.q]
        for j, nm in enumerate(self.current_schema.mixture_names):
            out[str(nm)] = float(mix_cur[j])
        if self._full_mix is not None:
            for nm in self._full_mix.names:
                out.setdefault(str(nm), 0.0)
        if self.d > 0:
            proc_real = self._proc_code_to_real(coords_cur[self.q:self.q + self.d])
            for j, nm in enumerate(self.current_schema.process_names):
                out[str(nm)] = float(proc_real[j])
        if self._full_proc is not None:
            # отсутствующие в текущей фазе process-оси — на baseline в физике
            base_full = self.baseline[self.q_full:self.q_full + self.d_full]
            base_real = self._full_proc.from_code(base_full)
            for j, nm in enumerate(self._full_proc.names):
                out.setdefault(str(nm), float(base_real[j]))
        return out

    def _make_point(self, coords_cur: np.ndarray, y_row: np.ndarray,
                    origin: str, block: Optional[int] = None,
                    covariates: Optional[Mapping[str, float]] = None,
                    missing_reasons: Optional[Mapping[str, str]] = None,
                    note: Optional[str] = None,
                    material_lots: Optional[Mapping[str, str]] = None
                    ) -> DataPoint:
        coords_cur = np.asarray(coords_cur, float).ravel()
        X: Dict[str, List[float]] = {}
        if self.q > 0:
            X[MIXTURE] = [float(v) for v in coords_cur[:self.q]]
        if self.d > 0:
            # iter102: точка хранит ФИЗИЧЕСКИЕ значения process-осей. Код
            # кандидата (Sobol в [0,1]) интерпретируется по границам ТЕКУЩЕЙ
            # схемы ровно здесь, один раз — дальше границы могут двигаться, а
            # режим, при котором снят опыт, остаётся тем, что напечатан в наряде.
            X[PROCESS] = [float(v) for v in self._proc_code_to_real(
                coords_cur[self.q:self.q + self.d])]
        # iter98: NaN в строке Y — это «измерение не проводилось» (§13.7
        # MISSING), а не число. Хранится сентинелом, в модель не попадает.
        Y: Dict[str, Any] = {}
        for i, name in enumerate(self.property_names):
            v = float(y_row[i])
            Y[name] = MISSING if not np.isfinite(v) else v
        tag: Dict[str, Any] = {"origin": origin,
                               "schema_version": self.current_schema_version}
        # iter98: ПРИЧИНА непроведённого измерения — per-point метаданные
        # (как covariates): «образец не получен, SurfaceQuality=1». Через
        # полгода «почему не измерено» важнее «что». Пишется только для
        # откликов, которые действительно MISSING.
        if missing_reasons:
            reasons = {str(k): str(v).strip()
                       for k, v in missing_reasons.items()
                       if k in Y and is_missing(Y[k]) and str(v).strip()}
            if reasons:
                tag[MISSING_REASONS_TAG] = reasons
        # iter37 (п.2): индикатор кампании/геометрии — метаданные, которые
        # постфактум не восстанавливаются. Фаза = schema_version (уже в теге),
        # партия = block; сюда добавляются метка кампании и отпечаток активной
        # phr-спеки (какая геометрия породила точку).
        if self.campaign_label:
            tag["campaign"] = str(self.campaign_label)
        if self.phr_spec is not None:
            tag["spec_hash"] = self.phr_spec.spec_hash()
        if block is not None:
            tag["block"] = int(block)       # партия/день измерения (blocking)
        # P3.1: ковариаты (телеметрия прогона) — per-point метаданные, как
        # block: НЕ входят в Y/суррогаты, но переживают миграцию/сериализацию.
        if covariates:
            tag["covariates"] = {str(k): float(v)
                                 for k, v in covariates.items()}
        # iter110: снимок партий сырья на момент фиксации опыта (per-point
        # snapshot), чтобы смена лота сырья в кампании не перезаписывала
        # прошлое уже измеренных опытов.
        lots_src = (material_lots if material_lots is not None
                    else (self.material_lots or None))
        if lots_src:
            lots_clean = {str(k): str(v).strip()
                          for k, v in lots_src.items()
                          if str(v or "").strip()}
            if lots_clean:
                tag[MATERIAL_LOTS_TAG] = lots_clean
        # iter110: текстовая заметка оператора/технолога по точке
        note_s = str(note or "").strip() if note is not None else ""
        if note_s:
            tag[POINT_NOTE_TAG] = note_s
        return DataPoint(schema_version=self.current_schema_version,
                         X=X, Y=Y, origin_tag=tag)

    # ------------------------------------------------------------------
    # Blocking (партии/дни): стартовый — ОПТИМАЛЬНЫЙ, добор — НОВЫЙ блок
    # ------------------------------------------------------------------
    def seed_block_labels(self, X: Any) -> np.ndarray:
        """Метки блоков СТАРТОВОГО дизайна (оптимальный стартовый blocking).

        Разбивает предложенные seed-точки на ``n_blocks_start`` партий
        interchange-алгоритмом по log det блочной модели Шеффе на MIXTURE-долях
        (:func:`design.blocking.assign_blocks_start`). Детерминированно по
        ``self.seed`` ⇒ показ (``propose_seed``) и фиксация (``commit_seed``)
        дают ОДНИ И ТЕ ЖЕ метки. ``n_blocks_start<=1`` → все точки в блоке 1.
        """
        X = np.atleast_2d(np.asarray(X, float))
        n = len(X)
        nb = max(1, int(getattr(self, "n_blocks_start", 1)))
        if n == 0 or nb <= 1:
            return np.ones(n, dtype=int)
        blk = assign_blocks_start(X[:, :self.q], nb, model=self.gp_mean_model,
                                  n_restarts=self.n_restarts, seed=self.seed)
        return np.asarray(blk.labels, dtype=int)

    def _next_block(self) -> int:
        """Следующий свободный номер блока общей базы (добор = НОВЫЙ блок).

        Sequential blocking: каждая партия добора (commit-раунд) измеряется в
        другое время/из другого замеса, чем база, и получает следующий номер.
        Точки без метки (старые проекты) считаются блоком 1.
        """
        blocks = [int(p.origin_tag.get("block", 1)) for p in self.points]
        return (max(blocks) + 1) if blocks else 1

    def point_blocks(self) -> List[int]:
        """Метки блоков АКТИВНЫХ точек (в порядке ``self.X``; нет метки → 1)."""
        return [int(p.origin_tag.get("block", 1))
                for p in self._migrated_points()]

    def blocking_summary(self) -> Dict[str, Any]:
        """Диагностика блочной структуры активной базы (цена блокировки).

        Считает :func:`design.blocking.blocking_diagnostics` по MIXTURE-долям
        активных точек и их меткам блоков: D-эфф. с блоками/без, потерю
        информации модельных термов (дополнение Шура). Пустая база →
        ``{"n_blocks": 0, "block_sizes": {}}``.
        """
        mig = self._migrated_points()
        if not mig:
            return {"n_blocks": 0, "block_sizes": {}}
        Xc = composite_matrix(self.current_schema, mig)
        labels = [int(p.origin_tag.get("block", 1)) for p in mig]
        return blocking_diagnostics(Xc[:, :self.q], labels, self.gp_mean_model)

    # ------------------------------------------------------------------
    # Ведущая база (DataPoint) ⇄ производные numpy-кэши на ТЕКУЩЕЙ схеме
    # ------------------------------------------------------------------
    def _migrated_points(self, *, include_outside: bool = False
                         ) -> List[DataPoint]:
        """Активные точки базы, мигрированные к ТЕКУЩЕЙ схеме (§13.7 + §15.0.3).

        Различает ДВА механизма выпадения точки:
          * **сбой миграции** (``migrate_point``→None: нет политики/несовместимый
            состав) — БАГ конфигурации, всегда ``RuntimeError``;
          * **вне текущей области** (миграция прошла, но точка не в
            ``current_schema`` после движения границ ``move_region``) — ЛЕГАЛЬНОЕ
            выпадение по политике ``exclude`` (§15.0.3.3): точка остаётся в
            ``self.points`` (история ≠ активный pool), при обратном расширении
            области снова пройдёт ``point_in_region`` ⇒ вернётся (обратимость).

        ``include_outside=True`` (iter104) — вернуть и точки вне области: вся
        ИСТОРИЯ проекта в координатах текущей схемы. Нужна суррогатам с
        областью обучения ``history`` (:meth:`set_training_scope`): их
        обучающая выборка — не активный пул. Сбой миграции — ошибка в обоих
        режимах.

        baseline закрытых ранее параметров уходит в ``known-constant`` миграции;
        ИЗМЕРЕННЫЕ Y возвращаются из исходных точек дословно (responses схемы
        раннера пусты — свойства от оракула).
        """
        if not self.points:
            return []
        used: List[DataPoint] = []
        migration_failed: List[DataPoint] = []
        for src in self.points:
            old = self.schema_history.get(src.schema_version)
            mig = migrate_point(src, old, self.current_schema)
            if mig is None:
                migration_failed.append(src)            # ось migration — баг
                continue
            if not include_outside and \
                    not point_in_region(mig, self.current_schema):
                continue                                # вне области — exclude (история)
            mig.Y = dict(src.Y)                         # измеренные Y дословно
            used.append(mig)
        if migration_failed:
            raise RuntimeError(
                f"{len(migration_failed)} точек не мигрировали к схеме "
                f"v{self.current_schema_version} — проверь политику миграции.")
        return used


    def _rebuild_arrays(self) -> None:
        mig = self._migrated_points()
        if not mig:
            self.X = None; self.Y = None; self.origin = []
            return
        self.X = composite_matrix(self.current_schema, mig)
        # iter98: MISSING (§13.7) → NaN в numpy-кэше. Это ЕДИНСТВЕННОЕ место,
        # где сентинел становится числом, и это число — NaN, а не 0/среднее:
        # любой потребитель ``Y`` обязан маскировать его сам (fit_surrogates,
        # _measured_desirability, response_coverage).
        self.Y = np.asarray(
            [[(np.nan if is_missing(p.Y.get(name, MISSING))
               else float(p.Y[name])) for name in self.property_names]
             for p in mig], float)
        self.origin = [p.origin_tag.get("origin", "seed") for p in mig]

    def _not_excluded_mask(self, points: Sequence[DataPoint],
                           prop_name: str) -> np.ndarray:
        """iter110: булева маска «ячейка НЕ помечена как мягкий выброс»."""
        return np.asarray(
            [prop_name not in (p.origin_tag.get(EXCLUDED_RESPONSES_TAG) or {})
             for p in points], dtype=bool)

    # ------------------------------------------------------------------
    # Общая модель проекта (GP на каждое свойство, составные координаты)
    # ------------------------------------------------------------------
    def fit_surrogates(self) -> None:
        """Обучить суррогат КАЖДОГО свойства на его ИЗМЕРЕННЫХ точках.

        iter98: столбец ``Y[:, i]`` маскируется по конечности отдельно для
        каждого свойства — точка с непроведённым измерением Opacity остаётся
        в обучении Gloss/SurfaceQuality (те измерены). Свойство без единого
        измерения суррогата не получает (в ``surrogates`` его нет —
        потребители и так проверяют ``name in self.surrogates``), а причина
        видна в :meth:`surrogate_coverage`. Подстановок (0, среднее) НЕТ:
        отравленную модель нельзя отладить (§13.7).

        iter104 (§16.2.1.5): обучающая выборка отклика определяется его
        ОБЛАСТЬЮ ОБУЧЕНИЯ (:meth:`training_scope`): ``active`` — активный
        пул ``X``/``Y`` (как прежде, бит-в-бит); ``history`` — вся история
        проекта в координатах текущей схемы, включая точки, выпавшие из
        области после ``move_region``. Кэши ``X``/``Y`` остаются активным
        пулом в обоих случаях: измеренный рекорд ветки (``d_best``) обязан
        лежать в области — область обучения на это не влияет.

        iter110: мягко исключённые выбросы (``origin_tag["excluded_responses"]``)
        пропускаются при обучении суррогата, но сырое число в ``DataPoint.Y``
        и ``self.Y`` сохраняется без искажений.
        """
        self._rebuild_arrays()
        if self.X is None or len(self.X) == 0:
            raise RuntimeError("Нет данных: сначала seed_initial().")
        self.surrogates = {}
        self._surrogate_n_train: Dict[str, int] = {}
        act_pts = self._migrated_points()
        hist: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        hist_pts: Optional[List[DataPoint]] = None
        hist_blocks: Optional[np.ndarray] = None
        act_blocks = np.asarray(self.point_blocks(), dtype=int)
        for i, name in enumerate(self.property_names):
            if self.training_scope(name) == SCOPE_HISTORY:
                if hist is None:            # лениво: история нужна не всегда
                    hist = self._history_arrays()
                    hist_pts = self._migrated_points(include_outside=True)
                    hist_blocks = np.asarray(self._history_blocks(), dtype=int)
                Xtr, col, btr, pts = hist[0], hist[1][:, i], hist_blocks, hist_pts
            else:
                Xtr, col, btr, pts = self.X, self.Y[:, i], act_blocks, act_pts
            mask = np.isfinite(col) & self._not_excluded_mask(pts, name)
            n_meas = int(mask.sum())
            self._surrogate_n_train[name] = n_meas
            if n_meas == 0:
                continue
            tf_cfg = self._response_transforms.get(name) or {}
            tf_kind = str(tf_cfg.get("kind", "none"))
            tf_params = {k: v for k, v in tf_cfg.items() if k != "kind"}
            gp = GPExpert(mean_model=self.gp_mean_model, kernel=self.gp_kernel,
                          seed=self.seed, n_restarts=self.n_restarts,
                          y_transform=tf_kind, y_transform_params=tf_params)
            blk_arg = btr[mask] if btr is not None and len(btr) == len(col) else None
            self.surrogates[name] = gp.fit(Xtr[mask], col[mask], blocks=blk_arg)

    def _history_blocks(self) -> List[int]:
        """iter106: метки блоков ВСЕЙ истории в порядке :meth:`_history_arrays`."""
        return [int(p.origin_tag.get("block", 1))
                for p in self._migrated_points(include_outside=True)]

    def block_effects_report(self) -> List[Dict[str, Any]]:
        """iter106: read-only диагностика блок-эффектов по всем обученным свойствам.

        Возвращает список словарей по свойствам в порядке ``property_names``:
        ``property, n_train, n_blocks, block_effects, effect_span, f_stat,
        p_value, significant_005``.
        """
        rows: List[Dict[str, Any]] = []
        for name in self.property_names:
            gp = self.surrogates.get(name)
            if gp is None:
                continue
            eff = dict(getattr(gp, "block_effects_", {}) or {})
            st_d = getattr(gp, "block_stats_", None)
            pval = (float(st_d["p_value"]) if st_d is not None
                    and np.isfinite(st_d.get("p_value", np.nan)) else None)
            fstat = (float(st_d["f_stat"]) if st_d is not None
                     and np.isfinite(st_d.get("f_stat", np.nan)) else None)
            span = (float(st_d["effect_span"]) if st_d is not None
                    else 0.0)
            rows.append({
                "property": name,
                "n_train": int(self._surrogate_n_train.get(name, 0)),
                "n_blocks": int(len(eff)) if eff else 1,
                "block_effects": eff,
                "effect_span": span,
                "f_stat": fstat,
                "p_value": pval,
                "significant_005": (bool(pval < 0.05) if pval is not None else False),
            })
        return rows

    def surrogate_cv_report(self, properties: Optional[Sequence[str]] = None, *,
                            n_splits: int = 5, seed: Optional[int] = None
                            ) -> List[Dict[str, Any]]:
        """iter108: честная K-fold кросс-валидация обученных суррогатов (read-only).

        Для каждого свойства из ``properties`` (по умолчанию — все обученные)
        вызывает :meth:`GPExpert.cv_scores` с полным переобучением тренда,
        блоков и GP на каждом фолде (без утечки тренда, в отличие от быстрого
        ``loo_scores``). Возвращает список словарей:
        ``property, scope, n, n_splits, rmse, r2, nlpd, cov95, mean_model``.
        """
        names = (list(self.property_names) if properties is None
                 else [str(p) for p in properties])
        unknown = [p for p in names if p not in self.prop_index]
        if unknown:
            raise KeyError(f"Свойства {unknown} не найдены в проекте "
                           f"{self.property_names}.")
        act_pts = self._migrated_points()
        hist: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        hist_pts: Optional[List[DataPoint]] = None
        hist_blocks: Optional[np.ndarray] = None
        act_blocks = np.asarray(self.point_blocks(), dtype=int)
        rows: List[Dict[str, Any]] = []
        for name in names:
            gp = self.surrogates.get(name)
            if gp is None:
                continue
            i = self.prop_index[name]
            scope = self.training_scope(name)
            if scope == SCOPE_HISTORY:
                if hist is None:
                    hist = self._history_arrays()
                    hist_pts = self._migrated_points(include_outside=True)
                    hist_blocks = np.asarray(self._history_blocks(), dtype=int)
                Xtr, col, btr, pts = hist[0], hist[1][:, i], hist_blocks, hist_pts
            else:
                Xtr, col, btr, pts = self.X, self.Y[:, i], act_blocks, act_pts
            mask = np.isfinite(col) & self._not_excluded_mask(pts, name)
            blk_arg = (btr[mask] if btr is not None and len(btr) == len(col)
                       else None)
            sc = gp.cv_scores(
                Xtr[mask], col[mask], blocks=blk_arg,
                n_splits=int(n_splits),
                seed=(self.seed if seed is None else int(seed)),
            )
            rows.append({
                "property": name,
                "scope": scope,
                "mean_model": type(gp.mean_).__name__,
                "y_transform": str(getattr(gp, "y_transform", "none")),
                **sc,
            })
        return rows

    # ------------------------------------------------------------------
    # iter111: Output Warping — per-response трансформации и CV-сравнение
    # ------------------------------------------------------------------
    def _validate_response_transform(self, kind: str,
                                     params: Dict[str, Any]) -> Dict[str, Any]:
        k = str(kind or "none").strip().lower()
        if k not in OUTPUT_TRANSFORMS:
            raise ValueError(
                f"Неизвестный y_transform '{kind}': допустимы {OUTPUT_TRANSFORMS}.")
        cfg: Dict[str, Any] = {"kind": k}
        if k == "logit":
            if "lo" not in params or "hi" not in params:
                raise ValueError(
                    "y_transform='logit' требует границы lo и hi (lo < hi).")
            lo, hi = float(params["lo"]), float(params["hi"])
            if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
                raise ValueError(
                    f"y_transform='logit': требуется lo < hi, дано ({lo}, {hi}).")
            cfg["lo"] = lo
            cfg["hi"] = hi
            if "eps" in params and params["eps"] is not None:
                eps = float(params["eps"])
                if not (0.0 < eps < 0.25):
                    raise ValueError(
                        f"y_transform='logit': eps должен быть в (0, 0.25), дано {eps}.")
                cfg["eps"] = eps
        elif k == "log" and "shift" in params and params["shift"] is not None:
            cfg["shift"] = float(params["shift"])
        elif k == "yeo_johnson" and "lmbda" in params and params["lmbda"] is not None:
            cfg["lmbda"] = float(params["lmbda"])
        return cfg

    def set_response_transform(self, response: str, kind: Optional[str], *,
                               refit: bool = True, **params: Any
                               ) -> Dict[str, Any]:
        """iter111: задать/снять трансформацию отклика (none|log|yeo_johnson|logit)."""
        resp = str(response)
        if resp not in self.prop_index:
            raise KeyError(
                f"Отклик '{resp}' не среди свойств оракула {list(self.property_names)}.")
        k = "none" if kind is None else str(kind).strip().lower()
        prev = self.response_transform(resp)
        if k == "none":
            self._response_transforms.pop(resp, None)
            after: Dict[str, Any] = {"kind": "none"}
        else:
            cfg = self._validate_response_transform(k, dict(params))
            self._response_transforms[resp] = cfg
            after = dict(cfg)
        if refit and self.points:
            self.fit_surrogates()
        return {"response": resp, "before": prev, "after": after}

    def response_transform(self, response: str) -> Dict[str, Any]:
        """iter111: текущая конфигурация трансформации отклика (копия)."""
        resp = str(response)
        if resp not in self.prop_index:
            raise KeyError(
                f"Отклик '{resp}' не среди свойств оракула {list(self.property_names)}.")
        cfg = self._response_transforms.get(resp)
        return dict(cfg) if cfg else {"kind": "none"}

    def response_transforms(self) -> Dict[str, Dict[str, Any]]:
        """iter111: все заданные (не-none) трансформации откликов (копия)."""
        return {k: dict(v) for k, v in self._response_transforms.items()}

    def compare_response_transforms(
        self, response: str,
        candidates: Optional[Sequence[Any]] = None, *,
        n_splits: int = 5, seed: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """iter111: честное K-fold CV сравнение output warping для отклика (read-only)."""
        resp = str(response)
        if resp not in self.prop_index:
            raise KeyError(
                f"Отклик '{resp}' не среди свойств оракула {list(self.property_names)}.")
        if self.X is None or len(self.X) == 0:
            self._rebuild_arrays()
        i = self.prop_index[resp]
        scope = self.training_scope(resp)
        if scope == SCOPE_HISTORY:
            hist = self._history_arrays()
            pts = self._migrated_points(include_outside=True)
            btr = np.asarray(self._history_blocks(), dtype=int)
            Xtr, col = hist[0], hist[1][:, i]
        else:
            pts = self._migrated_points()
            btr = np.asarray(self.point_blocks(), dtype=int)
            Xtr, col = self.X, self.Y[:, i]
        mask = np.isfinite(col) & self._not_excluded_mask(pts, resp)
        Xm, ym = Xtr[mask], col[mask]
        bm = btr[mask] if btr is not None and len(btr) == len(col) else None

        if candidates is None:
            specs: List[Dict[str, Any]] = [{"kind": "none"}]
            if ym.size > 0 and float(np.min(ym)) > 0.0:
                specs.append({"kind": "log"})
            specs.append({"kind": "yeo_johnson"})
        else:
            specs = []
            for c in candidates:
                if isinstance(c, str):
                    specs.append(self._validate_response_transform(c, {}))
                elif isinstance(c, Mapping):
                    k = str(c.get("kind", "none"))
                    p = {kk: vv for kk, vv in c.items() if kk != "kind"}
                    specs.append(self._validate_response_transform(k, p))
                else:
                    raise TypeError(f"Неподдерживаемый spec кандидата: {c!r}.")

        cv_seed = self.seed if seed is None else int(seed)
        rows: List[Dict[str, Any]] = []
        for sp in specs:
            k = sp["kind"]
            p = {kk: vv for kk, vv in sp.items() if kk != "kind"}
            gp = GPExpert(
                mean_model=self.gp_mean_model, kernel=self.gp_kernel,
                seed=self.seed, n_restarts=self.n_restarts,
                y_transform=k, y_transform_params=p,
            )
            sc = gp.cv_scores(Xm, ym, blocks=bm, n_splits=int(n_splits), seed=cv_seed)
            rows.append({
                "property": resp,
                "y_transform": k,
                "params": dict(p),
                "scope": scope,
                **sc,
            })
        return rows

    def _history_arrays(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """iter104: ``(X, Y, inside)`` ВСЕЙ истории в координатах текущей
        схемы (активный пул + точки вне области); MISSING → NaN как в
        :meth:`_rebuild_arrays`; ``inside`` — булева маска «точка лежит в
        текущей области». Пустая база — пустые массивы."""
        mig = self._migrated_points(include_outside=True)
        if not mig:
            return (np.empty((0, self.dim)),
                    np.empty((0, len(self.property_names))),
                    np.empty(0, bool))
        X = np.asarray(composite_matrix(self.current_schema, mig), float)
        Y = np.asarray(
            [[(np.nan if is_missing(p.Y.get(name, MISSING))
               else float(p.Y[name])) for name in self.property_names]
             for p in mig], float)
        inside = np.asarray([point_in_region(p, self.current_schema)
                             for p in mig], bool)
        return X, Y, inside

    def surrogate_coverage(self) -> Dict[str, Dict[str, Any]]:
        """iter98: на скольких точках обучен суррогат каждого свойства.

        ``{свойство → {n_train, n_base, n_missing, fitted[, scope]}}`` по
        ОБУЧАЮЩЕЙ выборке свойства: для области ``active`` — активная база
        (мигрированные к текущей схеме точки, как ``X``/``Y``), для
        ``history`` (iter104) — вся история в координатах текущей схемы;
        ключ ``scope`` появляется только при области ``history``. ``n_base``
        — размер этой выборки, ``n_train`` — сколько в ней измерено.
        Read-only. Отличие от ``response_coverage`` (campaign.py): там — по
        всей истории ``points`` всегда, здесь — по тому, что реально видит
        модель.
        """
        out: Dict[str, Dict[str, Any]] = {}
        n_act = 0 if self.Y is None else int(len(self.Y))
        act_pts = self._migrated_points() if n_act > 0 else []
        hist_Y: Optional[np.ndarray] = None
        hist_pts: Optional[List[DataPoint]] = None
        for i, name in enumerate(self.property_names):
            scope = self.training_scope(name)
            if scope == SCOPE_HISTORY:
                if hist_Y is None:
                    hist_Y = self._history_arrays()[1]
                    hist_pts = self._migrated_points(include_outside=True)
                col: Optional[np.ndarray] = hist_Y[:, i]
                pts = hist_pts
                n_base = int(len(hist_Y))
            else:
                col = None if self.Y is None else self.Y[:, i]
                pts = act_pts
                n_base = n_act
            if col is None or n_base == 0:
                n_meas, n_miss, n_excl = 0, 0, 0
            else:
                fin = np.isfinite(col)
                not_excl = self._not_excluded_mask(pts, name)
                n_miss = int((~fin).sum())
                n_excl = int((fin & (~not_excl)).sum())
                n_meas = int((fin & not_excl).sum())
            entry: Dict[str, Any] = {
                "n_train": n_meas, "n_base": n_base,
                "n_missing": n_miss,
                "fitted": name in self.surrogates,
            }
            if n_excl > 0:
                entry["n_excluded"] = n_excl
            if scope != SCOPE_ACTIVE:
                entry["scope"] = scope
            out[name] = entry
        return out

    # ------------------------------------------------------------------
    # iter104 (§16.2.1.5): ОБЛАСТЬ ОБУЧЕНИЯ суррогата по отклику
    # ------------------------------------------------------------------
    def set_training_scope(self, response: str, scope: str) -> None:
        """iter104: задать область обучения суррогата отклика.

        ``scope`` — :data:`SCOPE_ACTIVE` (активный пул; дефолт) или
        :data:`SCOPE_HISTORY` (вся история проекта, включая точки вне текущей
        области). Отклик не среди свойств — ``KeyError``; неизвестная область
        — ``ValueError``. Суррогаты переобучаются сразу (если база непуста):
        оставить модель, обученную на другой выборке, молча нельзя (A0.6).

        Когда история уместна: сужение области — «область интереса» при той
        же физике снаружи (точки за границей опирают модель на кромке и
        держат σ честной). Когда НЕТ: сужение вызвано сменой режима (другое
        сырьё, оборудование, температура ниже желатинизации) — снаружи
        другая функция в тех же координатах, и общие гиперпараметры GP
        искривятся под неё. Различить помогает
        :meth:`training_scope_diagnostics` (LOO на активных точках).
        """
        if response not in self.property_names:
            raise KeyError(f"Отклик '{response}' не среди свойств оракула "
                           f"{self.property_names}.")
        if scope not in TRAINING_SCOPES:
            raise ValueError(f"Область обучения: {TRAINING_SCOPES}, дано "
                             f"'{scope}'.")
        if scope == SCOPE_ACTIVE:
            self._training_scope.pop(str(response), None)
        else:
            self._training_scope[str(response)] = str(scope)
        self.refit_if_possible()

    def training_scope(self, response: str) -> str:
        """iter104: область обучения суррогата отклика (``active`` по умолчанию)."""
        if response not in self.property_names:
            raise KeyError(f"Отклик '{response}' не среди свойств оракула "
                           f"{self.property_names}.")
        return self._training_scope.get(str(response), SCOPE_ACTIVE)

    def training_scopes(self) -> Dict[str, str]:
        """iter104: ``{отклик: область обучения}`` по всем свойствам (копия)."""
        return {n: self.training_scope(n) for n in self.property_names}

    def training_scope_diagnostics(self, response: str) -> Dict[str, Any]:
        """iter104: сравнить области обучения отклика LOO на АКТИВНЫХ точках.

        Обучает две модели отклика — на активном пуле и на всей истории — и
        оценивает обе leave-one-out по ИЗМЕРЕННЫМ точкам активного пула
        (:meth:`GPExpert.loo_scores`, фиксированные гиперпараметры): именно
        там модель работает для веток. Возвращает::

            {"response", "scope_now", "n_active", "n_history", "n_outside",
             "active":  {"loo_logp", "loo_rmse"},
             "history": {"loo_logp", "loo_rmse"},
             "history_helps": bool | None, "note": str}

        ``history_helps`` — у модели на истории LOO-логплотность на активных
        точках выше (внешние точки согласованы с внутренними — та же
        физика); ``False`` — ниже (снаружи другой режим, история вредит);
        ``None`` — сравнивать нечего (нет точек вне области или измерений
        мало). Read-only: модели проекта не трогает, состояние не меняет.
        Это рекомендация, не решение — область переключает технолог
        (:meth:`set_training_scope`).
        """
        if response not in self.property_names:
            raise KeyError(f"Отклик '{response}' не среди свойств оракула "
                           f"{self.property_names}.")
        i = self.prop_index[response]
        self._rebuild_arrays()
        hist_X, hist_Y, inside = self._history_arrays()
        n_active = 0 if self.X is None else int(len(self.X))
        n_hist = int(len(hist_X))
        out: Dict[str, Any] = {
            "response": str(response),
            "scope_now": self.training_scope(response),
            "n_active": n_active, "n_history": n_hist,
            "n_outside": n_hist - n_active,
            "active": {"loo_logp": None, "loo_rmse": None},
            "history": {"loo_logp": None, "loo_rmse": None},
            "history_helps": None, "note": ""}
        if n_active == 0:
            out["note"] = "активный пул пуст — сравнивать нечего."
            return out
        act_mask = np.isfinite(self.Y[:, i])
        n_meas_act = int(act_mask.sum())
        if n_meas_act < 3:
            out["note"] = (f"в активном пуле измерено {n_meas_act} точек по "
                           f"«{response}» — для LOO мало (нужно ≥ 3).")
            return out
        hist_mask = np.isfinite(hist_Y[:, i])
        if int((hist_mask & ~inside).sum()) == 0:
            out["note"] = (f"измеренных точек «{response}» вне области нет — "
                           f"области обучения совпадают.")
            return out
        act_blocks = np.asarray(self.point_blocks(), dtype=int)
        hist_blocks = np.asarray(self._history_blocks(), dtype=int)
        gp_a = GPExpert(mean_model=self.gp_mean_model, kernel=self.gp_kernel,
                        seed=self.seed, n_restarts=self.n_restarts
                        ).fit(self.X[act_mask], self.Y[act_mask, i],
                              blocks=act_blocks[act_mask])
        lp_a, e2_a = gp_a.loo_scores()
        gp_h = GPExpert(mean_model=self.gp_mean_model, kernel=self.gp_kernel,
                        seed=self.seed, n_restarts=self.n_restarts
                        ).fit(hist_X[hist_mask], hist_Y[hist_mask, i],
                              blocks=hist_blocks[hist_mask])
        # LOO исторической модели — только по точкам ВНУТРИ области
        lp_h, e2_h = gp_h.loo_scores(np.flatnonzero(inside[hist_mask]))
        out["active"] = {"loo_logp": float(lp_a.mean()),
                         "loo_rmse": float(np.sqrt(e2_a.mean()))}
        out["history"] = {"loo_logp": float(lp_h.mean()),
                          "loo_rmse": float(np.sqrt(e2_h.mean()))}
        helps = bool(lp_h.mean() > lp_a.mean())
        out["history_helps"] = helps
        out["note"] = (
            f"модель «{response}» на истории ({int(hist_mask.sum())} измер.) "
            f"предсказывает активные точки "
            + ("ЛУЧШЕ" if helps else "ХУЖЕ")
            + f" модели на активном пуле ({n_meas_act} измер.): "
            + ("снаружи области та же физика — историю можно включить."
               if helps else
               "внешние точки не согласованы с областью — оставьте активный "
               "пул."))
        return out

    def missing_report(self) -> List[Dict[str, Any]]:
        """iter98: список непроведённых измерений с причинами (по всей базе).

        Строка на пару (точка, отклик) с ``MISSING`` в ``Y``: ``{point_index
        (0-based), experiment (1-based), origin, response, reason}``; причина
        пустая строка, если не записана. Read-only, порядок — порядок базы.
        """
        rows: List[Dict[str, Any]] = []
        for i, p in enumerate(self.points):
            reasons = dict(p.origin_tag.get(MISSING_REASONS_TAG, {}) or {})
            for name in self.property_names:
                if is_missing(p.Y.get(name, MISSING)):
                    rows.append({
                        "point_index": i, "experiment": i + 1,
                        "origin": p.origin_tag.get("origin", "seed"),
                        "response": name,
                        "reason": str(reasons.get(name, "")),
                    })
        return rows

    def refit_if_possible(self) -> bool:
        """Переобучить суррогаты, ЕСЛИ база непуста; иначе — сбросить их.

        iter94: операции схемы (``augment_phase_*`` / ``move_region``) звали
        :meth:`fit_surrogates` напрямую, а тот на пустой базе бросает
        ``RuntimeError('Нет данных')``. Из-за этого правка геометрии проекта,
        собранного но ещё НЕ измеренного (ровно стадия «проект создан, план не
        снят»), падала — хотя менять там нечему мешать: суррогаты производны от
        точек, а точек нет. Пустая база — законное состояние, а не сбой.

        Возвращает True, если модели переобучены. Ошибки самого фита не глотаем:
        падение на непустой базе — настоящий сигнал.
        """
        self._rebuild_arrays()
        if self.X is None or len(self.X) == 0:
            self.surrogates = {}
            return False
        self.fit_surrogates()
        return True

    def seed_initial(self, n: int = 12, seed: Optional[int] = None
                     ) -> Dict[str, Any]:
        """Стартовый набор точек ТЕКУЩЕЙ фазы + измерение + GP."""
        s = self.seed if seed is None else int(seed)
        X0 = self._phase_candidates(n, s)
        Y0 = self._measure(X0)
        labels = self.seed_block_labels(X0)      # стартовый blocking (партии)
        self.points = [self._make_point(X0[i], Y0[i], "seed",
                                        block=int(labels[i]))
                       for i in range(len(X0))]
        self.fit_surrogates()
        return {"n": int(len(X0)), "P": int(self.Y.shape[1])}

    # ------------------------------------------------------------------
    # §17.4 (Ш3) РУЧНОЙ СТАРТОВЫЙ ОРАКУЛ: seed расщеплён на две половины, как
    # branch-цикл §17.2 — propose_seed (предложить дизайн БЕЗ измерения, read-only)
    # и commit_seed (дописать ВНЕСЁННЫЕ Y). :meth:`seed_initial` — авто-обёртка над
    # ними для синт.оракула (мерит сам). Ветки на старте ещё нет, поэтому это
    # отдельная от branch-цикла пара; origin точек = "seed".
    # ------------------------------------------------------------------
    def propose_seed(self, n: int = 12, *, seed: Optional[int] = None,
                     reuse_existing: bool = True,
                     feasibility=None) -> np.ndarray:
        """§17.4: ПРЕДЛОЖИТЬ стартовый seed-дизайн БЕЗ измерения (read-only).

        Возвращает ``n`` составных кандидатов ТЕКУЩЕЙ схемы (mixture-region ×
        process-куб) как первую половину ручного стартового цикла: пользователь
        измеряет их сам и фиксирует через :meth:`commit_seed`. НИЧЕГО не измеряет
        и НЕ пишет в общую базу (A0.6). Детерминированно по ``seed``. Аналог
        :meth:`propose_points`, но для стартового дизайна (ветки ещё нет).

        iter37 (скрин-аудит п.1): если общая база НЕ пуста (staged-кампания:
        seed новой фазы после ``augment_phase_*``), план по умолчанию
        ПРИСТЁГИВАЕТСЯ к существующим точкам — :meth:`propose_augment`
        (greedy maximin от existing), а не генерируется с нуля.
        ``reuse_existing=False`` — прежнее поведение принудительно.

        ``feasibility`` (iter103) — множитель измеримости ``X → P(измеримо|x)``
        для добора (см. :meth:`propose_augment`, :meth:`gate_feasibility_fn`).
        На пустой базе или при ``reuse_existing=False`` не применяется:
        стартовый план фазы без данных о гейте выдумывать нечем.

        iter104: ``feasibility=None`` при объявленном ПРОЕКТНОМ гейте
        (:meth:`set_project_gate`) — множитель берётся из него
        (:meth:`project_feasibility_fn`); суррогат гейта не обучен —
        ``RuntimeError`` (гейт объявлен, а измеримость вывести нечем — A0.6).
        ``feasibility=False`` — явно БЕЗ множителя, даже при проектном гейте.
        """
        s = self.seed if seed is None else int(seed)
        if reuse_existing and self.points:
            if feasibility is None:
                feasibility = self.project_feasibility_fn()
            elif feasibility is False:
                feasibility = None
            return self.propose_augment(int(n), seed=s,
                                        feasibility=feasibility)
        return self._phase_candidates(int(n), s)

    def propose_augment(self, n: int, *, seed: Optional[int] = None,
                        n_candidates: int = 600,
                        groups: Optional[Sequence[Sequence[str]]] = None,
                        feasibility=None) -> np.ndarray:
        """iter37 (скрин-аудит п.1): ДОБОР ``n`` точек текущей фазы,
        ДОПОЛНЯЮЩИЙ существующую базу (greedy maximin от existing).

        Staged-стратегия «добавили компонент → набрали точек → алгоритм
        поджал слабое» требует, чтобы план расширенной фазы пристёгивался к
        уже измеренным точкам: existing = активные точки, мигрированные к
        ТЕКУЩЕЙ схеме (старые точки после ``augment_phase_mixture`` лежат на
        грани C=0), пул кандидатов — та же политика фазы
        (:meth:`_phase_candidates`: phr_spec / sampling_groups /
        Sobol-process). Жадный maximin: каждая следующая точка максимизирует
        минимальную дистанцию до existing ∪ уже выбранных — новые точки
        заполняют дыры области ОТНОСИТЕЛЬНО фазы-1, а не дублируют её.
        Пустая база → первые ``n`` кандидатов пула (обычный план фазы).
        Read-only (A0.6), детерминированно по ``seed``.

        ``feasibility`` (iter103, OPEN §16.2.1.2): callable ``X → P(измеримо|x)``
        (см. :func:`design.branches.gate_feasibility`,
        :meth:`gate_feasibility_fn`). Критерий выбора становится
        ``d_min(x) · P(измеримо|x)`` — тот же множитель, что у explore-члена
        acquisition (iter100). Без него maximin после сужения области
        (:func:`design.branches.edge_region` → :meth:`move_region`)
        отталкивается от точек, сгущённых в измеримой зоне, и уводит ВСЕ точки
        добора в дыру, где gated-отклики не снимаются (iter101: 6 из 6).
        ``None`` — прежнее поведение бит-в-бит. Если кандидатов с
        ``P ≥ 0.5`` меньше ``n`` — ``UserWarning`` (A0.6: добор частично уйдёт
        в неизмеримую зону, и это должно быть видно ДО измерения).
        На пустой базе первая точка — самый измеримый кандидат, далее тот же
        жадный критерий.
        """
        s = self.seed if seed is None else int(seed)
        n = int(n)
        if n <= 0:
            return np.empty((0, self.dim), float)
        pool = self._phase_candidates(max(int(n_candidates), 4 * n), s,
                                      groups=groups)
        p_feas: Optional[np.ndarray] = None
        if feasibility is not None:
            p_feas = np.clip(np.asarray(feasibility(pool), float).ravel(),
                             0.0, 1.0)
            if p_feas.shape != (len(pool),):
                raise ValueError(
                    "feasibility должна вернуть по одной вероятности на "
                    f"кандидата: {p_feas.shape} != ({len(pool)},).")
            n_ok = int((p_feas >= 0.5).sum())
            if n_ok < n:
                warnings.warn(
                    f"Добор {n} точек: лишь {n_ok} кандидатов из {len(pool)} "
                    f"имеют P(измеримо) ≥ 0.5 — часть точек добора попадёт в "
                    f"неизмеримую зону. Расширьте область или проверьте гейт.",
                    UserWarning, stacklevel=2)
        mig = self._migrated_points()
        chosen: List[np.ndarray] = []
        taken = np.zeros(len(pool), bool)
        if mig:
            base = np.asarray(composite_matrix(self.current_schema, mig), float)
            # min-дистанция² каждого кандидата до существующих точек
            d2 = np.min(((pool[:, None, :] - base[None, :, :]) ** 2).sum(-1),
                        axis=1)
        elif p_feas is None:
            return pool[:n]
        else:
            # без базы дистанции считать не от чего: стартуем с самого
            # измеримого кандидата, дальше — обычный жадный критерий
            j0 = int(np.argmax(p_feas))
            chosen.append(pool[j0])
            taken[j0] = True
            d2 = ((pool - pool[j0]) ** 2).sum(axis=1)
        while len(chosen) < min(n, len(pool)):
            score = np.sqrt(np.maximum(d2, 0.0))
            if p_feas is not None:
                score = score * p_feas
            score[taken] = -np.inf                # не выбирать повторно
            j = int(np.argmax(score))
            chosen.append(pool[j])
            taken[j] = True
            d2 = np.minimum(d2, ((pool - pool[j]) ** 2).sum(axis=1))
        return np.vstack(chosen)

    def commit_seed(self, X: Any, Y: Any, *,
                    covariates: Optional[Sequence[Any]] = None,
                    missing_reasons: Optional[Sequence[Any]] = None,
                    notes: Optional[Sequence[Optional[str]]] = None,
                    material_lots: Optional[Mapping[str, str]] = None
                    ) -> Dict[str, Any]:
        """§17.4: ЗАФИКСИРОВАТЬ измеренные ``Y`` стартового seed-дизайна.

        Вторая половина ручного стартового цикла: ``X`` — кандидаты из
        :meth:`propose_seed` (координаты текущей схемы, ``n×dim``), ``Y`` —
        измеренные отклики (``n×P`` в порядке ``property_names``; вносит
        пользователь). Точки ДОПИСЫВАЮТСЯ в ОБЩУЮ базу с origin-тегом ``"seed"``
        (И-1, без урезания истории), суррогаты переобучаются. В отличие от
        :meth:`seed_initial` (авто-оракул), Y приходит от пользователя. Пустой
        ``X`` — no-op. Возвращает ``{added, n_base, P, n_missing}``.

        ``covariates`` (P3.1) — необязательная per-point телеметрия прогона:
        последовательность длины ``n`` из ``{имя: значение}`` (``None``/пустой
        словарь у строки — телеметрии нет, это допустимо: ковариата может
        быть снята не на каждом опыте). Имена валидируются против ОБЪЯВЛЕННЫХ
        :attr:`covariate_names` (A0.6 — опечатка не молчит).

        iter98: ``NaN`` в ``Y`` = измерение НЕ ПРОВОДИЛОСЬ (§13.7 MISSING) —
        например, образец не получен на экструдере (SurfaceQuality < 4) и
        оптика не снята. Такая ячейка ОБЯЗАНА иметь причину в
        ``missing_reasons`` (последовательность длины ``n`` из ``{отклик:
        текст}``; ``None`` у строки без пропусков), иначе отказ: пустая
        ячейка без причины неотличима от забытого ввода. Причина у
        измеренного отклика — тоже отказ (противоречие).

        iter110: ``notes`` — необязательные заметки оператора по строкам (длина
        ``n``); ``material_lots`` — опциональный снимок лотов на этот батч
        (по умолчанию снимается текущий ``self.material_lots``).
        """
        newX = np.atleast_2d(np.asarray(X, float))
        Ynew = np.atleast_2d(np.asarray(Y, float))
        P = len(self.property_names)
        if newX.shape[1] != self.dim:
            raise ValueError(
                f"X: ожидалось {self.dim} координат на точку, дано {newX.shape[1]}.")
        if Ynew.shape[0] != newX.shape[0]:
            raise ValueError(
                f"Y: строк {Ynew.shape[0]} ≠ числу точек {newX.shape[0]}.")
        if Ynew.shape[1] != P:
            raise ValueError(
                f"Y: ожидалось {P} свойств на строку ({list(self.property_names)}), "
                f"дано {Ynew.shape[1]}.")
        if newX.shape[0] == 0:
            return {"added": 0, "n_base": len(self.points), "P": P,
                    "n_missing": 0}
        cov_rows = self._covariate_rows(covariates, len(newX))
        reason_rows = self._missing_reason_rows(Ynew, missing_reasons)
        note_rows = self._note_rows(notes, len(newX))
        # стартовый blocking: оптимальные метки партий; если база уже непуста
        # (повторный seed-коммит) — сдвигаем номера за существующие блоки
        labels = self.seed_block_labels(newX)
        offset = (max(int(p.origin_tag.get("block", 1)) for p in self.points)
                  if self.points else 0)
        for i in range(len(newX)):
            self.points.append(self._make_point(newX[i], Ynew[i], "seed",
                                                block=int(labels[i]) + offset,
                                                covariates=cov_rows[i],
                                                missing_reasons=reason_rows[i],
                                                note=note_rows[i],
                                                material_lots=material_lots))
        self.fit_surrogates()
        return {"added": int(len(newX)), "n_base": len(self.points), "P": P,
                "n_missing": int(np.sum(~np.isfinite(Ynew)))}

    def _note_rows(self, notes: Optional[Sequence[Optional[str]]],
                   n: int) -> List[Optional[str]]:
        """iter110: нормализовать per-point заметки к длине ``n``."""
        if notes is None:
            return [None] * n
        rows = list(notes)
        if len(rows) != n:
            raise ValueError(f"notes: строк {len(rows)} ≠ числу точек {n}.")
        return [None if r is None else str(r).strip() for r in rows]

    def _missing_reason_rows(self, Ynew: np.ndarray,
                             missing_reasons: Optional[Sequence[Any]]
                             ) -> List[Dict[str, str]]:
        """iter98: пер-строчная валидация причин непроведённых измерений.

        Контракт (A0.6 — ничего не молчит):
          * каждая ``NaN``-ячейка ``Ynew`` ОБЯЗАНА иметь непустую причину;
          * причина у КОНЕЧНОЙ ячейки — противоречие (отклик и измерен, и
            «не измерен»);
          * имя отклика — из ``property_names``.
        Без ``NaN`` в ``Ynew`` аргумент не нужен (``None`` → пустые строки).
        """
        n = int(Ynew.shape[0])
        nan_mask = ~np.isfinite(Ynew)
        if missing_reasons is None:
            rows: List[Any] = [None] * n
        else:
            rows = list(missing_reasons)
            if len(rows) != n:
                raise ValueError(
                    f"missing_reasons: строк {len(rows)} ≠ числу точек {n}.")
        out: List[Dict[str, str]] = []
        for i in range(n):
            given = {str(k): str(v).strip()
                     for k, v in (rows[i] or {}).items()}
            unknown = [k for k in given if k not in self.prop_index]
            if unknown:
                raise KeyError(
                    f"missing_reasons[{i}]: отклики {sorted(unknown)} не среди "
                    f"свойств {list(self.property_names)}.")
            missing_here = [nm for j, nm in enumerate(self.property_names)
                            if nan_mask[i, j]]
            no_reason = [nm for nm in missing_here if not given.get(nm)]
            if no_reason:
                raise ValueError(
                    f"Точка {i + 1}: отклики {no_reason} не измерены, но причина "
                    f"не указана. Пустая ячейка без причины неотличима от "
                    f"забытого ввода — напишите, почему измерение не "
                    f"проводилось (например, «образец не получен: "
                    f"SurfaceQuality=1»).")
            contradict = [nm for nm in given if nm not in missing_here]
            if contradict:
                raise ValueError(
                    f"Точка {i + 1}: у откликов {contradict} есть и измеренное "
                    f"значение, и причина «не измерено» — уберите одно из двух.")
            out.append({nm: given[nm] for nm in missing_here})
        return out

    # ------------------------------------------------------------------
    # §17.2.1 КОРРЕКЦИЯ ОШИБКИ ВВОДА: исправить измеренные Y уже зафиксированной
    # точки общей базы (И-1: правка опечатки отклика, НЕ переписывание истории —
    # координаты/origin/№ опыта не меняются, суррогаты переобучаются).
    # ------------------------------------------------------------------
    def correct_measured(self, point_index: int,
                         values: Mapping[str, float]) -> Dict[str, Any]:
        """§17.2.1: ИСПРАВИТЬ измеренные отклики точки общей базы (правка ошибки ввода).

        ``point_index`` — 0-based индекс точки в ``self.points`` (в UI «№ опыта» − 1).
        ``values`` — ``{имя_свойства: новое_значение}``; правятся ТОЛЬКО перечисленные
        отклики. Координаты, origin-тег и порядок точек сохраняются (И-1). После
        правки суррогаты переобучаются. Возвращает
        ``{point_index, origin, changed:{name:{old,new}}, n_base, P}``. Явные отказы
        (A0.6): индекс вне диапазона (``IndexError``); пустой ``values`` /
        нечисло / не-конечное (``ValueError``); неизвестный отклик (``KeyError``).
        """
        n = len(self.points)
        idx = int(point_index)
        if not (0 <= idx < n):
            raise IndexError(
                f"point_index={point_index} вне диапазона [0, {n}) общей базы.")
        if not values:
            raise ValueError(
                "Нет значений для коррекции: передайте {отклик: значение}.")
        unknown = [k for k in values if k not in self.prop_index]
        if unknown:
            raise KeyError(
                f"Отклики {sorted(unknown)} не среди свойств оракула "
                f"{list(self.property_names)}.")
        clean: Dict[str, float] = {}
        for k, v in values.items():
            try:
                fv = float(v)
            except (TypeError, ValueError):
                raise ValueError(f"Значение отклика '{k}' не число: {v!r}.")
            if not np.isfinite(fv):
                raise ValueError(
                    f"Значение отклика '{k}' не конечно: {v!r}. Чтобы пометить "
                    f"измерение как НЕ ПРОВЕДЁННОЕ — mark_unmeasured(...) с "
                    f"причиной.")
            clean[k] = fv

        pt = self.points[idx]
        changed: Dict[str, Dict[str, Optional[float]]] = {}
        reasons = dict(pt.origin_tag.get(MISSING_REASONS_TAG, {}) or {})
        for k, fv in clean.items():
            old = pt.Y.get(k, None)
            old_f = None if is_missing(old) else float(old)
            pt.Y[k] = fv
            # iter98: значение появилось — причина «не измерено» устарела
            reasons.pop(k, None)
            changed[k] = {"old": old_f, "new": fv}
        if reasons:
            pt.origin_tag[MISSING_REASONS_TAG] = reasons
        else:
            pt.origin_tag.pop(MISSING_REASONS_TAG, None)

        origin = (pt.origin_tag.get("origin", "seed")
                  if getattr(pt, "origin_tag", None) else "seed")
        self.fit_surrogates()
        return {"point_index": idx, "origin": origin, "changed": changed,
                "n_base": len(self.points), "P": len(self.property_names)}

    def mark_unmeasured(self, point_index: int,
                        reasons: Mapping[str, str]) -> Dict[str, Any]:
        """iter98: пометить отклики УЖЕ зафиксированной точки как НЕ ИЗМЕРЕННЫЕ.

        Обратная операция к :meth:`correct_measured`: значение отклика
        заменяется на ``MISSING`` (§13.7), причина пишется в
        ``origin_tag["missing_reasons"]``. Нужна, когда число внесли по
        ошибке (например, оптику сняли с бугристого образца и потом решили,
        что это не измерение материала), либо когда причину надо
        дописать/поправить у уже пустого отклика. ``reasons`` — ``{отклик:
        текст}``, пустая причина — отказ (A0.6). Координаты, происхождение и
        номер опыта не меняются (И-1); суррогаты переобучаются.
        Возвращает ``{point_index, origin, changed:{отклик:{old,new:None,
        reason}}}``.
        """
        n = len(self.points)
        idx = int(point_index)
        if not (0 <= idx < n):
            raise IndexError(
                f"point_index={point_index} вне диапазона [0, {n}) общей базы.")
        if not reasons:
            raise ValueError(
                "Нет откликов: передайте {отклик: причина, ...}.")
        unknown = [k for k in reasons if k not in self.prop_index]
        if unknown:
            raise KeyError(
                f"Отклики {sorted(unknown)} не среди свойств оракула "
                f"{list(self.property_names)}.")
        clean: Dict[str, str] = {}
        for k, v in reasons.items():
            txt = str(v or "").strip()
            if not txt:
                raise ValueError(
                    f"Отклик '{k}': причина «не измерено» пустая — без причины "
                    f"пропуск неотличим от забытого ввода.")
            clean[str(k)] = txt

        pt = self.points[idx]
        stored = dict(pt.origin_tag.get(MISSING_REASONS_TAG, {}) or {})
        changed: Dict[str, Dict[str, Any]] = {}
        for k, txt in clean.items():
            old = pt.Y.get(k, None)
            old_f = None if is_missing(old) else float(old)
            pt.Y[k] = MISSING
            stored[k] = txt
            changed[k] = {"old": old_f, "new": None, "reason": txt}
        pt.origin_tag[MISSING_REASONS_TAG] = stored
        origin = pt.origin_tag.get("origin", "seed")
        self.fit_surrogates()
        return {"point_index": idx, "origin": origin, "changed": changed,
                "n_base": len(self.points), "P": len(self.property_names)}

    # ------------------------------------------------------------------
    # iter110: ПАСПОРТ ТОЧКИ — заметка, снимок лотов, мягкий флаг выброса
    # ------------------------------------------------------------------
    def set_point_note(self, point_index: int,
                       note: Optional[str]) -> Dict[str, Any]:
        """iter110: записать или очистить текстовую заметку оператора у точки."""
        n = len(self.points)
        idx = int(point_index)
        if not (0 <= idx < n):
            raise IndexError(
                f"point_index={point_index} вне диапазона [0, {n}) общей базы.")
        pt = self.points[idx]
        old = pt.origin_tag.get(POINT_NOTE_TAG, "")
        txt = str(note or "").strip()
        if txt:
            pt.origin_tag[POINT_NOTE_TAG] = txt
        else:
            pt.origin_tag.pop(POINT_NOTE_TAG, None)
        return {"point_index": idx, "old": old, "new": txt}

    def set_point_material_lots(self, point_index: int,
                                lots: Optional[Mapping[str, str]]
                                ) -> Dict[str, Any]:
        """iter110: записать/уточнить per-point снимок лотов сырья у точки."""
        n = len(self.points)
        idx = int(point_index)
        if not (0 <= idx < n):
            raise IndexError(
                f"point_index={point_index} вне диапазона [0, {n}) общей базы.")
        known = set(self._full_mix.names if self._full_mix is not None else [])
        pt = self.points[idx]
        old = dict(pt.origin_tag.get(MATERIAL_LOTS_TAG, {}) or {})
        if not lots:
            pt.origin_tag.pop(MATERIAL_LOTS_TAG, None)
            return {"point_index": idx, "old": old, "new": {}}
        clean: Dict[str, str] = {}
        for nm, val in lots.items():
            nm = str(nm)
            if nm not in known:
                raise KeyError(
                    f"Компонент '{nm}' не среди mixture-компонентов {sorted(known)}.")
            vs = str(val or "").strip()
            if not vs:
                raise ValueError(f"Пустое обозначение лота у компонента '{nm}'.")
            clean[nm] = vs
        pt.origin_tag[MATERIAL_LOTS_TAG] = clean
        return {"point_index": idx, "old": old, "new": dict(clean)}

    def exclude_response(self, point_index: int, response: str, reason: str,
                         *, refit: bool = True) -> Dict[str, Any]:
        """iter110: мягко исключить выброс из обучения БЕЗ потери сырого числа.

        В отличие от :meth:`mark_unmeasured`, сырое измерение в ``point.Y[response]``
        сохраняется; в ``point.origin_tag["excluded_responses"][response]`` пишется
        причина. Суррогаты, ``surrogate_cv_report`` и ``measured_desirability``
        пропускают помеченную ячейку.
        """
        n = len(self.points)
        idx = int(point_index)
        if not (0 <= idx < n):
            raise IndexError(
                f"point_index={point_index} вне диапазона [0, {n}) общей базы.")
        resp = str(response)
        if resp not in self.prop_index:
            raise KeyError(
                f"Отклик '{resp}' не среди свойств оракула {list(self.property_names)}.")
        txt = str(reason or "").strip()
        if not txt:
            raise ValueError(
                f"Причина исключения отклика '{resp}' не может быть пустой.")
        pt = self.points[idx]
        raw = pt.Y.get(resp, MISSING)
        if is_missing(raw):
            raise ValueError(
                f"Точка #{idx + 1}: отклик '{resp}' уже MISSING — исключать нечего.")
        stored = dict(pt.origin_tag.get(EXCLUDED_RESPONSES_TAG, {}) or {})
        stored[resp] = txt
        pt.origin_tag[EXCLUDED_RESPONSES_TAG] = stored
        if refit and self.points:
            self.fit_surrogates()
        return {"point_index": idx, "response": resp,
                "raw_value": float(raw), "reason": txt, "excluded": True}

    def include_response(self, point_index: int, response: str,
                         *, refit: bool = True) -> Dict[str, Any]:
        """iter110: снять мягкий флаг исключения и вернуть ячейку в обучение."""
        n = len(self.points)
        idx = int(point_index)
        if not (0 <= idx < n):
            raise IndexError(
                f"point_index={point_index} вне диапазона [0, {n}) общей базы.")
        resp = str(response)
        if resp not in self.prop_index:
            raise KeyError(
                f"Отклик '{resp}' не среди свойств оракула {list(self.property_names)}.")
        pt = self.points[idx]
        stored = dict(pt.origin_tag.get(EXCLUDED_RESPONSES_TAG, {}) or {})
        prev_reason = stored.pop(resp, None)
        if stored:
            pt.origin_tag[EXCLUDED_RESPONSES_TAG] = stored
        else:
            pt.origin_tag.pop(EXCLUDED_RESPONSES_TAG, None)
        if refit and self.points and prev_reason is not None:
            self.fit_surrogates()
        raw = pt.Y.get(resp, MISSING)
        return {"point_index": idx, "response": resp,
                "raw_value": (None if is_missing(raw) else float(raw)),
                "was_excluded": prev_reason is not None,
                "prev_reason": prev_reason}

    def excluded_responses_report(self) -> List[Dict[str, Any]]:
        """iter110: сводка всех мягко исключённых ячеек базы (read-only)."""
        rows: List[Dict[str, Any]] = []
        for idx, pt in enumerate(self.points):
            excl = pt.origin_tag.get(EXCLUDED_RESPONSES_TAG) or {}
            if not excl:
                continue
            origin = pt.origin_tag.get("origin", "seed")
            for resp, reason in excl.items():
                raw = pt.Y.get(resp, MISSING)
                rows.append({
                    "point_index": idx,
                    "origin": origin,
                    "response": str(resp),
                    "raw_value": (None if is_missing(raw) else float(raw)),
                    "reason": str(reason),
                })
        return rows


    # ------------------------------------------------------------------
    # Генерация кандидатов фазы: область кодируется СХЕМОЙ (без маски)
    # ------------------------------------------------------------------
    def _mixture_region(self, schema: Optional[ProjectSchema] = None
                        ) -> SimplexRegion:
        schema = schema or self.current_schema
        return schema.mixture_block().as_simplex_region()

    def _phase_candidates(self, n: int, seed: int,
                          groups: Optional[Sequence[Sequence[str]]] = None
                          ) -> np.ndarray:
        """n допустимых составных кандидатов ТЕКУЩЕЙ схемы (mixture-region ×
        process-куб [0,1]^d текущей размерности). Запертые mixture-bounds и
        членство process-блока полностью задают свободу фазы.

        Запертые bounds'ами компоненты (``lower==upper``, напр. C на baseline в
        фазе 1) держатся на своём значении. СВОБОДНЫЕ сэмплируются в ПОД-РЕГИОНЕ
        симплекса с НОРМИРОВАННЫМИ границами ``L_i/R ≤ w_i ≤ U_i/R``
        (``R = 1−Σ_locked``, Σw=1) и масштабируются обратно на ``R`` — так
        каждый кандидат уважает индивидуальные L/U свободных компонентов
        (раньше свободные брались чистым Дирихле × остаток и границы U_i
        массово нарушались). Несовместные границы (``ΣL/R>1`` или ``ΣU/R<1``)
        дают явный ``ValueError`` из валидации :class:`SimplexRegion` (A0.6).

        ``groups`` (iter31) — функциональные группы имён mixture-компонентов
        для СТРАТИФИКАЦИИ по сумме группы (см.
        :meth:`SimplexRegion.random_points`). ``None`` → проектная политика
        ``self.sampling_groups``; явный ``[]`` → без стратификации. Группы
        масштаб-инвариантны нормировке под-региона (суммы линейны по R).
        """
        rng = np.random.default_rng(int(seed))
        n = int(n)
        # iter33: phr/DAG-сэмплер-плагин (этап A decode-слоя). Активен, когда
        # компоненты спеки СОВПАДАЮТ с mixture-компонентами текущей фазы
        # (иначе честное предупреждение и стандартный путь). Спека кодирует
        # структуру области (группы/ratio) богаче sampling_groups — при
        # заданной спеке стратификация groups не применяется.
        if self.phr_spec is not None:
            names = list(self.current_schema.mixture_names)
            if list(self.phr_spec.component_names) == names:
                mix = np.atleast_2d(self.phr_spec.sample_candidates(
                    n, seed=int(rng.integers(0, 2**31 - 1))))
                if self.d > 0:
                    return np.hstack([mix, self._process_cube(n, rng)])
                return mix
            warnings.warn(
                "phr_spec не совпадает с mixture-компонентами текущей фазы "
                f"({list(self.phr_spec.component_names)} != {names}) — "
                "используется стандартный сэмплер.", UserWarning, stacklevel=2)
        mb = self.current_schema.mixture_block()
        lo = np.asarray(mb.lower, float)
        hi = np.asarray(mb.upper, float)
        locked = (hi - lo) < 1e-12
        free = ~locked
        held = lo.copy()
        held_sum = float(held[locked].sum())
        remainder = 1.0 - held_sum
        mix = np.tile(held, (n, 1))
        if free.any():
            if remainder < 1e-12:
                if np.any(lo[free] > 1e-12):
                    raise ValueError(
                        "Запертые компоненты съедают всю смесь (Σ_locked=1), "
                        "но у свободных компонентов lower>0 — область пуста.")
                mix[:, free] = 0.0
            else:
                sub = SimplexRegion(
                    lower=lo[free] / remainder,
                    upper=np.clip(hi[free] / remainder, 0.0, 1.0))
                eff = self.sampling_groups if groups is None else groups
                idx_groups = self._groups_free_indices(eff, free)
                w = sub.random_points(
                    n, seed=int(rng.integers(0, 2**31 - 1)),
                    groups=idx_groups or None)
                mix[:, free] = w * remainder
        if self.d > 0:
            return np.hstack([mix, self._process_cube(n, rng)])
        return mix

    def _process_cube(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """iter37 (скрин-аудит п.5): точки process-куба ``[0,1]^d`` —
        scrambled Sobol' (QMC), а не iid uniform.

        iid uniform даёт заметно худшее покрытие 2D-пар process-осей, чем
        Sobol/LHS: при d≈4 и ожидаемых взаимодействиях (T×UV и т.п.) пары
        осей должны покрываться равномерно, а не случайными сгустками.
        Служебное предупреждение scipy о n≠2^k подавляется осознанно:
        балансовые свойства Соболя не требуются, важна low-discrepancy
        равномерность. Детерминированно: seed вытягивается из общего
        rng-потока фазы (тот же контракт, что у mixture-части).

        P2.1: если у оси заданы ДИСКРЕТНЫЕ уровни (:meth:`set_process_levels`),
        её координата ПРОЕЦИРУЕТСЯ на сетку уровней ПОСЛЕ розыгрыша. Именно
        проекция, а не «выбор из списка»: у ``qmc.Sobol`` поток общий на все
        ``d`` координат, и подмена розыгрыша выбором сломала бы
        low-discrepancy структуру по ОСТАЛЬНЫМ (непрерывным) осям.
        """
        from scipy.stats import qmc
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            sampler = qmc.Sobol(d=self.d, scramble=True,
                                seed=int(rng.integers(0, 2**31 - 1)))
            Z = sampler.random(int(n))
        lv = self._levels_code_current()
        if lv:
            Z = snap_matrix_to_levels(Z, lv)
        # P3.3: связанные оси — проекция пар на полосу lo ≤ A−B ≤ hi ПОСЛЕ
        # розыгрыша (та же логика, что у уровней: подмена розыгрыша сломала
        # бы low-discrepancy покрытие остальных осей). Оси связок и оси
        # уровней не пересекаются (валидация сеттеров) — порядок безразличен.
        if self._links_current():
            Z = self._snap_links_code(Z)
        return Z

    # ------------------------------------------------------------------
    # iter31: функциональные группы компонентов (стратификация суммы ниши)
    # ------------------------------------------------------------------
    def _validate_sampling_groups(self, groups: Sequence[Sequence[str]]
                                  ) -> List[List[str]]:
        """Проверить группы имён: известность компонентов и непересечение.

        Имена валидируются против ПОЛНОГО состава симплекса (группу можно
        задать до раскрытия компонента append'ом); при генерации кандидатов
        имена, отсутствующие/запертые в ТЕКУЩЕЙ фазе, просто выпадают из
        стратификации (см. :meth:`_groups_free_indices`).
        """
        known = (set(self._full_mix.names) if self._full_mix is not None
                 else set())
        if not known:
            raise ValueError(
                "Функциональные группы требуют mixture-блок в схеме.")
        seen: set = set()
        norm: List[List[str]] = []
        for g in groups:
            names = [str(nm) for nm in g]
            if not names:
                raise ValueError("Пустая функциональная группа недопустима.")
            for nm in names:
                if nm not in known:
                    raise KeyError(
                        f"Компонент '{nm}' не найден среди mixture-компонентов "
                        f"{sorted(known)}.")
                if nm in seen:
                    raise ValueError(
                        f"Компонент '{nm}' входит более чем в одну группу.")
                seen.add(nm)
            norm.append(names)
        return norm

    def set_mixture_sampling_groups(self, groups: Sequence[Sequence[str]]
                                    ) -> None:
        """iter31: задать ПРОЕКТНЫЕ функциональные группы компонентов.

        Априорное химическое знание «эти компоненты — конкурирующая ниша»:
        включает стратифицированное сэмплирование по сумме группы во ВСЕХ
        пулах кандидатов (seed-дизайн и ветки без собственных групп). Ветка
        может переопределить намерением (``Branch.sampling_groups``). Пустой
        список — выключить. Валидация имён/непересечения — явные ошибки (A0.6).
        """
        self.sampling_groups = self._validate_sampling_groups(list(groups or []))

    def set_phr_spec(self, spec: Optional[PhrSpec]) -> None:
        """iter33: задать phr/DAG-спеку сэмплера кандидатов (этап A
        decode-слоя, DECODE_LAYER_PROPOSAL).

        Спека — вход в parts/phr (absolute/share_of/ratio_to/fixed);
        кандидаты декодируются в доли Σ=1 и идут обычным путём (схема, GP,
        миграция, UI не затрагиваются). Рекомендуемый порядок: строить
        mixture-блок схемы из ``spec.fraction_bounds()`` — тогда все
        декодированные кандидаты лежат в границах схемы. ``None`` —
        выключить (прежний сэмплер бит-в-бит). Компоненты спеки должны
        существовать среди mixture-компонентов полной схемы (A0.6).
        """
        if spec is not None:
            known = (set(self._full_mix.names) if self._full_mix is not None
                     else set())
            unknown = [nm for nm in spec.component_names if nm not in known]
            if unknown:
                raise KeyError(
                    f"Компоненты phr-спеки {unknown} не найдены среди "
                    f"mixture-компонентов схемы {sorted(known)}.")
        self.phr_spec = spec

    def set_campaign_label(self, label: str) -> None:
        """iter37 (п.2): задать метку кампании — пишется в ``origin_tag``
        каждой новой точки (вместе с ``schema_version`` = фаза, ``block`` =
        партия и ``spec_hash`` активной phr-спеки). Метаданные точки задним
        числом не восстанавливаются; без индикатора кампании блочный дрейф β
        при staged-расширении припишется новому компоненту. Пустая строка —
        выключить."""
        self.campaign_label = str(label or "")

    def set_preflight_pairs(self, pairs: Optional[Sequence[Any]]) -> None:
        """iter37 (п.4): задать ОБЯЗАТЕЛЬНЫЕ 2D-пары осей кампании.

        Каждый элемент — пара ``(A, B)``, где ``A``/``B`` — имя координаты
        (mixture или process) или СПИСОК имён (ось = сумма, напр.
        Σ_ACR = ``["PMPlus_8", "DL_531"]``). Пары проверяются гейтом
        pair-coverage в :meth:`preflight` (покрытие 2D-сетки пары
        относительно reference-пула). Имена валидируются против ПОЛНОЙ
        схемы (пару можно задать до раскрытия оси append'ом); в preflight
        пары с осями вне ТЕКУЩЕЙ фазы просто выпадают из проверки (как
        группы в стратификации). Пустой список / None — выключить.

        iter76: имя УЗЛА-ГРУППЫ активной phr-спеки (``FILLER``, ``SOFT``)
        принимается и разворачивается в сумму её членов: тотал группы —
        это ровно сумма листьев, то есть валидная ось-сумма. Раньше такое
        имя давало «Ось пары не найдена среди координат полной схемы»,
        хотя спека с этой группой уже стояла на раннере (замкнутый круг:
        пакет проекта с парой по группе не собирался кнопкой)."""
        known = set(self._full_mix.names if self._full_mix is not None else [])
        if self._full_proc is not None:
            known |= set(self._full_proc.names)
        spec = getattr(self, "phr_spec", None)
        groups: Dict[str, List[str]] = (
            spec.group_members() if spec is not None
            and hasattr(spec, "group_members") else {})

        def _expand(names: List[str], pair: Any) -> List[str]:
            out: List[str] = []
            for nm in names:
                if nm in known:
                    out.append(nm)
                elif nm in groups:
                    # группа спеки → сумма её членов (компоненты схемы)
                    out.extend(str(m) for m in groups[nm])
                else:
                    raise KeyError(
                        f"Ось пары '{nm}' не найдена среди координат полной "
                        f"схемы {sorted(known)}"
                        + (f" и групп phr-спеки {sorted(groups)}"
                           if groups else "") + ".")
            return out

        norm: List[Tuple[List[str], List[str]]] = []
        for pair in (pairs or []):
            if len(pair) != 2:
                raise ValueError(f"Пара осей должна иметь 2 элемента: {pair!r}.")
            a, b = pair
            ax = [a] if isinstance(a, str) else [str(x) for x in a]
            bx = [b] if isinstance(b, str) else [str(x) for x in b]
            if not ax or not bx:
                raise ValueError(f"Пустая ось в паре {pair!r} недопустима.")
            norm.append((_expand(ax, pair), _expand(bx, pair)))
        self.preflight_pairs = norm

    # ------------------------------------------------------------------
    # iter75: ЭКОНОМИКА ПРОЕКТА — плотность ρ + цены компонентов (§3/§15.6)
    # ------------------------------------------------------------------
    def set_project_economics(self, *, enabled: bool = True,
                              rho_property: str = "",
                              prices: Optional[Mapping[str, float]] = None,
                              rho_unit: str = "",
                              currency_unit: str = "",
                              mass_unit: str = "",
                              rho_default_role: str = ROLE_PRICE_INPUT) -> None:
        """iter75: задать ЭКОНОМИКУ ПРОЕКТА — ρ-отклик и цены компонентов.

        Экономика — свойство ПРОЕКТА, не ветки (см. комментарий в ``__init__``):
        плотность ρ по §3 — полноценное GP-свойство, а закупочная цена сырья не
        может различаться между ветками одной кампании. Ветки наследуют эту ногу
        (``CampaignController.create_branch``), задавая лишь порог себестоимости
        и экономику раунда (V/c_exp/H — атрибуты ветки, REBUILD_SPEC §2).

        ``rho_property`` обязан быть среди ``property_names`` — ρ измеряется как
        обычный отклик (в §3 она GP-свойство, а не расчётная величина).
        ``prices`` — ``{компонент: цена за единицу массы}``; НЕПУСТОЙ словарь
        обязан покрывать ВСЕ mixture-компоненты полной схемы, иначе отказ (A0.6:
        молчаливый нуль в цене даёт заниженную себестоимость).

        iter85: ``prices=None``/``{}`` — ЛЕГАЛЬНОЕ состояние «ρ объявлена, цены
        ещё не заданы»: закупочная цена приходит из снабжения позже, чем
        собирается проект, и требовать её вперёд значило бы либо задерживать
        старт опытов, либо вписывать выдуманные нули. Это НЕ то же, что нулевая
        цена: пустой набор даёт ``project_price_vector() == []`` ⇒ ценовая нога
        не собирается вовсе (ветки рождаются техническими, себестоимость не
        считается), тогда как нуль означает «сырьё бесплатно» и в расчёт идёт.
        Цены доводятся потом штатным ``CampaignController.set_project_prices``
        (iter82) — база опытов при этом не трогается.

        ЕДИНИЦЫ: ``mass_unit`` — единая масса для цены И для ρ (решение сессии
        12.08.2026), поэтому ``price_состав``·ρ сразу даёт валюту за изделие без
        переводных коэффициентов. ``rho_unit`` — как ρ подписана в таблицах
        (например «кг/изд»); на арифметику не влияет, только на подписи.

        ``rho_default_role`` — роль ρ у НОВЫХ веток: ``ROLE_PRICE_INPUT`` (ρ
        питает себестоимость) или ``ROLE_OPTIMIZED`` (ρ — целевой параметр;
        денежный канал ρ зануляется, И-5). Смена роли у уже созданной ветки —
        штатный ``CampaignController.switch_role``.

        ``enabled=False`` — ЯВНО выключить экономику проекта: ρ/цены/единицы
        обнуляются, новые ветки собираются чисто техническими. Уже настроенные
        ветки НЕ трогаются (их ценовая нога — часть их истории; убирать её
        задним числом молча нельзя, A0.6).
        """
        if not enabled:
            self.economics_enabled = False
            self.rho_property = ""
            self.component_prices = {}
            self.rho_unit = ""
            self.currency_unit = ""
            self.mass_unit = ""
            self.rho_default_role = ROLE_PRICE_INPUT
            return

        rho = str(rho_property or "").strip()
        if not rho:
            raise ValueError(
                "Экономика проекта включена, но отклик плотности ρ не задан. "
                "Укажите ρ (она измеряется как обычный отклик, §3) или "
                "выключите экономику явно (enabled=False).")
        if rho not in self.property_names:
            raise KeyError(
                f"ρ-свойство '{rho}' не среди откликов проекта "
                f"{list(self.property_names)}: по §3 ρ — ПОЛНОЦЕННЫЙ отклик, "
                f"её нужно объявить в списке откликов и измерять.")
        if rho_default_role not in (ROLE_PRICE_INPUT, ROLE_OPTIMIZED):
            raise ValueError(
                f"Роль ρ по умолчанию должна быть '{ROLE_PRICE_INPUT}' (вход "
                f"себестоимости) или '{ROLE_OPTIMIZED}' (целевой параметр), "
                f"дано {rho_default_role!r}.")
        self._set_component_prices(prices)

        self.economics_enabled = True
        self.rho_property = rho
        self.rho_unit = str(rho_unit or "")
        self.currency_unit = str(currency_unit or "")
        self.mass_unit = str(mass_unit or "")
        self.rho_default_role = str(rho_default_role)

    def set_batch_mass_unit(self, unit: str) -> None:
        """iter97: задать ЕДИНИЦУ МАССЫ ОТВЕСА проекта (``г`` | ``кг`` | ``т``).

        Единица ПОКАЗА: масса внутри проекта считается в килограммах (вес
        замеса, ``batch_grams_per_phr``, масштаб δ_phr), а этот параметр
        определяет, в чём масса печатается во ВСЕХ таблицах и листах Excel —
        стартовый план, план по партиям, расход сырья, база опытов, рецепт
        ветки. До iter97 единица была константой «кг» в слое UI, из-за чего
        мелкие компоненты (UV 0,05 phr при замесе 10 кг) после округления
        показывались нулями, а лист «Навеска» жил в граммах — два масштаба
        массы в одном файле.

        НЕ связана с ``mass_unit`` экономики (:meth:`set_project_economics`):
        там единица цены и плотности обязана быть ОДНОЙ, иначе себестоимость
        требует переводных коэффициентов; отвес же ведут в граммах при цене
        за килограмм. Неизвестная единица — отказ
        (:func:`core.mass_units.normalize_mass_unit`), пустая строка —
        «по умолчанию» (кг), а не молчаливая порча подписей.
        """
        self.batch_mass_unit = normalize_mass_unit(unit)

    def _set_component_prices(self,
                              prices: Optional[Mapping[str, float]]) -> None:
        """Проверить и записать цены сырья по компонентам ПОЛНОЙ схемы.

        Требуем ПОЛНОЕ покрытие компонентов: пропущенная цена, доопределённая
        нулём, тихо занижает себестоимость и уводит оптимум к дорогому сырью
        (A0.6). Нулевая цена допустима, но только явно указанная.

        iter85: ПУСТОЙ набор (``None``/``{}``) — не «частичные цены», а отдельное
        состояние «цены ещё не заданы»: полнота проверяется только у непустого
        словаря. Пустой набор не даёт ценовой ноги вообще
        (``project_price_vector() == []``), поэтому занизить себестоимость
        нечему — считать её просто не начнут (ветки останутся техническими).
        Требовать цену ДО первого опыта нельзя: она приходит из снабжения
        позже, и гейт на сборке заставлял бы вписывать выдуманные числа.
        """
        comps = list(self._full_mix.names if self._full_mix is not None else [])
        src = dict(prices or {})
        if not src:
            self.component_prices = {}
            return
        unknown = sorted(set(src) - set(comps))
        if unknown:
            raise KeyError(
                f"Цены заданы для {unknown}, которых нет среди компонентов "
                f"смеси {comps}.")
        missing = [c for c in comps if c not in src]
        if missing:
            raise ValueError(
                f"Не заданы цены компонентов {missing}. Нуль по умолчанию "
                f"занизил бы себестоимость молча (A0.6): укажите цену каждого "
                f"компонента (0 — только если сырьё действительно бесплатно).")
        clean: Dict[str, float] = {}
        for c in comps:
            try:
                v = float(src[c])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Цена компонента '{c}' не число: {src[c]!r}.") from exc
            if not np.isfinite(v) or v < 0.0:
                raise ValueError(
                    f"Цена компонента '{c}' должна быть конечной и "
                    f"неотрицательной, дано {v!r}.")
            clean[c] = v
        self.component_prices = clean

    def project_price_vector(self) -> List[float]:
        """Цены компонентов ТЕКУЩЕЙ фазы в порядке её mixture-осей.

        Ценовая нога линейна по долям (``price_состав = Σ доля_i·цена_i``),
        поэтому вектор обязан идти В ПОРЯДКЕ mixture-осей текущей схемы, а не
        полной: при поэтапном раскрытии состава (§16.6) фаза короче проекта.
        Экономика выключена ⇒ пустой список.
        """
        if not self.economics_enabled or not self.component_prices:
            return []
        return [float(self.component_prices.get(nm, 0.0))
                for nm in self.current_schema.mixture_names]

    # ------------------------------------------------------------------
    # P2.3 (UI_REVISION_SPEC): ПАСПОРТ КАМПАНИИ — лоты сырья,
    # anchor-рецепты, разрешение весов (CAMPAIGN_SPEC_PVC §3)
    # ------------------------------------------------------------------
    def set_material_lots(self, lots: Optional[Mapping[str, str]]) -> None:
        """P2.3: задать ЛОТЫ (партии) сырья по компонентам кампании.

        ``lots`` — ``{имя компонента: обозначение лота}``. Записывается ДО
        первого замера (CAMPAIGN_SPEC_PVC §3): постфактум не восстановить,
        какая партия сырья стояла за точкой, и лотовый дрейф припишется
        составу. Имена валидируются против ПОЛНОГО mixture-блока (лот можно
        записать до раскрытия компонента append'ом — как preflight-пары);
        пустое обозначение лота — явная ошибка, а не тихое «без лота»
        (A0.6: пустая строка выглядела бы заполненным полем). ``None``/пусто
        — очистить.
        """
        if not lots:
            self.material_lots = {}
            return
        known = set(self._full_mix.names if self._full_mix is not None else [])
        out: Dict[str, str] = {}
        for nm, lot in lots.items():
            nm = str(nm)
            if nm not in known:
                raise KeyError(
                    f"Компонент '{nm}' лота не найден среди "
                    f"mixture-компонентов полной схемы {sorted(known)}.")
            lot_s = str(lot or "").strip()
            if not lot_s:
                raise ValueError(
                    f"Пустое обозначение лота у компонента '{nm}': либо "
                    f"укажите лот, либо уберите строку (тихое «без лота» "
                    f"недопустимо, A0.6).")
            out[nm] = lot_s
        self.material_lots = out

    def set_anchor_recipes(self,
                           recipes: Optional[Mapping[str, Mapping[str, float]]]
                           ) -> None:
        """P2.3: задать ANCHOR-РЕЦЕПТЫ кампании (производственные, в phr).

        ``recipes`` — ``{имя рецепта: {компонент: phr}}``. Anchor — реперная
        точка кампании (CAMPAIGN_SPEC_PVC §3): против неё сверяются
        round-trip спеки и дрейф между фазами. Компоненты валидируются
        против ПОЛНОГО mixture-блока; значения — конечные числа ≥ 0
        (anchor может содержать ПОДмножество компонентов — отсутствующие
        читаются как «не входит», это не то же, что 0.0 в явном виде).
        Пустой рецепт / пустое имя — явные ошибки. ``None``/пусто — очистить.
        """
        if not recipes:
            self.anchor_recipes = {}
            return
        known = set(self._full_mix.names if self._full_mix is not None else [])
        out: Dict[str, Dict[str, float]] = {}
        for rname, rec in recipes.items():
            rname = str(rname).strip()
            if not rname:
                raise ValueError("Пустое имя anchor-рецепта недопустимо.")
            if rname in out:
                raise ValueError(f"Anchor-рецепт '{rname}' задан дважды.")
            if not rec:
                raise ValueError(
                    f"Anchor-рецепт '{rname}' пуст: укажите хотя бы один "
                    f"компонент с дозой в phr.")
            row: Dict[str, float] = {}
            for nm, val in rec.items():
                nm = str(nm)
                if nm not in known:
                    raise KeyError(
                        f"Компонент '{nm}' anchor-рецепта '{rname}' не найден "
                        f"среди mixture-компонентов полной схемы "
                        f"{sorted(known)}.")
                try:
                    fv = float(val)
                except (TypeError, ValueError):
                    raise ValueError(
                        f"Доза '{nm}' в anchor-рецепте '{rname}' не число: "
                        f"{val!r}.")
                if not np.isfinite(fv) or fv < 0:
                    raise ValueError(
                        f"Доза '{nm}' в anchor-рецепте '{rname}' должна быть "
                        f"конечной и ≥ 0 phr, дано {val!r}.")
                row[nm] = fv
            out[rname] = row
        self.anchor_recipes = out

    def set_weighing_resolution(self, step_g: float,
                                grams_per_phr: float) -> None:
        """P2.3: задать РАЗРЕШЕНИЕ ВЕСОВ кампании (шаг весов, г / г на 1 phr).

        Дефолт слоя навески (iter42): ``δ_phr = step_g / grams_per_phr``.
        Оба значения > 0 — слой задан; оба = 0 — «не задано» (слой навески в
        UI работает своими полями, как раньше). ОДНО из двух нулевое — явная
        ошибка: δ при этом не определим, и молча считать слой «выключенным»
        значило бы потерять половину введённого паспорта (A0.6). Значения —
        параметры ЛАБОРАТОРИИ (весы и загрузка смесителя), не геометрии:
        спеку/хеш они не трогают.
        """
        step = float(step_g)
        gpp = float(grams_per_phr)
        if not (np.isfinite(step) and np.isfinite(gpp)):
            raise ValueError("Шаг весов и «г на 1 phr» должны быть конечными.")
        if step < 0 or gpp < 0:
            raise ValueError("Шаг весов и «г на 1 phr» не могут быть "
                             "отрицательными.")
        if (step > 0) != (gpp > 0):
            raise ValueError(
                "Разрешение весов задаётся ПАРОЙ: шаг весов (г) И «г на 1 "
                "phr» — одно без другого δ не определяет. Заполните оба "
                "поля или обнулите оба (паспорт без слоя навески).")
        self.weighing_step_g = step
        self.grams_per_phr = gpp

    # ------------------------------------------------------------------
    # P3.1 (UI_REVISION_SPEC): КОВАРИАТЫ БАЗЫ — телеметрия прогона при точке
    # (M(t)/SME, Die_Pressure, торк, вытяжка, наработка вала)
    # ------------------------------------------------------------------
    def set_covariate_names(self, names: Optional[Sequence[str]]) -> None:
        """P3.1: объявить СТОЛБЦЫ ковариат общей базы (политика кампании).

        Ковариата — телеметрия прогона (SME, Die_Pressure, торк, вытяжка,
        наработка вала): она НЕ отклик модели (в ``Y``/суррогаты не входит —
        у телеметрии нет желательности и её не оптимизируют) и НЕ координата
        (её не задают, её НАБЛЮДАЮТ). Значения записываются per-point при
        фиксации замера (``commit_seed``/``commit_measured``/
        :meth:`set_point_covariates`) — постфактум телеметрию прогона не
        восстановить (как campaign_label/лоты, CAMPAIGN_SPEC_PVC §3).

        Явные отказы (A0.6): пустое имя; дубль; коллизия с именем отклика
        (столбец «SME» рядом с откликом «SME» — два разных смысла одного
        имени) или координаты схемы (mixture/process — ковариата стала бы
        двойником оси). ``None``/пусто — очистить объявление; уже записанные
        значения при точках ОСТАЮТСЯ в ``origin_tag`` (история И-1, данные
        не теряются — они лишь перестают показываться столбцами).
        """
        if not names:
            self.covariate_names = []
            return
        taken = set(self.property_names)
        taken |= set(self._full_mix.names if self._full_mix is not None else [])
        if self._full_proc is not None:
            taken |= set(self._full_proc.names)
        out: List[str] = []
        for nm in names:
            nm = str(nm).strip()
            if not nm:
                raise ValueError("Пустое имя ковариаты недопустимо.")
            if nm in out:
                raise ValueError(f"Ковариата '{nm}' объявлена дважды.")
            if nm in taken:
                raise ValueError(
                    f"Имя ковариаты '{nm}' совпадает с откликом или "
                    f"координатой схемы: одно имя с двумя смыслами — тихая "
                    f"путаница данных (A0.6). Переименуйте столбец "
                    f"(например, '{nm}_телеметрия').")
            out.append(nm)
        self.covariate_names = out

    def _clean_covariate_row(self, values: Optional[Mapping[str, Any]], *,
                             where: str) -> Dict[str, float]:
        """Валидация одной строки ковариат: имена объявлены, значения конечны.

        ``None``/пусто → ``{}`` (телеметрии на этом опыте нет — допустимо).
        """
        if not values:
            return {}
        if not self.covariate_names:
            raise ValueError(
                f"{where}: ковариаты не объявлены (set_covariate_names) — "
                f"сначала объявите столбцы, иначе опечатка имени молча "
                f"создала бы новый столбец (A0.6).")
        clean: Dict[str, float] = {}
        for k, v in values.items():
            k = str(k)
            if k not in self.covariate_names:
                raise KeyError(
                    f"{where}: ковариата '{k}' не среди объявленных "
                    f"{list(self.covariate_names)}.")
            try:
                fv = float(v)
            except (TypeError, ValueError):
                raise ValueError(
                    f"{where}: значение ковариаты '{k}' не число: {v!r}.")
            if not np.isfinite(fv):
                raise ValueError(
                    f"{where}: значение ковариаты '{k}' не конечно: {v!r}.")
            clean[k] = fv
        return clean

    def _covariate_rows(self, covariates: Optional[Sequence[Any]],
                        n: int) -> List[Dict[str, float]]:
        """Пер-строчная валидация ковариат фиксации (длина обязана быть n)."""
        if covariates is None:
            return [{} for _ in range(n)]
        rows = list(covariates)
        if len(rows) != n:
            raise ValueError(
                f"covariates: строк {len(rows)} ≠ числу точек {n}.")
        return [self._clean_covariate_row(r, where=f"covariates[{i}]")
                for i, r in enumerate(rows)]

    def set_point_covariates(self, point_index: int,
                             values: Mapping[str, Any]) -> Dict[str, Any]:
        """P3.1: записать/исправить ковариаты УЖЕ зафиксированной точки базы.

        ``point_index`` — 0-based индекс в ``self.points`` («№ опыта» − 1, как
        в :meth:`correct_measured`). ``values`` — ``{имя: значение | None}``;
        ``None`` УДАЛЯЕТ значение (стереть ошибочный ввод — телеметрия,
        в отличие от откликов, может быть честно «не снята»). Правятся ТОЛЬКО
        перечисленные ковариаты; координаты, Y и происхождение точки не
        меняются (И-1). Суррогаты НЕ переобучаются: ковариаты в модель не
        входят — в этом и смысл P3.1 («столбцы базы, не Y модели»).
        Возвращает ``{point_index, origin, changed:{имя:{old,new}}}``.
        """
        n = len(self.points)
        idx = int(point_index)
        if not (0 <= idx < n):
            raise IndexError(
                f"point_index={point_index} вне диапазона [0, {n}) общей базы.")
        if not values:
            raise ValueError(
                "Нет значений: передайте {ковариата: значение | None}.")
        removals = [str(k) for k, v in values.items() if v is None]
        upd = self._clean_covariate_row(
            {k: v for k, v in values.items() if v is not None},
            where=f"точка №{idx + 1}")
        for k in removals:
            if k not in self.covariate_names:
                raise KeyError(
                    f"точка №{idx + 1}: ковариата '{k}' не среди объявленных "
                    f"{list(self.covariate_names)}.")

        pt = self.points[idx]
        cov = dict(pt.origin_tag.get("covariates", {}) or {})
        changed: Dict[str, Dict[str, Optional[float]]] = {}
        for k, fv in upd.items():
            old = cov.get(k, None)
            cov[k] = fv
            changed[k] = {"old": (float(old) if old is not None else None),
                          "new": fv}
        for k in removals:
            old = cov.pop(k, None)
            changed[k] = {"old": (float(old) if old is not None else None),
                          "new": None}
        if cov:
            pt.origin_tag["covariates"] = cov
        else:
            pt.origin_tag.pop("covariates", None)
        origin = (pt.origin_tag.get("origin", "seed")
                  if getattr(pt, "origin_tag", None) else "seed")
        return {"point_index": idx, "origin": origin, "changed": changed}

    def point_covariates(self) -> List[Dict[str, float]]:
        """P3.1: ковариаты точек В ПОРЯДКЕ базы ``self.points`` (копии).

        Индекс строки = «№ опыта» − 1 (контракт :meth:`set_point_covariates`).
        Точка без телеметрии → пустой словарь (честное «не снято», не 0.0).
        """
        return [dict(p.origin_tag.get("covariates", {}) or {})
                for p in self.points]

    def active_point_covariates(self) -> List[Dict[str, float]]:
        """P3.1: ковариаты АКТИВНЫХ точек в порядке ``self.X`` (как
        :meth:`point_blocks` — origin_tag переживает миграцию схемы)."""
        return [dict(p.origin_tag.get("covariates", {}) or {})
                for p in self._migrated_points()]

    def active_point_missing_reasons(self) -> List[Dict[str, str]]:
        """iter98: причины непроведённых измерений АКТИВНЫХ точек в порядке
        ``self.X`` (как :meth:`active_point_covariates`)."""
        return [dict(p.origin_tag.get(MISSING_REASONS_TAG, {}) or {})
                for p in self._migrated_points()]

    # ------------------------------------------------------------------
    # P2.1 (UI_REVISION_SPEC): ДИСКРЕТНЫЕ УРОВНИ process-осей
    # ------------------------------------------------------------------
    def set_process_levels(self,
                           levels: Optional[Mapping[str, Sequence[float]]]
                           ) -> None:
        """P2.1: задать ДИСКРЕТНЫЕ уровни process-осей (ФИЗИЧЕСКИЕ единицы).

        ``levels`` — ``{имя оси: [уровни]}`` в тех же единицах, что границы оси
        в схеме (``rotor_rpm: [400, 900]``, а НЕ код [0,1]): код зависит от
        границ, и при их правке уровни «поехали бы» молча. ``None``/пусто —
        выключить (все оси непрерывны, поведение бит-в-бит прежнее); ось без
        ключа остаётся непрерывной.

        Уровни — ПОЛИТИКА кампании (что умеет железо), поэтому живут в раннере,
        а не во frozen-схеме: смена доступных передач экструдера не обязана
        поднимать версию схемы и перезапускать миграцию точек.

        Имена валидируются против ПОЛНОГО process-блока (ось можно оснастить
        уровнями до её раскрытия ``augment_phase_schema``; в генерации
        кандидатов оси вне ТЕКУЩЕЙ фазы просто выпадают — как имена в
        функциональных группах). Уровень обязан лежать в границах оси, иначе
        план предлагал бы недостижимый режим — явная ошибка (A0.6).
        """
        if not levels:
            self.process_levels = {}
            return
        if self._full_proc is None:
            raise ValueError(
                "Дискретные уровни требуют process-блок в схеме "
                "(process-осей нет — задавать уровни нечему).")
        cur_pb = self.current_schema.process_block()
        cur_bounds = (
            {nm: (float(cur_pb.lower[k]), float(cur_pb.upper[k]))
             for k, nm in enumerate(cur_pb.names)}
            if cur_pb is not None else {}
        )
        names = list(self._full_proc.names)
        out: Dict[str, List[float]] = {}
        for nm, vals in levels.items():
            nm = str(nm)
            if nm not in names:
                raise KeyError(
                    f"Ось '{nm}' не найдена среди process-осей полной схемы "
                    f"{names}.")
            j = names.index(nm)
            lo_ax, hi_ax = cur_bounds.get(
                nm, (float(self._full_proc.lower[j]),
                     float(self._full_proc.upper[j])))
            out[nm] = normalize_levels(
                vals, lower=lo_ax, upper=hi_ax, name=nm)
        # P3.3: ось не может одновременно нести сетку уровней и участвовать
        # в связке — последовательные проекции ломали бы друг друга, а
        # «почти на уровне / почти в полосе» было бы тихой ложью (A0.6).
        busy = {ax for lk in self.process_links
                for ax in (lk.minuend, lk.subtrahend)}
        conflict = sorted(set(out) & busy)
        if conflict:
            raise ValueError(
                f"Оси {conflict} участвуют в связках (process_links) — "
                f"дискретные уровни на них недопустимы: проекция на сетку и "
                f"проекция на полосу разности несовместимы. Уберите ось из "
                f"связки или из уровней.")
        self.process_levels = out

    def _levels_code_current(self) -> Dict[int, np.ndarray]:
        """Уровни ТЕКУЩЕЙ фазы в коде ``[0,1]``: ``{индекс process-оси: уровни}``.

        Индекс — позиция ВНУТРИ process-части (столбец ``q + j`` составного
        вектора). Оси вне текущей фазы выпадают: их значение достраивается
        baseline'ом при измерении и не варьируется — снапить нечего. Код
        считается по границам ТЕКУЩЕЙ схемы: именно в них живут кандидаты.
        """
        if not self.process_levels or self.d == 0:
            return {}
        pb = self.current_schema.process_block()
        if pb is None:
            return {}
        out: Dict[int, np.ndarray] = {}
        for j, nm in enumerate(pb.names):
            lv = self.process_levels.get(nm)
            if lv:
                out[j] = levels_to_code(lv, float(pb.lower[j]),
                                        float(pb.upper[j]))
        return out

    def snap_process_axes(self, X: Any) -> np.ndarray:
        """P2.1: спроецировать process-часть точек на сетки уровней (копия).

        Вход — ``n×dim`` (или один вектор) в координатах ТЕКУЩЕЙ схемы;
        непрерывные оси не трогаются, операция ИДЕМПОТЕНТНА. Публичный метод:
        тем же снапом UI показывает план, который РЕАЛЬНО будет поставлен на
        оборудовании — расхождение «план 673 об/мин, поставили 900» и есть та
        тихая потеря, против которой A0.6.
        """
        X = np.atleast_2d(np.asarray(X, float)).copy()
        lv = self._levels_code_current()
        if not lv or X.size == 0:
            return X
        if X.shape[1] < self.q + self.d:
            raise ValueError(
                f"X: ожидалось ≥{self.q + self.d} координат на точку, "
                f"дано {X.shape[1]}.")
        X[:, self.q:self.q + self.d] = snap_matrix_to_levels(
            X[:, self.q:self.q + self.d], lv)
        return X

    # ------------------------------------------------------------------
    # P3.3 (UI_REVISION_SPEC): СВЯЗАННЫЕ process-оси — разность двух осей
    # с полосой реализуемости по железу (dT_head = T_адаптер − T_пласт)
    # ------------------------------------------------------------------
    def set_process_links(self, links: Optional[Sequence[Any]]) -> None:
        """P3.3: задать СВЯЗКИ process-осей (``None``/пусто — снять).

        ``links`` — последовательность словарей ``{name, minuend, subtrahend,
        lo, hi}`` (или :class:`ProcessLink`): производная величина
        ``name = minuend − subtrahend`` обязана лежать в полосе ``[lo, hi]``
        (ФИЗИЧЕСКИЕ единицы; ``None`` у границы — односторонняя связка).
        Пример ПВХ: ``dT_head = T_адаптер − T_пласт ∈ [10, 60]``.

        Связки — ПОЛИТИКА кампании (что умеет железо), как
        :attr:`process_levels`: живут в раннере, версию схемы не трогают.
        Валидация — против ПОЛНОГО process-блока (:func:`normalize_links`:
        имена, lo<hi, непустое пересечение полосы с достижимым диапазоном,
        ось не более чем в одной связке). В генерации кандидатов связки, у
        которых хотя бы одна ось вне ТЕКУЩЕЙ фазы, выпадают (ось на
        baseline не варьируется — проецировать нечего, как уровни/группы).
        Ось связки не может нести дискретные уровни (см.
        :meth:`set_process_levels`) — явная ошибка.
        """
        if not links:
            self.process_links = []
            return
        if self._full_proc is None:
            raise ValueError(
                "Связанные оси требуют process-блок в схеме "
                "(process-осей нет — связывать нечего).")
        norm = normalize_links(
            links, names=list(self._full_proc.names),
            lower=[float(v) for v in self._full_proc.lower],
            upper=[float(v) for v in self._full_proc.upper])
        busy = {ax for lk in norm for ax in (lk.minuend, lk.subtrahend)}
        conflict = sorted(busy & set(self.process_levels))
        if conflict:
            raise ValueError(
                f"Оси {conflict} несут дискретные уровни (process_levels) — "
                f"связка на них недопустима: проекция на сетку и проекция на "
                f"полосу разности несовместимы. Уберите ось из уровней или "
                f"из связки.")
        self.process_links = norm

    def _links_current(self) -> List[Dict[str, Any]]:
        """Связки ТЕКУЩЕЙ фазы: индексы столбцов process-части + границы осей.

        Связка активна, только если ОБЕ её оси есть в текущей схеме (иначе
        отсутствующая ось держится на baseline и не варьируется — как оси
        уровней вне фазы). Границы — из ТЕКУЩЕЙ схемы: в них живут кандидаты.
        """
        if not self.process_links or self.d == 0:
            return []
        pb = self.current_schema.process_block()
        if pb is None:
            return []
        names = list(pb.names)
        out: List[Dict[str, Any]] = []
        for lk in self.process_links:
            if lk.minuend in names and lk.subtrahend in names:
                ja, jb = names.index(lk.minuend), names.index(lk.subtrahend)
                out.append({
                    "link": lk, "ja": ja, "jb": jb,
                    "a_bounds": (float(pb.lower[ja]), float(pb.upper[ja])),
                    "b_bounds": (float(pb.lower[jb]), float(pb.upper[jb]))})
        return out

    def _snap_links_code(self, Z: Any) -> np.ndarray:
        """Проекция process-части В КОДЕ [0,1] на полосы связок (копия).

        Код переводится в физические единицы по границам ТЕКУЩЕЙ схемы,
        пара (a, b) проецируется :func:`snap_pair_to_band` (минимальный L2 в
        ФИЗИЧЕСКИХ единицах — метрика в градусах осмысленна, в коде оси с
        разным размахом весились бы по-разному) и возвращается в код.
        Столбцы вне связок не трогаются; операция ИДЕМПОТЕНТНА.
        """
        Z = np.array(np.atleast_2d(np.asarray(Z, float)), copy=True)
        for e in self._links_current():
            lk = e["link"]
            ja, jb = e["ja"], e["jb"]
            aL, aU = e["a_bounds"]
            bL, bU = e["b_bounds"]
            sa = (aU - aL) if (aU - aL) > 1e-12 else 1.0
            sb = (bU - bL) if (bU - bL) > 1e-12 else 1.0
            a = aL + Z[:, ja] * sa
            b = bL + Z[:, jb] * sb
            a2, b2 = snap_pair_to_band(a, b, lk.lo, lk.hi,
                                       (aL, aU), (bL, bU))
            Z[:, ja] = (a2 - aL) / sa
            Z[:, jb] = (b2 - bL) / sb
        return Z

    def snap_linked_axes(self, X: Any) -> np.ndarray:
        """P3.3: спроецировать process-часть точек на полосы связок (копия).

        Вход — ``n×dim`` (или один вектор) в координатах ТЕКУЩЕЙ схемы (как
        :meth:`snap_process_axes`). Публичный метод: тем же снапом UI
        показывает план, который РЕАЛЬНО реализуем на железе — «план требует
        перепад 85°, нагреватель держит 60» и есть тихая потеря A0.6.
        """
        X = np.atleast_2d(np.asarray(X, float)).copy()
        if not self._links_current() or X.size == 0:
            return X
        if X.shape[1] < self.q + self.d:
            raise ValueError(
                f"X: ожидалось ≥{self.q + self.d} координат на точку, "
                f"дано {X.shape[1]}.")
        X[:, self.q:self.q + self.d] = self._snap_links_code(
            X[:, self.q:self.q + self.d])
        return X

    def linked_axes_report(self, X: Any) -> List[Dict[str, Any]]:
        """P3.3: ПРОВЕРКА РЕАЛИЗУЕМОСТИ точек по связкам (read-only, A0.6).

        Для каждой активной связки текущей фазы возвращает словарь:
        ``name`` / ``minuend`` / ``subtrahend`` / ``lo`` / ``hi`` /
        ``values`` (разность в ФИЗИЧЕСКИХ единицах по точкам) / ``ok``
        (пер-точечная реализуемость) / ``n_off`` (сколько точек вне полосы).
        Ничего не меняет и не блокирует — сигнал пользователю/UI (например,
        уровни/связки задали ПОСЛЕ построения плана).
        """
        X = np.atleast_2d(np.asarray(X, float))
        out: List[Dict[str, Any]] = []
        cur = self._links_current()
        if not cur:
            return out
        if X.size and X.shape[1] < self.q + self.d:
            raise ValueError(
                f"X: ожидалось ≥{self.q + self.d} координат на точку, "
                f"дано {X.shape[1]}.")
        for e in cur:
            lk = e["link"]
            aL, aU = e["a_bounds"]
            bL, bU = e["b_bounds"]
            sa = (aU - aL) if (aU - aL) > 1e-12 else 1.0
            sb = (bU - bL) if (bU - bL) > 1e-12 else 1.0
            a = aL + X[:, self.q + e["ja"]] * sa
            b = bL + X[:, self.q + e["jb"]] * sb
            d = a - b
            ok = (d >= lk.lo - 1e-9) & (d <= lk.hi + 1e-9)
            out.append({
                "name": lk.name, "minuend": lk.minuend,
                "subtrahend": lk.subtrahend,
                "lo": float(lk.lo), "hi": float(lk.hi),
                "values": [float(v) for v in d],
                "ok": [bool(v) for v in ok],
                "n_off": int(np.count_nonzero(~ok))})
        return out

    def set_branch_sampling_groups(self, branch_id: str,
                                   groups: Optional[Sequence[Sequence[str]]]
                                   ) -> None:
        """iter31: задать группы КОНКРЕТНОЙ ветки (эмпирическое знание из
        скрининга: компоненты показали общую природу к отклику цели).

        ``None`` — наследовать проектные группы; ``[]`` — явно без
        стратификации; список групп — использовать их в пулах этой ветки.
        """
        if branch_id not in self.branches:
            raise KeyError(f"Нет ветки '{branch_id}'.")
        if groups is None:
            self.branches[branch_id].sampling_groups = None
            return
        self.branches[branch_id].sampling_groups = (
            self._validate_sampling_groups(list(groups)))

    def _groups_free_indices(self, groups: Sequence[Sequence[str]],
                             free_mask: np.ndarray) -> List[List[int]]:
        """Группы имён → группы ПОЗИЦИЙ в свободном под-регионе фазы.

        Имена вне текущей схемы или запертые bounds'ами выпадают (их доза не
        варьируется — стратифицировать нечего); опустевшие группы отбрасываются.
        """
        names = list(self.current_schema.mixture_names)
        pos_of: Dict[int, int] = {}
        fp = 0
        for i, is_free in enumerate(free_mask):
            if is_free:
                pos_of[i] = fp
                fp += 1
        out: List[List[int]] = []
        for g in groups:
            idx = [pos_of[names.index(nm)] for nm in g
                   if nm in names and free_mask[names.index(nm)]]
            if idx:
                out.append(idx)
        return out

    # ------------------------------------------------------------------
    # iter32: preflight-диагностика плана ДО прогона (read-only, A0.6)
    # ------------------------------------------------------------------
    def preflight(self, X: Any, *,
                  groups: Optional[Sequence[Sequence[str]]] = None,
                  pairs: Optional[Sequence[Any]] = None,
                  seed: Optional[int] = None, n_ref: int = 512,
                  thresholds: Optional[PreflightThresholds] = None
                  ) -> PreflightReport:
        """iter32: preflight-диагностика дизайна ``X`` ТЕКУЩЕЙ фазы (read-only).

        Гейты — ОТНОСИТЕЛЬНЫЕ к reference-пулу той же области (``n_ref``
        кандидатов из :meth:`_phase_candidates`, детерминированно по ``seed``):
        rank/cond/VIF модельной матрицы, слипшиеся пары координат, слепые
        направления, покрытие оси суммы функциональных групп (iter31). Подробно
        — :mod:`src.design.preflight`. НИЧЕГО не меняет и НЕ блокирует (A0.6):
        ``report.passed``/``report.failures`` — сигнал пользователю/UI.

        ``groups`` — группы имён mixture-компонентов; ``None`` → проектные
        ``self.sampling_groups`` (той же политикой строится и reference).
        ``pairs`` (iter37, п.4) — обязательные 2D-пары осей (см.
        :meth:`set_preflight_pairs`); ``None`` → проектные
        ``self.preflight_pairs``; пары с осями вне текущей фазы выпадают.
        """
        s = self.seed if seed is None else int(seed)
        X = np.atleast_2d(np.asarray(X, float))
        if X.shape[1] != self.dim:
            raise ValueError(f"X: ожидалось {self.dim} координат на точку, "
                             f"дано {X.shape[1]}.")
        eff = (self.sampling_groups if groups is None
               else self._validate_sampling_groups(list(groups)))
        X_ref = self._phase_candidates(int(n_ref), s + 20259, groups=eff)
        names = list(self.current_schema.mixture_names)
        idx_groups = [[names.index(nm) for nm in g if nm in names]
                      for g in eff]
        idx_groups = [g for g in idx_groups if g]
        # iter37 (п.4): пары осей → индексы координат текущей фазы; пара с
        # осью вне фазы выпадает из проверки (как имена в группах)
        coord_names = names + list(self.current_schema.process_names)
        eff_pairs = (self.preflight_pairs if pairs is None else [
            ([a] if isinstance(a, str) else [str(x) for x in a],
             [b] if isinstance(b, str) else [str(x) for x in b])
            for a, b in pairs])
        idx_pairs = []
        for ax, bx in eff_pairs:
            if all(nm in coord_names for nm in list(ax) + list(bx)):
                idx_pairs.append(([coord_names.index(nm) for nm in ax],
                                  [coord_names.index(nm) for nm in bx]))
        return preflight_design(self.current_schema, X, X_ref,
                                groups=idx_groups or None,
                                pairs=idx_pairs or None,
                                thresholds=thresholds)



    # ------------------------------------------------------------------
    # Ветки (контейнеры намерения; модель — общая)
    # ------------------------------------------------------------------
    def add_branch(self, name: str, goal: Mapping[str, DesirabilitySpec],
                   budget: int = 10, satisfy_at: float = 0.9,
                   branch_id: Optional[str] = None,
                   sampling_groups: Optional[Sequence[Sequence[str]]] = None, *,
                   description: str = "",
                   tags: Optional[Sequence[str]] = None,
                   region_bounds: Optional[Mapping[str, Tuple[float, float]]] = None
                   ) -> Branch:
        unknown = set(goal) - set(self.property_names)
        if unknown:
            raise KeyError(f"Цель ветки ссылается на неизвестные свойства: "
                           f"{sorted(unknown)} (есть: {self.property_names}).")
        bid = branch_id or f"b{len(self.branches) + 1}"
        if bid in self.branches:
            raise ValueError(f"Ветка '{bid}' уже существует.")
        groups = (self._validate_sampling_groups(list(sampling_groups))
                  if sampling_groups is not None else None)
        clean_tags = [str(t).strip() for t in (tags or []) if str(t).strip()]
        br = Branch(id=bid, name=name, goal=dict(goal),
                    budget=int(budget), satisfy_at=float(satisfy_at),
                    sampling_groups=groups,
                    description=str(description or "").strip(),
                    tags=clean_tags)
        self.branches[bid] = br
        if region_bounds is not None:
            try:
                self.set_branch_region(bid, region_bounds)
            except Exception:
                self.branches.pop(bid, None)
                raise
        return br

    def update_branch_meta(self, branch_id: str, *,
                           name: Optional[str] = None,
                           description: Optional[str] = None,
                           tags: Optional[Sequence[str]] = None) -> Branch:
        """iter110: обновить карточку продукта ветки (имя, описание, теги)."""
        if branch_id not in self.branches:
            raise KeyError(f"Нет ветки '{branch_id}'.")
        br = self.branches[branch_id]
        if name is not None:
            nm = str(name).strip()
            if not nm:
                raise ValueError("Имя ветки не может быть пустым.")
            br.name = nm
        if description is not None:
            br.description = str(description).strip()
        if tags is not None:
            br.tags = [str(t).strip() for t in tags if str(t).strip()]
        return br

    # ------------------------------------------------------------------
    # iter110: per-branch субобласть в ФИЗИЧЕСКИХ единицах (многопродуктовость)
    # ------------------------------------------------------------------
    def _validate_branch_region(self,
                                bounds: Mapping[str, Tuple[float, float]]
                                ) -> Dict[str, Tuple[float, float]]:
        """Проверить и нормализовать ``region_bounds`` ветки в физике."""
        mix_full = set(self._full_mix.names if self._full_mix is not None else [])
        proc_full = set(self._full_proc.names if self._full_proc is not None else [])
        known = mix_full | proc_full
        out: Dict[str, Tuple[float, float]] = {}
        for var, pair in bounds.items():
            v = str(var)
            if v not in known:
                raise KeyError(
                    f"Переменная '{v}' в region_bounds не найдена в схеме "
                    f"(mixture={sorted(mix_full)}, process={sorted(proc_full)}).")
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(
                    f"region_bounds['{v}']: ожидалась пара (lo, hi), дано {pair!r}.")
            lo, hi = float(pair[0]), float(pair[1])
            if not (np.isfinite(lo) and np.isfinite(hi)):
                raise ValueError(
                    f"region_bounds['{v}']: границы должны быть конечными числами.")
            if lo > hi + 1e-12:
                raise ValueError(
                    f"region_bounds['{v}']: нижняя граница {lo} > верхней {hi}.")
            if v in mix_full and (lo < -1e-12 or hi > 1.0 + 1e-12):
                raise ValueError(
                    f"region_bounds['{v}']: mixture-доли должны быть в [0, 1], "
                    f"дано ({lo}, {hi}).")
            out[v] = (lo, hi)
        self._build_branch_region_schema(out)
        return out

    def _build_branch_region_schema(
        self, bounds: Optional[Mapping[str, Tuple[float, float]]]
    ) -> ProjectSchema:
        """Пересечение ``self.current_schema`` с ``bounds`` ветки (в физике)."""
        if not bounds:
            return self.current_schema
        sch = self.current_schema
        new_blocks: List[VariableBlock] = []
        for blk in sch.blocks:
            lo = list(blk.lower)
            hi = list(blk.upper)
            changed = False
            for j, nm in enumerate(blk.names):
                if nm in bounds:
                    blo, bhi = bounds[nm]
                    nlo = max(lo[j], float(blo))
                    nhi = min(hi[j], float(bhi))
                    if nlo > nhi + 1e-9:
                        raise ValueError(
                            f"Субобласть ветки по '{nm}' [{blo}, {bhi}] не "
                            f"пересекается с областью проекта [{lo[j]}, {hi[j]}].")
                    lo[j], hi[j] = nlo, max(nlo, nhi)
                    changed = True
            if changed:
                new_blocks.append(VariableBlock(
                    kind=blk.kind, names=blk.names,
                    lower=tuple(lo), upper=tuple(hi)))
            else:
                new_blocks.append(blk)
        return sch.with_changes(blocks=tuple(new_blocks))

    def set_branch_region(self, branch_id: str,
                          bounds: Optional[Mapping[str, Tuple[float, float]]]
                          ) -> Optional[Dict[str, Tuple[float, float]]]:
        """iter110: задать/снять субобласть ветки в ФИЗИЧЕСКИХ единицах."""
        if branch_id not in self.branches:
            raise KeyError(f"Нет ветки '{branch_id}'.")
        br = self.branches[branch_id]
        if not bounds:
            br.region_bounds = None
            return None
        clean = self._validate_branch_region(bounds)
        br.region_bounds = clean
        return dict(clean)

    def branch_region_schema(self, branch_id: str) -> ProjectSchema:
        """iter110: эффективная схема (пересечение области проекта и субобласти ветки)."""
        if branch_id not in self.branches:
            raise KeyError(f"Нет ветки '{branch_id}'.")
        return self._build_branch_region_schema(
            self.branches[branch_id].region_bounds)

    def _branch_process_code_bounds(self, branch_id: str
                                    ) -> Tuple[List[float], List[float]]:
        """Границы process-осей ветки в КОДЕ ``self.current_schema`` (0..1)."""
        if self.d == 0:
            return [], []
        br = self.branches[branch_id]
        if not br.region_bounds:
            return [0.0] * self.d, [1.0] * self.d
        pb_proj = self.current_schema.process_block()
        pb_br = self.branch_region_schema(branch_id).process_block()
        lo_code = np.clip(pb_proj.to_code(pb_br.lower), 0.0, 1.0)
        hi_code = np.clip(pb_proj.to_code(pb_br.upper), 0.0, 1.0)
        hi_code = np.maximum(lo_code, hi_code)
        return [float(v) for v in lo_code], [float(v) for v in hi_code]

    def _branch_candidates(self, branch_id: str, n: int, seed: int) -> np.ndarray:
        """iter110: кандидаты в координатах ``current_schema``, уважающие ``branch.region_bounds``."""
        br = self.branches[branch_id]
        if not br.region_bounds:
            return self._phase_candidates(n, seed, groups=br.sampling_groups)

        br_schema = self.branch_region_schema(branch_id)
        rng = np.random.default_rng(int(seed))
        n = int(n)
        mb = br_schema.mixture_block()
        lo = np.asarray(mb.lower, float)
        hi = np.asarray(mb.upper, float)

        mix: Optional[np.ndarray] = None
        if self.phr_spec is not None and list(self.phr_spec.component_names) == list(mb.names):
            kept: List[np.ndarray] = []
            for _ in range(6):
                draw_n = max(n * 4, 2000)
                cand_m = np.atleast_2d(self.phr_spec.sample_candidates(
                    draw_n, seed=int(rng.integers(0, 2**31 - 1))))
                ok = np.all((cand_m >= lo - 1e-9) & (cand_m <= hi + 1e-9), axis=1)
                if np.any(ok):
                    kept.append(cand_m[ok])
                    if sum(len(k) for k in kept) >= n:
                        break
            if kept:
                mix = np.vstack(kept)[:n]
        if mix is None:
            locked = (hi - lo) < 1e-12
            free = ~locked
            held = lo.copy()
            remainder = 1.0 - float(held[locked].sum())
            mix = np.tile(held, (n, 1))
            if free.any():
                if remainder < 1e-12:
                    if np.any(lo[free] > 1e-12):
                        raise ValueError(
                            "Запертые компоненты субобласти ветки съедают всю смесь, "
                            "но у свободных lower > 0.")
                    mix[:, free] = 0.0
                else:
                    sub = SimplexRegion(
                        lower=lo[free] / remainder,
                        upper=np.clip(hi[free] / remainder, 0.0, 1.0))
                    eff = (self.sampling_groups if br.sampling_groups is None
                           else br.sampling_groups)
                    idx_groups = self._groups_free_indices(eff, free)
                    w = sub.random_points(
                        n, seed=int(rng.integers(0, 2**31 - 1)),
                        groups=idx_groups or None)
                    mix[:, free] = w * remainder

        if self.d == 0:
            return mix

        plo_c, phi_c = self._branch_process_code_bounds(branch_id)
        plo_a = np.asarray(plo_c, float)
        phi_a = np.asarray(phi_c, float)
        from scipy.stats import qmc
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            sampler = qmc.Sobol(d=self.d, scramble=True,
                                seed=int(rng.integers(0, 2**31 - 1)))
            U = sampler.random(len(mix))
        Z = plo_a + U * (phi_a - plo_a)
        lv = self._levels_code_current()
        if lv:
            lv_br = {
                j: [v for v in vals if plo_a[j] - 1e-9 <= v <= phi_a[j] + 1e-9]
                for j, vals in lv.items()
            }
            lv_br = {j: vals for j, vals in lv_br.items() if vals}
            if lv_br:
                Z = snap_matrix_to_levels(Z, lv_br)
        if self._links_current():
            Z = np.clip(self._snap_links_code(Z), plo_a, phi_a)
        return np.hstack([mix, Z])

    def branch_x_best_real(self, branch_id: str) -> Optional[Dict[str, float]]:
        """iter110: лучший измеренный рецепт ветки в ФИЗИЧЕСКИХ единицах."""
        if branch_id not in self.branches:
            raise KeyError(f"Нет ветки '{branch_id}'.")
        br = self.branches[branch_id]
        if br.x_best_real is not None:
            return dict(br.x_best_real)
        if br.x_best is None:
            return None
        xb = np.asarray(br.x_best, float).ravel()
        out: Dict[str, float] = {}
        if self._full_mix is not None:
            for j, nm in enumerate(self._full_mix.names):
                if j < xb.size:
                    out[str(nm)] = float(xb[j])
        if self._full_proc is not None and xb.size >= self.q_full + self.d_full:
            real_p = self._full_proc.from_code(xb[self.q_full:self.q_full + self.d_full])
            for j, nm in enumerate(self._full_proc.names):
                out[str(nm)] = float(real_p[j])
        return out

    def set_branch_cost(self, branch_id: str, composition_price_fn,
                        cost_spec: DesirabilitySpec, *,
                        rho_property: str = "rho",
                        cost_name: str = "price") -> None:
        """§15.6 §3: задать ЦЕНОВУЮ цель ветки — цена за изделие как ``min``.

        ``price_изд = composition_price_fn(Xc) · ρ̂(Xc)`` (см. ``make_item_cost_fn``):
        ``composition_price_fn`` — цена состава ₽/кг (зависит от состава), ρ̂ —
        среднее ОБЩЕГО суррогата ``rho_property``. Цена НЕ хранится отдельным
        свойством и НЕ фитится в Шеффе — собирается на лету из ТЕКУЩИХ суррогатов
        (ρ̂ меняется каждый раунд). ``cost_spec`` — фиксированный ``min``-диапазон
        цены (одинаков для acquisition/argmax/измеренного d_best).

        ``rho_property`` обязан быть полноценным GP-свойством (есть в оракуле):
        измеренный d_best считает цену по ИЗМЕРЕННОЙ ρ, а acquisition/argmax — по ρ̂.
        """
        if branch_id not in self.branches:
            raise KeyError(f"Нет ветки '{branch_id}'.")
        if rho_property not in self.property_names:
            raise KeyError(f"ρ-свойство '{rho_property}' не среди свойств оракула "
                           f"{self.property_names} (§3: ρ — полноценный отклик).")
        self._branch_cost[branch_id] = {
            "price_fn": composition_price_fn, "cost_spec": cost_spec,
            "cost_name": str(cost_name), "rho_property": str(rho_property)}

    def _branch_cost_fn(self, branch_id: str):
        """``(cost_fn, cost_name, cost_spec)`` ценовой цели ветки или ``(None,)*3``.

        ``cost_fn`` собирается из ТЕКУЩИХ суррогатов (ρ̂ = ``surrogates[rho]``) —
        вызывать ПОСЛЕ ``fit_surrogates``. Нет ценовой цели ⇒ ``(None, None, None)``
        (ветка чисто техническая, обратная совместимость)."""
        cfg = self._branch_cost.get(branch_id)
        if cfg is None:
            return None, None, None
        rho = cfg["rho_property"]
        if rho not in self.surrogates:
            raise KeyError(f"Нет суррогата ρ '{rho}' — сначала fit_surrogates().")
        rho_pred = (lambda X, gp=self.surrogates[rho]: gp.predict(X).mean)
        cost_fn = make_item_cost_fn(cfg["price_fn"], rho_pred)
        return cost_fn, cfg["cost_name"], cfg["cost_spec"]

    # ------------------------------------------------------------------
    # iter43 (UI_REVISION_SPEC §43.1): ВЕРОЯТНОСТНЫЕ ограничения ветки
    # ``Pr(y ∈ [y_min, y_max]) ≥ 1−α``. Хранятся в runner (образец ценовой
    # ноги ``_branch_cost``): это ПОЛИТИКА постановки, а не цель — d-фактор
    # ``clip(p/(1−α),0,1)`` МНОЖИТЕЛЬ к d_overall, в ``Branch.goal`` ему
    # места нет (иначе роль отклика поехала бы в OPTIMIZED, §5).
    # ------------------------------------------------------------------
    def set_branch_chance(self, branch_id: str,
                          constraints: Optional[Mapping[str, ChanceConstraint]]
                          ) -> None:
        """iter43: задать вероятностные ограничения ветки (``None``/пусто — снять).

        ``constraints`` — ``{свойство: ChanceConstraint}``; свойство обязано быть
        среди свойств оракула (σ-канал строится из ОБЩЕГО суррогата, §5/§12) —
        иначе ``KeyError``. Ограничение может НЕ входить в ``goal`` ветки
        (постановка ΔE: «не цель, а допуск»). Заданные здесь ограничения
        ПОДСТАВЛЯЮТСЯ в :meth:`optimize_xbest` автоматически: молча
        игнорировать введённое пользователем ограничение нельзя (A0.6).
        """
        if branch_id not in self.branches:
            raise KeyError(f"Нет ветки '{branch_id}'.")
        if not constraints:
            self._branch_chance.pop(branch_id, None)
            return
        out: Dict[str, ChanceConstraint] = {}
        for prop, con in constraints.items():
            if prop not in self.property_names:
                raise KeyError(
                    f"Отклик '{prop}' вероятностного ограничения не среди "
                    f"свойств оракула {self.property_names}.")
            if not isinstance(con, ChanceConstraint):
                raise TypeError(
                    f"Ограничение по '{prop}' должно быть ChanceConstraint, "
                    f"дано {type(con).__name__}.")
            out[str(prop)] = con
        self._branch_chance[branch_id] = out

    def branch_chance(self, branch_id: str) -> Dict[str, ChanceConstraint]:
        """iter43: вероятностные ограничения ветки (копия; пусто — их нет)."""
        if branch_id not in self.branches:
            raise KeyError(f"Нет ветки '{branch_id}'.")
        return dict(self._branch_chance.get(branch_id, {}))

    # ------------------------------------------------------------------
    # iter100: ГЕЙТ ИЗМЕРИМОСТИ ветки (feasibility-aware acquisition)
    # ------------------------------------------------------------------
    def set_branch_gate(self, branch_id: str, response: Optional[str],
                        threshold: float = 0.0, direction: str = "ge") -> None:
        """iter100: объявить гейт измеримости ветки (``response=None`` — снять).

        ``response`` — отклик «образец получен» (измерим всегда; при
        ``response < threshold`` для ``"ge"`` зависимые отклики не снимаются —
        MISSING). Обязан быть среди свойств оракула. В :meth:`propose_points`
        explore-член acquisition умножается на ``P(измеримо|x)`` из общего
        суррогата гейта (:func:`design.branches.gate_feasibility`); exploit
        (argmax) не трогается — там гейт держит цель ветки (канон §16.2.1).
        """
        if branch_id not in self.branches:
            raise KeyError(f"Нет ветки '{branch_id}'.")
        if response is None:
            self._branch_gate.pop(branch_id, None)
            return
        self._branch_gate[branch_id] = self._gate_dict(response, threshold,
                                                       direction)

    def _gate_dict(self, response: str, threshold: float,
                   direction: str) -> Dict[str, Any]:
        """Проверить и собрать словарь гейта; объявить отклик гейтом
        (iter104: область обучения → история, см. :meth:`set_project_gate`)."""
        if response not in self.property_names:
            raise KeyError(f"Гейт '{response}' не среди свойств оракула "
                           f"{self.property_names}.")
        if direction not in ("ge", "le"):
            raise ValueError(f"direction гейта: 'ge' | 'le', дано '{direction}'.")
        g = {"response": str(response), "threshold": float(threshold),
             "direction": str(direction)}
        if self.training_scope(response) != SCOPE_HISTORY:
            self.set_training_scope(response, SCOPE_HISTORY)
        return g

    def branch_gate(self, branch_id: str) -> Optional[Dict[str, Any]]:
        """iter100: СОБСТВЕННЫЙ гейт измеримости ветки (копия) или ``None``.
        Действующий гейт с учётом проектного — :meth:`effective_branch_gate`."""
        if branch_id not in self.branches:
            raise KeyError(f"Нет ветки '{branch_id}'.")
        g = self._branch_gate.get(branch_id)
        return dict(g) if g else None

    # ------------------------------------------------------------------
    # iter104: ПРОЕКТНЫЙ гейт измеримости (уровень кампании, не ветки)
    # ------------------------------------------------------------------
    def set_project_gate(self, response: Optional[str],
                         threshold: float = 0.0, direction: str = "ge") -> None:
        """iter104: объявить гейт измеримости ПРОЕКТА (``response=None`` — снять).

        Гейт — отклик «образец получен» и его порог: это физика кампании
        (при ``gate < threshold`` зависимые отклики не снимаются — MISSING),
        а не намерение отдельной ветки. Проектный гейт нужен там, где ветки
        ещё нет: добор области (:meth:`propose_seed` / :meth:`propose_augment`
        с множителем :meth:`gate_feasibility_fn`) — и служит гейтом по
        умолчанию для веток без собственного (:meth:`effective_branch_gate`).

        Объявление гейта переводит область обучения его суррогата на всю
        историю (:meth:`set_training_scope` → ``history``, §16.2.1.5): после
        сужения области к кромке дыры активный пул теряет провалившиеся
        точки — весь отрицательный класс гейта — и множитель измеримости
        «забывает дыру» (iter103). Снятие гейта область обучения НЕ
        возвращает: это отдельное решение технолога. Валидация — как у
        :meth:`set_branch_gate` (``KeyError`` / ``ValueError``).
        """
        if response is None:
            self._project_gate = None
            return
        self._project_gate = self._gate_dict(response, threshold, direction)

    def project_gate(self) -> Optional[Dict[str, Any]]:
        """iter104: проектный гейт измеримости (копия) или ``None``."""
        return dict(self._project_gate) if self._project_gate else None

    def effective_branch_gate(self, branch_id: str) -> Optional[Dict[str, Any]]:
        """iter104: действующий гейт ветки — собственный, иначе проектный,
        иначе ``None``. Копия; ключ ``source`` = ``"branch"`` | ``"project"``."""
        if branch_id not in self.branches:
            raise KeyError(f"Нет ветки '{branch_id}'.")
        g = self._branch_gate.get(branch_id)
        if g:
            return {**g, "source": "branch"}
        if self._project_gate:
            return {**self._project_gate, "source": "project"}
        return None

    def _branch_feasibility(self, branch_id: str):
        """``X → P(измеримо|x)`` по действующему гейту ветки (собственный или
        проектный, iter104), либо ``None`` (гейта нет или суррогат гейта ещё
        не рождён — тогда честно без множителя)."""
        g = self.effective_branch_gate(branch_id)
        if not g or g["response"] not in self.surrogates:
            return None
        return gate_feasibility(self.surrogates[g["response"]],
                                g["threshold"], g["direction"])

    def project_feasibility_fn(self):
        """iter104: множитель измеримости по ПРОЕКТНОМУ гейту для добора без
        ветки (:meth:`propose_seed` / :meth:`propose_augment`). Проектный гейт
        не объявлен — ``None`` (добор без множителя, как прежде); суррогат
        гейта ещё не обучен — ``RuntimeError`` из :meth:`gate_feasibility_fn`
        (A0.6: молчаливого ``≡ 1`` нет)."""
        g = self._project_gate
        if not g:
            return None
        return self.gate_feasibility_fn(g["response"], g["threshold"],
                                        g["direction"])

    def gate_feasibility_fn(self, response: str, threshold: float,
                            direction: str = "ge"):
        """iter103: множитель измеримости ``X → P(измеримо|x)`` БЕЗ ветки.

        Для добора точек области (:meth:`propose_augment` /
        :meth:`propose_seed` с ``feasibility=``), где ветки ещё нет или гейт
        нужен вне её контекста. Читает ОБЩИЙ суррогат гейт-отклика
        (:func:`design.branches.gate_feasibility`). Отклик не среди свойств —
        ``KeyError``; суррогат гейта ещё не обучен (ни одного измерения) —
        ``RuntimeError`` с причиной, а не молчаливый множитель ≡ 1: без данных
        о гейте измеримость выводить нечем (A0.6).
        """
        if response not in self.property_names:
            raise KeyError(f"Гейт '{response}' не среди свойств оракула "
                           f"{self.property_names}.")
        if direction not in ("ge", "le"):
            raise ValueError(f"direction гейта: 'ge' | 'le', дано '{direction}'.")
        if response not in self.surrogates:
            cov = self.surrogate_coverage().get(response, {})
            raise RuntimeError(
                f"Суррогат гейта '{response}' не обучен (измерений: "
                f"{cov.get('n_train', 0)} из {cov.get('n_base', 0)} точек) — "
                f"P(измеримо|x) вывести нечем. Сначала домерьте гейт.")
        return gate_feasibility(self.surrogates[response], float(threshold),
                                direction)

    def edge_box_to_deltas(self, box: Mapping[str, "tuple"], *,
                           axes: Optional[Sequence[str]] = None
                           ) -> Dict[str, "tuple"]:
        """iter103: бокс :func:`design.branches.edge_region` → дельты
        :meth:`move_region` в единицах СХЕМЫ.

        ``edge_region`` работает в координатах кандидатов: mixture — доли,
        process — КОД [0,1]. Границы process-блока схемы (и ``move_region``)
        — физика (iter102). Здесь process-оси переводятся кодом → физика по
        ТЕКУЩЕМУ блоку (``from_code``), mixture-компоненты берутся дословно.
        ``axes`` — какие оси включить (дефолт — все имена бокса); неизвестное
        имя — ``KeyError``. Read-only: ничего не двигает.
        """
        sch = self.current_schema
        mix_names = list(sch.mixture_names)
        proc_names = list(sch.process_names)
        pb = sch.process_block()
        names = list(box.keys()) if axes is None else [str(a) for a in axes]
        out: Dict[str, "tuple"] = {}
        for nm in names:
            if nm not in box:
                raise KeyError(f"Ось '{nm}' отсутствует в боксе {sorted(box)}.")
            lo, hi = (float(v) for v in box[nm])
            if nm in mix_names:
                out[nm] = (lo, hi)
            elif nm in proc_names and pb is not None:
                j = proc_names.index(nm)
                code = np.zeros(len(proc_names))
                code[j] = lo
                lo_r = float(pb.from_code(code)[j])
                code[j] = hi
                hi_r = float(pb.from_code(code)[j])
                out[nm] = (lo_r, hi_r)
            else:
                raise KeyError(f"Ось '{nm}' не среди компонентов "
                               f"{mix_names} и process-осей {proc_names}.")
        return out


    # ------------------------------------------------------------------
    # §5/§12 РОЛЬ ОТКЛИКА в ветке — атрибут (ветка × отклик), ВЫВОДИТСЯ из
    # текущего намерения (goal + ценовая конфигурация), а НЕ хранится отдельно
    # (нет дубля состояния). Приоритет M2: OPTIMIZED > PRICE_INPUT > REFERENCE —
    # роль всегда однозначна (XOR честности §5). Аналог _border_origin: политика
    # раннера, НЕ во frozen-схеме. Атрибуция branch-local (Гр-3): эти методы
    # читают ТОЛЬКО намерение запрошенной ветки.
    # ------------------------------------------------------------------
    def response_role(self, branch_id: str, response: str) -> str:
        """Роль ``response`` В КОНТЕКСТЕ ветки ``branch_id`` (приоритет M2).

        ``OPTIMIZED`` — отклик есть в ``branch.goal`` (нога качества d_i);
        ``PRICE_INPUT`` — отклик НЕ цель, но это ρ ценовой ноги ветки
        (``set_branch_cost`` ⇒ σ_ρ-разведка засчитывается в деньги, §3);
        ``REFERENCE`` — меряется оракулом, но ни цель, ни ρ-цены (справочный).

        Приоритет OPTIMIZED > PRICE_INPUT снимает двойную роль ρ (Гр-1): если
        ρ одновременно в ``goal`` и питает цену, роль = ``OPTIMIZED`` (вся σ_ρ
        ушла в качество), а ценовой σ_ρ-канал зануляется на шаге атрибуции — см.
        :meth:`price_channel_suppressed`.
        """
        if branch_id not in self.branches:
            raise KeyError(f"Нет ветки '{branch_id}'.")
        if response not in self.property_names:
            raise KeyError(f"Отклик '{response}' не среди свойств оракула "
                           f"{self.property_names}.")
        if response in self.branches[branch_id].goal:
            return ROLE_OPTIMIZED
        cfg = self._branch_cost.get(branch_id)
        if cfg is not None and response == cfg["rho_property"]:
            return ROLE_PRICE_INPUT
        return ROLE_REFERENCE

    def branch_roles(self, branch_id: str) -> Dict[str, str]:
        """Карта ``{отклик → роль}`` по ВСЕМ свойствам оракула для ветки."""
        return {p: self.response_role(branch_id, p) for p in self.property_names}

    def responses_by_role(self, branch_id: str) -> Dict[str, List[str]]:
        """Обратный индекс ``{роль → [отклики]}`` (порядок свойств оракула)."""
        out: Dict[str, List[str]] = {r: [] for r in ROLE_PRIORITY}
        for p in self.property_names:
            out[self.response_role(branch_id, p)].append(p)
        return out

    def price_channel_suppressed(self, branch_id: str) -> bool:
        """ρ ценовой ноги имеет роль OPTIMIZED ⇒ σ_ρ-ценовой канал занулён (Гр-1).

        ``True`` только когда у ветки есть ценовая нога И её ``rho_property``
        попал в ``goal`` (роль ρ = OPTIMIZED по приоритету M2). Это read-only
        диагностика-крючок для атрибуции (шаг B): денежная нога от σ_ρ-разведки
        в такой ветке = 0 (вся неопределённость ρ уже оправдана качеством),
        ценовая выгода остаётся лишь от ВЫБОРА состава (детерминированный
        price_состав·μ_ρ). ``False`` ⇒ либо нет цены, либо ρ — чистый PRICE_INPUT.
        """
        cfg = self._branch_cost.get(branch_id)
        if cfg is None:
            return False
        return cfg["rho_property"] in self.branches[branch_id].goal

    # ------------------------------------------------------------------
    # §16 D — ФАКТИЧЕСКАЯ денежная нога стопа ветки, ЧИТАЮЩАЯ роль ρ.
    # Тянет зануление σ_ρ-канала (price_channel_suppressed, Гр-1) до РЕАЛЬНОГО
    # денежного VoI-гейта: economic_value ветки считается через
    # price_attributed_value с rho_optimized=price_channel_suppressed(bid).
    # Раньше rho_optimized жил лишь в ЧИСТЫХ функциях economic_stop, а раннер
    # денежную ногу не вызывал вовсе (в §15.6-пути активны только триада/
    # boundary_signal). Атрибуция branch-local: читает намерение ИМЕННО ветки.
    # ------------------------------------------------------------------
    def _branch_reference_recipe(self, branch_id: str) -> np.ndarray:
        """Опорный «инкумбент» ветки в координатах ТЕКУЩЕЙ схемы (длина q+d).

        Это опорная точка для атрибуции прироста (§5): относительно неё считаются
        ``price_best`` (порог EI) и ``d_overall_cur`` (база Δlog d_overall). Если у
        ветки есть измеренный ``x_best``, совместимый с текущим q (mixture-доли
        суммируются в 1) — берём его срез к текущей схеме; иначе нейтральная
        опорная точка: ЦЕНТРОИД mixture-региона + process-baseline (всегда
        допустима, фазо-устойчива — не зависит от того, бежали ли уже раунды).
        """
        proc = (self.baseline[self.q_full:self.q_full + self.d].copy()
                if self.d > 0 else np.empty(0))
        br = self.branches[branch_id]
        # iter110: если есть x_best_real в физике — читаем прямо из него
        # (не дрейфует при move_region / смене границ схемы).
        if br.x_best_real is not None:
            mix_names = list(self.current_schema.mixture_names)
            if all(nm in br.x_best_real for nm in mix_names):
                mix = np.asarray([float(br.x_best_real[nm]) for nm in mix_names], float)
                if abs(float(mix.sum()) - 1.0) < 1e-6:
                    if self.d > 0:
                        proc_names = list(self.current_schema.process_names)
                        if all(nm in br.x_best_real for nm in proc_names):
                            p_real = np.asarray(
                                [float(br.x_best_real[nm]) for nm in proc_names], float)
                            proc = self._proc_real_to_code(p_real)
                    return np.concatenate([mix, proc]) if self.d > 0 else mix
        xb = br.x_best
        if xb is not None:
            xb = np.asarray(xb, float).ravel()
            mix = xb[:self.q]
            if mix.size == self.q and abs(float(mix.sum()) - 1.0) < 1e-6:
                if self.d > 0 and xb.size >= self.q_full + self.d_full:
                    # iter102: x_best — полный вектор (код ПОЛНОЙ схемы);
                    # в координаты фазы — через физику (границы могли двигаться)
                    proc = self._from_full_process(
                        xb[self.q_full:self.q_full + self.d_full])
                return np.concatenate([mix, proc]) if self.d > 0 else mix
        mix = np.asarray(self._mixture_region().centroid(), float).ravel()
        return np.concatenate([mix, proc]) if self.d > 0 else mix

    def branch_economic_value(self, branch_id: str, *, n_candidates: int = 600,
                              n_mc: int = 512, horizon: Optional[float] = None,
                              x_ref: Optional[Sequence[float]] = None,
                              price_best: Optional[float] = None,
                              seed: Optional[int] = None) -> float:
        """§16 D: ЧЕСТНАЯ денежная ценность раунда ветки (₽ за горизонт),
        АТРИБУТИРОВАННАЯ ценовой оси и ЧИТАЮЩАЯ роль ρ (Гр-1).

        Связывает три куска §16 в один денежный сигнал:
          1. σ_ρ-разведку — :func:`expected_price_improvement` (EI на удешевление
             изделия ``price_изд = price_состав·ρ``, ρ~N(μ̂,σ̂) общего суррогата);
          2. атрибуцию §5 — :func:`price_attributed_value` (деньги ТОЛЬКО за
             прирост ``d_overall`` ветки ИМЕННО через цену, не за «фантом дешёвого
             угла»);
          3. РОЛЬ ρ — ``rho_optimized=self.price_channel_suppressed(branch_id)``:
             если ρ носит роль OPTIMIZED (цель И питает цену), ВЕСЬ ценовой
             разведочный канал занулён (``α≡0``) — двойной счёт одной δρ убран.

        Ветка без ценовой ноги (``set_branch_cost`` не задан) ⇒ ``0.0``: денежного
        VoI-гейта нет (чисто техническая ветка, обратная совместимость). Опорный
        инкумбент — :meth:`_branch_reference_recipe` (или ``x_ref`` override, в
        координатах текущей схемы); ``price_best`` по умолчанию — цена изделия в
        опорной точке. Это ДИАГНОСТИКА (read-only): метод ничего не измеряет.
        """
        from ..optimize.economic_stop import (expected_price_improvement,
                                               price_attributed_value)
        from ..optimize.desirability import desirability_value
        if branch_id not in self.branches:
            raise KeyError(f"Нет ветки '{branch_id}'.")
        cfg = self._branch_cost.get(branch_id)
        if cfg is None:
            return 0.0                  # нет ценовой ноги ⇒ денежного гейта нет
        if not self.surrogates:
            self.fit_surrogates()
        br = self.branches[branch_id]
        rho = cfg["rho_property"]
        cost_name = cfg["cost_name"]
        cost_spec = cfg["cost_spec"]
        price_fn = cfg["price_fn"]
        s = (self.seed + 2000 + br.spent) if seed is None else int(seed)
        # iter31: пул кандидатов ветки уважает её группы (None → проектные)
        br_groups = br.sampling_groups

        # опорный рецепт (инкумбент) и его цена/качество (по ρ̂ суррогата)
        x_cur = (np.asarray(x_ref, float).ravel() if x_ref is not None
                 else self._branch_reference_recipe(branch_id))
        Xc_cur = x_cur.reshape(1, -1)
        pc_cur = float(np.asarray(price_fn(Xc_cur), float).ravel()[0])
        rho_cur = float(np.asarray(self.surrogates[rho].predict(Xc_cur).mean,
                                   float).ravel()[0])
        price_cur = pc_cur * rho_cur
        pb = price_cur if price_best is None else float(price_best)

        specs = dict(br.goal)
        specs[cost_name] = cost_spec
        desir = Desirability(specs)

        def _d_overall(X, price_item):
            means = {n: np.asarray(self.surrogates[n].predict(X).mean,
                                   float).ravel() for n in br.goal}
            means[cost_name] = np.asarray(price_item, float).ravel()
            return np.asarray(desir.overall(means), float).ravel()

        d_overall_cur = float(_d_overall(Xc_cur, [price_cur])[0])
        d_price_cur = float(np.asarray(desirability_value(price_cur, cost_spec),
                                       float).ravel()[0])

        cand = self._branch_candidates(branch_id, int(n_candidates), s)
        pc_c = np.asarray(price_fn(cand), float).ravel()
        pred = self.surrogates[rho].predict(cand)
        rho_mean = np.asarray(pred.mean, float).ravel()
        rho_std = np.asarray(pred.std, float).ravel()
        price_item_c = pc_c * rho_mean
        d_overall_cand = _d_overall(cand, price_item_c)
        d_price_cand = np.asarray(desirability_value(price_item_c, cost_spec),
                                  float).ravel()

        price_savings = expected_price_improvement(
            pc_c, rho_mean, rho_std, price_best=pb, n_mc=int(n_mc), seed=s + 7)

        price_weight = float(cost_spec.weight)
        total_weight = (float(sum(sp.weight for sp in br.goal.values()))
                        + price_weight)
        H = br.resolve_horizon(horizon)
        return price_attributed_value(
            price_savings, d_overall_cur=d_overall_cur,
            d_overall_cand=d_overall_cand, d_price_cur=d_price_cur,
            d_price_cand=d_price_cand, price_weight=price_weight,
            total_weight=total_weight, volume=br.volume, horizon=H,
            rho_optimized=self.price_channel_suppressed(branch_id))

    def branch_stop_decision(self, branch_id: str, *, delta_d: float,
                             ceil: float, eps: float = 5e-3,
                             econ_policy: Optional[str] = None,
                             n_round: int = 1, n_candidates: int = 600,
                             n_mc: int = 512, horizon: Optional[float] = None,
                             x_ref: Optional[Sequence[float]] = None,
                             price_best: Optional[float] = None,
                             seed: Optional[int] = None):
        """§16 D: двойной стоп §4 ветки с денежной ногой, ЧИТАЮЩЕЙ роль ρ.

        Денежная нога ``economic_value`` — :meth:`branch_economic_value` (роль ρ
        уже учтена: при OPTIMIZED-ρ канал занулён ⇒ ``economic_value=0``).
        Цена раунда — ``N·c_exp`` (``n_round·br.cost_exp``, §4-BATCH). Возвращает
        :class:`economic_stop.StopDecision`: при занулённом канале денежная нога
        НЕ фантомит — ``econ_red_flag`` поднимается честно (а под ``ECON_BINDING``
        причина — ``not_economical``), вместо мнимой выгоды за σ_ρ.
        """
        from ..optimize.economic_stop import evaluate_stop, ECON_BINDING
        if branch_id not in self.branches:
            raise KeyError(f"Нет ветки '{branch_id}'.")
        br = self.branches[branch_id]
        ev = self.branch_economic_value(
            branch_id, n_candidates=n_candidates, n_mc=n_mc, horizon=horizon,
            x_ref=x_ref, price_best=price_best, seed=seed)
        round_cost = float(br.cost_exp) * int(n_round)
        return evaluate_stop(
            delta_d=float(delta_d), d_best=float(br.d_best), ceil=float(ceil),
            economic_value=float(ev), cost_exp=round_cost, eps=float(eps),
            econ_policy=(ECON_BINDING if econ_policy is None else econ_policy))

    # ------------------------------------------------------------------
    # §17.2 (Ш1) РУЧНОЙ ОРАКУЛ: измерение расщеплено на две явные половины —
    # propose_points (предложить БЕЗ измерения, read-only) и commit_measured
    # (дописать ВНЕСЁННЫЕ Y). run_branch_round — тонкая обёртка над ними для
    # синтетического/автопрогона (оракул меряет сам).
    # ------------------------------------------------------------------
    def propose_points(self, branch_id: str, n_points: int = 2,
                       explore_frac: Optional[float] = None,
                       n_candidates: int = 600,
                       seed: Optional[int] = None, *,
                       acquisition: str = "auto") -> np.ndarray:
        """§17.2 + iter109: ПРЕДЛОЖИТЬ точки ветки БЕЗ измерения (read-only).

        ``acquisition``:
          * ``"auto"`` *(дефолт)* — ``"qmc_ei"`` (Constrained qMC-EI + Kriging
            Believer) когда ``explore_frac`` не задан явно (``None``) или
            равен базовому; если вызывающий явно передал ``explore_frac``
            (например, для классического blend-режима или тестов iter100),
            выбирает ``"blend"``;
          * ``"qmc_ei"`` — принудительно Constrained qMC-EI по
            ``Desirability.overall`` с Kriging Believer в ARD-метрике ядра GP,
            учётом ``branch_chance`` и ``feasibility``;
          * ``"blend"`` — линейная смесь ``(1-e)·d̂ + e·σ̄_n`` с ``min_dist=0.02``.
        Последняя точка раунда — M8-argmax exploit (:meth:`optimize_xbest`).
        """
        if branch_id not in self.branches:
            raise KeyError(f"Нет ветки '{branch_id}'.")
        if acquisition not in ("auto", "qmc_ei", "blend"):
            raise ValueError(
                "acquisition должен быть 'auto' | 'qmc_ei' | 'blend', "
                f"дано '{acquisition}'.")
        eff_acq = ("qmc_ei" if (acquisition == "qmc_ei"
                                or (acquisition == "auto" and explore_frac is None))
                   else "blend")
        eff_explore = 0.3 if explore_frac is None else float(explore_frac)
        if not self.surrogates:
            self.fit_surrogates()
        br = self.branches[branch_id]
        n_take = min(int(n_points), br.remaining())
        if n_take <= 0:
            return np.empty((0, self.dim), float)

        # exploit-слот (M8-argmax) — последний из бюджета, если есть место на >1
        n_exploit = 1 if n_take >= 2 else (1 if n_take == 1 else 0)
        n_acq = n_take - n_exploit

        # §15.6 §3: ценовая цель ветки (если задана) — цена = price_состав·ρ̂
        cost_fn, cost_name, cost_spec = self._branch_cost_fn(branch_id)

        s = (self.seed + 1000 + br.spent) if seed is None else int(seed)
        newX_list: List[np.ndarray] = []
        if n_acq > 0:
            cands = self._branch_candidates(branch_id, n_candidates, s)
            feas = self._branch_feasibility(branch_id)
            if eff_acq == "qmc_ei":
                acqX, _ = propose_batch_qmc_ei(
                    self.surrogates, br.goal, cands, n_acq,
                    d_best=float(br.d_best),
                    cost_fn=cost_fn, cost_name=(cost_name or "cost"),
                    cost_spec=cost_spec,
                    chance_constraints=(self._branch_chance.get(branch_id) or None),
                    feasibility=feas,
                    n_mc=128, seed=s + 77,
                )
            else:
                acq, d_pred, sigma = branch_scores(
                    self.surrogates, br.goal, cands, explore_frac=eff_explore,
                    cost_fn=cost_fn, cost_name=(cost_name or "cost"),
                    cost_spec=cost_spec,
                    feasibility=feas)
                acqX = propose_by_score(cands, acq, n_acq, min_dist=0.02)
            newX_list.append(np.atleast_2d(acqX))
        if n_exploit > 0:
            # in-round argmax: адаптивный (1+λ)-ES в z/pseudo (iter109)
            res = self.optimize_xbest(branch_id, n_candidates=400,
                                      refine_iters=80, n_starts=3)
            newX_list.append(res.x[:self.dim].reshape(1, -1))
        return np.vstack(newX_list)

    def commit_measured(self, branch_id: str, X: Any, Y: Any, *,
                        covariates: Optional[Sequence[Any]] = None,
                        missing_reasons: Optional[Sequence[Any]] = None,
                        notes: Optional[Sequence[Optional[str]]] = None,
                        material_lots: Optional[Mapping[str, str]] = None
                        ) -> Dict[str, Any]:
        """§17.2: ЗАФИКСИРОВАТЬ измеренные отклики ``Y`` предложенных точек.

        Вторая половина ручного цикла: ``X`` — кандидаты из :meth:`propose_points`
        (координаты текущей схемы, ``n×dim``), ``Y`` — измеренные отклики
        (``n×P`` в порядке ``property_names``; вносит пользователь или синт.оракул
        через «Заполнить тестовыми»). Точки дописываются в ОБЩУЮ базу с
        origin-тегом ``branch:{id}`` (И-1, без копий), суррогаты переобучаются,
        ``d_best``/``x_best`` пересчитываются по ИЗМЕРЕННЫМ Y (не по суррогату).
        Контракт возврата — как у :meth:`run_branch_round`.

        ``covariates`` (P3.1) — необязательная per-point телеметрия прогона
        (контракт как у :meth:`commit_seed`).

        iter98: ``NaN`` в ``Y`` = измерение не проводилось; каждой такой ячейке
        нужна причина в ``missing_reasons`` (контракт как у :meth:`commit_seed`).
        Точка с непроверенной целью не может стать ``x_best``
        (:func:`measured_desirability`), но её измеренные отклики учат модель.
        """
        if branch_id not in self.branches:
            raise KeyError(f"Нет ветки '{branch_id}'.")
        newX = np.atleast_2d(np.asarray(X, float))
        Ynew = np.atleast_2d(np.asarray(Y, float))
        P = len(self.property_names)
        if newX.shape[1] != self.dim:
            raise ValueError(
                f"X: ожидалось {self.dim} координат на точку, дано {newX.shape[1]}.")
        if Ynew.shape[0] != newX.shape[0]:
            raise ValueError(
                f"Y: строк {Ynew.shape[0]} ≠ числу точек {newX.shape[0]}.")
        if Ynew.shape[1] != P:
            raise ValueError(
                f"Y: ожидалось {P} свойств на строку ({list(self.property_names)}), "
                f"дано {Ynew.shape[1]}.")
        br = self.branches[branch_id]
        if newX.shape[0] == 0:
            br.refresh_status()
            return {"branch": branch_id, "added": 0, "status": br.status,
                    "d_best": br.d_best, "x_best": br.x_best,
                    "n_base": int(0 if self.X is None else len(self.X))}

        cov_rows = self._covariate_rows(covariates, len(newX))
        reason_rows = self._missing_reason_rows(Ynew, missing_reasons)
        note_rows = self._note_rows(notes, len(newX))
        # blocking добора: commit-раунд — НОВАЯ партия → ОДИН новый блок
        blk = self._next_block()
        start_idx = len(self.points)
        for i in range(len(newX)):
            self.points.append(
                self._make_point(newX[i], Ynew[i], f"branch:{branch_id}",
                                 block=blk, covariates=cov_rows[i],
                                 missing_reasons=reason_rows[i],
                                 note=note_rows[i],
                                 material_lots=material_lots))
        br.spent += len(newX)

        # измеренный d_best (§3): цена за изделие — по ИЗМЕРЕННОЙ ρ (в Ynew),
        # а не по суррогату; argmax/acquisition в propose_points — по ρ̂.
        # iter98: точка с непроверенной целью (NaN) в рекорд не идёт (d=0).
        specs = dict(br.goal)
        meas = {name: Ynew[:, self.prop_index[name]] for name in br.goal}
        if branch_id in self._branch_cost:
            cfg = self._branch_cost[branch_id]
            pc = np.asarray(cfg["price_fn"](newX), float).ravel()
            rho_meas = Ynew[:, self.prop_index[cfg["rho_property"]]]
            meas[cfg["cost_name"]] = pc * rho_meas
            specs[cfg["cost_name"]] = cfg["cost_spec"]
        d_meas = measured_desirability(specs, meas)

        bi = int(np.argmax(d_meas))
        if float(d_meas[bi]) > br.d_best:
            br.d_best = float(d_meas[bi])
            br.x_best = self._to_full(newX[bi]).tolist()
            br.x_best_real = self._coords_cur_to_real_dict(newX[bi])
            br.best_point_index = int(start_idx + bi)
        br.refresh_status()
        br.history.append({
            "round": len(br.history) + 1, "added": int(len(newX)),
            "d_round": float(np.max(d_meas)), "d_best": br.d_best,
            "spent": br.spent, "status": br.status,
            "best_point_index": br.best_point_index,
            "goal_snapshot": br.goal_snapshot(),
        })

        self.fit_surrogates()
        return {"branch": branch_id, "added": int(len(newX)),
                "x_new": newX, "y_new": Ynew, "d_best": br.d_best,
                "x_best": br.x_best, "status": br.status,
                "n_base": int(len(self.X))}

    def run_branch_round(self, branch_id: str, n_points: int = 2,
                         explore_frac: float = 0.3, n_candidates: int = 600
                         ) -> Dict[str, Any]:
        """Раунд активного сбора точек ветки на текущей фазе (§12).

        Тонкая обёртка над :meth:`propose_points` + оракул + :meth:`commit_measured`
        (§17.2): предлагает точки, измеряет их синт.оракулом и фиксирует Y. Бюджет
        (``n_points``) делится: последняя точка — M8-argmax exploit (§15.1.4),
        остальные — acquisition; ``x_best`` — из argmax, а не «лучшей измеренной».
        Ручной поток (реальная лаборатория) вызывает две половины напрямую.
        """
        if branch_id not in self.branches:
            raise KeyError(f"Нет ветки '{branch_id}'.")
        br = self.branches[branch_id]
        newX = self.propose_points(branch_id, n_points=n_points,
                                   explore_frac=explore_frac,
                                   n_candidates=n_candidates)
        if newX.shape[0] == 0:
            br.refresh_status()
            return {"branch": branch_id, "added": 0, "status": br.status,
                    "d_best": br.d_best, "x_best": br.x_best}
        Ynew = self._measure(newX)
        return self.commit_measured(branch_id, newX, Ynew)

    def run_portfolio_round(self, total_slots: int, explore_frac: float = 0.3,
                            n_candidates: int = 600) -> Dict[str, Any]:
        for b in self.branches.values():
            b.refresh_status()
        alloc = allocate_budget(self.branches, total_slots)
        rounds: Dict[str, Any] = {}
        for bid, n in alloc.items():
            rounds[bid] = self.run_branch_round(
                bid, n_points=n, explore_frac=explore_frac,
                n_candidates=n_candidates)
        return {"allocation": alloc, "rounds": rounds,
                "n_base": int(0 if self.X is None else len(self.X))}

    def origin_counts(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for o in self.origin:
            out[o] = out.get(o, 0) + 1
        return out

    # ------------------------------------------------------------------
    # M8-argmax по суррогату над составной областью текущей фазы (§15.1.4)
    # ------------------------------------------------------------------
    def optimize_xbest(self, branch_id: str, *, n_candidates: int = 2000,
                       refine_iters: int = 200, n_starts: int = 5,
                       chance_constraints=None
                       ) -> DesirabilityResult:
        """M8-argmax: мультистарт-максимум desirability ветки по ОБЩИМ суррогатам
        над составной областью ТЕКУЩЕЙ фазы (mixture-region × process-куб
        [0,1]^d). Возвращает :class:`DesirabilityResult` с рецептом ``x`` длиной
        ``q+d`` (current). Свобода фазы целиком в схеме: запертые mixture
        компоненты сидят в своих ``[v,v]``-bounds региона, отсутствующие process
        просто вне области (достроятся baseline'ом при измерении).

        chance_constraints (iter39, блокер 2 DECODE_LAYER_PROPOSAL):
        ``property -> optimize.desirability.ChanceConstraint`` — вероятностные
        ограничения ``Pr(y∈[lo,hi]) ≥ 1−α`` (постановка для ΔE по
        колор-группам). σ-канал строится автоматически из ОБЩИХ суррогатов:
        ``surrogate.predict(X).std`` — ПОЛНАЯ предиктивная σ (у MoE включает
        межэкспертное рассогласование — неопределённость гейта). Свойство
        ограничения может не входить в goal ветки — mean-предиктор
        достраивается из того же суррогата.

        iter43 (§43.1): при ``chance_constraints=None`` подставляются
        СОХРАНЁННЫЕ ограничения ветки (:meth:`set_branch_chance`) — иначе
        заданное из UI ограничение молча не участвовало бы в argmax (A0.6).
        ЯВНЫЙ аргумент имеет приоритет (в т.ч. пустой ``{}`` — «считать без
        ограничений на этот вызов»)."""
        if branch_id not in self.branches:
            raise KeyError(f"Нет ветки '{branch_id}'.")
        if not self.surrogates:
            self.fit_surrogates()
        if chance_constraints is None:
            chance_constraints = self._branch_chance.get(branch_id) or None
        br = self.branches[branch_id]
        br_schema = self.branch_region_schema(branch_id)
        region = self._mixture_region(br_schema)
        has_mix_subregion = bool(
            br.region_bounds
            and any(v in set(self.current_schema.mixture_names)
                    for v in br.region_bounds)
        )

        predictors = {name: (lambda X, gp=self.surrogates[name]: gp.predict(X).mean)
                      for name in br.goal}
        kw: Dict[str, Any] = dict(
            n_candidates=int(n_candidates), refine_iters=int(refine_iters),
            n_starts=int(n_starts), seed=self.seed + 5000 + br.spent)
        # iter39: σ до оптимизатора — chance-constraints поверх desirability
        if chance_constraints:
            for name in chance_constraints:
                if name not in self.surrogates:
                    raise KeyError(
                        f"Нет суррогата для chance-constraint '{name}' "
                        f"(есть: {sorted(self.surrogates)}).")
                if name not in predictors:
                    predictors[name] = (
                        lambda X, gp=self.surrogates[name]: gp.predict(X).mean)
            kw["chance_constraints"] = dict(chance_constraints)
            kw["sigma_predictors"] = {
                name: (lambda X, gp=self.surrogates[name]: gp.predict(X).std)
                for name in chance_constraints}
        # iter38 (B1): активная phr-спека → argmax уважает phr-геометрию
        # (cap-потолки/трапеции, share, ratio) по построению — и в глобальном
        # пуле, и в refine. При mixture-субобласти ветки (iter110) — идём по
        # суженному region, чтобы не нарушать per-branch границы.
        if self.phr_spec is not None and not has_mix_subregion:
            names = list(self.current_schema.mixture_names)
            if list(self.phr_spec.component_names) == names:
                kw["phr_spec"] = self.phr_spec
            else:
                warnings.warn(
                    "phr_spec не совпадает с mixture-компонентами текущей "
                    f"фазы ({list(self.phr_spec.component_names)} != {names})"
                    " — optimize_xbest использует стандартный путь (бокс).",
                    UserWarning, stacklevel=2)
        if self.d > 0:
            plo_c, phi_c = self._branch_process_code_bounds(branch_id)
            kw.update(process_lower=plo_c, process_upper=phi_c)
            # P2.1: argmax ищет ТОЛЬКО среди достижимых режимов.
            lv = self._levels_code_current()
            if lv:
                if br.region_bounds:
                    lv = {
                        j: [v for v in vals if plo_c[j] - 1e-9 <= v <= phi_c[j] + 1e-9]
                        for j, vals in lv.items()
                    }
                    lv = {j: vals for j, vals in lv.items() if vals}
                if lv:
                    kw["process_levels"] = lv
            # P3.3: argmax ищет ТОЛЬКО среди реализуемых пар связанных осей.
            if self._links_current():
                kw["process_project"] = self._snap_links_code
        # §15.6 §3: argmax по desirability+цена (цена = price_состав·ρ̂ из суррогата)
        cost_fn, cost_name, cost_spec = self._branch_cost_fn(branch_id)
        if cost_fn is not None:
            kw.update(cost_fn=cost_fn, cost_name=cost_name, cost_spec=cost_spec)
        return optimize_desirability(region, predictors, dict(br.goal), **kw)


    # ------------------------------------------------------------------
    # Диагностика дизайна (§15.1.3 / §15.2 P4 / §15.2.5)
    # ------------------------------------------------------------------
    def _design_matrix(self, points: Sequence[DataPoint]):
        terms = build_model_terms(self.current_schema)
        if not points:
            return np.empty((0, terms.p)), terms
        X = composite_matrix(self.current_schema, points)
        return model_matrix(self.current_schema, X, terms=terms), terms

    def start_info_matrix_rank(self) -> int:
        """Ранг инфо-матрицы ``EᵀE`` ФИКСИРОВАННЫХ (мигрированных из прежних
        версий) точек на модели текущей схемы (§15.1.3 / §15.2 P4)."""
        fixed = [p for p in self._migrated_points()
                 if p.origin_tag.get("schema_version",
                                     p.schema_version) < self.current_schema_version
                 or p.fixed_in_augment]
        E, _ = self._design_matrix(fixed)
        if E.shape[0] == 0:
            return 0
        return int(np.linalg.matrix_rank(E.T @ E))

    def design_i_value(self, *, ridge: float = 1e-8) -> float:
        """I-критерий ``tr[(XᵀX)⁻¹ W]`` ТЕКУЩЕГО объединённого дизайна на модели
        и моментах текущей схемы (§15.1.5 / §15.2.5). Меньше — точнее прогноз."""
        mig = self._migrated_points()
        X, terms = self._design_matrix(mig)
        if X.shape[0] == 0:
            return float("inf")
        W = build_moments(self.current_schema, terms=terms, method="analytic")
        XtX = X.T @ X + np.eye(X.shape[1]) * ridge
        try:
            inv = np.linalg.inv(XtX)
        except np.linalg.LinAlgError:
            return float("inf")
        return float(np.trace(inv @ W))
