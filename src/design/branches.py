"""
design/branches.py — iteration-9 (3c): project BRANCHES (REBUILD_SPEC §5/§12).

Canon: there is ONE project-wide physics model (the per-property MoE surrogates).
A *branch* is NOT a model — it is a lightweight container of intent:

    goal       : per-property desirability specs (what "good" means here);
    budget     : how many measurement slots this branch may spend;
    history    : what it has done; status; current best recipe x*.

All branches read the SAME shared surrogates and append their measured points to
the SAME common base (each point carries an `origin` tag, no copies).

Branch acquisition (refinement+search in one score):
    acq(x) = (1-explore)·d_overall(ŷ(x))  +  explore·σ̄_n(x)
where d_overall is the branch desirability of the predicted property means and
σ̄_n is the mean predictive std across the goal properties (normalised to [0,1]).
A new point is then MEASURED ON ALL P PROPERTIES and folded into the base.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..optimize.desirability import DesirabilitySpec, Desirability


# ----------------------------------------------------------------------
# §5/§12 РОЛИ ОТКЛИКОВ — атрибут пары (ветка × отклик), НЕ глобальное свойство
# отклика. Один и тот же отклик в разных ветках может носить разные роли
# (побочный выход: в ветке-A минимизируем как ЦЕЛЬ, в ветке-B учитываем в ЦЕНЕ).
# XOR честности (§5) держится ВНУТРИ ветки и разрешается ПРИОРИТЕТОМ (M2):
#     OPTIMIZED  >  PRICE_INPUT  >  REFERENCE
# — поэтому роль всегда однозначна. Сосуществование «ρ=цель И ρ питает цену»
# РАЗРЕШЕНО: роль ρ становится OPTIMIZED, а двойной счёт убирает атрибуция (Гр-1),
# зануляя σ_ρ-разведочный ценовой канал (см. economic_stop, шаг B). Tag сам по
# себе НЕ спасает — спасает атрибуция, читающая роль.
ROLE_OPTIMIZED = "optimized"      # отклик — ЦЕЛЬ качества (нога d_i в goal ветки)
ROLE_PRICE_INPUT = "price_input"  # отклик питает цену изделия (ρ ценовой ноги)
ROLE_REFERENCE = "reference"      # меряется оракулом, но ни цель, ни цена (справка)
# Порядок = приоритет разрешения XOR (раньше → выше).
ROLE_PRIORITY = (ROLE_OPTIMIZED, ROLE_PRICE_INPUT, ROLE_REFERENCE)
ALL_ROLES = frozenset(ROLE_PRIORITY)


# ----------------------------------------------------------------------
@dataclass
class Branch:
    """A goal-driven exploration branch (holds NO surrogate of its own)."""
    id: str
    name: str
    goal: Dict[str, DesirabilitySpec]      # property -> desirability spec
    budget: int = 10                       # total measurement slots
    spent: int = 0                         # slots already consumed
    satisfy_at: float = 0.9                # d_overall threshold -> "satisfied"
    status: str = "active"                 # active | satisfied | exhausted
    x_best: Optional[List[float]] = None   # best recipe found so far
    d_best: float = 0.0                    # best measured branch desirability
    history: List[dict] = field(default_factory=list)
    # -- §15.6 §2: экономические атрибуты ветки (для двойного стопа §4) -
    # Ветка — живой объект; экономика эволюционирует вместе с ней (§2.1):
    #   volume   V      — объём потребления (изд/период), масштаб экономии;
    #   cost_exp c_exp  — стоимость одного эксперимента (₽/опыт), порог выгоды;
    #   horizon  H      — горизонт окупаемости (период), DEFAULT ветки; на раунд
    #                     может быть override (см. resolve_horizon, §2.1).
    # Дефолты нейтральны (V=0 ⇒ экономическая ценность=0): пока экономика не
    # задана, двойной стоп ведёт себя как чисто технический — обратная
    # совместимость со старыми ветками (рождение ветки, §2.1).
    volume: float = 0.0
    cost_exp: float = 0.0
    horizon: float = 0.0
    # -- iter31: функциональные группы сэмплирования — часть НАМЕРЕНИЯ ветки.
    # Эмпирическое знание из скрининга («эти компоненты — одна ниша для цели
    # ветки»): пулы кандидатов ветки стратифицируются по сумме группы.
    # None → наследовать проектные группы раннера; [] → явно без стратификации.
    sampling_groups: Optional[List[List[str]]] = None
    # -- iter110: карточка продукта и многопродуктовая защита данных --------
    # description / tags — описание продукта/ТЗ и теги классификации.
    # region_bounds — опциональная субобласть ветки в ФИЗИЧЕСКИХ единицах
    # {var_name: (lo, hi)} (mixture доли и/или process физика); None ⇒ ветка
    # работает по общей области проекта. Позволяет вести 5–10+ продуктов в
    # одном проекте без разрушительного глобального move_region.
    # x_best_real — лучший измеренный рецепт в ФИЗИЧЕСКИХ единицах {var: val}
    # (не дрейфует при move_region / смене границ схемы).
    # best_point_index — индекс лучшей измеренной точки в runner.points.
    description: str = ""
    tags: List[str] = field(default_factory=list)
    region_bounds: Optional[Dict[str, Tuple[float, float]]] = None
    x_best_real: Optional[Dict[str, float]] = None
    best_point_index: Optional[int] = None

    def goal_snapshot(self) -> Dict[str, object]:
        """iter110: сериализуемый снимок целей, порога и субобласти ветки."""
        snap: Dict[str, object] = {
            "goal": {k: asdict(v) for k, v in self.goal.items()},
            "satisfy_at": float(self.satisfy_at),
        }
        if self.region_bounds is not None:
            snap["region_bounds"] = {
                str(k): [float(v[0]), float(v[1])]
                for k, v in self.region_bounds.items()
            }
        return snap



    # -- bookkeeping ---------------------------------------------------
    def remaining(self) -> int:
        return max(0, int(self.budget) - int(self.spent))
    def resolve_horizon(self, override: Optional[float] = None) -> float:
        """Горизонт H для раунда (§2.1): override на раунд ИЛИ default ветки.

        ``override`` — разовый горизонт под дорогой эксперимент конкретного
        клиента (не меняет default ветки). ``None`` ⇒ берётся ``self.horizon``.
        """
        return float(self.horizon if override is None else override)



    def refresh_status(self) -> str:
        if self.d_best >= self.satisfy_at:
            self.status = "satisfied"
        elif self.remaining() <= 0:
            self.status = "exhausted"
        else:
            self.status = "active"
        return self.status

    def is_stagnating(self, patience: int = 2, min_delta: float = 1e-3) -> bool:
        """Детектор стагнации ветки (FinalCheckList Блок 7, §12).

        Ветка считается «застрявшей», если её лучшая измеренная desirability
        ``d_best`` не выросла более чем на ``min_delta`` за последние
        ``patience`` раундов (по записям ``history``). Достигшая цели
        (``satisfied``) ветка стагнацией НЕ считается — она просто готова.
        Требуется минимум ``patience + 1`` раундов истории.
        """
        if self.status == "satisfied":
            return False
        hist = [h for h in self.history if "d_best" in h]
        if len(hist) < int(patience) + 1:
            return False
        window = hist[-(int(patience) + 1):]
        improvement = float(window[-1]["d_best"]) - float(window[0]["d_best"])
        return improvement < float(min_delta)


    # -- (de)serialisation --------------------------------------------
    def to_state(self) -> dict:
        out = {
            "id": self.id, "name": self.name,
            "goal": {k: asdict(v) for k, v in self.goal.items()},
            "budget": int(self.budget), "spent": int(self.spent),
            "satisfy_at": float(self.satisfy_at), "status": self.status,
            "x_best": list(self.x_best) if self.x_best is not None else None,
            "d_best": float(self.d_best), "history": list(self.history),
            "volume": float(self.volume), "cost_exp": float(self.cost_exp),
            "horizon": float(self.horizon),       # §15.6 §2: экономика ветки
            # iter31: None (наследовать) сериализуется как None
            "sampling_groups": ([list(g) for g in self.sampling_groups]
                                if self.sampling_groups is not None else None),
        }
        # iter110: строго аддитивные поля — пишутся только при наличии либо
        # всегда нейтрально, сохраняя 100% обратную совместимость старых сейвов.
        if self.description:
            out["description"] = str(self.description)
        if self.tags:
            out["tags"] = [str(t) for t in self.tags]
        if self.region_bounds is not None:
            out["region_bounds"] = {
                str(k): [float(v[0]), float(v[1])]
                for k, v in self.region_bounds.items()
            }
        if self.x_best_real is not None:
            out["x_best_real"] = {str(k): float(v)
                                  for k, v in self.x_best_real.items()}
        if self.best_point_index is not None:
            out["best_point_index"] = int(self.best_point_index)
        return out

    @classmethod
    def from_state(cls, d: Mapping) -> "Branch":
        goal = {k: DesirabilitySpec(**dict(v)) for k, v in d.get("goal", {}).items()}
        xb = d.get("x_best")
        rb_raw = d.get("region_bounds")
        rb = ({str(k): (float(v[0]), float(v[1])) for k, v in rb_raw.items()}
              if isinstance(rb_raw, Mapping) else None)
        xbr_raw = d.get("x_best_real")
        xbr = ({str(k): float(v) for k, v in xbr_raw.items()}
               if isinstance(xbr_raw, Mapping) else None)
        bpi_raw = d.get("best_point_index")
        bpi = int(bpi_raw) if bpi_raw is not None else None
        return cls(
            id=d["id"], name=d.get("name", d["id"]), goal=goal,
            budget=int(d.get("budget", 10)), spent=int(d.get("spent", 0)),
            satisfy_at=float(d.get("satisfy_at", 0.9)),
            status=d.get("status", "active"),
            x_best=list(xb) if xb is not None else None,
            d_best=float(d.get("d_best", 0.0)),
            history=list(d.get("history", [])),
            volume=float(d.get("volume", 0.0)),
            cost_exp=float(d.get("cost_exp", 0.0)),
            horizon=float(d.get("horizon", 0.0)),
            sampling_groups=(
                [list(g) for g in d["sampling_groups"]]
                if d.get("sampling_groups") is not None else None),
            description=str(d.get("description", "") or ""),
            tags=[str(t) for t in (d.get("tags") or [])],
            region_bounds=rb,
            x_best_real=xbr,
            best_point_index=bpi,
        )


# ----------------------------------------------------------------------
def gate_feasibility(surrogate: "object", threshold: float,
                     direction: str = "ge"):
    """``P(измеримо | x)`` из суррогата гейт-отклика (iter100).

    Гейт — отклик «образец получен» (SurfaceQuality, ``surface``): измерим
    всегда, а зависимые отклики снимаются лишь при ``gate ≥ threshold``
    (``direction="ge"``) или ``≤`` (``"le"``). Вероятность берётся из
    нормального постериора суррогата: ``Φ((μ−thr)/σ)``. Возвращает
    callable ``X → p ∈ [0,1]`` для :func:`branch_scores`.
    """
    from scipy.special import ndtr

    sign = 1.0 if direction in ("ge", ">=") else -1.0
    if direction not in ("ge", ">=", "le", "<="):
        raise ValueError(f"Unknown direction '{direction}' (use 'ge' | 'le').")
    thr = float(threshold)

    def _p(X) -> np.ndarray:
        pred = surrogate.predict(np.atleast_2d(np.asarray(X, float)))
        mu = np.asarray(pred.mean, float).ravel()
        sd = np.maximum(np.asarray(pred.std, float).ravel(), 1e-12)
        return np.asarray(ndtr(sign * (mu - thr) / sd), float)

    return _p


def edge_region(surrogate: "object", threshold: float,
                candidates: np.ndarray, names: Sequence[str], *,
                width: float, margin: float = 0.0, min_points: int = 8
                ) -> Dict[str, "tuple"]:
    """Окрестность КРОМКИ измеримости как бокс по координатам (iter101).

    Каскад «скрининг → уточнение окрестности дыры»: после скрининга суррогат
    гейта знает карту дыры (iter99: accuracy ~1.0), и вторую стадию имеет
    смысл вести не по всей области, а в полосе вдоль кромки —
    ``|μ_gate(x) − threshold| ≤ width`` по ПРЕДСКАЗАННОМУ СРЕДНЕМУ гейта.
    Полоса задаётся в ЕДИНИЦАХ ГЕЙТА («surface 4 ± 0.75») — это язык
    технолога и физики, а не модели. Полоса по вероятности
    ``P(измеримо|x)`` здесь непригодна: у GP без шума σ→0 возле данных, и
    ``Φ((μ−thr)/σ)`` — почти ступенька, «полоса» схлопывается в несколько
    кандидатов и зависит от того, как обучился суррогат, а не от кромки.

    Функция берёт кандидатов из полосы и возвращает их покоординатный
    bounding-box (с запасом ``margin``, обрезанным к [0,1]) в формате дельт
    ``move_region``: ``{имя: (lo, hi)}``.

    Почему бокс, а не выпуклая оболочка: область раннера — это bounds
    (§15.0.3), ничем другим сужение не выражается. Бокс точек симплекса
    симплекс-замкнут по построению: для каждой вершины бокса найдётся точка
    ``x*`` полосы с ``x*_v = U_v``, и у неё ``Σ_{w≠v} x*_w = 1 − U_v ≥
    Σ_{w≠v} L_w`` ⇒ ``U_v ≤ 1 − Σ_{w≠v} L_w``; ``ΣL ≤ 1 ≤ ΣU`` — из любой
    точки полосы. Запас ``margin`` расширяет бокс, а расширение инварианта не
    ломает (кроме обрезки [0,1], которая тоже безопасна).

    В полосе меньше ``min_points`` кандидатов ⇒ ``ValueError``: сужать
    область по 2–3 точкам — значит выдумывать геометрию за данные. Функция
    чистая, раннера не знает; соответствие координат именам — дело
    вызывающего (``names`` в порядке столбцов ``candidates``).
    """
    X = np.atleast_2d(np.asarray(candidates, float))
    names = [str(n) for n in names]
    if X.shape[1] != len(names):
        raise ValueError(f"names ({len(names)}) не совпадают со столбцами "
                         f"candidates ({X.shape[1]}).")
    w = float(width)
    if not (w > 0.0):
        raise ValueError(f"width (полуширина полосы в единицах гейта) должна "
                         f"быть > 0, дано {width}.")
    mu = np.asarray(surrogate.predict(X).mean, float).ravel()
    band = np.abs(mu - float(threshold)) <= w
    n_band = int(band.sum())
    if n_band < int(min_points):
        raise ValueError(
            f"В полосе |μ_gate − {threshold:g}| ≤ {w:g} лишь {n_band} кандидатов "
            f"из {len(X)} (нужно ≥ {min_points}): кромка либо не выучена "
            f"суррогатом гейта, либо её в области нет — расширьте width.")
    m = float(margin)
    lo = np.clip(X[band].min(axis=0) - m, 0.0, 1.0)
    hi = np.clip(X[band].max(axis=0) + m, 0.0, 1.0)
    return {nm: (float(lo[j]), float(hi[j])) for j, nm in enumerate(names)}


def branch_scores(surrogates: Mapping[str, "object"],
                  goal: Mapping[str, DesirabilitySpec],
                  candidates: np.ndarray,
                  explore_frac: float = 0.3, *,
                  cost_fn=None, cost_name: str = "cost",
                  cost_spec: Optional[DesirabilitySpec] = None,
                  feasibility=None):
    """Branch acquisition over a feasible candidate set (higher = better).

    Если задан ``cost_fn`` (§15.6 §3): цена за изделие складывается в exploit-часть
    как дополнительная ``min``-цель ``cost_name`` (требует ``cost_spec`` —
    фиксированный диапазон цены). ``cost_fn`` собирает цену из суррогата ρ
    (``make_item_cost_fn``), поэтому explore-часть (σ̄) считается по goal-свойствам
    как и раньше — обратная совместимость без cost.

    ``feasibility`` (iter100, «чёрная дыра»): callable ``X → P(измеримо|x)``
    (см. :func:`gate_feasibility`). Explore-член умножается на эту
    вероятность: σ отклика, который в неизмеримой зоне не снимается вовсе,
    максимальна именно там (суррогат экстраполирует), и без множителя
    нормированная σ̄ тянет ВСЕ explore-слоты в дыру, где измерять нечего.
    Exploit-часть не трогается (гейт в цели ветки — канон §16.2.1).
    ``None`` — прежнее поведение бит-в-бит.

    Returns ``(acq, d_pred, sigma)``:
      * acq    : blended exploit/explore score per candidate;
      * d_pred : branch desirability of the predicted property means (+цена);
      * sigma  : mean predictive std across the goal properties.
    """
    candidates = np.atleast_2d(np.asarray(candidates, float))
    missing = set(goal) - set(surrogates)
    if missing:
        raise KeyError(f"No surrogate for goal properties: {sorted(missing)}")

    means: Dict[str, np.ndarray] = {}
    sigma = np.zeros(candidates.shape[0], float)
    for name in goal:
        pred = surrogates[name].predict(candidates)
        means[name] = np.asarray(pred.mean, float).ravel()
        sigma += np.asarray(pred.std, float).ravel()
    sigma /= max(len(goal), 1)

    specs = dict(goal)
    if cost_fn is not None:
        if cost_spec is None:
            raise ValueError("cost_fn требует явный cost_spec (фиксированный "
                             "диапазон цены).")
        means[cost_name] = np.asarray(cost_fn(candidates), float).ravel()
        specs[cost_name] = cost_spec

    d_pred = Desirability(specs).overall(means)
    smax = float(sigma.max()) if sigma.size else 0.0
    sigma_n = sigma / smax if smax > 0 else np.zeros_like(sigma)
    if feasibility is not None:
        p_feas = np.clip(np.asarray(feasibility(candidates), float).ravel(),
                         0.0, 1.0)
        if p_feas.shape != sigma_n.shape:
            raise ValueError("feasibility должна вернуть по одной вероятности "
                             f"на кандидата: {p_feas.shape} != {sigma_n.shape}.")
        sigma_n = sigma_n * p_feas
    explore_frac = float(np.clip(explore_frac, 0.0, 1.0))
    acq = (1.0 - explore_frac) * d_pred + explore_frac * sigma_n
    return acq, d_pred, sigma



def allocate_budget(branches: Mapping[str, Branch],
                    total_slots: int) -> Dict[str, int]:
    """Арбитр бюджета между ветками (3d, REBUILD_SPEC §9/§12, портфель).

    Делит ``total_slots`` между АКТИВНЫМИ ветками (status ``active`` и есть
    остаток бюджета). «Перспективность» ветки = насколько она ещё не дошла до
    своей цели ``max(satisfy_at − d_best, 0)``: дальше от цели → больше слотов.
    Если все ветки одинаково близки к цели (нулевые веса) — делим поровну.
    Раздача по слотам (метод Вебстера/Сент-Лагю), кэп = остаток бюджета ветки;
    лишние слоты, которые некому отдать (все ветки исчерпаны), не назначаются.
    """
    elig = {bid: b for bid, b in branches.items()
            if b.status == "active" and b.remaining() > 0}
    total_slots = int(total_slots)
    if not elig or total_slots <= 0:
        return {}
    weights = {bid: max(float(b.satisfy_at) - float(b.d_best), 0.0)
               for bid, b in elig.items()}
    if sum(weights.values()) <= 0:
        weights = {bid: 1.0 for bid in elig}

    alloc = {bid: 0 for bid in elig}
    left = total_slots
    while left > 0:
        open_b = {bid: weights[bid] for bid in elig
                  if alloc[bid] < elig[bid].remaining()}
        if not open_b:
            break
        # дать слот ветке с наибольшим приоритетом w/(alloc+1) (Webster)
        bid = max(open_b, key=lambda k: open_b[k] / (alloc[k] + 1))
        alloc[bid] += 1
        left -= 1
    return {bid: n for bid, n in alloc.items() if n > 0}


def _kernel_corr_to_point(surrogates: Mapping[str, "object"],
                          goal_names: Sequence[str],
                          candidates: np.ndarray,
                          x_pick: np.ndarray) -> np.ndarray:
    """Средняя корреляция ядра (0..1) кандидатов с выбранной точкой ``x_pick``."""
    n = candidates.shape[0]
    if n == 0:
        return np.zeros(0, float)
    xp = np.atleast_2d(np.asarray(x_pick, float))
    corr_sum = np.zeros(n, float)
    count = 0
    for nm in goal_names:
        sur = surrogates.get(nm)
        gp = getattr(sur, "gp_", None)
        if gp is None or not hasattr(gp, "kernel_"):
            continue
        tf = getattr(sur, "_transform_X_for_kernel", None)
        Xc_k = tf(candidates) if callable(tf) else candidates
        Xp_k = tf(xp) if callable(tf) else xp
        sig_k = getattr(gp.kernel_, "k1", gp.kernel_)
        k_cx = np.asarray(sig_k(Xc_k, Xp_k), float).ravel()
        k_xx = float(np.asarray(sig_k(Xp_k, Xp_k), float).ravel()[0])
        if k_xx > 1e-12:
            corr_sum += np.clip(k_cx / k_xx, 0.0, 1.0)
            count += 1
    if count > 0:
        return corr_sum / count
    lo = candidates.min(axis=0)
    sp = candidates.max(axis=0) - lo
    sp = np.where(sp > 1e-12, sp, 1.0)
    diff = (candidates - xp) / sp
    d2 = np.sum(diff * diff, axis=1) / max(candidates.shape[1], 1)
    return np.exp(-2.0 * d2)


def propose_batch_qmc_ei(
    surrogates: Mapping[str, "object"],
    goal: Mapping[str, DesirabilitySpec],
    candidates: np.ndarray,
    n_points: int,
    d_best: float = 0.0, *,
    cost_fn=None, cost_name: str = "cost",
    cost_spec: Optional[DesirabilitySpec] = None,
    chance_constraints: Optional[Mapping[str, "object"]] = None,
    feasibility=None,
    n_mc: int = 128,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """iter109: Batch Constrained qMC-EI с Kriging Believer в метрике ядра GP.

    Настоящий Монте-Карло EI по ``Desirability.overall`` с учётом
    ``chance_constraints`` и ``feasibility``; батч строится через гашение
    дисперсии ``σ ← σ · sqrt(1 − ρ_k²)`` в ARD-метрике ядра GP.
    """
    candidates = np.atleast_2d(np.asarray(candidates, float))
    n = candidates.shape[0]
    n_take = min(int(n_points), n)
    if n_take <= 0:
        return np.empty((0, candidates.shape[1]), float), np.empty(0, float)

    order = list(goal)
    missing = set(order) - set(surrogates)
    if missing:
        raise KeyError(f"No surrogate for goal properties: {sorted(missing)}")

    P = len(order)
    mu = np.empty((P, n), float)
    sd = np.empty((P, n), float)
    for pi, name in enumerate(order):
        pred = surrogates[name].predict(candidates)
        mu[pi] = np.asarray(pred.mean, float).ravel()
        sd[pi] = np.clip(np.asarray(pred.std, float).ravel(), 0.0, None)

    specs = dict(goal)
    cost_vals = None
    if cost_fn is not None:
        if cost_spec is None:
            raise ValueError("cost_fn требует явный cost_spec.")
        cost_vals = np.asarray(cost_fn(candidates), float).ravel()
        specs[cost_name] = cost_spec
    desir = Desirability(specs)

    p_mult = np.ones(n, float)
    if feasibility is not None:
        p_feas = np.clip(np.asarray(feasibility(candidates), float).ravel(), 0.0, 1.0)
        if p_feas.shape != (n,):
            raise ValueError("feasibility должна вернуть по одной вероятности "
                             f"на кандидата: {p_feas.shape} != ({n},).")
        p_mult = p_mult * p_feas
    if chance_constraints:
        for prop, con in chance_constraints.items():
            if prop not in surrogates:
                raise KeyError(f"Нет суррогата для chance-constraint '{prop}'.")
            pr = surrogates[prop].predict(candidates)
            p_c = con.dfactor(np.asarray(pr.mean, float).ravel(),
                              np.asarray(pr.std, float).ravel())
            p_mult = p_mult * np.clip(np.asarray(p_c, float).ravel(), 0.0, 1.0)

    rng = np.random.default_rng(seed)
    S = max(int(n_mc), 32)
    Z = rng.standard_normal((S, P, n))

    means_dict = {nm: mu[pi] for pi, nm in enumerate(order)}
    if cost_vals is not None:
        means_dict[cost_name] = cost_vals
    d_mean = np.asarray(desir.overall(means_dict), float).ravel()

    sd_work = sd.copy()
    taken = np.zeros(n, dtype=bool)
    chosen_idx: List[int] = []
    chosen_sc: List[float] = []

    for _ in range(n_take):
        props_mc: Dict[str, np.ndarray] = {}
        for pi, name in enumerate(order):
            y_mc = mu[pi][None, :] + sd_work[pi][None, :] * Z[:, pi, :]
            props_mc[name] = y_mc.reshape(-1)
        if cost_vals is not None:
            props_mc[cost_name] = np.broadcast_to(cost_vals[None, :], (S, n)).reshape(-1)
        d_mc = np.asarray(desir.overall(props_mc), float).reshape(S, n)
        ei = np.clip(d_mc - float(d_best), 0.0, None).mean(axis=0) * p_mult

        if float(np.max(np.where(taken, -np.inf, ei))) > 1e-12:
            score = ei
        else:
            s_bar = sd_work.mean(axis=0)
            smax = float(s_bar.max()) if s_bar.size else 0.0
            s_n = s_bar / smax if smax > 0 else np.zeros_like(s_bar)
            score = (0.75 * d_mean + 0.25 * s_n) * p_mult
        score = np.where(taken, -np.inf, score)
        j = int(np.argmax(score))
        chosen_idx.append(j)
        chosen_sc.append(float(score[j]))
        taken[j] = True

        if len(chosen_idx) < n_take:
            rho_k = _kernel_corr_to_point(surrogates, order, candidates, candidates[j])
            shrink = np.sqrt(np.clip(1.0 - rho_k ** 2, 0.0, 1.0))
            sd_work = sd_work * shrink[None, :]

    return candidates[chosen_idx], np.asarray(chosen_sc, float)


def propose_by_score(candidates: np.ndarray, scores: np.ndarray,
                     n_points: int, min_dist: float = 0.03) -> np.ndarray:
    """Pick up to ``n_points`` diverse candidates by descending score."""
    candidates = np.atleast_2d(np.asarray(candidates, float))
    scores = np.asarray(scores, float).ravel()
    order = np.argsort(-scores)
    chosen: List[int] = []
    for idx in order:
        if len(chosen) >= n_points:
            break
        if all(np.sqrt(((candidates[idx] - candidates[c]) ** 2).sum()) > min_dist
               for c in chosen):
            chosen.append(int(idx))
    if not chosen:
        chosen = [int(order[0])]
    return candidates[chosen]
