"""
core/schema_evolution.py — §13.7 эволюция схемы + миграция старых точек.

Контракт (REBUILD_SPEC §13.7):
  * Схема ВЕРСИОНИРУЕТСЯ: ``SchemaHistory`` — неизменяемый реестр версий; точки
    разных версий сосуществуют, каждая ссылается на свою версию.
  * Расширение **пространства** (новая ПЕРЕМЕННАЯ) требует ЯВНОЙ политики миграции;
    расширение **модели** (новый ЧЛЕН из уже существующих переменных) — бесплатно
    (член вычислим из имеющихся координат, ``schema_diff_vars`` это различает).
  * Политики (на имя переменной): ``known-constant(v)`` / ``unknown`` /
    ``recompute(fn)``. НИКАКИХ молчаливых 0/средних — только явная политика или
    исключение точки.
  * Новый ОТКЛИК ⇒ у старых точек ``Y[y_new] = MISSING`` (суррогат учится только
    на измеренных, M6 это умеет). Тоже без молчаливых нулей.

Здесь НЕТ генератора дизайна и критерия остановки — ``augmented_design`` (§13.6)
переиспользуется как есть: сначала мигрируем точки этим модулем, затем подаём их
как ``existing`` в добор. Второй критерий остановки не вводится.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .schema import (MIXTURE, MISSING, PROCESS, PROCESS_UNITS_REAL, DataPoint,
                     ProjectSchema, ResponseSpec, VariableBlock,
                     point_dict_process_units, process_in_bounds)


# Политики миграции — JSON-native dict (сериализуются в ProjectSchema.migration).
KNOWN_CONSTANT = "known-constant"
UNKNOWN = "unknown"
RECOMPUTE = "recompute"


def known_constant(value: float) -> Dict[str, Any]:
    """Старые опыты шли при известном фикс. РЕАЛЬНОМ значении переменной."""
    return {"policy": KNOWN_CONSTANT, "value": float(value)}


def unknown() -> Dict[str, Any]:
    """Значение не записано → точка не годна для членов с этой переменной."""
    return {"policy": UNKNOWN}


def recompute(fn_name: str) -> Dict[str, Any]:
    """Вычислимо из существующих координат точки (по имени функции в реестре)."""
    return {"policy": RECOMPUTE, "fn": fn_name}


# ----------------------------------------------------------------------
# SchemaHistory — неизменяемый реестр версий (§13.1)
# ----------------------------------------------------------------------
@dataclass
class SchemaHistory:
    """Реестр версий схемы. Точка ссылается на версию через ``schema_version``."""

    versions: List[ProjectSchema] = field(default_factory=list)

    @classmethod
    def start(cls, schema: ProjectSchema) -> "SchemaHistory":
        h = cls()
        h.add(schema)
        return h

    def add(self, schema: ProjectSchema) -> ProjectSchema:
        if any(s.version == schema.version for s in self.versions):
            raise ValueError(f"Версия {schema.version} уже в истории (неизменяемость).")
        self.versions.append(schema)
        return schema

    def get(self, version: int) -> ProjectSchema:
        for s in self.versions:
            if s.version == version:
                return s
        raise KeyError(f"Версия схемы {version} не найдена в истории.")

    def latest(self) -> ProjectSchema:
        if not self.versions:
            raise ValueError("История схем пуста.")
        return max(self.versions, key=lambda s: s.version)


# ----------------------------------------------------------------------
# evolve_schema — новая версия (version+1)
# ----------------------------------------------------------------------
def evolve_schema(old: ProjectSchema, *,
                  add_process: Optional[Sequence[Tuple[str, float, float]]] = None,
                  add_mixture: Optional[Sequence[Tuple[str, float, float]]] = None,
                  add_responses: Sequence[ResponseSpec] = (),
                  remove_responses: Sequence[str] = (),
                  model=None,
                  migration: Optional[Dict[str, Dict[str, Any]]] = None,
                  relax_bounds: Optional[Dict[str, Tuple[float, float]]] = None
                  ) -> ProjectSchema:
    """Вернуть НОВУЮ версию схемы (``version+1``).

    ``add_process`` — список ``(name, lower, upper)``; добавляется в КОНЕЦ
    process-блока (или создаётся новый блок) — APPEND ПЕРЕМЕННОЙ (§14, требует
    миграционной политики). ``add_responses`` — новые отклики. ``model`` — новая
    ``ModelSpec`` (иначе сохраняется старая). ``migration`` — политики для НОВЫХ
    переменных (по имени), доливаются к ``old.migration``.

    ``add_mixture`` — список ``(name, lower, upper)``; добавляется в КОНЕЦ
    mixture-блока — APPEND mixture-КОМПОНЕНТА (§15.0.4). Σ ПЕРЕОПРЕДЕЛЯЕТСЯ
    (``A+B=1 → A+B+C=1``). Требует миграционной политики ``known-constant(0.0)``
    (грань симплекса C=0 — единственное значение, при котором старая
    2-компонентная точка остаётся валидной по Σ; см. ``migrate_point``). ВАЖНО:
    отличается от ``add_process`` — для mixture ``known-constant`` хранит РЕАЛЬНУЮ
    долю (без code-трансформа куба).

    ``relax_bounds`` — ``{mixture_var: (new_lo, new_hi)}``: смена ГРАНИЦ
    mixture-компонента (RELAX/сужение области, §15.0.2). Это НЕ append-переменной
    (состав симплекса тот же) — отдельная ось diff'а (Предусловие 4).

    Каждая причина записывается в ``change_log`` НОВОЙ версии: append-process →
    ``{"append_param": name}``, append-mixture → ``{"append_mixture": name}``,
    relax → ``{"relax_bounds": name}``. Атомарная фаза «схема+область» (§15.1.5)
    несёт ОБЕ причины при ОДНОМ bump: bump формально за append, релаксация —
    co-record в той же версии без своего bump.
    """
    blocks = list(old.blocks)
    change_log: List[Dict[str, Any]] = []

    if add_process:
        new_names = [str(p[0]) for p in add_process]
        new_lo = [float(p[1]) for p in add_process]
        new_hi = [float(p[2]) for p in add_process]
        pb = old.process_block()
        if pb is None:
            merged = VariableBlock.process(new_names, new_lo, new_hi)
            blocks.append(merged)
        else:
            merged = VariableBlock.process(list(pb.names) + new_names,
                                           list(pb.lower) + new_lo,
                                           list(pb.upper) + new_hi)
            blocks = [merged if b.is_process else b for b in blocks]
        change_log.extend({"append_param": nm} for nm in new_names)

    if add_mixture:
        new_names = [str(p[0]) for p in add_mixture]
        new_lo = [float(p[1]) for p in add_mixture]
        new_hi = [float(p[2]) for p in add_mixture]
        mb = old.mixture_block()
        if mb is None:
            merged = VariableBlock.mixture(new_names, new_lo, new_hi)
            blocks.append(merged)
        else:
            merged = VariableBlock.mixture(list(mb.names) + new_names,
                                           list(mb.lower) + new_lo,
                                           list(mb.upper) + new_hi)
            blocks = [merged if b.is_mixture else b for b in blocks]
        change_log.extend({"append_mixture": nm} for nm in new_names)


    if relax_bounds:
        mb = old.mixture_block()
        if mb is None:
            raise ValueError("relax_bounds задан, но в схеме нет MIXTURE-блока.")
        names = list(mb.names)
        lo = list(mb.lower)
        hi = list(mb.upper)
        for var, (nlo, nhi) in relax_bounds.items():
            if var not in names:
                raise ValueError(
                    f"relax_bounds: переменная '{var}' не найдена в MIXTURE.")
            j = names.index(var)
            lo[j] = float(nlo)
            hi[j] = float(nhi)
            change_log.append({"relax_bounds": var})
        new_mb = VariableBlock.mixture(names, lower=lo, upper=hi)
        blocks = [new_mb if b.is_mixture else b for b in blocks]

    responses = list(old.responses) + list(add_responses)
    if remove_responses:
        rem = {str(r).strip() for r in remove_responses if str(r).strip()}
        responses = [r for r in responses if r.name not in rem]
        change_log.extend({"remove_response": nm} for nm in remove_responses
                          if str(nm).strip())
    mig = dict(old.migration)
    if migration:
        mig.update(migration)
    return ProjectSchema(version=old.version + 1, blocks=tuple(blocks),
                         responses=tuple(responses),
                         model=model or old.model, migration=mig,
                         change_log=tuple(change_log))



# ----------------------------------------------------------------------
# Миграция точки под целевую схему (§13.7)
# ----------------------------------------------------------------------
def migrate_point(point: DataPoint, old_schema: ProjectSchema,
                  target: ProjectSchema, *,
                  recompute_fns: Optional[Dict[str, Callable[[DataPoint], float]]] = None
                  ) -> Optional[DataPoint]:
    """Привести старую точку к ``target`` или вернуть ``None`` (точка не годна).

    Новые ПЕРЕМЕННЫЕ резолвятся по ``target.migration``; ``unknown`` / отсутствие
    политики ⇒ ``None``. Новые ОТКЛИКИ ⇒ ``Y[y_new]=MISSING``. Никаких молчаливых
    подстановок 0/средних. Возвращаемая точка помечается ``fixed_in_augment=True``.
    """
    # Удаление/переупорядочивание mixture-компонентов не поддержано: допустим
    # ТОЛЬКО append новых компонентов в КОНЕЦ (§15.0.4). Удалённые → точка не годна.
    removed_mixture = [nm for nm in old_schema.mixture_names
                       if nm not in set(target.mixture_names)]
    if removed_mixture:
        return None

    new_X: Dict[str, List[float]] = {}

    # MIXTURE: старые доли — ПРЕФИКС целевых; добавленные компоненты (§15.0.4
    # append) резолвятся по политике. ОТЛИЧИЕ от process: ``known-constant`` для
    # mixture хранит РЕАЛЬНУЮ долю (грань симплекса C=0), БЕЗ code-трансформа
    # куба. C=0 — единственное значение, при котором Σ старой точки сходится
    # (A+B+0=1 ⟺ A+B=1).
    mb = target.mixture_block()
    if mb is not None:
        target_mix = list(target.mixture_names)
        old_mix = list(old_schema.mixture_names)
        if target_mix[:len(old_mix)] != old_mix:
            return None  # mixture-append идёт только в КОНЕЦ (как process)
        old_props = list(point.X.get(MIXTURE, []))
        if len(old_props) != len(old_mix):
            return None  # точка несогласована со своей версией
        props = [float(v) for v in old_props]
        for j in range(len(old_mix), len(target_mix)):
            nm = target_mix[j]
            pol = target.migration.get(nm) or {"policy": UNKNOWN}
            kind = pol.get("policy")
            if kind == KNOWN_CONSTANT:
                props.append(float(pol["value"]))      # доля как есть (грань)
            elif kind == RECOMPUTE:
                fn = (recompute_fns or {}).get(pol.get("fn"))
                if fn is None:
                    return None
                props.append(float(fn(point)))
            else:  # unknown / неизвестная политика
                return None
        new_X[MIXTURE] = props
    elif MIXTURE in point.X:
        return None  # у цели нет mixture-блока, а у точки есть — несовместимо


    # PROCESS: старые координаты должны быть ПРЕФИКСОМ целевых (evolve добавляет
    # в конец). iter102: координаты — ФИЗИЧЕСКИЕ, поэтому старые копируются
    # дословно (границы целевой версии на них не влияют), а ``known-constant``
    # кладётся как есть — без code-трансформа под границы цели.
    pb = target.process_block()
    if pb is not None:
        target_names = list(target.process_names)
        old_names = list(old_schema.process_names)
        if target_names[:len(old_names)] != old_names:
            return None  # переупорядочивание не поддержано
        old_vals = list(point.X.get(PROCESS, []))
        if len(old_vals) != len(old_names):
            return None  # точка несогласована со своей версией
        vals = [float(c) for c in old_vals]
        for j in range(len(old_names), len(target_names)):
            nm = target_names[j]
            pol = target.migration.get(nm) or {"policy": UNKNOWN}
            kind = pol.get("policy")
            if kind == KNOWN_CONSTANT:
                vals.append(float(pol["value"]))        # реальное значение оси
            elif kind == RECOMPUTE:
                fn = (recompute_fns or {}).get(pol.get("fn"))
                if fn is None:
                    return None
                vals.append(float(fn(point)))
            else:  # unknown / неизвестная политика
                return None
        new_X[PROCESS] = vals
    elif PROCESS in point.X:
        return None  # у цели нет process-блока, а у точки есть

    # Y: измеренные сохраняем, новые отклики → MISSING (никаких молчаливых нулей)
    new_Y: Dict[str, Any] = {r: point.Y.get(r, MISSING) for r in target.response_names}

    tag = dict(point.origin_tag)
    tag["migrated_from"] = point.schema_version
    return DataPoint(schema_version=target.version, X=new_X, Y=new_Y,
                     origin_tag=tag, fixed_in_augment=True)


def point_in_region(point: DataPoint, schema: ProjectSchema, *,
                    tol: float = 1e-6) -> bool:
    """Лежит ли точка в области ``schema``: mixture ∈ симплекс-регион (L≤x≤U, Σ=1)
    И process-значения ∈ ``[lo, hi]`` блока (физические единицы, iter102).
    Переиспользует :meth:`SimplexRegion.is_feasible` и :func:`process_in_bounds`.

    Это ось ``within_new_bounds`` (Предусловие 4): после смены границ (relax ИЛИ
    сужение) точка обязана попасть в НОВУЮ область, иначе она не годна как fixed.
    До iter102 для PROCESS проверялся лишь код ∈ [0,1], поэтому сужение
    process-оси не исключало ни одной точки — они «переезжали» с границами.
    """
    mb = schema.mixture_block()
    if mb is not None:
        x = point.X.get(MIXTURE)
        if x is None or not mb.as_simplex_region().is_feasible(x, tol=tol):
            return False
    pb = schema.process_block()
    if pb is not None:
        z = point.X.get(PROCESS)
        if z is None or len(z) != pb.size:
            return False
        if not process_in_bounds(pb, z, tol=tol):
            return False
    return True


def point_from_legacy_code(d: Dict[str, Any], schema_of_version: ProjectSchema
                           ) -> DataPoint:
    """Прочитать словарь точки из СТАРОГО сейва (PROCESS в коде [0,1]) →
    точка iter102 с PROCESS в физических единицах.

    Код интерпретируется по границам схемы ТОЙ версии, на которую точка
    ссылается (``schema_of_version``) — ровно так её и показывал UI до
    iter102 (``process_code_to_real``). Словарь с маркером ``process_units:
    "real"`` читается дословно (уже новый формат). Идемпотентно по маркеру.
    """
    pt = DataPoint.from_dict(d)
    if point_dict_process_units(d) == PROCESS_UNITS_REAL:
        return pt
    z = pt.X.get(PROCESS)
    if z is None:
        return pt
    pb = schema_of_version.process_block()
    if pb is None or len(z) != pb.size:
        raise ValueError(
            f"Точка версии {pt.schema_version} несёт {len(z)} PROCESS-координат, "
            f"а схема версии — {0 if pb is None else pb.size}: старый сейв "
            "не согласован, конвертировать код в физику нельзя.")
    pt.X[PROCESS] = [float(v) for v in pb.from_code(z)]
    return pt


def select_fixed_rows(points: Sequence[DataPoint], target_schema: ProjectSchema,
                      history: SchemaHistory, *,
                      recompute_fns: Optional[Dict[str, Callable[[DataPoint], float]]] = None
                      ) -> Tuple[List[DataPoint], List[DataPoint]]:
    """§13.7 канонический отбор: вернуть ``(используемые_мигрированные, отброшенные)``.

    Это полная версия с резолвом старой схемы по версии и политиками миграции
    (``augmented.select_fixed_rows`` — частный случай без истории/миграции).

    Резолвит ДВЕ ортогональные оси diff'а (Предусловие 4 / §15.1.5):
      1. ``migration`` — added-переменная резолвится по политике (``migrate_point``);
      2. ``within_new_bounds`` — переребаунденная переменная (НЕ миграция!) даёт
         проверку вхождения: мигрированная точка обязана лежать в области
         ``target_schema`` (:func:`point_in_region`), иначе исключается — без
         молчаливой утечки точки вне новых границ.
    """
    used: List[DataPoint] = []
    skipped: List[DataPoint] = []
    for pt in points:
        try:
            old = history.get(pt.schema_version)
        except KeyError:
            skipped.append(pt)
            continue
        migrated = migrate_point(pt, old, target_schema, recompute_fns=recompute_fns)
        if migrated is None:
            skipped.append(pt)            # ось migration: нет политики / несовместимо
        elif not point_in_region(migrated, target_schema):
            skipped.append(pt)            # ось within_new_bounds: вне новой области
        else:
            used.append(migrated)
    # defensive (§15.4): любой fixed обязан лежать в области target — ловит пропуск
    # оси diff'а; при корректном фильтре выше не срабатывает.

    assert all(point_in_region(p, target_schema) for p in used), \
        "fixed-точка вне области target_schema (пропущена ось diff'а)"
    return used, skipped


