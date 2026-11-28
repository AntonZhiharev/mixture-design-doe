# Handoff: Модернизация ядра DOE (iter108–109 завершены → продолжение с Блока 3 / iter110)

Дата: 28.11.2026.  
Стратегический план: `docs/CORE_UPGRADE_PLAN.md`.  
Контекст кампании: `docs/SESSION_DOE561_stage2_handoff.md` (рабочий проект `c:\Users\anton\Documents\DOE\project_campaigns\Разработка рецептов для изделий из ПВХ\campaign.json` — **70 опытов, q=18, d=4, P=34**; файл `campaign.json` в этой сессии не менялся).

---

## 1. Что завершено и запушено в `main` (проверено кодом и тестами)

1. **`docs/CORE_UPGRADE_PLAN.md`** — план модернизации из 4 блоков (`iter108` → `iter109` → `iter110` → `iter111`).

2. **Блок 1 (`iter108`, коммит `8c93475`) — SOTA `GPExpert` (`src/models/gp_expert.py`, `src/apps/mixture_process_runner.py`):**
   - Поосевое масштабирование `X` в `[0, 1]` (`scale_inputs=True`): разблокированы 13 из 18 микродобавок (`SA_1860`, `UV_CSFCP`, `DL_60` и др.), у которых раньше `span < min_pairwise_distance = 0.0647`.
   - Стандартизация остатков `y` (`standardize_y=True`): снято залипание `WhiteKernel` в потолок `100.0` и в пол `1e-6`; `predict()`, `loo_scores()`, `noise_level` возвращают физические единицы.
   - Dimension-scaled MAP-приор (Hvarfner et al., ICML 2024, `use_dsp_prior=True`, при `d_k >= 6`): `log(ℓ_j) ~ N(√2 + 0.5 ln D, 3)` без искусственного задирания шума + страхующий рестарт из чисто-шумового минимума.
   - Регуляризованный тренд `_RidgeMean` (`RidgeCV`, `regularize_mean=True`, при `q >= 8` и `n < 5q`) с вкладом дисперсии тренда в `predict().std`.
   - B2a hook `kernel_features` + полная обратная совместимость `to_state()`/`from_state()` с golden-сейвами.
   - Честная K-fold CV: `GPExpert.cv_scores(...)` и `MixtureProcessRunner.surrogate_cv_report(...)`.
   - **Результат на живых 70 точках `DOE_561` (28 обученных свойств, 5-fold CV):**
     - `median R²`: **`+0.003 → +0.239`** (`mean R²`: `+0.036 → +0.273`), лучше на **25/28** свойствах;
     - `median cov95`: **`0.705 → 0.886`**;
     - `SurfaceQuality` `+0.11 → +0.39`, `ColorStrength` `+0.48 → +0.78`, `rho` `> 0.80`, `L_CIA_Lab` `-0.25 → +0.50`, `ModulusOfElasticity` `-0.55 → +0.12`, `ThermalShrinkage` `-1.55 → +0.01`, `SlotDieExtrusion` `+0.02 → +0.40`.
   - Тесты: `tests/unit/test_iteration108_sota_gp.py` + 95 профильных/golden-тестов (`95 passed`).

3. **Блок 2 (`iter109`, коммит `37e82b3`) — 20D-оптимизатор + Constrained Batch `qMC-EI` (`src/optimize/desirability.py`, `src/design/branches.py`, `src/apps/mixture_process_runner.py`):**
   - В `optimize_desirability`: векторизованный адаптивный `(1+λ)-ES` (1/5 success rule + разреженные координатные шаги для высокой размерности, 1 векторный вызов `GP.predict` на поколение). На 20D `DOE_561` поднимает `d_overall` с `0.66 → 0.80–0.93` быстрее прежнего RW.
   - В `src/design/branches.py`: `_kernel_corr_to_point` и **`propose_batch_qmc_ei`** — Constrained qMC-EI по `Desirability.overall` с учётом `ChanceConstraint` и `gate_feasibility`, плюс Kriging Believer (`σ ← σ · √(1 − ρ_k²)`) в ARD-метрике ядра GP.
   - В `MixtureProcessRunner.propose_points(..., acquisition="auto"|"qmc_ei"|"blend")`: по умолчанию `qmc_ei` (при явном `explore_frac` — обратно совместимый `"blend"`).
   - Тесты: `tests/unit/test_iteration109_opt_qmc_ei.py` + 86 профильных/golden-тестов (`86 passed`).

---

## 2. Следующие шаги (для новой сессии)

1. **Блок 3 (`iter110`) — Защита данных многопродуктовых веток и паспорта точек (аддитивно в `campaign.json`):**
   - Паспорт точки (`DataPoint.origin_tag`): снимок `material_lots` при фиксации опыта, примечание `note`, мягкий флаг выброса `excluded_responses: {resp: reason}` (суррогаты и CV пропускают ячейку, сырое число в `DataPoint.Y` сохраняется — актуально для `#48 ThermalStability=3000`).
   - Многопродуктовые ветки (`Branch` + `MixtureProcessRunner` + `campaign_state.py`): опциональная субобласть ветки `region_bounds` в физических единицах (чтобы сдвиг под Продукт 2 не ломал Продукт 1), `description`/`tags`, хранение `x_best` в физике + `best_point_index`, снимок целей (`goal_snapshot`) в `Branch.history`.
   - Тесты: `tests/unit/test_iteration110_branch_data_safety.py`.

2. **Блок 4 (`iter111`) — Output Warping / Robust GP:**
   - Per-response обратимые трансформации (`none` | `log` | `yeo_johnson` | `logit(lo, hi)`) в `GPExpert` и `runner._response_transforms` + сравнение по 5-fold CV на `ThermalStability`, `SurfaceQuality`, `Gloss60/85`, `MinimumThickness`.
   - Тесты: `tests/unit/test_iteration111_output_warping.py`.

3. **После Блоков 3–4 — 2-й этап кампании ПВХ (`docs/SESSION_DOE561_stage2_handoff.md`):**
   - Анализ в UI, `move_region`, `training_scope_diagnostics`, проектный гейт `SurfaceQuality >= 3.5`, создание продуктовых веток и добор.

---

## 3. Технические заметки

- Python: `.venv\Scripts\python.exe`.
- Быстрый прогон тестов ядра (НЕ запускать `pytest tests/unit` целиком из-за `test_precision.py`):
  `.venv\Scripts\python.exe -m pytest tests/golden/test_golden.py tests/unit/test_iteration9_branches.py tests/unit/test_iteration104_training_scope.py tests/unit/test_iteration106_blocked_gp.py tests/unit/test_iteration108_sota_gp.py tests/unit/test_iteration109_opt_qmc_ei.py -q -W ignore`
- Локальные нетрекаемые файлы: `DOE 561/`, `tools/colorqc_uv_stability.py`.
