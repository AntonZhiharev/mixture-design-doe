# План модернизации ядра DOE до State-of-the-Art (перед этапом 2 и многопродуктовыми ветками)

Дата создания: 28.11.2026.  
Контекст: завершены шаги B1–B4, в рабочем проекте `Разработка рецептов для изделий из ПВХ` загружена база `DOE_561` (**70 опытов, `q=18` компонентов, `d=4` process-оси, `dim=22`, `P=34` отклика**). Перед переходом к массовому созданию веток-продуктов проведён аудит ядра на реальных данных и выделены 4 последовательных блока улучшений.

---

## Инварианты (не нарушаем)

1. **Сохранность данных (И-1):** `campaign.json` обратно совместим со всеми существующими проектами; суррогаты переобучаются из `runner.points`, поэтому апгрейд математического ядра не ломает накопленные опыты.
2. **Golden & регресс-совместимость:** `tests/golden/test_golden.py` и существующие `tests/unit/test_iteration*.py` остаются зелёными.
3. **Честность калибровки:** никаких молчаливых нулей, никаких утечек тренда в метрики качества; каждая доработка проверяется на синтетике И на живых 70 точках `DOE_561`.
4. **Сначала логика + тесты, затем UI.**

---

## Дорожная карта по блокам

### Блок 1 (`iter108`) — SOTA `GPExpert`: масштабирование, MAP-приоры, регуляризованный тренд, честная `σ` и CV
**Диагностированные дефекты на `DOE_561`:**
- Единый `lb = min_pairwise_distance(X) = 0.0647` отключает нелинейность по 13 из 18 микродобавок (`span < lb`, у `SA_1860` и `UV_CSFCP` размах в 55–170× меньше `lb`).
- Отсутствие нормировки `y` приводит к залипанию `WhiteKernel` в потолок `100.0` (`Gloss85`, `ModulusOfElasticity`) или в пол `1e-6` (14 из 28 свойств).
- Не-регуляризованный OLS-тренд при `dim=22`, `n=45..70` переобучается (5-fold CV `median R² = +0.101`, `median cov95 = 0.729`).

**Решение:**
- Поосевое масштабирование входов `X` в `[0, 1]` (внутри `GPExpert`, с сохранением в `to_state`/`from_state`) + опциональный `kernel_features` (B2a hook).
- Стандартизация остатков `y` перед фитом GP (возврат к физическим единицам в `predict`, `loo_scores`, `noise_level`).
- Dimension-scaled MAP-приор на гиперпараметры ядра (Hvarfner et al., ICML 2024: `log ℓ_j ~ N(√2 + 0.5 ln D, 3)` + слабые приоры на амплитуду и шум) через L-BFGS-B.
- Регуляризованный `_RidgeMean` (RidgeCV) вместо переобученного OLS, когда полином Шеффе-квадратик неидентифицируем с запасом (при сохранении `ScheffeModel` в низкоразмерном хорошо обусловленном режиме), плюс вклад дисперсии тренда в `predict().std`.
- Честный метод `GPExpert.cv_scores(n_splits=5)` (без утечки тренда/блоков/гиперпараметров) + сводка `runner.surrogate_cv_report()`.

**Статус:** ✅ завершён (`iter108`). Замер на всех 28 свойствах `DOE_561` (честная 5-fold CV):
- `median R²`: **`+0.003 → +0.239`** (`mean R²`: `+0.036 → +0.273`), новая модель лучше старой на **25 из 28 свойств**;
- `median cov95`: **`0.705 → 0.886`** (калибровка интервалов неопределённости);
- `rho` (n=40): `R² > 0.80` (`_RidgeMean`), `SurfaceQuality`: `+0.11 → +0.39`, `ColorStrength`: `+0.48 → +0.78`, `L_CIA_Lab`: `-0.25 → +0.50`, `ModulusOfElasticity`: `-0.55 → +0.12`, `ThermalShrinkage`: `-1.55 → +0.01`.

---

### Блок 2 (`iter109`) — Оптимизатор в 20D + Batch Constrained Acquisition (`qMC-EI` + Kriging Believer)
**Диагностированные дефекты:**
- `optimize_desirability` использует random walk с фиксированным `refine_scale=0.05` (в 20D на `n_candidates=400, refine_iters=80` оптимум суррогата почти не находится).
- `propose_points` использует эвристику `(1-e)*d + e*σ_n`, не учитывает `ChanceConstraint`, и набирает батч через `min_dist=0.02` в ненормированных долях (не зная ARD-метрики).

**Решение:**
- Замена/усиление локального refine в `optimize_desirability`: Powell / Nelder-Mead / adaptive coordinate/trust-region поиск в `z`-пространстве (или псевдокомпонентах) с Sobol-мультистартом.
- Подключение `qMC-EI` (поверх `src/optimize/voi.py`) + **Kriging Believer / fantasy update** для батчей из `q` точек с учётом `ChanceConstraint` и `gate_feasibility` (`Constrained qMC-EI`).

**Статус:** ✅ завершён (`iter109`). Реализованы:
- Векторизованный адаптивный `(1+λ)-ES` с 1/5 success rule и разреженными шагами в `optimize_desirability` (на 20D `DOE_561` при `n_candidates=400, refine_iters=80, n_starts=3` поднимает `d_overall` с `0.66 → 0.80–0.93` быстрее прежнего random-walk).
- `propose_batch_qmc_ei` (`src/design/branches.py`) — Constrained qMC-EI по `Desirability.overall` с учётом `ChanceConstraint` и `gate_feasibility`, и Kriging Believer (`σ ← σ · √(1 − ρ_k²)`) в ARD-метрике ядра GP.
- Подключено в `MixtureProcessRunner.propose_points(..., acquisition="auto"|"qmc_ei"|"blend")` (`"auto"` → `qmc_ei` по умолчанию, `"blend"` при явной передаче `explore_frac`).

---

### Блок 3 (`iter110`) — Защита данных многопродуктовых веток и паспорта точек
**Диагностированные риски для будущего роста базы (5–10+ веток-продуктов):**
- `material_lots` сейчас глобальные, а не per-point snapshot — при смене партии сырья старые и новые опыты смешаются.
- Нет «мягкого» флага выброса (с сохранением сырого числа и причиной, например `#48 ThermalStability=3000`) и текстовой заметки оператора по точке.
- `move_region` глобальный на весь проект: сужение области под Продукт 2 выбивает Продукт 1.
- `Branch.x_best` хранит process в коде `full_schema`, а не в физике; в `Branch.history` нет снимка целей при их изменении.

**Решение (строго аддитивное в `campaign.json`):**
- В `DataPoint.origin_tag`: `material_lots` (снимок на момент опыта), `note`, `excluded_responses: {resp: reason}` (мягкое исключение из обучения без потери сырого `Y`).
- В `Branch`: `region_bounds` (опциональная субобласть ветки в физических единицах, не ломающая остальные ветки), `description` / `tags`, `x_best_real` + `best_point_index`, снимок целей (`goal_snapshot`) в `history`.

**Статус:** ✅ завершён (`iter110`). Реализованы:
- Паспорт точки (`MATERIAL_LOTS_TAG`, `POINT_NOTE_TAG`, `EXCLUDED_RESPONSES_TAG`) в `MixtureProcessRunner` и `CampaignController`: снимок лотов сырья при фиксации, заметки `set_point_note`, мягкий флаг выброса `exclude_response` / `include_response` / `excluded_responses_report` с учётом в `fit_surrogates`, `surrogate_cv_report`, `surrogate_coverage` и `_rescore` (сырое число в `DataPoint.Y` сохраняется).
- Многопродуктовые ветки (`Branch` + `MixtureProcessRunner` + `CampaignController`): карточка `description`/`tags` (`update_branch_meta`), per-branch субобласть `region_bounds` в физических единицах (`set_branch_region`, `branch_region_schema`, `_branch_candidates`, учёт в `propose_points`, `optimize_xbest`, `branch_economic_value`, `_rescore`, обратимо через `undo`), `x_best_real` + `best_point_index` (не дрейфуют при `move_region`), `goal_snapshot` в `Branch.history`.
- Тесты: `tests/unit/test_iteration110_branch_data_safety.py` (включая проверку на живом `#48 ThermalStability=3000` в памяти).

---

### Блок 4 (`iter111`) — Output Warping / Robust GP (per-response трансформации)
**Мотивация:**
- Отклики с тяжёлым хвостом (`ThermalStability`: `#48 = 3000` vs `1540`) и ограниченной шкалой (`SurfaceQuality ∈ [1, 5]`, `Opacity ∈ [0, 100]`, `MinimumThickness > 0`).

**Решение:**
- `src/models/output_warp.py` (`OutputWarp`: `none` | `log` | `yeo_johnson` (с безполюсным `λ ∈ [0, 2]`) | `logit(lo, hi, eps)`) с детерминированным обращением моментов 15-узловой квадратурой Гаусса–Эрмита.
- Интеграция в `GPExpert` (`y_transform`, `y_transform_params`, `to_state`/`from_state`, честный K-fold CV с фитом трансформации строго внутри фолда), `MixtureProcessRunner` (`set_response_transform`, `response_transform`, `compare_response_transforms`), `CampaignController` и `campaign_state.py`.

**Статус:** ✅ завершён (`iter111`). Замер на живых 70 точках `DOE_561` (честная 5-fold CV, `seed=0`, read-only):
- `ThermalStability` (все 70, включая `#48=3000`): `none R²=-0.168 / RMSE=428.3` → **`log`/`yeo_johnson` `R²=+0.403 / RMSE=306.2, cov95=0.914`**;
- `ThermalStability` (69 точек, мягко исключён `#48=3000`): `none R²=+0.255 / RMSE=249.7` → **`log` `R²=+0.527 / RMSE=198.9, cov95=0.884`**;
- `Opacity` (`[0, 100]`): `none R²=+0.344 / RMSE=5.65` → **`logit(0, 100)` `R²=+0.590 / RMSE=4.47, NLPD 3.62→2.67, cov95=0.886`**;
- `SurfaceQuality` (`[1, 5]`): `none R²=+0.253 / RMSE=0.785 / cov95=0.757` → **`yeo_johnson` `R²=+0.349 / RMSE=0.732 / NLPD 1.60→1.07 / cov95=0.957`** (`logit(1,5,eps=0.05)`: `R²=+0.294, cov95=0.857`);
- `Gloss60`: `none R²=-0.350 / RMSE=3.23` → **`log` `R²=-0.065 / RMSE=2.87, NLPD 6.46→4.24`**;
- `Gloss85`: `none R²=-0.324 / RMSE=17.56` → **`log` `R²=-0.063 / RMSE=15.73, cov95 0.778→0.911`**;
- `MinimumThickness`: `none R²=+0.331 / NLPD=0.190` → **`yeo_johnson` `R²=+0.339 / RMSE=0.279 / NLPD=0.162 / cov95=0.900`**.
- Тесты: `tests/unit/test_iteration111_output_warping.py` + 54 профильных/golden-теста (`54 passed`).
