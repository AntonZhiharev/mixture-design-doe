# Handoff: 2-й этап кампании ПВХ (после загрузки DOE_561.xlsx, B1–B4 завершены)

Дата: 28.11.2026.

---

## 1. Что завершено в прошлой сессии (факты, проверены кодом и тестами)

Все шаги **B1 → B2 → B3 → B4** из `docs/SESSION_DOE561_handoff.md` выполнены и закоммичены в `main`:

1. **B1 (`iter105` — удаление отклика на пустой базе + импортёр Excel):**
   - `ManualOracle.remove_response`, `MixtureProcessRunner.remove_response`, `evolve_schema(..., remove_responses=...)`, `CampaignController.remove_response` — удаление отклика строго на пустой базе (И-1), защита `rho_property` при включённой экономике, полная синхронизация схем/гейтов/областей обучения.
   - `src/apps/excel_import.py` — чистый импортёр листа `Отклики` (партийный или плоский), безопасный AST-парсер формул (`=a/b`), per-column `ColumnPolicy` (`missing_reason` / `fill_value` / маркеры), выравнивание строк по `№ опыта`, проверка дублей `№ опыта`, предпросмотр.
   - UI в `render_seed_entry` (`src/apps/campaign_ui.py`) + `SETUP_UNSETTABLE_KEYS` (`setup_seed_xlsx`, `setup_seed_xlsx_apply`).
   - Тесты: `tests/unit/test_iteration105_excel_import.py`.

2. **B2 (`iter106` — блокирование в `GPExpert` и `MixtureProcessRunner`):**
   - `src/models/gp_expert.py`: `GPExpert.fit(X, y, blocks=None)` с взвешенными sum-to-zero контрастами (`Σ n_b * γ_b = 0`) и Empirical Bayes / BLUP shrinkage (при `F <= 1` сдвиг сжимается к `0`, при `F >> 1` вычитается почти полностью; малые раунд-блоки не перетягивают базовый уровень большой базы). `predict(X, block=None)` по умолчанию предсказывает на среднем уровне без сдвига оператора. Обновлены `to_state()`/`from_state()`.
   - `src/apps/mixture_process_runner.py`: передача блоков в `fit_surrogates()` и `training_scope_diagnostics()`, добавлены `_history_blocks()` и read-only `block_effects_report()`.
   - Тесты: `tests/unit/test_iteration106_blocked_gp.py`.

3. **B3 (`iter107` — корреляции, взаимодействия 1..4 порядка и linear screening):**
   - `src/apps/campaign_viz.py`: `correlation_matrix_factors_responses`, `correlation_matrix_responses`, `top_factors_by_first_order`, `higher_order_correlations` (1..4 порядок, чистые степени только для process-осей, Pearson/Spearman, p-value, BH-FDR `q_value`, защита `max_terms`), Plotly-графики `make_correlation_heatmap`, `make_interactions_bar_chart`.
   - `src/apps/campaign_screening.py`: `fit_scheffe(..., model="auto"|"linear"|"quadratic")` и `linear_full_screening` (смесь + процесс + блок).
   - UI в `render_screening_analysis` (`src/apps/campaign_ui.py`): интерактивные тепловые карты, панель взаимодействий 1..4 порядка и таблица блок-эффектов GP.
   - Тесты: `tests/unit/test_iteration107_correlation_viz.py`.

4. **B4 — Загрузка `DOE_561.xlsx` в рабочий проект выполнена:**
   - Рабочий проект: `c:\Users\anton\Documents\DOE\project_campaigns\Разработка рецептов для изделий из ПВХ\campaign.json`.
   - Резервная копия (до импорта): `c:\Users\anton\Documents\DOE\project_campaigns\Разработка рецептов для изделий из ПВХ\campaign.json.bak_before_DOE561`.
   - Скрипт воспроизведения: `tools/import_doe561.py` (без флагов — dry-run на копии, с `--apply` — запись).
   - Состояние базы: **70 точек** (`origin="seed"`, 2 блока: `1 = Драло` 35 оп., `2 = Казаков` 35 оп., совпадение меток 100%), **34 отклика** (`28` обученных суррогатов + `6` полностью `MISSING` на будущие этапы), **0 ковариат**, `525` ячеек `MISSING` с причинами.
   - Время загрузки и переобучения 28 суррогатов: ~10.3 с.
   - Блокирование улучшило LOO-RMSE на всех свойствах с блок-эффектом (`StaticAngleOfRepose` -37.1%, `Gelation` -18.2%, `ThermalShrinkage` -15.5%, `MixingTime_min` -10.9%, `SlotDieExtrusion` -10.6%, `HeatResistance` -8.6%, `ExtruderOutputClear` -7.2%, `UVResistance` -7.1%) и не ухудшило ни одного свойства (`0/28`).

---

## 2. Следующие задачи (2-й этап кампании)

1. **Просмотр и анализ 1-го этапа в UI (`📊 Анализ`):**
   - Запустить Streamlit-приложение (`run_streamlit_app.py`), открыть проект `Разработка рецептов для изделий из ПВХ`.
   - Изучить тепловые карты корреляций (Пирсон/Спирмен), взаимодействия 1..4 порядка для ключевых свойств (`SurfaceQuality`, `Gelation`, `Gloss60`, `ThermalStability`, `ThermalShrinkage`, `SlotDieExtrusion`, `rho`, `ColorStrength`, `WI_CIE`/`YI_E313`) и таблицу блок-эффектов.
   - Оценить влияние точки `#48` (`ThermalStability = 3000`, 2-я макс. `1540`; LOO-RMSE 204.5 с ней vs 132.9 без неё).

2. **Сдвиг технологической области (`move_region`) на 2-й этап:**
   - 70 точек 1-го этапа уже зафиксированы в физических единицах (`DataPoint` хранит физику, iter102), поэтому теперь безопасно двигать границы process-осей (например, повышение `T_plast` / `T_head` в рабочий диапазон экструзии, чтобы получать годные образцы для механики и оптики).
   - После `move_region` проверить для ключевых откликов `training_scope_diagnostics(prop)` (включая `rho`, `SurfaceQuality`, `Gloss60`, `ModulusOfElasticity`), чтобы решить, какие свойства оставить на `history`, а какие перевести на `active`.

3. **Проектный гейт измеримости и добор / ветки 2-го этапа:**
   - Рекомендованный ориентир по итогам аудита B4: `SurfaceQuality >= 3.5` (48/70 точек, измеримость `Gloss60` 85%, `Modulus` 92%, точность GP-гейта 91.4%, `P(feas|pass)=0.78` vs `0.58` при `>= 4.0`).
   - Принять решение по проектному гейту (`set_project_gate`), добору области без ветки (`propose_seed` / augment) и/или постановке целевых веток (цели желательности + экономика по `rho`).
   - На 2-м этапе задействовать 6 пока пустых откликов (`Adhesion`, `RelativeElongation`, `TensileStrength`, `TensileStrengthAtBreak`, `HeatAgingColorStability`, `CrossSection`).

---

## 3. Технические заметки для следующей сессии

- Python окружение: `.venv\Scripts\python.exe`.
- Профильные тесты Шага B (139 passed):
  `.venv\Scripts\python.exe -m pytest tests/unit/test_iteration105_excel_import.py tests/unit/test_iteration106_blocked_gp.py tests/unit/test_iteration107_correlation_viz.py tests/unit/test_iteration81_unsettable_widget_keys.py tests/unit/test_iteration22_screening_m3.py tests/unit/test_iteration28_campaign_blocking.py tests/unit/test_iteration98_unmeasured_responses.py tests/unit/test_iteration99_torn_domain_battle.py tests/unit/test_iteration104_training_scope.py -q -W ignore`
- НЕ запускать `pytest tests/unit` целиком из-за давнего падения `tests/unit/test_precision.py`.
- В рабочей папке лежат локальные файлы, не включённые в коммит Шага B: `DOE 561/` (данные) и `tools/colorqc_uv_stability.py` (отдельная несвязанная утилита).

