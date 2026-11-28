# Handoff: 2-й этап кампании ПВХ — Часть 2 (настройка продуктовых веток и добора)

Дата: 28.11.2026.  
Предыдущий этап: завершены все 4 блока модернизации ядра (`iter108`–`iter111`), UI Блоков 3–4 + матрица корреляций до 4-х факторов (`iter112`) и стартовая подготовка рабочего `campaign.json` к 2-му этапу.

---

## 1. Фактическое состояние репозитория и UI (проверено кодом и тестами)

1. **Ядро SOTA (`iter108`–`iter111`, см. `docs/CORE_UPGRADE_PLAN.md`):**
   - `GPExpert`: per-axis `[0, 1]` scaling, `y`-стандартизация, DSP-MAP приор (Hvarfner et al. ICML 2024), регуляризованный `_RidgeMean`, честная K-fold CV (`cv_scores`, `surrogate_cv_report`), блокирование с BLUP shrinkage.
   - Оптимизатор и acquisition: адаптивный `(1+λ)-ES` в 20D (`optimize_desirability`), `Constrained qMC-EI` + Kriging Believer (`propose_batch_qmc_ei`, подключено по умолчанию в `propose_points`).
   - Защита многопродуктовых веток и паспорт точки: `material_lots` per-point snapshot, `note`, мягкий флаг выброса `excluded_responses` (без удаления сырого `Y`), per-branch субобласть `region_bounds` в физике, карточка продукта (`description`, `tags`), `x_best_real` + `best_point_index`, `goal_snapshot` в `Branch.history`.
   - Output Warping: `none | log | yeo_johnson | logit(lo, hi, eps)` с 15-узловой квадратурой Гаусса–Эрмита.

2. **UI Блоков 3–4 + матрица корреляций 1..4 порядка (`iter112`, коммит `e795172`):**
   - **«📊 Анализ»** (`src/apps/campaign_viz.py`, `src/apps/campaign_ui.py`):
     - `correlation_matrix_higher_order` + интерактивная Plotly-тепловая карта **«🧩 Матрица корреляций до 4-х факторов (термы 1..4 порядка × отклики)»** (выбор `min..max` порядка 1..4, авто-факторы / ручной multiselect факторов, фильтр откликов, топ-термы; уважает мягко исключённые выбросы `respect_excluded=True`).
     - Сохранены тепловые карты `факторы × отклики`, `отклики × отклики`, детальный bar-chart 1..4 порядка по одному отклику и таблица блок-эффектов GP.
   - **«📚 База опытов»**:
     - `🚩 Мягкое исключение выбросов` (`excluded_report_dataframe`, `exclude_point_response`, `include_point_response`).
     - `📝 Паспорт точек — заметки оператора и лоты сырья` (`point_notes_dataframe`, `set_point_note`).
   - **«🌿 Ветки»**:
     - `🏷 Карточка продукта и субобласть ветки` (`update_branch_meta`, `set_branch_region`, `branch_region_dataframe`, `branch_meta_caption`).
   - **«🧬 Схема»**:
     - `📈 Трансформации откликов (Output Warping, iter111)` — список активных трансформаций, выбор `none/log/yeo_johnson/logit`, применение по кнопке и кнопка `🔍 Сравнить по 5-fold CV`.

---

## 2. Текущее состояние рабочего проекта ПВХ (проверено загрузкой round-trip)

- Файл проекта (локальный, в `.gitignore` под `project_campaigns/`):  
  `c:\Users\anton\Documents\DOE\project_campaigns\Разработка рецептов для изделий из ПВХ\campaign.json`
- Резервные копии:
  - `campaign.json.bak_before_DOE561` — до импорта 70 опытов;
  - `campaign.json.bak_before_stage2` — перед применением подготовки 2-го этапа.
- Воспроизводимый скрипт подготовки: `tools/apply_doe561_stage2_prep.py` (без флагов — dry-run, с `--apply` — запись).
- **Применено в `campaign.json`:**
  1. **База:** 70 опытов (`origin="seed"`, 2 блока: `1 = Драло` 35, `2 = Казаков` 35), `q=18` компонентов, `d=4` process-осей (`T_plast ∈ [165, 185]`, `T_head ∈ [140, 180]`, `T_mix ∈ [95, 125]`, `rotor_Hz ∈ [40, 60]`), `P=34` отклика (`28` обучены, `6` пустые на 2-й этап: `Adhesion`, `RelativeElongation`, `TensileStrength`, `TensileStrengthAtBreak`, `HeatAgingColorStability`, `CrossSection`).
  2. **Экономика:** `economics_enabled=True`, `rho_property="rho"`, `rho_default_role="price_input"`.
  3. **Мягкое исключение выброса:** опыт `#48` (`point_index=47`), `ThermalStability = 3000.0` (сырое число сохранено в `points[47].Y["ThermalStability"]`, причина записана в `origin_tag["excluded_responses"]`).
  4. **Output Warping (`response_transforms`):**
     - `ThermalStability` → `log`
     - `Opacity` → `logit(lo=0.0, hi=100.0)`
     - `SurfaceQuality` → `yeo_johnson`
  5. **Проектный гейт измеримости:** `SurfaceQuality >= 3.5` (`48/70` точек проходят, `in-sample acc = 0.800`; `SurfaceQuality` автоматически переведён в `training_scope="history"`).
  6. **Ветки:** пока `[]` (готово к последовательной постановке веток-продуктов).


### Подтверждённый эффект (честная 5-fold CV, `seed=0`, до → после)

| Свойство | `n` | `R²` (CV) | `RMSE` (CV) | `NLPD` | `cov95` |
|---|---:|---:|---:|---:|---:|
| `ThermalStability` | 70 → 69 | `-0.1677` → **`+0.5270`** | `428.31` → **`198.93`** | `9.018` → **`7.205`** | `0.843` → **`0.884`** |
| `Opacity` | 70 → 70 | `+0.3442` → **`+0.5896`** | `5.652` → **`4.471`** | `3.619` → **`2.667`** | `0.857` → **`0.886`** |
| `SurfaceQuality` | 70 → 70 | `+0.2528` → **`+0.3493`** | `0.785` → **`0.732`** | `1.595` → **`1.073`** | `0.757` → **`0.957`** |

---

## 3. План работы во второй части (следующая сессия)

1. **Обзор данных в UI перед постановкой веток:**
   - Запустить `.venv\Scripts\python.exe run_streamlit_app.py`, открыть `Разработка рецептов для изделий из ПВХ`.
   - На **«📊 Анализ»** просмотреть новую **матрицу корреляций до 4-х факторов** (уже очищенную от `#48 ThermalStability=3000`), проверить ключевые эффекты и взаимодействия по целевым свойствам будущих продуктов.
   - При желании проверить по 5-fold CV на **«🧬 Схема»** дополнительные кандидаты на warping (`MinimumThickness` → `yeo_johnson`, `Gloss60`/`Gloss85` → `log`).

2. **Решение по технологической области 2-го этапа (`move_region` vs per-branch `region_bounds`):**
   - Проверить, нужно ли расширять/двигать глобальные границы process-осей (`T_plast`, `T_head`, `T_mix`, `rotor_Hz`) под 2-й этап, либо держать широкую проектную область и задавать узкие субобласти **per-branch** (`region_bounds`) для каждого продукта отдельно, чтобы продукты не мешали друг другу.
   - Если глобальная область сдвигается — проверить `training_scope_diagnostics(prop)` для ключевых откликов (`rho`, `Gloss60`, `ModulusOfElasticity`, `ThermalStability`, `Opacity`).

3. **Настройка продуктовых веток — по одной (итеративно с технологом):**
   Для каждой ветки-продукта фиксируем:
   - Карточку: `branch_id`, `name`, `description`, `tags`.
   - Субобласть (`region_bounds` в физике, если продукт требует особых ограничений по компонентам/температурам).
   - Цели (`DesirabilitySpec`: `min` / `max` / `target` / `range` / `threshold`, веса) + вероятностные ограничения (`ChanceConstraint`, если нужны).
   - Роль `rho` (`price_input` с живым денежным каналом vs `optimized`) и параметры экономики (`V`, `c_exp`, `H`), если нужны для экономического стопа.
   - Гейт измеримости (наследует проектный `SurfaceQuality >= 3.5` или свой).
   - Бюджет ветки и расчёт стартового `x*` + `binding_report` + первая партия предложенных точек (`propose_points` через `Constrained qMC-EI` + Kriging Believer).

4. **Подключение 6 откликов 2-го этапа:**
   - В новых опытах 2-го этапа снимать `Adhesion`, `RelativeElongation`, `TensileStrength`, `TensileStrengthAtBreak`, `HeatAgingColorStability`, `CrossSection` (столбцы уже есть в схеме и листе «Отклики»).

---

## 4. Технические заметки для старта новой сессии

- Python окружение: `.venv\Scripts\python.exe`.
- Профильные тесты UI + Блоки 3–4 (последний прогон зелёный):
  `.venv\Scripts\python.exe -m pytest tests/unit/test_iteration110_branch_data_safety.py tests/unit/test_iteration111_output_warping.py tests/unit/test_iteration112_ui_blocks34_corr4.py tests/unit/test_iteration107_correlation_viz.py tests/unit/test_iteration81_unsettable_widget_keys.py -q -W ignore`
- НЕ запускать `pytest tests/unit` целиком из-за давнего падения `tests/unit/test_precision.py`.
- В рабочей папке по-прежнему лежат нетрекаемые локальные файлы, не относящиеся к коммиту: `DOE 561/` и `tools/colorqc_uv_stability.py`.
