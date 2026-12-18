"""tools/setup_stage2_loop2.py — обновление проекта ПВХ к петле 2 этапа 2 (VK5_1T + VK5_1W).

По умолчанию (dry-run) работает строго на ВРЕМЕННОЙ КОПИИ проекта, не трогая рабочий
``campaign.json``, и выводит полную диагностику (рекорды d_best, оптимумы x*, 5-fold CV).
С флагом ``--apply`` делает резервную копию ``campaign.json.bak_before_stage2_loop2``
и сохраняет изменения в рабочий проект.

Что делает:
  1. Убирает искусственные блоки ``3`` и ``4`` у точек Stage 2 (#71–#90), спутанные
     с высокотемпературным окном ``T_head >= 185 °C`` / ``SBM_55 = 0``: относит их к
     блоку ``1`` (сохраняя реальное блокирование Stage 1: 1=Драло / 2=Казаков).
     Переключает ``SurfaceQuality`` с ``yeo_johnson`` (нестабильный λ=2.0) на ``none``.
  2. Эволюционирует схему (+1 версия, v9 -> v10): добавляет бинарную процессную ось
     ``ChalkAddStage`` ∈ [0.0, 1.0] с политикой миграции ``known_constant(0.0)``
     (0 = мел в начале со всеми компонентами; 1 = мел после впитывания пластификатора
     ~110 °C с доводкой и выгрузкой) и дискретными уровнями ``[0.0, 1.0]``.
  3. Фиксирует слабо влияющие процессные оси в ``region_bounds`` обеих веток:
     ``T_mix = 110``, ``rotor_Hz = 60``; ``T_plast ∈ [185, 190]``, ``T_head ∈ [190, 195]``,
     ``ChalkAddStage ∈ [0, 1]``.
  4. Пересматривает цели ``VK5_1T`` и ``VK5_1W`` по итогам петли 1:
     - убраны неизмеряемые ``DieMeltTemp_C``, ``BarrelMeltTemp_C`` и ``ColorUniformity`` из ``VK5_1W``;
     - ``ModulusOfElasticity``: ``min(1200, 1850)`` (ниже 1850 МПа);
     - ``HeatResistance``: ``max(74, 82, w=3.0)`` (цель ~80+ °C);
     - ``ThermalStability``: ``max(450, 900, w=1.5)`` (900 с достаточно → d=1);
     - ``MinimumThickness``: ``min(0.25, 0.60, w=2.0)`` (цель ≤0.30 мм);
     - ``CrossSection``: ``min(1.0, 2.2, w=1.0)`` (меньше → лучше);
     - ``Opacity``, ``StressWhitening`` (5.1T), ``ColorStrength`` (5.1T),
       ``UVResistance``, ``WI_CIE`` / ``YI_E313`` (5.1W);
     - оставлены технологические ограничители (``SurfaceQuality``, ``SlotDieExtrusion``,
       ``ThermalShrinkage``, ``Gloss60``, ``ColorUniformity`` в 5.1T);
     - подключена ценовая нога ``price = (₽/кг) × ρ``: ``min(135000, 190000, w=1.5)``.
  5. Открывает бюджет веток под петлю 2: ``budget = 20`` (10 потрачено + 10 новых).
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Dict

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.apps import campaign_state as cst
from src.apps.campaign import CampaignController
from src.core.schema_evolution import known_constant
from src.optimize.desirability import DesirabilitySpec


DEFAULT_PROJECTS_ROOT = ROOT / "project_campaigns"
DEFAULT_PROJECT_NAME = "Разработка рецептов для изделий из ПВХ"


def build_loop2_goals() -> Dict[str, Dict[str, DesirabilitySpec]]:
    goal_T = {
        "ModulusOfElasticity": DesirabilitySpec("min", low=1200.0, high=1850.0, weight=1.5),
        "HeatResistance":      DesirabilitySpec("max", low=74.0, high=82.0, weight=3.0),
        "Opacity":             DesirabilitySpec("max", low=80.0, high=93.0, weight=1.5),
        # Крутой показатель s=1.5 держит сильное давление на SW -> 7 и CS -> 97,
        # но мягкий край вето (26 и 65) не обнуляет пул кандидатов qMC-EI!
        "StressWhitening":     DesirabilitySpec("min", low=7.0, high=26.0, s=1.5, weight=3.5),
        "ThermalStability":    DesirabilitySpec("max", low=450.0, high=900.0, weight=1.5),
        "MinimumThickness":    DesirabilitySpec("min", low=0.25, high=0.60, weight=2.0),
        "CrossSection":        DesirabilitySpec(
            "target_range", low=-20.0, target_low=-3.0, target_high=3.0, high=40.0, weight=1.5
        ),
        "ColorStrength":       DesirabilitySpec("max", low=65.0, high=97.0, s=1.5, weight=4.5),
        "UVResistance":        DesirabilitySpec("min", low=4.0, high=20.0, weight=2.0),
        # Технологические ограничители
        "SurfaceQuality":      DesirabilitySpec("max", low=3.0, high=4.5, weight=1.5),
        "SlotDieExtrusion":    DesirabilitySpec("max", low=2.5, high=4.5, weight=1.5),
        "ThermalShrinkage":    DesirabilitySpec("min", low=0.5, high=5.0, weight=1.0),
        "Gloss60":             DesirabilitySpec("min", low=16.0, high=25.0, weight=0.5),
        "ColorUniformity":     DesirabilitySpec("max", low=2.5, high=4.0, weight=1.0),
    }

    goal_W = {
        "ModulusOfElasticity": DesirabilitySpec("min", low=1200.0, high=1850.0, weight=1.5),
        "HeatResistance":      DesirabilitySpec("max", low=74.0, high=82.0, weight=3.0),
        "Opacity":             DesirabilitySpec("max", low=90.0, high=99.8, weight=2.0),
        "ThermalStability":    DesirabilitySpec("max", low=450.0, high=900.0, weight=1.5),
        "MinimumThickness":    DesirabilitySpec("min", low=0.25, high=0.60, weight=2.0),
        "CrossSection":        DesirabilitySpec(
            "target_range", low=-20.0, target_low=-3.0, target_high=3.0, high=40.0, weight=1.5
        ),
        "UVResistance":        DesirabilitySpec("min", low=2.0, high=12.0, weight=2.0),
        "WI_CIE":              DesirabilitySpec("max", low=70.0, high=81.0, weight=2.0),
        "YI_E313":             DesirabilitySpec("min", low=1.0, high=3.5, weight=1.5),
        # Технологические ограничители (ColorUniformity убран для белой ветки)
        "SurfaceQuality":      DesirabilitySpec("max", low=3.0, high=4.5, weight=1.5),
        "SlotDieExtrusion":    DesirabilitySpec("max", low=2.5, high=4.5, weight=1.5),
        "ThermalShrinkage":    DesirabilitySpec("min", low=0.5, high=5.0, weight=1.0),
        "Gloss60":             DesirabilitySpec("min", low=16.0, high=25.0, weight=0.5),
    }
    return {"VK5_1T": goal_T, "VK5_1W": goal_W}



def build_loop2_region() -> Dict[str, tuple]:
    return {
        "T_plast": (185.0, 190.0),
        "T_head": (190.0, 195.0),
        "T_mix": (110.0, 110.0),
        "rotor_Hz": (60.0, 60.0),
        "ChalkAddStage": (0.0, 1.0),
    }


def apply_loop2_setup(
    r,
    *,
    with_cost: bool = True,
    price_low: float = 135000.0,
    price_high: float = 190000.0,
    price_weight: float = 1.5,
    extra_budget: int = 10,
) -> None:
    ctrl = CampaignController(r)

    # 1. Снять искусственное блокирование Stage 2 (блоки 3/4 спутаны с T_head>=185 / SBM=0)
    reassigned = 0
    for p in r.points[70:]:
        if int(p.origin_tag.get("block", 1)) >= 3:
            p.origin_tag["block"] = 1
            reassigned += 1
    print(f"Blocks cleanup: reassigned {reassigned} Stage-2 points (blocks 3/4 -> 1)")

    # Перевести SurfaceQuality с нестабильного yeo_johnson (lam=2.0) на none;
    # включить CV-подтверждённый log-warping на ColorStrength и HeatResistance
    sq_tf = (r.response_transform("SurfaceQuality") or {}).get("kind", "none")
    if sq_tf != "none":
        r.set_response_transform("SurfaceQuality", "none", refit=False)
        print(f"SurfaceQuality transform: {sq_tf} -> none")
    for prop in ("ColorStrength", "HeatResistance"):
        cur_tf = (r.response_transform(prop) or {}).get("kind", "none")
        if cur_tf != "log":
            r.set_response_transform(prop, "log", refit=False)
            print(f"{prop} transform: {cur_tf} -> log")

    # 2. Добавить новую процессную ось ChalkAddStage ∈ [0, 1] (миграция старых = 0.0)
    if "ChalkAddStage" not in list(r.current_schema.process_names):
        ctrl.add_process_var(
            "ChalkAddStage", known_constant(0.0), lower=0.0, upper=1.0
        )
        print(
            f"Added process var ChalkAddStage [0, 1] (old 90 pts -> 0.0), "
            f"schema v{r.current_schema_version}"
        )
    else:
        print(f"Process var ChalkAddStage already present (schema v{r.current_schema_version})")

    lv = dict(r.process_levels)
    lv["ChalkAddStage"] = [0.0, 1.0]
    r.set_process_levels(lv)
    print("process_levels:", r.process_levels)

    # Переобучить суррогаты на обновлённых блоках/схеме
    r.fit_surrogates()
    print(f"Surrogates refitted: {len(r.surrogates)}/{len(r.property_names)}")

    # 3. Обновить цели, субобласть, ценовую ногу и бюджет веток
    goals = build_loop2_goals()
    reg = build_loop2_region()
    p_vec = r.project_price_vector()
    desc_map = {
        "VK5_1T": (
            "Универсальный рецепт для цветной кромки 0.4–1 мм. "
            "Этап 2, петля 2: T_plast 185–190 °C, T_head 190–195 °C, "
            "T_mix=110 °C, rotor_Hz=60 Гц, SBM_55=0, ChalkAddStage ∈ {0, 1}."
        ),
        "VK5_1W": (
            "Универсальный рецепт для белой кромки 0.4–1 мм. "
            "Этап 2, петля 2: T_plast 185–190 °C, T_head 190–195 °C, "
            "T_mix=110 °C, rotor_Hz=60 Гц, SBM_55=0, ChalkAddStage ∈ {0, 1}."
        ),
    }

    for bid in ("VK5_1T", "VK5_1W"):
        br = r.branches[bid]
        br.goal = dict(goals[bid])
        br.budget = max(int(br.budget), int(br.spent) + int(extra_budget))
        r.update_branch_meta(bid, description=desc_map[bid])
        r.set_branch_region(bid, reg)
        if with_cost and p_vec:
            r.set_branch_cost(
                bid,
                cst.linear_price_fn(p_vec),
                DesirabilitySpec("min", low=price_low, high=price_high, weight=price_weight),
                rho_property="rho",
                cost_name="price",
            )
        ctrl._rescore(bid)
        print(
            f"Branch {bid}: goals={len(br.goal)}, has_cost={bid in r._branch_cost}, "
            f"spent={br.spent}/{br.budget}, status={br.status}, "
            f"d_best={br.d_best:.4f} (pt #{None if br.best_point_index is None else br.best_point_index + 1})"
        )


def print_optima(r) -> None:
    pb = r.current_schema.process_block()
    p_vec = np.asarray(r.project_price_vector(), dtype=float)
    for bid in ("VK5_1T", "VK5_1W"):
        res = r.optimize_xbest(bid, n_candidates=2500, refine_iters=200, n_starts=4)
        xb = np.asarray(res.x, dtype=float)
        mix_phr = r.phr_spec.fractions_to_phr(xb[:r.q])
        proc_real = pb.from_code(xb[r.q:])
        pc = float(xb[:r.q] @ p_vec) if p_vec.size else float("nan")
        rho_m = float(r.surrogates["rho"].predict(xb[None, :]).mean[0])
        print(
            f"\n================ {bid} x* (predicted) ================\n"
            f"d_overall={res.d_overall:.4f} | состав={pc:.2f} ₽/кг | "
            f"ρ̂={rho_m:.0f} кг/м³ | изделие={pc * rho_m:,.0f} ₽/м³"
        )
        print(
            "phr:  " + ", ".join(
                f"{nm}={v:.2f}"
                for nm, v in zip(r.current_schema.mixture_names, mix_phr)
                if v > 0.01
            )
        )
        print(
            "proc: " + ", ".join(
                f"{nm}={v:.1f}"
                for nm, v in zip(r.current_schema.process_names, proc_real)
            )
        )
        for prop in r.branches[bid].goal:
            pr = r.surrogates[prop].predict(xb[None, :])
            print(
                f"  {prop:22s}: {float(pr.mean[0]):8.2f} ± {float(pr.std[0]):6.2f} "
                f"| d={float(res.d_individual[prop]):.3f}"
            )
        if bid in r._branch_cost:
            print(
                f"  {'price (₽/м³)':22s}: {pc * rho_m:8.0f}            "
                f"| d={float(res.d_individual.get('price', np.nan)):.3f}"
            )


def main() -> int:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--apply", action="store_true",
                    help="Сохранить изменения в рабочий campaign.json (иначе dry-run).")
    ap.add_argument("--no-cost", action="store_true",
                    help="Не подключать ценовую ногу к веткам.")
    ap.add_argument("--extra-budget", type=int, default=10,
                    help="Сколько новых слотов добавить к текущему spent (по умолчанию 10).")
    ap.add_argument("--root", default=str(DEFAULT_PROJECTS_ROOT))
    ap.add_argument("--project", default=DEFAULT_PROJECT_NAME)
    args = ap.parse_args()

    projects_root = Path(args.root)
    project_name = args.project
    tmp_ctx = None if args.apply else tempfile.TemporaryDirectory()
    work_root = projects_root if args.apply else Path(tmp_ctx.name)

    try:
        if tmp_ctx is not None:
            shutil.copytree(projects_root / project_name, work_root / project_name)
        else:
            src_json = projects_root / project_name / "campaign.json"
            bak_json = src_json.with_name("campaign.json.bak_before_stage2_loop2")
            if not bak_json.exists():
                shutil.copy2(src_json, bak_json)
                print(f"Backup created: {bak_json}")

        print(f"MODE: {'APPLY (WRITE TO PROJECT)' if args.apply else 'DRY-RUN (TEMP COPY)'}")
        draft = cst.load_campaign_draft(work_root, project_name)
        r = cst.load_campaign(work_root, project_name)
        apply_loop2_setup(
            r, with_cost=not args.no_cost, extra_budget=args.extra_budget
        )
        print_optima(r)

        saved = cst.save_campaign(r, work_root, project_name, draft=draft)
        r_chk = cst.load_campaign(work_root, project_name)
        assert len(r_chk.points) == 90
        assert "ChalkAddStage" in list(r_chk.current_schema.process_names)
        assert r_chk.process_levels.get("ChalkAddStage") == [0.0, 1.0]
        assert r_chk.branches["VK5_1T"].status == "active"
        assert r_chk.branches["VK5_1W"].status == "active"
        print(f"\nRound-trip verification OK: {saved}")
        if not args.apply:
            print("DRY-RUN complete (working campaign.json NOT modified).")
        return 0
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())

