"""tools/setup_stage2_vk51_branches.py — настройка 2-го этапа (ВК5.1Т и ВК5.1W).

Идемпотентно готовит рабочий проект ПВХ к 1-й петле 2-го этапа:
  1. Расширяет глобальные границы процесса: T_head -> [140, 195], T_plast -> [165, 195].
  2. Обновляет дискретные уровни process-осей (T_head/T_plast: [175, 185, 190, 195]).
  3. Мягко исключает выброс #18 UVResistance = 50.12 (SQ=2.5).
  4. Довключает CV-подтверждённый Output Warping (Gelation, StaticAngleOfRepose,
     UVResistance, Gloss60, Gloss85).
  5. Создаёт/обновляет две продуктовые ветки с субобластью температур [185, 195]
     и бюджетом по 10 опытов: VK5_1T (цветная кромка) и VK5_1W (белая кромка).
  6. Печатает превью оптимумов x*, прогнозов mean ± std, d_i и binding_report.

Без --apply — dry-run; с --apply — бэкап и запись в campaign.json.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import warnings
from pathlib import Path
from typing import Dict

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.apps import campaign_state as cst
from src.optimize.desirability import DesirabilitySpec

DEFAULT_PROJECTS_ROOT = ROOT / "project_campaigns"
DEFAULT_PROJECT_NAME = "Разработка рецептов для изделий из ПВХ"
OUTLIER_18_UV_REASON = (
    "выброс 50.12 при браке поверхности SQ=2.5 (2-е макс. 27.34; мягкое исключение этапа 2)"
)


def build_goals() -> Dict[str, Dict[str, DesirabilitySpec]]:
    goal_T = {
        "ColorUniformity":      DesirabilitySpec("max", low=2.5, high=4.0, weight=1.0),
        "SurfaceQuality":       DesirabilitySpec("max", low=2.0, high=4.0, weight=2.0),
        "ThermalStability":     DesirabilitySpec("max", low=300.0, high=1200.0, weight=1.5),
        "MinimumThickness":     DesirabilitySpec("min", low=1.0, high=2.2, weight=2.0),
        "Gloss60":              DesirabilitySpec("min", low=16.0, high=25.0, weight=0.5),
        "HeatResistance":       DesirabilitySpec("max", low=68.0, high=80.0, weight=2.0),
        "Opacity":              DesirabilitySpec("max", low=70.0, high=85.0, weight=2.0),
        "StressWhitening":      DesirabilitySpec("min", low=10.0, high=45.0, weight=2.0),
        "SlotDieExtrusion":     DesirabilitySpec("max", low=0.0, high=4.2, weight=2.0),
        "ModulusOfElasticity":  DesirabilitySpec(
            "target_range", low=1200.0, target_low=2100.0, target_high=2600.0,
            high=3500.0, weight=2.0),
        "UVResistance":         DesirabilitySpec("min", low=7.0, high=28.0, weight=2.0),
        "ThermalShrinkage":     DesirabilitySpec("min", low=1.0, high=25.0, weight=1.5),
        "ColorStrength":        DesirabilitySpec("max", low=20.0, high=90.0, weight=2.0),
        "DieMeltTemp_C":        DesirabilitySpec("min", low=190.0, high=215.0, weight=1.5),
        "BarrelMeltTemp_C":     DesirabilitySpec("min", low=190.0, high=220.0, weight=1.5),
        "YI_E313":              DesirabilitySpec("min", low=3.0, high=6.5, weight=1.0),
    }

    goal_B = {
        "ColorUniformity":      DesirabilitySpec("max", low=2.5, high=4.0, weight=1.0),
        "SurfaceQuality":       DesirabilitySpec("max", low=2.0, high=4.0, weight=2.0),
        "ThermalStability":     DesirabilitySpec("max", low=300.0, high=1200.0, weight=1.5),
        "MinimumThickness":     DesirabilitySpec("min", low=1.0, high=2.2, weight=2.0),
        "Gloss60":              DesirabilitySpec("min", low=16.0, high=25.0, weight=0.5),
        "HeatResistance":       DesirabilitySpec("max", low=68.0, high=80.0, weight=2.0),
        "Opacity":              DesirabilitySpec("max", low=75.0, high=95.0, weight=2.0),
        "SlotDieExtrusion":     DesirabilitySpec("max", low=0.0, high=4.2, weight=2.0),
        "ModulusOfElasticity":  DesirabilitySpec(
            "target_range", low=1200.0, target_low=2100.0, target_high=2600.0,
            high=3500.0, weight=2.0),
        "UVResistance":         DesirabilitySpec("min", low=5.0, high=25.0, weight=2.0),
        "ThermalShrinkage":     DesirabilitySpec("min", low=1.0, high=25.0, weight=1.5),
        "DieMeltTemp_C":        DesirabilitySpec("min", low=190.0, high=215.0, weight=1.5),
        "BarrelMeltTemp_C":     DesirabilitySpec("min", low=190.0, high=220.0, weight=1.5),
        "YI_E313":              DesirabilitySpec("min", low=2.0, high=6.5, weight=1.5),
        "WI_CIE":               DesirabilitySpec("max", low=60.0, high=77.0, weight=2.0),
    }
    return {"VK5_1T": goal_T, "VK5_1W": goal_B}


def apply_to_runner(r, *, run_cv: bool = True) -> None:
    pb_now = r.current_schema.process_block()
    mb_now = r.current_schema.mixture_block()
    deltas = {}
    for ax, target_hi in (("T_head", 195.0), ("T_plast", 195.0)):
        j = pb_now.names.index(ax)
        lo_now, hi_now = float(pb_now.lower[j]), float(pb_now.upper[j])
        if hi_now < target_hi - 1e-9:
            deltas[ax] = (lo_now, target_hi)
    # Разрешить SBM_55 = 0.0 (отдельный SBM_55 убираем, т.к. уже в составе PF711)
    if "SBM_55" in mb_now.names:
        j_sbm = mb_now.names.index("SBM_55")
        if float(mb_now.lower[j_sbm]) > 1e-12:
            deltas["SBM_55"] = (0.0, float(mb_now.upper[j_sbm]))
    if deltas:
        mv = r.move_region(deltas, intent="stage2_flow_185_195_no_sbm55")
        print(f"move_region: {mv.move_type} | deltas={deltas} | active_points={len(r._migrated_points())}")
    else:
        print(f"move_region: already covers 195 °C and SBM_55=0 | active_points={len(r._migrated_points())}")

    # Фиксируем SBM_55 = 0.0 в phr_spec (v2 FIXED node) — сохраняет все остальные phr-правила
    if r.phr_spec is not None:
        PhrSpec = type(r.phr_spec)
        sdicts = r.phr_spec.to_dicts()
        changed_spec = False
        for node_d in sdicts.get("nodes", []):
            if node_d.get("name") == "SBM_55":
                if node_d.get("role") != "FIXED" or float(node_d.get("value", -1.0)) != 0.0:
                    node_d.clear()
                    node_d.update({"name": "SBM_55", "role": "FIXED", "value": 0.0})
                    changed_spec = True
        if changed_spec:
            r.set_phr_spec(PhrSpec.from_dicts(sdicts))
            print("phr_spec: SBM_55 fixed to 0.0 phr")
        else:
            print("phr_spec: SBM_55 already fixed to 0.0 phr")

    r.set_process_levels({
        "T_plast": [175.0, 185.0, 190.0, 195.0],
        "T_head": [175.0, 185.0, 190.0, 195.0],
        "T_mix": [95.0, 110.0, 125.0],
        "rotor_Hz": [40.0, 60.0],
    })
    print("process_levels:", r.process_levels)

    val18 = r.points[17].Y.get("UVResistance")
    print(f"Point #18 UVResistance={val18}, SQ={r.points[17].Y.get('SurfaceQuality')}")
    r.exclude_response(17, "UVResistance", OUTLIER_18_UV_REASON, refit=False)

    for prop, kind in (
        ("Gelation", "log"),
        ("StaticAngleOfRepose", "log"),
        ("UVResistance", "yeo_johnson"),
        ("Gloss60", "log"),
        ("Gloss85", "log"),
    ):
        r.set_response_transform(prop, kind, refit=False)

    print("Refitting surrogates...", flush=True)
    r.fit_surrogates()
    print("Surrogates fitted:", len(r.surrogates), flush=True)

    if run_cv:
        cv_props = [
            "UVResistance", "Gelation", "StaticAngleOfRepose",
            "Gloss60", "Gloss85", "ThermalStability", "Opacity", "SurfaceQuality",
        ]
        cv_rep = r.surrogate_cv_report(cv_props, n_splits=5, seed=0)
        print("\n=== 5-fold CV (seed=0) после обновлений ===")
        for row in cv_rep:
            print(
                f"  {row['property']:20s} ({row['y_transform']:11s}, n={row['n']:2d}): "
                f"R2={row['r2']:+.4f}, RMSE={row['rmse']:.3f}, "
                f"NLPD={row['nlpd']:.3f}, cov95={row['cov95']:.3f}"
            )

    goals = build_goals()
    reg_flow = {
        "T_head": (185.0, 195.0),
        "T_plast": (185.0, 195.0),
        "T_mix": (110.0, 110.0),
        "rotor_Hz": (60.0, 60.0),
    }
    meta = {
        "VK5_1T": (
            "ВК5.1Т (Цветная кромка 0.4–1 мм)",
            "Универсальный рецепт для цветной кромки 0.4–1 мм. Этап 2, петля 1 (T_head/T_plast 185–195 °C, T_mix=110 °C, rotor_Hz=60 Гц, SBM_55=0).",
            ["кромка", "цветная", "0.4-1мм", "ВК5.1Т"],
        ),
        "VK5_1W": (
            "ВК5.1W (Белая кромка 0.4–1 мм)",
            "Универсальный рецепт для белой кромки 0.4–1 мм. Этап 2, петля 1 (T_head/T_plast 185–195 °C, T_mix=110 °C, rotor_Hz=60 Гц, SBM_55=0).",
            ["кромка", "белая", "0.4-1мм", "ВК5.1W"],
        ),
    }

    # Удалить прежний id VK5_1B (заменён на VK5_1W), если он остался в проекте
    if "VK5_1B" in r.branches:
        del r.branches["VK5_1B"]
        for d in (
            getattr(r, "_branch_cost", None),
            getattr(r, "_branch_chance", None),
            getattr(r, "_branch_gate", None),
        ):
            if isinstance(d, dict):
                d.pop("VK5_1B", None)

    for bid in ("VK5_1T", "VK5_1W"):
        bname, bdesc, btags = meta[bid]
        if bid in r.branches:
            br = r.branches[bid]
            br.goal = dict(goals[bid])
            br.budget = 10
            br.satisfy_at = 0.90
            r.update_branch_meta(bid, name=bname, description=bdesc, tags=btags)
            r.set_branch_region(bid, reg_flow)
        else:
            r.add_branch(
                bname, goals[bid], budget=10, satisfy_at=0.90,
                branch_id=bid, description=bdesc, tags=btags,
                region_bounds=reg_flow,
            )



def print_branch_previews(r) -> None:
    pb = r.current_schema.process_block()
    for bid in ("VK5_1T", "VK5_1W"):
        print(f"\nOptimizing {bid}...", flush=True)
        res = r.optimize_xbest(bid, n_candidates=2500, refine_iters=250, n_starts=5)
        br = r.branches[bid]
        print(f"\n================ {bid}: {br.name} ================")
        print(f"Predicted d_overall = {res.d_overall:.4f}")
        xb = np.asarray(res.x, float)
        mix_phr = r.phr_spec.fractions_to_phr(xb[:r.q])
        proc_real = pb.from_code(xb[r.q:])
        print("Рецепт x* (phr):")
        for nm, val in zip(r.current_schema.mixture_names, mix_phr):
            print(f"  {nm:14s}: {val:7.2f} phr")
        print("Процесс x*:")
        for nm, val in zip(r.current_schema.process_names, proc_real):
            print(f"  {nm:14s}: {val:7.1f}")
        print("\nПрогноз по целевым свойствам в x* (mean ± std, d_i):")
        for prop in br.goal:
            pred = r.surrogates[prop].predict(xb[None, :])
            mu_v, sd_v = float(pred.mean[0]), float(pred.std[0])
            di = float(res.d_individual[prop])
            print(f"  {prop:22s}: {mu_v:8.2f} ± {sd_v:6.2f} | d={di:.3f}")
        if getattr(res, "binding_report", None):
            print("Binding report:", res.binding_report)


def main() -> int:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--apply", action="store_true",
                    help="Сохранить изменения в campaign.json (иначе dry-run)")
    ap.add_argument("--skip-cv", action="store_true",
                    help="Пропустить расчёт 5-fold CV")
    ap.add_argument("--root", default=str(DEFAULT_PROJECTS_ROOT))
    ap.add_argument("--project", default=DEFAULT_PROJECT_NAME)
    args = ap.parse_args()

    root = Path(args.root)
    name = args.project
    proj_dir = root / name
    src_json = proj_dir / "campaign.json"
    bak_json = proj_dir / "campaign.json.bak_before_vk51"

    draft = cst.load_campaign_draft(root, name)
    r = cst.load_campaign(root, name)

    apply_to_runner(r, run_cv=not args.skip_cv)
    print_branch_previews(r)

    if args.apply:
        if not bak_json.exists():
            shutil.copy2(src_json, bak_json)
            print("\nBackup created:", bak_json)
        saved = cst.save_campaign(r, root, name, draft=draft)
        print("Saved:", saved)
        chk = cst.load_campaign(root, name)
        assert set(chk.branches.keys()) >= {"VK5_1T", "VK5_1W"}
        assert "VK5_1B" not in chk.branches
        assert len(chk.excluded_responses_report()) == 2
        assert chk.current_schema.process_block().upper[0] == 195.0
        assert chk.current_schema.process_block().upper[1] == 195.0
        print("Round-trip verification OK.")
    else:
        print("\nDRY-RUN complete (campaign.json NOT modified).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
