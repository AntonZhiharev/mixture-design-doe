"""tools/import_stage2_loop1.py — выравнивание единиц, цены и импорт Stage 2 Loop 1 (71–90).

По умолчанию (dry-run) работает на временной копии проекта и Excel.
С флагом ``--apply`` делает бэкапы, выравнивает 4 колонки на листе «Отклики»,
сохраняет цены сырья (₽/кг), ``cost_exp`` веток и фиксирует 20 опытов в ``campaign.json``.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import openpyxl

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.apps import campaign_state as cst
from src.apps import excel_import as exi
from src.apps.campaign import CampaignController


DEFAULT_PROJECTS_ROOT = ROOT / "project_campaigns"
DEFAULT_PROJECT_NAME = "Разработка рецептов для изделий из ПВХ"
DEFAULT_PLAN_XLSX = ROOT / "DOE 561" / "DOE_561_Stage2_Loop1_Plan.xlsx"
DEFAULT_COORDS_JSON = ROOT / "DOE 561" / "DOE_561_Stage2_Loop1_coords.json"

LABOR_HOURS_PER_POINT = 2.0
LABOR_RATE_RUB_PER_H = 1000.0
LABOR_TAX_MULT = 1.315
COST_EXP_LABOR_RUB = round(
    LABOR_HOURS_PER_POINT * LABOR_RATE_RUB_PER_H * LABOR_TAX_MULT, 2
)  # 2630.0


def read_prices_from_plan(
    plan_xlsx: Path, mixture_names: List[str]
) -> Tuple[Dict[str, float], List[str]]:
    """Прочитать строку «Цена, руб/кг» с листа «План добора» (пустой SBM_55 -> 0.0)."""
    wb = openpyxl.load_workbook(plan_xlsx, data_only=True)
    try:
        ws = wb["План добора"]
        hdr = [ws.cell(1, c).value for c in range(1, ws.max_column + 1)]
        price_row = None
        for r in range(2, ws.max_row + 1):
            v = ws.cell(r, 1).value
            if isinstance(v, str) and "цен" in v.lower():
                price_row = r
                break
        if price_row is None:
            raise ValueError("На листе «План добора» не найдена строка с ценами.")

        prices: Dict[str, float] = {}
        zeroed_missing: List[str] = []
        for nm in mixture_names:
            if nm not in hdr:
                raise KeyError(f"Компонент {nm!r} не найден в заголовке «План добора».")
            raw = ws.cell(price_row, hdr.index(nm) + 1).value
            if raw is None or (isinstance(raw, str) and not raw.strip()):
                if nm == "SBM_55":
                    prices[nm] = 0.0
                    zeroed_missing.append(nm)
                else:
                    raise ValueError(f"Не указана цена {nm!r} в строке {price_row}.")
            else:
                prices[nm] = float(raw)
        return prices, zeroed_missing
    finally:
        wb.close()


def normalize_plan_units(plan_xlsx: Path) -> Dict[str, int]:
    """Идемпотентно выровнять единицы 4 колонок листа «Отклики» в шкалу Stage 1."""
    wb = openpyxl.load_workbook(plan_xlsx)
    ws = wb["Отклики"]
    hdr = [ws.cell(1, c).value for c in range(1, ws.max_column + 1)]
    ci = {h: i + 1 for i, h in enumerate(hdr) if h and h != "№ опыта"}

    exp_rows = [
        r for r in range(2, ws.max_row + 1)
        if isinstance(ws.cell(r, 1).value, (int, float))
        and not isinstance(ws.cell(r, 1).value, bool)
    ]

    counts = {
        "ThermalStability (lab)": 0,
        "ExtruderOutputClear (lab)": 0,
        "rho (lab)": 0,
        "ThermalShrinkage (lab)": 0,
    }

    # 1. ThermalStability: десятичные минуты -> целые секунды
    c = ci["ThermalStability (lab)"]
    vals = [float(ws.cell(r, c).value) for r in exp_rows if ws.cell(r, c).value is not None]
    if vals and max(vals) < 100.0:
        for r in exp_rows:
            v = ws.cell(r, c).value
            if v is not None:
                ws.cell(r, c).value = int(round(float(v) * 60.0))
                counts["ThermalStability (lab)"] += 1

    # 2. ExtruderOutputClear: г/6 мин -> кг/ч
    c = ci["ExtruderOutputClear (lab)"]
    vals = [float(ws.cell(r, c).value) for r in exp_rows if ws.cell(r, c).value is not None]
    if vals and min(vals) > 50.0:
        for r in exp_rows:
            v = ws.cell(r, c).value
            if v is not None:
                ws.cell(r, c).value = round(float(v) / 100.0, 2)
                counts["ExtruderOutputClear (lab)"] += 1

    # 3. rho: г/см³ -> кг/м³
    c = ci["rho (lab)"]
    vals = [float(ws.cell(r, c).value) for r in exp_rows if ws.cell(r, c).value is not None]
    if vals and max(vals) < 10.0:
        for r in exp_rows:
            v = ws.cell(r, c).value
            if v is not None:
                ws.cell(r, c).value = round(float(v) * 1000.0, 1)
                counts["rho (lab)"] += 1

    # 4. ThermalShrinkage: доля с форматом % -> число в %
    c = ci["ThermalShrinkage (lab)"]
    vals = [float(ws.cell(r, c).value) for r in exp_rows if ws.cell(r, c).value is not None]
    has_pct_fmt = any("%" in str(ws.cell(r, c).number_format or "") for r in exp_rows)
    if vals and has_pct_fmt and max(vals) <= 1.0:
        for r in exp_rows:
            v = ws.cell(r, c).value
            if v is not None:
                ws.cell(r, c).value = round(float(v) * 100.0, 2)
                ws.cell(r, c).number_format = "General"
                counts["ThermalShrinkage (lab)"] += 1

    wb.save(plan_xlsx)
    wb.close()
    return counts


def build_stage2_policies(branch_id: str) -> Dict[str, exi.ColumnPolicy]:
    policies: Dict[str, exi.ColumnPolicy] = {
        "Adhesion": exi.ColumnPolicy(
            missing_reason="не измерялось на этапе 2 (петля 1)"),
        "RelativeElongation": exi.ColumnPolicy(
            missing_reason="не измерялось на этапе 2 (петля 1)"),
        "TensileStrength": exi.ColumnPolicy(
            missing_reason="не измерялось на этапе 2 (петля 1)"),
        "TensileStrengthAtBreak": exi.ColumnPolicy(
            missing_reason="не измерялось на этапе 2 (петля 1)"),
        "HeatAgingColorStability": exi.ColumnPolicy(
            missing_reason="не измерялось на этапе 2 (петля 1)"),
        "DieMeltTemp_C": exi.ColumnPolicy(
            missing_reason="не фиксировалось на этапе 2 (петля 1)"),
        "BarrelMeltTemp_C": exi.ColumnPolicy(
            missing_reason="не фиксировалось на этапе 2 (петля 1)"),
        "MixingTime_min": exi.ColumnPolicy(
            missing_reason="не зафиксировано при замесе"),
    }
    if branch_id == "VK5_1W":
        for nm in ("ColorUniformity", "ColorStrength", "StressWhitening"):
            policies[nm] = exi.ColumnPolicy(
                missing_reason="не применимо для белой ветки VK5_1W (без окрашивания)")
    return policies


CV_PROPS = [
    "SurfaceQuality", "ThermalStability", "MinimumThickness", "Gloss60", "Gloss85",
    "HeatResistance", "Opacity", "StressWhitening", "ModulusOfElasticity",
    "UVResistance", "ThermalShrinkage", "CrossSection", "Die_Pressure",
    "ExtruderTorque", "ExtruderOutputClear", "rho", "SlotDieExtrusion",
    "ColorStrength", "WI_CIE", "YI_E313", "Gelation", "StaticAngleOfRepose",
]


def _print_stage2_costs(r) -> None:
    p_vec = np.asarray(r.project_price_vector(), dtype=float)
    print("\n=== Себестоимость опытов Stage 2 ===")
    print("  №  | Ветка  | Состав, ₽/кг | ρ, кг/м³ | Изделие, ₽/м³ | Сырьё 10 кг, ₽")
    for idx in range(70, len(r.points)):
        pt = r.points[idx]
        x_mix = np.asarray(pt.X["MIXTURE"], dtype=float)
        pc = float(x_mix @ p_vec)
        rho_v = float(pt.Y["rho"])
        bid = pt.origin_tag.get("origin", "").replace("branch:", "")
        print(
            f"  #{idx+1:2d} | {bid:6s} | {pc:12.2f} | {rho_v:8.1f} | "
            f"{pc*rho_v:13,.0f} | {10.0*pc:14,.0f}"
        )


def _print_cv_table(r, cv_before: Dict[str, Dict[str, Any]]) -> None:
    print("\n=== 5-fold CV (seed=0): 70 -> 90 точек ===")
    print(
        f"  {'Property':22s} {'tf':11s} | {'n70':>3s} {'R2_70':>8s} {'RMSE_70':>8s} | "
        f"{'n90':>3s} {'R2_90':>8s} {'RMSE_90':>8s} {'cov95':>6s}"
    )
    print("  " + "-" * 86)
    for row in r.surrogate_cv_report(CV_PROPS, n_splits=5, seed=0):
        p = row["property"]
        b = cv_before.get(p)
        s70 = (
            f"{b['n']:3d} {b['r2']:+8.4f} {b['rmse']:8.3f}"
            if b is not None else "  —        —        —"
        )
        print(
            f"  {p:22s} {row['y_transform']:11s} | {s70} | "
            f"{row['n']:3d} {row['r2']:+8.4f} {row['rmse']:8.3f} {row['cov95']:6.3f}"
        )


def run_import(
    projects_root: Path,
    project_name: str,
    plan_xlsx: Path,
    coords_json: Path,
    *,
    apply_changes: bool = False,
    run_cv: bool = True,
    cost_exp: float = COST_EXP_LABOR_RUB,
) -> int:
    warnings.filterwarnings("ignore")
    coords = json.loads(coords_json.read_text(encoding="utf-8"))
    mix_names = list(coords["mixture_names"])
    prices, zeroed = read_prices_from_plan(plan_xlsx, mix_names)

    tmp_ctx = None if apply_changes else tempfile.TemporaryDirectory()
    work_root = projects_root if apply_changes else Path(tmp_ctx.name)
    work_xlsx = plan_xlsx if apply_changes else Path(tmp_ctx.name) / plan_xlsx.name

    try:
        if tmp_ctx is not None:
            shutil.copytree(projects_root / project_name, work_root / project_name)
            shutil.copy2(plan_xlsx, work_xlsx)
        else:
            today = dt.date.today().isoformat()
            xlsx_bak = plan_xlsx.with_name(
                f"{plan_xlsx.stem}.backup_before_units_{today}{plan_xlsx.suffix}"
            )
            if not xlsx_bak.exists():
                shutil.copy2(plan_xlsx, xlsx_bak)
                print(f"Excel backup:    {xlsx_bak}")
            proj_json = projects_root / project_name / "campaign.json"
            json_bak = proj_json.with_name("campaign.json.bak_before_stage2_loop1_import")
            if not json_bak.exists():
                shutil.copy2(proj_json, json_bak)
                print(f"Campaign backup: {json_bak}")

        print(
            f"MODE: {'APPLY (WRITE TO EXCEL & PROJECT)' if apply_changes else 'DRY-RUN (TEMP COPY)'}"
        )

        conv_counts = normalize_plan_units(work_xlsx)
        print("Normalized columns in Excel:", conv_counts)

        draft = cst.load_campaign_draft(work_root, project_name)
        r = cst.load_campaign(work_root, project_name)
        ctrl = CampaignController(r)
        if len(r.points) != 70:
            raise RuntimeError(
                f"Ожидалось 70 точек до импорта Stage 2 Loop 1, найдено {len(r.points)}."
            )

        p_out = ctrl.set_project_prices(prices, apply_to_branches=False)
        print(
            f"Project prices set: {len(p_out['prices_after'])} components "
            f"(SBM_55 -> 0.0: {zeroed})"
        )
        for bid in ("VK5_1T", "VK5_1W"):
            r.branches[bid].cost_exp = float(cost_exp)
        print(
            f"Branch cost_exp = {cost_exp:.2f} RUB/exp "
            f"({LABOR_HOURS_PER_POINT:g}h x {LABOR_RATE_RUB_PER_H:g} x {LABOR_TAX_MULT})"
        )

        cv_before: Dict[str, Dict[str, Any]] = {}
        if run_cv:
            before_list = [p for p in CV_PROPS if p in r.surrogates]
            for row in r.surrogate_cv_report(before_list, n_splits=5, seed=0):
                cv_before[row["property"]] = row

        t0 = time.perf_counter()
        all_expected = [
            int(v)
            for bid in ("VK5_1T", "VK5_1W")
            for v in coords["branches"][bid]["experiment_numbers"]
        ]
        imp_all = exi.import_responses_from_excel(
            work_xlsx, list(r.property_names),
            expected_exp_numbers=all_expected,
            policies=build_stage2_policies("VK5_1T"),
        )
        assert imp_all.exp_numbers == all_expected
        print(
            f"\nExcel import ALL (#{all_expected[0]}..#{all_expected[-1]}): "
            f"matched={len(imp_all.matched_responses)}/{len(r.property_names)}, "
            f"missing_in_excel={imp_all.missing_in_excel}, warnings={imp_all.warnings}"
        )

        pos_by_no = {eid: idx for idx, eid in enumerate(imp_all.exp_numbers)}
        for bid in ("VK5_1T", "VK5_1W"):
            nos = [int(v) for v in coords["branches"][bid]["experiment_numbers"]]
            Xc = np.asarray(coords["branches"][bid]["X_code"], dtype=float)
            idxs = [pos_by_no[eid] for eid in nos]
            Y_b = imp_all.Y[idxs]
            pol_b = build_stage2_policies(bid)
            reasons_b = []
            for idx in idxs:
                row_r = dict(imp_all.missing_reasons[idx])
                if bid == "VK5_1W":
                    for nm in ("ColorUniformity", "ColorStrength", "StressWhitening"):
                        if nm in row_r:
                            row_r[nm] = pol_b[nm].missing_reason
                reasons_b.append(row_r)
            out = ctrl.commit_measured(
                bid, Xc, Y_b, missing_reasons=reasons_b
            )
            print(
                f"commit_measured({bid}): added={out['added']}, status={out['status']}, "
                f"d_best={out['d_best']:.4f}, n_base={out['n_base']}"
            )

        blk_counts: Dict[int, int] = {}
        for p in r.points:
            b = int(p.origin_tag.get("block", 0))
            blk_counts[b] = blk_counts.get(b, 0) + 1
        print(
            f"\nAFTER IMPORT: points={len(r.points)}, "
            f"surrogates={len(r.surrogates)}/{len(r.property_names)}, "
            f"blocks={blk_counts}, time={time.perf_counter() - t0:.2f}s"
        )

        _print_stage2_costs(r)
        if run_cv:
            _print_cv_table(r, cv_before)

        saved = cst.save_campaign(r, work_root, project_name, draft=draft)
        t_rl = time.perf_counter()
        r_chk = cst.load_campaign(work_root, project_name)
        assert len(r_chk.points) == 90
        assert len(r_chk.component_prices) == len(mix_names)
        assert r_chk.branches["VK5_1T"].cost_exp == float(cost_exp)
        assert r_chk.branches["VK5_1W"].cost_exp == float(cost_exp)
        assert "CrossSection" in r_chk.surrogates
        print(f"\nRound-trip OK ({time.perf_counter() - t_rl:.2f}s): saved={saved}")
        if not apply_changes:
            print("DRY-RUN complete (working Excel and campaign.json NOT modified).")
        return 0
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--apply", action="store_true",
                    help="Записать изменения в рабочий Excel и campaign.json.")
    ap.add_argument("--skip-cv", action="store_true",
                    help="Пропустить расчёт 5-fold CV.")
    ap.add_argument("--cost-exp", type=float, default=COST_EXP_LABOR_RUB,
                    help=f"Стоимость опыта ₽ (по умолчанию {COST_EXP_LABOR_RUB:g}).")
    ap.add_argument("--root", default=str(DEFAULT_PROJECTS_ROOT))
    ap.add_argument("--project", default=DEFAULT_PROJECT_NAME)
    ap.add_argument("--plan", default=str(DEFAULT_PLAN_XLSX))
    ap.add_argument("--coords", default=str(DEFAULT_COORDS_JSON))
    args = ap.parse_args()
    return run_import(
        Path(args.root), args.project, Path(args.plan), Path(args.coords),
        apply_changes=args.apply, run_cv=not args.skip_cv, cost_exp=args.cost_exp,
    )


if __name__ == "__main__":
    raise SystemExit(main())

