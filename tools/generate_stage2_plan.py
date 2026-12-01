"""tools/generate_stage2_plan.py — генерация 1-й петли добора 2-го этапа (VK5_1T + VK5_1W).

Read-only по отношению к campaign.json (база точек не меняется до лабораторных
измерений). Строит по N точек добора на каждую ветку через Constrained qMC-EI +
Kriging Believer + M8-argmax (последняя точка каждой ветки), присваивает
сквозные номера опытов начиная с len(points)+1 (71..90), проверяет попадание в
субобласти и дискретную сетку уровней, экспортирует Excel-план и JSON координат.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.apps import campaign_state as cst
from src.apps import campaign_ui as ui
from src.optimize.desirability import Desirability

DEFAULT_PROJECTS_ROOT = ROOT / "project_campaigns"
DEFAULT_PROJECT_NAME = "Разработка рецептов для изделий из ПВХ"
DEFAULT_OUT_XLSX = ROOT / "DOE 561" / "DOE_561_Stage2_Loop1_Plan.xlsx"
DEFAULT_OUT_JSON = ROOT / "DOE 561" / "DOE_561_Stage2_Loop1_coords.json"

COMPONENT_LABELS = {
    "PVC_67": "ПВХ 67",
    "PVC_71": "ПВХ 71",
    "DINP": "ДИНФ",
    "Chalk_1T": "МЕЛ_1T",
    "Chalk_95T": "МЕЛ_95T",
    "CPE_135A": "CPE 135A",
    "PBNK_3355": "ПБНК 3355",
    "PMPlus_8": "PMPlus 8",
    "DL_531": "DL 531",
    "DL_60": "DL 60",
    "AKLUB_K_435": "AKLUB K435",
    "OPE": "OPE",
    "PF711": "PF711",
    "PF711LB": "PF711LB",
    "SBM_55": "SBM 55",
    "TiO2_BLR895": "TiO2 BLR895",
    "UV_CSFCP": "UV CSFCP",
    "SA_1860": "SA 1860",
}


def predict_branch_summary(r, bid: str, X: np.ndarray) -> List[Dict[str, Any]]:
    br = r.branches[bid]
    des = Desirability(br.goal)
    means = {p: np.asarray(r.surrogates[p].predict(X).mean, float) for p in br.goal}
    stds = {p: np.asarray(r.surrogates[p].predict(X).std, float) for p in br.goal}
    d_ind = des.individual(means)
    d_all = des.overall(means)
    out: List[Dict[str, Any]] = []
    for i in range(len(X)):
        row: Dict[str, Any] = {
            "d_overall_pred": float(d_all[i]),
            "SQ_pred": float(means["SurfaceQuality"][i]),
            "TS_pred": float(means["ThermalStability"][i]),
            "UV_pred": float(means["UVResistance"][i]),
            "Opacity_pred": float(means["Opacity"][i]),
            "Modulus_pred": float(means["ModulusOfElasticity"][i]),
            "d_min_prop": min(br.goal.keys(), key=lambda p: float(d_ind[p][i])),
            "d_min_val": min(float(d_ind[p][i]) for p in br.goal),
            "TS_std": float(stds["ThermalStability"][i]),
        }
        if "ColorStrength" in means:
            row["CS_pred"] = float(means["ColorStrength"][i])
            row["SW_pred"] = float(means["StressWhitening"][i])
        if "WI_CIE" in means:
            row["WI_pred"] = float(means["WI_CIE"][i])
        out.append(row)
    return out


def verify_batch(r, bid: str, X: np.ndarray) -> None:
    pb = r.current_schema.process_block()
    br = r.branches[bid]
    sums = X[:, :r.q].sum(axis=1)
    assert np.allclose(sums, 1.0, atol=1e-6), f"{bid}: mixture sum != 1: {sums}"
    proc_real = pb.from_code(X[:, r.q:])
    for ax, (lo, hi) in (br.region_bounds or {}).items():
        if ax in pb.names:
            j = pb.names.index(ax)
            vals = proc_real[:, j]
            assert np.all((vals >= lo - 1e-6) & (vals <= hi + 1e-6)), (
                f"{bid}: {ax} out of [{lo}, {hi}]: {vals}"
            )
    snapped = r.snap_process_axes(X)
    off = np.abs(snapped - X).max(axis=1)
    assert np.all(off <= 1e-7), f"{bid}: points off process_levels grid: {off}"
    for i in range(len(X)):
        for k in range(i + 1, len(X)):
            dist = float(np.linalg.norm(X[i] - X[k]))
            assert dist > 1e-5, f"{bid}: duplicate points {i} and {k} (dist={dist})"


def _update_sheet_inplace(ws, rows: List[Dict[str, Any]], *, match_by_exp_no: bool = False) -> None:
    """Обновить значения ячеек существующего листа Excel in-place, сохраняя все
    стили, ширины, объединения, настройки печати и дополнительные столбцы."""
    headers = [ws.cell(1, c).value for c in range(1, ws.max_column + 1)]
    col_map: Dict[Any, List[int]] = {}
    for c_idx, h in enumerate(headers, start=1):
        if h is not None:
            col_map.setdefault(h, []).append(c_idx)

    if match_by_exp_no:
        by_no: Dict[str, Dict[str, Any]] = {}
        for row in rows:
            key = row.get("№ опыта")
            if key is not None:
                by_no[str(key)] = row
        for r_idx in range(2, ws.max_row + 1):
            cell_no = ws.cell(r_idx, 1).value
            if cell_no is None:
                continue
            row = by_no.get(str(cell_no))
            if row is None:
                continue
            for k, val in row.items():
                if k == "№ опыта":
                    continue
                for c_idx in col_map.get(k, ()):
                    ws.cell(r_idx, c_idx).value = (
                        None if (isinstance(val, float) and np.isnan(val)) else val
                    )
    else:
        for i, row in enumerate(rows, start=2):
            for k, val in row.items():
                for c_idx in col_map.get(k, ()):
                    ws.cell(i, c_idx).value = (
                        None if (isinstance(val, float) and np.isnan(val)) else val
                    )


def build_excel(
    r,
    batches: Dict[str, np.ndarray],
    preds: Dict[str, List[Dict[str, Any]]],
    *,
    batch_kg: float,
    out_xlsx: Path,
    preserve_existing: bool = True,
) -> None:
    import openpyxl
    mix_names = list(r.current_schema.mixture_names)
    proc_names = list(r.current_schema.process_names)
    props = list(r.property_names)
    start_num = len(r.points) + 1

    plan_rows: List[Dict[str, Any]] = []
    weigh_batch_rows: List[Dict[str, Any]] = []
    phr_rows: List[Dict[str, Any]] = []
    resp_rows: List[Dict[str, Any]] = []
    cons_rows: List[Dict[str, Any]] = []
    all_X_list: List[np.ndarray] = []

    exp_no = start_num
    for bid, X in batches.items():
        br = r.branches[bid]
        X_real = ui.process_code_to_real(r, X)
        all_X_list.append(X)

        weigh_batch_rows.append({
            "№ опыта": f"Ветка {bid} «{br.name}» — {len(X)} оп. (замес {batch_kg:g} кг)"
        })
        resp_rows.append({"№ опыта": f"Ветка {bid} «{br.name}» — {len(X)} оп."})

        for i in range(len(X)):
            role = "exploit (x*)" if i == len(X) - 1 else f"qMC-EI #{i + 1}"
            pr = preds[bid][i]
            phr_vec = r.phr_spec.fractions_to_phr(X[i, :r.q])

            row_plan: Dict[str, Any] = {"№ опыта": exp_no, "Ветка": bid, "Роль": role}
            for j, cn in enumerate(mix_names):
                row_plan[cn] = round(float(X[i, j]), 5)
            for j, pn in enumerate(proc_names):
                row_plan[pn] = round(float(X_real[i, r.q + j]), 2)
            row_plan["d_overall (прогноз)"] = round(pr["d_overall_pred"], 4)
            row_plan["SQ (прогноз)"] = round(pr["SQ_pred"], 2)
            row_plan["TS (прогноз)"] = round(pr["TS_pred"], 1)
            row_plan["UV (прогноз)"] = round(pr["UV_pred"], 2)
            row_plan["Opacity (прогноз)"] = round(pr["Opacity_pred"], 2)
            row_plan["Modulus (прогноз)"] = round(pr["Modulus_pred"], 1)
            row_plan["Слабое звено"] = f"{pr['d_min_prop']} ({pr['d_min_val']:.2f})"
            plan_rows.append(row_plan)

            row_w: Dict[str, Any] = {"№ опыта": exp_no, "Ветка": bid, "Роль": role}
            for j, pn in enumerate(proc_names):
                row_w[pn] = round(float(X_real[i, r.q + j]), 1)
            for j, cn in enumerate(mix_names):
                lbl = COMPONENT_LABELS.get(cn, cn)
                row_w[lbl] = round(float(X[i, j]) * batch_kg, 4)
            row_w["Σ (кг)"] = round(float(X[i, :r.q].sum()) * batch_kg, 4)
            weigh_batch_rows.append(row_w)

            row_phr: Dict[str, Any] = {"№ опыта": exp_no, "Ветка": bid, "Роль": role}
            for j, pn in enumerate(proc_names):
                row_phr[pn] = round(float(X_real[i, r.q + j]), 1)
            for j, cn in enumerate(mix_names):
                row_phr[cn] = round(float(phr_vec[j]), 3)
            row_phr["Σ phr"] = round(float(np.sum(phr_vec)), 2)
            phr_rows.append(row_phr)

            row_r: Dict[str, Any] = {
                "№ опыта": exp_no,
                "Ветка": bid,
                "Технолог / Блок": "",
                "run_date (ковариата)": "",
            }
            for p in props:
                row_r[f"{p} (lab)"] = np.nan
            row_r[ui.MISSING_REASON_COL] = ""
            resp_rows.append(row_r)

            row_c: Dict[str, Any] = {"№ опыта": str(exp_no), "Ветка": bid}
            for j, cn in enumerate(mix_names):
                row_c[f"{cn} (кг)"] = round(float(X[i, j]) * batch_kg, 4)
            row_c["Σ (кг)"] = round(float(X[i, :r.q].sum()) * batch_kg, 4)
            cons_rows.append(row_c)

            exp_no += 1

        weigh_batch_rows.append({"№ опыта": f"Итого по {bid}: {len(X)} оп."})
        resp_rows.append({"№ опыта": f"Итого по {bid}: {len(X)} оп."})

    X_all = np.vstack(all_X_list)
    total_c: Dict[str, Any] = {"№ опыта": "Итого на план", "Ветка": "ALL"}
    for j, cn in enumerate(mix_names):
        total_c[f"{cn} (кг)"] = round(float(X_all[:, j].sum()) * batch_kg, 4)
    total_c["Σ (кг)"] = round(float(X_all[:, :r.q].sum()) * batch_kg, 4)
    cons_rows.append(total_c)

    gpp_eff = ui.batch_grams_per_phr(r.phr_spec, batch_kg)
    delta_phr = (
        float(r.weighing_step_g) / float(gpp_eff)
        if float(getattr(r, "weighing_step_g", 0.0) or 0.0) > 0 and gpp_eff > 0
        else 0.001
    )
    weigh_detail_df = ui.seed_weighing_dataframe(
        r, r.phr_spec, X_all, delta_phr, grams_per_phr=gpp_eff
    )

    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    if preserve_existing and out_xlsx.exists():
        wb = openpyxl.load_workbook(out_xlsx)
        if "План добора" in wb.sheetnames:
            _update_sheet_inplace(wb["План добора"], plan_rows, match_by_exp_no=True)
        if "Наряд (навеска кг)" in wb.sheetnames:
            _update_sheet_inplace(wb["Наряд (навеска кг)"], weigh_batch_rows, match_by_exp_no=True)
        if "Рецепты (phr)" in wb.sheetnames:
            _update_sheet_inplace(wb["Рецепты (phr)"], phr_rows, match_by_exp_no=True)
        if "Расход сырья" in wb.sheetnames:
            _update_sheet_inplace(wb["Расход сырья"], cons_rows, match_by_exp_no=True)
        if "Навеска" in wb.sheetnames and not weigh_detail_df.empty:
            _update_sheet_inplace(
                wb["Навеска"], weigh_detail_df.to_dict(orient="records"), match_by_exp_no=False
            )
        # Лист «Отклики» не трогаем — там пользовательское форматирование,
        # объединения и дублирующие столбцы «№ опыта» (71..90 без изменений).
        wb.save(out_xlsx)
        return

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as xw:
        pd.DataFrame(plan_rows).to_excel(xw, sheet_name="План добора", index=False)
        pd.DataFrame(weigh_batch_rows).to_excel(xw, sheet_name="Наряд (навеска кг)", index=False)
        pd.DataFrame(phr_rows).to_excel(xw, sheet_name="Рецепты (phr)", index=False)
        pd.DataFrame(resp_rows).to_excel(xw, sheet_name="Отклики", index=False)
        pd.DataFrame(cons_rows).to_excel(xw, sheet_name="Расход сырья", index=False)
        if not weigh_detail_df.empty:
            weigh_detail_df.to_excel(xw, sheet_name="Навеска", index=False)


def main() -> int:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-per-branch", type=int, default=10)
    ap.add_argument("--n-candidates", type=int, default=1500)
    ap.add_argument("--batch-kg", type=float, default=10.0)
    ap.add_argument("--seed-t", type=int, default=20261)
    ap.add_argument("--seed-w", type=int, default=20262)
    ap.add_argument("--root", default=str(DEFAULT_PROJECTS_ROOT))
    ap.add_argument("--project", default=DEFAULT_PROJECT_NAME)
    ap.add_argument("--out-xlsx", default=str(DEFAULT_OUT_XLSX))
    ap.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    args = ap.parse_args()

    r = cst.load_campaign(Path(args.root), args.project)
    n_base = len(r.points)
    print(f"Loaded campaign: points={n_base}, branches={list(r.branches.keys())}")
    assert set(r.branches.keys()) >= {"VK5_1T", "VK5_1W"}, (
        f"Expected VK5_1T and VK5_1W, got {list(r.branches.keys())}"
    )

    batches: Dict[str, np.ndarray] = {}
    preds: Dict[str, List[Dict[str, Any]]] = {}
    seeds = {"VK5_1T": args.seed_t, "VK5_1W": args.seed_w}

    for bid in ("VK5_1T", "VK5_1W"):
        print(f"\nProposing {args.n_per_branch} points for {bid} (qMC-EI + x*)...", flush=True)
        X = np.asarray(
            r.propose_points(
                bid,
                n_points=args.n_per_branch,
                n_candidates=args.n_candidates,
                seed=seeds[bid],
                acquisition="qmc_ei",
            ),
            float,
        )
        assert X.shape == (args.n_per_branch, r.dim), f"Unexpected shape {X.shape}"
        verify_batch(r, bid, X)
        batches[bid] = X
        preds[bid] = predict_branch_summary(r, bid, X)

    out_xlsx = Path(args.out_xlsx)
    build_excel(r, batches, preds, batch_kg=args.batch_kg, out_xlsx=out_xlsx)

    out_json = Path(args.out_json)
    pb = r.current_schema.process_block()
    payload = {
        "project": args.project,
        "schema_version": int(r.current_schema_version),
        "n_base_before": int(n_base),
        "start_experiment_no": int(n_base + 1),
        "batch_kg": float(args.batch_kg),
        "mixture_names": list(r.current_schema.mixture_names),
        "process_names": list(r.current_schema.process_names),
        "process_bounds": {
            nm: [float(pb.lower[j]), float(pb.upper[j])]
            for j, nm in enumerate(pb.names)
        },
        "branches": {},
    }
    cur_no = n_base + 1
    for bid in ("VK5_1T", "VK5_1W"):
        X = batches[bid]
        nos = list(range(cur_no, cur_no + len(X)))
        cur_no += len(X)
        payload["branches"][bid] = {
            "experiment_numbers": nos,
            "seed": seeds[bid],
            "X_code": X.tolist(),
            "X_real": ui.process_code_to_real(r, X).tolist(),
        }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    cur_no = n_base + 1
    for bid in ("VK5_1T", "VK5_1W"):
        X = batches[bid]
        X_real = ui.process_code_to_real(r, X)
        print(f"\n=== {bid} (опыты #{cur_no}..#{cur_no + len(X) - 1}) ===")
        print(
            "  №  | Роль       | PVC67/71  | DINP | Chalk1T/95T | CPE  | TiO2 | "
            "Tp/Th/Tm/Hz       | d_pred | SQ   | TS    | UV   | Weakest"
        )
        for i in range(len(X)):
            phr = r.phr_spec.fractions_to_phr(X[i, :r.q])
            p = preds[bid][i]
            role = "exploit*" if i == len(X) - 1 else f"qMC-EI#{i+1}"
            mix = {nm: float(phr[j]) for j, nm in enumerate(r.current_schema.mixture_names)}
            pr_real = {nm: float(X_real[i, r.q + j]) for j, nm in enumerate(r.current_schema.process_names)}
            print(
                f"  #{cur_no:2d} | {role:10s} | "
                f"{mix['PVC_67']:4.0f}/{mix['PVC_71']:4.0f} | {mix['DINP']:4.1f} | "
                f"{mix['Chalk_1T']:5.1f}/{mix['Chalk_95T']:5.1f} | {mix['CPE_135A']:4.1f} | "
                f"{mix['TiO2_BLR895']:4.1f} | "
                f"{pr_real['T_plast']:3.0f}/{pr_real['T_head']:3.0f}/{pr_real['T_mix']:3.0f}/{pr_real['rotor_Hz']:2.0f} | "
                f"{p['d_overall_pred']:6.3f} | {p['SQ_pred']:4.2f} | {p['TS_pred']:5.0f} | "
                f"{p['UV_pred']:4.1f} | {p['d_min_prop']}({p['d_min_val']:.2f})"
            )
            cur_no += 1

    print(f"\nExcel saved: {out_xlsx}")
    print(f"Coords JSON: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

