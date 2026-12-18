"""tools/generate_stage2_loop2_plan.py — генерация 2-й петли добора 2-го этапа (VK5_1T + VK5_1W).

Read-only по отношению к ``campaign.json`` (база точек не меняется до лабораторных
измерений). Строит по N точек добора на каждую ветку через Constrained qMC-EI +
Kriging Believer + M8-argmax (автоматом, включая новую ось ``ChalkAddStage ∈ {0, 1}``
и ценовую ногу ``price = ₽/кг × ρ``), присваивает сквозные номера опытов начиная с
``len(points) + 1`` (91..110), проверяет попадание в субобласти и дискретную сетку
уровней, экспортирует Excel-план ``DOE_561_Stage2_Loop2_Plan.xlsx`` и JSON координат
``DOE_561_Stage2_Loop2_coords.json``.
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
DEFAULT_OUT_XLSX = ROOT / "DOE 561" / "DOE_561_Stage2_Loop2_Plan.xlsx"
DEFAULT_OUT_JSON = ROOT / "DOE 561" / "DOE_561_Stage2_Loop2_coords.json"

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

CHALK_STAGE_LABELS = {
    0: "0 — в начале со всеми",
    1: "1 — после пластификатора (~110 °C)",
}


def predict_branch_summary(r, bid: str, X: np.ndarray) -> List[Dict[str, Any]]:
    br = r.branches[bid]
    specs = dict(br.goal)
    means = {p: np.asarray(r.surrogates[p].predict(X).mean, float) for p in br.goal}
    stds = {p: np.asarray(r.surrogates[p].predict(X).std, float) for p in br.goal}

    p_vec = np.asarray(r.project_price_vector(), dtype=float)
    pc = (X[:, :r.q] @ p_vec) if p_vec.size else np.full(len(X), np.nan)
    rho_m = np.asarray(r.surrogates["rho"].predict(X).mean, float)
    price_m3 = pc * rho_m

    cfg = (getattr(r, "_branch_cost", {}) or {}).get(bid)
    if cfg is not None:
        cname = str(cfg.get("cost_name", "price"))
        specs[cname] = cfg["cost_spec"]
        means[cname] = price_m3

    des = Desirability(specs)
    d_ind = des.individual(means)
    d_all = des.overall(means)

    out: List[Dict[str, Any]] = []
    for i in range(len(X)):
        row: Dict[str, Any] = {
            "d_overall_pred": float(d_all[i]),
            "HR_pred": float(means["HeatResistance"][i]),
            "Mod_pred": float(means["ModulusOfElasticity"][i]),
            "TS_pred": float(means["ThermalStability"][i]),
            "UV_pred": float(means["UVResistance"][i]),
            "Opacity_pred": float(means["Opacity"][i]),
            "MT_pred": float(means["MinimumThickness"][i]),
            "CSec_pred": float(means["CrossSection"][i]),
            "SQ_pred": float(means["SurfaceQuality"][i]),
            "price_kg": float(pc[i]),
            "rho_pred": float(rho_m[i]),
            "price_m3_pred": float(price_m3[i]),
            "d_min_prop": min(specs.keys(), key=lambda p: float(d_ind[p][i])),
            "d_min_val": min(float(d_ind[p][i]) for p in specs),
            "HR_std": float(stds["HeatResistance"][i]),
        }
        if "ColorStrength" in means:
            row["CS_pred"] = float(means["ColorStrength"][i])
            row["SW_pred"] = float(means["StressWhitening"][i])
        if "WI_CIE" in means:
            row["WI_pred"] = float(means["WI_CIE"][i])
            row["YI_pred"] = float(means["YI_E313"][i])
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


def _build_plan_row(exp_no, bid, role, X_row, X_real_row, mix_names, proc_names, pr, q):
    row: Dict[str, Any] = {"№ опыта": exp_no, "Ветка": bid, "Роль": role}
    for j, cn in enumerate(mix_names):
        row[cn] = round(float(X_row[j]), 5)
    for j, pn in enumerate(proc_names):
        v_p = float(X_real_row[q + j])
        row[pn] = int(round(v_p)) if pn == "ChalkAddStage" else round(v_p, 2)
    row["d_overall (прогноз)"] = round(pr["d_overall_pred"], 4)
    row["Цена состава (₽/кг)"] = round(pr["price_kg"], 2)
    row["Цена изд. (₽/м³ прогн.)"] = round(pr["price_m3_pred"], 0)
    row["HR (прогноз)"] = round(pr["HR_pred"], 2)
    row["Modulus (прогноз)"] = round(pr["Mod_pred"], 1)
    row["TS (прогноз)"] = round(pr["TS_pred"], 1)
    row["UV (прогноз)"] = round(pr["UV_pred"], 2)
    row["Opacity (прогноз)"] = round(pr["Opacity_pred"], 2)
    row["MinThick (прогноз)"] = round(pr["MT_pred"], 2)
    row["CrossSec (прогноз)"] = round(pr["CSec_pred"], 2)
    row["CS (прогноз)"] = round(pr["CS_pred"], 2) if "CS_pred" in pr else np.nan
    row["SW (прогноз)"] = round(pr["SW_pred"], 2) if "SW_pred" in pr else np.nan
    row["WI (прогноз)"] = round(pr["WI_pred"], 2) if "WI_pred" in pr else np.nan
    row["YI (прогноз)"] = round(pr["YI_pred"], 2) if "YI_pred" in pr else np.nan
    row["Слабое звено"] = f"{pr['d_min_prop']} ({pr['d_min_val']:.2f})"
    return row


def _style_loop2_workbook(out_xlsx: Path) -> None:
    """Оформить книгу Excel для удобной работы и печати в лаборатории."""
    import openpyxl
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    wb = openpyxl.load_workbook(out_xlsx)

    thin = Side(style="thin", color="BFBFBF")
    med = Side(style="medium", color="7F7F7F")
    border_cell = Border(left=thin, right=thin, top=thin, bottom=thin)
    border_hdr = Border(left=thin, right=thin, top=med, bottom=med)

    fill_hdr = PatternFill("solid", fgColor="D9E1F2")
    fill_banner = PatternFill("solid", fgColor="E2EFDA")
    fill_total = PatternFill("solid", fgColor="F2F2F2")
    fill_price = PatternFill("solid", fgColor="FFF2CC")
    fill_stage1 = PatternFill("solid", fgColor="FCE4D6")
    fill_exploit = PatternFill("solid", fgColor="E9EDF4")

    align_hdr = Alignment(horizontal="center", vertical="center", wrap_text=True)
    align_left = Alignment(horizontal="left", vertical="center")
    align_center = Alignment(horizontal="center", vertical="center")

    for sh_name in wb.sheetnames:
        ws = wb[sh_name]
        is_naryad = sh_name == "Наряд (навеска кг)"
        is_resp = sh_name == "Отклики"
        is_plan = sh_name == "План добора"
        sz = 12 if is_naryad else 11
        f_hdr = Font(name="Calibri", size=sz, bold=True)
        f_row = Font(name="Calibri", size=sz)
        f_bold = Font(name="Calibri", size=sz, bold=True)

        ws.row_dimensions[1].height = 38 if (is_naryad or is_resp) else 30
        headers = [ws.cell(1, c).value for c in range(1, ws.max_column + 1)]
        for c in range(1, ws.max_column + 1):
            cell = ws.cell(1, c)
            if is_resp and isinstance(cell.value, str) and cell.value.startswith("№ опыта ("):
                cell.value = "№ опыта"
                headers[c - 1] = "№ опыта"
            cell.font = f_hdr
            cell.fill = fill_hdr
            cell.alignment = align_hdr
            cell.border = border_hdr

        stage_col = next(
            (i for i, h in enumerate(headers, 1) if h in ("ChalkAddStage", "Ввод мела")),
            None,
        )

        for r_i in range(2, ws.max_row + 1):
            v1 = ws.cell(r_i, 1).value
            v3 = ws.cell(r_i, 3).value if ws.max_column >= 3 else None
            is_banner = isinstance(v1, str) and v1.startswith("Ветка ")
            is_total = isinstance(v1, str) and v1.startswith("Итого")
            is_price = isinstance(v1, str) and "Цена" in v1
            is_exploit = isinstance(v3, str) and "exploit" in v3
            ws.row_dimensions[r_i].height = 20 if is_naryad else 18

            if is_banner or (is_total and (is_naryad or is_resp)):
                ws.merge_cells(
                    start_row=r_i, start_column=1, end_row=r_i, end_column=ws.max_column
                )
                for c in range(1, ws.max_column + 1):
                    cell = ws.cell(r_i, c)
                    cell.font = f_bold
                    cell.fill = fill_banner if is_banner else fill_total
                    cell.alignment = align_left
                    cell.border = border_cell
                continue

            for c in range(1, ws.max_column + 1):
                cell = ws.cell(r_i, c)
                cell.font = f_bold if (is_total or is_price or is_exploit) else f_row
                cell.border = border_cell
                if is_price:
                    cell.fill = fill_price
                elif is_total:
                    cell.fill = fill_total
                elif is_exploit:
                    cell.fill = fill_exploit
                if c in (1, 2) or headers[c - 1] in ("№ опыта", "Ветка", "ChalkAddStage"):
                    cell.alignment = align_center

            if stage_col is not None and not (is_price or is_total):
                sc_cell = ws.cell(r_i, stage_col)
                sv = sc_cell.value
                if sv == 1 or (isinstance(sv, str) and sv.startswith("1 ")):
                    sc_cell.fill = fill_stage1
                    sc_cell.font = f_bold

        for c in range(1, ws.max_column + 1):
            h_txt = str(headers[c - 1] or "")
            max_len = max((len(p) for p in h_txt.split()), default=6)
            max_len = max(max_len, min(len(h_txt), 16))
            for r_i in range(2, min(ws.max_row + 1, 60)):
                v1 = ws.cell(r_i, 1).value
                if isinstance(v1, str) and (v1.startswith("Ветка ") or v1.startswith("Итого")):
                    continue
                val = ws.cell(r_i, c).value
                if val is not None:
                    s = f"{val:.4f}" if isinstance(val, float) else str(val)
                    max_len = max(max_len, min(len(s), 36))
            w = max(8.0, min(max_len + (4 if is_naryad else 3), 36.0))
            if h_txt == "№ опыта":
                w = max(w, 10.0)
            elif h_txt == "не измерено — причина":
                w = 34.0
            ws.column_dimensions[get_column_letter(c)].width = w

        ws.freeze_panes = "D2" if (is_plan or is_naryad or sh_name == "Рецепты (phr)") else "C2"
        ws.page_setup.orientation = ws.ORIENTATION_LANDSCAPE
        ws.page_setup.paperSize = ws.PAPERSIZE_A4
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.page_setup.fitToWidth = 1
        ws.page_setup.fitToHeight = 0 if sh_name == "Навеска" else 1
        ws.print_title_rows = "1:1"

    wb.save(out_xlsx)
    wb.close()


def build_excel(
    r,
    batches: Dict[str, np.ndarray],
    preds: Dict[str, List[Dict[str, Any]]],
    *,
    batch_kg: float,
    out_xlsx: Path,
) -> None:
    mix_names = list(r.current_schema.mixture_names)
    proc_names = list(r.current_schema.process_names)
    props = list(r.property_names)
    prices = dict(getattr(r, "component_prices", {}) or {})
    start_num = len(r.points) + 1

    plan_rows: List[Dict[str, Any]] = []
    weigh_batch_rows: List[Dict[str, Any]] = []
    phr_rows: List[Dict[str, Any]] = []
    resp_rows: List[Dict[str, Any]] = []
    cons_rows: List[Dict[str, Any]] = []
    all_X_list: List[np.ndarray] = []

    price_row: Dict[str, Any] = {"№ опыта": "Цена, руб/кг", "Ветка": "", "Роль": ""}
    for cn in mix_names:
        price_row[cn] = None if cn == "SBM_55" else round(float(prices.get(cn, 0.0)), 2)
    plan_rows.append(price_row)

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

            plan_rows.append(
                _build_plan_row(exp_no, bid, role, X[i], X_real[i], mix_names, proc_names, pr, r.q)
            )

            row_w: Dict[str, Any] = {"№ опыта": exp_no, "Ветка": bid, "Роль": role}
            for j, pn in enumerate(proc_names):
                v_p = float(X_real[i, r.q + j])
                if pn == "ChalkAddStage":
                    row_w["Ввод мела"] = CHALK_STAGE_LABELS.get(int(round(v_p)), str(v_p))
                else:
                    row_w[pn] = round(v_p, 1)
            for j, cn in enumerate(mix_names):
                lbl = COMPONENT_LABELS.get(cn, cn)
                row_w[lbl] = round(float(X[i, j]) * batch_kg, 4)
            row_w["Σ (кг)"] = round(float(X[i, :r.q].sum()) * batch_kg, 4)
            row_w["Сырьё (₽/замес)"] = round(pr["price_kg"] * batch_kg, 1)
            weigh_batch_rows.append(row_w)

            row_phr: Dict[str, Any] = {"№ опыта": exp_no, "Ветка": bid, "Роль": role}
            for j, pn in enumerate(proc_names):
                v_p = float(X_real[i, r.q + j])
                row_phr[pn] = int(round(v_p)) if pn == "ChalkAddStage" else round(v_p, 1)
            for j, cn in enumerate(mix_names):
                row_phr[cn] = round(float(phr_vec[j]), 3)
            row_phr["Σ phr"] = round(float(np.sum(phr_vec)), 2)
            row_phr["Цена (₽/кг)"] = round(pr["price_kg"], 2)
            phr_rows.append(row_phr)

            row_r: Dict[str, Any] = {
                "№ опыта": exp_no,
                "Ветка": bid,
                "Технолог / Блок": "",
                "ChalkAddStage": int(round(float(X_real[i, r.q + proc_names.index("ChalkAddStage")]))),
            }
            for idx_p, p in enumerate(props):
                if idx_p in (10, 22, 32):
                    row_r[f"№ опыта ({idx_p})"] = exp_no
                row_r[f"{p} (lab)"] = np.nan
            row_r[ui.MISSING_REASON_COL] = ""
            resp_rows.append(row_r)

            row_c: Dict[str, Any] = {"№ опыта": str(exp_no), "Ветка": bid}
            for j, cn in enumerate(mix_names):
                row_c[f"{cn} (кг)"] = round(float(X[i, j]) * batch_kg, 4)
            row_c["Σ (кг)"] = round(float(X[i, :r.q].sum()) * batch_kg, 4)
            row_c["Сырьё (₽)"] = round(pr["price_kg"] * batch_kg, 1)
            cons_rows.append(row_c)
            exp_no += 1

        weigh_batch_rows.append({"№ опыта": f"Итого по {bid}: {len(X)} оп."})
        resp_rows.append({"№ опыта": f"Итого по {bid}: {len(X)} оп."})

    X_all = np.vstack(all_X_list)
    total_c: Dict[str, Any] = {"№ опыта": "Итого на план", "Ветка": "ALL"}
    for j, cn in enumerate(mix_names):
        total_c[f"{cn} (кг)"] = round(float(X_all[:, j].sum()) * batch_kg, 4)
    total_c["Σ (кг)"] = round(float(X_all[:, :r.q].sum()) * batch_kg, 4)
    p_vec = np.asarray(r.project_price_vector(), dtype=float)
    total_c["Сырьё (₽)"] = round(float(np.sum((X_all[:, :r.q] @ p_vec) * batch_kg)), 1) if p_vec.size else np.nan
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
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as xw:
        pd.DataFrame(plan_rows).to_excel(xw, sheet_name="План добора", index=False)
        pd.DataFrame(weigh_batch_rows).to_excel(xw, sheet_name="Наряд (навеска кг)", index=False)
        pd.DataFrame(phr_rows).to_excel(xw, sheet_name="Рецепты (phr)", index=False)
        pd.DataFrame(resp_rows).to_excel(xw, sheet_name="Отклики", index=False)
        pd.DataFrame(cons_rows).to_excel(xw, sheet_name="Расход сырья", index=False)
        if not weigh_detail_df.empty:
            weigh_detail_df.to_excel(xw, sheet_name="Навеска", index=False)
    _style_loop2_workbook(out_xlsx)



def main() -> int:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-per-branch", type=int, default=10)
    ap.add_argument("--n-candidates", type=int, default=4000)
    ap.add_argument("--batch-kg", type=float, default=10.0)
    ap.add_argument("--seed-t", type=int, default=20271)
    ap.add_argument("--seed-w", type=int, default=20272)
    ap.add_argument("--root", default=str(DEFAULT_PROJECTS_ROOT))
    ap.add_argument("--project", default=DEFAULT_PROJECT_NAME)
    ap.add_argument("--out-xlsx", default=str(DEFAULT_OUT_XLSX))
    ap.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    args = ap.parse_args()

    r = cst.load_campaign(Path(args.root), args.project)
    n_base = len(r.points)
    print(f"Loaded campaign: points={n_base}, schema v{r.current_schema_version}, "
          f"proc={r.current_schema.process_names}")
    assert set(r.branches.keys()) >= {"VK5_1T", "VK5_1W"}

    batches: Dict[str, np.ndarray] = {}
    preds: Dict[str, List[Dict[str, Any]]] = {}
    seeds = {"VK5_1T": args.seed_t, "VK5_1W": args.seed_w}

    for bid in ("VK5_1T", "VK5_1W"):
        print(f"\nProposing {args.n_per_branch} points for {bid} (auto qMC-EI + x*)...", flush=True)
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
        if bid == "VK5_1T":
            print(
                "  №   | Роль       | PVC67/71 | DINP | Chalk1T/95T | CPE | PBNK | TiO2 | "
                "Tp/Th/Stg | d_pred | CSec% |  HR  |  CS  |  SW  | Opac |  TS  |  UV  | ₽/м³    | Weakest"
            )
        else:
            print(
                "  №   | Роль       | PVC67/71 | DINP | Chalk1T/95T | CPE | PBNK | TiO2 | "
                "Tp/Th/Stg | d_pred | CSec% |  HR  |  WI  |  YI  | Opac |  TS  |  UV  | ₽/м³    | Weakest"
            )
        for i in range(len(X)):
            phr = r.phr_spec.fractions_to_phr(X[i, :r.q])
            p = preds[bid][i]
            role = "exploit*" if i == len(X) - 1 else f"qMC-EI#{i+1}"
            mix = {nm: float(phr[j]) for j, nm in enumerate(r.current_schema.mixture_names)}
            pr_r = {nm: float(X_real[i, r.q + j]) for j, nm in enumerate(r.current_schema.process_names)}
            stg = int(round(pr_r["ChalkAddStage"]))
            m1, m2 = (p["CS_pred"], p["SW_pred"]) if bid == "VK5_1T" else (p["WI_pred"], p["YI_pred"])
            print(
                f"  #{cur_no:3d} | {role:10s} | "
                f"{mix['PVC_67']:3.0f}/{mix['PVC_71']:3.0f}  | {mix['DINP']:4.1f} | "
                f"{mix['Chalk_1T']:5.1f}/{mix['Chalk_95T']:5.1f} | {mix['CPE_135A']:3.1f} | "
                f"{mix['PBNK_3355']:4.1f} | {mix['TiO2_BLR895']:4.2f} | "
                f"{pr_r['T_plast']:3.0f}/{pr_r['T_head']:3.0f}/{stg} | "
                f"{p['d_overall_pred']:6.3f} | {p['CSec_pred']:+5.1f} | {p['HR_pred']:4.1f} | {m1:4.1f} | {m2:4.1f} | "
                f"{p['Opacity_pred']:4.1f} | {p['TS_pred']:4.0f} | {p['UV_pred']:4.1f} | "
                f"{p['price_m3_pred']:7,.0f} | {p['d_min_prop']}({p['d_min_val']:.2f})"
            )
            cur_no += 1

    print(f"\nExcel saved: {out_xlsx}")
    print(f"Coords JSON: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

