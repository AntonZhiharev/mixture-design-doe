"""tools/update_cross_section_and_loop2.py — обновление CrossSection (#71–#90) и целей петли 2.

Применяет переделанные после чистки нагара фильеры измерения из
``DOE 561/Cross_section_71-90.xlsx`` по знаковой формуле выпуклости профиля:

    signed_crown (%) = 100 * (h_center - (h_right + h_left) / 2) / h_center

По умолчанию (dry-run) работает на временной копии.
С флагом ``--apply``:
  1. Создаёт бэкапы ``DOE_561_Stage2_Loop1_Plan.xlsx``, ``Cross_section_71-90.xlsx``
     и ``campaign.json``.
  2. Дописывает в ``Cross_section_71-90.xlsx`` расчётные колонки ``signed_crown, %``
     и ``асимметрия право/лево, %`` (контроль перекоса/нагара фильеры).
  3. Обновляет колонку ``CrossSection (lab)`` в ``DOE_561_Stage2_Loop1_Plan.xlsx`` (#71–#90).
  4. Обновляет ``CrossSection`` в ``campaign.json`` для точек #71–#90 (индексы 70..89),
     обновляет цель ``CrossSection`` в обеих ветках ``VK5_1T`` и ``VK5_1W`` на
     ``target_range(low=-20, target_low=-3, target_high=+3, high=+40, weight=1.5)``,
     переобучает суррогаты и пересчитывает рекорды ``d_best``.
"""
from __future__ import annotations

import argparse
import datetime as dt
import shutil
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import openpyxl

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.apps import campaign_state as cst
from src.apps.campaign import CampaignController
from src.optimize.desirability import DesirabilitySpec


DEFAULT_PROJECTS_ROOT = ROOT / "project_campaigns"
DEFAULT_PROJECT_NAME = "Разработка рецептов для изделий из ПВХ"
DEFAULT_CS_XLSX = ROOT / "DOE 561" / "Cross_section_71-90.xlsx"
DEFAULT_LOOP1_XLSX = ROOT / "DOE 561" / "DOE_561_Stage2_Loop1_Plan.xlsx"

CS_GOAL_SPEC = DesirabilitySpec(
    kind="target_range",
    low=-20.0,
    target_low=-3.0,
    target_high=3.0,
    high=40.0,
    weight=1.5,
)


def read_cross_section_measurements(cs_xlsx: Path) -> Dict[int, Dict[str, float]]:
    """Прочитать сырые толщины (середина, право, лево) и вычислить signed_crown + asymmetry."""
    wb = openpyxl.load_workbook(cs_xlsx, data_only=True)
    try:
        ws = wb.active
        out: Dict[int, Dict[str, float]] = {}
        for r in range(2, ws.max_row + 1):
            no = ws.cell(r, 1).value
            if not (isinstance(no, (int, float)) and not isinstance(no, bool)):
                continue
            eid = int(no)
            hc = float(ws.cell(r, 2).value)
            hr = float(ws.cell(r, 3).value)
            hl = float(ws.cell(r, 4).value)
            h_edge = 0.5 * (hr + hl)
            h_mean = (hc + hr + hl) / 3.0
            signed_crown = 100.0 * (hc - h_edge) / hc
            excel_abs = 100.0 * (abs(hc - hr) + abs(hc - hl)) / (2.0 * hc)
            asym = 100.0 * abs(hr - hl) / h_mean
            out[eid] = {
                "hc": hc,
                "hR": hr,
                "hL": hl,
                "signed_crown": round(signed_crown, 2),
                "excel_abs": round(excel_abs, 2),
                "asym_pct": round(asym, 2),
            }
        expected = list(range(71, 91))
        if sorted(out.keys()) != expected:
            raise ValueError(
                f"Ожидались опыты 71..90 в {cs_xlsx.name}, найдено: {sorted(out.keys())}"
            )
        return out
    finally:
        wb.close()


def enrich_cs_workbook(cs_xlsx: Path) -> None:
    """Добавить в Cross_section_71-90.xlsx формулы signed_crown (%) и асимметрии (%)."""
    wb = openpyxl.load_workbook(cs_xlsx)
    ws = wb.active
    ws.cell(1, 6).value = "signed_crown, %"
    ws.cell(1, 7).value = "асимметрия право/лево, %"
    for r in range(2, ws.max_row + 1):
        no = ws.cell(r, 1).value
        if isinstance(no, (int, float)) and not isinstance(no, bool):
            ws.cell(r, 6).value = f"=((B{r}-(C{r}+D{r})/2)/B{r})*100"
            ws.cell(r, 6).number_format = "0.00"
            ws.cell(r, 7).value = f"=(ABS(C{r}-D{r})/AVERAGE(B{r}:D{r}))*100"
            ws.cell(r, 7).number_format = "0.00"
    wb.save(cs_xlsx)
    wb.close()


def update_loop1_excel(loop1_xlsx: Path, crown_by_no: Dict[int, float]) -> int:
    """Обновить колонку CrossSection (lab) на листе «Отклики» в плане петли 1."""
    wb = openpyxl.load_workbook(loop1_xlsx)
    ws = wb["Отклики"]
    hdr = [ws.cell(1, c).value for c in range(1, ws.max_column + 1)]
    c_cs = hdr.index("CrossSection (lab)") + 1
    updated = 0
    for r in range(2, ws.max_row + 1):
        no = ws.cell(r, 1).value
        if isinstance(no, (int, float)) and not isinstance(no, bool):
            eid = int(no)
            if eid in crown_by_no:
                ws.cell(r, c_cs).value = round(float(crown_by_no[eid]), 2)
                updated += 1
    wb.save(loop1_xlsx)
    wb.close()
    return updated


def apply_cross_section_update(
    r,
    crown_by_no: Dict[int, float],
    *,
    cs_spec: DesirabilitySpec = CS_GOAL_SPEC,
) -> Tuple[int, Dict[str, Tuple[float, int | None]]]:
    """Обновить CrossSection точек #71..#90 и цель веток VK5_1T / VK5_1W."""
    ctrl = CampaignController(r)
    n_changed = 0
    for eid in sorted(crown_by_no):
        idx = eid - 1
        val = float(crown_by_no[eid])
        pt = r.points[idx]
        old = pt.Y.get("CrossSection")
        pt.Y["CrossSection"] = val
        # Если ранее была причина пропуска — снимаем
        reasons = dict(pt.origin_tag.get("missing_reasons", {}) or {})
        if "CrossSection" in reasons:
            reasons.pop("CrossSection", None)
            if reasons:
                pt.origin_tag["missing_reasons"] = reasons
            else:
                pt.origin_tag.pop("missing_reasons", None)
        if old != val:
            n_changed += 1

    # Один раз переобучаем суррогаты после пакетной правки всех 20 точек
    r.fit_surrogates()

    rescore_info: Dict[str, Tuple[float, int | None]] = {}
    for bid in ("VK5_1T", "VK5_1W"):
        r.branches[bid].goal["CrossSection"] = cs_spec
        ctrl._rescore(bid)
        br = r.branches[bid]
        rescore_info[bid] = (
            float(br.d_best),
            None if br.best_point_index is None else int(br.best_point_index) + 1,
        )
    return n_changed, rescore_info


def main() -> int:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--apply", action="store_true",
                    help="Сохранить изменения в Excel и campaign.json (иначе dry-run).")
    ap.add_argument("--weight", type=float, default=1.5,
                    help="Вес цели CrossSection (по умолчанию 1.5).")
    ap.add_argument("--root", default=str(DEFAULT_PROJECTS_ROOT))
    ap.add_argument("--project", default=DEFAULT_PROJECT_NAME)
    ap.add_argument("--cs-xlsx", default=str(DEFAULT_CS_XLSX))
    ap.add_argument("--loop1-xlsx", default=str(DEFAULT_LOOP1_XLSX))
    args = ap.parse_args()

    cs_xlsx = Path(args.cs_xlsx)
    loop1_xlsx = Path(args.loop1_xlsx)
    projects_root = Path(args.root)
    project_name = args.project

    meas = read_cross_section_measurements(cs_xlsx)
    crown_by_no = {k: v["signed_crown"] for k, v in meas.items()}
    cs_spec = DesirabilitySpec(
        kind="target_range",
        low=-20.0,
        target_low=-3.0,
        target_high=3.0,
        high=40.0,
        weight=float(args.weight),
    )

    tmp_ctx = None if args.apply else tempfile.TemporaryDirectory()
    work_root = projects_root if args.apply else Path(tmp_ctx.name)
    work_cs = cs_xlsx if args.apply else Path(tmp_ctx.name) / cs_xlsx.name
    work_l1 = loop1_xlsx if args.apply else Path(tmp_ctx.name) / loop1_xlsx.name

    try:
        if tmp_ctx is not None:
            shutil.copytree(projects_root / project_name, work_root / project_name)
            shutil.copy2(cs_xlsx, work_cs)
            shutil.copy2(loop1_xlsx, work_l1)
        else:
            today = dt.date.today().isoformat()
            for src_f, tag in (
                (cs_xlsx, f"backup_before_signed_crown_{today}"),
                (loop1_xlsx, f"backup_before_new_CrossSection_{today}"),
            ):
                bak = src_f.with_name(f"{src_f.stem}.{tag}{src_f.suffix}")
                if not bak.exists():
                    shutil.copy2(src_f, bak)
                    print(f"Backup created: {bak}")
            proj_json = projects_root / project_name / "campaign.json"
            bak_json = proj_json.with_name("campaign.json.bak_before_new_CrossSection")
            if not bak_json.exists():
                shutil.copy2(proj_json, bak_json)
                print(f"Backup created: {bak_json}")

        print(f"MODE: {'APPLY' if args.apply else 'DRY-RUN'}")
        enrich_cs_workbook(work_cs)
        n_xl = update_loop1_excel(work_l1, crown_by_no)
        print(f"Excel updated: Cross_section_71-90 (+2 cols), Loop1_Plan CrossSection rows={n_xl}")

        draft = cst.load_campaign_draft(work_root, project_name)
        r = cst.load_campaign(work_root, project_name)
        n_ch, rescore_info = apply_cross_section_update(r, crown_by_no, cs_spec=cs_spec)
        print(f"Campaign points updated: {n_ch}/20")
        for bid, (db, bpt) in rescore_info.items():
            print(f"  {bid}: d_best={db:.4f} (best pt #{bpt})")

        cv_cs = r.surrogate_cv_report(["CrossSection"], n_splits=5, seed=0)[0]
        print(
            f"CrossSection 5-fold CV (n={cv_cs['n']}): "
            f"R2={cv_cs['r2']:+.4f}, RMSE={cv_cs['rmse']:.2f}%, cov95={cv_cs['cov95']:.3f}"
        )

        saved = cst.save_campaign(r, work_root, project_name, draft=draft)
        r_chk = cst.load_campaign(work_root, project_name)
        assert len(r_chk.points) == 90
        assert abs(float(r_chk.points[87].Y["CrossSection"]) - crown_by_no[88]) < 1e-6
        assert r_chk.branches["VK5_1T"].goal["CrossSection"].kind == "target_range"
        assert r_chk.branches["VK5_1W"].goal["CrossSection"].kind == "target_range"
        print(f"Round-trip OK: {saved}")
        return 0
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())

