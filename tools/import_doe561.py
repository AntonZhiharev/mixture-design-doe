"""tools/import_doe561.py — пробная проверка и (--apply) запись DOE_561.xlsx.

По умолчанию (dry-run) работает строго на ВРЕМЕННОЙ КОПИИ проекта, не трогая
рабочий ``campaign.json``, и выводит диагностический отчёт.
Запись в рабочий ``campaign.json`` выполняется только с явным флагом ``--apply``.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.apps import campaign_state as cst
from src.apps.campaign import CampaignController
from src.apps import excel_import as exi
from src.core.schema import ResponseSpec
from src.models.gp_expert import GPExpert


DEFAULT_PROJECTS_ROOT = ROOT / "project_campaigns"
DEFAULT_PROJECT_NAME = "Разработка рецептов для изделий из ПВХ"
DEFAULT_XLSX = ROOT / "DOE 561" / "DOE_561.xlsx"

NEW_RESPONSES = [
    "SlotDieExtrusion", "ColorStrength", "MixingTime_min",
    "DieMeltTemp_C", "BarrelMeltTemp_C", "WI_CIE", "YI_E313",
]

RENAME_MAP = {
    "Время замеса, мин": "MixingTime_min",
    "DieMeltTemperature (C)": "DieMeltTemp_C",
    "BarrelMeltTemperature (C)": "BarrelMeltTemp_C",
}

STAGE1_UNMEASURED = [
    "Adhesion", "RelativeElongation", "TensileStrength",
    "TensileStrengthAtBreak", "HeatAgingColorStability", "CrossSection",
]


def build_policies() -> dict[str, exi.ColumnPolicy]:
    policies: dict[str, exi.ColumnPolicy] = {
        "SlotDieExtrusion": exi.ColumnPolicy(fill_value=0.0),
        "Gloss60": exi.ColumnPolicy(
            missing_reason="низкое качество поверхности / образец не пригоден для измерения блеска"),
        "Gloss85": exi.ColumnPolicy(
            missing_reason="низкое качество поверхности / образец не пригоден для измерения блеска"),
        "ModulusOfElasticity": exi.ColumnPolicy(
            missing_reason="образец не пригоден для измерения"),
        "HeatResistance": exi.ColumnPolicy(
            missing_reason="образец не пригоден для измерения"),
        "ThermalShrinkage": exi.ColumnPolicy(
            missing_reason="образец не пригоден для измерения"),
        "UVResistance": exi.ColumnPolicy(
            missing_reason="образец не пригоден для измерения"),
        "rho": exi.ColumnPolicy(
            missing_reason="образец не пригоден для измерения"),
        "StressWhitening": exi.ColumnPolicy(
            missing_reason="образец разрушился при испытании (изгиб вокруг стержня Ø5 мм)"),
    }
    for nm in STAGE1_UNMEASURED:
        policies[nm] = exi.ColumnPolicy(
            missing_reason="не измерялось на 1-м этапе (низкая температура экструзии)")
    return policies


def _print_diagnostics(runner) -> None:
    blocks_arr = np.asarray(runner.point_blocks(), dtype=int)
    print("\nLOO COMPARISON (blocked vs unblocked) + block F-test:")
    hdr = (f"{'Property':26s} {'n':>3s} {'span':>8s} {'p_blk':>9s} "
           f"{'RMSE_no':>9s} {'RMSE_bl':>9s} {'dRMSE%':>8s} "
           f"{'logp_no':>9s} {'logp_bl':>9s}")
    print(hdr)
    print("-" * len(hdr))
    for name in runner.property_names:
        if name not in runner.surrogates:
            continue
        j = runner.prop_index[name]
        col = runner.Y[:, j]
        mask = np.isfinite(col)
        Xm, ym = runner.X[mask], col[mask]
        gp_bl = runner.surrogates[name]
        gp_no = GPExpert(
            mean_model=runner.gp_mean_model, kernel=runner.gp_kernel,
            seed=runner.seed, n_restarts=runner.n_restarts,
        ).fit(Xm, ym)
        lp_no, e2_no = gp_no.loo_scores()
        lp_bl, e2_bl = gp_bl.loo_scores()
        r_no, r_bl = float(np.sqrt(e2_no.mean())), float(np.sqrt(e2_bl.mean()))
        dr = (r_bl - r_no) / r_no * 100.0 if r_no > 0 else 0.0
        st_b = gp_bl.block_stats_ or {}
        span = float(st_b.get("effect_span", 0.0))
        p_b = float(st_b.get("p_value", float("nan")))
        print(f"{name:26s} {int(mask.sum()):3d} {span:8.3f} {p_b:9.4g} "
              f"{r_no:9.3f} {r_bl:9.3f} {dr:+7.1f}% "
              f"{float(lp_no.mean()):9.3f} {float(lp_bl.mean()):9.3f}")

    j_ts = runner.prop_index["ThermalStability"]
    y_ts = runner.Y[:, j_ts]
    print(f"\nThermalStability: #48={y_ts[47]:.1f}, max={y_ts.max():.1f}, "
          f"2nd_max={np.sort(y_ts)[-2]:.1f}")
    m48 = np.arange(len(y_ts)) != 47
    gp_no48 = GPExpert(
        mean_model=runner.gp_mean_model, kernel=runner.gp_kernel,
        seed=runner.seed, n_restarts=runner.n_restarts,
    ).fit(runner.X[m48], y_ts[m48], blocks=blocks_arr[m48])
    lp_all, e2_all = runner.surrogates["ThermalStability"].loo_scores()
    lp_48, e2_48 = gp_no48.loo_scores()
    print(f"  with #48:    LOO-RMSE={np.sqrt(e2_all.mean()):.1f}, "
          f"LOO-logp={lp_all.mean():.3f}, "
          f"noise={runner.surrogates['ThermalStability'].noise_level:.1f}")
    print(f"  without #48: LOO-RMSE={np.sqrt(e2_48.mean()):.1f}, "
          f"LOO-logp={lp_48.mean():.3f}, noise={gp_no48.noise_level:.1f}")

    sq = runner.Y[:, runner.prop_index["SurfaceQuality"]]
    print("\nPROJECT GATE DIAGNOSTICS (SurfaceQuality):")
    for thr in (3.0, 3.5, 4.0):
        pass_m = sq >= thr
        n_pass = int(pass_m.sum())
        gl_ok = int(np.isfinite(runner.Y[pass_m, runner.prop_index["Gloss60"]]).sum())
        mod_ok = int(np.isfinite(runner.Y[pass_m, runner.prop_index["ModulusOfElasticity"]]).sum())
        rho_ok = int(np.isfinite(runner.Y[pass_m, runner.prop_index["rho"]]).sum())
        runner.set_project_gate("SurfaceQuality", thr, "ge")
        p_feas = runner.project_feasibility_fn()(runner.X)
        acc = float(np.mean((p_feas >= 0.5) == pass_m))
        print(f"  SQ >= {thr:.1f}: n={n_pass}/70 | "
              f"Gloss60={gl_ok}/{n_pass} ({gl_ok / n_pass * 100:.0f}%), "
              f"Modulus={mod_ok}/{n_pass} ({mod_ok / n_pass * 100:.0f}%), "
              f"rho={rho_ok}/{n_pass} ({rho_ok / n_pass * 100:.0f}%) | "
              f"GP gate acc={acc * 100:.1f}%, "
              f"P(feas|pass)={p_feas[pass_m].mean():.2f}, "
              f"P(feas|fail)={p_feas[~pass_m].mean():.2f}")


def run_import(projects_root: Path, project_name: str, xlsx_path: Path, *,
               apply_changes: bool = False) -> None:
    warnings.filterwarnings("ignore")
    tmp_ctx = None if apply_changes else tempfile.TemporaryDirectory()
    work_root = projects_root if apply_changes else Path(tmp_ctx.name)
    if tmp_ctx is not None:
        shutil.copytree(projects_root / project_name, work_root / project_name)

    try:
        runner = cst.load_campaign(work_root, project_name)
        draft = cst.load_campaign_draft(work_root, project_name) or {}
        ctrl = CampaignController(runner)
        seed_X = np.asarray(draft["seed_X"], dtype=float)
        print(f"MODE: {'APPLY (WRITE TO PROJECT)' if apply_changes else 'DRY-RUN (TEMP COPY)'}")
        print(f"BEFORE: points={len(runner.points)}, P={len(runner.property_names)}, "
              f"covs={runner.covariate_names}, n_blocks={runner.n_blocks_start}, "
              f"seed_X={seed_X.shape}")

        ctrl.remove_response("ExtruderOutput")
        runner.set_covariate_names([])
        for nm in NEW_RESPONSES:
            ctrl.add_response(ResponseSpec(name=nm))
        print(f"AFTER SCHEMA: P={len(runner.property_names)}, covs={runner.covariate_names}")

        res = exi.import_responses_from_excel(
            xlsx_path, list(runner.property_names),
            expected_exp_numbers=list(range(1, len(seed_X) + 1)),
            rename_map=RENAME_MAP, policies=build_policies(),
        )
        lbl_runner = [int(v) for v in runner.seed_block_labels(seed_X)]
        ang = res.Y[:, runner.prop_index["StaticAngleOfRepose"]]
        slot = res.Y[:, runner.prop_index["SlotDieExtrusion"]]
        print(f"IMPORT: matched={len(res.matched_responses)}, "
              f"missing_in_excel={res.missing_in_excel}, "
              f"unmatched={res.unmatched_headers}, warnings={res.warnings}")
        print(f"BLOCKS MATCH 100%: {lbl_runner == res.block_values}")
        print(f"StaticAngleOfRepose: {int(np.isfinite(ang).sum())}/70, "
              f"range=[{np.nanmin(ang):.4f}, {np.nanmax(ang):.4f}]")
        print(f"SlotDieExtrusion: {int(np.isfinite(slot).sum())}/70, "
              f"zeros={int((slot == 0.0).sum())}")

        t0 = time.perf_counter()
        out = ctrl.commit_seed(seed_X, res.Y, missing_reasons=res.missing_reasons)
        print(f"COMMIT_SEED: {out}, time={time.perf_counter() - t0:.2f}s")

        cst.save_campaign(runner, work_root, project_name)
        t1 = time.perf_counter()
        r_reload = cst.load_campaign(work_root, project_name)
        print(f"RELOAD: points={len(r_reload.points)}, "
              f"fitted={len(r_reload.surrogates)}/{len(r_reload.property_names)}, "
              f"time={time.perf_counter() - t1:.2f}s")

        if apply_changes:
            print(f"SAVED TO: {work_root / project_name / 'campaign.json'}")
        else:
            _print_diagnostics(runner)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main() -> None:
    ap = argparse.ArgumentParser(description="Импорт DOE_561.xlsx в кампанию ПВХ.")
    ap.add_argument("--apply", action="store_true",
                    help="Записать результат в рабочий campaign.json (иначе dry-run на копии).")
    args = ap.parse_args()
    run_import(DEFAULT_PROJECTS_ROOT, DEFAULT_PROJECT_NAME, DEFAULT_XLSX,
               apply_changes=args.apply)


if __name__ == "__main__":
    main()

