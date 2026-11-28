"""tools/apply_doe561_stage2_prep.py — подготовка рабочего проекта ПВХ к 2-му этапу.

Идемпотентно применяет в ``project_campaigns/Разработка рецептов для изделий из ПВХ/campaign.json``:
  1. Резервная копия ``campaign.json.bak_before_stage2`` (если ещё не создана);
  2. Мягкое исключение выброса ``#48 ThermalStability = 3000.0`` (сырое число в Y сохраняется);
  3. Подтверждённые по 5-fold CV трансформации Output Warping:
     - ``ThermalStability`` -> ``log``
     - ``Opacity`` -> ``logit(lo=0.0, hi=100.0)``
     - ``SurfaceQuality`` -> ``yeo_johnson``
  4. Проектный гейт измеримости ``SurfaceQuality >= 3.5`` (автоматически переводит
     ``SurfaceQuality`` на ``training_scope="history"``).

Без флага ``--apply`` работает в режиме dry-run (в памяти, без записи на диск).
"""
from __future__ import annotations

import argparse
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.apps import campaign_state as cst

DEFAULT_PROJECTS_ROOT = ROOT / "project_campaigns"
DEFAULT_PROJECT_NAME = "Разработка рецептов для изделий из ПВХ"
OUTLIER_48_REASON = (
    "выброс 3000 (предел прибора / 2-е макс. 1540; мягкое исключение этапа 2)"
)
PROPS_CHECK = ("ThermalStability", "Opacity", "SurfaceQuality")


def main() -> int:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--apply", action="store_true",
                    help="Записать изменения в рабочий campaign.json (иначе dry-run)")
    ap.add_argument("--root", default=str(DEFAULT_PROJECTS_ROOT))
    ap.add_argument("--project", default=DEFAULT_PROJECT_NAME)
    args = ap.parse_args()

    root = Path(args.root)
    name = args.project
    proj_dir = root / name
    src_json = proj_dir / "campaign.json"
    bak_json = proj_dir / "campaign.json.bak_before_stage2"
    if not src_json.exists():
        raise FileNotFoundError(f"Не найден файл проекта: {src_json}")

    draft = cst.load_campaign_draft(root, name)
    runner = cst.load_campaign(root, name)

    cv_before = {
        r["property"]: r
        for r in runner.surrogate_cv_report(list(PROPS_CHECK), n_splits=5, seed=0)
    }

    val48 = runner.points[47].Y.get("ThermalStability")
    if val48 != 3000.0:
        raise RuntimeError(f"Ожидалось #48 ThermalStability == 3000.0, фактически: {val48!r}")

    out_excl = runner.exclude_response(
        47, "ThermalStability", OUTLIER_48_REASON, refit=False)
    t1 = runner.set_response_transform("ThermalStability", "log", refit=False)
    t2 = runner.set_response_transform("Opacity", "logit", lo=0.0, hi=100.0, refit=False)
    t3 = runner.set_response_transform("SurfaceQuality", "yeo_johnson", refit=False)
    gate = runner.set_project_gate("SurfaceQuality", 3.5, "ge")
    runner.fit_surrogates()

    print("Mode:", "APPLY" if args.apply else "DRY-RUN (in-memory only)")
    print("Excluded #48:", out_excl)
    print("Transforms:", t1["after"], t2["after"], t3["after"])
    print("Project gate:", gate)

    if args.apply:
        if not bak_json.exists():
            shutil.copy2(src_json, bak_json)
            print("Backup created:", bak_json)
        else:
            print("Backup already exists:", bak_json)
        saved = cst.save_campaign(runner, root, name, draft=draft)
        print("Saved:", saved)
        check_runner = cst.load_campaign(root, name)
        assert check_runner.points[47].Y["ThermalStability"] == 3000.0
        assert len(check_runner.excluded_responses_report()) == 1
        assert check_runner.project_gate() == {
            "response": "SurfaceQuality", "threshold": 3.5, "direction": "ge"}
        assert check_runner.response_transforms() == {
            "ThermalStability": {"kind": "log"},
            "Opacity": {"kind": "logit", "lo": 0.0, "hi": 100.0},
            "SurfaceQuality": {"kind": "yeo_johnson"},
        }
        assert (cst.load_campaign_draft(root, name) is not None) == (draft is not None)
    else:
        check_runner = runner

    cv_after = {
        r["property"]: r
        for r in check_runner.surrogate_cv_report(list(PROPS_CHECK), n_splits=5, seed=0)
    }
    print("\n5-fold CV (seed=0) BEFORE -> AFTER:")
    for p in PROPS_CHECK:
        b, a = cv_before[p], cv_after[p]
        print(
            f"  {p:18s}: n {b['n']}->{a['n']}, "
            f"R2 {b['r2']:+.4f}->{a['r2']:+.4f}, "
            f"RMSE {b['rmse']:.3f}->{a['rmse']:.3f}, "
            f"NLPD {b['nlpd']:.3f}->{a['nlpd']:.3f}, "
            f"cov95 {b['cov95']:.3f}->{a['cov95']:.3f}"
        )

    y_sq = check_runner.Y[:, check_runner.prop_index["SurfaceQuality"]]
    p_feas = check_runner.project_feasibility_fn()(check_runner.X)
    pass_m = y_sq >= 3.5
    acc = float(np.mean((p_feas >= 0.5) == pass_m))
    print(
        f"\nProject gate SurfaceQuality >= 3.5: "
        f"pass={int(pass_m.sum())}/{len(pass_m)}, in-sample acc={acc:.3f}"
    )
    print(
        "training_scopes(history):",
        [k for k, v in check_runner.training_scopes().items() if v == "history"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
