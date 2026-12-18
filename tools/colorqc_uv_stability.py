"""tools/colorqc_uv_stability.py — Расчёт УФ-стабильности из журнала Color QC2.

Назначение:
  1. Распаковать парный журнал измерений ``*.colors`` программы Color QC2
     (CHNspec): «Исходник» и «УФоблученный» для каждого опыта плана DOE 561.
  2. Вычислить колориметрические метрики изменения цвета (D65/10°):
     - ΔYI (ASTM E313, D65/10°, Cx=1.3013, Cz=1.1498) из спектра по весам
       ASTM E308 (Table 5.20 / ГОСТ Р ИСО 11475 Таблица A.3, шаг 10 нм;
       360–390 нм принимаются равными R(400)) — основная метрика для
       ``UVResistance (lab)``;
     - ΔE*ab (CIE76), ΔE00 (CIEDE2000), ΔL*, Δa*, Δb*, ΔWI (CIE Whiteness).
  3. Сохранить подробную сводку в ``DOE_561_УФ_результаты.xlsx`` и при флаге
     ``--update-doe`` сделать бэкап ``DOE_561.xlsx`` и записать ΔYI в колонку
     ``UVResistance (lab)`` листа «Отклики».
"""
import argparse
import datetime as dt
import math
import re
import shutil
from pathlib import Path

import openpyxl
import pandas as pd

from tools.colorqc_colorstrength import decode_colors_file, spectrum_of

# ASTM E308 Table 5.20 / ISO 11475 Table A.3 (D65/10°, 10 nm, bandpass-corrected).
ASTM_E308_D65_10_10NM = {
    360: (0.000, 0.000, 0.000), 370: (0.000, 0.000, 0.000),
    380: (0.000, 0.000, -0.002), 390: (0.008, 0.001, 0.033),
    400: (0.137, 0.014, 0.612), 410: (0.676, 0.069, 3.110),
    420: (1.603, 0.168, 7.627), 430: (2.451, 0.300, 12.095),
    440: (3.418, 0.554, 17.537), 450: (3.699, 0.890, 19.888),
    460: (3.064, 1.290, 17.695), 470: (1.933, 1.838, 13.000),
    480: (0.802, 2.520, 7.699), 490: (0.156, 3.226, 3.938),
    500: (0.039, 4.320, 2.046), 510: (0.347, 5.621, 1.049),
    520: (1.070, 6.907, 0.544), 530: (2.170, 8.059, 0.278),
    540: (3.397, 8.668, 0.122), 550: (4.732, 8.855, 0.035),
    560: (6.070, 8.581, 0.001), 570: (7.311, 7.951, 0.000),
    580: (8.291, 7.106, 0.000), 590: (8.634, 6.004, 0.000),
    600: (8.672, 5.079, 0.000), 610: (7.930, 4.065, 0.000),
    620: (6.446, 2.999, 0.000), 630: (4.669, 2.042, 0.000),
    640: (3.095, 1.290, 0.000), 650: (1.859, 0.746, 0.000),
    660: (1.056, 0.417, 0.000), 670: (0.570, 0.223, 0.000),
    680: (0.274, 0.107, 0.000), 690: (0.121, 0.047, 0.000),
    700: (0.058, 0.023, 0.000), 710: (0.028, 0.011, 0.000),
    720: (0.012, 0.005, 0.000), 730: (0.006, 0.002, 0.000),
    740: (0.003, 0.001, 0.000), 750: (0.001, 0.001, 0.000),
    760: (0.001, 0.000, 0.000), 770: (0.000, 0.000, 0.000),
    780: (0.000, 0.000, 0.000),
}

XN_D65_10, YN_D65_10, ZN_D65_10 = 94.811, 100.000, 107.304
CX_D65_10, CZ_D65_10 = 1.3013, 1.1498


def xyz_from_spectrum(record):
    """Спектр отражения R (%) → (X, Y, Z) по ASTM E308 (D65/10°, 10 нм)."""
    waves, r_pct = spectrum_of(record)
    rmap = dict(zip(waves.astype(int), r_pct / 100.0))
    r400 = rmap[400]
    for w in (360, 370, 380, 390):
        if rmap.get(w, 0.0) <= 0.0:
            rmap[w] = r400
    x_val = sum(rmap[w] * wx for w, (wx, _, _) in ASTM_E308_D65_10_10NM.items())
    y_val = sum(rmap[w] * wy for w, (_, wy, _) in ASTM_E308_D65_10_10NM.items())
    z_val = sum(rmap[w] * wz for w, (_, _, wz) in ASTM_E308_D65_10_10NM.items())
    return float(x_val), float(y_val), float(z_val)


def yi_e313(x_val, y_val, z_val):
    """Индекс желтизны YI по ASTM E313 (D65/10°)."""
    return 100.0 * (CX_D65_10 * x_val - CZ_D65_10 * z_val) / y_val


def wi_and_tint_cie(x_val, y_val, z_val):
    """Индекс белизны WI и оттенок Tint по CIE (ASTM E313 / ISO 11475, D65/10°)."""
    s_n = XN_D65_10 + YN_D65_10 + ZN_D65_10
    xn, yn = XN_D65_10 / s_n, YN_D65_10 / s_n
    s = x_val + y_val + z_val
    x, y = x_val / s, y_val / s
    wi = y_val + 800.0 * (xn - x) + 1700.0 * (yn - y)
    tint = 900.0 * (xn - x) - 650.0 * (yn - y)
    return float(wi), float(tint)


def ciede2000(L1, a1, b1, L2, a2, b2, kL=1.0, kC=1.0, kH=1.0):
    """Цветовое различие ΔE00 по ISO/CIE 11664-6 (CIEDE2000)."""
    C1, C2 = math.hypot(a1, b1), math.hypot(a2, b2)
    Cbar7 = (0.5 * (C1 + C2)) ** 7
    G = 0.5 * (1.0 - math.sqrt(Cbar7 / (Cbar7 + 25.0 ** 7)))
    a1p, a2p = (1.0 + G) * a1, (1.0 + G) * a2
    C1p, C2p = math.hypot(a1p, b1), math.hypot(a2p, b2)
    h1p = math.degrees(math.atan2(b1, a1p)) % 360.0 if C1p != 0.0 else 0.0
    h2p = math.degrees(math.atan2(b2, a2p)) % 360.0 if C2p != 0.0 else 0.0
    dLp, dCp = L2 - L1, C2p - C1p
    if C1p * C2p == 0.0:
        dhp = 0.0
    else:
        dh = h2p - h1p
        dhp = dh if abs(dh) <= 180.0 else (dh - 360.0 if dh > 180.0 else dh + 360.0)
    dHp = 2.0 * math.sqrt(C1p * C2p) * math.sin(math.radians(dhp / 2.0))
    Lbarp, Cbarp = 0.5 * (L1 + L2), 0.5 * (C1p + C2p)
    if C1p * C2p == 0.0:
        hbarp = h1p + h2p
    elif abs(h1p - h2p) <= 180.0:
        hbarp = 0.5 * (h1p + h2p)
    else:
        hbarp = 0.5 * (h1p + h2p + (360.0 if (h1p + h2p) < 360.0 else -360.0))
    T = (
        1.0
        - 0.17 * math.cos(math.radians(hbarp - 30.0))
        + 0.24 * math.cos(math.radians(2.0 * hbarp))
        + 0.32 * math.cos(math.radians(3.0 * hbarp + 6.0))
        - 0.20 * math.cos(math.radians(4.0 * hbarp - 63.0))
    )
    dtheta = 30.0 * math.exp(-(((hbarp - 275.0) / 25.0) ** 2))
    Cbarp7 = Cbarp ** 7
    RC = 2.0 * math.sqrt(Cbarp7 / (Cbarp7 + 25.0 ** 7))
    Lm50_2 = (Lbarp - 50.0) ** 2
    SL = 1.0 + (0.015 * Lm50_2) / math.sqrt(20.0 + Lm50_2)
    SC = 1.0 + 0.045 * Cbarp
    SH = 1.0 + 0.015 * Cbarp * T
    RT = -math.sin(math.radians(2.0 * dtheta)) * RC
    return math.sqrt(
        (dLp / (kL * SL)) ** 2
        + (dCp / (kC * SC)) ** 2
        + (dHp / (kH * SH)) ** 2
        + RT * (dCp / (kC * SC)) * (dHp / (kH * SH))
    )


def parse_uv_pairs(records):
    """Собрать пары {№ опыта: {'orig': rec, 'uv': rec}} и список отброшенных записей."""
    pairs = {}
    ignored = []
    for idx, rec in enumerate(records):
        name = rec["name"]
        m = re.match(r"^\s*(\d+)\s*[-_\s.]*(.*)$", name)
        if not m:
            ignored.append((idx, name, rec.get("created_at", "")))
            continue
        run_id = int(m.group(1))
        rest = m.group(2).lower()
        # Учитываем опечатку «Исодник» (опыт 46)
        if "исход" in rest or "исод" in rest:
            kind = "orig"
        elif "уф" in rest:
            kind = "uv"
        else:
            ignored.append((idx, name, rec.get("created_at", "")))
            continue
        pairs.setdefault(run_id, {})
        if kind in pairs[run_id]:
            raise ValueError(f"Дубликат записи для опыта {run_id} ({kind}): {name!r}")
        pairs[run_id][kind] = rec

    incomplete = [rid for rid, d in pairs.items() if set(d.keys()) != {"orig", "uv"}]
    if incomplete:
        raise ValueError(f"Неполные пары (нет исходника или УФ): {sorted(incomplete)}")
    return pairs, ignored


def build_uv_table(records):
    """Построить сводную таблицу УФ-стабильности по всем парам."""
    pairs, ignored = parse_uv_pairs(records)
    rows = []
    for rid in sorted(pairs):
        orig, uv = pairs[rid]["orig"], pairs[rid]["uv"]
        L0, a0, b0 = float(orig["lab_data_l"]), float(orig["lab_data_a"]), float(orig["lab_data_b"])
        L1, a1, b1 = float(uv["lab_data_l"]), float(uv["lab_data_a"]), float(uv["lab_data_b"])
        dL, da, db = L1 - L0, a1 - a0, b1 - b0
        dE76 = math.sqrt(dL ** 2 + da ** 2 + db ** 2)
        dE00 = ciede2000(L0, a0, b0, L1, a1, b1)

        X0, Y0, Z0 = xyz_from_spectrum(orig)
        X1, Y1, Z1 = xyz_from_spectrum(uv)
        YI0, YI1 = yi_e313(X0, Y0, Z0), yi_e313(X1, Y1, Z1)
        WI0, Tint0 = wi_and_tint_cie(X0, Y0, Z0)
        WI1, Tint1 = wi_and_tint_cie(X1, Y1, Z1)

        rows.append({
            "№ опыта": rid,
            "Дата измерения": orig["created_at"][:10],
            "Образец (исх.)": orig["name"],
            "Образец (УФ)": uv["name"],
            "ΔYI E313 (D65/10)": round(YI1 - YI0, 3),
            "YI исх.": round(YI0, 3),
            "YI УФ": round(YI1, 3),
            "ΔE*ab (CIE76)": round(dE76, 3),
            "ΔE00 (CIEDE2000)": round(dE00, 3),
            "ΔL*": round(dL, 3),
            "Δa*": round(da, 3),
            "Δb*": round(db, 3),
            "L* исх.": round(L0, 3),
            "a* исх.": round(a0, 3),
            "b* исх.": round(b0, 3),
            "L* УФ": round(L1, 3),
            "a* УФ": round(a1, 3),
            "b* УФ": round(b1, 3),
            "WI исх.": round(WI0, 3),
            "WI УФ": round(WI1, 3),
            "ΔWI CIE": round(WI1 - WI0, 3),
            "Tint исх.": round(Tint0, 3),
            "Tint УФ": round(Tint1, 3),
        })
    return pd.DataFrame(rows), ignored


def write_summary_xlsx(df, ignored, src_path, out_path):
    """Сохранить сводку и описание методики в Excel."""
    missing_runs = sorted(set(range(1, 71)) - set(df["№ опыта"].tolist()))
    method_rows = [
        ("Источник", Path(src_path).name),
        ("Прибор", "CHNspec, s/n C911225X0027, Color QC2 (D65/10°, апертура 11 мм)"),
        ("Основная метрика в DOE_561.xlsx", "UVResistance (lab) = ΔYI = YI(УФ) − YI(исх.), ASTM E313 (D65/10°), округление до 0.01"),
        ("Расчёт XYZ", "Из спектра отражения R(400–780 нм, шаг 10 нм) по весам ASTM E308 Table 5.20 / ГОСТ Р ИСО 11475 Табл. A.3; 360–390 нм приняты равными R(400)"),
        ("Формула YI", "YI = 100 · (1.3013·X − 1.1498·Z) / Y (ASTM E313, D65/10°)"),
        ("База сравнения", "Парный «Исходник» (необлучённая часть того же образца, измеренная в тот же день)"),
        ("Пар обработано", f"{len(df)} из 70; отсутствуют опыты: {missing_runs}"),
        ("Исключённые записи", "; ".join(f"{nm} ({t[:10]})" for _, nm, t in ignored) or "нет"),
        ("Доп. метрики в сводке", "ΔE*ab (CIE76), ΔE00 (CIEDE2000), ΔL*, Δa*, Δb*, WI/ΔWI CIE"),
    ]
    method_df = pd.DataFrame(method_rows, columns=["Параметр", "Значение"])
    with pd.ExcelWriter(out_path, engine="openpyxl") as xw:
        df.to_excel(xw, sheet_name="УФ_стабильность", index=False)
        method_df.to_excel(xw, sheet_name="Методика", index=False)


def update_doe_workbook(doe_path, df, col_name="UVResistance (lab)", decimals=2):
    """Сделать бэкап DOE_561.xlsx и внести ΔYI в лист «Отклики»."""
    doe_path = Path(doe_path)
    today = dt.date.today().isoformat()
    backup_path = doe_path.with_name(f"{doe_path.stem}.backup_before_UV_{today}{doe_path.suffix}")
    if not backup_path.exists():
        shutil.copy2(doe_path, backup_path)

    dyi_by_run = {
        int(row["№ опыта"]): round(float(row["ΔYI E313 (D65/10)"]), decimals)
        for _, row in df.iterrows()
    }

    wb = openpyxl.load_workbook(doe_path)
    ws = wb["Отклики"]

    target_col = None
    for c in range(1, ws.max_column + 1):
        if ws.cell(1, c).value == col_name:
            target_col = c
            break
    if target_col is None:
        raise ValueError(f"Колонка {col_name!r} не найдена на листе 'Отклики'")

    written = 0
    missing_in_data = []
    for r in range(2, ws.max_row + 1):
        run_val = ws.cell(r, 1).value
        if isinstance(run_val, (int, float)) and not isinstance(run_val, bool):
            rid = int(run_val)
            if rid in dyi_by_run:
                ws.cell(r, target_col).value = dyi_by_run[rid]
                written += 1
            else:
                missing_in_data.append(rid)

    wb.save(doe_path)
    return backup_path, target_col, written, sorted(missing_in_data)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("colors_file", help="Журнал Color QC2 (*.colors)")
    ap.add_argument("--summary", default=None, help="Путь к выходному Excel-файлу сводки")
    ap.add_argument("--update-doe", default=None, help="Путь к DOE_561.xlsx для записи UVResistance (lab)")
    ap.add_argument("--decimals", type=int, default=2, help="Знаков после запятой при записи в DOE_561.xlsx")
    args = ap.parse_args(argv)

    src = Path(args.colors_file)
    records = decode_colors_file(src)
    df, ignored = build_uv_table(records)

    summary_path = Path(args.summary) if args.summary else src.with_name("DOE_561_УФ_результаты.xlsx")
    write_summary_xlsx(df, ignored, src, summary_path)
    col = "ΔYI E313 (D65/10)"
    print(f"Сводка сохранена: {summary_path} (строк: {len(df)})")
    print(f"ΔYI: min={df[col].min():.2f}, median={df[col].median():.2f}, "
          f"mean={df[col].mean():.2f}, max={df[col].max():.2f}")

    if args.update_doe:
        backup_path, col_idx, written, missing = update_doe_workbook(
            args.update_doe, df, decimals=args.decimals
        )
        print(f"Бэкап: {backup_path}")
        print(f"Обновлено в {args.update_doe} (лист 'Отклики', кол. {col_idx} 'UVResistance (lab)'): "
              f"{written} опытов; без данных: {missing}")


if __name__ == "__main__":
    main()
