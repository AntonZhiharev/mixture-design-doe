# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Iteration 105 — удаление отклика на пустой базе + импортёр Excel (.xlsx)."""
from __future__ import annotations

import io

import numpy as np
import openpyxl
import pytest

from src.apps.campaign import CampaignController
from src.apps import campaign_ui as ui
from src.apps import excel_import as exi


def _make_ctrl(responses=("y1", "y2", "y3", "rho")):
    r = ui.build_setup_runner(
        mixture_names=["A", "B", "C"],
        process_names=["T"],
        process_lower=[150.0],
        process_upper=[180.0],
        response_names=list(responses),
        seed=7, n_restarts=1,
    )
    return CampaignController(r)


def _make_workbook_bytes(rows, sheet_name="Отклики") -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = sheet_name
    for row in rows:
        ws.append(list(row))
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


class TestRemoveResponse:
    def test_remove_response_on_empty_base_syncs_everything(self):
        ctrl = _make_ctrl(("y1", "y2", "y3", "rho"))
        r = ctrl.runner
        r.set_training_scope("y2", "history")
        r.set_project_gate("y2", 3.0, "ge")
        v0 = r.current_schema_version

        new_schema = ctrl.remove_response("y2")

        assert new_schema.version == v0 + 1
        assert list(r.property_names) == ["y1", "y3", "rho"]
        assert list(r.oracle.property_names) == ["y1", "y3", "rho"]
        assert r.prop_index == {"y1": 0, "y3": 1, "rho": 2}
        assert "y2" not in [rs.name for rs in r.current_schema.responses]
        assert "y2" not in [rs.name for rs in r.full_schema.responses]
        assert "y2" not in r._training_scope
        assert r.project_gate() is None

    def test_remove_response_refused_on_non_empty_base(self):
        ctrl = _make_ctrl(("y1", "y2"))
        X = ctrl.propose_seed(4, seed=1)
        Y = np.ones((len(X), 2), float)
        ctrl.commit_seed(X, Y)

        with pytest.raises(ValueError, match="непустой базе"):
            ctrl.remove_response("y2")
        assert "y2" in ctrl.runner.property_names

    def test_remove_response_refused_for_rho_with_economics(self):
        ctrl = _make_ctrl(("y1", "rho"))
        r = ctrl.runner
        r.economics_enabled = True
        r.rho_property = "rho"

        with pytest.raises(ValueError, match="rho_property"):
            ctrl.remove_response("rho")

    def test_remove_response_refused_last_or_unknown(self):
        ctrl = _make_ctrl(("only",))
        with pytest.raises(ValueError, match="последний отклик"):
            ctrl.remove_response("only")
        with pytest.raises(KeyError, match="не среди свойств"):
            ctrl.remove_response("ghost")


class TestExcelFormulaAndHeaders:
    def test_eval_excel_formula_arithmetic(self):
        assert exi.eval_excel_formula("=53.7/80.5") == pytest.approx(53.7 / 80.5)
        assert exi.eval_excel_formula("=(10 + 2) * 3 - 4 / 2") == pytest.approx(34.0)
        assert exi.eval_excel_formula("=-2.5 + 5") == pytest.approx(2.5)

    @pytest.mark.parametrize("bad", [
        "=SUM(A1:A5)", "=__import__('os').system('echo hi')",
        "=1/0", "=", "53.7/80.5", "=2**500",
    ])
    def test_eval_excel_formula_rejects_unsafe_or_invalid(self, bad):
        with pytest.raises(ValueError):
            exi.eval_excel_formula(bad)

    def test_normalize_column_header(self):
        assert exi.normalize_column_header("Gloss60 (lab)") == ("Gloss60", "lab")
        assert exi.normalize_column_header("ShoreA (ковариата)") == ("ShoreA", "covariate")
        assert exi.normalize_column_header(
            "  DieMeltTemperature  (C)",
            rename_map={"DieMeltTemperature (C)": "DieMeltTemp_C"},
        ) == ("DieMeltTemp_C", "plain")
        assert exi.normalize_column_header(
            "Время замеса, мин",
            rename_map={"Время замеса, мин": "MixingTime_min"},
        ) == ("MixingTime_min", "plain")


class TestExcelImport:
    def test_grouped_sheet_formulas_markers_fill_and_reorder(self):
        rows = [
            ["№ опыта", "Блок", "y1 (lab)", "y2 (lab)", "№ опыта", "Slot", "Angle (lab)", "Extra"],
            ["Партия 1 «Драло» — 2 оп.", None, None, None, "Партия 1", None, None, None],
            [3, 1, 10.5, "n", 3, None, "=60/80", 99],
            [1, 1, 12.0, 4.2, 1, 1.5, "=50/100", 88],
            ["Итого по партии 1: 2 оп.", None, None, None, None, None, None, None],
            ["№ опыта", "Блок", "y1 (lab)", "y2 (lab)", "№ опыта", "Slot", "Angle (lab)", "Extra"],
            ["Партия 2 «Казаков» — 2 оп.", None, None, None, "Партия 2", None, None, None],
            [4, 2, 11.0, None, 4, None, "=30/60", 77],
            [2, 2, 13.0, 5.1, 2, 2.0, "=40/80", 66],
            ["Итого по партии 2: 2 оп.", None, None, None, None, None, None, None],
        ]
        raw = _make_workbook_bytes(rows)
        policies = {
            "y2": exi.ColumnPolicy(missing_reason="поверхность не годна"),
            "Slot": exi.ColumnPolicy(fill_value=0.0),
        }
        res = exi.import_responses_from_excel(
            raw, ["y1", "y2", "Slot", "Angle", "Future"],
            expected_exp_numbers=[1, 2, 3, 4],
            policies=policies,
            default_policy=exi.ColumnPolicy(missing_reason="не измерялось"),
        )
        assert res.exp_numbers == [1, 2, 3, 4]
        assert res.Y.shape == (4, 5)
        np.testing.assert_allclose(res.Y[:, 0], [12.0, 13.0, 10.5, 11.0])
        assert res.Y[0, 1] == pytest.approx(4.2)
        assert res.Y[1, 1] == pytest.approx(5.1)
        assert np.isnan(res.Y[2, 1]) and np.isnan(res.Y[3, 1])
        np.testing.assert_allclose(res.Y[:, 2], [1.5, 2.0, 0.0, 0.0])
        np.testing.assert_allclose(res.Y[:, 3], [0.5, 0.5, 0.75, 0.5])
        assert np.isnan(res.Y[:, 4]).all()
        assert res.missing_reasons[2]["y2"] == "поверхность не годна"
        assert res.missing_reasons[3]["y2"] == "поверхность не годна"
        assert "Slot" not in res.missing_reasons[2]
        assert res.missing_reasons[0]["Future"] == "не измерялось"
        assert res.unmatched_headers == ["Extra"]
        assert res.missing_in_excel == ["Future"]
        assert res.block_values == [1, 2, 1, 2]
        preview = exi.import_preview_rows(res)
        assert len(preview) == 6

    def test_duplicate_exp_col_mismatch_raises(self):
        rows = [["№ опыта", "y1 (lab)", "№ опыта"], [1, 10.0, 2]]
        raw = _make_workbook_bytes(rows)
        with pytest.raises(ValueError, match="расхождение номеров опыта"):
            exi.import_responses_from_excel(raw, ["y1"], expected_exp_numbers=[1])

    def test_missing_expected_exp_raises_in_strict_mode(self):
        rows = [["№ опыта", "y1 (lab)"], [1, 10.0]]
        raw = _make_workbook_bytes(rows)
        with pytest.raises(ValueError, match="отсутствуют опыты"):
            exi.import_responses_from_excel(raw, ["y1"], expected_exp_numbers=[1, 2])

    def test_end_to_end_import_to_commit_seed(self):
        ctrl = _make_ctrl(("y1", "y2", "Slot"))
        X = ctrl.propose_seed(6, seed=3)
        rows = [["№ опыта", "y1 (lab)", "y2 (lab)", "Slot"]]
        for i in range(1, 7):
            rows.append([i, 10.0 + i, ("n" if i == 2 else 5.0 + i),
                         (None if i == 4 else 1.0 + 0.1 * i)])
        raw = _make_workbook_bytes(rows)
        res = exi.import_responses_from_excel(
            raw, list(ctrl.runner.property_names),
            expected_exp_numbers=list(range(1, 7)),
            policies={
                "y2": exi.ColumnPolicy(missing_reason="образец бракован"),
                "Slot": exi.ColumnPolicy(fill_value=0.0),
            },
        )
        out = ctrl.commit_seed(X, res.Y, missing_reasons=res.missing_reasons)
        assert out["added"] == 6
        assert out["n_missing"] == 1
        assert "y1" in ctrl.runner.surrogates
        assert "y2" in ctrl.runner.surrogates
        assert "Slot" in ctrl.runner.surrogates
        assert ctrl.runner.surrogate_coverage()["y2"]["n_train"] == 5

    def test_format_and_parse_missing_reasons_roundtrip(self):
        props = ["Gloss60", "rho", "Adhesion"]
        d1 = {"Gloss60": "плохая поверхность", "rho": "плохая поверхность"}
        cell1 = exi.format_missing_reasons_cell(d1)
        assert cell1 == "плохая поверхность"
        assert ui.parse_missing_reasons(cell1, props) == {"*": "плохая поверхность"}

        d2 = {"Gloss60": "плохая поверхность", "Adhesion": "не измерялось на 1 этапе"}
        cell2 = exi.format_missing_reasons_cell(d2)
        assert ui.parse_missing_reasons(cell2, props) == d2

