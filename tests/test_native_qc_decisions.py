from io import BytesIO
import os

import numpy as np
import pandas as pd
import pytest

from soil_mir.qc import Criteria
from soil_mir.services.spectral_qc import evaluate_batch, prepare_batch, report_bytes


def _spectra(directory, name, axis, values):
    pd.DataFrame({"Wavenumber (cm-1)": axis, "Absorbance": values}).to_csv(
        directory / name, index=False,
    )


def _usda(mode="Replicate 1", advanced=False):
    return Criteria(decision_strategy="Routine QC", comparison_method="USDA-style",
                    reference_mode=mode, advanced=advanced)


def test_independent_denominators_and_both_disagreement_directions(tmp_path):
    axis = np.arange(550., 4051., 2.)
    base = 2 + np.sin(axis / 113.)
    spike = 400 * np.exp(-((axis - 2340) / 12) ** 2)
    for name, values in {"A_1.csv": base, "A_2.csv": base + spike,
                         "B_1.csv": base + spike, "B_2.csv": 4 - base + spike}.items():
        _spectra(tmp_path, name, axis, values)
    batch = prepare_batch(tmp_path, expected=2)
    tables = evaluate_batch(batch, _usda())
    summary = tables["Sample QC"].set_index("Sample ID")
    assert summary["Sample QC"].to_dict() == {"A": "Pass", "B": "Fail"}
    assert summary["All-pairwise Pearson status"].to_dict() == {"A": "Not pass", "B": "Pass"}
    sensitivity = tables["Threshold Sensitivity"].set_index("Threshold (%)").loc[99.6]
    assert sensitivity["USDA pass / all-pair not pass"] == 1
    assert sensitivity["All-pair pass / USDA not pass"] == 1
    assert sensitivity["Comparable samples"] == 2
    assert sensitivity["Agreement (%)"] == 0
    scores = tables["USDA Scan Scores"].set_index("File Name")
    assert scores.loc["A_1.csv", "Self comparison"]
    assert not scores.loc["A_1.csv", "Required comparison"]
    assert scores.loc["A_1.csv", "Score status"] == "Pass"
    assert scores.loc["B_2.csv", "Score status"] == "Fail"
    assert set(tables["File QC"].loc[tables["File QC"]["Sample ID"] == "B",
                                    "Recommended decision"]) == {"Rescan required"}
    assert summary.loc["A", "Expected pairs"] == 1
    permissive = Criteria(decision_strategy="Routine QC", comparison_method="USDA-style",
                          advanced=True, nrmse_pass=10000, nrmse_fail=20000)
    adv = evaluate_batch(batch, permissive)["Sample QC"].set_index("Sample ID")
    assert adv.loc["A", "Advanced status"] == adv.loc["A", "Sample QC"] == "Pass"
    strict = evaluate_batch(batch, _usda(advanced=True))["Sample QC"].set_index("Sample ID")
    assert strict.loc["A", "USDA-style status"] == "Pass"
    assert strict.loc["A", "Advanced status"] == strict.loc["A", "Sample QC"] == "Fail"
    average = evaluate_batch(batch, _usda("Sample average"))
    assert set(average["Sample QC"]["Expected pairs"]) == {2}
    assert set(average["USDA Scan Scores"]["Weighting"]) == {"Equal weights (default 1)"}
    exported = pd.read_excel(BytesIO(report_bytes(tables)), sheet_name="USDA Scan Scores")
    np.testing.assert_allclose(exported["USDA score (%)"], scores["USDA score (%)"])
    assert exported["Required comparison"].tolist() == scores["Required comparison"].tolist()


def test_usda_survives_disjoint_batch_ranges_and_advanced_is_independent(tmp_path):
    axis = np.arange(590., 4010., 2.)
    short = np.arange(5000., 5050.)
    for rep in (1, 2):
        _spectra(tmp_path, f"A_{rep}.csv", axis, 1 + np.sin(axis / 152))
        _spectra(tmp_path, f"B_{rep}.csv", short, 1 + np.cos(short))
    batch = prepare_batch(tmp_path, expected=2)
    assert batch.effective_lower is None and not batch.aligned
    tables = evaluate_batch(batch, _usda())
    sample = tables["Sample QC"].set_index("Sample ID")
    assert sample["Sample QC"].to_dict() == {"A": "Pass", "B": "Incomplete"}
    assert set(sample["All-pairwise Pearson status"]) == {"Incomplete"}
    for table, column in (("USDA Scan Scores", "Reason"), ("File QC", "USDA reason")):
        invalid = tables[table].loc[tables[table]["Sample ID"] == "B", column]
        assert invalid.str.contains("lacks measured points", regex=False).all()
        assert invalid.str.contains("600, 660", regex=False).all()
    sensitivity = tables["Threshold Sensitivity"].set_index("Threshold (%)").loc[99.6]
    assert sensitivity["USDA evaluable"] == 1 and sensitivity["All-pairwise evaluable"] == 0
    assert sensitivity["Comparable samples"] == 0
    overview = tables["Overview"].set_index("Metric")["Value"]
    assert overview["Input validation errors"] == 0
    assert overview["Diagnostic input errors"] == 4
    assert set(tables["File QC"].loc[tables["File QC"]["Sample ID"] == "A",
                                    "File Diagnosis"]) == {"Consistent"}
    advanced = evaluate_batch(batch, _usda(advanced=True))["Sample QC"].set_index("Sample ID")
    assert advanced.loc["A", "USDA-style status"] == "Pass"
    assert advanced.loc["A", "Advanced status"] == "Invalid"
    assert advanced.loc["A", "Sample QC"] == "Incomplete"


def test_exact_cutoff_and_sub_display_precision_propagate_to_scans_and_policy(tmp_path):
    axis = np.arange(590., 4010., 2.)
    for rep in (1, 2):
        _spectra(tmp_path, f"A_{rep}.csv", axis, np.cos(axis / 20))
    batch = prepare_batch(tmp_path, expected=2)
    evaluate_batch(batch, _usda())
    measured = batch.quick_groups["Replicate 1"]["A"]
    for score, status in ((99.6, "Pass"), (99.59999, "Fail")):
        measured.scores["A_2.csv"] = score
        tables = evaluate_batch(batch, _usda())
        assert tables["Sample QC"].iloc[0]["Sample QC"] == status
        row = tables["USDA Scan Scores"].set_index("File Name").loc["A_2.csv"]
        assert row["USDA score (%)"] == score and row["Score status"] == status
        assert tables["Threshold Sensitivity"].set_index("Threshold (%)").loc[
            99.6, "USDA-style pass"
        ] == int(status == "Pass")


def test_average_rejects_changed_source_even_with_same_size_and_timestamp(tmp_path):
    axis = np.arange(590., 4010., 2.)
    for rep in (1, 2):
        _spectra(tmp_path, f"A_{rep}.csv", axis, np.cos(axis / 20))
    batch = prepare_batch(tmp_path, expected=2)
    path = tmp_path / "A_2.csv"
    state = path.stat()
    before = path.read_bytes()
    after = before.replace(b"590.0,", b"589.0,", 1)
    assert len(before) == len(after) and before != after
    path.write_bytes(after)
    os.utime(path, ns=(state.st_atime_ns, state.st_mtime_ns))
    with pytest.raises(ValueError, match="content changed since QC"):
        evaluate_batch(batch, _usda("Sample average"))


def test_insufficient_expanded_coverage_names_scan_and_missing_points_in_reports(tmp_path):
    for name, axis in (("A_1.csv", np.arange(590., 4020., 2.)),
                       ("A_2.csv", np.arange(602., 4000., 2.))):
        _spectra(tmp_path, name, axis, np.cos(axis / 25))
    result = evaluate_batch(prepare_batch(tmp_path, expected=2), _usda())
    sample = result["Sample QC"].iloc[0]
    assert sample["Sample QC"] == "Incomplete" and "A_2.csv" in sample["Diagnosis Reason"]
    for table, column in (("USDA Scan Scores", "Reason"), ("File QC", "USDA reason")):
        reason = result[table].set_index("File Name").loc["A_2.csv", column]
        assert "outside measured coverage" in reason and "[598, 600]" in reason
