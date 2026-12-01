from io import BytesIO

import numpy as np
import pandas as pd
import pytest

from soil_mir.qc import Criteria
from soil_mir.services import spectral_qc
from soil_mir.services.qc_manifest import build_manifest, read_mapping, resolve_expected


def batch_with_scans(tmp_path, monkeypatch, rows, **options):
    axis = np.linspace(600, 4000, 341)
    spectrum = 1 + np.sin(axis / 100)
    raw = {}
    for name in rows:
        (tmp_path / name).write_bytes(name.encode())
        raw[name] = (spectrum, axis)
    monkeypatch.setattr(spectral_qc, "load_spectra_cached", lambda *a, **kw: (raw, None))
    return spectral_qc.prepare_batch(tmp_path, **options)


def test_mixed_plans_flow_through_qc_report_and_frozen_selection(tmp_path, monkeypatch):
    replicates = {"A": [1, 2, 3], "B": [1, 2, 3, 4], "C": range(1, 10), "D": [1, 2, 4]}
    rows = [(f"{s}_{r}.0", s, r) for s, ids in replicates.items() for r in ids]
    content = "File Name,Sample,Replicate,Expected replicates\n" + "\n".join(
        f"{name},{s},{r},{4 if s in {'B', 'D'} and r == 1 else ''}" for name, s, r in rows
    )
    mapping = read_mapping(BytesIO(content.encode()))
    batch = batch_with_scans(tmp_path, monkeypatch, [row[0] for row in rows],
                             mapping=mapping, expected_overrides={"C": 9})
    criteria = Criteria(decision_strategy="Routine QC", comparison_method="USDA-style")
    tables = spectral_qc.evaluate_batch(batch, criteria)
    sample = tables["Sample QC"].set_index("Sample ID")
    assert sample["Expected replicates"].tolist() == [3, 4, 9, 4]
    assert sample["Comparable scans"].tolist() == [3, 4, 9, 3]
    assert sample["Plan completeness"].tolist() == ["Complete"] * 3 + ["Missing"]
    assert sample["Sample QC"].tolist() == ["Pass"] * 3 + ["Incomplete"]
    assert "missing: [3]" in sample.loc["D", "Diagnosis Reason"]
    methods = tables["Method Comparison"].set_index("Sample ID")
    assert methods["All-pairwise expected pairs"].tolist() == [3, 6, 36, 6]
    assert methods["USDA-style expected pairs"].tolist() == [2, 3, 8, 3]
    decisions = {name: {"decision": "Exclude"} for name, s, r in rows if s == "D"}
    snapshot = build_manifest(batch, criteria, tables, decisions, freeze=True)
    assert snapshot["selection"]["retained_counts"] == {"A": 3, "B": 4, "C": 9, "D": 0}
    assert snapshot["input"]["expected_overrides"] == {"B": 4, "C": 9, "D": 4}
    report = pd.read_excel(BytesIO(spectral_qc.report_bytes(tables)), sheet_name="Sample QC")
    assert report["Expected replicates"].tolist() == [3, 4, 9, 4]


def test_unknown_plans_report_observed_repeatability_and_singletons(tmp_path, monkeypatch):
    batch = batch_with_scans(tmp_path, monkeypatch, ["U_2.0", "U_4.0", "S_1.0"], expected=None)
    criteria = Criteria(decision_strategy="Routine QC", comparison_method="All-pairwise")
    tables = spectral_qc.evaluate_batch(batch, criteria)
    sample = tables["Sample QC"].set_index("Sample ID")
    assert set(sample["Plan completeness"]) == {"Unknown"}
    assert sample["Expected replicates"].isna().all()
    assert sample.loc["U", "Comparable scans"] == 2
    assert sample.loc["U", "Sample QC"] == "Pass"
    assert sample.loc["S", "Sample QC"] == "Incomplete"
    assert "two distinct scans" in sample.loc["S", "Recommended Action"]
    assert sample.loc["S", "Comparable scans"] == 0
    assert tables["Overview"].set_index("Metric").loc["Sample pass rate (%)", "Value"] == 50
    manifest = build_manifest(batch, criteria, tables, {"S_1.0": {"decision": "Exclude"}},
                              freeze=True)
    assert manifest["selection"]["retained"] == ["U_2.0", "U_4.0"]
    assert manifest["automatic_results"]["Sample QC"][0]["Expected replicates"] is None
    ref = Criteria(decision_strategy="Routine QC", comparison_method="USDA-style")
    ref_result = spectral_qc.evaluate_batch(batch, ref)["Sample QC"].set_index("Sample ID")
    assert "replicate ID 1" in ref_result.loc["U", "Recommended Action"]


def test_nine_scans_with_duplicate_replicate_ids_are_never_a_passing_group(tmp_path, monkeypatch):
    mapping = {f"{r}_{suffix}.0": {"sample": "S", "replicate": r, "well": ""}
               for r in (1, 2, 3) for suffix in ("a", "b", "c")}
    batch = batch_with_scans(tmp_path, monkeypatch, mapping, mapping=mapping,
                             expected_overrides={"S": 9})
    tables = spectral_qc.evaluate_batch(batch, Criteria())
    row = tables["Sample QC"].iloc[0]
    assert (row["Replicates"], row["Comparable scans"]) == (9, 0)
    assert (row["Sample QC"], row["Plan completeness"]) == ("Incomplete", "Conflicting IDs")
    assert tables["File QC"]["Identity issue"].str.startswith("Duplicate replicate ID").all()
    assert set(tables["File QC"]["Recommended decision"]) == {"Pending review"}


def test_mapping_reports_conflicting_sample_plan_and_preview_precedence():
    with pytest.raises(ValueError, match=r"001.*A.0 specifies 3.*B.0 specifies 4"):
        read_mapping(BytesIO(b"File Name,Sample,Expected replicates\nA.0,001,3\nB.0,001,4\n"))
    mapping = read_mapping(BytesIO(b"File Name,Sample,Expected replicates\nA.0,001,3\n"))
    assert resolve_expected({"001": []}, None, mapping, {"001": 4}) == {"001": 4}
    with pytest.raises(ValueError, match="absent sample"):
        resolve_expected({"001": []}, 3, mapping, {"002": 4})


def test_blank_replicates_use_distinct_wells_only_for_unknown_plans(tmp_path, monkeypatch):
    mapping = {f"scan-{well}.0": {"sample": "G", "replicate": 0, "well": well}
               for well in ("A1", "B2", "C3")}
    batch = batch_with_scans(tmp_path, monkeypatch, mapping, mapping=mapping, expected=None)
    all_pairs = Criteria(decision_strategy="Routine QC", comparison_method="All-pairwise")
    tables = spectral_qc.evaluate_batch(batch, all_pairs)
    row = tables["Sample QC"].iloc[0]
    assert (row["Sample QC"], row["Plan completeness"]) == ("Pass", "Unknown")
    assert row["Comparable scans"] == row["Pairs passed"] == 3
    assert tables["Pairwise QC"]["Replicate A"].isna().all()
    assert tables["File QC"]["Identity issue"].str.contains("Unknown replicate ID").all()
    snapshot = build_manifest(batch, all_pairs, tables, {}, freeze=True)
    assert len(snapshot["selection"]["retained"]) == 3
    assert all(item["replicate"] is None for item in snapshot["groups"].values())
    ref = Criteria(decision_strategy="Routine QC", comparison_method="USDA-style")
    ref_row = spectral_qc.evaluate_batch(batch, ref)["Sample QC"].iloc[0]
    assert ref_row["Sample QC"] == "Incomplete"
    assert "replicate ID 1" in ref_row["Recommended Action"]
    batch.expected = 3
    fixed = spectral_qc.evaluate_batch(batch, all_pairs)
    assert fixed["Sample QC"].iloc[0]["Plan completeness"] == "Unverified IDs"
    assert fixed["Sample QC"].iloc[0]["Sample QC"] == "Incomplete"
    assert "unverified planned IDs" in fixed["Sample QC"].iloc[0]["Diagnosis Reason"]
    assert fixed["Rescan List"].empty


@pytest.mark.parametrize("unknown_id,wells", [(0, ("", "B2")), (0, ("n/a", "B2")),
                                             (0, ("a01", "A1")),
                                             (-1, ("A1", "B2"))])
def test_ambiguous_wells_or_invalid_numbers_cannot_pass_or_freeze(
        tmp_path, monkeypatch, unknown_id, wells):
    mapping = {f"scan-{i}.0": {"sample": "G", "replicate": unknown_id, "well": well}
               for i, well in enumerate(wells)}
    batch = batch_with_scans(tmp_path, monkeypatch, mapping, mapping=mapping, expected=None)
    criteria = Criteria()
    tables = spectral_qc.evaluate_batch(batch, criteria)
    assert tables["Sample QC"].iloc[0]["Sample QC"] == "Incomplete"
    manual = {name: {"decision": "Keep"} for name in mapping}
    with pytest.raises(ValueError, match="replicate IDs"):
        build_manifest(batch, criteria, tables, manual, freeze=True)
