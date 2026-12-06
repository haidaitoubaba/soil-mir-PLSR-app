import numpy as np
import pandas as pd
import pytest

from soil_mir.preprocessing import PREPROCESSING_NAMES
from soil_mir.qc import Criteria, Scan
from soil_mir.services import spectral_qc
from soil_mir.services.calibration import source_format
from soil_mir.services.qc_manifest import (
    resolve_expected, resolve_groups, scan_instrument, split_instruments,
)

BRUKER_AXIS = np.linspace(3998., 399., 2520)
PE_AXIS = np.linspace(4000., 450., 3551)
CROSS_TABLES = {"Cross-instrument summary", "Cross-instrument QC", "Cross-instrument mean diff"}
BASE_TABLES = {
    "Overview", "Sample QC", "Pairwise QC", "Regional QC", "File QC", "Replicate Diagnosis",
    "Rescan List", "Agreed Spectra", "Review decisions", "Sample Rescan List",
    "Method Comparison", "USDA Scan Scores", "Threshold Sensitivity", "Settings",
    "Threshold diagnostics",
}


def _signal(axis, shift=0., noise=0.):
    return 1 + .3 * np.sin(axis / 150. + shift) + noise * np.cos(axis / 37.)


def _batch(tmp_path, monkeypatch, raw, **kwargs):
    for name in raw:
        (tmp_path / name).write_bytes(b"fixture")
    def load(directory, files, cache_root, **_):
        return {name: raw[name] for name in files}, None

    monkeypatch.setattr(spectral_qc, "load_spectra_cached", load)
    monkeypatch.setattr(spectral_qc, "_sp_metadata", lambda directory, names: {})
    return spectral_qc.prepare_batch(tmp_path, **kwargs)


def _mixed():
    raw = {f"NSDA-1_{i}_A{i}.0": (_signal(BRUKER_AXIS, noise=.002 * i), BRUKER_AXIS)
           for i in (1, 2, 3)}
    raw.update({f"NSDA-2_{i}_B{i}.0": (_signal(BRUKER_AXIS, 1., .002 * i), BRUKER_AXIS)
                for i in (1, 2, 3)})
    raw.update({f"NSDA-1_{i}.sp": (_signal(PE_AXIS, .05, .004 * i), PE_AXIS) for i in (1, 2)})
    return raw


def test_instrument_follows_file_format():
    assert scan_instrument("NSDA-1030_1_D4.0") == "Bruker"
    assert scan_instrument("NSDA-1030_1.SP") == "PerkinElmer"
    assert scan_instrument("batch.csv::NSDA-1030_1.sp") == "CSV"
    opus_csv = {"1": [Scan("1_1.0", "1", 1), Scan("1_2.csv", "1", 2)]}
    assert split_instruments(opus_csv) is opus_csv
    sp_only = {"1": [Scan("1_1.sp", "1", 1), Scan("1_2.sp", "1", 2)]}
    assert split_instruments(sp_only) is sp_only


def test_mixed_folder_keeps_replicate_qc_within_each_instrument():
    names = ["NSDA-1030_1_D4.0", "NSDA-1030_2_D5.0", "NSDA-1030_1.sp", "NSDA-1030_2.sp"]
    groups, unmatched, _ = resolve_groups(names, "Auto")
    assert not unmatched
    assert {key: sorted(s.filename for s in scans) for key, scans in groups.items()} == {
        "NSDA-1030 [Bruker]": ["NSDA-1030_1_D4.0", "NSDA-1030_2_D5.0"],
        "NSDA-1030 [PerkinElmer]": ["NSDA-1030_1.sp", "NSDA-1030_2.sp"],
    }
    mapping = {name: {"sample": "NSDA-1030", "replicate": i % 2 + 1, "well": "", "expected": 2}
               for i, name in enumerate(names)}
    mapped, _, _ = resolve_groups(names, "Auto", mapping)
    assert resolve_expected(mapped, 3, mapping) == {
        "NSDA-1030 [Bruker]": 2, "NSDA-1030 [PerkinElmer]": 2,
    }
    assert resolve_expected(mapped, 3, mapping, {"NSDA-1030 [PerkinElmer]": 3}) == {
        "NSDA-1030 [Bruker]": 2, "NSDA-1030 [PerkinElmer]": 3,
    }


def test_cross_instrument_table_uses_common_range_and_never_votes(tmp_path, monkeypatch):
    raw = _mixed()
    (tmp_path / "mixed").mkdir()
    batch = _batch(tmp_path / "mixed", monkeypatch, raw, expected=None)
    assert set(batch.groups) == {"NSDA-1 [Bruker]", "NSDA-1 [PerkinElmer]", "NSDA-2 [Bruker]"}
    # The automatic range is the coverage shared by both instruments.
    assert (batch.effective_lower, batch.effective_upper) == (450., 3998.)
    tables = spectral_qc.evaluate_batch(batch, Criteria())
    assert set(tables) == BASE_TABLES | CROSS_TABLES
    summary = tables["Cross-instrument summary"]
    assert summary["Sample ID"].tolist() == ["NSDA-1"]
    row = summary.iloc[0]
    assert (row["Bruker scans"], row["PerkinElmer scans"], row["Cross-instrument pairs"]) == (
        3, 2, 6)
    assert row["Aligned minimum"] >= 450 and row["Aligned maximum"] <= 3998
    assert row["Median cross-instrument NRMSE (%)"] > row["Median replicate NRMSE (%)"] > 0
    assert row["Cross ÷ replicate NRMSE"] == pytest.approx(
        row["Median cross-instrument NRMSE (%)"] / row["Median replicate NRMSE (%)"])
    pairs = tables["Cross-instrument QC"]
    assert pairs["Comparison"].value_counts().to_dict() == {
        "Cross-instrument": 6, "Bruker replicate": 3, "PerkinElmer replicate": 1,
    }
    cross = pairs.loc[pairs["Comparison"] == "Cross-instrument"]
    assert set(cross["Instrument A"]) == {"Bruker"} and set(cross["Instrument B"]) == {
        "PerkinElmer"}
    assert cross["Reason"].eq("").all() and cross["NRMSE (%)"].notna().all()
    # Edge regions use the part both instruments cover; the label shows that range.
    assert not any(c in pairs for c in ("RMSE 3600–4000 cm⁻¹ (AU)", "RMSE 400–600 cm⁻¹ (AU)"))
    for column in ("RMSE 3600–3998 cm⁻¹ (AU)", "RMSE 450–600 cm⁻¹ (AU)",
                   "RMSE 600–1500 cm⁻¹ (AU)"):
        assert pairs[column].notna().all()
    assert "Pass" not in set(pairs.columns) and "Pair QC" not in set(pairs.columns)
    # Replicate QC of the Bruker scans is identical to a Bruker-only folder on the same range.
    bruker = {name: value for name, value in raw.items() if name.endswith(".0")}
    (tmp_path / "bruker").mkdir()
    alone = _batch(tmp_path / "bruker", monkeypatch, bruker, expected=None)
    assert set(alone.groups) == {"NSDA-1", "NSDA-2"} and not alone.cross_instrument
    mixed_manual = _batch(tmp_path / "mixed", monkeypatch, raw, expected=None,
                          range_mode="manual", lower=600., upper=3998.)
    alone_manual = _batch(tmp_path / "bruker", monkeypatch, bruker, expected=None,
                          range_mode="manual", lower=600., upper=3998.)
    for criteria in (Criteria(), Criteria(decision_strategy="Best passing pair", similarity=99.99)):
        left = spectral_qc.evaluate_batch(mixed_manual, criteria)
        right = spectral_qc.evaluate_batch(alone_manual, criteria)
        for table in ("Sample QC", "File QC", "Pairwise QC"):
            a = left[table].loc[left[table]["Sample ID"].isin(["NSDA-1 [Bruker]",
                                                              "NSDA-2 [Bruker]"])]
            b = right[table].copy()
            b["Sample ID"] = b["Sample ID"] + " [Bruker]"
            pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_manual_range_beyond_bruker_coverage_still_compares_instruments(tmp_path, monkeypatch):
    batch = _batch(tmp_path, monkeypatch, _mixed(), expected=None, range_mode="manual",
                   lower=600., upper=4000.)
    tables = spectral_qc.evaluate_batch(batch, Criteria())
    # Bruker replicate QC keeps its existing coverage error; the comparison uses 600-3998.
    bruker = tables["Sample QC"].set_index("Sample ID").loc["NSDA-1 [Bruker]"]
    assert bruker["Sample QC"] == "Incomplete"
    row = tables["Cross-instrument summary"].iloc[0]
    assert (row["Aligned minimum"], row["Aligned maximum"]) == (600., pytest.approx(3998.))
    assert row["Cross-instrument pairs"] == 6


def test_cross_regional_rmse_uses_the_partial_overlap(tmp_path, monkeypatch):
    batch = _batch(tmp_path, monkeypatch, _mixed(), expected=None)
    tables = spectral_qc.evaluate_batch(batch, Criteria())
    entries, _, (grid, aligned) = batch.cross_instrument["NSDA-1"]
    a, b = "NSDA-1_1_A1.0", "NSDA-1_2.sp"
    row = tables["Cross-instrument QC"].set_index(["File A", "File B"]).loc[(a, b)]
    for low, high, label in ((3600, 4000, "3600–3998"), (400, 600, "450–600")):
        mask = (grid >= max(low, grid.min())) & (grid <= min(high, grid.max()))
        expected = np.sqrt(np.mean((aligned[a][mask] - aligned[b][mask]) ** 2))
        assert row[f"RMSE {label} cm⁻¹ (AU)"] == pytest.approx(expected, rel=1e-12)
    # Fully covered regions keep the value pair QC gives them.
    metrics = next(m for x, y, m, *_ in entries if (x.filename, y.filename) == (a, b))
    assert row["RMSE 600–1500 cm⁻¹ (AU)"] == metrics["regional"][(600, 1500)]
    assert row["Reason"] == ""
    diff = tables["Cross-instrument mean diff"]
    assert ((diff["Lower"] == 3600) & np.isclose(diff["Upper"], 3998.)).sum() == 1
    assert ((diff["Lower"] == 450) & (diff["Upper"] == 600)).sum() == 1


def test_cross_region_outside_the_compared_range_stays_empty(tmp_path, monkeypatch):
    batch = _batch(tmp_path, monkeypatch, _mixed(), expected=None, range_mode="manual",
                   lower=600., upper=3998.)
    tables = spectral_qc.evaluate_batch(batch, Criteria())
    pairs = tables["Cross-instrument QC"]
    assert pairs["RMSE 400–600 cm⁻¹ (AU)"].isna().all()
    assert pairs["RMSE 3600–3998 cm⁻¹ (AU)"].notna().all()
    assert pairs["Reason"].str.contains(
        "Regional RMSE 400–600 cm⁻¹ not computed: fewer than 10 points of it lie in the "
        "compared range 600–3998 cm⁻¹").all()
    assert not (tables["Cross-instrument mean diff"]["Upper"] == 600).any()
    # A sliver of overlap below the minimum point count is reported, not computed.
    narrow = _batch(tmp_path, monkeypatch, _mixed(), expected=None, range_mode="manual",
                    lower=595., upper=3998.)
    column = spectral_qc.evaluate_batch(narrow, Criteria())["Cross-instrument QC"]
    assert column["RMSE 595–600 cm⁻¹ (AU)"].isna().all()


def test_single_instrument_batches_report_no_cross_instrument_tables(tmp_path, monkeypatch):
    raw = {f"S-1_{i}.sp": (_signal(PE_AXIS, noise=.001 * i), PE_AXIS) for i in (1, 2, 3)}
    batch = _batch(tmp_path, monkeypatch, raw)
    assert set(batch.groups) == {"S-1"} and batch.cross_instrument == {}
    assert set(spectral_qc.evaluate_batch(batch, Criteria())) == BASE_TABLES


def test_model_records_its_spectral_file_format():
    assert source_format(["A_1.sp", "A_2.SP"]) == "perkinelmer_sp"
    assert source_format(["A_1_H1.0", "A_2_H2.12"]) == "bruker_opus"
    assert source_format(["table.csv::A_1.0"]) == "csv"
    assert source_format(["A_1.sp", "A_1_H1.0"]) == "mixed"
    assert source_format([]) == "unknown"


def test_perkinelmer_metadata_checks_warn_without_changing_results(tmp_path):
    from pe_sp_fixture import write_pe_sp

    axis = np.linspace(4000., 450., 3551)
    corrected = "Corrección atmosférica"
    write_pe_sp(tmp_path / "NSDA-1030_1.sp", _signal(axis), 4000., 450.,
                sample_name="nsda-1030a", history=corrected)
    write_pe_sp(tmp_path / "NSDA-1030_2.sp", _signal(axis, noise=.001), 4000., 450.,
                sample_name="nsda-1031b", history=corrected)
    write_pe_sp(tmp_path / "NSDA-1031_1.sp", _signal(axis, 1.), 4000., 450.,
                sample_name="nsda-1031a", history="Scan acquired")
    coarse = np.linspace(4000., 450., 1776)
    write_pe_sp(tmp_path / "NSDA-1031_2.sp", _signal(coarse, 1., .001), 4000., 450.,
                sample_name="NSDA-1031_2", history=corrected)
    batch = spectral_qc.prepare_batch(tmp_path, expected=2)
    tables = spectral_qc.evaluate_batch(batch, Criteria())
    warnings = tables["Spectrum metadata warnings"]
    assert sorted(zip(warnings["File Name"], warnings["Warning"])) == [
        ("NSDA-1030_2.sp", "Sample name in file differs from file name"),
        ("NSDA-1031_1.sp", "Atmospheric correction differs within the batch"),
        ("NSDA-1031_2.sp", "Wavenumber spacing differs within the batch"),
    ]
    assert "Cross-instrument summary" not in tables
    assert set(tables) - {"Spectrum metadata warnings"} == BASE_TABLES
    assert tables["Sample QC"]["Sample QC"].tolist() == ["Pass", "Pass"]


def test_cross_instrument_display_shares_one_grid_and_difference(tmp_path, monkeypatch):
    raw = _mixed()
    batch = _batch(tmp_path, monkeypatch, raw, expected=None)
    assert sorted(batch.cross_instrument) == ["NSDA-1"]
    axis, spectra, instruments = spectral_qc.cross_instrument_spectra(batch, "NSDA-1")
    assert list(instruments.values()) == ["Bruker"] * 3 + ["PerkinElmer"] * 2
    assert axis[0] > axis[-1] and axis.max() <= 3998 and axis.min() >= 450
    assert all(values.shape == axis.shape for values in spectra.values())
    np.testing.assert_allclose(
        spectra["NSDA-1_1.sp"],
        np.interp(axis[::-1], PE_AXIS[::-1], raw["NSDA-1_1.sp"][0][::-1])[::-1])
    difference = spectral_qc.instrument_mean_difference(spectra, instruments)
    bruker = np.mean([spectra[f"NSDA-1_{i}_A{i}.0"] for i in (1, 2, 3)], axis=0)
    pe = np.mean([spectra[f"NSDA-1_{i}.sp"] for i in (1, 2)], axis=0)
    np.testing.assert_allclose(difference, bruker - pe)
    snv = spectral_qc.cross_instrument_spectra(batch, "NSDA-1", "SNV")[1]
    for values in snv.values():
        assert abs(values.mean()) < 1e-12 and values.std() == pytest.approx(1, rel=1e-3)
    derivative = spectral_qc.cross_instrument_spectra(batch, "NSDA-1", "1st Derivative", 11, 2)[1]
    assert set(derivative) == set(spectra)
    with pytest.raises(ValueError, match="odd SG window"):
        spectral_qc.cross_instrument_spectra(batch, "NSDA-1", "1st Derivative", 10, 2)
    with pytest.raises(ValueError, match="Both instruments"):
        spectral_qc.instrument_mean_difference(
            {"a.sp": spectra["NSDA-1_1.sp"]}, {"a.sp": "PerkinElmer"})
    table = spectral_qc.evaluate_batch(batch, Criteria())["Cross-instrument mean diff"]
    whole = table.loc[(table["Lower"] == axis.min()) & (table["Upper"] == axis.max())].iloc[0]
    assert whole["Mean difference (AU)"] == pytest.approx(difference.mean())
    assert (whole["Bruker scans"], whole["PerkinElmer scans"]) == (3, 2)
    assert not ((table["Lower"] == 3600) & (table["Upper"] == 4000)).any()


def test_cross_instrument_display_preprocessing_preserves_grid_and_qc(tmp_path, monkeypatch):
    batch = _batch(tmp_path, monkeypatch, _mixed(), expected=None)
    raw_axis, _, raw_instruments = spectral_qc.cross_instrument_spectra(batch, "NSDA-1")
    assert raw_axis.min() == pytest.approx(PE_AXIS.min())
    criteria = Criteria()
    before = spectral_qc.evaluate_batch(batch, criteria)

    for method in PREPROCESSING_NAMES:
        axis, spectra, instruments = spectral_qc.cross_instrument_spectra(
            batch, "NSDA-1", method, 11, 2
        )
        np.testing.assert_array_equal(axis, raw_axis, err_msg=method)
        assert instruments == raw_instruments, method
        assert spectra.keys() == raw_instruments.keys(), method
        for values in spectra.values():
            assert values.shape == raw_axis.shape and np.isfinite(values).all(), method
        difference = spectral_qc.instrument_mean_difference(spectra, instruments)
        assert difference.shape == raw_axis.shape and np.isfinite(difference).all(), method

        after = spectral_qc.evaluate_batch(batch, criteria)
        assert before.keys() == after.keys(), method
        for name, frame in before.items():
            if name != "Settings":
                pd.testing.assert_frame_equal(frame, after[name], obj=f"{name} after {method}")


def test_spectral_qc_page_plots_both_instruments(tmp_path, monkeypatch):
    from pathlib import Path

    from pe_sp_fixture import write_pe_sp
    from streamlit.testing.v1 import AppTest

    from soil_mir.io import cache

    raw = _mixed()
    for name, (values, axis) in raw.items():
        if name.endswith(".sp"):
            write_pe_sp(tmp_path / name, values, 4000., 450., sample_name=name[:-5])
        else:
            (tmp_path / name).write_bytes(b"opus")
    monkeypatch.setattr(cache, "read_opus_spectrum",
                        lambda path, **_: raw[Path(path).name])
    monkeypatch.setattr(cache, "cache_path_for_directory",
                        lambda *args, **kwargs: tmp_path / "qc_cache" / "spectra.joblib")
    page = Path(__file__).resolve().parents[1] / "app/pages/1_Spectral_QC.py"
    app = AppTest.from_file(page, default_timeout=60).run()
    app.text_input(key="_rc6_value_qc_dir").set_value(str(tmp_path)).run()
    app.selectbox(key="_rc6_value_qc_count_mode").set_value("Planned count unknown").run()
    next(w for w in app.button if w.label == "Run QC").click().run()
    assert not app.exception
    next(w for w in app.button if w.label == "Open Diagnostics").click().run()
    assert not app.exception
    assert app.selectbox(key="_rc6_value_qc_cross_sample").options == ["NSDA-1"]
    methods = ["Raw Spectra"] + [m for m in PREPROCESSING_NAMES if m != "Raw Spectra"]
    assert app.selectbox(key="_rc6_value_qc_cross_method").options == methods
    for method in methods:
        app.selectbox(key="_rc6_value_qc_cross_method").set_value(method).run()
        assert not app.exception, method
        assert not [w.value for w in app.warning if "Cannot plot" in w.value], method
    # The caption follows both plots and reports the shared range.
    assert any("Both plots use the wavenumber range" in c.value and "450–3998" in c.value
               for c in app.caption)
    # Both panels explain the metrics; the ratio colouring can be switched off.
    guides = [e for e in app.expander if e.label == "How to read these metrics"]
    assert len(guides) == 2
    assert any("rules of thumb" in m.value for m in app.markdown)
    toggle = app.toggle(key="_rc6_value_qc_cross_colour")
    assert toggle.value is True
    toggle.set_value(False).run()
    assert not app.exception


def test_ratio_bands_edges_and_help():
    from soil_mir.services.metric_guide import column_help, ratio_band

    assert [ratio_band(v) for v in (0., 1.5, 1.5000001, 3., 3.0000001, 50.)] == [
        "Consistent", "Consistent", "Systematic offset", "Systematic offset",
        "Large difference", "Large difference"]
    assert ratio_band(None) is None and ratio_band(float("nan")) is None
    assert "clay" in column_help("RMSE 3600–3998 cm⁻¹ (AU)")
    assert "CO₂" in column_help("RMSE 2300–2400 cm⁻¹ (AU)")
    assert column_help("File A") is None


def test_cross_ratio_uses_sample_replicates_or_batch_median(tmp_path, monkeypatch):
    raw = _mixed()
    # NSDA-2 gets one PerkinElmer scan, so it has no PerkinElmer replicate pair;
    # dropping two Bruker scans leaves it no replicate pair at all.
    raw["NSDA-2_1.sp"] = (_signal(PE_AXIS, 1.05, .004), PE_AXIS)
    for name in ("NSDA-2_2_B2.0", "NSDA-2_3_B3.0"):
        del raw[name]
    batch = _batch(tmp_path, monkeypatch, raw, expected=None)
    tables = spectral_qc.evaluate_batch(batch, Criteria())
    summary = tables["Cross-instrument summary"].set_index("Sample ID")
    pairs = tables["Cross-instrument QC"]
    own = summary.loc["NSDA-1"]
    assert own["Replicate basis"] == "This sample"
    assert own["Cross ÷ replicate NRMSE"] == pytest.approx(
        own["Median cross-instrument NRMSE (%)"] / own["Median replicate NRMSE (%)"])
    fallback = summary.loc["NSDA-2"]
    assert fallback["Replicate basis"] == "Batch median"
    replicate = pairs.loc[pairs["Comparison"] != "Cross-instrument", "NRMSE (%)"]
    assert fallback["Cross ÷ replicate NRMSE"] == pytest.approx(
        fallback["Median cross-instrument NRMSE (%)"] / replicate.median())
    cross = pairs.loc[pairs["Sample ID"] == "NSDA-1"]
    rows = cross["Comparison"] == "Cross-instrument"
    np.testing.assert_allclose(cross.loc[rows, "Cross ÷ replicate NRMSE"],
                               cross.loc[rows, "NRMSE (%)"] / own["Median replicate NRMSE (%)"])
    assert cross.loc[~rows, "Cross ÷ replicate NRMSE"].isna().all()
    assert set(pairs["Ratio band"].dropna()) <= {
        "Consistent", "Systematic offset", "Large difference"}


def test_report_explains_metrics_and_colours_bands(tmp_path, monkeypatch):
    from io import BytesIO

    from openpyxl import load_workbook

    batch = _batch(tmp_path, monkeypatch, _mixed(), expected=None)
    criteria = Criteria(nrmse_pass=3., nrmse_fail=6.)
    tables = spectral_qc.evaluate_batch(batch, criteria)
    data = spectral_qc.report_bytes(tables, criteria)
    guide = pd.read_excel(BytesIO(data), sheet_name="How to read").fillna("")
    text = " ".join(guide.astype(str).to_numpy().ravel())
    assert "Pass at or below 3%" in text and "Fail above 6%" in text
    assert "not a published standard" in text and "Systematic offset" in text
    sheet = load_workbook(BytesIO(data))["Cross-instrument summary"]
    header = [c.value for c in sheet[1]]
    band = sheet.cell(row=2, column=header.index("Ratio band") + 1)
    assert band.fill.fgColor.rgb.endswith(
        {"Consistent": "C6EFCE", "Systematic offset": "FFEB9C",
         "Large difference": "FFC7CE"}[band.value])
    assert "How to read" not in pd.ExcelFile(BytesIO(spectral_qc.report_bytes(tables))).sheet_names
