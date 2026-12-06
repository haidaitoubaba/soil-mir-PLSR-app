import json
from pathlib import Path

import pandas as pd
import pytest
from pe_sp_fixture import write_pe_sp
from streamlit.testing.v1 import AppTest
from test_cross_instrument_qc import _batch, _mixed
from test_qc_sections import PAGE, button, section

from soil_mir.config import ColumnConfig
from soil_mir.io import cache
from soil_mir.qc import Criteria
from soil_mir.services import spectral_qc
from soil_mir.services.qc_manifest import (
    batch_instruments, build_manifest, check_retained_counts, export_decision_spectra,
    criteria_dict, filter_reference, fingerprints, input_settings, manifest_id,
    review_selection, scan_instrument, validate_manifest,
)

INSTRUMENTS = ["Bruker", "PerkinElmer"]
INSTRUMENT_RADIO = "_rc6_value_qc_calibration_instrument"
FREEZE = "Freeze reviewed spectra for calibration"


@pytest.fixture
def mixed_batch(tmp_path, monkeypatch):
    return _batch(tmp_path, monkeypatch, _mixed(), expected=3,
                  expected_overrides={"NSDA-1 [PerkinElmer]": 2})


@pytest.mark.parametrize("instrument", INSTRUMENTS)
def test_mixed_review_selection(mixed_batch, instrument):
    chosen = sorted(name for name, _, _ in mixed_batch.inventory
                    if scan_instrument(name) == instrument)
    other = sorted(name for name, _, _ in mixed_batch.inventory
                   if scan_instrument(name) != instrument)
    decisions = {chosen[0]: {"decision": "Keep"}, other[0]: {"decision": "Exclude"}}
    tables = spectral_qc.evaluate_batch(mixed_batch, Criteria(), decisions)
    assert batch_instruments(mixed_batch) == INSTRUMENTS
    _, selection = review_selection(mixed_batch, tables, decisions, instrument=instrument)
    assert selection["instrument"] == instrument
    assert selection["retained"] == chosen
    assert selection["not_included"] == other
    assert selection["excluded"] == selection["pending"] == []
    assert selection["retained_counts"] == {
        key: len(scans) for key, scans in mixed_batch.groups.items()
        if key.endswith(f" [{instrument}]")
    }

    _, preview = review_selection(mixed_batch, tables, decisions)
    assert preview["instrument"] is None and preview["not_included"] == []
    assert preview["retained"] == sorted(chosen + other[1:])
    assert preview["excluded"] == other[:1]
    assert set(preview["retained_counts"]) == set(mixed_batch.groups)


def test_mixed_freeze_requires_known_instrument(mixed_batch):
    tables = spectral_qc.evaluate_batch(mixed_batch, Criteria())
    message = r"^Choose the instrument to use for calibration\.$"
    with pytest.raises(ValueError, match=message):
        review_selection(mixed_batch, tables, {}, freeze=True)
    with pytest.raises(ValueError, match=message):
        review_selection(mixed_batch, tables, {}, instrument="CSV")


@pytest.mark.parametrize("instrument", INSTRUMENTS)
def test_mixed_manifest_filters_reference(mixed_batch, instrument):
    criteria = Criteria(decision_strategy="Routine QC")
    tables = spectral_qc.evaluate_batch(mixed_batch, criteria)
    payload = build_manifest(mixed_batch, criteria, tables, {}, freeze=True, instrument=instrument)
    assert validate_manifest(payload, mixed_batch.directory, frozen=True) == payload
    reference = pd.DataFrame([
        {"File Name": name, "Sample": "NSDA-1", "Reference Value": 1.}
        for name, _, _ in mixed_batch.inventory if name.startswith("NSDA-1_")
    ])
    assert all(payload["groups"][name]["sample"] == "NSDA-1" for name in reference["File Name"])
    columns = ColumnConfig()
    filtered, dropped = filter_reference(reference, columns, payload)
    pd.testing.assert_frame_equal(
        filtered, reference[reference["File Name"].map(scan_instrument) == instrument],
    )
    assert dropped == len(reference) - len(filtered)
    check_retained_counts(filtered, columns, payload)

    selection = payload["selection"]
    omitted = selection["not_included"]
    retained = selection["retained"]
    for changes in (
        {"not_included": omitted[1:]},
        {"not_included": [*omitted, retained[0]]},
        {"excluded": omitted[:1]},
        {"excluded": retained[:1]},
    ):
        invalid = {**payload, "selection": {**selection, **changes}}
        invalid["manifest_id"] = manifest_id(invalid)
        with pytest.raises(ValueError, match="incomplete or inconsistent"):
            validate_manifest(invalid, mixed_batch.directory, frozen=True)


def test_mixed_single_exception_uses_real_sample_id(mixed_batch):
    criteria = Criteria()
    decisions = {"NSDA-1_1.sp": {"decision": "Keep"}, "NSDA-1_2.sp": {"decision": "Exclude"}}
    tables = spectral_qc.evaluate_batch(mixed_batch, criteria, decisions)
    payload = build_manifest(mixed_batch, criteria, tables, decisions, freeze=True,
                             allow_single=True, instrument="PerkinElmer")
    selection = payload["selection"]
    assert selection["retained_counts"] == {"NSDA-1 [PerkinElmer]": 1}
    assert selection["single_exceptions"] == ["NSDA-1"]
    validate_manifest(payload, mixed_batch.directory, frozen=True)
    reference = pd.DataFrame({"File Name": ["NSDA-1_1.sp", "NSDA-1_2.sp", "NSDA-1_1_A1.0"],
                              "Sample": ["NSDA-1"] * 3, "Reference Value": [1.] * 3})
    filtered, dropped = filter_reference(reference, ColumnConfig(), payload)
    assert filtered["File Name"].tolist() == ["NSDA-1_1.sp"] and dropped == 2
    check_retained_counts(filtered, ColumnConfig(), payload)


@pytest.mark.parametrize("instrument", INSTRUMENTS)
def test_single_instrument_retains_legacy_manifest(tmp_path, monkeypatch, instrument):
    raw = {name: spectrum for name, spectrum in _mixed().items()
           if name.startswith("NSDA-1_") and scan_instrument(name) == instrument}
    batch = _batch(tmp_path, monkeypatch, raw, expected=len(raw))
    criteria = Criteria()
    tables = spectral_qc.evaluate_batch(batch, criteria)
    names = sorted(raw)
    expected_groups = {
        name: {"sample": "NSDA-1", "replicate": i,
               "well": f"A{i}" if instrument == "Bruker" else ""}
        for i, name in enumerate(names, 1)
    }
    selection = {
        "frozen": False, "retained": names, "excluded": [], "pending": [],
        "retained_counts": {"NSDA-1": len(names)}, "min_retained": 2, "single_exceptions": [],
    }
    assert not batch_instruments(batch)
    assert review_selection(batch, tables, {}) == (expected_groups, selection)
    with pytest.raises(ValueError, match="Choose the instrument"):
        review_selection(batch, tables, {}, instrument=instrument)
    payload = build_manifest(batch, criteria, tables, {}, freeze=True)
    dynamic_fields = {"created_utc", "manifest_id", "software_version"}
    assert {key: value for key, value in payload.items() if key not in dynamic_fields} == {
        "schema": 2, "input": input_settings(batch), "criteria": criteria_dict(criteria),
        "score_rules": {
            "USDA algorithm": criteria.usda_algorithm, "USDA reference": criteria.reference_mode,
            "USDA comparison": ">=", "All-pairwise Pearson comparison": ">",
            "Score unit": "percent", "Decision precision": "unrounded",
        },
        "files": fingerprints(batch), "groups": expected_groups, "decisions": {},
        "automatic_results": {
            key: json.loads(tables[key].to_json(orient="records", double_precision=15))
            for key in ("Sample QC", "Pairwise QC", "Regional QC", "File QC", "Rescan List",
                        "Agreed Spectra", "Review decisions", "Method Comparison",
                        "Threshold Sensitivity", "Sample Rescan List", "USDA Scan Scores")
        },
        "selection": {**selection, "frozen": True},
    }
    validate_manifest(payload, tmp_path, frozen=True)


def _write_spectra(directory, raw, monkeypatch):
    directory.mkdir()
    for name, (values, _) in raw.items():
        if name.endswith(".sp"):
            write_pe_sp(directory / name, values, 4000., 450., sample_name=name[:-5])
        else:
            (directory / name).write_bytes(b"opus")
    monkeypatch.setattr(cache, "read_opus_spectrum", lambda path, **_: raw[Path(path).name])
    monkeypatch.setattr(cache, "cache_path_for_directory",
                        lambda *args, **kwargs: directory.parent / "qc_cache" / "spectra.joblib")


def test_export_mixed_decisions_uses_real_ids_and_group_counts(tmp_path, monkeypatch):
    raw = _mixed()
    source = tmp_path / "spectra"
    _write_spectra(source, raw, monkeypatch)
    # A long-table scan triggers Identity_mapping.csv for this decision folder.
    values, axis = raw["NSDA-1_1.sp"]
    pd.DataFrame({"spectrum_id": "scan-1", "sample_id": "NSDA-1", "source_replicate": 1,
                  "wavenumber_cm_1": axis, "absorbance": values}).to_csv(
        source / "matrix.csv", index=False,
    )
    batch = spectral_qc.prepare_batch(
        source, cache_root=tmp_path / "qc_cache",
        expected_overrides={"NSDA-1 [PerkinElmer]": 2, "NSDA-1 [CSV]": 4},
    )
    criteria = Criteria()
    tables = spectral_qc.evaluate_batch(batch, criteria)
    target, count = export_decision_spectra(
        batch, tables, {}, ["Pending review"], tmp_path / "export", criteria,
    )
    exported = pd.read_csv(target / "Exported_Spectra.csv").set_index("File Name")
    mapping = pd.read_csv(target / "Pending_review" / "Identity_mapping.csv").set_index(
        "Source scan key"
    )
    ids = {scan.filename: scan.sample for scans in batch.groups.values() for scan in scans}
    assert count == len(ids)
    assert exported["Sample"].to_dict() == mapping["Sample"].to_dict() == ids
    assert mapping["Expected replicates"].to_dict() == {
        name: {"Bruker": 3, "PerkinElmer": 2, "CSV": 4}[scan_instrument(name)] for name in ids
    }


@pytest.mark.parametrize("mixed", [True, False])
def test_spectral_qc_calibration_instrument(tmp_path, monkeypatch, mixed):
    raw = {name: spectrum for name, spectrum in _mixed().items() if mixed or name.endswith(".0")}
    source, output = tmp_path / "spectra", tmp_path / "output"
    _write_spectra(source, raw, monkeypatch)
    app = AppTest.from_file(PAGE, default_timeout=60).run()
    app.text_input(key="_rc6_value_qc_dir").set_value(str(source)).run()
    app.text_input(key="_rc6_value_qc_output").set_value(str(output)).run()
    app.selectbox(key="_rc6_value_qc_count_mode").set_value("Planned count unknown").run()
    button(app, "Run QC").click().run()
    assert not app.exception
    section(app, "Calibration")
    if not mixed:
        assert all(widget.key != INSTRUMENT_RADIO for widget in app.radio)
        return

    def confirm():
        return next(w for w in app.checkbox if w.label.startswith("Confirm suggested Keep"))

    assert app.radio(key=INSTRUMENT_RADIO).options == INSTRUMENTS
    assert app.radio(key=INSTRUMENT_RADIO).value is None
    assert any(item.value == "Choose the instrument for calibration." for item in app.info)
    assert any("Retained: 8; excluded: 0; pending: 0" in item.value for item in app.markdown)
    confirm().check().run()
    assert app.radio(key=INSTRUMENT_RADIO).value is None and button(app, FREEZE).disabled
    for instrument in INSTRUMENTS:
        app.radio(key=INSTRUMENT_RADIO).set_value(instrument).run()
        assert not app.exception
        assert "qc_frozen" not in app.session_state
        assert button(app, FREEZE).disabled and not confirm().value
        chosen = sorted(name for name in raw if scan_instrument(name) == instrument)
        omitted = len(raw) - len(chosen)
        assert any(f"not included (other instrument): {omitted}" in item.value
                   for item in app.markdown)
        confirm().check().run()
        button(app, FREEZE).click().run()
        assert not app.exception and not app.error
        path = Path(app.session_state["qc_frozen"])
        assert path.parent.parent == output and path.name == "QC_Manifest.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["selection"]["instrument"] == instrument
        reviewed = pd.read_csv(path.with_name("Reviewed_Spectra.csv"))
        assert reviewed["File Name"].tolist() == chosen
        assert reviewed["Sample"].tolist() == [name.split("_")[0] for name in chosen]
