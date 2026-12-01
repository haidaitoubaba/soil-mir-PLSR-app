from io import BytesIO

import numpy as np
import pandas as pd
import pytest

from soil_mir.config import ColumnConfig
from soil_mir.qc import Criteria
from soil_mir.services import spectral_qc
from soil_mir.services.qc_manifest import (
    build_manifest, filter_reference, read_manifest, read_mapping, resolve_groups,
    save_manifest, validate_manifest,
)


def test_mapping_and_frozen_selection(tmp_path, monkeypatch):
    names = ["a.0", "b.1", "c.0"]
    mapping = read_mapping(BytesIO(
        b"File Name,Sample,Replicate\n"
        b"a.0,001,1\nb.1,001,2\nc.0,001,3\n"
    ))
    groups, unmatched, detected = resolve_groups(names, "Auto", mapping)
    assert list(groups) == ["001"] and not unmatched and detected == "Explicit mapping"
    for name in names:
        (tmp_path / name).write_bytes(name.encode())
    axis = np.linspace(600, 4000, 341)
    x = np.sin(axis / 100)
    raw = {names[0]: (x, axis), names[1]: (x, axis), names[2]: (-x, axis)}
    monkeypatch.setattr(
        spectral_qc, "load_spectra_cached", lambda *args, **kwargs: (raw, None)
    )
    batch = spectral_qc.prepare_batch(tmp_path, mapping=mapping)
    criteria = Criteria()
    tables = spectral_qc.evaluate_batch(batch, criteria)
    with pytest.raises(ValueError, match="unresolved"):
        build_manifest(batch, criteria, tables, {}, freeze=True)
    decisions = {
        name: {"decision": "Keep" if name != names[2] else "Exclude", "reason": "review"}
        for name in names
    }
    payload = build_manifest(batch, criteria, tables, decisions, freeze=True)
    path = save_manifest(tmp_path / "QC_Manifest.json", payload)
    restored = read_manifest(path)
    from soil_mir.services.qc_manifest import review_matches_inputs
    assert review_matches_inputs(restored, batch)
    old_preset = {**restored, "input": {**restored["input"], "pattern": "NSSH"}}
    assert review_matches_inputs(old_preset, batch)
    assert not review_matches_inputs({**old_preset, "groups": {}}, batch)
    validate_manifest(restored, tmp_path, frozen=True)
    assert restored["selection"]["retained"] == names[:2]
    columns = ColumnConfig()
    frame = pd.DataFrame({
        columns.reference_file: names,
        columns.sample_id: ["001"] * 3,
        columns.reference_value: [3.] * 3,
    })
    filtered, excluded = filter_reference(frame, columns, restored)
    assert len(filtered) == 2 and excluded == 1
    frame.loc[0, columns.sample_id] = "different"
    with pytest.raises(ValueError, match="conflicts"):
        filter_reference(frame, columns, restored)
    (tmp_path / names[0]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="content changed"):
        validate_manifest(restored, tmp_path, frozen=True)


def test_mapping_missing_id_and_multiple_batches():
    mapping = read_mapping(BytesIO(b"File Name,Sample\na.0,001\n"))
    groups, _, _ = resolve_groups(["a.0"], "Auto", mapping)
    assert groups["001"][0].replicate == 0
    with pytest.raises(ValueError, match="multiple Batch"):
        read_mapping(BytesIO(b"File Name,Sample,Batch\na.0,001,L1\nb.0,001,L2\n"))
    with pytest.raises(ValueError, match="absent"):
        resolve_groups(["b.0"], "Auto", mapping)



def test_qc_filter_calibration_integration(tmp_path, monkeypatch):
    from soil_mir.io.cache import OpusCacheStats
    from soil_mir.services import calibration

    folder = tmp_path / "spectra"
    folder.mkdir()
    names = [f"S1_{i}.0" for i in (1, 2, 3)]
    for name in names:
        (folder / name).write_bytes(name.encode())
    axis = np.linspace(600, 4000, 341)
    x = np.sin(axis / 100)
    raw = {name: (x if i < 2 else -x, axis) for i, name in enumerate(names)}
    monkeypatch.setattr(
        spectral_qc, "load_spectra_cached", lambda *args, **kwargs: (raw, None)
    )
    batch = spectral_qc.prepare_batch(folder)
    criteria = Criteria()
    decisions = {name: {"decision": "Keep" if i < 2 else "Exclude", "reason": "checked"}
                 for i, name in enumerate(names)}
    payload = build_manifest(batch, criteria, spectral_qc.evaluate_batch(batch, criteria),
                             decisions, freeze=True)
    workbook = tmp_path / "reference.xlsx"
    pd.DataFrame({"Sample": ["S1"] * 3, "Reference Value": [3.] * 3, "File Name": names,
                  "Group": ["A"] * 3}).to_excel(workbook, sheet_name="STC", index=False)
    requested = []

    def cache(directory, filenames, cache_root=None, **kwargs):
        requested.extend(filenames)
        return ({n: raw[n] for n in filenames},
                OpusCacheStats(0, len(filenames), len(filenames), None))

    monkeypatch.setattr(calibration, "load_spectra_cached", cache)
    dataset = calibration.load_calibration_dataset(
        folder, workbook, "STC", 600., 4000., False, qc_manifest=payload
    )
    assert requested == names[:2]
    assert dataset.rows == 2 and dataset.unique_samples == 1
    assert set(dataset.sample_ids) == {"S1"}
    assert dataset.qc_manifest_id == payload["manifest_id"]
    assert dataset.excluded_qc_rows == 1
    assert len(list(folder.iterdir())) == 3


def test_manifest_detects_same_size_edit_before_freeze(tmp_path, monkeypatch):
    import os

    names = [f"S1_{i}.0" for i in (1, 2, 3)]
    for name in names:
        (tmp_path / name).write_bytes(b"aaaa")
    axis = np.linspace(600, 4000, 341)
    x = np.sin(axis / 100)
    raw = {name: (x, axis) for name in names}
    monkeypatch.setattr(
        spectral_qc, "load_spectra_cached", lambda *args, **kwargs: (raw, None)
    )
    batch = spectral_qc.prepare_batch(tmp_path)
    criteria = Criteria()
    path = tmp_path / names[0]
    stat = path.stat()
    path.write_bytes(b"bbbb")
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    with pytest.raises(ValueError, match="content changed since QC"):
        build_manifest(batch, criteria, spectral_qc.evaluate_batch(batch, criteria), {})



def test_optional_reason_and_edit_sync(tmp_path, monkeypatch):
    from soil_mir.services.qc_manifest import apply_review_edits

    names = [f"S1_{i}.0" for i in (1, 2, 3)]
    for name in names:
        (tmp_path / name).write_bytes(name.encode())
    axis = np.linspace(600, 4000, 341)
    x = 1 + np.sin(axis / 100)
    # Opposite centered signals with a positive baseline keep NRMSE defined.
    raw = {name: (x if i < 2 else 2 - x, axis) for i, name in enumerate(names)}
    monkeypatch.setattr(
        spectral_qc, "load_spectra_cached", lambda *args, **kwargs: (raw, None)
    )
    batch = spectral_qc.prepare_batch(tmp_path)
    tables = spectral_qc.evaluate_batch(batch, Criteria())
    edits = [{"File Name": name, "Manual decision": "Keep" if i < 2 else "Exclude"}
             for i, name in enumerate(names)]
    decisions = apply_review_edits(tables["File QC"], {}, edits)
    assert all(d["reason"] == "" and d["source"] == "Manual" for d in decisions.values())
    tables = spectral_qc.evaluate_batch(batch, Criteria(), decisions)
    assert tables["Review decisions"]["Manual decision"].tolist() == ["Keep", "Keep", "Exclude"]
    assert tables["Agreed Spectra"]["Manual decision"].tolist() == ["Keep", "Keep"]
    payload = build_manifest(batch, Criteria(), tables, decisions, freeze=True)
    assert payload["selection"]["retained"] == names[:2]
    changed = apply_review_edits(tables["File QC"], decisions, [
        {"File Name": names[2], "Manual decision": "Rescan required"},
    ])
    assert changed[names[0]] == decisions[names[0]]
    assert changed[names[2]]["decision"] == "Rescan required"
    tables = spectral_qc.evaluate_batch(batch, Criteria(), changed)
    assert "Confirmed rescan" in tables["Rescan List"]["Type"].tolist()


def test_export_decision_spectra_copies_and_verifies(tmp_path, monkeypatch):
    from soil_mir.services.qc_manifest import decision_export_rows, export_decision_spectra

    source = tmp_path / "original"
    source.mkdir()
    names = [f"S1_{i}.0" for i in (1, 2, 3)]
    for name in names:
        (source / name).write_bytes(name.encode())
    axis = np.linspace(600, 4000, 341)
    x = np.sin(axis / 100)
    raw = {name: (x, axis) for name in names}
    monkeypatch.setattr(
        spectral_qc, "load_spectra_cached", lambda *args, **kwargs: (raw, None)
    )
    batch = spectral_qc.prepare_batch(source)
    criteria = Criteria()
    decisions = {names[0]: {"decision": "Keep"}, names[1]: {"decision": "Rescan required"}}
    tables = spectral_qc.evaluate_batch(batch, criteria, decisions)
    assert len(decision_export_rows(tables["File QC"], decisions, ["Keep"])) == 1
    target, count = export_decision_spectra(
        batch, tables, decisions, ["Keep", "Rescan required"], tmp_path / "copy", criteria
    )
    assert count == 2
    assert (target / "Keep" / names[0]).read_bytes() == names[0].encode()
    assert (target / "Rescan_required" / names[1]).read_bytes() == names[1].encode()
    assert not (target / "Keep" / names[2]).exists()
    assert len(list(source.iterdir())) == 3
    assert len(pd.read_csv(target / "Exported_Spectra.csv")) == 2
    assert (target / "Export_Settings.json").is_file()
    with pytest.raises(FileExistsError):
        export_decision_spectra(batch, tables, decisions, ["Keep"], target, criteria)
    with pytest.raises(ValueError, match="outside"):
        export_decision_spectra(batch, tables, decisions, ["Keep"], source / "copy", criteria)
    import os

    file = source / names[0]
    stat = file.stat()
    file.write_bytes(b"x" * stat.st_size)
    os.utime(file, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    with pytest.raises(ValueError, match="content changed"):
        export_decision_spectra(
            batch, tables, decisions, ["Keep"], tmp_path / "changed", criteria
        )
    assert not (tmp_path / "changed").exists()


def test_invalid_review_keep_rejected():
    from soil_mir.services.qc_manifest import apply_review_edits

    frame = pd.DataFrame({"File Name": ["a.0", "b.0"], "File Diagnosis": ["Invalid", "Unmatched"]})
    for name in ("a.0", "b.0"):
        with pytest.raises(ValueError, match="Cannot Keep"):
            apply_review_edits(frame, {}, [{"File Name": name, "Manual decision": "Keep"}])


def test_review_history_clear_and_undo():
    from soil_mir.services.qc_manifest import review_history_push, review_history_undo

    original = {"a.0": {"decision": "Keep", "reason": "checked", "source": "Manual"}}
    batch = {**original, "b.0": {
        "decision": "Rescan required", "reason": "suspected",
        "source": "Applied recommendation",
    }}
    history = review_history_push(original, batch, [])
    assert review_history_push(batch, batch, history) is history
    history = review_history_push(batch, {}, history)
    restored, history = review_history_undo({}, history)
    assert restored == batch
    restored, history = review_history_undo(restored, history)
    assert restored == original
    assert not history
    restored, history = review_history_undo(restored, history)
    assert restored == original
    assert not history


def test_review_history_is_bounded_and_isolated():
    from soil_mir.services.qc_manifest import review_history_push, review_history_undo

    history = []
    current = {}
    for i in range(25):
        updated = {"a.0": {"decision": "Keep", "reason": str(i)}}
        history = review_history_push(current, updated, history)
        current = updated
    assert len(history) == 20
    restored, remaining = review_history_undo(current, history)
    assert restored["a.0"]["reason"] == "23"
    restored["a.0"]["reason"] = "changed"
    assert history[-1]["a.0"]["reason"] == "23"
    assert len(remaining) == 19


def test_unreviewed_source_and_pending_recommendation(tmp_path, monkeypatch):
    from soil_mir.services.qc_manifest import decision_export_rows

    names = [f"S1_{i}.0" for i in (1, 2, 3)]
    for name in names:
        (tmp_path / name).write_bytes(name.encode())
    axis = np.linspace(600, 4000, 341)
    raw = {name: (2 + np.sin(axis / 100 + i), axis) for i, name in enumerate(names)}
    monkeypatch.setattr(
        spectral_qc, "load_spectra_cached", lambda *args, **kwargs: (raw, None)
    )
    batch = spectral_qc.prepare_batch(tmp_path)
    decisions = {
        name: {"decision": "Pending review", "source": "Manual", "reason": ""}
        for name in names[:2]
    }
    tables = spectral_qc.evaluate_batch(batch, Criteria(), decisions)
    assert spectral_qc.recommended_reviews(tables, decisions) == decisions
    assert tables["Review decisions"]["Decision source"].tolist() == [
        "Manual", "Manual", "Not reviewed",
    ]
    assert [r["Decision source"] for r in decision_export_rows(
        tables["File QC"], decisions, ["Pending review"]
    )] == ["Manual", "Manual", "Not reviewed"]
    assert tables["Pairwise QC"]["Reference comparison"].tolist() == [True, True, False]


@pytest.mark.parametrize("method,expected_status", [
    ("USDA-style", "Pass"), ("All-pairwise", "Fail"),
])
def test_routine_policy_reference_disagreement(method, expected_status):
    from soil_mir.qc import Scan, policy_decisions

    scans = [Scan(f"r{i}", "S", i) for i in (1, 2, 3)]
    edges = [("r1", "r2", "Pass"), ("r1", "r3", "Pass"), ("r2", "r3", "Fail")]
    criteria = Criteria(decision_strategy="Routine QC", comparison_method=method)
    status, passed, count, decisions, _ = policy_decisions(scans, [], edges, criteria)
    assert status == expected_status
    assert passed == 2 and count == (2 if method == "USDA-style" else 3)
    assert set(decisions.values()) == {"Keep" if status == "Pass" else "Rescan required"}


@pytest.mark.parametrize("states,expected_choice", [
    (("Pass", "Pass", "Pass"), "Keep"),
    (("Pass", "Review", "Pass"), "Rescan required"),
    (("Pass", "Fail", "Fail"), "Rescan required"),
    (("Fail", "Fail", "Fail"), "Rescan required"),
    (("Pass", "Invalid", "Pass"), "Pending review"),
])
def test_routine_whole_sample(states, expected_choice):
    from soil_mir.qc import Scan, policy_decisions

    scans = [Scan(f"r{i}", "S", i) for i in (1, 2, 3)]
    edges = [(a, b, status) for (a, b), status in zip(
        [("r1", "r2"), ("r1", "r3"), ("r2", "r3")], states
    )]
    criteria = Criteria(decision_strategy="Routine QC", comparison_method="USDA-style")
    assert set(policy_decisions(scans, [], edges, criteria)[3].values()) == {expected_choice}


def test_best_passing_pair_and_tie():
    from soil_mir.qc import Scan, policy_decisions

    a, b, c = [Scan(f"r{i}", "S", i) for i in (1, 2, 3)]
    edges = [("r1", "r2", "Pass"), ("r1", "r3", "Pass"), ("r2", "r3", "Fail")]
    criteria = Criteria(decision_strategy="Best passing pair")
    entries = [(a, b, {"r": .999, "nrmse": 2}, ""),
               (a, c, {"r": .998, "nrmse": 1}, ""), (b, c, None, "")]
    assert policy_decisions([a, b, c], entries, edges, criteria)[3] == {
        "r1": "Keep", "r2": "Keep", "r3": "Rescan required",
    }
    entries[1] = (a, c, {"r": .999, "nrmse": 2}, "")
    assert set(policy_decisions([a, b, c], entries, edges, criteria)[3].values()) == {
        "Pending review"
    }


def test_routine_report_and_manifest(tmp_path, monkeypatch):
    names = [f"S1_{i}.0" for i in (1, 2, 3)]
    for name in names:
        (tmp_path / name).write_bytes(name.encode())
    axis = np.linspace(600, 4000, 341)
    raw = {name: (2 + np.sin(axis / 100 + i), axis) for i, name in enumerate(names)}
    monkeypatch.setattr(
        spectral_qc, "load_spectra_cached", lambda *args, **kwargs: (raw, None)
    )
    batch = spectral_qc.prepare_batch(tmp_path)
    criteria = Criteria(decision_strategy="Routine QC", comparison_method="USDA-style")
    tables = spectral_qc.evaluate_batch(batch, criteria)
    decisions = spectral_qc.recommended_reviews(tables, {})
    assert set(d["decision"] for d in decisions.values()) == {"Rescan required"}
    tables = spectral_qc.evaluate_batch(batch, criteria, decisions)
    assert tables["Sample Rescan List"]["Confirmed scope"].tolist() == ["Entire sample"]
    payload = build_manifest(batch, criteria, tables, decisions)
    assert payload["criteria"]["comparison_method"] == "USDA-style"
    assert payload["criteria"]["decision_strategy"] == "Routine QC"


def test_reference_review_round_trip_and_historical_selection(tmp_path):
    from soil_mir.services.qc_manifest import (
        manifest_id, review_matches_criteria, saved_score_method,
    )

    values = np.linspace(1, 2, 200)
    for rep in range(1, 4):
        pd.DataFrame({"cm-1": np.linspace(595, 4005, len(values)), "absorbance": values}).to_csv(
            tmp_path / f"S_{rep}.csv", index=False,
        )
    batch = spectral_qc.prepare_batch(tmp_path)
    first = Criteria(decision_strategy="Routine QC", comparison_method="USDA-style")
    average = Criteria(decision_strategy="Routine QC", comparison_method="USDA-style",
                       reference_mode="Sample average")
    reviews = {"S_1.csv": {"decision": "Keep", "reason": "original review"}}
    tables = spectral_qc.evaluate_batch(batch, average, reviews)
    saved = build_manifest(batch, average, tables, reviews, freeze=True)
    assert saved["score_rules"]["USDA comparison"] == ">="
    assert saved["criteria"]["reference_mode"] == "Sample average"
    assert len(saved["automatic_results"]["USDA Scan Scores"]) == 3
    assert review_matches_criteria(saved, average)
    assert not review_matches_criteria(saved, first)
    # A schema-1 archive keeps its own identity, frozen choices and strict Pearson meaning.
    historical = {**saved, "schema": 1, "criteria": dict(saved["criteria"])}
    for key in ("reference_mode", "usda_algorithm"):
        del historical["criteria"][key]
    del historical["score_rules"]
    historical["manifest_id"] = manifest_id(historical)
    old = read_manifest(save_manifest(tmp_path / "old.json", historical))
    validate_manifest(old, tmp_path, frozen=True)
    assert "Historical Pearson" in saved_score_method(old)
    assert old["selection"] == saved["selection"] and old["decisions"] == reviews
    assert not review_matches_criteria(old, first)


def test_long_table_export_preserves_measured_scan_weights(tmp_path):
    from soil_mir.quick_compare import read_scan_weights
    from soil_mir.services.qc_manifest import export_decision_spectra

    folder = tmp_path / "source"
    folder.mkdir()
    axis = np.linspace(590, 4010, 512)
    frames = [pd.DataFrame({
        "scan_id": f"S_{rep}", "wavenumber_cm_1": axis,
        "absorbance": 1 + np.sin(axis / 100 + rep / 100), "ASS": weight,
    }) for rep, weight in enumerate([32, 96], 1)]
    pd.concat(frames).to_csv(folder / "runs.csv", index=False)
    batch = spectral_qc.prepare_batch(folder, expected=2)
    rule = Criteria(decision_strategy="Routine QC", comparison_method="USDA-style",
                    reference_mode="Sample average")
    tables = spectral_qc.evaluate_batch(batch, rule)
    choices = {name: {"decision": "Keep"} for name in batch.raw}
    out, _ = export_decision_spectra(batch, tables, choices, ["Keep"], tmp_path / "out", rule)
    index = pd.read_csv(out / "Exported_Spectra.csv")
    assert index["USDA score (%)"].min() > 99.6
    exported = [p.name for p in (out / "Keep").glob("scan_*.csv")]
    assert sorted(read_scan_weights(out / "Keep", exported).values()) == [
        (32, "CSV ASS"), (96, "CSV ASS"),
    ]
