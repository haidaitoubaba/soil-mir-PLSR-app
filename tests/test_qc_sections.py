from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

from soil_mir.services import spectral_qc
from soil_mir.ui_navigation import section_key


PAGE = Path(__file__).resolve().parents[1] / "app" / "pages" / "1_Spectral_QC.py"


def button(app, label):
    return next(w for w in app.button if w.label == label)


def section(app, value):
    app.button(key=section_key("qc", value)).click().run()
    assert not app.exception


def test_qc_output_and_single_export_have_independent_destinations(tmp_path, monkeypatch):
    import csv
    from soil_mir.services import local_paths

    sources = [tmp_path / parent / "scans" for parent in ("first", "second")]
    for source in sources:
        source.mkdir(parents=True)
        axis = np.linspace(500, 4100, 341)
        for rep in (1, 2, 3):
            np.savetxt(source / f"S_{rep}.csv", np.c_[axis, 1 + np.sin(axis / 100)],
                       delimiter=",", header="wavenumber_cm_1,absorbance", comments="")
    custom = tmp_path / "QC 文件夹"
    once = tmp_path / "one export"
    blocked = tmp_path / "existing file"
    blocked.write_text("keep", encoding="utf-8")
    selections = iter([None, custom, blocked, once])
    monkeypatch.setattr(local_paths, "choose_local_path", lambda *a, **kw: next(selections))
    app = AppTest.from_file(PAGE, default_timeout=60).run()
    def output_value():
        return app.text_input(key="_rc6_value_qc_output").value

    for source in sources:
        app.text_input(key="_rc6_value_qc_dir").set_value(str(source)).run()
        assert output_value() == ""
    app.button(key="qc_browse_output").click().run()
    assert output_value() == ""
    app.button(key="qc_browse_output").click().run()
    app.text_input(key="_rc6_value_qc_dir").set_value(str(sources[0])).run()
    assert output_value() == str(custom)
    app.button(key="qc_default_output").click().run()
    assert output_value() == str(sources[0].parent / "Spectral_QC")
    app.text_input(key="_rc6_value_qc_output").set_value(str(custom)).run()
    button(app, "Run QC").click().run()
    assert not app.exception
    name = "S_2.csv"
    original = (sources[0] / name).read_bytes()
    decisions = {name: {"decision": "Rescan required", "reason": "rescan this acquisition"}}
    app.session_state["qc_reviews"] = decisions
    section(app, "Export")
    app.multiselect(key="_rc6_value_qc_export_choices").set_value(["Rescan required"]).run()
    assert any("1 spectrum selected" in item.value for item in app.markdown)
    assert button(app, "Export selected spectra").disabled
    app.button(key="qc_browse_export").click().run()
    button(app, "Export selected spectra").click().run()
    assert app.error and app.text_input(key="_rc6_value_qc_export_parent").value == str(blocked)
    app.button(key="qc_browse_export").click().run()
    assert not once.exists()
    button(app, "Export selected spectra").click().run()
    assert not app.exception
    first = Path(app.session_state["qc_export_folder"])
    assert first.parent == once
    assert [path.name for path in first.rglob("S_*.csv")] == [name]
    with (first / "Exported_Spectra.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [(row["File Name"], row["Decision"]) for row in rows] == [(name, "Rescan required")]
    assert (first / rows[0]["Relative path"]).read_bytes() == original
    assert (sources[0] / name).read_bytes() == original
    assert app.text_input(key="_rc6_value_qc_export_parent").value == ""
    assert button(app, "Export selected spectra").disabled
    app.button(key="qc_default_export").click().run()
    button(app, "Export selected spectra").click().run()
    assert not app.exception
    assert Path(app.session_state["qc_export_folder"]).parent == custom
    assert app.session_state["rc6_value_qc_output"] == str(custom)
    assert app.session_state["qc_reviews"] == decisions


def test_qc_sections_keep_batch_review_and_filter(tmp_path, monkeypatch):
    names = [f"S1_{i}.0" for i in (1, 2, 3)]
    for name in names:
        (tmp_path / name).write_bytes(name.encode())
    axis = np.linspace(600, 4000, 341)
    raw = {name: (1 + np.sin(axis / 100), axis) for name in names}
    reads = []
    evaluations = []
    original = spectral_qc.evaluate_batch

    def read(*args, **kwargs):
        reads.append(True)
        return raw, None

    def evaluate(*args, **kwargs):
        evaluations.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(spectral_qc, "load_spectra_cached", read)
    monkeypatch.setattr(spectral_qc, "evaluate_batch", evaluate)
    app = AppTest.from_file(PAGE, default_timeout=30).run()
    assert not app.exception
    app.text_input(key="_rc6_value_qc_dir").set_value(str(tmp_path)).run()
    assert not app.exception
    button(app, "Run QC").click().run()
    assert not app.exception
    assert app.session_state["rc6_section_qc"] == "Overview"
    assert len(reads) == len(evaluations) == 1

    section(app, "Review")
    button(app, "Apply recommended decisions to unreviewed files").click().run()
    assert not app.exception
    assert len(app.session_state["qc_reviews"]) == 3
    assert len(evaluations) == 2
    section(app, "Diagnostics")
    app.radio(key="_rc6_value_qc_comparison_view").set_value("Disagreements").run()
    assert not app.exception
    assert app.session_state["rc6_section_qc"] == "Diagnostics"
    assert len(app.session_state["qc_reviews"]) == 3
    section(app, "Export")
    section(app, "Calibration")
    section(app, "Setup")
    assert app.text_input(key="_rc6_value_qc_dir").value == str(tmp_path)
    section(app, "Diagnostics")
    assert app.radio(key="_rc6_value_qc_comparison_view").value == "Disagreements"
    assert len(reads) == 1
    assert len(evaluations) == 2

    # Source inventory changes invalidate the current QC batch without rereading spectra.
    (tmp_path / names[0]).write_bytes(b"changed")
    section(app, "Export")
    assert any("Input files have changed" in w.value for w in app.warning)
    assert not any(w.label == "Save Excel QC report" for w in app.button)
    assert len(reads) == 1


def test_quick_reference_changes_review_and_saved_snapshot(tmp_path, monkeypatch):
    import io
    import json

    import pandas as pd
    from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage

    from soil_mir.services.qc_manifest import manifest_id

    downloads = {}
    store_file = MemoryMediaFileStorage.load_and_get_id

    def capture_file(storage, path_or_data, mimetype, kind, filename=None):
        result = store_file(storage, path_or_data, mimetype, kind, filename)
        if filename and filename.startswith("USDA_Scan_Scores_"):
            downloads["scores"] = path_or_data
        return result

    monkeypatch.setattr(MemoryMediaFileStorage, "load_and_get_id", capture_file)
    axis = np.linspace(500., 4100., 901)
    for rep in (1, 2, 3):
        values = 1 + np.sin(axis / 170.) + rep * .001 * np.cos(axis / 70.)
        np.savetxt(tmp_path / f"S_{rep}.csv", np.column_stack((axis, values)),
                   delimiter=",", header="wavenumber_cm_1,absorbance", comments="")
    output = tmp_path / "output"
    app = AppTest.from_file(PAGE, default_timeout=30).run()
    app.text_input(key="_rc6_value_qc_dir").set_value(str(tmp_path)).run()
    app.text_input(key="_rc6_value_qc_output").set_value(str(output)).run()
    assert app.radio(key="_rc6_value_qc_reference_mode").value == "Replicate 1"
    button(app, "Run QC").click().run()
    assert not app.exception
    scores = app.session_state["rc6_qc_tables"]["USDA Scan Scores"]
    assert scores["Self comparison"].sum() == 1 and scores["Required comparison"].sum() == 2
    reference_row = scores[scores["Self comparison"]].iloc[0]
    assert reference_row["Score status"] == "Pass"
    assert round(reference_row["USDA score (%)"], 2) == 100
    section(app, "Review")
    button(app, "Apply recommended decisions to unreviewed files").click().run()
    assert len(app.session_state["qc_reviews"]) == 3
    section(app, "Export")
    app.radio(key="_rc6_value_qc_export_view").set_value("USDA scan scores").run()
    assert not app.exception
    csv_scores = pd.read_csv(io.BytesIO(downloads["scores"]))
    assert csv_scores["File Name"].tolist() == scores["File Name"].tolist()
    assert np.allclose(csv_scores["USDA score (%)"], scores["USDA score (%)"], atol=1e-12)
    button(app, "Save Excel QC report").click().run()
    exported = pd.read_excel(next(output.glob("Spectral_QC_Report_*.xlsx")), "USDA Scan Scores")
    assert exported["Score status"].tolist() == scores["Score status"].tolist()
    assert np.allclose(exported["USDA score (%)"], scores["USDA score (%)"], atol=1e-12)
    button(app, "Save review snapshot").click().run()
    original = json.loads(next(output.glob("QC_*/QC_Manifest.json")).read_text())
    section(app, "Calibration")
    confirm = next(w for w in app.checkbox if w.label.startswith("Confirm suggested Keep"))
    confirm.check().run()
    button(app, "Freeze reviewed spectra for calibration").click().run()
    assert not app.exception
    frozen = json.loads(Path(app.session_state["qc_frozen"]).read_text())
    assert frozen["selection"]["frozen"] and len(frozen["selection"]["retained"]) == 3
    section(app, "Setup")
    app.radio(key="_rc6_value_qc_reference_mode").set_value("Sample average").run()
    section(app, "Diagnostics")
    assert "qc_frozen" not in app.session_state and not app.session_state["qc_reviews"]
    scores = app.session_state["rc6_qc_tables"]["USDA Scan Scores"]
    assert scores["Required comparison"].sum() == 3 and scores["Weight"].eq(1).all()
    assert scores["Weighting"].eq("Equal weights (default 1)").all()
    assert "Only all-pairwise passed" in app.radio(key="_rc6_value_qc_comparison_view").options
    section(app, "Export")
    # Historical snapshot fixture retains its recorded results and decisions.
    historical = dict(frozen, schema=1)
    historical["automatic_results"] = {
        "Sample QC": [{"Sample ID": "S", "Sample QC": "Pass"}],
        "Review decisions": [{"File Name": "S_1.csv", "Manual decision": "Keep"}],
    }
    historical["criteria"] = {k: v for k, v in original["criteria"].items()
                              if k not in {"usda_algorithm", "reference_mode"}}
    historical["manifest_id"] = manifest_id(historical)
    uploader = app.file_uploader[0]
    uploader.upload("older.json", json.dumps(historical).encode(), "application/json").run()
    assert not app.exception
    assert any("Historical Pearson" in w.value for w in app.markdown)
    assert any("read-only" in w.value for w in app.info)
    assert any("Frozen selection" in w.value for w in app.caption)
    assert not any(w.label == "Restore saved review" for w in app.button)
    assert not app.session_state["qc_reviews"]
    section(app, "Setup")
    app.radio(key="_rc6_value_qc_reference_mode").set_value("Replicate 1").run()
    section(app, "Export")
    app.file_uploader[0].clear().upload(
        "current.json", json.dumps(original).encode(), "application/json"
    ).run()
    button(app, "Restore saved review").click().run()
    assert not app.exception
    assert app.session_state["qc_reviews"] == original["decisions"]


def test_changed_weight_source_invalidates_average_review(tmp_path):
    import os

    axis = np.linspace(500., 4100., 201)
    files = [tmp_path / f"S_{rep}.csv" for rep in (1, 2)]
    for f in files:
        np.savetxt(f, np.column_stack((axis, 1.2 + np.sin(axis / 100.))), delimiter=",",
                   header="wavenumber_cm_1,absorbance", comments="")
    app = AppTest.from_file(PAGE, default_timeout=30).run()
    app.text_input(key="_rc6_value_qc_dir").set_value(str(tmp_path)).run()
    app.number_input(key="_rc6_value_qc_expected").set_value(2).run()
    button(app, "Run QC").click().run()
    section(app, "Review")
    button(app, "Apply recommended decisions to unreviewed files").click().run()
    assert len(app.session_state["qc_reviews"]) == 2
    section(app, "Setup")
    f = files[0]
    stat = f.stat()
    data = f.read_bytes()
    pos = data.index(b",", data.index(b"\n")) + 3
    f.write_bytes(data[:pos] + b"5" + data[pos + 1:])
    os.utime(f, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    app.radio(key="_rc6_value_qc_reference_mode").set_value("Sample average").run()
    assert not app.exception
    assert any("Run QC again in Setup" in w.value for w in app.error)
    assert app.session_state["rc7_qc_stale_reason"]
    assert not app.session_state["qc_reviews"] and "rc6_qc_tables" not in app.session_state
    section(app, "Export")
    assert not any(w.label == "Save Excel QC report" for w in app.button)
