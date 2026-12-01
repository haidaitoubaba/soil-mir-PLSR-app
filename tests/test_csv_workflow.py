from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from soil_mir.io.scan_sources import match_scan_keys
from soil_mir.io.spectra import list_spectrum_names, read_spectrum
from soil_mir.qc import Criteria
from soil_mir.services.calibration import load_calibration_dataset
from soil_mir.services.qc_manifest import (
    build_manifest, export_decision_spectra, read_mapping, validate_manifest,
)
from soil_mir.services.spectral_qc import evaluate_batch, prepare_batch


def long_table(folder):
    file = folder / "spectra.csv"
    axis = np.linspace(600, 4000, 171)
    frames = []
    for lab in ("A", "B"):
        for sample in ("001", "002", "003"):
            for rep in range(1, 4):
                scan = f"{lab}_{sample}_{rep}.0"
                frames.append(pd.DataFrame({
                    "spectrum_id": scan, "laboratory": lab, "sample_id": sample,
                    "source_replicate": rep, "wavenumber_cm_1": axis,
                    "absorbance": np.sin(axis / 250) + int(sample),
                }))
    pd.concat(frames).to_csv(file, index=False)
    return file


def test_qc_matrix_selection_survives_freeze_export_and_modeling(tmp_path):
    folder = tmp_path / "spectra"
    folder.mkdir()
    file = long_table(folder)
    with pytest.raises(ValueError, match="laboratory"):
        prepare_batch(folder)
    batch = prepare_batch(folder, laboratory="A")
    assert len(batch.inventory) == 9
    criteria = Criteria()
    tables = evaluate_batch(batch, criteria)
    all_scans = tables["File QC"]["File Name"].tolist()
    excluded = all_scans[0]
    reviews = {key: {"decision": "Exclude" if key == excluded else "Keep"} for key in all_scans}
    manifest = build_manifest(batch, criteria, tables, reviews, freeze=True)
    validate_manifest(manifest, folder, frozen=True)
    out, count = export_decision_spectra(batch, tables, reviews, ["Exclude"],
                                         tmp_path / "export", criteria)
    assert count == 1
    index = pd.read_csv(out / "Exported_Spectra.csv").iloc[0]
    assert index["File Name"] == excluded
    exported = read_spectrum(out / index["Relative path"])
    for expected, actual in zip(batch.raw[excluded], exported):
        np.testing.assert_allclose(expected, actual, atol=1e-14, rtol=0)

    exported_folder = (out / index["Relative path"]).parent
    mapping = read_mapping(exported_folder / "Identity_mapping.csv")
    restored = prepare_batch(exported_folder, mapping=mapping)
    assert list(restored.groups) == ["001"]

    frame = pd.DataFrame([
        {"Sample": sample, "File Name": scan.filename.split("::")[1],
         "Reference Value": int(sample), "Group": "A"}
        for sample, scans in batch.groups.items() for scan in scans
    ])
    workbook = tmp_path / "reference.xlsx"
    frame.to_excel(workbook, sheet_name="TC", index=False)
    data = load_calibration_dataset(folder, workbook, "TC", 600, 4000, False,
                                    qc_manifest=manifest)
    assert data.X.shape == (8, 171)
    with pytest.raises(ValueError, match="same scan"):
        match_scan_keys([excluded, excluded.split("::")[1]], list_spectrum_names(folder))
    with file.open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="content changed"):
        validate_manifest(manifest, folder, frozen=True)


def test_csv_setup_to_qc_overview_with_mixed_patterns(tmp_path):
    axis = np.linspace(600, 4000, 171)
    for key in ["471-H1-1", "471-H2-2", "471-H3-3",
                "25333XS01", "25333XS02", "25333XS03", "25333XS04"]:
        pd.DataFrame({"cm-1": axis, "absorbance": np.sin(axis / 200)}).to_csv(
            tmp_path / f"{key}.csv", index=False)
    page = Path(__file__).resolve().parents[1] / "app/pages/1_Spectral_QC.py"
    app = AppTest.from_file(page, default_timeout=45).run()
    app.text_input(key="_rc6_value_qc_dir").set_value(str(tmp_path)).run()
    assert "NSSH" not in app.selectbox(key="_rc6_value_qc_pattern").options
    app.selectbox(key="_rc6_value_qc_count_mode").set_value("Planned count unknown").run()
    next(w for w in app.button if w.label == "Run QC").click().run()
    assert not app.exception
    assert app.session_state["rc6_section_qc"] == "Overview"
    batch = app.session_state["qc_data"]
    assert {s: len(g) for s, g in batch.groups.items()} == {"471": 3, "25333": 4}
    assert batch.expected is None
