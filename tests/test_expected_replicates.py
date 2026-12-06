from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from soil_mir.qc import Criteria, Scan
from soil_mir.services import qc_manifest, spectral_qc
from soil_mir.services.qc_manifest import (
    ExpectedGuess, build_manifest, detect_expected, resolve_expected, review_matches_inputs,
    split_instruments,
)
from soil_mir.ui_navigation import section_key
from test_cross_instrument_qc import PE_AXIS, _batch, _mixed, _signal

PAGE = Path(__file__).resolve().parents[1] / "app/pages/1_Spectral_QC.py"
EXPECTED_KEY = "_rc6_value_qc_expected"
INSTRUMENT_TARGETS = {"Bruker": 3, "PerkinElmer": 2}


def _scans(sample, count, suffix="0"):
    return [Scan(f"{sample}_{rep}.{suffix}", sample, rep) for rep in range(1, count + 1)]


@pytest.mark.parametrize(
    ("distribution", "target", "consistent"),
    [
        ({2: 5}, 2, True),
        ({3: 5}, 3, True),
        ({4: 5}, 4, True),
        ({5: 5}, 5, True),
        ({2: 48, 1: 1}, 2, True),
        ({2: 5, 3: 5}, 3, False),
        ({3: 30, 2: 10}, 3, False),
        ({2: 4, 3: 1}, 2, False),
        ({1: 5}, 2, False),
        ({2: 2, 3: 2, 4: 1, 5: 1, 6: 1, 7: 1, 8: 1, 9: 1, 10: 1}, 3, False),
    ],
)
def test_detect_expected_single_instrument(distribution, target, consistent):
    groups = {f"S{count}-{i}": _scans(f"S{count}-{i}", count)
              for count, frequency in distribution.items() for i in range(frequency)}
    assert detect_expected(groups) == {None: ExpectedGuess(target, consistent, distribution)}


@pytest.mark.parametrize(("suffix", "instrument"), [("0", "Bruker"), ("csv", "CSV")])
def test_detect_expected_split_instruments(suffix, instrument):
    groups = split_instruments({"X": _scans("X", 3, suffix) + _scans("X", 2, "sp")})
    assert detect_expected(groups) == {
        instrument: ExpectedGuess(3, True, {3: 1}),
        "PerkinElmer": ExpectedGuess(2, True, {2: 1}),
    }


def test_detect_expected_empty():
    assert detect_expected({}) == {}


def test_resolve_expected_precedence():
    groups = split_instruments({
        "Mapped": _scans("Mapped", 3) + _scans("Mapped", 2, "sp"),
        "Edited": _scans("Edited", 3, "sp"),
        "Other": _scans("Other", 2, "sp"),
    })
    mapping = {
        "Mapped_1.0": {"sample": "Mapped", "expected": 5},
        "Mapped_2.0": {"sample": "Mapped [Bruker]", "expected": 6},
        "Edited_1.sp": {"sample": "Edited", "expected": 7},
    }
    assert resolve_expected(
        groups, 3, mapping, {"Edited [PerkinElmer]": 4}, {"PerkinElmer": 2},
    ) == {
        "Mapped [Bruker]": 6, "Mapped [PerkinElmer]": 5, "Edited [PerkinElmer]": 4,
        "Other [PerkinElmer]": 2,
    }
    assert resolve_expected(groups, 3, instrument_expected={"PerkinElmer": 2}) == {
        "Mapped [Bruker]": 3, "Mapped [PerkinElmer]": 2, "Edited [PerkinElmer]": 2,
        "Other [PerkinElmer]": 2,
    }
    with pytest.raises(ValueError, match="Expected replicates must be an integer"):
        resolve_expected(groups, instrument_expected={"CSV": 1})


def test_mixed_batch_targets_flow_into_qc_and_manifests(tmp_path, monkeypatch):
    raw = _mixed()
    raw["NSDA-2_1.sp"] = (_signal(PE_AXIS, 1.05, .004), PE_AXIS)
    batch = _batch(
        tmp_path, monkeypatch, raw, expected=None, instrument_expected=INSTRUMENT_TARGETS,
    )
    assert batch.expected_for("NSDA-1 [Bruker]") == 3
    assert batch.expected_for("NSDA-1 [PerkinElmer]") == 2
    assert batch.expected_overrides == {}
    criteria = Criteria()
    tables = spectral_qc.evaluate_batch(batch, criteria)
    samples = tables["Sample QC"].set_index("Sample ID")
    short = samples.loc["NSDA-2 [PerkinElmer]"]
    assert short["Plan completeness"] == "Missing"
    assert short["Sample QC"] == "Incomplete"
    assert "Found 1 scans; 2 planned" in short["Diagnosis Reason"]
    full = samples.loc["NSDA-1 [PerkinElmer]"]
    assert full["Plan completeness"] == "Complete"
    assert full["Sample QC"] != "Incomplete"
    manifest = build_manifest(batch, criteria, tables, {})
    assert manifest["input"]["instrument_expected"] == INSTRUMENT_TARGETS
    assert "expected_overrides" not in manifest["input"]
    assert review_matches_inputs(manifest, batch)
    batch.instrument_expected = {**INSTRUMENT_TARGETS, "PerkinElmer": 3}
    assert not review_matches_inputs(manifest, batch)


def test_single_instrument_targets_preserve_qc_and_manifest(tmp_path, monkeypatch):
    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 1, 1, tzinfo=timezone.utc).astimezone(tz)

    monkeypatch.setattr(spectral_qc, "datetime", FixedClock)
    monkeypatch.setattr(qc_manifest, "datetime", FixedClock)
    raw = {name: spectrum for name, spectrum in _mixed().items() if name.endswith(".0")}
    baseline = _batch(tmp_path, monkeypatch, raw, expected=3)
    target = detect_expected(baseline.groups)[None].count
    batch = spectral_qc.prepare_batch(tmp_path, expected=target, instrument_expected=None)
    criteria = Criteria()
    initial = spectral_qc.evaluate_batch(baseline, criteria)
    updated = spectral_qc.evaluate_batch(batch, criteria)
    assert initial.keys() == updated.keys()
    for name in initial:
        pd.testing.assert_frame_equal(initial[name], updated[name])
    manifest = build_manifest(batch, criteria, updated, {})
    assert manifest == build_manifest(baseline, criteria, initial, {})
    assert "instrument_expected" not in manifest["input"]


def _open_setup(directory):
    app = AppTest.from_file(PAGE, default_timeout=60).run()
    app.text_input(key="_rc6_value_qc_dir").set_value(str(directory)).run()
    assert not app.exception
    assert not app.error, [error.value for error in app.error]
    return app


def test_setup_mixed_targets_and_edits(tmp_path, monkeypatch):
    _batch(tmp_path, monkeypatch, _mixed(), expected=None)
    app = _open_setup(tmp_path)
    bruker = app.number_input(key=f"{EXPECTED_KEY}_bruker")
    pe = app.number_input(key=f"{EXPECTED_KEY}_perkinelmer")
    assert (bruker.label, bruker.value) == ("Expected replicates per sample — Bruker", 3)
    assert (pe.label, pe.value) == ("Expected replicates per sample — PerkinElmer", 2)
    assert {"Most Bruker samples have 3 scans.", "Most PerkinElmer samples have 2 scans."} <= {
        caption.value for caption in app.caption
    }

    next(button for button in app.button if button.label == "Run QC").click().run()
    assert not app.exception
    assert any("Targets Bruker 3 · PerkinElmer 2" in caption.value for caption in app.caption)
    app.button(key=section_key("qc", "Setup")).click().run()
    app.number_input(key=f"{EXPECTED_KEY}_perkinelmer").set_value(4).run()
    app.run()
    assert not app.exception
    assert app.number_input(key=f"{EXPECTED_KEY}_perkinelmer").value == 4
    assert app.number_input(key=f"{EXPECTED_KEY}_bruker").value == 3
    assert any("Inputs or files have changed" in warning.value for warning in app.warning)
    next(button for button in app.button if button.label == "Run QC").click().run()
    assert not app.exception
    assert any("Targets Bruker 3 · PerkinElmer 4" in caption.value for caption in app.caption)


def test_setup_single_target_resets_for_new_folder(tmp_path):
    single = tmp_path / "single"
    tie = tmp_path / "tie"
    single.mkdir()
    tie.mkdir()
    for scan in _scans("X", 2, "sp") + _scans("Y", 2, "sp"):
        (single / scan.filename).touch()
    for scan in _scans("X", 2) + _scans("Y", 3):
        (tie / scan.filename).touch()

    app = _open_setup(single)
    assert app.number_input(key=EXPECTED_KEY).value == 2
    assert any(caption.value == "Most samples have 2 scans." for caption in app.caption)
    app.number_input(key=EXPECTED_KEY).set_value(5).run()
    app.text_input(key="_rc6_value_qc_dir").set_value(str(tie)).run()
    assert not app.exception
    assert app.number_input(key=EXPECTED_KEY).value == 3
    assert any(
        info.value.startswith("Samples have different numbers of scans (2 scans: 1 sample; "
                              "3 scans: 1 sample). The target is set to 3.")
        and "set Replicate plan to Planned count unknown." in info.value
        for info in app.info
    )

    app.selectbox(key="_rc6_value_qc_count_mode").set_value("Planned count unknown").run()
    assert not app.exception
    assert not any((widget.key or "").startswith(EXPECTED_KEY) for widget in app.number_input)
    assert not any("different numbers of scans" in info.value for info in app.info)
