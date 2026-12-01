from pathlib import Path

import numpy as np
import pytest

from soil_mir.io.spectra import list_spectrum_names, read_spectrum
from soil_mir.qc import Scan
from soil_mir.quick_compare import (
    SAMPLE_AVERAGE, average_spectrum, kept_points, quick_compare_score, read_scan_weights,
    score_group,
)


def absorbance(axis, offset=0):
    return np.sin(axis * .015 + offset) + .25 * np.cos(axis * .01)


def test_mask_extends_each_retained_interval_one_native_point_in_either_order():
    axis = np.array([580, 590, 600, 650, 659, 660, 670, 675, 680, 681, 1000, 2274, 2275,
                     2300, 2399, 2400, 2401, 3000, 4000, 4001, 4010], float)
    keep = kept_points(axis)
    assert axis[~keep].tolist() == [580, 670, 675, 2300, 2399, 4010]
    assert np.array_equal(keep, kept_points(axis[::-1])[::-1])
    values = absorbance(axis)
    bumped = values.copy()
    bumped[~keep] += 100
    assert quick_compare_score((values, axis), (bumped, axis)) == pytest.approx(100)


def test_require_measured_points_without_requiring_nominal_4000_or_extrapolating():
    axis = np.arange(599., 3999., 2)
    values = absorbance(axis)
    assert quick_compare_score((values, axis), (values[::-1], axis[::-1])) == pytest.approx(100)
    shifted = axis.copy()
    shifted[-1] = np.nextafter(shifted[-1], 0)
    assert quick_compare_score((values, axis), (values, shifted)) == pytest.approx(100)
    with pytest.raises(ValueError, match="outside measured coverage.+3997"):
        quick_compare_score((values, axis), (values[:-1], axis[:-1]))
    with pytest.raises(ValueError, match=r"\[600, 660\)"):
        kept_points(axis[axis > 1000])


def test_zero_variance_nonfinite_and_negative_correlation():
    axis = np.arange(400., 4300., 10.)
    values = absorbance(axis)
    flat = np.full(len(axis), .1)
    with pytest.raises(ValueError, match="constant"):
        quick_compare_score((values, axis), (flat, axis))
    flat[-1] += 1
    with pytest.raises(ValueError, match="Zero variance"):
        quick_compare_score((values, axis), (flat, axis))
    assert quick_compare_score((values, axis), (-values, axis)) == 0
    values[-1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        quick_compare_score((values, axis), (flat, axis))


def test_group_average_uses_sorted_members_actual_weights_common_grid_and_float32():
    axis = np.arange(3998., 499., -2.)
    other = np.arange(599., 3999., 3.)
    first, second = absorbance(axis), absorbance(other, .3)
    raw = {"second.0": (second, other), "first.0": (first, axis)}
    scans = [Scan("second.0", "A", 10, "A1"), Scan("first.0", "A", 2, "A2")]
    weights = {"second.0": (96., "OPUS ASS"), "first.0": (32., "OPUS ASS")}
    result = score_group(scans, raw, SAMPLE_AVERAGE, weights=weights)
    assert result.members == ("first.0", "second.0")
    assert result.weights == weights and not result.errors and not result.reason
    values, grid = result.reference_spectrum
    mask = (axis >= other.min()) & (axis <= other.max())
    assert np.array_equal(grid, axis[mask])
    expected = (first[mask] * 32 + 96 * np.interp(grid, other, second)) / 128
    np.testing.assert_array_equal(values, expected.astype(np.float32).astype(float))
    for name, score in result.scores.items():
        assert score == quick_compare_score(result.reference_spectrum, raw[name])
    assert score_group(scans, raw).reason == "A unique replicate ID 1 is required."


def test_group_never_drops_bad_replicates_to_build_an_average():
    axis = np.arange(599., 4000., 2)
    raw = {"rep1": (absorbance(axis), axis), "rep2": (absorbance(axis, .1), axis)}
    scans = [Scan(f"rep{i}", "A", i, f"B{i}") for i in (1, 2, 3)]
    first = score_group(scans, raw, read_errors={"rep3": "Corrupt data"})
    assert first.scores["rep1"] == pytest.approx(100)
    assert first.scores["rep2"] and first.scores["rep3"] is None
    avg = score_group(scans, raw, SAMPLE_AVERAGE, read_errors={"rep3": "Corrupt data"})
    assert avg.reference_spectrum is None and all(s is None for s in avg.scores.values())
    assert avg.errors["rep3"] == "Corrupt data"
    assert "rep3" in avg.reason
    duplicated = [scans[0], Scan("rep2", "A", 1, "B2")]
    assert "duplicate" in score_group(duplicated, raw, SAMPLE_AVERAGE).reason
    with pytest.raises(ValueError, match="weight"):
        average_spectrum(list(raw.values()), [32, 0])


def test_measured_ass_priority_absence_and_invalid_metadata(monkeypatch, tmp_path):
    import brukeropusreader

    payloads = {
        "first.0": {"Instrument": {"ASS": 32}, "Instrument (Rf)": {"ASS": 96},
                    "Acquisition": {"NSS": 96}},
        "second.0": {"Instrument (Rf)": {"ASS": 96}},
        "third.0": {"Acquisition": {"NSS": 96}},
        "bad.0": {"Instrument": {"ASS": -1}},
    }
    monkeypatch.setattr(brukeropusreader, "read_file", lambda path: payloads[Path(path).name])
    weights = read_scan_weights(tmp_path, payloads)
    assert weights["first.0"] == (32, "OPUS ASS") and weights["second.0"] == (96, "OPUS ASS")
    assert weights["third.0"] == (1, "OPUS ASS unavailable; default 1")
    assert weights["bad.0"][0] == 0 and "Invalid OPUS ASS" in weights["bad.0"][1]


def test_csv_counts_preserve_single_file_and_long_table_identities(tmp_path):
    (tmp_path / "single.csv").write_text("wavenumber_cm_1,Absorbance,ASS\n700,.1,32\n701,.2,32\n")
    (tmp_path / "plain.csv").write_text("wavenumber_cm_1,Absorbance\n700,.1\n701,.2\n")
    (tmp_path / "batch.csv").write_text("scan_id,wavenumber_cm_1,absorbance,ASS\n"
                                         "A,700,.1,96\nA,701,.2,96\nB,700,.1,\nB,701,.2,\n"
                                         "C,700,.1,32\nC,701,.2,96\n")
    names = list_spectrum_names(tmp_path)
    weights = read_scan_weights(tmp_path, names)
    assert weights["single.csv"] == (32, "CSV ASS")
    assert weights["batch.csv::A"] == (96, "CSV ASS")
    assert weights["plain.csv"] == weights["batch.csv::B"] == (1, "CSV ASS unavailable; default 1")
    assert weights["batch.csv::C"][0] == 0
    # Conflicting ASS prevents QC averaging, but the recorded absorbance is still readable.
    np.testing.assert_array_equal(read_spectrum(tmp_path / "batch.csv::C")[0], [.1, .2])

def test_raw_correlation_retains_exact_threshold_rounding():
    axis = np.linspace(3999., 400., 1101)
    other = np.linspace(3999.2, 399., 955)
    first, second = absorbance(axis), absorbance(other, .12)
    mask = kept_points(axis)
    x = first[mask]
    y = np.interp(axis, other[::-1], second[::-1])[mask]
    x, y = x - x.mean(), y - y.mean()
    threshold = float(x @ y / np.sqrt((x @ x) * (y @ y)) * 100)
    score = quick_compare_score((first, axis), (second, other))
    assert score == threshold
    assert score < np.nextafter(threshold, np.inf)


def test_diagnostic_range_and_co2_switch_leave_native_scores_and_verdicts_intact(tmp_path):
    from soil_mir.qc import Criteria
    from soil_mir.services.spectral_qc import evaluate_batch, prepare_batch

    axis = np.arange(3998., 399., -2.)
    for rep in (1, 2, 3):
        values = absorbance(axis, .03 * rep)
        values[(axis > 2300) & (axis < 2390)] += rep
        np.savetxt(tmp_path / f"471-H{rep}-{rep}.csv", np.column_stack((axis, values)),
                   header="wavenumber_cm_1,absorbance", comments="", delimiter=",")

    auto = prepare_batch(tmp_path)
    manual = prepare_batch(tmp_path, range_mode="manual", lower=2200., upper=2460.)
    masked = prepare_batch(tmp_path, range_mode="manual", lower=2200., upper=2460.,
                           exclude_co2=True)
    diagnostic_points = [b.pair_data["471"][0][0][2]["points"] for b in (auto, manual, masked)]
    assert diagnostic_points[0] > diagnostic_points[1] > diagnostic_points[2]

    for mode in ("Replicate 1", SAMPLE_AVERAGE):
        criteria = Criteria(comparison_method="USDA-style", decision_strategy="Routine QC",
                            reference_mode=mode)
        baseline = evaluate_batch(auto, criteria)
        rows = baseline["USDA Scan Scores"]
        assert rows["USDA score (%)"].notna().all() and len(rows) == 3
        for batch in (manual, masked):
            tables = evaluate_batch(batch, criteria)
            assert tables["USDA Scan Scores"].equals(rows)
            assert tables["Sample QC"]["Sample QC"].equals(baseline["Sample QC"]["Sample QC"])
