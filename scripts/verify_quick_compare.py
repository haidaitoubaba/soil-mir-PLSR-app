"""Run Spectral QC against local OPUS software exports and the full NSSH collection."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path, PureWindowsPath

import numpy as np

from soil_mir.qc import LEGACY_PEARSON_VERSION, Criteria
from soil_mir.services.spectral_qc import evaluate_batch, prepare_batch

FIRST = Criteria(decision_strategy="Routine QC", comparison_method="USDA-style")
AVERAGE = replace(FIRST, reference_mode="Sample average")


def exported_scores(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    scores = {PureWindowsPath(r["file"]).as_posix(): float(r["opus_score"]) for r in rows}
    if len(scores) != len(rows):
        raise ValueError(f"Duplicate software result in {path}")
    return scores


def scan_results(batch, criteria):
    tables = evaluate_batch(batch, criteria)
    rows = tables["USDA Scan Scores"].set_index("File Name")
    assert rows.index.is_unique
    assert np.isfinite(rows["USDA score (%)"].to_numpy(dtype=float)).all()
    return tables, rows


def fixed_reference(golden, folder):
    scores = exported_scores(golden / "opus_scores.csv")
    assert len(scores) == 61
    reference = "QCTEST-00_reference_A1.0"
    names = [reference, *sorted(set(scores) - {reference})]
    folder.mkdir()
    mapping = {}
    for rep, name in enumerate(names, 1):
        file = shutil.copy2(golden / name, folder)
        mapping[Path(file).name] = {"sample": "Fixed reference", "replicate": rep, "well": ""}
    batch = prepare_batch(folder, mapping=mapping, expected=len(scores))
    _, rows = scan_results(batch, FIRST)
    assert len(rows) == len(scores)
    error = max(abs(rows.loc[Path(name).name, "USDA score (%)"] - score)
                for name, score in scores.items())
    assert error <= 0.001
    return {"spectra": len(rows), "max_score_error": float(error)}


def average_reference(golden, folder, oracle):
    source = golden / "average"
    scores = exported_scores(source / "opus_scores.csv")
    assert len(scores) == 10
    folder.mkdir()
    mapping = {}
    for name in scores:
        sample, tail = name.split("-", 1)
        rep = int(tail.split("_", 1)[0])
        mapping[name] = {"sample": sample, "replicate": rep, "well": ""}
        shutil.copy2(source / name, folder)
    batch = prepare_batch(folder, mapping=mapping, expected=None)
    _, rows = scan_results(batch, AVERAGE)
    assert set(batch.groups) == {"AVA", "AVB", "AVC"} and set(rows.index) == set(scores)
    max_error = max(abs(rows.loc[name, "USDA score (%)"] - score) for name, score in scores.items())
    max_absorbance = 0.
    for sample, group in batch.quick_groups[AVERAGE.reference_mode].items():
        axis, values = oracle.read_spectrum(source / f"OPUS_average_{sample}.0")
        got_values, got_axis = group.reference_spectrum
        np.testing.assert_array_equal(got_axis, axis)
        assert np.isfinite(got_values).all()
        max_absorbance = max(max_absorbance, np.max(np.abs(values - got_values)))
    assert max_error <= 0.001 and max_absorbance <= 1e-6
    return {"groups": 3, "spectra": len(rows), "max_score_error": float(max_error),
            "max_absorbance_error": float(max_absorbance), "axes_equal": True}


def four_nrcs_cases(golden, folder):
    cases = [("QCTEST-00_reference_A1.0", "100.00", "Pass"),
             ("real/NSSH-1-2_A5.0", "98.38", "Fail"),
             ("real/NSSH-1-3_A6.0", "99.69", "Pass"),
             ("real/35847-39933-17-51088-4-D1.0", "93.68", "Fail")]
    folder.mkdir()
    for i, (original, _, _) in enumerate(cases, 1):
        shutil.copy2(golden / original, folder / f"S_{i}.0")
    _, rows = scan_results(prepare_batch(folder, expected=4), FIRST)
    assert len(rows) == 4
    for i, (_, score, status) in enumerate(cases, 1):
        row = rows.loc[f"S_{i}.0"]
        assert f"{row['USDA score (%)']:.2f}" == score
        assert row["Score status"] == status
    return [f"{score} {status}" for _, score, status in cases]


def nssh_comparison(directory, oracle):
    batch = prepare_batch(directory)
    assert len(batch.groups) == 827 and len(batch.inventory) == 2481
    assert not batch.unmatched and all(len(group) == 3 for group in batch.groups.values())
    historical = evaluate_batch(batch, replace(FIRST, usda_algorithm=LEGACY_PEARSON_VERSION))
    original_passes = int(historical["Sample QC"]["Sample QC"].eq("Pass").sum())
    assert original_passes == 199
    output = {"historical_pearson_samples_passed": original_passes}
    for rule, expected_passes in [(FIRST, 462), (AVERAGE, 679)]:
        tables, rows = scan_results(batch, rule)
        sample_rows = tables["Sample QC"].set_index("Sample ID")
        assert sample_rows.index.is_unique
        assert len(rows) == 2481
        max_error = 0.
        for sample, scans in batch.groups.items():
            paths = sorted((directory / scan.filename for scan in scans),
                           key=lambda p: int(p.stem.rsplit("_", 2)[1]))
            assert all(p.stem.rsplit("_", 2)[0] == sample for p in paths)
            spectra = [oracle.read_spectrum(p) for p in paths]
            reference = spectra[0]
            if rule == AVERAGE:
                reference = oracle.average_spectrum(spectra, [oracle.read_scans(p) for p in paths])
            passed = []
            for i, (path, spectrum) in enumerate(zip(paths, spectra)):
                score = oracle.similarity(reference, spectrum)
                row = rows.loc[path.name]
                assert np.isfinite(score)
                max_error = max(max_error, abs(row["USDA score (%)"] - score))
                assert row["Score status"] == ("Pass" if score >= rule.similarity else "Fail")
                if i or rule == AVERAGE:
                    passed.append(score >= rule.similarity)
            assert sample_rows.loc[sample, "Sample QC"] == ("Pass" if all(passed) else "Fail")
        count = int(sample_rows["Sample QC"].eq("Pass").sum())
        assert count == expected_passes and max_error < 1e-8
        output[rule.reference_mode] = {"samples_passed": count, "samples": len(sample_rows),
                                       "scans": len(rows), "max_score_error": float(max_error)}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("software_exports", type=Path, help="OPUS confirm test directory")
    parser.add_argument("nssh", type=Path, help="Complete All NSSH scan directory")
    parser.add_argument("--reference-script", type=Path, help="Independent opus_similarity.py")
    args = parser.parse_args()
    script = args.reference_script or args.software_exports.parent / "opus_similarity.py"
    spec = importlib.util.spec_from_file_location("qc_reference", script)
    oracle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle)
    with tempfile.TemporaryDirectory(prefix="quick-compare-") as tmp:
        root = Path(tmp)
        result = {
            "fixed": fixed_reference(args.software_exports, root / "fixed"),
            "average": average_reference(args.software_exports, root / "average", oracle),
            "nrcs": four_nrcs_cases(args.software_exports, root / "nrcs"),
            "nssh": nssh_comparison(args.nssh, oracle),
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
