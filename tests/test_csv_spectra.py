import numpy as np
import pytest

from soil_mir.io import spectra


HEADER = ("spectrum_id,sample_id,source_replicate,measurement_position,laboratory,"
          "point_index,wavenumber_cm_1,absorbance,absorbance_alternate\n")


def test_long_table_preserves_identity_source_and_separate_grids(tmp_path, monkeypatch):
    path = tmp_path / "batch.csv"
    path.write_text(HEADER + "A.0,001,03,H3,Dal,1,1800,.25,99\n"
                    "B/2,001,,A2,Guelph,1,1700,.11,99\n"
                    "A.0,001,03,H3,Dal,2,1600,.5,99\n"
                    "B/2,001,,A2,Guelph,2,1800,.22,99\n", encoding="utf-8-sig")
    (tmp_path / "spectra_metadata.csv").write_text("spectrum_id,source_sha256\nA,x\n")
    (tmp_path / "mapping.csv").write_text("File Name,Sample,Replicate\nA.0,001,1\n")
    parsed = []
    original = spectra._parse_csv

    def read_once(path, layout):
        parsed.append(path)
        return original(path, layout)

    monkeypatch.setattr(spectra, "_parse_csv", read_once)
    name_a, name_b = "batch.csv::A.0", "batch.csv::B%2F2"
    assert spectra.list_spectrum_names(tmp_path) == [name_a, name_b]
    summary = spectra.inspect_spectra_directory(tmp_path)
    assert summary.file_count == 2 and summary.total_bytes == path.stat().st_size
    assert spectra.source_path(tmp_path, name_b) == path
    assert spectra.csv_identities(tmp_path, [name_a, name_b]) == {
        name_a: dict(sample_id="001", source_replicate="3", measurement_position="H3",
                     laboratory="Dal"),
        name_b: dict(sample_id="001", measurement_position="A2", laboratory="Guelph"),
    }
    results, stats = spectra.load_spectra_cached(tmp_path, [name_b, name_a])
    assert list(results) == [name_b, name_a] and stats.requested == 2
    np.testing.assert_array_equal(results[name_a][0], [.25, .5])
    np.testing.assert_array_equal(results[name_b][1], [1700, 1800])
    assert parsed == [path]
    with pytest.raises(ValueError, match="choose a scan"):
        spectra.read_spectrum(path)
    path.write_text(HEADER + "A.0,001,03,H3,Dal,1,1800,.35,99\n"
                    "A.0,001,03,H3,Dal,2,1600,.55,99\n")
    assert spectra.read_spectrum(tmp_path / name_a)[0][0] == .35
    assert parsed == [path, path]


def test_corrupt_scan_does_not_invalidate_other_scans_in_same_table(tmp_path):
    path = tmp_path / "scans.csv"
    path.write_text(HEADER + "ok,S1,1,H1,Dal,1,1700,0.1,\n"
                    "bad,S2,1,H2,Dal,1,1700,0.2,\n"
                    "ok,S1,1,H1,Dal,2,1699,0.2,\n"
                    "bad,S3,1,H2,Dal,2,1699,0.3,\n")
    assert len(spectra.list_spectrum_names(tmp_path)) == 2
    np.testing.assert_array_equal(spectra.read_spectrum(tmp_path / "scans.csv::ok")[1], [1700,1699])
    with pytest.raises(ValueError, match=r"scans.csv::bad: row 5: Inconsistent"):
        spectra.read_spectrum(tmp_path / "scans.csv::bad")


@pytest.mark.parametrize(("text", "axis", "values"), [
    ("Wavenumber (cm⁻¹),Absorbance\n1000,-.02\n1001,1.25\n", [1000, 1001], [-.02, 1.25]),
    ("Absorbance;Wavenumber (cm^-1)\n-0,02;1000,5\n1,25;1001,5\n",
     [1000.5, 1001.5], [-.02, 1.25]),
    ("Creado como nuevo conjunto de datos,julio 15 2026\ncm-1,A\n4000,00,-0,5963\n"
     "3999,00,1,5965\n", [4000, 3999], [-.5963, 1.5965]),
])
def test_two_column_formats(tmp_path, text, axis, values):
    path = tmp_path / "S_1.csv"
    path.write_text(text, encoding="utf-8-sig")
    assert spectra.list_spectrum_names(tmp_path) == [path.name]
    y, x = spectra.read_spectrum(path)
    np.testing.assert_array_equal(y, values)
    np.testing.assert_array_equal(x, axis)


@pytest.mark.parametrize(("text", "reason"), [
    ("Wavenumber (cm^+1),Absorbance\n2000,.1\n1999,.2\n", "cm\\^-1"),
    ("Wavelength (nm),Absorbance\n2000,.1\n1999,.2\n", "cm\\^-1"),
    ("Wavenumber (cm^-1),Transmittance\n2000,.1\n1999,.2\n", "absorbance"),
    ("cm-1,A\n2000,00,0,1234\n1999,00,0,1235\n", "Expected 2 fields"),
    ("cm-1,A\n2000,.1\n2000,.2\n", "strictly ascending or descending"),
    ("cm-1,A\n2000,.1\n1999,NaN\n", "not finite"),
    ("cm-1,A\n2000,.1\n1999,\n", "row 3"),
    ("Creado como nuevo conjunto de datos,julio 15 2026\ncm-1,A\n4000,00,0,5963\n"
     "3999,0,5965\n", "Ambiguous decimal commas"),
])
def test_csv_error_reports_the_file_and_problem(tmp_path, text, reason):
    path = tmp_path / "sample.csv"
    path.write_text(text)
    with pytest.raises(ValueError, match=reason) as exc:
        spectra.read_spectrum(path)
    assert path.name in str(exc.value)


def test_mixed_sources_preserve_requested_order_and_opus_options(tmp_path, monkeypatch):
    (tmp_path / "scan.csv").write_text("cm-1,A\n1000,.4\n1001,.8\n")
    (tmp_path / "scan.0").write_bytes(b"opus fixture")
    seen = []

    def fake(directory, names, cache_root, **kwargs):
        seen.append((directory, names, cache_root, kwargs))
        return {"scan.0": (np.array([.4, .8]), np.array([1000, 1001]))}, (
            spectra.OpusCacheStats(0, 1, 1, tmp_path / "opus.joblib")
        )

    monkeypatch.setattr(spectra, "load_opus_spectra_cached", fake)
    cache = tmp_path / "cache"
    results, stats = spectra.load_spectra_cached(tmp_path, ["scan.csv", "scan.0"], cache,
                                                 require_absorbance=True)
    assert list(results) == ["scan.csv", "scan.0"]
    assert seen[0][0:3] == (tmp_path, ["scan.0"], cache)
    assert seen[0][3]["require_absorbance"]
    assert stats.hits + stats.misses == stats.requested == 2
    np.testing.assert_array_equal(results["scan.0"], results["scan.csv"])


def test_empty_or_undecodable_document_does_not_block_directory(tmp_path):
    (tmp_path / "bad_encoding.csv").write_bytes(b"\xff\xfe\x00\x00")
    (tmp_path / "empty.csv").write_text(HEADER)
    p = tmp_path / "healthy.csv"
    p.write_text("cm^-1,Absorbance\n10,.1\n11,.2\n")
    assert spectra.list_spectrum_names(tmp_path) == ["bad_encoding.csv", "empty.csv", p.name]
    assert spectra.csv_identities(tmp_path, spectra.list_spectrum_names(tmp_path)) == {}
    assert len(spectra.read_spectrum(p)[0]) == 2
    with pytest.raises(ValueError, match="bad_encoding.csv:.*UTF-8"):
        spectra.read_spectrum(tmp_path / "bad_encoding.csv")
    with pytest.raises(ValueError, match="empty.csv: no spectral data"):
        spectra.read_spectrum(tmp_path / "empty.csv")


@pytest.mark.parametrize("invalid", ["0", "-1", "R0", "three"])
def test_malformed_replicate_is_local_to_the_scan(tmp_path, invalid):
    path = tmp_path / "sample.csv"
    path.write_text(HEADER + "good,S1,Rep03,H1,Dal,1,1700,.1,\n"
                    "good,S1,R03,H1,Dal,2,1699,.2,\n"
                    f"bad,S2,{invalid},H2,Dal,1,1700,.1,\n"
                    f"bad,S2,{invalid},H2,Dal,2,1699,.2,\n")
    keys = spectra.list_spectrum_names(tmp_path)
    meta = spectra.csv_identities(tmp_path, keys)
    assert meta["sample.csv::good"]["source_replicate"] == "3"
    assert meta["sample.csv::bad"]["sample_id"] == "S2"
    assert meta["sample.csv::bad"]["source_replicate"] == invalid
    assert len(spectra.read_spectrum(tmp_path / "sample.csv::good")[0]) == 2
    with pytest.raises(ValueError, match=r"sample.csv::bad: row 4: Invalid source_replicate"):
        spectra.read_spectrum(tmp_path / "sample.csv::bad")
