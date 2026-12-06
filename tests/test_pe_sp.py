import builtins
from pathlib import Path
import re
from struct import pack

import joblib
import numpy as np
import pytest

from pe_sp_fixture import write_pe_sp
from soil_mir.io import cache, spectra
from soil_mir.io.opus import OPUS_LEGACY
from soil_mir.io.perkinelmer import PeSpMetadata, is_pe_sp, read_pe_sp, read_pe_sp_metadata
from soil_mir.quick_compare import read_scan_weights
from soil_mir.services.prediction import load_external_opus_library


@pytest.mark.parametrize("first,last", [(3900, 500), (500, 3900)])
@pytest.mark.parametrize("declared_points", [None, 0])
def test_pe_sp_round_trip(tmp_path, first, last, declared_points):
    path = tmp_path / "sample.sp"
    signal = [0.12345678912345, -0.48, 0.76]
    write_pe_sp(path, signal, first, last, declared_points=declared_points)
    values, axis = read_pe_sp(path, require_absorbance=True)
    assert values.dtype == axis.dtype == np.float64
    np.testing.assert_array_equal(values, signal)
    np.testing.assert_array_equal(axis, [first, (first + last) / 2, last])


@pytest.mark.parametrize("history,corrected", [
    ("Corrección atmosférica", True),
    ("Atmospheric Correction", True),
    ("atmospheric correction", True),
    ("Scan acquired", False),
    ("", False),
    (None, None),
])
def test_pe_sp_metadata(tmp_path, history, corrected):
    path = tmp_path / "sample.SP"
    write_pe_sp(path, [0.23, 0.56], 1700, 1699, history=history, sample_name="Synthetic scan")
    assert read_pe_sp_metadata(path) == PeSpMetadata(
        sample_name="Synthetic scan",
        x_unit="cm-1",
        y_unit="A",
        atmospheric_correction=corrected,
        accessory="Accessory: Synthetic attachment",
        history=history or "",
    )


def test_is_pe_sp(tmp_path):
    path = tmp_path / "sample.SP"
    assert not is_pe_sp(path)
    path.mkdir()
    assert not is_pe_sp(path)
    path.rmdir()
    path.write_bytes(b"PE")
    assert not is_pe_sp(path)
    write_pe_sp(path, [0.14, 0.28], 1700, 1699)
    assert is_pe_sp(path)
    wrong_suffix = path.rename(tmp_path / "sample.0")
    assert not is_pe_sp(wrong_suffix)


@pytest.mark.parametrize("signal,kwargs,message", [
    ([0.12, 0.34], {"declared_points": 3}, "declared point count"),
    ([0.12, 0.34], {"header": b"OPUS"}, "missing PEPE header"),
    ([0.12, 0.34], {"x_unit": "nm"}, "x unit is 'nm', expected cm-1"),
    ([0.12, np.nan], {}, "non-finite spectral values"),
    ([0.12, np.inf], {}, "non-finite spectral values"),
    ([0.12], {}, "Wavenumbers must contain at least two finite coordinates"),
])
def test_pe_sp_invalid_spectrum(tmp_path, signal, kwargs, message):
    path = tmp_path / "bad.sp"
    write_pe_sp(path, signal, 1700, 1699, **kwargs)
    with pytest.raises(ValueError, match=rf"^{re.escape(path.name)}: .*{message}"):
        read_pe_sp(path)


@pytest.mark.parametrize("size", [4, 43, 51, -7, -1])
def test_pe_sp_truncated_file(tmp_path, size):
    path = tmp_path / "truncated.sp"
    write_pe_sp(path, [0.12, 0.34], 1700, 1699)
    path.write_bytes(path.read_bytes()[:size])
    for read in (read_pe_sp, read_pe_sp_metadata):
        with pytest.raises(ValueError, match=r"^truncated\.sp: .*truncated"):
            read(path)


@pytest.mark.parametrize("block_id,message", [
    (35698, "missing wavenumber range block"),
    (35708, "missing spectral data block"),
])
def test_pe_sp_required_blocks(tmp_path, block_id, message):
    path = tmp_path / "missing-block.sp"
    write_pe_sp(path, [0.12, 0.34], 1700, 1699)
    data = path.read_bytes()
    # Rename the member to an unknown ID without changing any payload sizes.
    tag = 0x751D if block_id == 35698 else 0x7516
    payload_size = 18 if block_id == 35698 else 22
    member_header = pack("<HiH", block_id, payload_size, tag)
    assert data.count(member_header) == 1
    path.write_bytes(data.replace(member_header, pack("<HiH", 50000, payload_size, tag)))
    with pytest.raises(ValueError, match=rf"^missing-block\.sp: {message}"):
        read_pe_sp(path)


def test_pe_sp_rejects_member_length_crossing_container(tmp_path):
    path = tmp_path / "invalid-member.sp"
    write_pe_sp(path, [0.12, 0.34], 1700, 1699)
    data = path.read_bytes()
    path.write_bytes(data.replace(pack("<HiH", 35708, 22, 0x7516),
                                  pack("<HiH", 35708, len(data), 0x7516), 1))
    with pytest.raises(ValueError, match=r"^invalid-member\.sp: .*length for block 35708"):
        read_pe_sp(path)


def test_pe_sp_absorbance_requirement(tmp_path):
    path = tmp_path / "sample.sp"
    write_pe_sp(path, [0.12, 0.34], 1700, 1699, y_unit="T")
    np.testing.assert_array_equal(
        spectra.read_spectrum(path, require_absorbance=False, opus_axis_mode="ignored")[0],
        [0.12, 0.34],
    )
    with pytest.raises(ValueError, match=r"^sample\.sp: y unit is 'T', expected absorbance 'A'"):
        spectra.read_spectrum(path, require_absorbance=True)


def test_mixed_pe_sp_csv_and_opus_folder(tmp_path, monkeypatch):
    directory = tmp_path / "spectra"
    directory.mkdir()
    cache_root = tmp_path / "cache"
    opus = directory / "scan.0"
    opus.write_bytes(b"OPUS fixture")
    (directory / "scan.csv").write_text("cm-1,A\n1700,.12\n1699,.34\n")
    write_pe_sp(directory / "scan_1.sp", [0.41, 0.52], 1700, 1699)
    write_pe_sp(directory / "scan_2.SP", [0.63, 0.74], 1700, 1699)
    calls = []

    def fake_opus(path, **kwargs):
        calls.append((Path(path), kwargs))
        return np.array([0.82, 0.94]), np.array([1700.0, 1699.0])

    monkeypatch.setattr(cache, "read_opus_spectrum", fake_opus)
    names = ["scan.0", "scan.csv", "scan_1.sp", "scan_2.SP"]
    assert spectra.list_spectrum_names(directory) == names
    summary = spectra.inspect_spectra_directory(directory)
    assert summary.file_count == 4 and summary.extension_counts == {".0": 1, ".csv": 1, ".sp": 2}

    first, stats = spectra.load_spectra_cached(directory, names, cache_root)
    assert list(first) == names
    assert stats.requested == 4 and stats.hits == 0 and stats.misses == 4
    np.testing.assert_array_equal(first["scan_1.sp"][0], [0.41, 0.52])
    np.testing.assert_array_equal(first["scan_2.SP"][0], [0.63, 0.74])
    entries = joblib.load(stats.cache_path)["entries"]
    stat = opus.stat()
    assert entries["scan.0"]["signature"] == {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    for name in ("scan_1.sp", "scan_2.SP"):
        assert entries[name]["signature"]["reader"] == "perkinelmer_sp"

    second, hit_stats = spectra.load_spectra_cached(directory, names, cache_root)
    assert hit_stats.hits == 4 and hit_stats.misses == 0
    for name in names:
        np.testing.assert_array_equal(second[name], first[name])
    assert calls == [(opus, {})]

    legacy, legacy_stats = spectra.load_spectra_cached(
        directory, names, cache_root, opus_axis_mode=OPUS_LEGACY,
    )
    assert legacy_stats.cache_path != stats.cache_path
    assert legacy_stats.hits == 1 and legacy_stats.misses == 3
    assert calls[-1] == (opus, {"opus_axis_mode": OPUS_LEGACY})
    for name in ("scan_1.sp", "scan_2.SP"):
        np.testing.assert_array_equal(legacy[name], first[name])

    original_import = builtins.__import__

    def without_opus(name, *args, **kwargs):
        assert name != "brukeropusreader"
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_opus)
    assert read_scan_weights(directory, names[2:]) == {
        name: (1.0, "PerkinElmer ASS unavailable; default 1") for name in names[2:]
    }


@pytest.mark.parametrize("explicit", [False, True])
def test_external_prediction_reads_pe_sp(tmp_path, explicit):
    path = tmp_path / "synthetic.sp"
    write_pe_sp(path, [0.03, 0.15, 0.89], 1800, 1798)
    coverage = {}
    library, axis, stats = load_external_opus_library(
        tmp_path, filenames=[path.name] if explicit else None, coverage=coverage,
    )
    assert stats.requested == 1 and stats.misses == 1
    assert list(library) == list(coverage["native"]) == [path.name]
    np.testing.assert_array_equal(axis, [1800, 1799, 1798])
    np.testing.assert_array_equal(library[path.name], [0.03, 0.15, 0.89])
