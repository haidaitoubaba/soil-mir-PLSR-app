from dataclasses import replace
from io import BytesIO
import struct

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression

from soil_mir.io.quant2 import candidate_regions, load_optimization, load_quant2
from soil_mir.io.quant2_spectra import Roster, acquisition_values
from soil_mir.quant2 import (
    derivative, general_a, preprocess, rank_from_press, regions_for_mask, validate_matrix,
)
from soil_mir.quant2_prediction import Quant2Predictor, fit_predictor


def data(n=42, p=51):
    rng = np.random.default_rng(100)
    x = rng.normal(size=(n, p))
    y = x[:, 8] - x[:, 26] + rng.normal(size=n) / 50
    roles = np.zeros(n, dtype=int)
    roles[-2:] = 2
    groups = np.arange(n) // 2
    return Roster("Response", tuple(f"scan{i}.0" for i in range(n)), roles, groups, y,
                  np.arange(p, 0, -1, dtype=float), x, 5, False)


@pytest.mark.parametrize("test_set,n", [(False, 42), (False, 60), (True, 42)])
def test_all_ranks_against_direct_refits(test_set, n):
    m = data(n)
    if test_set:
        m.roles[2:7] = 1
    m.reference[m.roles == 2] = np.nan
    v = validate_matrix(m.spectra, m.reference, m.roles, m.groups, test_set, 4)
    scored = m.roles == (1 if test_set else 0)
    folds = [scored] if test_set else [
        scored & (m.groups == group) for group in np.unique(m.groups[scored])]
    for rank in range(1, 5):
        reference = np.full(n, np.nan)
        for hold in folds:
            tr = (m.roles == 0) & ~hold
            pls = PLSRegression(n_components=rank, scale=False).fit(m.spectra[tr], m.reference[tr])
            reference[hold] = pls.predict(m.spectra[hold]).ravel()
        np.testing.assert_allclose(v.predictions[rank - 1], reference[scored], atol=1e-9)
    expected_bias = m.reference[scored].mean() - v.predictions.mean(axis=1)
    np.testing.assert_allclose(v.bias, expected_bias, atol=1e-13)


def test_spectral_grid_boundary_and_interpolation():
    source = np.arange(75., 9., -1)
    y = source ** 2 + 3 * source
    target = source[1:-1]
    v, dx = acquisition_values(y, source, target, 5)
    np.testing.assert_allclose(v, y[1:-1])
    np.testing.assert_allclose(dx, derivative(y[None], source, 5)[0, 1:-1])
    assert dx[0] != derivative(v[None], target, 5)[0, 0]
    shifted = target - 0.2
    v, dx = acquisition_values(y, source, shifted, 5)
    np.testing.assert_allclose(v, shifted ** 2 + 3 * shifted)
    np.testing.assert_allclose(dx, derivative(v[None], shifted, 5)[0])


def test_grid_masks_and_rank_rule():
    axis = np.linspace(4000, 600, 2384)
    assert regions_for_mask(axis, axis[0], axis[-1], 1) == ((axis[0], axis[239], 1, 1),)
    assert regions_for_mask(axis, axis[0], axis[-1], 1022) == ((axis[238], axis[-1], 1, 1),)
    assert rank_from_press([140, 102, 100, 109], 100) == 2
    assert rank_from_press([2, 0, 0], 4) == 2
    with pytest.raises(ValueError):
        rank_from_press([1, np.nan], 5)


def test_general_a_runs_search_and_applies_candidate_to_unseen_spectra():
    m = data()
    trials = general_a(m, m.axis[0], m.axis[-1], [3], 3)
    assert trials.Mask.tolist()[:11] == [1023] + [1023 ^ (1 << i) for i in range(10)]
    assert not trials.Mask.duplicated().any()
    best = trials.loc[trials.RMSECV.idxmin()]
    regions = regions_for_mask(m.axis, m.axis[0], m.axis[-1], int(best.Mask))
    x, _ = preprocess(m.spectra, m.axis, regions, 3, m.roles == 0)
    direct = PLSRegression(n_components=int(best.Rank), scale=False)
    direct.fit(x[m.roles == 0], m.reference[m.roles == 0])
    fitted = fit_predictor(m, regions, 3, int(best.Rank))
    restored = Quant2Predictor.from_file(BytesIO(fitted.to_bytes()))
    unknown = m.spectra[-2:]
    np.testing.assert_allclose(restored.predict_prepared(unknown, None),
                               direct.predict(x[-2:]).ravel(), atol=1e-10)


def test_msc_uses_each_regions_own_calibration_reference():
    m = data()
    regions = [(51, 31, 1, 1), (27, 10, 1, 1)]
    base = derivative(m.spectra, m.axis, 5)
    x, ref = preprocess(base, m.axis, regions, 11, m.roles == 0)
    adjusted = base.copy()
    adjusted[:, :21] = adjusted[:, :21] * 2.5 + 7
    xx, _ = preprocess(adjusted, m.axis, regions, 11, None, ref)
    np.testing.assert_allclose(x, xx, rtol=1e-8, atol=1e-9)
    fitted = fit_predictor(replace(m, spectra=m.spectra.copy()), regions, 11, 3, base)
    restored = Quant2Predictor.from_file(BytesIO(fitted.to_bytes()))
    np.testing.assert_allclose(fitted.predict_prepared(m.spectra[-2:], base[-2:]),
                               restored.predict_prepared(m.spectra[-2:], base[-2:]))


def test_invalid_archive_does_not_return_partial_results(tmp_path):
    path = tmp_path / "partial.q2"
    path.write_bytes(b"\x0a\x0a\xfe\xfe")
    with pytest.raises(ValueError, match="Truncated"):
        load_quant2(path)


def test_companion_snapshot_preserves_order_roles_and_validation_errors(tmp_path):
    def pack(fmt, *args):
        return struct.pack("<" + fmt, *args)
    names = b"".join(b"dir\0" + f"s{i}.0".encode() + b"\0" for i in range(4))
    regions = pack("ddHH", 20., 10., 1, 1)
    settings = bytes(22) + pack("I", 5) + bytes(32) + regions + names
    component = b"pH" + bytes(38)
    values = b"".join(bytes(28) + pack("f", v) for v in (2., 2.5, 3., 4.))
    roster = values + pack("4h", 0, 2, 0, 0) + pack("4h", 1, 2, 1, 2)
    common = settings + component
    method = (pack("HIHIHHH4I", 10, len(names), 1, 7, 4, 1, 1, 11, 4111, 1, 3)
              + common + pack("HH", 1, 1) + roster)
    ab = np.arange(44, dtype="<f4").reshape(4, 11)
    series = pack("5I", 1, 4, 20, 44, 0) + ab.tobytes()
    def parameter(key, value, fmt):
        payload = pack(fmt, value)
        return pack("4sHH", key, int(fmt == "d"), len(payload) // 2) + payload
    pars = b"".join([parameter(b"NPT", 11, "i"), parameter(b"DPF", 1, "i"),
                     parameter(b"FXV", 20., "d"), parameter(b"LXV", 10., "d"),
                     parameter(b"CSF", 1., "d"), pack("4sHH", b"END", 0, 0)])
    blocks = [(0xC80000, method), (0x50100F, series), (0x50101F, pars)]
    directory = bytearray()
    payload = bytearray()
    for kind, block in blocks:
        block = block + bytes(-len(block) % 4)
        directory.extend(pack("3I", kind, len(block) // 4, 24 + 12 * len(blocks) + len(payload)))
        payload.extend(block)
    q = tmp_path / "tiny.q2"
    q.write_bytes(b"\x0a\x0a\xfe\xfe" + bytes(8) + pack("3I", 24, 3, 3) + directory + payload)
    header = pack("HHI", 10, 1, 4) + b"run\0"
    v = (header + pack("HIHH8I", 10, len(names), 1, 2, 7, 4, 1, 1, 11, 4111, 1, 3)
         + common + pack("H", 1) + roster + bytes(16 + 44) + pack("4hf", 1, 1, 1, 1, 3.)
         + bytes(16 + 44) + pack("ff3f", 0.25, 85., 0.25, -0.25, 0.25))
    q.with_suffix(".q2v").write_bytes(v)
    model = load_quant2(q)
    np.testing.assert_array_equal(model.spectra, ab)
    np.testing.assert_array_equal(model.predictions(1), [1.75, 3.25, 3.75])
    q.with_suffix(".q2o").write_bytes(
        pack("HIHHI", 4, 1, 1, 2, 0) + pack("IIIIH", 11, 5, 1, 1023, 3) + regions
        + component + pack("HHHf", 1, 0, 1, 0.25))
    row = load_optimization(model).iloc[0]
    assert row["Rank"] == 1 and row["RMSECV"] == 0.25
    assert candidate_regions(model, row) == model.regions
    q.with_suffix(".q2v").write_bytes(v.replace(b"s0.0", b"s9.0"))
    with pytest.raises(ValueError, match="settings or spectra differ"):
        load_quant2(q)
