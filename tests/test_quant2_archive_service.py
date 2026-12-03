import struct
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from streamlit.testing.v1 import AppTest

from soil_mir import ui_archive
from soil_mir.io.quant2 import Quant2Method, load_optimization
from soil_mir.modeling import fit_calibration_model
from soil_mir.quant2 import derivative, region_slices, regions_for_mask, search_bounds
from soil_mir.services import quant2_archive as service


def archive(tmp_path, *, cv=False, method=0, axis=None, regions=None):
    rng = np.random.default_rng(91)
    axis = np.arange(140.0, 79.0, -1) if axis is None else axis
    x = rng.normal(size=(36, len(axis)))
    y = 4 + x[:, 14] * 0.3 + rng.normal(size=len(x)) * 0.15
    roles = np.zeros(len(x), int)
    if not cv:
        roles[2::4] = 1
    roles[[0, 17, 35]] = 2
    folds = np.repeat(np.arange(1, 4), 12)
    regions = ((axis[0], axis[-1], 1, 1),) if regions is None else regions
    sections = region_slices(axis, regions)
    base = x if method == 0 else derivative(x, axis, 5)
    matrix = np.concatenate([base[:, s] for s in sections], axis=1)
    scored = roles == (0 if cv else 1)
    held_sets = [scored & (folds == f) for f in np.unique(folds)] if cv else [scored]
    direct = np.full((3, len(x)), np.nan)
    for r in range(1, 4):
        for held in held_sets:
            tr = (roles == 0) & ~held
            direct[r - 1, held] = (
                PLSRegression(r, scale=False).fit(matrix[tr], y[tr]).predict(matrix[held]).ravel()
            )
    direct = direct[:, scored]
    # Known signed differences reveal any use of the native prediction table during fitting.
    native = direct + np.arange(1, 4)[:, None] * 0.0125
    diff = y[scored] - native
    press = np.sum(diff**2, axis=1)
    path = tmp_path / "example.q2"
    path.write_bytes(b"calibration")
    path.with_suffix(".q2v").write_bytes(b"controlled validation snapshot")
    saved = Quant2Method(
        path,
        "response",
        "saved",
        not cv,
        tuple(f"scan-{i}.0" for i in range(len(x))),
        roles,
        folds,
        y,
        axis,
        x,
        regions,
        method,
        5,
        2,
        1,
        np.sqrt(press / scored.sum()),
        100 * (1 - press / np.sum((y[scored] - y[scored].mean()) ** 2)),
        diff,
    )
    return saved, direct


def add_optimization(saved, high, low):
    s = region_slices(saved.axis, [(high, low, 1, 1)])[0]
    pack = struct.pack
    saved.path.with_suffix(".q2o").write_bytes(
        pack("<HIHHI", 4, 1, 1, 0 if saved.test_set else 2, 0)
        + pack("<IIIIH", s.stop - s.start, 5, 1, 1023, saved.preprocessing)
        + pack("<ddHH", high, low, 1, 1)
        + saved.component.encode().ljust(40, b"\0")
        + pack("<HHHf", 3, 0, 3, 0.1)
    )


def test_user_bounds_enclose_both_ends_and_preserve_a_real_gap():
    axis = np.arange(140.0, 79.0, -1)
    assert search_bounds(axis, 125.4, 104.6) == (126.0, 104.0)
    assert search_bounds(axis, 125.0, 105.0) == (125.0, 105.0)
    assert regions_for_mask(axis, 125.4, 104.6, 1023) == ((126.0, 104.0, 1, 1),)
    rng = np.random.default_rng(147)
    x = rng.normal(size=(24, len(axis)))
    ids = np.arange(len(x))
    cfg = {
        "preprocessing_methods": ["Raw Spectra"],
        "wn_max": 125.4,
        "wn_min": 90.3,
        "max_rank": 2,
        "internal_cv_folds": 3,
        "fixed_regions_cm1": [(125.4, 104.6), (100.1, 91.9)],
    }
    bundle, *_ = fit_calibration_model(x, 5 + x[:, 17], ids, axis, cfg, ids % 3)
    assert bundle["general_a_trials"].iloc[0].Regions == ((126.0, 90.0, 1, 1),)
    assert bundle["selected_regions_cm1"] == [(126.0, 104.0), (101.0, 91.0)]
    assert bundle["requested_regions_cm1"] == [(125.4, 104.6), (100.1, 91.9)]
    assert bundle["requested_search_bounds_cm1"] == (125.4, 90.3)
    selected = np.concatenate([axis[i : j + 1] for i, j in bundle["selected_channel_intervals"]])
    assert not {102.0, 103.0}.intersection(selected) and len(selected) == len(np.unique(selected))
    with pytest.raises(ValueError, match="disjoint"):
        region_slices(axis, [(125.4, 104.6, 1, 1), (104.5, 91.9, 1, 1)], outward=True)


def test_archive_channel_quantization_is_distinct_from_literal_bounds(tmp_path, monkeypatch):
    edges = np.linspace(140.124999, 80.125001, 61)
    quantized_edges = ((float(np.float32(edges[0])), float(np.float32(edges[-1])), 1, 1),)
    assert quantized_edges[0][0] > edges[0] and quantized_edges[0][1] < edges[-1]
    assert region_slices(edges, quantized_edges) == [slice(0, len(edges))]
    axis = np.linspace(140.1234567, 80.0123456, 61)
    quantized = axis.astype(np.float32).astype(float)
    high = next(i for i in range(1, 18) if quantized[i] > axis[i])
    low = next(i for i in range(39, 59) if quantized[i] < axis[i])
    regions = ((quantized[high], quantized[low], 1, 1),)
    assert region_slices(axis, regions) == [slice(high, low + 1)]
    assert region_slices(axis, regions, outward=True) == [slice(high - 1, low + 2)]
    saved, _ = archive(tmp_path, cv=True, axis=axis, regions=regions)
    add_optimization(saved, quantized[high], quantized[low])
    monkeypatch.setattr(service, "load_quant2", lambda _: saved)
    assert "Regions" not in load_optimization(saved)
    assert service.search_defaults(saved) == (axis[low], axis[high])
    bundle, _ = service.rebuild_method(saved.path)
    assert bundle["selected_channel_intervals"] == [(high, low)]
    assert bundle["optimization_rank"] == bundle["archived_optimization_rank"] == 3
    assert bundle["archived_recommended_rank"] == 1 and bundle["selected_rank"] == 2
    _, native_start = service.rebuild_method(saved.path, optimize=True, methods=[0], max_rank=2)
    assert native_start.iloc[0].Regions == ((axis[high], axis[low], 1, 1),)


@pytest.mark.parametrize("cv", [False, True])
def test_fixed_validation_exports_all_native_and_rebuilt_ranks_and_scans(tmp_path, monkeypatch, cv):
    saved, expected = archive(tmp_path, cv=cv, method=7)
    monkeypatch.setattr(service, "load_quant2", lambda _: saved)
    bundle, history = service.rebuild_method(saved.path, transform="sqrt")
    assert history is None and bundle["optimization_rank"] is None
    assert (
        bundle["model_role"] == "archived_fixed_method"
        and bundle["archive_spectral_mode"] == "embedded"
    )
    ranks, scans = service.compare_archived_validation(saved, bundle)
    assert ranks.Rank.tolist() == [1, 2, 3] and len(scans) == 3 * saved.scored.sum()
    assert set(scans["Spectral mode"]) == set(ranks["Spectral mode"]) == {"embedded"}
    assert scans.Filename.tolist() == 3 * list(np.asarray(saved.filenames)[saved.scored])
    assert set(scans.Role) == {"Calibration" if cv else "Test"}
    assert np.all(ranks["Saved rank"] == [False, True, False])
    np.testing.assert_allclose(
        scans["Recomputed prediction"].to_numpy().reshape(expected.shape), expected
    )
    np.testing.assert_allclose(
        scans["Prediction difference (recomputed - native)"],
        np.repeat(-0.0125 * np.arange(1, 4), saved.scored.sum()),
    )
    for rank in range(1, 4):
        group = scans[scans.Rank == rank]
        residual = group["Method-scale reference"] - group["Recomputed prediction"]
        assert ranks.iloc[rank - 1][f"Recomputed {saved.error_label}"] == pytest.approx(
            np.sqrt(np.mean(residual**2))
        )
        assert ranks.iloc[rank - 1]["Native R² (%)"] == saved.r2_percent[rank - 1]
    changed = replace(saved, differences=saved.differences + 0.2)
    monkeypatch.setattr(service, "load_quant2", lambda _: changed)
    independently_fitted, _ = service.rebuild_method(saved.path, transform="sqrt")
    np.testing.assert_array_equal(
        independently_fitted["quant2_predictor"].coefficient, bundle["quant2_predictor"].coefficient
    )
    monkeypatch.setattr(service, "load_quant2", lambda _: saved)
    monkeypatch.setattr(
        service,
        "archived_acquisition_derivative",
        lambda m, folder: (
            derivative(m.spectra, m.axis, m.smoothing),
            {"Aligned acquisition rows": len(m.spectra)},
        ),
    )
    raw, _ = service.rebuild_method(saved.path, source_folder=tmp_path)
    assert (
        raw["grid_source"] == bundle["grid_source"]
        and raw["archive_spectral_mode"] == "matched_original_acquisitions"
    )
    assert raw["acquisition_verification"]["Aligned acquisition rows"] == len(saved.spectra)
    assert (
        raw["spectral_source"]
        == "Embedded absorbance with matched original-acquisition derivative edges"
    )
    raw_ranks, _ = service.compare_archived_validation(saved, raw)
    assert set(raw_ranks["Spectral mode"]) == {"matched_original_acquisitions"}


def test_archive_new_search_has_own_source_roles_and_ranks(tmp_path, monkeypatch):
    saved, _ = archive(tmp_path)
    monkeypatch.setattr(service, "load_quant2", lambda _: saved)
    bundle, trials = service.rebuild_method(
        saved.path, optimize=True, methods=[0], max_rank=3, bounds=(104.6, 125.4), saved_rank=2
    )
    assert trials.iloc[0].Regions == ((126.0, 104.0, 1, 1),)
    assert (
        bundle["model_role"] == "archive_general_a" and "Independent" in bundle["general_a_source"]
    )
    assert bundle["archived_optimization_rank"] is None
    assert bundle["optimization_rank"] == int(trials.loc[trials.Selected, "Rank"].iloc[0])
    assert (
        bundle["recommended_rank"] == bundle["optimization_rank"] and bundle["selected_rank"] == 2
    )
    assert bundle["calibration_search_results"]["Selected"].sum() == 1
    with pytest.raises(ValueError, match="fixed method"):
        service.compare_archived_validation(saved, bundle)


def test_archive_requested_width_and_fixed_effective_width(tmp_path, monkeypatch):
    from soil_mir import general_a_settings as settings

    saved, _ = archive(tmp_path)
    monkeypatch.setitem(settings.METHOD_STATUS, 8, settings.VERIFIED_NATIVE)
    monkeypatch.setattr(service, "load_quant2", lambda _: saved)
    bundle, trials = service.rebuild_method(
        saved.path, optimize=True, methods=[8], max_rank=2, bounds=(104, 126), window=5
    )
    assert set(trials["Requested smoothing points"]) == {5}
    assert set(trials["Effective smoothing points"]) == {9}
    assert bundle["selected_requested_sg_window"] == 5
    assert bundle["selected_sg_window"] == bundle["quant2_predictor"].window == 9
    native = replace(saved, smoothing=9, preprocessing=8)
    monkeypatch.setattr(service, "load_quant2", lambda _: native)
    fixed, _ = service.rebuild_method(saved.path)
    assert fixed["selected_requested_sg_window"] is None
    assert fixed["selected_sg_window"] == 9


def test_modeling_data_page_displays_both_downloadable_comparisons(tmp_path, monkeypatch):
    from soil_mir.services import local_paths

    saved, _ = archive(tmp_path)
    monkeypatch.setattr(service, "load_quant2", lambda _: saved)
    monkeypatch.setattr(ui_archive, "load_quant2", lambda _: saved)
    page = Path(__file__).resolve().parents[1] / "app" / "pages" / "1_Data.py"
    app = AppTest.from_file(page, default_timeout=120).run()
    choices = iter([saved.path, tmp_path, None])
    monkeypatch.setattr(local_paths, "choose_local_path", lambda *a, **kw: next(choices))
    app.button(key="archive_browse_method").click().run()
    assert app.text_input(key="_rc6_value_archive_method_path").value == str(saved.path)
    transform = next(w for w in app.selectbox if w.label == "Inverse transform for prediction")
    transform.set_value("sqrt").run()
    app.button(key="archive_browse_folder").click().run()
    app.button(key="archive_browse_folder").click().run()
    assert app.text_input(key="_rc6_value_archive_acquisition_folder").value == str(tmp_path)
    assert next(w for w in app.selectbox if w.label == transform.label).value == "sqrt"
    app.text_input(key="_rc6_value_archive_acquisition_folder").set_value("").run()
    next(button for button in app.button if button.label == "Build from archive").click().run()
    assert not app.exception
    downloads = {item.proto.label for item in app.get("download_button")}
    assert {
        "Download rank validation comparison",
        "Download spectrum comparison for all ranks",
        "Download model for Predict",
    } <= downloads
    choice = next(x for x in app.selectbox if x.label == "Rank for spectrum comparison")
    assert choice.value == 2
    choice.set_value(3).run()
    assert not app.exception
    scan_view = next(
        frame.value for frame in app.dataframe if "Recomputed prediction" in frame.value
    )
    assert scan_view.Rank.unique().tolist() == [3]
