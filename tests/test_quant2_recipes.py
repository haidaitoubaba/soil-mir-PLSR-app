from dataclasses import replace
from math import factorial

import joblib
import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression

from soil_mir.general_a_settings import (
    GENERAL_A_METHODS,
    effective_smoothing_window,
    method_option_label,
    method_support_table,
    validate_training_options,
)
from soil_mir.io import quant2_spectra
from soil_mir.io.quant2_spectra import Roster, acquisition_bases, archived_acquisition_bases
from soil_mir.modeling import fit_calibration_model, predict_model_bundle
from soil_mir.quant2 import derivative, preprocess, validate_selection
from soil_mir.quant2_pls import (
    MSC_BIDIAGONAL_FIT,
    MSC_CENTERED_FIT,
    calibration_centers,
    calibration_coefficients,
    calibration_fit_rule,
)
from soil_mir.quant2_prediction import Quant2Predictor, fit_predictor
from soil_mir.quant2_recipes import recipe
from soil_mir.quant2_training import fit_general_a, predict_method_scale
from soil_mir.services.prediction import load_model_bundle


def polynomial_filter(matrix, axis, width, order):
    """Fit each complete local polynomial independently in physical wavenumber units."""
    half = width // 2
    result = np.empty_like(matrix)
    for index in range(len(axis)):
        center = min(max(index, half), len(axis) - 1 - half)
        window = slice(center - half, center + half + 1)
        delta = axis[window] - axis[index if order == 0 else center]
        design = np.stack([np.ones(width), delta, delta**2], axis=1)
        coefficients = np.linalg.lstsq(design, matrix[:, window].T, rcond=None)[0]
        result[:, index] = factorial(order) * coefficients[order]
    return result


def recipe_filter(matrix, axis, width, order):
    if order != 2:
        return polynomial_filter(matrix, axis, width, order)
    # Obtain each weight by fitting a unit impulse; the archive stores these point-domain
    # weights and each filtered scan in single precision.
    t = np.arange(width) - width // 2
    vandermonde = np.column_stack([np.ones(width), t, t * t])
    weights = (2 * np.linalg.lstsq(vandermonde, np.eye(width), rcond=None)[0][2]).astype("f4")
    step = (axis[-1] - axis[0]) / (len(axis) - 1)
    views = np.lib.stride_tricks.sliding_window_view(matrix, width, axis=1)
    middle = ((views @ weights.astype(float)) / step**2).astype("f4")
    return np.pad(middle, ((0, 0), (width // 2, width // 2)), mode="edge")


@pytest.mark.parametrize("width", [5, 9, 13, 17, 21, 25])
def test_filter_orders_on_full_grid_and_acquisition_edges(width):
    axis = np.linspace(160, 64, 65)
    t = axis - 109
    matrix = np.stack([np.ones(len(t)), 1 + 0.21 * t, 3 - 0.7 * t + 0.12 * t**2, np.sin(t / 8)])
    matrix[-1, [2, 14, -2]] += [1.7, -0.6, 0.4]
    target = axis[6:-5]
    for order in [0, 1, 2]:
        independent = recipe_filter(matrix, axis, width, order)
        np.testing.assert_allclose(derivative(matrix, axis, width, order), independent, atol=3e-11)
        aligned, values = acquisition_bases(matrix, axis, target, width, [order])
        np.testing.assert_array_equal(aligned, matrix[:, 6:-5])
        np.testing.assert_allclose(values[order], independent[:, 6:-5], atol=3e-11)
        shifted = target + 0.21
        aligned, values = acquisition_bases(matrix, axis, shifted, width, [order])
        np.testing.assert_allclose(
            values[order], recipe_filter(aligned, shifted, width, order), atol=3e-11
        )
        if order == 0:
            np.testing.assert_allclose(independent[:3], matrix[:3], atol=3e-11)
        if order == 2:
            ideal = polynomial_filter(matrix, axis, width, order)
            np.testing.assert_allclose(ideal[:2], 0, atol=3e-11)
            np.testing.assert_allclose(ideal[2], 0.24, atol=3e-11)
            # The finite precision error bound includes rounding every point-domain
            # coefficient and the final per-spectrum result.
            bound = np.max(np.abs(matrix), axis=1) * width * np.finfo("f4").eps
            assert np.all(np.max(np.abs(independent - ideal), axis=1) <= bound)


def fixed_matrix(base, bands, code, reference=None):
    parts = [np.asarray(base[:, segment], dtype=float) for segment in bands]
    if code in (5, 102):
        if reference is None:
            joined = np.column_stack(parts)
            total = np.zeros(joined.shape[1], dtype="f4")
            for row in joined:
                total += row.astype("f4")
            common = (total / np.float32(len(joined))).astype(float)
        else:
            common = reference
        output = []
        offset = 0
        for band in parts:
            ref = common[offset : offset + band.shape[1]]
            offset += band.shape[1]
            design = np.stack([np.ones(len(ref)), ref], axis=1)
            intercept, slope = np.linalg.lstsq(design, band.T, rcond=None)[0]
            corrected = (band - intercept[:, None]) / slope[:, None]
            output.append(corrected.astype("f4").astype(float))
        return np.concatenate(output, axis=1), common
    joined = np.concatenate(parts, axis=1)
    if code == 101:
        joined -= joined.mean(axis=1, keepdims=True)
        joined /= np.sqrt(np.sum(joined**2, axis=1, keepdims=True))
    return joined, None


def independent_predict(train, y, target, rank, code):
    if code != 5:
        return PLSRegression(rank, scale=False).fit(train, y).predict(target).ravel()
    total = np.add.accumulate(train.astype("f4"), axis=0)[-1]
    train_center = total / np.float32(len(y))
    mean_y = float(np.float32(y.mean()))
    x, centered_y = train - train_center, y - mean_y
    # Appending paired negatives forces the independent solver's automatic centering to zero.
    oracle = PLSRegression(rank, scale=False).fit(
        np.concatenate((x, -x)), np.concatenate((centered_y, -centered_y))
    )
    return (target - train_center) @ oracle.coef_.ravel() + mean_y


def test_standalone_msc_centers_are_from_ordered_calibration_and_survive_reload(tmp_path):
    rng = np.random.default_rng(291)
    axis = np.linspace(3000, 1000, 37)
    spectra = (2 + np.sin(axis / 220) + rng.normal(0, 0.17, (37, len(axis)))).astype("f4")
    reference = np.linspace(2.13, 3.89, len(spectra)).astype("f4")
    y = reference.astype(float)
    roles = np.zeros(len(y), dtype=int)
    roles[-8:] = 1
    calibration = roles == 0
    regions = ((axis[3], axis[-4], 1, 1),)
    roster = Roster("component", (), roles, np.arange(len(y)), y, axis, spectra, 17, True)
    corrected, msc = preprocess(spectra, axis, regions, 5, calibration)
    total = np.zeros(corrected.shape[1], dtype="f4")
    for row in corrected[calibration]:
        total += row.astype("f4")
    cx = total / np.float32(calibration.sum())
    cy = float(np.float32(y[calibration].mean()))
    assert np.any(cx != corrected[calibration].mean(axis=0))
    expected_x = (corrected[calibration] - cx).astype("f4").astype(float)
    expected_y = (y[calibration] - cy).astype("f4").astype(float)
    covariance = (expected_x.T @ expected_y).astype("f4").astype(float)
    covariance_norm = np.linalg.norm(covariance)
    weight = (covariance / covariance_norm).astype("f4").astype(float)
    score_norm = np.linalg.norm((expected_x @ weight).astype("f4").astype(float))
    beta = (weight / score_norm) * (covariance_norm / score_norm)
    expected = (corrected[~calibration] - cx) @ beta + cy

    predictor = fit_predictor(roster, regions, 5, 1)
    np.testing.assert_array_equal(predictor.msc_reference, msc)
    np.testing.assert_array_equal(predictor.mean, cx)
    assert predictor.mean_y == cy
    assert predictor.fit_rule == MSC_BIDIAGONAL_FIT
    np.testing.assert_allclose(predictor.coefficient, beta, rtol=0, atol=1e-13)
    validation = validate_selection(roster, regions, 5, 1)
    np.testing.assert_allclose(validation.predictions[0], expected, rtol=0, atol=1e-13)

    path = tmp_path / "standalone_msc.npz"
    path.write_bytes(predictor.to_bytes())
    np.testing.assert_array_equal(
        Quant2Predictor.from_file(path).predict(corrected), predictor.predict(corrected)
    )
    changed_x, changed_y = spectra.copy(), y.copy()
    changed_x[~calibration] *= 2
    changed_y[~calibration] += 50
    perturbed = replace(roster, spectra=changed_x, reference=changed_y)
    assert predictor.to_bytes() == fit_predictor(perturbed, regions, 5, 1).to_bytes()

    legacy = replace(predictor, fit_rule=MSC_CENTERED_FIT)
    path.write_bytes(legacy.to_bytes())
    np.testing.assert_array_equal(
        Quant2Predictor.from_file(path).predict(corrected), legacy.predict(corrected)
    )


def test_standalone_second_derivative_fixed_fit_rounds_the_native_component_stages(tmp_path):
    rng = np.random.default_rng(268)
    axis = np.arange(150.0, 110.0, -1)
    spectra = np.sin(axis / 8) + rng.normal(0, 0.011, (22, len(axis)))
    y = np.linspace(2.43, 3.07, len(spectra)).astype("f4").astype(float)
    roles = np.r_[np.zeros(18, dtype=int), np.ones(4, dtype=int)]
    roster = Roster("component", (), roles, np.arange(len(y)), y, axis, spectra, 17, True)
    regions = ((axis[1], axis[-3], 1, 1),)
    cal = roles == 0
    prepared = recipe_filter(spectra, axis, 17, 2)[:, 1:-2]
    center = np.add.accumulate(prepared[cal], axis=0)[-1] / np.float32(cal.sum())
    ym = float(np.float32(y[cal].mean()))
    x = (prepared - center).astype(float)
    yc = (y[cal] - ym).astype("f4").astype(float)
    weight = (x[cal].T @ yc).astype("f4").astype(float)
    weight = (weight / np.linalg.norm(weight)).astype("f4").astype(float)
    score = (x[cal] @ weight).astype("f4").astype(float)
    length = np.linalg.norm(score)
    normalized = (score / length).astype("f4").astype(float)
    expected = x[~cal] @ (weight / length * (normalized @ yc)) + ym

    validation = validate_selection(roster, regions, 8, 1)
    predictor = fit_predictor(roster, regions, 8, 1)
    np.testing.assert_array_equal(predictor.mean, center)
    assert predictor.mean_y == ym
    np.testing.assert_allclose(validation.predictions[0], expected, rtol=0, atol=1e-13)
    output = tmp_path / "standalone_derivative.npz"
    output.write_bytes(predictor.to_bytes())
    reloaded = Quant2Predictor.from_file(output)
    np.testing.assert_allclose(reloaded.predict(prepared[~cal]), expected, rtol=0, atol=1e-13)
    output.write_bytes(replace(predictor, fit_rule="future-fit-rule").to_bytes())
    with pytest.raises(ValueError, match="fitting rule"):
        Quant2Predictor.from_file(output)


@pytest.mark.parametrize("code", [5, 8])
@pytest.mark.parametrize("signal", ["identical spectra", "constant response", "one component"])
def test_native_center_roundoff_does_not_create_independent_components(code, signal):
    rng = np.random.default_rng(23)
    x = rng.normal(2, 0.2, (2, 29)).astype("f4").astype(float)
    response = rng.normal(2, 0.5, 37)
    if signal == "identical spectra":
        matrix = np.tile(x[0], (len(response), 1))
    elif signal == "constant response":
        matrix = x[0] + rng.normal(0, 0.21, (len(response), x.shape[1]))
        response[:] = 2.123456789
    else:
        # Two distinct spectra have one affine direction after centering.
        matrix = x[np.arange(len(response)) % 2]
    center, mean_y = calibration_centers(matrix, response)
    path = calibration_coefficients(
        matrix, response, center, mean_y, 3, calibration_fit_rule(code)
    )
    assert len(list(path)) == (1 if signal == "one component" else 0)


@pytest.mark.parametrize("code", [5, 8, 100, 101, 102])
def test_full_recipe_channels_every_rank_msc_reference_and_saved_blind_prediction(code, tmp_path):
    rng = np.random.default_rng(251)
    axis = np.linspace(194, 68, 64)
    x = rng.normal(0, 0.16, (32, len(axis))) + np.sin(axis / 11) + 0.3 * np.cos(axis / 19)
    x[::3, 6:19] += 0.8 * np.cos(axis[6:19] / 9)
    y = 4 + rng.normal(0, 0.15, len(x)) + 0.11 * x[:, 24]
    bands = [slice(4, 21), slice(37, 56)]
    regions = tuple((axis[s.start], axis[s.stop - 1], 1, 1) for s in bands)
    ids = np.repeat(np.arange(16), 2)
    folds = ids % 4
    rec = recipe(code)
    base = x if rec.order is None else recipe_filter(x, axis, 9, rec.order)
    expected, reference = fixed_matrix(base, bands, code)
    observed, msc = preprocess(base, axis, regions, code, slice(None))
    np.testing.assert_allclose(observed, expected, atol=2e-11)
    if reference is not None:
        np.testing.assert_allclose(msc, reference)
        assert not np.allclose(reference, fixed_matrix(base[folds != 0], bands, code)[1])
    cfg = dict(
        preprocessing_methods=[code],
        sg_window=9,
        sg_windows=[9],
        max_rank=3,
        saved_rank=2,
        fixed_regions_cm1=[(hi, lo) for hi, lo, *_ in regions],
        _inner_fold_ids=folds,
    )
    train = fit_calibration_model if rec.name in GENERAL_A_METHODS else fit_general_a
    model, *_ = train(x, y, ids, axis, cfg, ids)
    assert model["preprocessing_recipe_id"] == rec.identifier
    assert model["contains_app_extensions"] == (code >= 100)
    assert model["preprocessing"]["sg_order"] == rec.order
    assert model["preprocessing"]["numeric_precision"] == rec.precision
    assert model["selected_sg_window"] == (9 if rec.uses_window else None)
    expected_oof = np.empty((3, len(y)))
    for i in range(1, 4):
        for fold in np.unique(folds):
            held = folds == fold
            expected_oof[i - 1, held] = independent_predict(
                expected[~held], y[~held], expected[held], i, code
            )
    np.testing.assert_allclose(model["selected_validation_predictions"], expected_oof, atol=3e-10)
    press = np.sum((y - expected_oof) ** 2, axis=1)
    curves = model["calibration_search_results"]
    np.testing.assert_allclose(curves.loc[curves.Phase == "Final fixed validation", "PRESS"], press)
    if reference is not None:
        np.testing.assert_allclose(model["preprocessing"]["msc_reference"], reference)

    unseen = rng.normal(0, 0.12, (3, len(axis))) + np.cos(axis / 17)
    base = unseen if rec.order is None else recipe_filter(unseen, axis, 9, rec.order)
    blind, _ = fixed_matrix(base, bands, code, reference)
    independently_predicted = independent_predict(expected, y, blind, 2, code)
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    restored = load_model_bundle(path)
    np.testing.assert_allclose(
        predict_model_bundle(restored, unseen, axis), independently_predicted
    )
    for i, spectrum in enumerate(unseen):
        np.testing.assert_allclose(
            predict_method_scale(restored, [(spectrum[::-1], axis[::-1])]),
            independently_predicted[i],
        )
    packed = tmp_path / "predictor.npz"
    packed.write_bytes(model["quant2_predictor"].to_bytes())
    predictor = Quant2Predictor.from_file(packed)
    assert predictor.spectral_recipe.identifier == rec.identifier
    np.testing.assert_allclose(predictor.predict(blind), independently_predicted)


def test_window_independent_search_and_mixed_search_deduplicate():
    rng = np.random.default_rng(91)
    axis = np.arange(100.0, 29.0, -1)
    x = rng.normal(size=(24, len(axis)))
    ids = np.repeat(np.arange(12), 2)
    y = 0.3 * x[:, 19] + rng.normal(size=len(x))
    cfg = dict(
        preprocessing_methods=["Raw Spectra", "SNV"],
        sg_window=0,
        sg_windows=[4, 4, 8],
        sg_polyorder=4,
        max_rank=2,
        _inner_fold_ids=ids % 3,
    )
    validate_training_options(cfg)
    model, *_ = fit_calibration_model(x, y, ids, axis, cfg, ids)
    assert model["sg_windows"] == [] and len(model["window_comparison"]) == 1
    assert model["general_a_trials"]["Smoothing points"].isna().all()
    cfg.update(preprocessing_methods=[0, 7, 8], sg_window=9, sg_windows=[5, 9, 13], sg_polyorder=2)
    mixed, *_ = fit_general_a(x, y, ids, axis, cfg, ids)
    table = mixed["general_a_trials"]
    assert table.Trial.is_unique and table.Selected.sum() == 1
    raw = table.loc[table["Method code"] == 0]
    assert (
        raw.Mask.tolist()
        == model["general_a_trials"].loc[lambda t: t["Method code"] == 0].Mask.tolist()
    )
    assert raw["Smoothing points"].isna().all()
    for width in [5, 9, 13]:
        applicable = table.loc[table["Requested windows"].map(lambda values: width in values)]
        row = mixed["window_comparison"].loc[lambda t: t["Smoothing points"] == width].iloc[0]
        assert row.RMSECV == applicable.RMSECV.min()
        assert row.Trial in applicable.Trial.values
    d2 = table.loc[table["Method code"] == 8]
    assert set(d2["Smoothing points"]) == {9, 13}
    assert all(
        values == (5, 9) for values in d2.loc[d2["Smoothing points"] == 9, "Requested windows"]
    )
    assert not d2.duplicated(["Mask", "Smoothing points"]).any()
    assert set(table.loc[table["Method code"] == 7, "Smoothing points"]) == {5, 9, 13}
    assert effective_smoothing_window(100, 5) == effective_smoothing_window(7, 5) == 5
    assert effective_smoothing_window(8, 5) == effective_smoothing_window(102, 5) == 9
    only, *_ = fit_general_a(
        x, y, ids, axis, dict(cfg, preprocessing_methods=[8], sg_window=5, sg_windows=[5, 9]), ids
    )
    assert only["selected_sg_window"] == only["quant2_predictor"].window == 9
    assert only["selected_requested_sg_window"] == 5
    assert only["requested_sg_windows"] == [5, 9] and only["sg_windows"] == [9]
    assert only["window_comparison"].Trial.nunique() == 1


def test_public_menu_preserves_original_defaults_and_labels_verified_extensions():
    rows = method_support_table()
    assert tuple(r["Method"] for r in rows if r["Selectable"]) == GENERAL_A_METHODS
    assert GENERAL_A_METHODS[:4] == (
        "1st Derivative",
        "1st Deriv + SLS",
        "1st Deriv + SNV",
        "1st Deriv + MSC",
    )
    assert method_option_label("Raw Spectra") == "Raw Spectra"
    assert method_option_label("SG Smoothing") == "SG Smoothing (App extension)"
    assert "replacement" in method_option_label("Unmapped legacy option")
    for row in rows:
        if not row["Selectable"]:
            assert "unavailable" in method_option_label(row["Method"])


def test_all_archive_edge_orders_and_resampled_spectra(tmp_path, monkeypatch):
    rng = np.random.default_rng(90)
    source = np.arange(130.0, 40, -1)
    target = source[7:-8]
    scan = rng.normal(size=len(source))
    shifted = source + 0.16
    # A quadratic acquisition has an exact resampling oracle on the method grid.
    polynomial = 0.4 - shifted / 85 + (shifted / 57) ** 2
    on_target = 0.4 - target / 85 + (target / 57) ** 2
    paths = [tmp_path / "same.0", tmp_path / "resampled.0"]
    lookup = {paths[0]: (scan, source), paths[1]: (polynomial, shifted)}
    monkeypatch.setattr(quant2_spectra, "list_opus_files", lambda _: paths)
    monkeypatch.setattr(quant2_spectra, "read_absorbance", lookup.__getitem__)
    model = Roster(
        "archive",
        tuple(p.name for p in paths),
        np.zeros(2),
        np.arange(2),
        np.ones(2),
        target,
        np.stack([scan[7:-8], on_target]),
        9,
        False,
    )
    prepared, audit = archived_acquisition_bases(model, tmp_path, (0, 1, 2))
    assert audit["Aligned acquisition rows"] == audit["Embedded resampled rows"] == 1
    for order in (0, 1, 2):
        np.testing.assert_allclose(
            prepared[order][0],
            recipe_filter(scan[None, :], source, 9, order)[0, 7:-8],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            prepared[order][1],
            recipe_filter(on_target[None, :], target, 9, order)[0],
            atol=1e-12,
        )
    assert archived_acquisition_bases(replace(model, smoothing=0), tmp_path, ()) == ({}, audit)


@pytest.mark.parametrize("code", [0, 3, 7, 9, 10, 11])
def test_v1_general_a_predictor_uses_frozen_dispatch(tmp_path, code):
    rng = np.random.default_rng(31)
    axis = np.arange(40.0, 1.0, -1)
    x = rng.normal(size=(24, len(axis)))
    y = rng.normal(size=len(x))
    model = Roster("test", (), np.zeros(len(x)), np.arange(len(x)) % 4, y, axis, x, 5, False)
    regions = [(axis[0], axis[-1], 1, 1)]
    native = fit_predictor(model, regions, code, 2)
    legacy = replace(native, recipe_version=1, recipe_id="")
    del legacy.recipe_version, legacy.recipe_id
    bundle = dict(
        algorithm_version="quant2-general-a-v1",
        quant2_predictor=legacy,
        response_transform="none",
        response_transform_parameter=None,
        wavenumbers=axis,
    )
    saved = tmp_path / "v1.joblib"
    joblib.dump(bundle, saved)
    expected = native.predict_prepared(x, derivative(x, axis, 5))
    np.testing.assert_array_equal(predict_model_bundle(load_model_bundle(saved), x, axis), expected)
    # The v1 portable format had only these numeric fields and no recipe identifier.
    portable = tmp_path / "v1.npz"
    fields = (
        "component",
        "axis",
        "regions",
        "method",
        "window",
        "rank",
        "msc_reference",
        "mean",
        "coefficient",
        "mean_y",
    )
    np.savez_compressed(portable, format_version=1, **{k: getattr(legacy, k) for k in fields})
    loaded = Quant2Predictor.from_file(portable)
    np.testing.assert_array_equal(loaded.predict_prepared(x, derivative(x, axis, 5)), expected)
    with pytest.raises(ValueError, match="order-keyed"):
        validate_selection(model, regions, 8, 2, derivative(x, axis, 5))


@pytest.mark.parametrize("code", [5, 8, 101, 102])
def test_v2_double_precision_predictor_uses_its_saved_recipe(tmp_path, code):
    rec = recipe(code)
    rng = np.random.default_rng(412)
    axis = np.arange(73.0, 18, -1)
    scans = rng.normal(size=(4, len(axis))) + np.cos(axis / 6)
    base = polynomial_filter(scans, axis, 9, 2) if rec.order == 2 else scans
    ref = np.empty(0)
    if rec.post == "segment_msc":
        ref = base[:3].mean(axis=0)
        intercept, slopes = np.linalg.lstsq(
            np.column_stack([np.ones(len(ref)), ref]), base.T, rcond=None
        )[0]
        expected = (base - intercept[:, None]) / slopes[:, None]
    elif rec.post == "concatenated_l2":
        residual = base - base.mean(axis=1, keepdims=True)
        expected = residual / np.linalg.norm(residual, axis=1, keepdims=True)
    else:
        expected = base
    beta = rng.normal(size=len(axis))
    predictor = Quant2Predictor(
        "old",
        axis,
        ((axis[0], axis[-1], 1, 1),),
        code,
        9,
        1,
        ref,
        np.zeros(len(axis)),
        beta,
        0.0,
        2,
        rec.identifier,
    )
    portable = tmp_path / "v2.npz"
    portable.write_bytes(predictor.to_bytes())
    restored = Quant2Predictor.from_file(portable)
    assert restored.recipe_version == 2
    bundle = {"quant2_predictor": restored}
    np.testing.assert_allclose(
        predict_method_scale(bundle, [(row, axis) for row in scans]),
        expected @ beta,
        rtol=2e-12,
        atol=2e-12,
    )
