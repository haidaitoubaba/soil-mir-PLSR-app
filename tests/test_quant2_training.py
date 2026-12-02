import json
import sqlite3
from contextlib import closing

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.cross_decomposition import PLSRegression

from soil_mir.io.quant2 import Quant2Method
from soil_mir.io.quant2_spectra import Roster, acquisition_values
from soil_mir.modeling import fit_calibration_model, predict_model_bundle
from soil_mir import quant2
from soil_mir.quant2 import derivative, general_a, preprocess, rank_from_press, validate_matrix
from soil_mir.quant2_cv import validate_with_plan, validation_plan
from soil_mir.quant2_training import ALGORITHM_VERSION, fit_archived_bundle, predict_method_scale
from soil_mir.transforms import apply_transform, back_transform


def dataset():
    rng = np.random.default_rng(501)
    ids = np.repeat(np.arange(12), [1, 2, 3] * 4)
    axis = np.linspace(550, 1250, 61)
    x = rng.normal(size=(len(ids), len(axis))) + ids[:, None] * np.cos(axis / 65) / 8
    y = 3 + ids / 6 + (ids % 4) / 5
    cfg = {
        "sg_window": 5,
        "max_rank": 3,
        "property_name": "soil test",
        "internal_cv_folds": 3,
        "preprocessing_methods": ["Raw Spectra"],
        "_inner_fold_ids": 1 + ids % 3,
        "_scan_names": [f"scan-{i}" for i in range(len(x))],
    }
    return x, y, ids, axis, cfg, np.asarray([str(g % 2) for g in ids])


@pytest.mark.parametrize("transform", ["boxcox", "yeojohnson"])
def test_fitted_lambda_rank_curve_and_blind_reload(transform, tmp_path):
    x, y, ids, axis, cfg, labels = dataset()
    cfg.update(transform=transform, fixed_regions_cm1=[(axis[-1], axis[0])], saved_rank=2)
    bundle, best, removed, curves = fit_calibration_model(x, y, ids, axis, cfg, labels)
    folds = cfg["_inner_fold_ids"]
    direct = np.empty((3, len(y)))
    original = np.empty_like(direct)
    for group in np.unique(folds):
        test = folds == group
        response, lam = apply_transform(y[~test], transform)
        assert bundle["fold_lambdas"][group] == pytest.approx(lam)
        for rank in range(1, 4):
            pls = PLSRegression(rank, scale=False).fit(x[~test], response)
            direct[rank - 1, test] = pls.predict(x[test]).ravel()
            original[rank - 1, test] = back_transform(direct[rank - 1, test], transform, lam)
    np.testing.assert_allclose(bundle["selected_validation_predictions"], direct, atol=1e-11)
    by_soil = np.stack([original[:, ids == g].mean(axis=1) for g in np.unique(ids)], axis=1)
    measured = np.array([y[ids == g].mean() for g in np.unique(ids)])
    press = np.sum((by_soil - measured) ** 2, axis=1)
    path = curves[curves.Phase == "Final fixed validation"]
    np.testing.assert_allclose(path.PRESS, press)
    np.testing.assert_allclose(path.RMSECV, np.sqrt(press / len(measured)))
    assert bundle["recommended_rank"] == rank_from_press(press, len(measured))
    assert bundle["selected_rank"] == best["Rank"] == 2 and not removed
    assert bundle["scoring_scale"] == "original" and bundle["scoring_unit"] == "soil"
    assert bundle["scored_count"] == len(measured)
    assert bundle["response_transform_parameter"] == pytest.approx(apply_transform(y, transform)[1])
    changed = y.copy()
    changed[folds == 1] *= 1.02
    changed_bundle, *_ = fit_calibration_model(x, changed, ids, axis, cfg, labels)
    assert changed_bundle["fold_lambdas"][1] == bundle["fold_lambdas"][1]
    np.testing.assert_allclose(
        changed_bundle["selected_validation_predictions"][:, folds == 1],
        bundle["selected_validation_predictions"][:, folds == 1],
        atol=1e-12,
    )
    target = tmp_path / "saved.joblib"
    joblib.dump(bundle, target)
    restored = joblib.load(target)
    expected = PLSRegression(2, scale=False).fit(x, apply_transform(y, transform)[0]).predict(x)
    np.testing.assert_allclose(
        predict_method_scale(restored, [(row, axis) for row in x]), expected.ravel(), atol=1e-11
    )
    np.testing.assert_allclose(
        predict_model_bundle(restored, x, axis),
        back_transform(expected.ravel(), transform, bundle["response_transform_parameter"]),
    )


def test_fixed_scale_scores_spectra_smoothing_ties_and_outer_method_equivalence():
    x, y, ids, axis, cfg, labels = dataset()
    cfg.update(transform="sqrt", sg_windows=[3, 5, 7])
    frozen = None
    for method in ("kfold", "monte_carlo", "loso", "logo", "kennard_stone"):
        bundle, _, _, path = fit_calibration_model(
            x, y, ids, axis, dict(cfg, method=method), labels
        )
        assert bundle["algorithm_version"] == ALGORITHM_VERSION
        assert bundle["scoring_scale"] == "method" and bundle["scoring_unit"] == "spectrum"
        assert bundle["selected_sg_window"] is None and not bundle["smoothing_applicable"]
        assert bundle["sg_windows"] == [] and bundle["requested_sg_windows"] == [3, 5, 7]
        assert len(bundle["window_comparison"]) == 1
        selected = path.loc[path.Selected].iloc[0]
        current = (
            bundle["general_a_trials"].Mask.tolist(),
            bundle["selected_regions_cm1"],
            bundle["recommended_rank"],
            predict_model_bundle(bundle, x[:1], axis)[0],
        )
        if frozen is None:
            frozen = current
        assert current == frozen
        predictions = bundle["selected_validation_predictions"]
        press = np.sum((np.sqrt(y) - predictions) ** 2, axis=1)
        assert selected.PRESS == pytest.approx(press[int(selected.Rank) - 1])
        assert selected.RMSECV == pytest.approx(np.sqrt(selected.PRESS / len(y)))


def test_native_sources_and_co2_bands_match_prepared_matrix():
    x, y, ids, axis, cfg, labels = dataset()
    rng = np.random.default_rng(633)
    target = axis[::-1][2:-2]
    rows = []
    for i in range(len(x)):
        source = axis if i % 2 else axis + 0.2
        rows.append((rng.normal(size=len(source)), source))
    cfg.update(
        _raw_spectra=rows,
        _method_axis=target,
        exclude_co2=True,
        co2_exclude_min=850,
        co2_exclude_max=910,
        preprocessing_methods=["1st Deriv + MSC"],
        saved_rank=1,
    )
    bundle, _, _, _ = fit_calibration_model(x[:, 4:-4], y, ids, axis[4:-4], cfg, labels)
    predictor = bundle["quant2_predictor"]
    values, dx = zip(*(acquisition_values(row[::-1], a[::-1], target, 5) for row, a in rows))
    assert not np.allclose(dx[1][:2], derivative(np.stack(values)[1:2], target, 5)[0, :2])
    fitted, ref = preprocess(np.stack(dx), target, predictor.regions, 11, slice(None))
    np.testing.assert_allclose(predictor.msc_reference, ref)
    direct = PLSRegression(1, scale=False).fit(fitted, y)
    np.testing.assert_allclose(predict_method_scale(bundle, rows), direct.predict(fitted).ravel())
    for intervals in bundle["general_a_trials"].Regions:
        assert all(lo > 910 or hi < 850 for hi, lo, _, _ in intervals)
    with pytest.raises(ValueError, match="does not cover"):
        predict_method_scale(bundle, [(rows[1][0][4:-4], rows[1][1][4:-4])])


def test_common_rank_exhaustion_and_invalid_controls():
    x, y, ids, axis, cfg, labels = dataset()
    # Two independent spectral directions across all rows. Fold 1 has only one.
    t = np.arange(len(y), dtype=float)
    fold = cfg["_inner_fold_ids"]
    low_rank = t[:, None] * np.sin(axis / 93) + (fold == 1)[:, None] * np.cos(axis / 71)
    result = validate_matrix(low_rank, y, np.zeros(len(y)), fold, False, 20)
    assert result.predictions.shape == (1, len(y))
    assert "fold(s) [1]" in result.limit_reason
    bundle, *_ = fit_calibration_model(x, y, ids, axis, dict(cfg, max_rank=40), labels)
    assert bundle["requested_max_rank"] == 40
    assert bundle["effective_max_rank"] <= min((fold != k).sum() - 1 for k in np.unique(fold))
    with pytest.raises(ValueError, match="was not successfully validated"):
        fit_calibration_model(x, y, ids, axis, dict(cfg, saved_rank=40), labels)
    with pytest.raises(
        ValueError, match="Unsupported General A preprocessing option.*Unknown spectral recipe"
    ):
        fit_calibration_model(
            x, y, ids, axis, dict(cfg, preprocessing_methods=["Unknown spectral recipe"]), labels
        )
    bad = fold.copy()
    bad[-1] += 1
    with pytest.raises(ValueError, match="cross supplied inner fold boundaries"):
        fit_calibration_model(x, y, ids, axis, dict(cfg, _inner_fold_ids=bad), labels)


def test_max_rank_above_fifteen_and_orthogonal_response():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(72, 83))
    y = rng.normal(size=len(x))
    folds = np.arange(len(x)) % 4
    path = validate_matrix(x, y, np.zeros(len(x)), folds, False, 20)
    assert path.predictions.shape == (20, 72)
    held = folds == 3
    direct = PLSRegression(20, scale=False).fit(x[~held], y[~held]).predict(x[held])
    np.testing.assert_allclose(path.predictions[-1, held], direct.ravel(), atol=1e-11)
    with pytest.raises(ValueError, match="exhausted at rank 1"):
        validate_matrix(x, np.full(72, 3.7), np.zeros(72), folds, False, 3)


def test_fixed_archive_uses_saved_rank_and_only_calibration_rows(tmp_path):
    x, y, ids, axis, cfg, _ = dataset()
    roles = np.where(ids < 8, 0, np.where(ids < 11, 1, 2))
    reference = np.sqrt(y)
    reference[roles == 2] = np.nan
    target = axis[::-1]
    method = Quant2Method(
        path=tmp_path / "fixed.q2",
        component="sqrt response",
        validation_name="Fixed test",
        test_set=True,
        filenames=tuple(cfg["_scan_names"]),
        roles=roles,
        groups=cfg["_inner_fold_ids"],
        reference=reference,
        axis=target,
        spectra=x[:, ::-1],
        regions=((target[0], target[-1], 1, 1),),
        preprocessing=0,
        smoothing=5,
        stored_rank=2,
        recommended_rank=1,
        rmse=np.ones(3),
        r2_percent=np.zeros(3),
        differences=np.empty((3, 0)),
    )
    bundle = fit_archived_bundle(method, transform="sqrt", optimization_rank=3, sample_ids=ids)
    direct = PLSRegression(2, scale=False).fit(x[roles == 0], reference[roles == 0])
    predicted = direct.predict(x[roles == 1]).ravel()
    assert bundle["selected_rank"] == 2 and bundle["optimization_rank"] == 3
    assert bundle["selected_rank"] == bundle["archived_saved_rank"]
    assert bundle["training_sample_count"] == 8 and bundle["scored_count"] == (roles == 1).sum()
    assert bundle["selection_error_label"] == "RMSEP" and bundle["response_transform"] == "sqrt"
    np.testing.assert_allclose(predict_model_bundle(bundle, x[roles == 1], axis), predicted**2)
    np.testing.assert_allclose(bundle["selected_validation_predictions"][1], predicted)
    method.reference[roles == 1] += 9
    method.spectra[roles == 2] = np.nan
    other = fit_archived_bundle(method, transform="sqrt", optimization_rank=3, sample_ids=ids)
    np.testing.assert_allclose(predict_model_bundle(other, x[roles == 1], axis), predicted**2)


@pytest.mark.parametrize("role", ["outer_calibration", "final_all_samples"])
def test_interrupted_search_resumes_committed_candidate_paths(tmp_path, monkeypatch, role):
    x, y, groups, axis, cfg, labels = dataset()
    generation = {"splitter": "StratifiedGroupKFold", "seed": 42, "actual_folds": 3}
    cfg.update(model_role=role, sg_windows=[5, 7], _inner_split_info=generation)
    expected, *_ = fit_calibration_model(x, y, groups, axis, cfg, labels)
    assert expected["inner_split_info"] == generation
    cached = dict(cfg, _candidate_cache_dir=tmp_path, _fold_fingerprint="outer-and-qc-inputs")
    calls = []
    validate = quant2.validate_selection

    def count(*args, **kwargs):
        calls.append((args[0].smoothing, args[1]))
        return validate(*args, **kwargs)

    def interrupt(trial, _method, _score):
        if trial == 3:
            raise InterruptedError("test interruption")

    monkeypatch.setattr(quant2, "validate_selection", count)
    with pytest.raises(InterruptedError, match="test interruption"):
        fit_calibration_model(
            x, y, groups, axis, dict(cached, _candidate_progress=interrupt), labels
        )
    assert len(calls) == 3
    database = tmp_path / "general_a_candidates.sqlite3"
    with closing(sqlite3.connect(database)) as db:
        entries = db.execute("select summary from rank_paths_v1").fetchall()
        assert len(entries) == 3
        for (payload,) in entries:
            summary = json.loads(payload)
            assert set(summary) == {"rank", "path", "reason"}
            assert set(summary["path"][0]) == {"rmse", "press", "r2", "bias", "error"}
    calls.clear()
    actual, *_ = fit_calibration_model(x, y, groups, axis, cached, labels)
    assert len(calls) == len(expected["general_a_trials"]) - 3
    for key in ("general_a_trials", "calibration_search_results", "window_comparison"):
        pd.testing.assert_frame_equal(actual[key], expected[key], check_exact=True)
    np.testing.assert_array_equal(
        predict_model_bundle(actual, x, axis), predict_model_bundle(expected, x, axis)
    )
    calls.clear()
    fit_calibration_model(x, y, groups, axis, cached, labels)
    assert calls == []
    # Reusing an outer token cannot resurrect a result with a changed calibration reference.
    changed = y.copy()
    changed[0] += 0.125
    altered, *_ = fit_calibration_model(x, changed, groups, axis, cached, labels)
    assert len(calls) == len(altered["general_a_trials"])
    calls.clear()
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("update rank_paths_v1 set summary='damaged' where window=0 and mask=1023")
    recovered, *_ = fit_calibration_model(x, y, groups, axis, cached, labels)
    assert len(calls) == 1
    pd.testing.assert_frame_equal(recovered["general_a_trials"], expected["general_a_trials"])


def test_strict_ties_stop_and_small_improvements_are_kept():
    n = 24
    axis = np.arange(101.0, 0.0, -1)
    main = np.tile([-1.0, 1.0], n // 2)
    noise = np.tile([1.0, 1.0, -1.0, -1.0], n // 4)
    folds = np.repeat([1, 2, 3], 8)
    x = np.zeros((n, len(axis)))
    x[:, 55] = main
    model = Roster(
        "response", tuple(map(str, range(n))), np.zeros(n), folds, main + noise, axis, x, 5, False
    )
    tied = general_a(model, axis[0], axis[-1], [0], 1)
    assert len(tied) == 11 and tied[tied.Accepted].Mask.tolist() == [1023]
    assert tied.iloc[0].RMSECV == tied.iloc[1].RMSECV == 1
    # Only the highest window has a weak spurious signal in the held-out third fold.
    x[:, 5] = 1e-4 * noise * np.where(folds == 3, -1, 1)
    near = general_a(model, axis[0], axis[-1], [0], 1)
    assert near[near.Accepted].Mask.tolist()[:2] == [1023, 1022]
    assert 0 < near.iloc[0].RMSECV - near.iloc[1].RMSECV < 1e-6


def test_saved_automatic_transform_rejects_out_of_domain_blind_prediction():
    x, y, groups, axis, cfg, labels = dataset()
    cfg.update(transform="boxcox", fixed_regions_cm1=[(axis[0], axis[-1])])
    bundle, *_ = fit_calibration_model(x, y, groups, axis, cfg, labels)
    predictor = bundle["quant2_predictor"]
    lam = bundle["response_transform_parameter"]
    assert abs(lam) > 1e-4
    outside = -1 / lam - np.sign(lam)
    row = predictor.mean.copy()
    channel = int(np.argmax(abs(predictor.coefficient)))
    row[channel] += (outside - predictor.mean_y) / predictor.coefficient[channel]
    np.testing.assert_allclose(predict_method_scale(bundle, [(row, predictor.axis)]), [outside])
    with pytest.raises(ValueError, match="non-finite after inverse transformation"):
        predict_model_bundle(bundle, row[None, :], predictor.axis)


def test_fixed_test_spectral_scale_does_not_set_calibration_rank():
    rng = np.random.default_rng(366)
    x = rng.normal(size=(36, 35))
    y = rng.normal(size=len(x))
    roles = np.r_[np.zeros(30), np.ones(6)]
    x[roles == 1] *= 1e10
    actual = validate_matrix(x, y, roles, np.zeros(len(x)), True, 4)
    assert actual.predictions.shape == (4, 6)
    for rank in range(1, 5):
        pls = PLSRegression(rank, scale=False).fit(x[roles == 0], y[roles == 0])
        np.testing.assert_allclose(
            actual.predictions[rank - 1], pls.predict(x[roles == 1]).ravel(), rtol=1e-11, atol=1e-5
        )


def test_invalid_inverse_rank_cannot_score_a_partial_soil_population():
    rng = np.random.default_rng(83)
    train = rng.normal(size=(20, 6))
    y = np.arange(1.0, 21.0) ** 1.4
    response, lam = apply_transform(y, "boxcox")
    coefficients = np.stack(
        [PLSRegression(rank, scale=False).fit(train, response).coef_.ravel() for rank in (1, 2)]
    )
    outside = -1 / lam - np.sign(lam)
    # A single held scan has an invalid inverse at rank 1 and a finite rank-2 inverse.
    delta = np.linalg.lstsq(
        coefficients, [outside - response.mean(), -response.mean()], rcond=None
    )[0]
    test = np.tile(train.mean(axis=0), (4, 1))
    test[0] += delta
    all_y = np.r_[y, [3.0, 3.0, 4.0, 4.0]]
    plan = validation_plan(
        all_y,
        np.r_[np.zeros(20), np.ones(4)],
        np.zeros(24),
        True,
        transform="boxcox",
        sample_ids=np.r_[np.arange(20), [20, 20, 21, 21]],
    )
    path = validate_with_plan(np.vstack([train, test]), plan, 2)
    assert path.recommended_rank == 2 and path.score_count == 2
    assert not np.isfinite(path.press[0]) and "fold(s) [0]" in path.rank_errors[0]
    predicted = back_transform(path.predictions[1], "boxcox", lam).reshape(2, 2).mean(axis=1)
    assert path.press[1] == pytest.approx(np.sum((np.array([3.0, 4.0]) - predicted) ** 2))
    all_outside = np.linalg.lstsq(coefficients, np.full(2, outside - response.mean()), rcond=None)[
        0
    ]
    test[0] = train.mean(axis=0) + all_outside
    invalid = validate_with_plan(np.vstack([train, test]), plan, 2)
    assert invalid.recommended_rank is None and invalid.score_count == 2
    assert len(invalid.rank_errors) == 2 and not np.isfinite(invalid.press).any()
    assert all("fold(s) [0]" in error for error in invalid.rank_errors)
