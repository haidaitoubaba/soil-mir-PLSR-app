"""Shared QUANT2 General A fitting and blind prediction for Soil MIR model bundles."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from soil_mir.general_a_settings import ALGORITHM_VERSION
from soil_mir.io.opus import OPUS_NATIVE
from soil_mir.io.quant2 import companion_file, load_optimization
from soil_mir.io.quant2_spectra import (
    Roster,
    acquisition_batches,
    acquisition_matrix,
    common_calibration_axis,
    prepare_bases,
    uniform_axis,
)
from soil_mir.quant2 import (
    format_regions,
    general_a,
    mark_requested_windows,
    region_slices,
    regions_for_mask,
    search_bounds,
    validate_selection,
)
from soil_mir.quant2_cv import validation_plan
from soil_mir.quant2_prediction import fit_predictor
from soil_mir.quant2_recipes import (
    RECIPES,
    RECIPE_VERSION,
    effective_smoothing_window,
    recipe,
    search_window_groups,
)
from soil_mir.preprocessing import LEGACY_PREPROCESSING_NAMES
from soil_mir.splits import inner_split_info, validate_sample_ids
from soil_mir.transforms import VALID_TRANSFORMS, apply_transform


APP_NAMES = {code: r.name for code, r in RECIPES.items()}


def preprocessing_code(value):
    return recipe(value).code


def _integer(value, description, upper=None):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < 1
        or (upper is not None and value > upper)
    ):
        limit = f" from 1 to {upper}" if upper is not None else " greater than zero"
        raise ValueError(f"{description} must be an integer{limit}.")
    return int(value)


def _methods_and_windows(cfg):
    requested = cfg.get("preprocessing_methods")
    if requested is None:
        requested = LEGACY_PREPROCESSING_NAMES
    methods, unsupported = [], []
    for name in requested:
        try:
            methods.append(preprocessing_code(name))
        except ValueError:
            unsupported.append(repr(name))
    if unsupported:
        raise ValueError("Unsupported General A preprocessing options: " + ", ".join(unsupported))
    if not methods or len(methods) != len(set(methods)):
        raise ValueError("Choose at least one unique General A preprocessing method.")
    fixed = cfg.get("fixed_preprocessing")
    fixed_method = None if fixed is None else preprocessing_code(fixed)
    filter_methods = methods if fixed_method is None else [*methods, fixed_method]
    if not any(recipe(m).uses_window for m in filter_methods):
        # The roster's window field is unused for these recipes, including old profiles
        # that stored a now-invalid SG setting. KS has its own split-design settings.
        return tuple(methods), (), 17, fixed_method
    base = _integer(cfg.get("sg_window", 17), "Base SG window")
    candidates = cfg.get("sg_windows")
    if candidates is None or not len(candidates):
        candidates = (base,)
    windows = tuple(_integer(x, "SG window") for x in candidates)
    if (
        not windows
        or len(set(windows)) != len(windows)
        or any(w < 3 or w % 2 == 0 for w in (base, *windows))
    ):
        raise ValueError("Choose unique, odd smoothing windows of at least three points.")
    if cfg.get("sg_polyorder", 2) != 2:
        raise ValueError("General A spectral filters require SG polynomial order 2.")
    return tuple(methods), windows, base, fixed_method


def _fold_ids(groups, labels, cfg):
    supplied = cfg.get("_inner_fold_ids")
    if supplied is not None:
        ids = np.asarray(supplied)
        if ids.shape != groups.shape or not np.issubdtype(ids.dtype, np.integer):
            raise ValueError("Provide one integer inner fold ID for each calibration spectrum.")
        ownership = pd.DataFrame({"Sample": groups, "Fold": ids})
        if ownership.groupby("Sample").Fold.nunique().gt(1).any():
            raise ValueError("Replicates of a physical soil cross supplied inner fold boundaries.")
        if len(np.unique(ids)) < 2 or len(ids) - np.unique(ids, return_counts=True)[1].max() < 2:
            raise ValueError(
                "Supplied inner folds need at least two training spectra in each fold."
            )
        info = cfg.get("_inner_split_info") or {"splitter": "Supplied physical-soil folds"}
        return ids, {**info, "actual_folds": len(np.unique(ids))}
    split_cfg = {
        **cfg,
        "algorithm_version": ALGORITHM_VERSION,
        "method": cfg.get("method", "kfold"),
        "internal_cv_folds": _integer(cfg.get("internal_cv_folds", 10), "Internal CV folds"),
    }
    splits, info = inner_split_info(
        groups,
        labels,
        split_cfg,
        int(cfg.get("random_seed", 42)),
    )
    ids = np.zeros(len(groups), dtype=int)
    for number, (_, hold) in enumerate(splits, 1):
        ids[hold] = number
    return ids, info


def _exclusion(cfg):
    if not cfg.get("exclude_co2"):
        return None
    lo = float(cfg.get("co2_exclude_min", 2300.0))
    hi = float(cfg.get("co2_exclude_max", 2400.0))
    if not np.isfinite([lo, hi]).all() or lo >= hi:
        raise ValueError("CO2 exclusion endpoints must be finite and increasing.")
    return lo, hi


def _fingerprints(batches):
    hashes = [None] * sum(len(indices) for _, indices, _ in batches)
    for axis, indices, matrix in batches:
        grid_hash = hashlib.sha256(np.asarray(axis, dtype="<f8").tobytes())
        for idx, spectrum in zip(indices, matrix):
            digest = grid_hash.copy()
            digest.update(np.asarray(spectrum, dtype="<f8").tobytes())
            hashes[idx] = digest.hexdigest()
    return hashes


def _cache_settings(cfg, axis, y, roster, search):
    directory = cfg.get("_candidate_cache_dir")
    if directory is None:
        return None
    fold_fingerprint = cfg.get("_fold_fingerprint")
    if not isinstance(fold_fingerprint, str) or not fold_fingerprint:
        raise ValueError("Candidate checkpoints require the outer run/fold fingerprint.")
    # The caller identifies the outer split, including inputs withheld from this function.
    # Also bind the realized training order, groups, references, grid and effective options.
    data = [
        ALGORITHM_VERSION,
        RECIPE_VERSION,
        "rank-summary-requested-width-v4",
        fold_fingerprint,
        roster,
        search,
    ]
    digest = hashlib.sha256(
        json.dumps(
            data, ensure_ascii=False, separators=(",", ":"), default=str, allow_nan=False
        ).encode()
    )
    for values in (axis, y):
        digest.update(np.asarray(values, dtype="<f8").tobytes())
    return directory, digest.hexdigest()


def _bundle(predictor, method, regions, transform, lam, *, property_name, units):
    spans = region_slices(predictor.axis, regions)
    intervals = [(float(predictor.axis[s.start]), float(predictor.axis[s.stop - 1])) for s in spans]
    label = format_regions(regions)
    rec = recipe(method)
    window = predictor.window if rec.uses_window else None
    prep = {
        "algorithm": ALGORITHM_VERSION,
        "name": APP_NAMES[method],
        "method_code": method,
        "recipe_version": RECIPE_VERSION,
        "recipe_id": rec.identifier,
        "origin": "OPUS" if rec.native else "App extension",
        "sg_order": rec.order,
        "window": window,
        "polyorder": 2 if rec.uses_window else None,
        "edge_rule": rec.edges,
        "numeric_precision": rec.precision,
        "postprocessing": rec.post,
        "msc_reference_population": "all calibration spectra"
        if rec.post == "segment_msc"
        else None,
        "grid_rule": "full acquisition before aligned cut, full method grid after resampling",
        "segment_lengths": [s.stop - s.start for s in spans],
        "msc_reference": predictor.msc_reference,
        "derivative_edges": rec.edges if rec.order in (1, 2) else None,
    }
    bundle = {
        "algorithm_version": ALGORITHM_VERSION,
        "bundle_version": 5,
        "preprocessing_recipe_version": RECIPE_VERSION,
        "preprocessing_recipe_id": rec.identifier,
        "preprocessing_origin": prep["origin"],
        "quant2_predictor": predictor,
        "model": predictor,
        "pls_model": predictor,
        "preprocessing": prep,
        "preprocessing_state": prep,
        "selected_preprocessing": APP_NAMES[method],
        "selected_region": label,
        "regions_label": label,
        "selected_regions_cm1": intervals,
        "requested_regions_cm1": [(float(hi), float(lo)) for hi, lo, _, _ in regions],
        "selected_channel_intervals": [(s.start, s.stop - 1) for s in spans],
        "wavenumbers": predictor.axis.copy(),
        "selected_sg_window": window,
        "smoothing_applicable": rec.uses_window,
        "grid_step_cm1": float(np.abs(np.diff(predictor.axis)).mean()),
        "response_transform": transform,
        "response_transform_parameter": lam,
        "property_name": property_name,
        "units": units or "",
        "opus_axis_mode": OPUS_NATIVE,
        "fitted_rank": predictor.rank,
        "selected_rank": predictor.rank,
        "requested_rank": predictor.rank,
        "removed_sample_ids": [],
        "calibration_scope": "all retained calibration spectra",
    }
    if predictor.fit_rule:
        prep["pls_fit_rule"] = predictor.fit_rule
        bundle["pls_fit_rule"] = predictor.fit_rule
    return bundle


def _custom_regions(axis, request, excluded):
    regions = []
    for interval in request:
        if len(interval) != 2 or not np.isfinite(interval).all():
            raise ValueError("Provide two finite endpoints per custom interval.")
        lo, hi = sorted(map(float, interval))
        regions.append((hi, lo, 1, 1))
    regions.sort(reverse=True)
    spans = region_slices(axis, regions, outward=True)
    snapped = tuple((axis[s.start], axis[s.stop - 1], 1, 1) for s in spans)
    if excluded is not None and any(
        np.any((axis[s] >= excluded[0]) & (axis[s] <= excluded[1])) for s in spans
    ):
        raise ValueError("Custom intervals must respect the configured CO2 exclusion.")
    return snapped


def fit_general_a(X, y_original, groups, wavenumbers, cfg, group_labels):
    """Fit a fresh model using only the supplied calibration rows and grouped inner folds."""
    y = np.asarray(y_original, dtype=float)
    groups, labels = np.asarray(groups), np.asarray(group_labels)
    if (
        y.ndim != 1
        or groups.shape != y.shape
        or labels.shape != y.shape
        or len(X) != len(y)
        or not np.isfinite(y).all()
    ):
        raise ValueError(
            "Calibration spectra, finite references, sample IDs and labels must align."
        )
    validate_sample_ids(groups)
    if float(cfg.get("outlier_max_pct", 0)) != 0:
        raise ValueError("General A requires a frozen calibration roster and outlier_max_pct=0.")
    methods, windows, base_window, fixed_method = _methods_and_windows(cfg)
    maximum = _integer(cfg.get("max_rank", 15), "Maximum PLS rank", 50)
    transform = cfg.get("transform", "none").strip().lower() or "none"
    automatic = transform in ("boxcox", "yeojohnson")
    # For fixed transforms every candidate sees one method scale. Automatic lambdas
    # are fitted by validation_plan independently on each inner training fold.
    reference = y if automatic else apply_transform(y, transform)[0]
    names = tuple(cfg.get("_scan_names", (str(i + 1) for i in range(len(y)))))
    if len(names) != len(y):
        raise ValueError("The ordered scan name list does not match the calibration rows.")
    raw = cfg.get("_raw_spectra")
    if raw is None:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != len(wavenumbers):
            raise ValueError("The spectral matrix width must match its wavenumber axis.")
        raw = ((row, wavenumbers) for row in X)
    batches = acquisition_batches(raw)
    if sum(len(idx) for _, idx, _ in batches) != len(y):
        raise ValueError("The ordered acquisition list must match the calibration rows exactly.")
    explicit_axis = cfg.get("_method_axis")
    axis = (
        uniform_axis(explicit_axis)
        if explicit_axis is not None
        else common_calibration_axis([a for a, _, _ in batches])
    )
    requested_low = float(cfg.get("wn_min", axis[-1]))
    requested_high = float(cfg.get("wn_max", axis[0]))
    high, low = search_bounds(axis, requested_high, requested_low)
    excluded = _exclusion(cfg)
    fixed_regions = (
        None
        if cfg.get("fixed_regions_cm1") is None
        else _custom_regions(axis, cfg["fixed_regions_cm1"], excluded)
    )
    ids, split_info = _fold_ids(groups, labels, cfg)
    roles = np.zeros(len(y), dtype=int)
    property_name = cfg.get("property_name", "Response")
    plan = validation_plan(reference, roles, ids, False, transform=transform, sample_ids=groups)
    limit = cfg.get("inner_thread_limit", 2)
    fingerprints = _fingerprints(batches)
    candidate_cache = _cache_settings(
        cfg,
        axis,
        y,
        [names, groups.tolist(), pd.Series(labels).fillna("").tolist(), ids.tolist(), fingerprints],
        [
            property_name,
            cfg.get("model_role"),
            cfg.get("method"),
            methods,
            windows,
            base_window,
            maximum,
            transform,
            float(high),
            float(low),
            excluded,
            limit,
            cfg.get("saved_rank"),
            cfg.get("fixed_preprocessing"),
            cfg.get("fixed_regions_cm1"),
        ],
    )
    trials_frames, curve_frames = [], []
    windowed = any(recipe(code).uses_window for code in methods)
    search_windows = windows if windowed else (base_window,)
    scheduled, references = search_window_groups(methods, search_windows, base_window)
    count = 0
    progress = cfg.get("_candidate_progress")

    def report(i, name, score):
        progress(count + i, name, score)

    for requested, window, window_methods in scheduled:
        orders = {recipe(m).order for m in window_methods if recipe(m).uses_window}
        aligned, dx = prepare_bases(batches, axis, window, sorted(orders))
        roster = Roster(property_name, names, roles, ids, reference, axis, aligned, window, False)
        trials, curves = general_a(
            roster,
            high,
            low,
            window_methods,
            maximum,
            differentiated=dx,
            plan=plan,
            excluded=excluded,
            return_paths=True,
            thread_limit=limit,
            candidate_cache=candidate_cache,
            progress=report if progress else None,
        )
        mark_requested_windows(trials, requested, references, windowed)
        mark_requested_windows(curves, requested, references, windowed)
        trials["Trial"] += count
        curves["Trial"] += count
        count += len(trials)
        trials_frames.append(trials)
        curve_frames.append(curves)
        del roster, aligned, dx
    trials = pd.concat(trials_frames, ignore_index=True)
    curves = pd.concat(curve_frames, ignore_index=True)
    winner, comparison = None, []
    method_priority = {code: i for i, code in enumerate(methods)}
    for window in search_windows:
        available = (
            trials.loc[trials["Requested windows"].map(lambda values: window in values)]
            if windowed
            else trials
        )
        # The same window-free candidate participates in each comparison with one global trial ID.
        row = (
            available.assign(priority=available["Method code"].map(method_priority))
            .sort_values(["RMSECV", "priority", "Trial"], kind="stable")
            .iloc[0]
        )
        score = float(row.RMSECV)
        comparison.append(
            {
                "Smoothing points": window if windowed else None,
                "Requested smoothing points": window if windowed else None,
                "Effective smoothing points": effective_smoothing_window(
                    row["Method code"], window
                ),
                "Trial": int(row.Trial),
                "Recommended Rank": row.Rank,
                "RMSECV": score,
                "Smoothing applicable": bool(row["Smoothing applicable"]),
            }
        )
        if np.isfinite(score):
            key = (score, window != base_window, len(comparison))
            if winner is None or key < winner[0]:
                winner = (key, row, window)
    if winner is None:
        errors = list(dict.fromkeys(str(t.iloc[0]["Rank limit reason"]) for t in trials_frames))
        raise ValueError("No evaluable General A candidate. " + " ".join(errors))
    _, winning_row, requested_window = winner
    method = int(winning_row["Method code"])
    optimization_rank = int(winning_row.Rank)
    regions = winning_row.Regions
    comparison = pd.DataFrame(comparison)
    comparison["Selected"] = [w == requested_window for w in search_windows]
    trials["Selected"] = trials.Trial == winning_row.Trial
    eligible = trials.loc[np.isfinite(trials.RMSECV)]
    preferred = sorted(search_windows, key=lambda width: width != base_window)
    window_priority = {width: i for i, width in enumerate(preferred)}
    order = (
        eligible.assign(
            window_priority=eligible["Requested windows"].map(
                lambda values: min((window_priority[w] for w in values), default=0)
            ),
            method_priority=eligible["Method code"].map(method_priority),
        )
        .sort_values(["RMSECV", "window_priority", "method_priority", "Trial"], kind="stable")
        .index
    )
    trials["Overall Rank"] = pd.Series(pd.NA, index=trials.index, dtype="Int64")
    trials.loc[order, "Overall Rank"] = np.arange(1, len(order) + 1)
    curves["Region"] = curves["Regions (cm-1)"]
    curves["Native Preprocessing"] = curves.Preprocessing.where(curves["Recipe origin"] == "OPUS")
    curves["Preprocessing"] = curves["Method code"].map(APP_NAMES)
    curves["Phase"] = "General A"
    custom = fixed_regions is not None or fixed_method is not None
    if fixed_regions is not None:
        regions = fixed_regions
    if fixed_method is not None:
        method = fixed_method
    rec = recipe(method)
    selected_window = effective_smoothing_window(method, requested_window)
    roster_window = requested_window if selected_window is None else selected_window
    aligned, dx = prepare_bases(
        batches, axis, roster_window, (rec.order,) if rec.uses_window else ()
    )
    roster = Roster(
        property_name, names, roles, ids, reference, axis, aligned, roster_window, False
    )
    selected = curves.Trial == winning_row.Trial
    with threadpool_limits(limits=limit, user_api="blas"):
        final_path = validate_selection(roster, regions, method, maximum, dx, plan=plan)
    if final_path.recommended_rank is None:
        raise ValueError(final_path.limit_reason)
    if custom:
        manual = _fixed_curve(
            final_path,
            format_regions(regions),
            method,
            selected_window if rec.uses_window else None,
            "RMSECV",
        )
        manual["Requested smoothing points"] = requested_window if rec.uses_window else None
        manual["Requested windows"] = [((requested_window,) if rec.uses_window else ())] * len(
            manual
        )
        curves = pd.concat(
            [curves, manual.assign(Phase="Final fixed validation")], ignore_index=True
        )
        selected = curves.Phase == "Final fixed validation"
    selected_path = curves.loc[selected]
    recommended = int(selected_path.loc[selected_path.Recommended, "Rank"].iloc[0])
    saved = _integer(
        cfg.get("saved_rank") if cfg.get("saved_rank") is not None else recommended, "Saved rank"
    )
    selected_rank = selected & curves.Rank.eq(saved) & curves.Status.eq("Success")
    if not selected_rank.any():
        raise ValueError(
            f"Saved rank {saved} was not successfully validated for the final candidate."
        )
    curves["Selected"] = selected_rank
    best = curves.loc[selected_rank].iloc[0].to_dict()
    best.update(
        {
            "Rank": saved,
            "Recommended Rank": recommended,
            "Optimization Rank": optimization_rank,
            "RMSE": best["RMSECV"],
        }
    )
    final_y, lam = apply_transform(y, transform)
    predictor = fit_predictor(
        replace(roster, reference=final_y), regions, method, saved, dx, thread_limit=limit
    )
    bundle = _bundle(
        predictor,
        method,
        regions,
        transform,
        lam,
        property_name=property_name,
        units=cfg.get("units", ""),
    )
    if fixed_regions is not None:
        bundle["requested_regions_cm1"] = sorted(
            [(float(max(pair)), float(min(pair))) for pair in cfg["fixed_regions_cm1"]],
            reverse=True,
        )
    assignment = pd.DataFrame(
        {
            "Filename": names,
            "Sample Key": groups,
            "Group": labels,
            "Inner Fold": ids,
            "Role": "Calibration",
            "Reference": y,
            "Method Reference": final_y,
            "Fold lambda": pd.Series(ids).map(plan.lambdas),
            "Spectrum SHA256": fingerprints,
        }
    )
    bundle.update(
        requested_search_bounds_cm1=(requested_high, requested_low),
        search_bounds_cm1=(float(high), float(low)),
        optimization_rank=optimization_rank,
        recommended_rank=recommended,
        requested_max_rank=maximum,
        effective_max_rank=int(best["Effective Max Rank"]),
        rank_limit_reason=best["Rank limit reason"],
        selected_calibration_rmsecv=best["RMSECV"],
        selected_calibration_error=best["RMSECV"],
        selection_error_label="RMSECV",
        general_a_trials=trials,
        calibration_search_results=curves,
        window_comparison=comparison,
        preprocessing_order=[APP_NAMES[m] for m in methods],
        contains_app_extensions=any(not recipe(m).native for m in methods),
        sg_windows=list(dict.fromkeys(w for _, w in references if w is not None)),
        selected_requested_sg_window=requested_window if rec.uses_window else None,
        requested_sg_windows=list(cfg.get("sg_windows") or [cfg.get("sg_window", 17)]),
        sg_base_window=base_window,
        scoring_scale="original" if automatic else "method",
        scoring_unit="soil" if automatic else "spectrum",
        scored_count=len(plan.measured),
        fold_lambdas=plan.lambdas,
        inner_fold_assignments=assignment,
        inner_split_info=split_info,
        selected_validation_predictions=final_path.predictions,
        validation_method=cfg.get("method", "kfold"),
        inner_validation_method="sample_grouped_kfold",
        internal_cv_folds=len(np.unique(ids)),
        training_sample_ids=sorted(set(groups)),
        training_sample_count=len(set(groups)),
        training_spectrum_count=len(y),
        opus_axis_mode=cfg.get("opus_axis_mode", OPUS_NATIVE),
        grid_source="Specified method grid"
        if explicit_axis is not None
        else "Calibration acquisitions",
        model_role=cfg.get("model_role", "calibration"),
        spectral_source=(
            "Ordered original acquisitions"
            if cfg.get("_raw_spectra") is not None
            else "Supplied spectral matrix"
        ),
        region_search_n_windows=10,
        region_search_windows=[regions_for_mask(axis, high, low, 1 << i)[0][:2] for i in range(10)],
        exclude_co2=excluded is not None,
        co2_exclude_min=excluded[0] if excluded else None,
        co2_exclude_max=excluded[1] if excluded else None,
    )
    return bundle, best, [], curves


def _fixed_curve(result, region, method, window, error_label):
    return pd.DataFrame(
        {
            "Trial": None,
            "Mask": None,
            "Rank": np.arange(1, len(result.press) + 1),
            "Recommended Rank": result.recommended_rank,
            "Effective Max Rank": len(result.press),
            "Rank limit reason": result.limit_reason,
            "Region": region,
            "Regions (cm-1)": region,
            "Preprocessing": APP_NAMES[method],
            "Method code": method,
            "Recipe ID": recipe(method).identifier,
            "Recipe origin": "OPUS" if recipe(method).native else "App extension",
            "Smoothing applicable": recipe(method).uses_window,
            "Smoothing points": window,
            "Effective smoothing points": window,
            "PRESS": result.press,
            error_label: result.rmse,
            "R2_CV": result.r2_percent / 100,
            "Bias_CV": result.bias,
            "Scored Count": result.score_count,
            "Recommended": np.arange(1, len(result.press) + 1) == result.recommended_rank,
            "Status": ["Failed" if e else "Success" for e in result.rank_errors],
            "Error": result.rank_errors,
        }
    )


def fit_archived_bundle(
    model,
    *,
    rank=None,
    regions=None,
    method=None,
    differentiated=None,
    transform="none",
    property_name=None,
    units="",
    optimization_rank=None,
    sample_ids=None,
):
    """Refit a frozen Q2 recipe using its method-scale references and calibration roles."""
    if transform not in VALID_TRANSFORMS or transform in ("boxcox", "yeojohnson"):
        raise ValueError(
            "Archived method-scale references require a known fixed inverse transform."
        )
    method = model.preprocessing if method is None else preprocessing_code(method)
    regions = model.regions if regions is None else tuple(regions)
    saved = _integer(model.stored_rank if rank is None else rank, "Saved rank")
    result = validate_selection(model, regions, method, len(model.rmse), differentiated)
    if not 1 <= saved <= len(result.rmse) or not np.isfinite(result.rmse[saved - 1]):
        raise ValueError(f"Saved rank {saved} exceeds the final candidate's validated path.")
    predictor = fit_predictor(model, regions, method, saved, differentiated)
    bundle = _bundle(
        predictor,
        method,
        regions,
        transform,
        None,
        property_name=property_name or model.component,
        units=units,
    )
    archived_trials = pd.DataFrame()
    archived_top = None
    if companion_file(model.path, ".q2o").is_file():
        archived_trials = load_optimization(model)
        label = "RMSECV" if "RMSECV" in archived_trials else "RMSEP"
        archived_top = int(archived_trials.loc[archived_trials[label].idxmin(), "Rank"])
        if optimization_rank is None:
            optimization_rank = archived_top
    curves = _fixed_curve(
        result, bundle["selected_region"], method, bundle["selected_sg_window"], model.error_label
    )
    curves["Selected"] = curves.Rank == saved
    curves["Phase"] = "Archived fixed validation"
    names = tuple(model.filenames)
    if sample_ids is not None and len(sample_ids) != len(names):
        raise ValueError("Provide one physical soil ID per archived spectrum.")
    soils = np.asarray(sample_ids) if sample_ids is not None else None
    calibration = model.roles == 0
    roster = pd.DataFrame(
        {
            "Filename": names,
            "Sample Key": soils if soils is not None else None,
            "Inner Fold": model.groups,
            "Role": np.array(["Calibration", "Test", "Excluded"])[model.roles],
            "Method Reference": model.reference,
            "Spectrum SHA256": _fingerprints([(model.axis, np.arange(len(names)), model.spectra)]),
            "Fold lambda": np.nan,
        }
    )
    bundle.update(
        optimization_rank=optimization_rank,
        recommended_rank=result.recommended_rank,
        requested_max_rank=len(model.rmse),
        effective_max_rank=len(result.rmse),
        rank_limit_reason=result.limit_reason,
        archived_recommended_rank=model.recommended_rank,
        archived_optimization_rank=archived_top,
        archived_saved_rank=model.stored_rank,
        calibration_search_results=curves,
        general_a_trials=archived_trials,
        general_a_source=(
            "Archived .q2o optimization"
            if archived_top is not None
            else "Archived optimization unavailable"
        ),
        inner_fold_assignments=roster,
        selected_validation_predictions=result.predictions,
        fold_lambdas={},
        training_spectrum_count=int(calibration.sum()),
        training_sample_count=len(set(soils[calibration])) if soils is not None else None,
        training_sample_ids=sorted(set(soils[calibration])) if soils is not None else [],
        scoring_scale="method",
        scoring_unit="spectrum",
        scored_count=result.score_count,
        grid_source="Embedded method grid",
        spectral_source=(
            "Matched acquisition derivatives"
            if differentiated is not None
            else "Embedded method spectra"
        ),
        contains_app_extensions=False,
        sg_windows=[model.smoothing] if recipe(method).uses_window else [],
        requested_sg_windows=[],
        selected_requested_sg_window=None,
        validation_method="archived_fixed_test" if model.test_set else "archived_grouped_cv",
        selection_error_label=model.error_label,
        model_role="archived_fixed_method",
        selected_calibration_error=float(result.rmse[saved - 1]),
    )
    if not model.test_set:
        bundle["selected_calibration_rmsecv"] = float(result.rmse[saved - 1])
    return bundle


def predict_method_scale(bundle, rows):
    """Predict ordered (values, axis) pairs using only state saved in the model bundle."""
    predictor = bundle["quant2_predictor"]
    batches = acquisition_batches(rows)
    rec = predictor.spectral_recipe
    window = predictor.window if rec.uses_window else None
    predictions = np.empty(sum(len(idx) for _, idx, _ in batches))
    with threadpool_limits(limits=2, user_api="blas"):
        for source, indices, matrix in batches:
            aligned, dx = acquisition_matrix(
                matrix,
                source,
                predictor.axis,
                window,
                order=rec.order,
                recipe_version=predictor.recipe_version,
            )
            predictions[indices] = predictor.predict_prepared(aligned, dx)
    if not np.isfinite(predictions).all():
        raise ValueError("General A produced non-finite method-scale predictions.")
    return predictions
