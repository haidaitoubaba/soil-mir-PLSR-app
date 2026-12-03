"""Single-response QUANT2 validation and General A on an explicit spectral roster."""
from __future__ import annotations

from contextlib import closing, contextmanager
from collections.abc import Mapping
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from threadpoolctl import threadpool_limits

from soil_mir.quant2_recipes import (
    NATIVE_STAGE_PRECISION_VERSION, RECIPES, RECIPE_VERSION, effective_smoothing_window,
    recipe, search_window_groups,
)
from soil_mir.quant2_cv import (
    Validation, rank_from_press, validate_matrix, validate_with_plan, validation_plan,
)
from soil_mir.quant2_pls import sequential_float32_mean, validation_fit_rule

__all__ = ["SUPPORTED", "Validation", "derivative", "format_regions", "general_a", "preprocess",
           "rank_from_press", "region_slices", "regions_for_mask", "rpd_from_differences",
           "search_bounds",
           "validate_matrix", "validate_method", "validate_selection"]


SUPPORTED = tuple(sorted(RECIPES))


def derivative(spectra, axis, window, order=1, *, recipe_version=RECIPE_VERSION):
    """Quadratic full-grid SG. Order zero interpolates the ends on the absorbance scale."""
    if order not in (0, 1, 2):
        raise ValueError("The SG order must be 0, 1 or 2.")
    if window < 3 or window % 2 != 1 or window > len(axis):
        raise ValueError("Choose an odd smoothing window that fits the spectrum.")
    delta = (axis[-1] - axis[0]) / (len(axis) - 1)
    if delta >= 0 or not np.allclose(np.diff(axis), delta, rtol=1e-6, atol=1e-9):
        raise ValueError("QUANT2 needs an evenly spaced, descending wavenumber grid.")
    spectra = np.asarray(spectra, dtype=float)
    if order == 0:
        return savgol_filter(spectra, window, 2, axis=1, mode="interp")
    half = window // 2
    if order == 2 and recipe_version >= NATIVE_STAGE_PRECISION_VERSION:
        # Native QUANT2 stores its quadratic filter on the dimensionless point grid.
        squared = np.arange(-half, half + 1, dtype=float) ** 2
        s2, s4 = squared.sum(), squared @ squared
        weights = 2 * (window * squared - s2) / (window * s4 - s2 * s2)
        weights = weights.astype(np.float32).astype(float)
        data = np.empty(spectra.shape, dtype=np.float32)
        for i, row in enumerate(spectra):
            data[i, half:-half] = np.correlate(row, weights, mode="valid") / (delta * delta)
    else:
        data = savgol_filter(spectra, window, 2, deriv=order, axis=1, delta=delta, mode="nearest")
    data[:, :half] = data[:, half:half + 1]
    data[:, -half:] = data[:, -half - 1:-half]
    return data


def region_slices(axis, regions, *, outward=False):
    """Resolve inclusive user intervals or already-selected archive channel coordinates."""
    segments = []
    for high, low, stride, flag in regions:
        if not np.isfinite([low, high]).all() or low >= high or stride != 1 or flag != 1:
            raise ValueError("Select ordered regions within the available axis, at spacing 1.")
        if outward:
            if low < axis[-1] or high > axis[0]:
                raise ValueError("A requested region is outside the available axis.")
            start = int(np.searchsorted(-axis, -high, side="right")) - 1
            stop = int(np.searchsorted(-axis, -low, side="left")) + 1
        else:
            # A native selected channel can be serialized as a float32 promoted to double.
            # This includes a quantized endpoint marginally outside the float64 method axis.
            if ((low < axis[-1] and low != float(np.float32(axis[-1])))
                    or (high > axis[0] and high != float(np.float32(axis[0])))):
                raise ValueError("An archived region is outside the available axis.")
            start = int(np.argmin(np.abs(axis - high)))
            stop = int(np.argmin(np.abs(axis - low))) + 1
        if stop - start < 2 or (segments and start < segments[-1].stop):
            raise ValueError("Regions must be disjoint and contain at least two channels.")
        segments.append(slice(start, stop))
    if not segments:
        raise ValueError("Select at least one region.")
    return segments


def search_bounds(axis, high, low):
    """Enclose the requested continuous range on the measured grid inside its coverage."""
    if (not np.isfinite([high, low]).all() or high <= low
            or high <= axis[-1] or low >= axis[0]):
        raise ValueError("The search wavenumber range must overlap the calibration grid.")
    high, low = min(high, axis[0]), max(low, axis[-1])
    part = region_slices(axis, [(high, low, 1, 1)], outward=True)[0]
    return float(axis[part.start]), float(axis[part.stop - 1])


def preprocess(base, axis, regions, method, calibration, msc_reference=None,
               *, recipe_version=RECIPE_VERSION):
    """The derivative, when selected, is already on the complete input grid."""
    rec = recipe(method)
    rule = rec.post
    segments = region_slices(axis, regions)
    bands = [np.asarray(base[:, s], dtype=float) for s in segments]
    reference = None
    if rule == "segment_msc":
        native_precision = (rec.native_msc_precision
                            and recipe_version >= NATIVE_STAGE_PRECISION_VERSION)
        if msc_reference is not None:
            reference = np.asarray(msc_reference, dtype=float)
        elif method == 5 and native_precision:
            reference = np.concatenate([sequential_float32_mean(b[calibration]) for b in bands])
        elif native_precision:
            reference = np.concatenate([
                np.asarray(b[calibration], dtype=np.float32, order="C").mean(axis=0)
                for b in bands
            ]).astype(float)
        else:
            reference = np.concatenate([b[calibration].mean(axis=0) for b in bands])
        offset = 0
        for j, band in enumerate(bands):
            ref = reference[offset:offset + band.shape[1]]
            offset += band.shape[1]
            centered_ref = ref - ref.mean()
            centered = band - band.mean(axis=1, keepdims=True)
            norm = centered_ref @ centered_ref
            if norm <= 0:
                raise ValueError("MSC reference has no spectral variation in a region.")
            slopes = centered @ centered_ref / norm
            if np.any(np.abs(slopes) < 1e-14):
                raise ValueError("MSC has a zero slope in a selected region.")
            corrected = centered / slopes[:, None] + ref.mean()
            bands[j] = corrected.astype(np.float32).astype(float) if native_precision else corrected
    elif rule == "segment_sls":
        for j, (band, segment) in enumerate(zip(bands, segments)):
            coord = axis[segment] - axis[segment].mean()
            centered = band - band.mean(axis=1, keepdims=True)
            bands[j] = centered - np.outer((centered @ coord) / (coord @ coord), coord)
    matrix = np.concatenate(bands, axis=1)
    if rule == "concatenated_l2":
        matrix -= matrix.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(matrix, axis=1)
        if np.any(norms == 0):
            raise ValueError("Vector normalization requires varying absorbance.")
        matrix /= norms[:, None]
    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite preprocessed spectrum.")
    return matrix, reference


def rpd_from_differences(reference, differences):
    """SD / bias-corrected SEP; the two sample-size denominators cancel."""
    deviations = np.asarray(differences, dtype=float).std(axis=-1)
    return np.divide(np.asarray(reference, dtype=float).std(), deviations,
                     out=np.full_like(deviations, np.nan), where=deviations > 0)


def _base(model, method, differentiated):
    order = recipe(method).order
    if order is None:
        return model.spectra
    if isinstance(differentiated, Mapping):
        if (order, model.smoothing) in differentiated:
            return differentiated[order, model.smoothing]
        if order in differentiated:
            return differentiated[order]
        raise ValueError(f"Missing prepared SG order {order} on the full acquisition grid.")
    if differentiated is not None:
        if order != 1:
            raise ValueError(f"Supply an order-keyed mapping for prepared SG order {order}.")
        return differentiated
    return derivative(model.spectra, model.axis, model.smoothing, order)


def validate_selection(model, regions, method, max_rank, differentiated=None, *, plan=None):
    if plan is None:
        plan = validation_plan(model.reference, model.roles, model.groups, model.test_set)
        with threadpool_limits(limits=2, user_api="blas"):
            return validate_selection(model, regions, method, max_rank, differentiated, plan=plan)
    base = _base(model, method, differentiated)
    active = plan.active
    if active.all():
        active_base, calibration = base, model.roles == 0
    else:
        active_base, calibration = base[active], model.roles[active] == 0
    x, _ = preprocess(active_base, model.axis, regions, method, calibration)
    fit_rule = validation_fit_rule(method, model.test_set)
    return validate_with_plan(x, plan, max_rank, active_only=True, fit_rule=fit_rule)


def validate_method(model, differentiated=None):
    return validate_selection(model, model.regions, model.preprocessing, len(model.rmse),
                              differentiated)


def regions_for_mask(axis, high, low, mask):
    """Snap each continuous interval outwards on the native data grid."""
    if not 0 < mask < 1024:
        raise ValueError("General A requires a nonempty ten-region mask.")
    high, low = search_bounds(axis, high, low)
    full = region_slices(axis, [(high, low, 1, 1)])[0]
    start, width = full.start, full.stop - 1 - full.start
    if width < 10:
        raise ValueError("General A requires at least eleven channels.")
    selected = np.array([bool(mask & (1 << i)) for i in range(10)])
    starts = np.flatnonzero(selected & ~np.r_[False, selected[:-1]])
    ends = np.flatnonzero(selected & ~np.r_[selected[1:], False]) + 1
    return tuple((axis[start + (k * width) // 10], axis[start + (j * width + 9) // 10], 1, 1)
                 for k, j in zip(starts, ends))


def format_regions(regions):
    return " | ".join(f"{hi:.3f} - {lo:.3f}" for hi, lo, _, _ in regions)


def _retained_regions(axis, high, low, mask, excluded):
    regions = regions_for_mask(axis, high, low, mask)
    if excluded is None:
        return regions
    excluded_low, excluded_high = excluded
    output = []
    for s in region_slices(axis, regions):
        channels = np.arange(s.start, s.stop)
        kept = channels[(axis[channels] < excluded_low) | (axis[channels] > excluded_high)]
        for band in np.split(kept, np.flatnonzero(np.diff(kept) > 1) + 1):
            if len(band) > 1:
                output.append((axis[band[0]], axis[band[-1]], 1, 1))
            elif len(band):
                raise ValueError("Exclusion leaves an isolated channel in a retained region.")
    if not output:
        raise ValueError("Exclusion removes all channels in this candidate.")
    return tuple(output)


@contextmanager
def _candidate_database(cache):
    """Each completed rank summary is committed independently of the surrounding search."""
    if cache is None:
        yield None
        return
    directory, signature = cache
    if not isinstance(signature, str) or not signature:
        raise ValueError("A candidate checkpoint requires a nonempty scientific fingerprint.")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(directory / "general_a_candidates.sqlite3", timeout=30)) as db:
        with db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS rank_paths_v1 (
                    signature TEXT, window INTEGER, method INTEGER, mask INTEGER,
                    summary TEXT NOT NULL, checksum BLOB NOT NULL,
                    PRIMARY KEY (signature, window, method, mask)
                ) WITHOUT ROWID
            """)
        yield db


def _read_checkpoint(db, key):
    if db is None:
        return None
    row = db.execute(
        "SELECT summary, checksum FROM rank_paths_v1 "
        "WHERE signature=? AND window=? AND method=? AND mask=?", key
    ).fetchone()
    if row is None or hashlib.sha256(row[0].encode()).digest() != row[1]:
        return None
    return json.loads(row[0])


def _write_checkpoint(db, key, summary):
    if db is not None:
        payload = json.dumps(summary, allow_nan=False, separators=(",", ":"))
        with db:
            db.execute("INSERT OR REPLACE INTO rank_paths_v1 VALUES (?, ?, ?, ?, ?, ?)",
                       (*key, payload, hashlib.sha256(payload.encode()).digest()))


def _rank_summary(validation):
    path = []
    for rmse, press, r2, bias, error in zip(
        validation.rmse, validation.press, validation.r2_percent, validation.bias,
        validation.rank_errors,
    ):
        path.append({
            "rmse": float(rmse) if np.isfinite(rmse) else None,
            "press": float(press) if np.isfinite(press) else None,
            "r2": float(r2) / 100 if np.isfinite(r2) else None,
            "bias": float(bias) if np.isfinite(bias) else None,
            "error": error,
        })
    return {"rank": validation.recommended_rank, "path": path, "reason": validation.limit_reason}


def general_a(model, high, low, methods, max_rank, progress=None, differentiated=None,
              *, plan=None, excluded=None, return_paths=False, thread_limit=2,
              candidate_cache=None):
    """Apply the global requested width to each recipe, retaining actual native trial order."""
    methods = tuple(methods)
    if not methods or len(set(methods)) != len(methods) or not set(methods) <= set(SUPPORTED):
        raise ValueError("Choose unique supported preprocessing methods.")
    requested = model.smoothing
    groups, references = search_window_groups(methods, (requested,), requested)
    windowed = any(recipe(code).uses_window for code in methods)
    tables, curves, count = [], [], 0
    if plan is None:
        plan = validation_plan(model.reference, model.roles, model.groups, model.test_set)

    def report(i, name, score):
        progress(count + i, name, score)

    for _, effective, codes in groups:
        roster = model if effective == requested else replace(model, smoothing=effective)
        filtered = differentiated
        if isinstance(differentiated, Mapping):
            filtered = {}
            for order in {recipe(code).order for code in codes if recipe(code).uses_window}:
                coordinate = (order, effective)
                if coordinate in differentiated:
                    filtered[order] = differentiated[coordinate]
                elif effective == requested and order in differentiated:
                    filtered[order] = differentiated[order]
                else:
                    raise ValueError(f"Provide prepared SG order and effective width {coordinate}.")
        result = _general_a_effective(
            roster, high, low, codes, max_rank, report if progress else None, filtered,
            plan=plan, excluded=excluded, return_paths=return_paths,
            thread_limit=thread_limit, candidate_cache=candidate_cache,
        )
        table, path = result if return_paths else (result, None)
        mark_requested_windows(table, requested, references, windowed)
        table["Trial"] += count
        tables.append(table)
        if path is not None:
            mark_requested_windows(path, requested, references, windowed)
            path["Trial"] += count
            curves.append(path)
        count += len(table)
    trials = pd.concat(tables, ignore_index=True) if len(tables) > 1 else tables[0]
    if return_paths:
        return trials, pd.concat(curves, ignore_index=True) if len(curves) > 1 else curves[0]
    return trials


def mark_requested_windows(frame, requested, references, windowed):
    frame["Requested smoothing points"] = requested if windowed else None
    frame["Effective smoothing points"] = frame["Smoothing points"]
    frame["Requested windows"] = [
        tuple(references[code, effective_smoothing_window(code, requested)]) if windowed else ()
        for code in frame["Method code"]
    ]


def _general_a_effective(model, high, low, methods, max_rank, progress, differentiated,
                         *, plan, excluded, return_paths, thread_limit, candidate_cache):
    """Search masks in OPUS order. Optionally return the complete rank-by-trial table."""
    methods = tuple(methods)
    filtered = {}
    for code in methods:
        order = recipe(code).order
        if order is not None and order not in filtered:
            filtered[order] = _base(model, code, differentiated)
    # Invalid search bounds apply to the whole run, not to an individual trial.
    regions_for_mask(model.axis, high, low, 1023)
    records, curves = [], []

    def trial(method, mask, parent):
        regions = ()
        spans = ()
        points = 0
        geometry_error = ""
        try:
            regions = _retained_regions(model.axis, high, low, mask, excluded)
            spans = tuple((s.start, s.stop - 1) for s in region_slices(model.axis, regions))
            points = sum(stop - start + 1 for start, stop in spans)
        except ValueError as exc:
            geometry_error = str(exc)
        rec = recipe(method)
        window = int(model.smoothing) if rec.uses_window else 0
        signature = f"recipes-{RECIPE_VERSION}:{candidate_cache[1]}" if candidate_cache else ""
        fit_rule = validation_fit_rule(method, model.test_set)
        if fit_rule and candidate_cache:
            signature = f"{signature}:{fit_rule}"
        key = (signature, window, int(method), int(mask))
        summary = _read_checkpoint(database, key)
        if summary is None:
            summary = {"rank": None, "path": [], "reason": geometry_error}
            if not geometry_error:
                try:
                    validation = validate_selection(model, regions, method, max_rank,
                                                    filtered, plan=plan)
                    summary = _rank_summary(validation)
                except ValueError as exc:
                    summary["reason"] = str(exc)
            _write_checkpoint(database, key, summary)
        rank, path, reason = summary["rank"], summary["path"], summary["reason"]
        score = path[rank - 1]["rmse"] if rank is not None else np.inf
        row = {"Trial": len(records) + 1, "Mask": mask, "Preprocessing": rec.label,
               "Recipe ID": rec.identifier,
               "Recipe origin": "OPUS" if rec.native else "App extension",
               "Smoothing applicable": rec.uses_window,
               "Smoothing points": window if rec.uses_window else None, "Points": points,
               "Regions (cm-1)": format_regions(regions), "Rank": rank, model.error_label: score,
               "Method code": method, "Parent Mask": parent, "Accepted": False,
               "Channel Intervals": spans, "Regions": regions, "Windows Retained": mask.bit_count(),
               "Scored Count": len(plan.measured), "Requested Max Rank": max_rank,
               "Scoring scale": "original" if plan.lambdas else "method",
               "Scoring unit": "soil" if plan.lambdas else "spectrum",
               "Effective Max Rank": len(path), "Rank limit reason": reason,
               "Status": "Success" if rank is not None else "Failed"}
        records.append(row)
        if return_paths:
            for index, result in enumerate(path or [{"error": reason}]):
                valid = not result["error"]
                curves.append({
                    "Trial": row["Trial"], "Rank": index + 1 if path else None,
                    model.error_label: result["rmse"] if valid else np.nan,
                    "PRESS": result["press"] if valid else np.nan,
                    "R2_CV": result["r2"] if valid and result["r2"] is not None else np.nan,
                    "Bias_CV": result["bias"] if valid else np.nan,
                    "Recommended": index + 1 == rank,
                    "Status": "Success" if valid else "Failed",
                    "Error": result["error"],
                })
        if progress:
            progress(len(records), rec.label, score)
        return score, row

    with _candidate_database(candidate_cache) as database, threadpool_limits(
        limits=thread_limit, user_api="blas"
    ):
        for method in methods:
            best_error, current = trial(method, 1023, None)
            current["Accepted"] = np.isfinite(best_error)
            while current["Mask"].bit_count() > 1:
                parent = current["Mask"]
                choices = [trial(method, parent ^ (1 << bit), parent) for bit in range(10)
                           if parent & (1 << bit)]
                error, winner = min(choices, key=lambda pair: pair[0])
                if error >= best_error:
                    break
                current, best_error = winner, error
                current["Accepted"] = True
    trials = pd.DataFrame(records)
    if return_paths:
        rank_frame = pd.DataFrame(curves).merge(
            trials.drop(columns=[model.error_label, "Status"]).rename(
                columns={"Rank": "Recommended Rank"}), on="Trial", sort=False
        )
        return trials, rank_frame
    return trials
