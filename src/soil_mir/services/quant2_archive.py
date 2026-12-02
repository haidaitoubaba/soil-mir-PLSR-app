"""Read an OPUS method roster and independently validate or optimize it."""

from dataclasses import replace
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from soil_mir.general_a_settings import require_selectable, validate_common_windows
from soil_mir.io.quant2 import companion_file, load_optimization, load_quant2
from soil_mir.io.quant2_spectra import archived_acquisition_bases, archived_acquisition_derivative
from soil_mir.quant2 import general_a, region_slices, search_bounds
from soil_mir.quant2_recipes import effective_smoothing_window, recipe
from soil_mir.quant2_training import fit_archived_bundle, preprocessing_code


def search_defaults(method):
    """Use the original search's actual channels when its full-range trial is available."""
    if companion_file(method.path, ".q2o").is_file():
        native = load_optimization(method, include_regions=True)
        full = native.loc[native.Mask == 1023]
        if not full.empty:
            spans = region_slices(method.axis, full.iloc[0]["Regions"])
            if len(spans) == 1:
                return float(method.axis[spans[0].stop - 1]), float(method.axis[spans[0].start])
    low, high = max(float(method.axis[-1]), 600.0), min(float(method.axis[0]), 4000.0)
    if low >= high:
        low, high = float(method.axis[-1]), float(method.axis[0])
    high, low = search_bounds(method.axis, high, low)
    return low, high


def _record_sources(bundle, method, source_folder, verification):
    validation_file = companion_file(method.path, ".q2v")
    optimization_file = companion_file(method.path, ".q2o")
    source = "Embedded method absorbance"
    if source_folder:
        source = "Embedded method absorbance verified against original acquisitions"
        if bundle["smoothing_applicable"] and verification.get("Aligned acquisition rows", 0):
            source = (
                "Embedded absorbance with matched original-acquisition smoothing edges"
                if bundle["preprocessing"]["sg_order"] == 0
                else "Embedded absorbance with matched original-acquisition derivative edges"
            )
    bundle.update(
        archive_method_file=str(method.path.resolve()),
        archive_method_sha256=hashlib.sha256(method.path.read_bytes()).hexdigest(),
        archive_validation_file=str(validation_file.resolve()),
        archive_validation_sha256=hashlib.sha256(validation_file.read_bytes()).hexdigest(),
        archive_optimization_file=str(optimization_file.resolve())
        if optimization_file.is_file()
        else None,
        archive_optimization_sha256=hashlib.sha256(optimization_file.read_bytes()).hexdigest()
        if optimization_file.is_file()
        else None,
        grid_source="Embedded .q2 method grid",
        archive_spectral_mode="matched_original_acquisitions" if source_folder else "embedded",
        spectral_source=source,
        archive_acquisition_folder=str(Path(source_folder).resolve()) if source_folder else None,
        acquisition_verification=verification,
    )


def compare_archived_validation(method, bundle):
    """Compare the Q2V oracle with independently rebuilt fixed-recipe method-scale predictions."""
    if bundle.get("model_role") != "archived_fixed_method":
        raise ValueError("Native validation comparison requires the reconstructed fixed method.")
    filenames = np.asarray(method.filenames)[method.scored]
    role = "Test" if method.test_set else "Calibration"
    roster = bundle["inner_fold_assignments"]
    rebuilt_roster = roster.loc[roster.Role == role]
    if (
        str(method.path.resolve()) != bundle["archive_method_file"]
        or not np.array_equal(filenames, rebuilt_roster.Filename.to_numpy())
        or not np.array_equal(method.reference[method.scored], rebuilt_roster["Method Reference"])
        or not np.array_equal(method.groups[method.scored], rebuilt_roster["Inner Fold"])
        or hashlib.sha256(companion_file(method.path, ".q2v").read_bytes()).hexdigest()
        != bundle["archive_validation_sha256"]
    ):
        raise ValueError("The model bundle and archived validation roster must correspond.")
    native = np.stack([method.predictions(rank) for rank in range(1, len(method.rmse) + 1)])
    rebuilt = np.full(native.shape, np.nan)
    checked = np.asarray(bundle["selected_validation_predictions"], dtype=float)
    if checked.ndim != 2 or checked.shape[1] != native.shape[1] or len(checked) > len(native):
        raise ValueError("Rebuilt ranks or scored spectra do not match the native validation.")
    rebuilt[: len(checked)] = checked
    observed = np.asarray(method.reference[method.scored], dtype=float)
    press = np.sum((observed - rebuilt) ** 2, axis=1)
    rmse = np.sqrt(press / len(observed))
    total = np.sum((observed - observed.mean()) ** 2)
    r2 = 100 * (1 - press / total) if total > 0 else np.full(len(rmse), np.nan)
    ranks = np.arange(1, len(native) + 1)
    error = method.error_label
    sources = {
        "Component": method.component,
        "Native validation": Path(bundle["archive_validation_file"]).name,
        "Native validation SHA256": bundle["archive_validation_sha256"],
        "Spectral mode": bundle["archive_spectral_mode"],
        "Reconstruction source": bundle["spectral_source"],
    }
    by_rank = pd.DataFrame(
        {
            "Rank": ranks,
            "Scored spectra": len(observed),
            "Recomputed status": np.where(np.isfinite(rmse), "Evaluated", "Unavailable"),
            f"Native {error}": method.rmse,
            f"Recomputed {error}": rmse,
            f"{error} difference (recomputed - native)": rmse - method.rmse,
            "Native R² (%)": method.r2_percent,
            "Recomputed R² (%)": r2,
            "R² difference (percentage points)": r2 - method.r2_percent,
            "Archived recommendation": ranks == method.recommended_rank,
            "Recomputed recommendation": ranks == bundle["recommended_rank"],
            "Saved rank": ranks == method.stored_rank,
            **sources,
        }
    )
    by_scan = pd.DataFrame(
        {
            "Rank": np.repeat(ranks, len(observed)),
            "Archive row": np.tile(np.flatnonzero(method.scored) + 1, len(ranks)),
            "Filename": np.tile(filenames, len(ranks)),
            "Role": role,
            "Archive group": np.tile(method.groups[method.scored], len(ranks)),
            "Method-scale reference": np.tile(observed, len(ranks)),
            "Native prediction": native.ravel(),
            "Recomputed prediction": rebuilt.ravel(),
            "Prediction difference (recomputed - native)": (rebuilt - native).ravel(),
            **sources,
        }
    )
    return by_rank, by_scan


def rebuild_method(
    path,
    *,
    source_folder=None,
    transform="none",
    optimize=False,
    methods=(),
    bounds=None,
    max_rank=None,
    window=None,
    saved_rank=None,
):
    method = load_quant2(Path(path))
    method_codes = [preprocessing_code(m) for m in methods] if optimize else [method.preprocessing]
    require_selectable(method_codes)
    if optimize and any(recipe(code).uses_window for code in method_codes):
        width = method.smoothing if window is None else window
        validate_common_windows(method_codes, [width])
        method = replace(method, smoothing=int(width))
    differentiated = None
    verification = {}
    effective = {
        code: effective_smoothing_window(code, method.smoothing) if optimize else method.smoothing
        for code in method_codes
        if recipe(code).uses_window
    }
    if source_folder:
        filters = {(recipe(code).order, width) for code, width in effective.items()}
        if filters == {(1, method.smoothing)}:
            differentiated, verification = archived_acquisition_derivative(
                method, Path(source_folder)
            )
        else:
            differentiated, verification = archived_acquisition_bases(
                method, Path(source_folder), sorted(filters)
            )
    if not optimize:
        bundle = fit_archived_bundle(method, differentiated=differentiated, transform=transform)
        _record_sources(bundle, method, source_folder, verification)
        history = bundle["general_a_trials"]
        return bundle, history if not history.empty else None

    if not methods:
        raise ValueError("Select preprocessing candidates for General A.")
    lo, hi = search_defaults(method) if bounds is None else sorted(map(float, bounds))
    ends = search_bounds(method.axis, hi, lo)
    limit = int(max_rank if max_rank is not None else len(method.rmse))
    if not 1 <= limit <= 50:
        raise ValueError("Maximum rank must be between 1 and 50.")
    trials, curves = general_a(
        method,
        *ends,
        method_codes,
        limit,
        differentiated=differentiated,
        return_paths=True,
    )
    valid = trials.loc[np.isfinite(trials[method.error_label])]
    if valid.empty:
        raise ValueError("No candidate could be fitted for this roster.")
    best = valid.loc[valid[method.error_label].idxmin()]
    rank = int(best["Rank"])
    # A newly optimized snapshot has its own evaluated rank limit.
    selected_method = int(best["Method code"])
    roster = replace(
        method, rmse=np.empty(limit), smoothing=effective.get(selected_method, method.smoothing)
    )
    bundle = fit_archived_bundle(
        roster,
        method=selected_method,
        regions=best["Regions"],
        rank=rank if saved_rank is None else saved_rank,
        differentiated=differentiated,
        transform=transform,
        optimization_rank=rank,
    )
    bundle["general_a_trials"] = trials
    trials["Selected"] = trials.Trial == best.Trial
    curves["Selected"] = (curves.Trial == best.Trial) & (curves.Rank == bundle["selected_rank"])
    curves["Phase"] = "General A on archive roster"
    bundle["final_validation_curve"] = bundle["calibration_search_results"]
    bundle["final_validation_curve"]["Phase"] = "Final validation of independently selected recipe"
    bundle["calibration_search_results"] = curves
    bundle["calibration_scope"] = "General A optimization of the supplied archive roster"
    bundle["general_a_source"] = "Independent General A search on the supplied archive roster"
    bundle["model_role"] = "archive_general_a"
    bundle["preprocessing_order"] = [recipe(code).name for code in method_codes]
    bundle["requested_sg_windows"] = [method.smoothing] if effective else []
    bundle["sg_windows"] = list(dict.fromkeys(effective.values()))
    bundle["selected_requested_sg_window"] = (
        method.smoothing if selected_method in effective else None
    )
    bundle["contains_app_extensions"] = any(not recipe(code).native for code in method_codes)
    bundle["requested_search_bounds_cm1"] = (hi, lo)
    bundle["search_bounds_cm1"] = ends
    _record_sources(bundle, method, source_folder, verification)
    return bundle, trials
