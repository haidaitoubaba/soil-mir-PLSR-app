"""Public training settings shared by Configuration, Run and Results."""

import numpy as np

from soil_mir.preprocessing import LEGACY_PREPROCESSING_NAMES
from soil_mir.quant2_recipes import (
    RECIPES,
    effective_smoothing_window as effective_smoothing_window,
    recipe,
)


ALGORITHM_VERSION = "quant2-general-a-v2"
PREVIOUS_ALGORITHM_VERSION = "quant2-general-a-v1"


def is_general_a_version(value):
    return value in (PREVIOUS_ALGORITHM_VERSION, ALGORITHM_VERSION)


# Available in this OPUS 8.7 QUANT 2 Parameters dialog.
SMOOTHING_WINDOWS = (5, 9, 13, 17, 21, 25)
VERIFIED_NATIVE = "Verified native"
EXISTING_NATIVE = "Existing native method"
VERIFIED_EXTENSION = "Verified App extension"
NATIVE_PENDING = "Native verification pending"
NATIVE_FAILED = "Native verification failed"
NATIVE_WITH_CV_DIFFERENCES = "Available with grouped CV differences"
AVAILABILITY_PENDING = "Native availability pending"
EXTENSION_PENDING = "App extension verification pending"
METHOD_STATUS = {
    **dict.fromkeys((7, 9, 10, 11), VERIFIED_NATIVE),
    0: EXISTING_NATIVE,
    3: EXISTING_NATIVE,
    5: VERIFIED_NATIVE,
    8: NATIVE_WITH_CV_DIFFERENCES,
    100: VERIFIED_EXTENSION,
    101: VERIFIED_EXTENSION,
    102: VERIFIED_EXTENSION,
}
_SELECTABLE = (EXISTING_NATIVE, VERIFIED_NATIVE, VERIFIED_EXTENSION, NATIVE_WITH_CV_DIFFERENCES)
_NSSH_DEFAULTS = (
    "NSSH v2.1 matched pH and TC study, five outer folds per property, 17 points, ranks 1–15."
)
METHOD_EVIDENCE = {
    7: _NSSH_DEFAULTS,
    9: _NSSH_DEFAULTS,
    10: _NSSH_DEFAULTS,
    11: _NSSH_DEFAULTS + " In a separate 72-spectrum synthetic control, the first "
    "per-spectrum tolerance exceedance occurred at rank 9.",
    3: "Historical pH 10-fold optimization, 35 of 35 standalone SNV candidate ranks matched.",
    0: "Native file code 0. NSSH v2.1 App training and prediction workflow checks.",
    5: "Ordered calibration centers and bidiagonal response coefficients match OPUS "
    "predictions on the six-fold stress control and the NSSH pH and TC validation archives.",
    8: "The fixed-test PLS path reproduces the OPUS 8.7.10 component weights at 17 and 25 "
    "points on the stress control. In grouped CV, the first per-spectrum tolerance "
    "exceedance was at rank 11 on this control.",
    100: "App extension. Independent local-polynomial channels, rank PRESS, search paths "
    "and blind spectra checked on synthetic data.",
    101: "App extension. Independently verified the saved-precision second derivative followed "
    "by centering and L2 normalization across the selected bands, all candidate rank paths, "
    "blind predictions and fresh-process reloads on synthetic spectra.",
    102: "App extension. Independently verified the saved-precision second derivative followed "
    "by separate MSC regression in each band, all candidate rank paths, blind predictions "
    "and fresh-process reloads on synthetic spectra.",
}


def method_support_table():
    return [
        {
            "Method": r.name,
            "Status": METHOD_STATUS[r.code],
            "Selectable": METHOD_STATUS[r.code] in _SELECTABLE,
            "Uses window": r.uses_window,
            "Recipe ID": r.identifier,
            "Evidence": METHOD_EVIDENCE[r.code],
        }
        for r in RECIPES.values()
    ]


GENERAL_A_METHODS = tuple(row["Method"] for row in method_support_table() if row["Selectable"])


def uses_window(method):
    return recipe(method).uses_window


def effective_window_groups(methods, requested):
    groups = {}
    for name in methods:
        points = effective_smoothing_window(name, requested)
        if points is not None:
            groups.setdefault(points, []).append(name)
    return groups


def window_spans(settings, spacing):
    methods = settings.get("preprocessing_methods", LEGACY_PREPROCESSING_NAMES)
    requests = {}
    for requested in settings["sg_windows"]:
        for actual in effective_window_groups(methods, requested):
            requests.setdefault(actual, []).append(requested)
    spans = []
    for actual, values in requests.items():
        label = f"{actual} pt"
        if values != [actual]:
            label += " (requested " + ", ".join(map(str, values)) + ")"
        spans.append(f"{label} · {(actual - 1) * spacing:.3f}")
    return ", ".join(spans) or "Not applicable"


def available_smoothing_windows(methods):
    """Return the common selectable SG widths, or an empty tuple for window-free recipes."""
    orders = {recipe(method).order for method in methods}
    if orders <= {None}:
        return ()
    return SMOOTHING_WINDOWS


def validate_common_windows(methods, windows):
    allowed = available_smoothing_windows(methods)
    if not allowed:
        return
    invalid = [str(w) for w in dict.fromkeys(windows) if w not in allowed]
    if invalid:
        choices = ", ".join(map(str, allowed))
        raise ValueError(
            f"Replace smoothing window {', '.join(invalid)} in Configuration. "
            f"The selected recipes share these window widths: {choices} points."
        )


def method_option_label(name):
    """Format current candidates and retained unavailable names from older profiles."""
    try:
        rec = recipe(name)
    except ValueError:
        return f"{name} (unavailable, choose a replacement)"
    status = METHOD_STATUS[rec.code]
    if status == VERIFIED_EXTENSION:
        return f"{rec.name} (App extension)"
    if status == NATIVE_WITH_CV_DIFFERENCES:
        return f"{rec.name} (high-rank grouped CV differences)"
    if status not in _SELECTABLE:
        return f"{rec.name} ({status}, unavailable)"
    return rec.name


def require_selectable(methods):
    unavailable = []
    for method in methods:
        try:
            rec = recipe(method)
            if METHOD_STATUS[rec.code] not in _SELECTABLE:
                unavailable.append(f"{rec.name} ({METHOD_STATUS[rec.code]})")
        except ValueError:
            unavailable.append(str(method))
    if unavailable:
        raise ValueError("Unsupported General A preprocessing options: " + ", ".join(unavailable))


def validate_training_options(cfg):
    named = cfg.get("preprocessing_methods", LEGACY_PREPROCESSING_NAMES)
    require_selectable(named)
    if cfg.get("fixed_preprocessing") is not None:
        require_selectable([cfg["fixed_preprocessing"]])
    if not named or len(set(named)) != len(named):
        raise ValueError("Select one or more distinct General A preprocessing methods.")
    if not 1 <= cfg["max_rank"] <= 50:
        raise ValueError("Maximum rank must be between 1 and 50.")
    methods = [*named]
    if cfg.get("fixed_preprocessing") is not None:
        methods.append(cfg["fixed_preprocessing"])
    if not any(uses_window(m) for m in methods):
        return
    windows = [cfg["sg_window"], *(cfg.get("sg_windows") or [])]
    if any(
        isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 3 or v % 2 != 1
        for v in windows
    ):
        raise ValueError("Smoothing windows must be odd numbers of at least three channels.")
    validate_common_windows(methods, windows)
    if cfg.get("sg_polyorder", 2) != 2:
        raise ValueError("General A uses quadratic Savitzky–Golay filtering.")


def split_design_config(cfg, axis):
    """The original KS representation uses the retained-grid segment lengths."""
    axis = np.asarray(axis)
    gaps = np.abs(np.diff(axis))
    boundaries = np.flatnonzero(gaps > 1.5 * np.median(gaps)) + 1
    return dict(cfg, _segment_lengths=np.diff(np.r_[0, boundaries, len(axis)]).tolist())
