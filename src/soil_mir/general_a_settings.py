"""Public training settings shared by Configuration, Run and Results."""

import numpy as np

from soil_mir.preprocessing import LEGACY_PREPROCESSING_NAMES


ALGORITHM_VERSION = "quant2-general-a-v1"
# Available in this OPUS 8.7 QUANT 2 Parameters dialog.
SMOOTHING_WINDOWS = (5, 9, 13, 17, 21, 25)
GENERAL_A_METHODS = (*LEGACY_PREPROCESSING_NAMES, "SNV", "Raw Spectra")


def validate_training_options(cfg):
    named = cfg.get("preprocessing_methods", LEGACY_PREPROCESSING_NAMES)
    unsupported = [name for name in named if name not in GENERAL_A_METHODS]
    if unsupported:
        raise ValueError("Select a supported General A replacement for: " + ", ".join(unsupported))
    if not named or len(set(named)) != len(named):
        raise ValueError("Select one or more distinct General A preprocessing methods.")
    windows = [cfg["sg_window"], *(cfg.get("sg_windows") or [])]
    if any(
        isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 3 or v % 2 != 1
        for v in windows
    ):
        raise ValueError("Smoothing windows must be odd numbers of at least three channels.")
    unsupported_windows = [str(v) for v in dict.fromkeys(windows) if v not in SMOOTHING_WINDOWS]
    if unsupported_windows:
        allowed = ", ".join(map(str, SMOOTHING_WINDOWS))
        raise ValueError(
            f"Replace smoothing window {', '.join(unsupported_windows)} in Configuration. "
            f"QUANT 2 offers {allowed} points."
        )
    if cfg.get("sg_polyorder", 2) != 2:
        raise ValueError("General A uses a quadratic Savitzky–Golay derivative.")
    if not 1 <= cfg["max_rank"] <= 50:
        raise ValueError("Maximum rank must be between 1 and 50.")


def split_design_config(cfg, axis):
    """The original KS representation uses the retained-grid segment lengths."""
    axis = np.asarray(axis)
    gaps = np.abs(np.diff(axis))
    boundaries = np.flatnonzero(gaps > 1.5 * np.median(gaps)) + 1
    return dict(cfg, _segment_lengths=np.diff(np.r_[0, boundaries, len(axis)]).tolist())
