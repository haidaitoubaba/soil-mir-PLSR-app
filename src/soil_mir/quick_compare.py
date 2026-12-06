"""USDA Quick Compare on measured absorbance, independent of diagnostic QC grids."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from struct import error as StructError
from typing import TYPE_CHECKING, Iterable, Mapping

import numpy as np

from soil_mir.io.opus import validate_wavenumbers
from soil_mir.io.perkinelmer import PE_SP_SUFFIX
from soil_mir.io.spectra import csv_scan_counts, source_path

if TYPE_CHECKING:
    from soil_mir.qc import Scan


ALGORITHM_VERSION = "opus_quick_compare_v1"
REPLICATE_1 = "Replicate 1"
SAMPLE_AVERAGE = "Sample average"

# Match the application's raw scan representation: absorbance values, then wavenumbers.
Spectrum = tuple[np.ndarray, np.ndarray]
Weight = tuple[float, str]


@dataclass
class QuickGroup:
    members: tuple[str, ...]
    reference: str = ""
    weights: dict[str, Weight] = field(default_factory=dict)
    scores: dict[str, float | None] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    reason: str = ""
    points: int = 0
    lower: float | None = None
    upper: float | None = None
    reference_spectrum: Spectrum | None = None


def _checked_spectrum(spectrum: Spectrum) -> Spectrum:
    values, axis = spectrum
    axis = validate_wavenumbers(axis)
    values = np.asarray(values, dtype=float)
    if values.shape != axis.shape or not np.isfinite(values).all():
        raise ValueError("Absorbance must be finite and match the native wavenumber axis.")
    if np.all(values == values[0]):
        raise ValueError("The full spectrum is constant.")
    return values, axis


def kept_points(axis: np.ndarray) -> np.ndarray:
    """Mask the three measured intervals, then extend each by a native point on both sides."""
    axis = validate_wavenumbers(axis)
    intervals = (
        ("[600, 660)", (axis >= 600.) & (axis < 660.)),
        ("(680, 2275)", (axis > 680.) & (axis < 2275.)),
        ("(2400, 4000]", (axis > 2400.) & (axis <= 4000.)),
    )
    missing = [name for name, mask in intervals if not mask.any()]
    if missing:
        raise ValueError("Reference lacks measured points in " + ", ".join(missing) + " cm^-1.")
    keep = np.logical_or.reduce([mask for _, mask in intervals])
    extended = keep.copy()
    extended[:-1] |= keep[1:]
    extended[1:] |= keep[:-1]
    return extended


def _endpoint_tolerance(low: float, high: float) -> float:
    return 8 * np.finfo(float).eps * max(1., abs(low), abs(high))


def _on_grid(spectrum: Spectrum, target: np.ndarray) -> np.ndarray:
    values, axis = spectrum
    if axis[0] > axis[-1]:
        axis, values = axis[::-1], values[::-1]
    low, high = float(axis[0]), float(axis[-1])
    tol = _endpoint_tolerance(low, high)
    outside = [target[target < low - tol], target[target > high + tol]]
    gaps = [f"[{points.min():.10g}, {points.max():.10g}]" for points in outside if len(points)]
    if gaps:
        raise ValueError("Reference points outside measured coverage: " + ", ".join(gaps)
                         + f" cm^-1; scan covers [{low:.10g}, {high:.10g}] cm^-1.")
    # Only absorb endpoint rounding allowed by the check above; never extrapolate a missing band.
    return np.interp(np.clip(target, low, high), axis, values)


def _score(reference_values: np.ndarray, coordinates: np.ndarray, scan: Spectrum) -> float:
    values = _on_grid(_checked_spectrum(scan), coordinates)
    if (np.all(values == values[0])
            or np.all(reference_values == reference_values[0])):
        raise ValueError("Zero variance among retained Quick Compare points.")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        first = reference_values - reference_values.mean()
        second = values - values.mean()
        numerator = first @ second
        denominator = np.sqrt((first @ first) * (second @ second))
        if not np.isfinite(denominator) or not np.isfinite(numerator) or denominator == 0:
            # Preserve ordinary dot-product rounding at the threshold. Rescale only when
            # the reference calculation cannot represent an intermediate in float64.
            first = reference_values / np.max(np.abs(reference_values))
            second = values / np.max(np.abs(values))
            first -= first.mean()
            second -= second.mean()
            numerator = first @ second
            denominator = np.sqrt((first @ first) * (second @ second))
        correlation = numerator / denominator
    if not np.isfinite(correlation):
        raise ValueError("Non-finite correlation among retained Quick Compare points.")
    return float(np.clip(correlation, 0., 1.) * 100.)


def quick_compare_score(reference: Spectrum, scan: Spectrum) -> float:
    """Unrounded Quick Compare score in percent; both inputs are (absorbance, native axis)."""
    values, axis = _checked_spectrum(reference)
    mask = kept_points(axis)
    return _score(values[mask], axis[mask], scan)


def _weight(value, source: str) -> Weight:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        number = 0.
    if not np.isfinite(number) or not number.is_integer() or number < 1:
        return 0., f"Invalid {source}: expected a positive integer, got {value!r}."
    return number, source


def read_scan_weights(directory: str | Path, names: Iterable[str]) -> dict[str, Weight]:
    """Read actual sample scan counts. Neither NSS nor the replicate label is a weight."""
    names = list(dict.fromkeys(names))
    csv_counts = csv_scan_counts(directory, names)
    result = {}
    for name in names:
        path = source_path(directory, name)
        if path.suffix.lower() == ".csv":
            value = csv_counts.get(name)
            result[name] = (_weight(value, "CSV ASS") if value is not None else
                            (1., "CSV ASS unavailable; default 1"))
            continue
        if path.suffix.lower() == PE_SP_SUFFIX:
            result[name] = 1.0, "PerkinElmer ASS unavailable; default 1"
            continue
        try:
            from brukeropusreader import read_file

            data = read_file(str(path))
            # OPUS parameter blocks 0x20, then 0x28, matching the reference program.
            value = next((count for block in ("Instrument", "Instrument (Rf)")
                          if (count := data.get(block, {}).get("ASS")) is not None), None)
            result[name] = (_weight(value, "OPUS ASS") if value is not None else
                            (1., "OPUS ASS unavailable; default 1"))
        except (OSError, ValueError, IndexError, KeyError, TypeError, StructError) as exc:
            result[name] = 0., f"Unreadable OPUS scan count: {exc}"
    return result


def average_spectrum(spectra: list[Spectrum], weights: list[float]) -> Spectrum:
    """ASS-weighted mean on the ordered first member's grid over common measured coverage."""
    if not spectra or len(spectra) != len(weights):
        raise ValueError("An average requires one weight per scan.")
    if any(not np.isfinite(weight) or weight <= 0 for weight in weights):
        raise ValueError("Scan weights must be finite and positive.")
    spectra = [_checked_spectrum(scan) for scan in spectra]
    low = max(np.min(axis) for _, axis in spectra)
    high = min(np.max(axis) for _, axis in spectra)
    tol = _endpoint_tolerance(low, high)
    first = spectra[0][1]
    grid = first[(first >= low - tol) & (first <= high + tol)]
    if len(grid) < 2:
        raise ValueError("Too few measured points in the shared range for the average reference.")
    total = np.zeros_like(grid)
    for scan, weight in zip(spectra, weights):
        total += weight * _on_grid(scan, grid)
    values = (total / sum(weights)).astype(np.float32).astype(float)
    return _checked_spectrum((values, grid))


def score_group(
    scans: Iterable[Scan], raw: Mapping[str, Spectrum], reference_mode: str = REPLICATE_1, *,
    weights: Mapping[str, Weight] | None = None, read_errors: Mapping[str, str] | None = None,
    identity_error: str = "",
) -> QuickGroup:
    """Score a single previously identified sample and retain every member, including failures."""
    if reference_mode not in (REPLICATE_1, SAMPLE_AVERAGE):
        raise ValueError(f"Unknown Quick Compare reference mode: {reference_mode!r}")
    scans = sorted(scans, key=lambda scan: (scan.replicate <= 0, max(0, scan.replicate),
                                            scan.filename))
    names = tuple(scan.filename for scan in scans)
    group = QuickGroup(members=names, scores=dict.fromkeys(names))
    if reference_mode == SAMPLE_AVERAGE:
        group.reference = SAMPLE_AVERAGE
        group.weights = {name: (weights or {}).get(name, (1., "ASS unavailable; default 1"))
                         for name in names}
    references = [scan.filename for scan in scans if scan.replicate == 1]
    if reference_mode == REPLICATE_1 and len(references) == 1:
        group.reference = references[0]
    for name in names:
        if name in (read_errors or {}):
            group.errors[name] = read_errors[name]
        elif name not in raw:
            group.errors[name] = "Native spectrum unavailable."
    ids = [scan.replicate for scan in scans if scan.replicate > 0]
    if identity_error:
        group.reason = identity_error
    elif len(set(names)) != len(names) or len(names) < 2:
        group.reason = "At least two distinct scans are required."
    elif any(scan.replicate < 0 for scan in scans) or len(set(ids)) != len(ids):
        group.reason = "Invalid or duplicate replicate identifiers."
    elif reference_mode == REPLICATE_1 and not group.reference:
        group.reason = "A unique replicate ID 1 is required."
    if group.reason:
        return group
    try:
        if reference_mode == SAMPLE_AVERAGE:
            for name, (weight, source) in group.weights.items():
                if not np.isfinite(weight) or weight <= 0:
                    group.errors.setdefault(name, source)
                elif name not in group.errors:
                    try:
                        _checked_spectrum(raw[name])
                    except ValueError as exc:
                        group.errors[name] = str(exc)
            if group.errors:
                group.reason = "Average reference unavailable; invalid or unreadable members: " + (
                    ", ".join(group.errors))
                return group
            spectrum = average_spectrum([raw[name] for name in names],
                                        [group.weights[name][0] for name in names])
        else:
            if group.reference in group.errors:
                group.reason = f"Reference {group.reference}: {group.errors[group.reference]}"
                return group
            spectrum = _checked_spectrum(raw[group.reference])
        values, axis = spectrum
        mask = kept_points(axis)
        selected, coordinates = values[mask], axis[mask]
        group.points = len(coordinates)
        group.lower, group.upper = float(coordinates.min()), float(coordinates.max())
        if np.all(selected == selected[0]):
            raise ValueError("Reference has zero variance among retained Quick Compare points.")
        group.reference_spectrum = spectrum
    except ValueError as exc:
        group.reason = str(exc)
        return group
    for name in names:
        if name not in group.errors:
            try:
                group.scores[name] = _score(selected, coordinates, raw[name])
            except ValueError as exc:
                group.errors[name] = str(exc)
    return group
