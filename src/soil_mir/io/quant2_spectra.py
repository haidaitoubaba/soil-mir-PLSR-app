"""Acquisition grids and explicit sample rosters for the QUANT2 workflow."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from soil_mir.io.opus import list_opus_files, read_opus_spectrum, validate_wavenumbers
from soil_mir.quant2 import derivative
from soil_mir.quant2_recipes import RECIPE_VERSION


def read_absorbance(path):
    values, axis = read_opus_spectrum(path, require_absorbance=True)
    if axis[0] < axis[-1]:
        axis, values = axis[::-1], values[::-1]
    step = (axis[-1] - axis[0]) / (len(axis) - 1)
    if len(axis) < 3 or not np.allclose(np.diff(axis), step, rtol=1e-6, atol=1e-9):
        raise ValueError(f"An evenly spaced absorbance spectrum is required: {path}")
    return values, axis


def _positions(source, target):
    pos = (target - source[0]) * ((len(source) - 1) / (source[-1] - source[0]))
    if pos.min() < -1e-6 or pos.max() > len(source) - 1 + 1e-6:
        raise ValueError("The source spectrum does not cover the model grid.")
    return np.clip(pos, 0, len(source) - 1)


def _aligned_slice(pos):
    start = int(round(pos[0]))
    if np.max(np.abs(pos - (start + np.arange(len(pos))))) < 1e-6:
        return slice(start, start + len(pos))
    return None


def _quadratic(values, pos):
    center = np.clip(np.floor(pos + 0.5).astype(int), 1, values.shape[-1] - 2)
    d = pos - center
    return (values[..., center] * (1 - d * d)
            + values[..., center - 1] * (d * (d - 1) / 2)
            + values[..., center + 1] * (d * (d + 1) / 2))


def _filter_specs(orders, window):
    return {key: key if isinstance(key, tuple) else (key, window) for key in orders}


def acquisition_bases(matrix, source, target, window, orders, *, recipe_version=RECIPE_VERSION):
    """Filter full acquisitions before an aligned cut, or the full grid after resampling."""
    pos = _positions(source, target)
    segment = _aligned_slice(pos)
    specs = _filter_specs(orders, window)
    if segment is not None:
        aligned = matrix[:, segment]
        bases = {key: derivative(matrix, source, width, order,
                                 recipe_version=recipe_version)[:, segment]
                 for key, (order, width) in specs.items()}
    else:
        aligned = _quadratic(matrix, pos)
        bases = {key: derivative(aligned, target, width, order, recipe_version=recipe_version)
                 for key, (order, width) in specs.items()}
    return aligned, bases


def acquisition_matrix(matrix, source, target, window=None, *, order=1,
                       recipe_version=RECIPE_VERSION):
    orders = () if window is None else (order,)
    aligned, bases = acquisition_bases(matrix, source, target, window, orders,
                                      recipe_version=recipe_version)
    return aligned, bases.get(order)


def acquisition_values(values, source, target, window, *, order=1):
    aligned, dx = acquisition_matrix(
        np.asarray(values)[None, :], source, target, window, order=order
    )
    return aligned[0], None if dx is None else dx[0]


def uniform_axis(axis):
    axis = validate_wavenumbers(axis)
    if axis[0] < axis[-1]:
        axis = axis[::-1]
    step = (axis[0] - axis[-1]) / (len(axis) - 1)
    if len(axis) < 3 or not np.allclose(np.diff(axis), -step, rtol=1e-6, atol=1e-9):
        raise ValueError("General A requires a uniformly spaced acquisition or method grid.")
    return axis


def common_calibration_axis(axes):
    """Use the coarsest calibration grid within the shared measured coverage."""
    standard = max(axes, key=lambda a: (a[0] - a[-1]) / (len(a) - 1))
    low, high = max(a[-1] for a in axes), min(a[0] for a in axes)
    return uniform_axis(standard[(standard >= low) & (standard <= high)])


def acquisition_batches(rows):
    """Group equal native grids while retaining the exact input row order."""
    grids, batches = {}, {}
    for index, (values, source) in enumerate(rows):
        source_key = id(source)
        if source_key not in grids:
            coordinates = np.asarray(source, dtype=float)
            axis = uniform_axis(coordinates)
            # Keep the source object alive for the duration of id-based deduplication.
            grids[source_key] = (source, axis.tobytes(), axis, coordinates[0] < coordinates[-1])
        _, axis_key, axis, ascending = grids[source_key]
        values = np.asarray(values, dtype=float)
        if values.shape != axis.shape or not np.isfinite(values).all():
            raise ValueError(f"Spectrum {index + 1} must be finite and match its acquisition grid.")
        if axis_key not in batches:
            batches[axis_key] = (axis, [], [])
        _, indices, spectra = batches[axis_key]
        indices.append(index)
        spectra.append(values[::-1] if ascending else values)
    if not batches:
        raise ValueError("Provide at least one spectrum.")
    return [(axis, np.asarray(indices), np.stack(spectra)) for axis, indices, spectra
            in batches.values()]


def prepare_bases(batches, target, window, orders):
    size = sum(len(indices) for _, indices, _ in batches)
    aligned = np.empty((size, len(target)))
    prepared = {order: np.empty_like(aligned) for order in orders}
    for source, indices, matrix in batches:
        values, filtered = acquisition_bases(matrix, source, target, window, prepared)
        aligned[indices] = values
        for order, values in filtered.items():
            prepared[order][indices] = values
    return aligned, prepared


def prepare_batches(batches, target, window=None, *, order=1):
    aligned, bases = prepare_bases(batches, target, window, () if window is None else (order,))
    return aligned, bases.get(order)


def _fingerprint(values):
    return hashlib.blake2b(np.asarray(values, dtype="<f4").tobytes(), digest_size=16).digest()


def archived_acquisition_bases(model, folder, orders, *, aliases=None):
    """Recover channels outside the embedded grid only from matching acquisition data.

    Original files on a different grid were resampled before differentiation. For
    those rows the embedded series is already the reference input. A renamed source
    is accepted only if every channel of its retained spectrum is identical.
    """
    paths = list_opus_files(folder)
    if not paths:
        raise ValueError("No OPUS acquisition spectra in the selected folder.")
    expected = [_fingerprint(row) for row in model.spectra]
    keys = set(expected)
    by_name = {p.name.casefold(): p for p in paths}
    missing = {name for name in model.filenames if name.casefold() not in by_name}
    required = {by_name[n.casefold()] for n in model.filenames if n.casefold() in by_name}
    named_rows = {}
    for i, name in enumerate(model.filenames):
        named_rows.setdefault(name.casefold(), []).append(i)
    checked = {}
    matched = {}
    source_names = {}
    specs = _filter_specs(orders, model.smoothing)
    bases = {key: derivative(model.spectra, model.axis, width, order)
             for key, (order, width) in specs.items()}
    def inspect(path):
        values, axis = read_absorbance(path)
        try:
            pos = _positions(axis, model.axis)
        except ValueError:
            checked[path] = "uncovered"
            return
        segment = _aligned_slice(pos)
        if segment is None:
            aligned = _quadratic(values, pos)
            indexes = named_rows.get(path.name.casefold(), [])
            agrees = indexes and all(np.allclose(aligned, model.spectra[i], rtol=3e-5, atol=2e-5)
                                     for i in indexes)
            checked[path] = "resampled" if agrees else "unmatched"
            return
        key = _fingerprint(values[segment])
        checked[path] = key
        if key in keys:
            edges = {}
            for key_spec, (order, width) in specs.items():
                half = width // 2
                filtered = derivative(values[None, :], axis, width, order)[0, segment]
                edges[key_spec] = np.r_[filtered[:half], filtered[-half:]]
            if key in matched and any(
                not np.allclose(matched[key][order], edge, atol=1e-10, rtol=1e-7)
                for order, edge in edges.items()
            ):
                raise ValueError(f"Ambiguous acquisition data outside the saved grid: {path.name}")
            matched[key] = edges
            source_names.setdefault(key, path.name)

    for path in required:
        inspect(path)
    missing_keys = {key for name, key in zip(model.filenames, expected)
                    if (name in missing or checked.get(by_name.get(name.casefold())) != "resampled")
                    and key not in matched}
    if missing_keys:
        for path in paths:
            if path not in checked:
                inspect(path)
    same = resampled = renamed = 0
    for i, (name, key) in enumerate(zip(model.filenames, expected)):
        path = by_name.get(name.casefold())
        if key in matched:
            for key_spec, edges in matched[key].items():
                half = specs[key_spec][1] // 2
                bases[key_spec][i, :half], bases[key_spec][i, -half:] = edges[:half], edges[half:]
            same += 1
            renamed += checked.get(path) != key
            if aliases is not None and checked.get(path) != key:
                aliases[name] = source_names[key]
        elif checked.get(path) == "resampled":
            resampled += 1
        else:
            raise ValueError(f"Cannot verify the acquisition grid for {name}.")
    return bases, {"Aligned acquisition rows": same, "Embedded resampled rows": resampled,
                  "Rows matched by spectrum under another name": renamed}


def archived_acquisition_derivative(model, folder, *, aliases=None, order=1):
    bases, audit = archived_acquisition_bases(model, folder, (order,), aliases=aliases)
    return bases[order], audit


@dataclass
class Roster:
    component: str
    filenames: tuple
    roles: np.ndarray
    groups: np.ndarray
    reference: np.ndarray
    axis: np.ndarray
    spectra: np.ndarray
    smoothing: int
    test_set: bool

    @property
    def scored(self):
        return self.roles == (1 if self.test_set else 0)

    @property
    def error_label(self):
        return "RMSEP" if self.test_set else "RMSECV"


def read_roster(csv, folder, component, window, *, orders=None):
    frame = pd.read_csv(csv, dtype={"Filename": str, "Source filename": str, "Group": str},
                        keep_default_na=False)
    required = {"Filename", "Role", "Group", "Reference"}
    if not required <= set(frame) or frame.empty or not component.strip():
        raise ValueError("Provide a component and a CSV with Filename, Role, Group and Reference.")
    names = tuple(frame.Filename.str.strip())
    source_names = names
    if "Source filename" in frame:
        source_names = tuple(src.strip() or name
                             for src, name in zip(frame["Source filename"], names))
    if (not all(n and Path(n).name == n and "/" not in n and "\\" not in n
                and Path(n).suffix[1:].isdigit() for n in (*names, *source_names))
            or len(set(n.casefold() for n in names)) != len(names)):
        raise ValueError("Use unique OPUS acquisition filenames, without directories.")
    roles = frame.Role.str.strip().str.lower().map({"calibration": 0, "test": 1, "excluded": 2})
    if roles.isna().any() or (roles == 0).sum() < 2:
        raise ValueError("Use calibration, test or excluded, with at least two calibration rows.")
    groups = frame.Group.str.strip().to_numpy()
    ref = pd.to_numeric(frame.Reference, errors="coerce").to_numpy(dtype=np.float32)
    roles = roles.to_numpy(dtype=int)
    if not np.isfinite(ref[roles != 2]).all() or (groups[roles == 0] == "").any():
        raise ValueError("Active rows need finite reference values and calibration groups.")
    if not (roles == 1).any() and len(np.unique(groups[roles == 0])) < 2:
        raise ValueError("Assign at least two groups for cross-validation.")
    raw = [read_absorbance(Path(folder) / name) for name in source_names]
    axis = common_calibration_axis([a for (_, a), role in zip(raw, roles) if role == 0])
    values = np.full((len(raw), len(axis)), np.nan)
    prepared = {k: np.full_like(values, np.nan) for k in ((1,) if orders is None else orders)}
    for i, ((x, a), role) in enumerate(zip(raw, roles)):
        if role == 2 and (a[0] < axis[0] or a[-1] > axis[-1]):
            continue
        aligned, filtered = acquisition_bases(x[None, :], a, axis, window, prepared)
        values[i] = aligned[0]
        for order, result in filtered.items():
            prepared[order][i] = result[0]
    model = Roster(component.strip(), names, roles, groups, ref, axis, values, window,
                   bool((roles == 1).any()))
    return model, prepared[1] if orders is None else prepared
