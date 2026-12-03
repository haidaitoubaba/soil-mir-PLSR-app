"""Read single-component QUANT2 archives written by the 8.7.10 build.

Q2 contains the calibration spectra. Q2V carries its own validation snapshot,
and Q2O describes a separate, potentially earlier optimization experiment.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from soil_mir.quant2_recipes import NATIVE_NAMES as PREPROCESSING


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def companion_file(path, suffix):
    target = Path(path).with_suffix(suffix)
    if target.is_file() or not target.parent.is_dir():
        return target
    matches = [p for p in target.parent.iterdir() if p.name.casefold() == target.name.casefold()]
    _check(len(matches) <= 1, f"Ambiguous QUANT2 companion filename: {target.name}")
    return matches[0] if matches else target


class _Reader:
    def __init__(self, data):
        self.data = memoryview(data)
        self.pos = 0

    def take(self, count):
        end = self.pos + count
        _check(0 <= count and end <= len(self.data), "Truncated QUANT2 record.")
        result = self.data[self.pos:end]
        self.pos = end
        return result

    def unpack(self, fmt):
        layout = struct.Struct("<" + fmt)
        return layout.unpack(self.take(layout.size))

    def array(self, dtype, count):
        return np.frombuffer(self.take(np.dtype(dtype).itemsize * count), dtype=dtype)


@dataclass
class Quant2Method:
    path: Path
    component: str
    validation_name: str
    test_set: bool
    filenames: tuple[str, ...]
    roles: np.ndarray
    groups: np.ndarray
    reference: np.ndarray
    axis: np.ndarray
    spectra: np.ndarray
    regions: tuple
    preprocessing: int
    smoothing: int
    stored_rank: int
    recommended_rank: int
    rmse: np.ndarray
    r2_percent: np.ndarray
    differences: np.ndarray
    spectral_center: np.ndarray | None = None
    response_center: float | None = None
    msc_reference: np.ndarray | None = None

    @property
    def scored(self):
        return self.roles == (1 if self.test_set else 0)

    @property
    def error_label(self):
        return "RMSEP" if self.test_set else "RMSECV"

    def predictions(self, rank):
        if not 1 <= rank <= len(self.rmse):
            raise ValueError("Rank is outside the saved validation.")
        return self.reference[self.scored].astype(float) - self.differences[rank - 1]


def _opus_blocks(data):
    reader = _Reader(data)
    _check(bytes(reader.take(4)) == b"\x0a\x0a\xfe\xfe", "Expected an OPUS Q2 method.")
    reader.take(8)
    position, capacity, count = reader.unpack("III")
    _check(0 < count <= capacity and position >= 24, "Invalid OPUS block directory.")
    reader.pos = position
    blocks = {}
    for block_type, words, start in struct.iter_unpack("<III", reader.take(12 * count)):
        _check(start + 4 * words <= len(data), "Truncated OPUS block.")
        blocks[block_type] = reader.data[start:start + 4 * words]
    for block in (0x00C80000, 0x50100F, 0x50101F):
        _check(block in blocks, "This method requires embedded absorbance spectra.")
    return blocks


def _spectra(blocks, rows):
    pars = _Reader(blocks[0x50101F])
    values = {}
    while pars.pos < len(pars.data):
        name, kind, size = pars.unpack("4sHH")
        payload = pars.take(2 * size)
        if name == b"END\0":
            break
        if name in (b"NPT\0", b"DPF\0") and kind == 0 and len(payload) == 4:
            values[name] = struct.unpack("<i", payload)[0]
        if name in (b"FXV\0", b"LXV\0", b"CSF\0") and kind == 1 and len(payload) == 8:
            values[name] = struct.unpack("<d", payload)[0]
    block = _Reader(blocks[0x50100F])
    _, count, offset, size, metadata_size = block.unpack("5I")
    _check(count == rows and values.get(b"NPT\0", 0) * 4 == size and size >= 8
           and values.get(b"DPF\0") == 1 and values.get(b"CSF\0") == 1
           and offset >= 20 and offset + rows * (size + metadata_size) <= len(block.data),
           "Unsupported Q2 absorbance series.")
    first, last = values.get(b"FXV\0", np.nan), values.get(b"LXV\0", np.nan)
    _check(np.isfinite([first, last]).all() and first > last, "Invalid Q2 wavenumber axis.")
    matrix = np.ndarray((rows, size // 4), dtype="<f4", buffer=block.data,
                        offset=offset, strides=(size + metadata_size, 4))
    return np.linspace(first, last, size // 4), matrix


def load_quant2(path):
    path = Path(path)
    _check(path.suffix.lower() == ".q2", "Select the .q2 method file.")
    blocks = _opus_blocks(path.read_bytes())
    method = _Reader(blocks[0x00C80000])
    mv, mnames, _, mflags, mn, mc, mr, mp, mblock, mleave, mprep = method.unpack("HIHIHHH4I")
    reader = _Reader(companion_file(path, ".q2v").read_bytes())
    version, runs, name_length = reader.unpack("HHI")
    _check(version == 10 and runs == 1, "Expected a version-10 Q2V with one validation.")
    run_name = bytes(reader.take(name_length)).rstrip(b"\0").decode("cp1252")
    version, names_size, _, mode, flags, n, c, r, points, block, leave, prep = (
        reader.unpack("HIHH8I")
    )
    _check((mv, mnames, mflags, mn, mc, mr, mp, mblock, mprep) ==
           (version, names_size, flags, n, c, r, points, block, prep),
           "The Q2 and Q2V describe different models.")
    _check(version == 10 and c == 1 and flags == 7 and mleave == 1
           and block == 4111 and mode in (0, 2)
           and leave == 1 and 0 < r <= 100 and n >= 2 and points >= 2
           and prep < len(PREPROCESSING), "Unsupported QUANT2 model or validation settings.")

    # Both files serialize the same settings, region table and ordered path pairs.
    settings_size = 58 + 20 * r + names_size
    settings = reader.take(settings_size)
    _check(settings == method.take(settings_size), "Q2 and Q2V settings or spectra differ.")
    pars = _Reader(settings)
    pars.take(22)
    smoothing, = pars.unpack("I")
    pars.take(32)
    regions = tuple(pars.unpack("ddHH") for _ in range(r))
    _check(all(np.isfinite([hi, lo]).all() and hi > lo and stride == flag == 1
               for hi, lo, stride, flag in regions), "Unsupported calibration regions.")
    paths = bytes(pars.take(names_size)).split(b"\0")
    _check(len(paths) == 2 * n + 1 and not paths[-1], "Invalid saved spectrum path list.")
    filenames = tuple(item.decode("cp1252") for item in paths[1::2])
    component_info = reader.take(40)
    _check(method.take(40) == component_info, "The validation component does not match the method.")
    component = bytes(component_info[:16]).partition(b"\0")[0].decode("cp1252")
    stored_rank, max_method_rank = method.unpack("HH")
    reader.unpack("H")  # The method's saved rank may override a validation's display rank.
    sample_bytes = reader.take(36 * n)
    _check(method.take(36 * n) == sample_bytes, "Q2 and Q2V reference rows or groups differ.")
    sample = _Reader(sample_bytes)
    refs = np.ndarray((n,), dtype="<f4", buffer=sample.take(32 * n), offset=28, strides=(32,))
    roles, groups = sample.array("<i2", n), sample.array("<i2", n)
    _check(np.isin(roles, [0, 1, 2]).all() and np.isfinite(refs[roles != 2]).all(),
           "Invalid reference values or spectrum roles.")
    reader.take(16)
    msc_reference = reader.array("<f4", points) if prep in (5, 11) else None
    spectral_center = reader.array("<f4", points)
    _check(np.isfinite(spectral_center).all()
           and (msc_reference is None or np.isfinite(msc_reference).all()),
           "Invalid saved calibration center or MSC reference.")
    _, max_rank, calculated, recommended, mean_y = reader.unpack("4hf")
    _check((roles == 0).any()
           and np.isclose(mean_y, refs[roles == 0].mean(dtype=float), rtol=2e-5, atol=1e-7),
           "A mean-centered calibration reference is required.")
    _check(1 <= recommended <= calculated == max_rank == max_method_rank
           and 1 <= stored_rank <= calculated, "Unsupported or incomplete validation rank path.")
    reader.take(calculated * (16 + 4 * points))
    rmse, r2 = reader.array("<f4", calculated), reader.array("<f4", calculated)
    n_scored = int(np.count_nonzero(roles == (1 if mode == 0 else 0)))
    _check(n_scored > 0, "The validation has no scored spectra.")
    errors = reader.array("<f4", calculated * n_scored).reshape(calculated, n_scored)
    observed = np.sqrt(np.mean(np.square(errors, dtype=float), axis=1))
    _check(np.allclose(observed, rmse, rtol=2e-5, atol=1e-8),
           "Stored deviations do not reproduce the validation RMSE.")
    axis, spectra = _spectra(blocks, n)
    widths = [int(np.argmin(abs(axis - lo))) - int(np.argmin(abs(axis - hi))) + 1
              for hi, lo, _, _ in regions]
    _check(all(w >= 2 for w in widths) and sum(widths) == points,
           "The saved regions do not match the embedded spectral channels.")
    return Quant2Method(path, component, run_name, mode == 0, filenames, roles, groups, refs,
                        axis, spectra, regions, prep, smoothing, stored_rank, recommended,
                        rmse, r2, errors, spectral_center, mean_y, msc_reference)


def load_optimization(model, *, include_regions=False):
    """Return the original candidate order, including the rank and error for each trial."""
    reader = _Reader(companion_file(model.path, ".q2o").read_bytes())
    version, count, components, mode, _ = reader.unpack("HIHHI")
    _check(version == 4 and components == 1 and mode in (0, 2)
           and 0 < count <= len(reader.data) // 18, "Unsupported Q2O candidate table.")
    records = []
    for i in range(count):
        points, window, intervals, mask, prep = reader.unpack("IIIIH")
        _check(0 < intervals <= 100 and prep < len(PREPROCESSING), "Invalid Q2O candidate.")
        regions = tuple(reader.unpack("ddHH") for _ in range(intervals))
        _check(all(np.isfinite([hi, lo]).all() and hi > lo and stride == flag == 1
                   for hi, lo, stride, flag in regions), "Unsupported optimization interval.")
        records.append({"Trial": i + 1, "Mask": mask, "Preprocessing": PREPROCESSING[prep],
                        "Smoothing points": window, "Points": points,
                        "Regions (cm-1)": " | ".join(f"{hi:.3f} - {lo:.3f}"
                                                     for hi, lo, _, _ in regions)})
        if include_regions:
            records[-1]["Regions"] = regions
    component = bytes(reader.take(40)[:16]).partition(b"\0")[0].decode("cp1252")
    _check(component == model.component, "The optimization names a different component.")
    limit, _ = reader.unpack("HH")
    ranks, errors = reader.array("<u2", count), reader.array("<f4", count)
    _check(np.all((ranks >= 1) & (ranks <= limit)) and np.isfinite(errors).all()
           and np.all(errors >= 0), "Invalid Q2O ranks or errors.")
    frame = pd.DataFrame(records)
    frame["Rank"] = ranks
    frame["RMSEP" if mode == 0 else "RMSECV"] = errors.astype(float)
    return frame


def candidate_regions(model, row):
    """Resolve the abbreviated candidate-table coordinates back to measured channels."""
    regions = []
    for part in row["Regions (cm-1)"].split(" | "):
        high, low = (float(n) for n in part.split(" - "))
        hi, lo = (model.axis[np.argmin(abs(model.axis - n))] for n in (high, low))
        regions.append((hi, lo, 1, 1))
    points = sum(np.count_nonzero((model.axis <= hi) & (model.axis >= lo))
                 for hi, lo, _, _ in regions)
    _check(points == row["Points"], "Archived candidate regions cannot resolve on this grid.")
    return tuple(regions)
