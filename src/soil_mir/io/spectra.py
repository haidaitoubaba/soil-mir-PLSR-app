"""Read OPUS, PerkinElmer .sp and native-grid CSV scans through a common interface."""
from __future__ import annotations

import csv
from array import array
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import islice
from math import isfinite
from pathlib import Path
import re
from threading import RLock
import unicodedata
from urllib.parse import quote

import numpy as np

from soil_mir.io.cache import OpusCacheStats, load_opus_spectra_cached
from soil_mir.io.opus import (
    OPUS_NATIVE, OpusDirectorySummary, read_opus_spectrum, validate_wavenumbers,
)
from soil_mir.io.perkinelmer import PE_SP_SUFFIX, read_pe_sp


def _column(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).lower()
    return re.sub(r"[^a-z0-9]", "", value)


def _wavenumber_column(label: str) -> bool:
    label = unicodedata.normalize("NFKC", label).lower().strip().replace("−", "-")
    if label in {"wavenumber_cm_1", "wavenumbers_cm_1", "wavenumber_cm1", "wavenumbers_cm1"}:
        return True
    unit = re.sub(r"^wave[ _-]*numbers?[ _:]*", "", label)
    unit = re.sub(r"[\s(){}\[\]]", "", unit)
    return unit in {"cm-1", "cm^-1", "cm**-1", "1/cm"}


@lru_cache(maxsize=128)
def _replicate(text: str) -> str:
    if not text:
        return ""
    match = re.fullmatch(r"(?:rep|r)?([0-9]+)", text, flags=re.IGNORECASE)
    if not match or not (digits := match.group(1).lstrip("0")):
        raise ValueError(f"Invalid source_replicate {text!r}; expected a positive integer.")
    return digits


_SIGNAL = {"a", "abs", "absorbance", "absorbanceau", "absorbanceabs"}
_ID = {"spectrumid", "scanid"}
_FIELDS = ("sample_id", "source_replicate", "measurement_position", "laboratory")
_SEPARATOR = "::"


@dataclass(frozen=True)
class _Layout:
    delimiter: str = ","
    header_row: int = 0
    width: int = 0
    axis: int = 0
    signal: int = 1
    scan: int | None = None
    identities: tuple[tuple[str, int], ...] = ()
    ass: int | None = None
    decimal_pairs: bool = False
    sidecar: bool = False
    error: str = ""


def _stamp(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino


@lru_cache(maxsize=512)
def _layout(path: Path, stamp: tuple[int, ...]) -> _Layout:
    try:
        return _read_layout(path)
    except (UnicodeError, csv.Error) as exc:
        return _Layout(error=f"Unreadable CSV header; expected UTF-8 delimited text ({exc}).")


def _read_layout(path: Path) -> _Layout:
    # Output tables and identity mappings can share the spectra directory.
    if path.name.lower() == "spectra_metadata.csv":
        return _Layout(sidecar=True)
    spanish_export = False
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for number, line in enumerate(islice(stream, 24), 1):
            if line.lower().startswith("creado como nuevo conjunto de datos,"):
                spanish_export = True
            for delimiter in (",", ";", "\t"):
                cells = next(csv.reader([line], delimiter=delimiter))
                labels = [_column(cell) for cell in cells]
                columns = set(labels)
                if {"filename", "sample"} <= columns or {"spectrumid", "sourcesha256"} <= columns:
                    return _Layout(sidecar=True)
                axes = [i for i, cell in enumerate(cells) if _wavenumber_column(cell)]
                if not axes or not _SIGNAL.intersection(columns):
                    continue
                signals = [i for i, name in enumerate(labels) if name in _SIGNAL]
                ids = [i for i, name in enumerate(labels) if name in _ID]
                if len(axes) != 1 or len(signals) != 1 or len(ids) > 1:
                    return _Layout(error="Ambiguous axis, absorbance, or scan ID columns.")
                ass_indices = [i for i, label in enumerate(labels) if label == "ass"]
                if len(ass_indices) > 1:
                    return _Layout(error="Multiple ASS columns in the same CSV.")
                if not ids and len(labels) != 2 + len(ass_indices):
                    return _Layout(error="A multi-column CSV needs a spectrum_id or scan_id.")
                identities = tuple((name, labels.index(_column(name)))
                                   for name in _FIELDS if _column(name) in columns)
                return _Layout(
                    delimiter=delimiter, header_row=number, width=len(labels),
                    axis=axes[0], signal=signals[0], scan=ids[0] if ids else None,
                    identities=identities, ass=ass_indices[0] if ass_indices else None,
                    decimal_pairs=spanish_export and delimiter == "," and labels == ["cm1", "a"],
                )
    return _Layout(error="Expected a wavenumber column in cm^-1 and an absorbance column; "
                         "use spectrum_id for a multi-scan long table.")


@dataclass
class _Points:
    axis: array = field(default_factory=lambda: array("d"))
    values: array = field(default_factory=lambda: array("d"))
    identity: tuple[str, ...] | None = None
    scan_count: str | None = None
    error: str = ""


@dataclass
class _Document:
    scans: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    identities: dict[str, dict[str, str]] = field(default_factory=dict)
    scan_counts: dict[str, str] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)


def _numeric(value: str) -> float:
    number = float(value.strip().replace(",", "."))
    if not isfinite(number):
        raise ValueError("A spectral coordinate or absorbance value is not finite.")
    return number


def _decimal_pair(cells: list[str]) -> list[str]:
    # This vendor's localized two-column export writes 4000,00,0,5963, without quoting.
    # Accept only its exact fixed precision under its own preamble and two-field header.
    if (len(cells) == 4
            and re.fullmatch(r"[+-]?[0-9]+", cells[0])
            and re.fullmatch(r"[0-9]{2}", cells[1])
            and re.fullmatch(r"[+-]?[0-9]+", cells[2])
            and re.fullmatch(r"[0-9]{4}", cells[3])):
        return [cells[0] + "." + cells[1], cells[2] + "." + cells[3]]
    raise ValueError("Ambiguous decimal commas; quote the two fields or use a semicolon.")


def _scan_key(path: Path, scan: str) -> str:
    if not scan:
        return path.name
    # A logical scan ID is never a filesystem path. Escape delimiters, slashes and percent.
    return path.name + _SEPARATOR + quote(scan, safe=" ._-+")


def _parse_csv(path: Path, layout: _Layout) -> _Document:
    if layout.error or layout.sidecar:
        raise ValueError(f"{path.name}: {layout.error or 'This is an identity/metadata table.'}")
    points: dict[str, _Points] = {}
    fields = [name for name, _ in layout.identities]
    rep_offset = fields.index("source_replicate") if "source_replicate" in fields else None
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for _ in range(layout.header_row):
            next(stream)
        rows = csv.reader(stream, delimiter=layout.delimiter)
        for cells in rows:
            if not cells or (len(cells) == 1 and not cells[0].strip()):
                continue
            scan = ""
            if layout.scan is not None and layout.scan < len(cells):
                scan = cells[layout.scan].strip()
            if scan not in points:
                points[scan] = _Points()
            series = points[scan]
            if series.error:
                continue
            try:
                if layout.scan is not None and not scan:
                    raise ValueError("Missing scan ID; the row cannot be assigned to a spectrum.")
                if len(cells) != layout.width:
                    if layout.decimal_pairs:
                        cells = _decimal_pair(cells)
                    else:
                        raise ValueError(f"Expected {layout.width} fields; found {len(cells)}.")
                if layout.ass is not None and (count := cells[layout.ass].strip()):
                    if series.scan_count is None:
                        series.scan_count = count
                    elif count != series.scan_count:
                        series.scan_count = "conflicting ASS values"
                if layout.identities:
                    metadata = [cells[i].strip() for _, i in layout.identities]
                    if rep_offset is not None:
                        try:
                            metadata[rep_offset] = _replicate(metadata[rep_offset])
                        except ValueError:
                            series.identity = tuple(metadata)
                            raise
                    identity = tuple(metadata)
                    if series.identity is None:
                        series.identity = identity
                    elif identity != series.identity:
                        series.identity = tuple(
                            old if old == new else "" for old, new in zip(series.identity, identity)
                        )
                        raise ValueError("Inconsistent sample, replicate, position or laboratory.")
                axis, value = _numeric(cells[layout.axis]), _numeric(cells[layout.signal])
                series.axis.append(axis)
                series.values.append(value)
            except ValueError as exc:
                series.error = f"row {layout.header_row + rows.line_num}: {exc}"
    if not points:
        raise ValueError(f"{path.name}: no spectral data rows.")
    doc = _Document()
    for scan, series in points.items():
        key = _scan_key(path, scan)
        if series.scan_count is not None:
            doc.scan_counts[key] = series.scan_count
        doc.identities[key] = {
            name: value for (name, _), value in zip(layout.identities, series.identity or ())
            if value
        }
        if not series.error:
            try:
                axis = validate_wavenumbers(np.frombuffer(series.axis, dtype=np.float64))
                values = np.frombuffer(series.values, dtype=np.float64)
                axis.flags.writeable = values.flags.writeable = False
                doc.scans[key] = (values, axis)
            except ValueError as exc:
                series.error = str(exc)
        if series.error:
            doc.errors[key] = f"{key}: {series.error}"
    return doc


# Grouped CSV arrays are shared read-only across discovery, QC previews and loading.
# A bounded physical-file cache avoids reparsing a multi-scan table once per spectrum.
_documents: OrderedDict[tuple[Path, tuple[int, ...]], _Document] = OrderedDict()
_document_lock = RLock()


def _document(path: Path) -> tuple[_Document, bool]:
    path = path.resolve()
    stamp = _stamp(path)
    key = (path, stamp)
    with _document_lock:
        if key in _documents:
            _documents.move_to_end(key)
            return _documents[key], True
        try:
            doc = _parse_csv(path, _layout(path, stamp))
        except (ValueError, csv.Error) as exc:
            # A file-level failure has no scan ID. Keep its physical name in inventory
            # so the review can identify it while still evaluating healthy neighbors.
            reason = str(exc)
            if isinstance(exc, UnicodeError):
                reason = f"Unreadable CSV data; expected UTF-8 text ({exc})."
            if not reason.startswith(path.name + ":"):
                reason = f"{path.name}: {reason}"
            doc = _Document(identities={path.name: {}}, errors={path.name: reason})
        _documents[key] = doc
        if len(_documents) > 32:
            _documents.popitem(last=False)
        return doc, False


def source_path(directory: str | Path, key: str) -> Path:
    """Return the physical source for a filename or a table.csv::scan identifier."""
    name = str(key).partition(_SEPARATOR)[0]
    if not name or name in {".", ".."} or "/" in name or "\\" in name:
        raise ValueError(f"Expected a source filename in the selected directory: {key!r}")
    return Path(directory).expanduser() / name


def list_spectrum_names(directory: str | Path) -> list[str]:
    """List logical scans, including recognized but invalid spectra for QC diagnostics."""
    directory = Path(directory).expanduser().resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"Spectra directory not found: {directory}")
    names = []
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        if path.suffix[1:].isdigit() or path.suffix.lower() == PE_SP_SUFFIX:
            names.append(path.name)
        elif path.suffix.lower() == ".csv":
            layout = _layout(path, _stamp(path))
            if layout.sidecar:
                continue
            if layout.scan is None:
                names.append(path.name)
            else:
                doc, _ = _document(path)
                names.extend(doc.identities)
    return names


def inspect_spectra_directory(directory: str | Path) -> OpusDirectorySummary:
    directory = Path(directory).expanduser()
    names = list_spectrum_names(directory)
    sources = {name: source_path(directory, name) for name in names}
    extensions = Counter(path.suffix.lower() for path in sources.values())
    return OpusDirectorySummary(directory=directory, file_count=len(names),
                                extension_counts=dict(sorted(extensions.items())),
                                total_bytes=sum(p.stat().st_size for p in set(sources.values())),
                                filenames=tuple(names))


def _csv_sources(directory: Path, names) -> dict[Path, list[str]]:
    groups = defaultdict(list)
    for name in names:
        path = source_path(directory, name)
        if path.suffix.lower() == ".csv":
            groups[path].append(name)
    return groups


def csv_identities(directory: str | Path, names) -> dict[str, dict[str, str]]:
    result = {}
    for path, keys in _csv_sources(Path(directory), names).items():
        layout = _layout(path.resolve(), _stamp(path))
        if not layout.identities:
            continue
        doc, _ = _document(path)
        for key in keys:
            if doc.identities.get(key):
                result[key] = dict(doc.identities[key])
    return result


def csv_scan_counts(directory: str | Path, names) -> dict[str, str]:
    """Return explicitly reported ASS values for QC; absent counts stay unknown."""
    counts = {}
    for path, keys in _csv_sources(Path(directory), names).items():
        if _layout(path.resolve(), _stamp(path)).ass is None:
            continue
        doc, _ = _document(path)
        counts.update((key, doc.scan_counts[key]) for key in keys if key in doc.scan_counts)
    return counts


def _select(doc: _Document, key: str) -> tuple[np.ndarray, np.ndarray]:
    if key in doc.errors:
        raise ValueError(doc.errors[key])
    if key not in doc.scans:
        raise ValueError(f"{key}: choose a scan ID present in the CSV.")
    return doc.scans[key]


def read_spectrum(
    path: str | Path, *, opus_axis_mode: str = OPUS_NATIVE, require_absorbance: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Read one scan without changing the measured coordinates or signal."""
    path = Path(path).expanduser()
    physical = source_path(path.parent, path.name)
    if physical.suffix.lower() == ".csv":
        doc, _ = _document(physical)
        return _select(doc, path.name)
    if physical.suffix.lower() == PE_SP_SUFFIX:
        return read_pe_sp(physical, require_absorbance=require_absorbance)
    return read_opus_spectrum(physical, opus_axis_mode=opus_axis_mode,
                              require_absorbance=require_absorbance)


def load_spectra_cached(
    spectra_dir: str | Path, filenames: list[str] | tuple[str, ...],
    cache_root: str | Path | None = None, *, opus_axis_mode: str = OPUS_NATIVE,
    content_hashes: dict[str, str] | None = None, require_absorbance: bool = False,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], OpusCacheStats]:
    directory = Path(spectra_dir).expanduser().resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"Spectra directory not found: {directory}")
    names = tuple(dict.fromkeys(str(name) for name in filenames))
    csv_groups = _csv_sources(directory, names)
    csv_keys = {name for keys in csv_groups.values() for name in keys}
    binary_names = [name for name in names if name not in csv_keys]
    data = {}
    hits = misses = 0
    cache_path = None
    if binary_names:
        data, stats = load_opus_spectra_cached(
            directory, binary_names, cache_root, opus_axis_mode=opus_axis_mode,
            content_hashes=content_hashes, require_absorbance=require_absorbance,
        )
        hits, misses, cache_path = stats.hits, stats.misses, stats.cache_path
    for path, keys in csv_groups.items():
        doc, hit = _document(path)
        for key in keys:
            data[key] = _select(doc, key)
        if hit:
            hits += len(keys)
        else:
            misses += len(keys)
    stats = OpusCacheStats(hits, misses, len(names), cache_path)
    return {name: data[name] for name in names}, stats
