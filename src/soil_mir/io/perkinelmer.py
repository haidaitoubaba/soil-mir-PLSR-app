"""Read PerkinElmer Spectrum constant-interval datasets."""
from dataclasses import dataclass
from pathlib import Path
from struct import Struct
from typing import Iterator
import unicodedata

import numpy as np

from soil_mir.io.opus import validate_wavenumbers


PE_SP_SUFFIX = ".sp"
_MAGIC = b"PEPE"
_HEADER_SIZE = 44
_BLOCK_HEADER = Struct("<Hi")
_STRING_HEADER = Struct("<HH")
_RANGE = Struct("<Hdd")
_STRING_TAG = 0x7523
_DATASET = 120
_HISTORY_RECORD = 121
_X_RANGE = 35698
_POINT_COUNT = 35701
_X_UNIT = 35703
_Y_UNIT = 35704
_VALUES = 35708
_HISTORY = 35711
_SAMPLE_NAME = 35713
_ACCESSORY = 35714


@dataclass(frozen=True)
class PeSpMetadata:
    sample_name: str
    x_unit: str
    y_unit: str
    atmospheric_correction: bool | None
    accessory: str
    history: str


def is_pe_sp(path: str | Path) -> bool:
    path = Path(path).expanduser()
    if path.suffix.lower() != PE_SP_SUFFIX:
        return False
    try:
        with path.open("rb") as stream:
            return stream.read(len(_MAGIC)) == _MAGIC
    except OSError:
        return False


def _blocks(
    data: memoryview, *, stop_at_zero: bool = False,
) -> Iterator[tuple[int, memoryview]]:
    position = 0
    while position < len(data):
        if len(data) - position < _BLOCK_HEADER.size:
            raise ValueError("truncated block header")
        block_id, size = _BLOCK_HEADER.unpack_from(data, position)
        if stop_at_zero and block_id == 0:
            # Spectrum writes an opaque trailer here with no usable block length.
            break
        start = position + _BLOCK_HEADER.size
        position = start + size
        if size < 0 or position > len(data):
            raise ValueError(f"invalid or truncated length for block {block_id}")
        yield block_id, data[start:position]


def _dataset(path: Path) -> dict[int, memoryview]:
    data = memoryview(path.read_bytes())
    if data[:len(_MAGIC)] != _MAGIC:
        raise ValueError("not a PerkinElmer .sp file (missing PEPE header)")
    if len(data) < _HEADER_SIZE:
        raise ValueError("truncated PerkinElmer .sp header")
    container = dict(_blocks(data[_HEADER_SIZE:])).get(_DATASET)
    if container is None:
        raise ValueError("missing dataset container")
    return dict(_blocks(container, stop_at_zero=True))


def _string_at(data: memoryview, offset: int = 0) -> tuple[str, int]:
    if len(data) - offset < _STRING_HEADER.size:
        raise ValueError("truncated string header")
    tag, size = _STRING_HEADER.unpack_from(data, offset)
    start = offset + _STRING_HEADER.size
    end = start + size
    if tag != _STRING_TAG or end > len(data):
        raise ValueError("invalid or truncated string field")
    raw = bytes(data[start:end]).rstrip(b"\0")
    try:
        return raw.decode("utf-8"), end
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace"), end


def _text(blocks: dict[int, memoryview], block_id: int) -> str:
    return _string_at(blocks[block_id])[0] if block_id in blocks else ""


def _x_unit(blocks: dict[int, memoryview]) -> str:
    unit = _text(blocks, _X_UNIT)
    if _X_UNIT in blocks and unit != "cm-1":
        raise ValueError(f"x unit is {unit!r}, expected cm-1")
    return unit


def _range(data: memoryview) -> tuple[float, float]:
    if len(data) != _RANGE.size:
        raise ValueError("invalid wavenumber range block length")
    tag, first, last = _RANGE.unpack(data)
    if tag != 0x751D:
        raise ValueError("invalid wavenumber range tag")
    return first, last


def _tagged_integer(data: memoryview, tag: int, field: str) -> int:
    if len(data) < _BLOCK_HEADER.size:
        raise ValueError(f"truncated {field}")
    actual_tag, number = _BLOCK_HEADER.unpack_from(data)
    if actual_tag != tag:
        raise ValueError(f"invalid {field} tag")
    return number


def _history_text(record: memoryview) -> str:
    lines = []
    while True:
        size = _tagged_integer(record, _HISTORY_RECORD, "history record")
        if size != len(record) - _BLOCK_HEADER.size:
            raise ValueError("invalid history record length")
        fields = dict(_blocks(record[_BLOCK_HEADER.size:]))
        lines.extend(
            _string_at(field)[0] for field in fields.values() if field[:2] == b"#u"
        )
        # Field 35703 links to the previous operation or the original instrument record.
        previous = fields.get(35703)
        if previous is None or previous[:2] != b"y\0":
            return "\n".join(filter(None, lines))
        record = previous


def _accessory_text(data: memoryview) -> str:
    count = _tagged_integer(data, 0x7513, "accessory field count")
    offset = _BLOCK_HEADER.size
    fields = []
    for _ in range(count):
        _tagged_integer(data[offset:], 0x752B, "accessory field ID")
        offset += _BLOCK_HEADER.size
        label, offset = _string_at(data, offset)
        value, offset = _string_at(data, offset)
        fields.append(f"{label}: {value}")
    return "\n".join(fields)


def read_pe_sp(
    path: str | Path, *, require_absorbance: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return float64 signal and wavenumbers in their stored order."""
    path = Path(path).expanduser()
    try:
        blocks = _dataset(path)
        if _X_RANGE not in blocks:
            raise ValueError("missing wavenumber range block")
        if _VALUES not in blocks:
            raise ValueError("missing spectral data block")
        first, last = _range(blocks[_X_RANGE])
        _x_unit(blocks)
        if require_absorbance and (unit := _text(blocks, _Y_UNIT)) != "A":
            raise ValueError(f"y unit is {unit!r}, expected absorbance 'A'")
        data = blocks[_VALUES]
        size = _tagged_integer(data, 0x7516, "spectral data header")
        offset = _BLOCK_HEADER.size
        if size != len(data) - offset or size % 8:
            raise ValueError("invalid or truncated spectral data length")
        values = np.frombuffer(data, dtype="<f8", offset=offset).astype(np.float64)
        if _POINT_COUNT in blocks:
            count = _tagged_integer(blocks[_POINT_COUNT], 0x752B, "point count")
            if count > 0 and count != len(values):
                raise ValueError(f"declared point count {count} differs from {len(values)} values")
        if not np.isfinite(values).all():
            raise ValueError("non-finite spectral values")
        axis = validate_wavenumbers(np.linspace(first, last, len(values)))
        return values, axis
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path.name}: {exc}") from exc


def read_pe_sp_metadata(path: str | Path) -> PeSpMetadata:
    """Read the scan identity, processing history and accessory fields."""
    path = Path(path).expanduser()
    try:
        blocks = _dataset(path)
        history = _history_text(blocks[_HISTORY]) if _HISTORY in blocks else ""
        normalized = unicodedata.normalize("NFKD", history.casefold())
        normalized = "".join(char for char in normalized if not unicodedata.combining(char))
        corrected = "correccion atmosferica" in normalized or "atmospheric correction" in normalized
        return PeSpMetadata(
            sample_name=_text(blocks, _SAMPLE_NAME),
            x_unit=_x_unit(blocks),
            y_unit=_text(blocks, _Y_UNIT),
            atmospheric_correction=corrected if _HISTORY in blocks else None,
            accessory=_accessory_text(blocks[_ACCESSORY]) if _ACCESSORY in blocks else "",
            history=history,
        )
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path.name}: {exc}") from exc
