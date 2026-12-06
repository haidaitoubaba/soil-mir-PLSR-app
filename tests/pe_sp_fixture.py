"""Write synthetic Spectrum datasets with the vendor's binary block layout."""
from pathlib import Path
from struct import pack

import numpy as np


def _block(block_id: int, data: bytes) -> bytes:
    return pack("<Hi", block_id, len(data)) + data


def _text(value: str) -> bytes:
    data = value.encode("cp1252")
    return pack("<HH", 0x7523, len(data)) + data


def write_pe_sp(
    path: Path, values, xmax: float, xmin: float, *, sample_name: str = "S-1",
    y_unit: str = "A", x_unit: str = "cm-1", history: str | None = "Scan acquired",
    declared_points: int | None = None, header: bytes = b"PEPE",
    accessory: str = "Synthetic attachment",
) -> None:
    values = np.asarray(values, dtype="<f8")
    point_count = len(values) if declared_points is None else declared_points
    step = (xmin - xmax) / max(1, len(values) - 1)
    signal = values.tobytes()
    members = [
        _block(35698, pack("<Hdd", 0x751D, xmax, xmin)),
        _block(35700, pack("<Hd", 0x751B, step)),
        _block(35701, pack("<Hi", 0x752B, point_count)),
        _block(35703, _text(x_unit)),
        _block(35704, _text(y_unit)),
        _block(35713, _text(sample_name)),
        _block(35708, pack("<Hi", 0x7516, len(signal)) + signal),
        _block(35714, pack("<HiHi", 0x7513, 1, 0x752B, 1)
               + _text("Accessory") + _text(accessory) + pack("<HH", 35715, 1)),
    ]
    if history is not None:
        members.append(_block(35711, _block(121, _block(35699, _text(history)))))
    members.append(pack("<Hi", 0, 2**30) + b"opaque dataset trailer")
    description = b"2D constant interval DataSet file".ljust(40, b"\0")
    path.write_bytes(header + description + _block(120, b"".join(members)) + _block(35716, b""))
