"""Compare native spectra with local Spectrum CSV exports."""
import csv
import os
from pathlib import Path

import numpy as np
import pytest

from soil_mir.io.perkinelmer import read_pe_sp
from soil_mir.io.spectra import read_spectrum


def test_pe_sp_matches_local_csv_exports():
    configured = os.environ.get("SOIL_MIR_PE_SP_DATA")
    if not configured:
        pytest.skip("Set SOIL_MIR_PE_SP_DATA to the MIR spectra directory.")
    root = Path(configured).expanduser()
    mapping = root / "sp_renamed" / "sp_rename_mapping.csv"
    compared = missing_csv = total_points = 0
    max_raw_difference = 0.0
    with mapping.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            original = Path(row["Original file name"]).with_suffix(".csv")
            path = root / row["New folder"] / row["New file name"]
            y, axis = read_pe_sp(path, require_absorbance=True)
            csv_path = root / "Excel" / original
            if not csv_path.is_file():
                missing_csv += 1
                continue
            csv_y, csv_axis = read_spectrum(csv_path)
            context = f"{path.name} versus {original}"
            np.testing.assert_array_equal(axis, csv_axis, err_msg=context)
            # The localized Spectrum export prints only four absorbance decimal places.
            np.testing.assert_allclose(np.round(y, 4), csv_y, rtol=0, atol=1e-12, err_msg=context)
            max_raw_difference = max(max_raw_difference, float(np.max(np.abs(y - csv_y))))
            compared += 1
            total_points += len(y)
    assert compared, "No matching CSV exports were found."
    print(
        f"Compared {compared} files ({total_points} points); {missing_csv} without a CSV. "
        f"Maximum absolute difference before export rounding: {max_raw_difference:.12g}."
    )
