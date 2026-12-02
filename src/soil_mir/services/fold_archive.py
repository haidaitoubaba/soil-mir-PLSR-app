"""Atomically checkpoint the candidate path and predictions of one outer split."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from soil_mir.reporting import write_json


def read_fold(directory, fingerprint, compact):
    directory = Path(directory)
    manifest = directory / "Split.json"
    if not manifest.is_file():
        return None
    saved = json.loads(manifest.read_text(encoding="utf-8"))
    if (
        saved["fingerprint"] != fingerprint
        or directory.name != f"Split_{int(saved['record']['Outer Split']):04}"
    ):
        raise ValueError(f"The saved inputs differ for {directory.name}. Start a new run.")
    return {
        "record": saved["record"],
        "calibration_model": None,
        "predictions": pd.read_csv(
            directory / "Soil_Predictions.csv",
            keep_default_na=False,
            dtype={"Sample Key": str, "Group": str},
        ),
        "search": pd.read_csv(
            directory / ("Selected_Rank.csv" if compact else "Rank_Paths.csv.gz")
        ),
        "archive": str(directory),
    }


def write_fold(directory, fingerprint, result, model, scan_predictions):
    directory = Path(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as tmp:
        stage = Path(tmp) / directory.name
        stage.mkdir()
        search = result["search"]
        selected = search.loc[search["Selected"].eq(True)]
        selected.to_csv(stage / "Selected_Rank.csv", index=False)
        for table, file in (
            (search, "Rank_Paths.csv.gz"),
            (model["general_a_trials"], "Candidates.csv.gz"),
            (model["inner_fold_assignments"], "Calibration_Roster.csv.gz"),
            (model["window_comparison"], "Smoothing_Comparison.csv"),
            (scan_predictions, "Validation_Spectra.csv"),
            (result["predictions"], "Soil_Predictions.csv"),
        ):
            table.to_csv(stage / file, index=False)
        write_json(stage / "Split.json", {"fingerprint": fingerprint, "record": result["record"]})
        try:
            stage.rename(directory)
        except FileExistsError:
            read_fold(directory, fingerprint, compact=True)
    return selected
