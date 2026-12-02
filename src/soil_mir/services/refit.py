"""Refit a selected run with General A while retaining the original validation results."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import joblib
import numpy as np
import pandas as pd

from soil_mir.general_a_settings import ALGORITHM_VERSION, is_general_a_version
from soil_mir.io.opus import OPUS_LEGACY
from soil_mir.reporting import (
    RUN_MANIFEST_NAME,
    _general_a_metadata,
    _general_a_sheets,
    public_config,
    read_run_manifest,
    safe_name,
    write_json,
)
from soil_mir.services.calibration import load_calibration_dataset, refit_final_model_only
from soil_mir.services.history import load_run_config
from soil_mir.services.qc_manifest import digest_file


def refit_saved_run_rank(
    run_dir,
    *,
    property_name,
    method,
    saved_rank=None,
    fixed_regions_cm1=None,
    fixed_preprocessing=None,
    excluded_scans=(),
    reason="",
):
    run_dir = Path(run_dir).expanduser()
    config = load_run_config(run_dir)
    if property_name not in config["properties"] or method not in config["methods"]:
        raise ValueError("The selected property and validation method must belong to this run.")
    settings = dict(config["analysis_settings"])
    bounds = (config.get("reference_ranges") or {}).get(property_name, {})
    dataset = load_calibration_dataset(
        config["spectra_dir"],
        config["reference_excel"],
        property_name,
        wn_min=settings["wn_min"],
        wn_max=settings["wn_max"],
        fallback_exclude_co2=config.get("fallback_exclude_co2", False),
        cache_root=Path(config.get("output_dir") or run_dir.parent) / ".soil_mir_cache",
        ref_min=bounds.get("min"),
        ref_max=bounds.get("max"),
        opus_axis_mode=config.get("opus_axis_mode", OPUS_LEGACY),
        qc_manifest=config.get("qc_manifest"),
        ks_axis_mode=config.get("ks_axis_mode"),
    )
    original_names = dataset.scan_names
    previous = next(
        (
            r
            for r in read_run_manifest(run_dir).get("results", [])
            if r.get("property") == property_name and r.get("method") == method
        ),
        {},
    )
    previous_selection = dict(previous.get("final_model") or {})
    if is_general_a_version(config.get("algorithm_version")):
        from soil_mir.services.run_execution import _input_fingerprints

        saved = config.get("input_fingerprints", {}).get(property_name)
        if saved != _input_fingerprints({property_name: dataset})[property_name]:
            raise ValueError("The original calibration inputs have changed. Start a new run.")
    excluded = set(excluded_scans)
    if excluded:
        missing = excluded.difference(original_names)
        if missing:
            raise ValueError("Unknown calibration scans: " + ", ".join(sorted(missing)))
        keep = np.asarray([n not in excluded for n in original_names])
        samples = dataset.sample_ids[keep]
        groups = dataset.group_labels[keep]
        known = groups != ""
        missing_samples = len(np.unique(samples[~known]))
        dataset = replace(
            dataset,
            X=dataset.X[keep],
            y=dataset.y[keep],
            sample_ids=samples,
            group_labels=groups,
            scan_names=tuple(n for n in original_names if n not in excluded),
            raw_spectra=tuple(row for row, k in zip(dataset.raw_spectra, keep) if k),
            rows=int(keep.sum()),
            unique_samples=len(np.unique(samples)),
            group_count=len(np.unique(groups[known])),
            missing_group_samples=missing_samples,
            group_labels_complete=bool(len(samples) and not missing_samples),
        )
    settings.setdefault("ks_sg_window", settings.get("sg_window", 11))
    settings.setdefault("ks_sg_polyorder", settings.get("sg_polyorder", 2))
    refit = refit_final_model_only(
        dataset,
        method=method,
        saved_rank=saved_rank,
        fixed_regions_cm1=fixed_regions_cm1,
        fixed_preprocessing=fixed_preprocessing,
        **settings,
    )
    model = refit["final_model"]
    model.update(
        source_run_id=run_dir.name,
        prior_model_selection=previous_selection,
        prior_calibration_scans=list(original_names),
        excluded_scans=sorted(excluded),
        adjustment_reason=reason,
    )
    timestamp = datetime.now(timezone.utc)
    refit_id = f"Rank_{model['selected_rank']}_{timestamp:%Y%m%d_%H%M%S_%f}"
    original_dir = previous.get("artifacts", {}).get("directory")
    method_dir = (Path(original_dir) if original_dir
                  else run_dir / safe_name(property_name) / safe_name(method))
    parent = method_dir / "Final_Refits"
    parent.mkdir(parents=True, exist_ok=True)
    target = parent / refit_id
    names = {
        "model": "Final_Model.joblib",
        "workbook": "Selection.xlsx",
        "metadata": "Refit_Metadata.json",
        "config": "Resolved_Config.json",
    }
    metadata = dict(
        _general_a_metadata(model),
        source_run_id=run_dir.name,
        prior_model_selection=previous_selection,
        outer_validation_rerun=False,
        adjustment_reason=reason,
        excluded_scans=sorted(excluded),
        prior_calibration_scans=list(original_names),
        calibration_scans=list(dataset.scan_names),
        preprocessing=model["selected_preprocessing"],
        region=model["selected_region"],
        rank=model["selected_rank"],
    )
    with TemporaryDirectory(dir=parent) as directory:
        stage = Path(directory) / refit_id
        stage.mkdir()
        joblib.dump(model, stage / names["model"], compress=3)
        model_sha256 = digest_file(stage / names["model"])
        metadata["model_sha256"] = model_sha256
        write_json(stage / names["metadata"], metadata)
        write_json(stage / names["config"], public_config(refit["config"]))
        with pd.ExcelWriter(stage / names["workbook"], engine="openpyxl") as writer:
            _general_a_sheets(writer, model)
            refit["final_search"].to_excel(
                writer, sheet_name="Final Calibration Search", index=False
            )
        stage.rename(target)
    artifacts = {k: str(target / v) for k, v in names.items()}
    artifacts["directory"] = str(target)
    manifest = read_run_manifest(run_dir)
    record = dict(
        property=property_name,
        method=method,
        final_model=metadata,
        algorithm_version=ALGORITHM_VERSION,
        refit_saved_rank=model["selected_rank"],
        model_sha256=model_sha256,
        created_at=timestamp.isoformat(),
        artifacts=artifacts,
        outer_validation_rerun=False,
    )
    manifest.setdefault("final_refits", []).append(record)
    manifest["updated_at"] = timestamp.isoformat()
    write_json(run_dir / RUN_MANIFEST_NAME, manifest)
    refit["artifacts"] = artifacts
    return refit


def refit_saved_run_tolerance(run_dir, *, property_name, method, tolerance_pct):
    """Compatibility entry for old callers. Every fresh fit uses the current optimizer."""
    warnings.warn(
        "General A replaces the historical tolerance setting for new fits.",
        FutureWarning,
        stacklevel=2,
    )
    return refit_saved_run_rank(run_dir, property_name=property_name, method=method)
