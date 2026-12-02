from __future__ import annotations

import hashlib
import json
from collections import Counter
import os
import re
import subprocess
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from soil_mir.plotting import (
    measured_vs_predicted_figure,
    residual_distribution_figure,
    residual_figure,
)
from soil_mir.general_a_settings import is_general_a_version
from soil_mir.regions import (
    build_tolerance_comparison,
)

import joblib
import numpy as np
import pandas as pd


def safe_name(value: str) -> str:
    cleaned = re.sub(
        r"[^A-Za-z0-9._-]+",
        "_",
        str(value).strip(),
    ).strip("_. ")
    if cleaned.partition(".")[0].upper() in {
        "CON", "NUL", "PRN", "AUX", *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }:
        cleaned = "_" + cleaned
    return cleaned or "result"


def property_folders(properties):
    """Assign distinct result directories even on case-insensitive filesystems."""
    names = {name: safe_name(name) for name in properties}
    counts = Counter(slug.casefold() for slug in names.values())
    used = {slug.casefold() for slug in names.values()}
    for name, slug in names.items():
        if counts[slug.casefold()] > 1:
            suffix = hashlib.sha256(name.encode("utf-8")).hexdigest()[:12]
            candidate = f"{slug}_{suffix}"
            while candidate.casefold() in used:
                candidate += "_"
            used.add(candidate.casefold())
            names[name] = candidate
    return names


def create_run_directory(output_base: str | Path) -> Path:
    root = Path(output_base).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    run_dir = root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def write_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            payload,
            indent=2,
            default=_json_default,
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def public_config(cfg: dict) -> dict:
    return {
        key: value
        for key, value in cfg.items()
        if not key.startswith("_")
    }


def reproducibility_metadata() -> dict:
    try:
        software_version = version("soil-mir-app")
    except PackageNotFoundError:
        software_version = "unknown"

    git_commit = (
        os.environ.get("SOIL_MIR_GIT_COMMIT")
        or os.environ.get("CI_COMMIT_SHA")
        or ""
    )
    if not git_commit:
        try:
            completed = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=Path(__file__).resolve().parents[2],
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            git_commit = "unknown"
        else:
            git_commit = completed.stdout.strip() or "unknown"

    return {
        "software_name": "soil-mir-app",
        "software_version": software_version,
        "git_commit": git_commit,
        "created_at": _utc_now(),
    }


def _export_validation_plots(
    result: dict,
    pdf_path: Path,
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    predictions = result["predictions"]
    measured = predictions["Measured"].to_numpy(dtype=float)
    predicted = predictions["Predicted"].to_numpy(dtype=float)
    residual = measured - predicted
    title = f"{result['property']} — {result['method']}"

    with PdfPages(pdf_path) as pdf:
        fig = measured_vs_predicted_figure(
            measured,
            predicted,
            title=(
                f"{title} — measured vs predicted"
            ),
            predicted_label=(
                "Validation predicted"
            ),
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig = residual_figure(
            predicted,
            residual,
            title=(
                f"{title} — residuals"
            ),
            predicted_label=(
                "Validation predicted"
            ),
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig = residual_distribution_figure(
            residual,
            title=(
                f"{title} — residual distribution"
            ),
        )
        pdf.savefig(fig)
        plt.close(fig)


def _general_a_sheets(writer, model):
    for field, title in (("general_a_trials", "General A Candidates"),
                         ("window_comparison", "Smoothing Comparison"),
                         ("inner_fold_assignments", "Calibration Roster")):
        table = model.get(field)
        if isinstance(table, pd.DataFrame):
            table.to_excel(writer, sheet_name=title, index=False)


def _general_a_metadata(model):
    fields = ("algorithm_version", "optimization_rank", "recommended_rank", "selected_rank",
              "requested_max_rank", "effective_max_rank", "rank_limit_reason", "selected_sg_window",
              "sg_windows", "response_transform", "response_transform_parameter", "fold_lambdas",
              "scoring_scale", "scoring_unit", "smoothing_applicable", "grid_step_cm1",
              "selected_regions_cm1", "preprocessing_recipe_id", "preprocessing_recipe_version",
              "preprocessing_origin", "contains_app_extensions", "requested_sg_windows",
              "selected_requested_sg_window")
    return {key: model[key] for key in fields if key in model}


def export_validation_result(
    result: dict,
    run_dir: str | Path,
) -> dict[str, str]:
    run_dir = Path(run_dir)
    target = (
        run_dir
        / result.get("property_folder", safe_name(result["property"]))
        / safe_name(result["method"])
    )
    target.mkdir(parents=True, exist_ok=True)

    stem = (
        f"PLSR_{safe_name(result['method'])}_"
        f"{safe_name(result['property'])}"
    )
    model_path = target / f"{stem}_Final_Model.joblib"
    workbook_path = target / f"{stem}_Results.xlsx"
    plots_path = target / f"{stem}_Plots.pdf"
    metadata_path = target / "Model_Metadata.json"
    config_path = target / "Resolved_Config.json"
    split_path = target / "Split_Info.json"

    metadata = reproducibility_metadata()
    result["final_model"].update(metadata)
    joblib.dump(
        result["final_model"],
        model_path,
        compress=3,
    )

    final_settings = result["final_settings"]
    write_json(
        metadata_path,
        {
            **metadata,
            **_general_a_metadata(result["final_model"]),
            "property": result["property"],
            "units": result["final_model"].get("units", ""),
            "validation_method": result["method"],
            "training_samples": result["final_model"].get(
                "training_sample_count"
            ),
            "training_spectra": result["final_model"].get(
                "training_spectrum_count"
            ),
            "preprocessing": final_settings["Preprocessing"],
            "region": final_settings["Region"],
            "rank": int(final_settings["Rank"]),
        },
    )
    write_json(
        config_path,
        public_config(result["config"]),
    )
    write_json(
        split_path,
        result["split_info"],
    )

    region_windows = pd.DataFrame(
        result["config"].get("_region_windows", [])
    )
    final_selection = pd.DataFrame(
        [final_settings]
    )
    settings = pd.DataFrame(
        [
            {"Setting": key, "Value": str(value)}
            for key, value in public_config(
                result["config"]
            ).items()
        ]
    )
    tolerance_comparison = result.get(
        "tolerance_comparison"
    )
    is_general_a = is_general_a_version(result["final_model"].get("algorithm_version"))
    if not is_general_a and tolerance_comparison is None:
        tolerance_comparison = build_tolerance_comparison(
            result["final_search"],
            float(
                result["config"].get(
                    "rmsecv_tolerance_pct",
                    0.0,
                )
            ),
        )
        result["tolerance_comparison"] = (
            tolerance_comparison
        )

    with pd.ExcelWriter(
        workbook_path,
        engine="openpyxl",
    ) as writer:
        result["summary"].to_excel(
            writer,
            sheet_name="Summary",
            index=False,
        )
        result["folds"].to_excel(
            writer,
            sheet_name="Outer Results",
            index=False,
        )
        result["predictions"].to_excel(
            writer,
            sheet_name="Validation Predictions",
            index=False,
        )
        assignments = result["assignments"]
        assignment_path = None
        if is_general_a and len(assignments) > 100000:
            assignment_path = target / "Split_Assignments.csv.gz"
            assignments.to_csv(assignment_path, index=False)
            assignments = assignments.loc[assignments["Set"] == "Validation"]
        assignments.to_excel(
            writer,
            sheet_name="Split Assignments",
            index=False,
        )
        outer_search = result["optimization_results"]
        if is_general_a and len(outer_search) > 100000:
            outer_search_path = target / "Outer_Rank_Paths.csv.gz"
            outer_search.to_csv(outer_search_path, index=False)
            if "Selected" in outer_search:
                outer_search = outer_search.loc[outer_search["Selected"].eq(True)]
            else:
                outer_search = outer_search.iloc[:0]
        outer_search.to_excel(writer, sheet_name="Optimization Results", index=False)
        result["final_search"].to_excel(
            writer,
            sheet_name="Final Calibration Search",
            index=False,
        )
        final_selection.to_excel(
            writer,
            sheet_name="Final Model Selection",
            index=False,
        )
        if is_general_a:
            _general_a_sheets(writer, result["final_model"])
        else:
            tolerance_comparison.to_excel(writer, sheet_name="Tolerance Comparison", index=False)
        region_windows.to_excel(
            writer,
            sheet_name="Region Windows",
            index=False,
        )
        settings.to_excel(
            writer,
            sheet_name="Resolved Settings",
            index=False,
        )

    _export_validation_plots(
        result,
        plots_path,
    )

    return {
        **({"split_assignments": str(assignment_path)} if assignment_path else {}),
        **({"outer_rank_paths": str(outer_search_path)}
           if is_general_a and len(result["optimization_results"]) > 100000 else {}),
        "directory": str(target),
        "model": str(model_path),
        "workbook": str(workbook_path),
        "plots_pdf": str(plots_path),
        "metadata": str(metadata_path),
        "config": str(config_path),
        "split_info": str(split_path),
    }


def export_final_refit(
    refit: dict,
    run_dir: str | Path,
    *,
    source_validation_tolerance_pct: float,
) -> dict[str, str]:
    """Save a final-only tolerance refit without altering validation artifacts."""
    run_dir = Path(run_dir)
    tolerance = float(
        refit["refit_tolerance_pct"]
    )
    tolerance_slug = (
        f"{tolerance:g}".replace(".", "p")
    )
    target = (
        run_dir
        / safe_name(refit["property"])
        / safe_name(refit["method"])
        / "Final_Refits"
        / f"Tolerance_{tolerance_slug}"
    )
    target.mkdir(
        parents=True,
        exist_ok=True,
    )

    stem = (
        f"PLSR_{safe_name(refit['method'])}_"
        f"{safe_name(refit['property'])}_"
        f"Final_Model_Tolerance_{tolerance_slug}"
    )
    model_path = target / f"{stem}.joblib"
    workbook_path = target / (
        f"{stem}_Selection.xlsx"
    )
    metadata_path = target / "Refit_Metadata.json"
    config_path = target / "Resolved_Config.json"

    metadata = reproducibility_metadata()
    source_tolerance = float(
        source_validation_tolerance_pct
    )
    refit["final_model"].update(
        metadata,
        artifact_role="final_only_refit",
        outer_validation_rerun=False,
        source_validation_tolerance_pct=(
            source_tolerance
        ),
        refit_tolerance_pct=tolerance,
        source_run_id=run_dir.name,
    )
    joblib.dump(
        refit["final_model"],
        model_path,
        compress=3,
    )

    final_settings = refit[
        "final_settings"
    ]
    write_json(
        metadata_path,
        {
            **metadata,
            "artifact_role": (
                "final_only_refit"
            ),
            "property": refit["property"],
            "validation_method": refit[
                "method"
            ],
            "source_run_id": run_dir.name,
            "source_validation_tolerance_pct": (
                source_tolerance
            ),
            "refit_tolerance_pct": tolerance,
            "outer_validation_rerun": False,
            "validation_metrics_note": (
                "Validation metrics remain those of the source run; "
                "they are not metrics for this refit tolerance."
            ),
            "preprocessing": final_settings[
                "Preprocessing"
            ],
            "region": final_settings[
                "Region"
            ],
            "rank": int(
                final_settings["Rank"]
            ),
            "training_samples": refit[
                "final_model"
            ].get(
                "training_sample_count"
            ),
            "training_spectra": refit[
                "final_model"
            ].get(
                "training_spectrum_count"
            ),
        },
    )
    write_json(
        config_path,
        public_config(
            refit["config"]
        ),
    )

    tolerance_comparison = (
        build_tolerance_comparison(
            refit["final_search"],
            tolerance,
        )
    )
    settings = pd.DataFrame(
        [
            {
                "Setting": key,
                "Value": str(value),
            }
            for key, value in public_config(
                refit["config"]
            ).items()
        ]
    )
    final_selection = pd.DataFrame(
        [final_settings]
    )

    with pd.ExcelWriter(
        workbook_path,
        engine="openpyxl",
    ) as writer:
        refit["final_search"].to_excel(
            writer,
            sheet_name=(
                "Final Calibration Search"
            ),
            index=False,
        )
        final_selection.to_excel(
            writer,
            sheet_name=(
                "Final Model Selection"
            ),
            index=False,
        )
        tolerance_comparison.to_excel(
            writer,
            sheet_name=(
                "Tolerance Comparison"
            ),
            index=False,
        )
        settings.to_excel(
            writer,
            sheet_name="Resolved Settings",
            index=False,
        )

    return {
        "directory": str(target),
        "model": str(model_path),
        "workbook": str(workbook_path),
        "metadata": str(metadata_path),
        "config": str(config_path),
    }


def record_final_refit(
    run_dir: str | Path,
    refit: dict,
    artifacts: dict[str, str],
    *,
    source_validation_tolerance_pct: float,
) -> dict:
    """Record a final-only refit separately from validated run results."""
    manifest = read_run_manifest(
        run_dir
    )
    tolerance = float(
        refit["refit_tolerance_pct"]
    )
    final_settings = refit[
        "final_settings"
    ]
    record = {
        "property": refit["property"],
        "method": refit["method"],
        "refit_tolerance_pct": (
            tolerance
        ),
        "source_validation_tolerance_pct": (
            float(
                source_validation_tolerance_pct
            )
        ),
        "outer_validation_rerun": False,
        "created_at": _utc_now(),
        "final_model": {
            "preprocessing": (
                final_settings[
                    "Preprocessing"
                ]
            ),
            "region": final_settings[
                "Region"
            ],
            "rank": int(
                final_settings["Rank"]
            ),
        },
        "artifacts": dict(
            artifacts
        ),
    }
    refits = [
        existing
        for existing in manifest.get(
            "final_refits",
            [],
        )
        if not (
            existing.get("property")
            == refit["property"]
            and existing.get("method")
            == refit["method"]
            and float(
                existing.get(
                    "refit_tolerance_pct",
                    -1,
                )
            )
            == tolerance
        )
    ]
    refits.append(record)
    manifest["final_refits"] = (
        refits
    )
    manifest["updated_at"] = (
        _utc_now()
    )
    write_json(
        Path(run_dir)
        / RUN_MANIFEST_NAME,
        manifest,
    )
    return manifest


def export_validation_comparison(
    results: dict[str, dict],
    run_dir: str | Path,
) -> str:
    rows = []
    for result in results.values():
        summary = result["summary"].set_index("Metric")
        settings = result["final_settings"]
        rows.append(
            {
                "Property": result["property"],
                "Method": result["method"],
                "R2": float(summary.loc["R2", "Value"]),
                "RMSE": float(summary.loc["RMSE", "Value"]),
                "RPIQ": float(summary.loc["RPIQ", "Value"]),
                "Bias": float(summary.loc["Bias", "Value"]),
                "RPD": float(summary["Value"].get("RPD", float("nan"))),
                "MAE": float(summary["Value"].get("MAE", float("nan"))),
                "CCC": float(summary["Value"].get("CCC", float("nan"))),
                "Final Preprocessing": settings["Preprocessing"],
                "Final Region": settings["Region"],
                "Final Rank": int(settings["Rank"]),
                "Validation Samples": int(
                    result["unique_validation_samples"]
                ),
                "Elapsed Seconds": float(
                    result["elapsed_seconds"]
                ),
            }
        )

    path = Path(run_dir) / "Validation_Comparison.xlsx"
    pd.DataFrame(rows).to_excel(
        path,
        index=False,
    )
    return str(path)


RUN_MANIFEST_NAME = "Run_Manifest.json"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def initialize_run_manifest(
    run_dir: str | Path,
    *,
    properties: list[str],
    methods: list[str],
    spectra_dir: str,
    reference_excel: str,
    qc_manifest_id: str = "",
) -> dict:
    run_dir = Path(run_dir)
    manifest = {
        "version": 1,
        "run_id": run_dir.name,
        "created_at": _utc_now(),
        "updated_at": _utc_now(),
        "status": "running",
        "spectra_dir": str(spectra_dir),
        "reference_excel": str(reference_excel),
        "properties": list(properties),
        "methods": list(methods),
        "results": [],
        "failures": [],
        "error": "",
    }
    if qc_manifest_id:
        manifest["qc_manifest_id"] = qc_manifest_id
    write_json(run_dir / RUN_MANIFEST_NAME, manifest)
    return manifest


def read_run_manifest(run_dir: str | Path) -> dict:
    path = Path(run_dir) / RUN_MANIFEST_NAME
    if not path.is_file():
        raise FileNotFoundError(f"Run manifest not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("version") != 1:
        raise ValueError(f"Unsupported run manifest: {path}")
    return payload


def record_run_result(
    run_dir: str | Path,
    result: dict,
    artifacts: dict[str, str],
) -> dict:
    manifest = read_run_manifest(run_dir)
    summary = result["summary"].set_index("Metric")
    final_settings = result["final_settings"]
    record = {
        "property": result["property"],
        "method": result["method"],
        "metrics": {
            metric: float(summary.loc[metric, "Value"])
            for metric in ("R2", "RMSE", "RPIQ", "Bias", "RPD", "MAE", "CCC")
            if metric in summary.index
        },
        "final_model": {
            "preprocessing": final_settings["Preprocessing"],
            "region": final_settings["Region"],
            "rank": int(final_settings["Rank"]),
        },
        "validation_samples": int(result["unique_validation_samples"]),
        "elapsed_seconds": float(result["elapsed_seconds"]),
        "artifacts": dict(artifacts),
    }
    manifest["results"] = [
        existing
        for existing in manifest.get(
            "results",
            [],
        )
        if not (
            existing.get("property")
            == result["property"]
            and existing.get("method")
            == result["method"]
        )
    ]
    manifest["results"].append(record)
    manifest["failures"] = [
        failure
        for failure in manifest.get(
            "failures",
            [],
        )
        if not (
            failure.get("property")
            == result["property"]
            and failure.get("method")
            == result["method"]
        )
    ]
    manifest["updated_at"] = _utc_now()
    write_json(Path(run_dir) / RUN_MANIFEST_NAME, manifest)
    return manifest


def record_run_failure(
    run_dir: str | Path,
    *,
    property_name: str,
    method: str,
    error: str,
) -> dict:
    manifest = read_run_manifest(run_dir)
    failures = [
        failure
        for failure in manifest.setdefault(
            "failures",
            [],
        )
        if not (
            failure.get("property")
            == str(property_name)
            and failure.get("method")
            == str(method)
        )
    ]
    failures.append(
        {
            "property": str(property_name),
            "method": str(method),
            "error": str(error),
            "recorded_at": _utc_now(),
        }
    )
    manifest["failures"] = failures
    manifest["updated_at"] = _utc_now()
    write_json(Path(run_dir) / RUN_MANIFEST_NAME, manifest)
    return manifest


def resume_run_manifest(
    run_dir: str | Path,
) -> dict:
    """Mark an existing incomplete run active again without deleting checkpoints."""
    manifest = read_run_manifest(run_dir)
    manifest["status"] = "running"
    manifest["error"] = ""
    manifest["updated_at"] = _utc_now()
    manifest.pop("finished_at", None)
    write_json(
        Path(run_dir) / RUN_MANIFEST_NAME,
        manifest,
    )
    return manifest


def finalize_run_manifest(
    run_dir: str | Path,
    *,
    status: str,
    error: str = "",
) -> dict:
    valid_statuses = {
        "completed",
        "completed_with_errors",
        "failed",
        "cancelled",
    }
    if status not in valid_statuses:
        raise ValueError(
            "Run status must be completed, completed_with_errors, "
            "failed, or cancelled."
        )
    manifest = read_run_manifest(run_dir)
    manifest["status"] = status
    manifest["error"] = str(error)
    manifest["updated_at"] = _utc_now()
    manifest["finished_at"] = _utc_now()
    write_json(Path(run_dir) / RUN_MANIFEST_NAME, manifest)
    return manifest


def list_run_history(output_base: str | Path) -> list[dict]:
    root = Path(output_base).expanduser()
    if not root.is_dir():
        return []

    history = []
    for run_dir in root.iterdir():
        if not run_dir.is_dir() or run_dir.name.startswith("."):
            continue
        path = run_dir / RUN_MANIFEST_NAME
        if not path.is_file():
            continue
        try:
            manifest = read_run_manifest(run_dir)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        manifest = dict(manifest)
        manifest["run_dir"] = str(run_dir)
        manifest["result_count"] = len(manifest.get("results", []))
        history.append(manifest)

    return sorted(
        history,
        key=lambda item: item.get("created_at", ""),
        reverse=True,
    )
