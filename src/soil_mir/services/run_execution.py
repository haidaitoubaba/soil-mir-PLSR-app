from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from soil_mir.general_a_settings import ALGORITHM_VERSION
from soil_mir.io.opus import OPUS_NATIVE

from soil_mir.methods import (
    validation_method_label,
)

from soil_mir.reporting import (
    create_run_directory,
    export_validation_comparison,
    export_validation_result,
    finalize_run_manifest,
    initialize_run_manifest,
    property_folders,
    read_run_manifest,
    record_run_failure,
    record_run_result,
    resume_run_manifest,
    safe_name,
    write_json,
)
from soil_mir.services.calibration import (
    run_validation_analysis,
)
from soil_mir.services.history import (
    load_run_config,
    load_saved_run,
    pending_run_keys,
)
from soil_mir.services.qc_manifest import validate_manifest
from soil_mir.validation import RunCancelled


def _cancelled(
    cancel_event,
) -> bool:
    return bool(
        cancel_event is not None
        and cancel_event.is_set()
    )


def _input_fingerprints(datasets):
    fingerprints = {}
    for prop, dataset in datasets.items():
        digest = hashlib.sha256()
        for key in ("transform", "units", "exclude_co2", "opus_axis_mode", "qc_manifest_id",
                    "scan_names", "sample_ids", "group_labels", "ks_axis_mode"):
            value = getattr(dataset, key, None)
            if isinstance(value, np.ndarray):
                value = value.tolist()
            digest.update(json.dumps([key, value], ensure_ascii=False).encode("utf-8"))
        arrays = [getattr(dataset, k, ()) for k in ("X", "wavenumbers", "y")]
        for spectrum, axis in getattr(dataset, "raw_spectra", ()):
            arrays.extend((spectrum, axis))
        for value in arrays:
            array = np.ascontiguousarray(value, dtype="<f8")
            digest.update(str(array.shape).encode("ascii"))
            digest.update(memoryview(array).cast("B"))
        fingerprints[prop] = digest.hexdigest()
    return fingerprints


def _emit(
    callback,
    progress: float,
    message: str,
) -> None:
    if callback is not None:
        callback(
            max(
                0.0,
                min(
                    float(progress),
                    1.0,
                ),
            ),
            str(message),
        )


def execute_validation_run(
    *,
    datasets: dict,
    properties: list[str],
    methods: list[str],
    settings: dict,
    spectra_dir: str,
    reference_excel: str,
    output_dir: str,
    reference_ranges: dict,
    fallback_exclude_co2: bool,
    resume_run_dir: str | Path | None = None,
    qc_manifest: dict | None = None,
    cancel_event=None,
    progress_callback=None,
) -> dict:
    """Execute a validation run without Streamlit calls.

    Completed property/method artifacts are checkpointed immediately. A cancel
    request stops at a safe boundary and leaves the run resumable.
    """
    run_dir = None
    try:
        if not properties:
            raise ValueError("Select at least one property.")
        if not methods:
            raise ValueError("Select at least one validation method.")
        input_fingerprints = _input_fingerprints(datasets)
        folders = property_folders(properties)
        run_identity = {
            "algorithm_version": ALGORITHM_VERSION, "input_fingerprints": input_fingerprints,
            "properties": properties, "methods": methods, "analysis_settings": settings,
            "reference_ranges": reference_ranges,
            "fallback_exclude_co2": bool(fallback_exclude_co2),
        }
        fold_fingerprint = hashlib.sha256(
            json.dumps(run_identity, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        if resume_run_dir:
            saved = load_run_config(resume_run_dir)
            if saved.get("qc_manifest") != qc_manifest:
                raise ValueError("Resume must reuse the original QC selection.")
            changed = [k for k, value in run_identity.items()
                       if saved.get(k) != json.loads(json.dumps(value))]
            if changed:
                raise ValueError("Start a new General A run. Checkpoint differs in: "
                                 + ", ".join(changed))
        if qc_manifest is not None:
            validate_manifest(qc_manifest, spectra_dir, frozen=True)
            if any(getattr(d, "qc_manifest_id", "") != qc_manifest["manifest_id"]
                   for d in datasets.values()):
                raise ValueError("Preflight datasets do not match the frozen QC selection.")
        if resume_run_dir:
            run_dir = Path(
                resume_run_dir
            )
            manifest = resume_run_manifest(
                run_dir
            )
            results = (
                load_saved_run(manifest)
                if manifest.get("results")
                else {}
            )
        else:
            run_dir = create_run_directory(
                output_dir
            )
            initialize_run_manifest(
                run_dir,
                properties=properties,
                methods=methods,
                spectra_dir=spectra_dir,
                reference_excel=reference_excel,
                **({"qc_manifest_id": qc_manifest["manifest_id"]} if qc_manifest else {}),
            )
            write_json(
                run_dir / "Run_Config.json",
                {
                    **run_identity,
                    "properties": properties,
                    "methods": methods,
                    "spectra_dir": spectra_dir,
                    "reference_excel": (
                        reference_excel
                    ),
                    "output_dir": output_dir,
                    "opus_axis_mode": getattr(
                        next(iter(datasets.values()), None), "opus_axis_mode", OPUS_NATIVE
                    ),
                    "ks_axis_mode": getattr(next(iter(datasets.values()), None),
                                            "ks_axis_mode", None),
                    "analysis_settings": (
                        settings
                    ),
                    "qc_manifest": qc_manifest,
                    "reference_ranges": (
                        reference_ranges
                    ),
                    "fallback_exclude_co2": bool(
                        fallback_exclude_co2
                    ),
                },
            )
            results = {}

        requested_pairs = [
            (
                property_sheet,
                method,
            )
            for property_sheet in properties
            for method in methods
        ]
        pending_pairs = [
            pair
            for pair in requested_pairs
            if (
                f"{pair[0]}::{pair[1]}"
                not in results
            )
        ]

        if not pending_pairs:
            comparison_path = (
                export_validation_comparison(
                    results,
                    run_dir,
                )
                if results
                else ""
            )
            finalize_run_manifest(
                run_dir,
                status="completed",
            )
            return {
                "status": "completed",
                "results": results,
                "run_dir": str(run_dir),
                "comparison_path": (
                    comparison_path
                ),
                "pending": [],
                "message": (
                    "Run already complete."
                ),
            }

        total = len(pending_pairs)
        completed = 0
        failed_count = 0

        for property_sheet in properties:
            property_pending = [
                method
                for method in methods
                if (
                    property_sheet,
                    method,
                )
                in pending_pairs
            ]
            if not property_pending:
                continue

            dataset = datasets[
                property_sheet
            ]
            for method in property_pending:
                if _cancelled(
                    cancel_event
                ):
                    raise RunCancelled(
                        "Validation cancelled by user."
                    )

                _emit(
                    progress_callback,
                    completed / total,
                    (
                        f"{property_sheet} / "
                        f"{validation_method_label(method)}: "
                        "starting nested validation"
                    ),
                )

                def method_progress(
                    step,
                    step_total,
                    message,
                    property_name=property_sheet,
                    method_name=method,
                ):
                    within = (
                        step / step_total
                        if step_total
                        else 0.0
                    )
                    _emit(
                        progress_callback,
                        (
                            completed
                            + within
                        )
                        / total,
                        (
                            f"{property_name} / "
                            f"{validation_method_label(method_name)}: "
                            f"{message}"
                        ),
                    )

                try:
                    result = run_validation_analysis(
                        dataset,
                        method=method,
                        fold_archive_dir=(run_dir / folders[property_sheet] / safe_name(method)
                                          / "General_A_Splits"),
                        fold_fingerprint=hashlib.sha256(json.dumps(
                            [fold_fingerprint, property_sheet, method], ensure_ascii=False
                        ).encode("utf-8")).hexdigest(),
                        **settings,
                        progress_callback=(
                            method_progress
                        ),
                        cancel_event=(
                            cancel_event
                        ),
                    )
                    if _cancelled(
                        cancel_event
                    ):
                        raise RunCancelled(
                            "Validation cancelled by user."
                        )
                    result["property_folder"] = folders[property_sheet]
                    result["artifacts"] = (
                        export_validation_result(
                            result,
                            run_dir,
                        )
                    )
                    record_run_result(
                        run_dir,
                        result,
                        result["artifacts"],
                    )
                    results[
                        f"{property_sheet}::{method}"
                    ] = result
                except RunCancelled:
                    raise
                except Exception as exc:
                    failed_count += 1
                    record_run_failure(
                        run_dir,
                        property_name=(
                            property_sheet
                        ),
                        method=method,
                        error=str(exc),
                    )
                    _emit(
                        progress_callback,
                        completed / total,
                        (
                            f"{property_sheet} / "
                            f"{validation_method_label(method)} "
                            f"failed: {exc}"
                        ),
                    )
                finally:
                    completed += 1

                _emit(
                    progress_callback,
                    completed / total,
                    (
                        f"Finished {completed}/{total} "
                        "pending analysis combination(s)"
                    ),
                )

        manifest = read_run_manifest(
            run_dir
        )
        still_pending = sorted(
            pending_run_keys(
                manifest
            )
        )
        comparison_path = (
            export_validation_comparison(
                results,
                run_dir,
            )
            if results
            else ""
        )

        if not results:
            status = "failed"
            message = (
                "Every selected analysis failed."
            )
        elif still_pending:
            status = (
                "completed_with_errors"
            )
            message = (
                f"{len(still_pending)} analysis "
                "combination(s) remain pending."
            )
        else:
            status = "completed"
            message = "Run complete."

        finalize_run_manifest(
            run_dir,
            status=status,
            error=(
                message
                if status == "failed"
                else ""
            ),
        )
        _emit(
            progress_callback,
            1.0,
            message,
        )
        return {
            "status": status,
            "results": results,
            "run_dir": str(run_dir),
            "comparison_path": (
                comparison_path
            ),
            "pending": still_pending,
            "failed_count": failed_count,
            "message": message,
        }

    except RunCancelled:
        if run_dir is None:
            raise
        manifest = read_run_manifest(
            run_dir
        )
        still_pending = sorted(
            pending_run_keys(
                manifest
            )
        )
        results = (
            load_saved_run(manifest)
            if manifest.get("results")
            else {}
        )
        comparison_path = (
            export_validation_comparison(
                results,
                run_dir,
            )
            if results
            else ""
        )
        finalize_run_manifest(
            run_dir,
            status="cancelled",
            error=(
                "Cancelled by user at a safe checkpoint."
            ),
        )
        _emit(
            progress_callback,
            1.0,
            (
                "Cancellation complete. "
                "Saved results were preserved."
            ),
        )
        return {
            "status": "cancelled",
            "results": results,
            "run_dir": str(run_dir),
            "comparison_path": (
                comparison_path
            ),
            "pending": still_pending,
            "message": (
                "Cancelled by user at a safe checkpoint."
            ),
        }
    except Exception as exc:
        if run_dir is not None:
            try:
                finalize_run_manifest(
                    run_dir,
                    status="failed",
                    error=str(exc),
                )
            except Exception:
                pass
        raise
