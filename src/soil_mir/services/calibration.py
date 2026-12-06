from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from soil_mir.config import ColumnConfig
from soil_mir.general_a_settings import (
    ALGORITHM_VERSION,
    split_design_config,
    uses_window,
    validate_training_options,
    window_spans,
)
from soil_mir.io.spectra import load_spectra_cached
from soil_mir.io.scan_sources import reference_keys
from soil_mir.io.opus import OPUS_NATIVE, align_spectral_library
from soil_mir.io.reference import (
    load_property_metadata,
    read_property_sheet,
)
from soil_mir.modeling import fit_calibration_model
from soil_mir.services.qc_manifest import (
    check_retained_counts, filter_reference, validate_manifest,
)
from soil_mir.transforms import apply_transform
from soil_mir.validation import (
    numerical_thread_context,
    outer_splits,
    run_validation,
)


@dataclass(frozen=True)
class CalibrationDataset:
    X: np.ndarray
    y: np.ndarray
    sample_ids: np.ndarray
    group_labels: np.ndarray
    wavenumbers: np.ndarray
    property_name: str
    units: str
    transform: str
    exclude_co2: bool
    rows: int
    unique_samples: int
    reference_filter_min: float | None = None
    reference_filter_max: float | None = None
    excluded_reference_rows: int = 0
    excluded_reference_samples: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    cache_path: str = ""
    raw_wavenumber_min: float | None = None
    raw_wavenumber_max: float | None = None
    shared_wavenumber_min: float | None = None
    shared_wavenumber_max: float | None = None
    alignment_reference_points: int = 0
    shared_spectral_points: int = 0
    endpoint_trimmed_points: int = 0
    group_column_present: bool = False
    group_labels_complete: bool = False
    group_count: int = 0
    missing_group_samples: int = 0
    opus_axis_mode: str = OPUS_NATIVE
    qc_manifest_id: str = ""
    excluded_qc_rows: int = 0
    scan_names: tuple[str, ...] = ()
    raw_spectra: tuple = ()
    ks_axis_mode: str | None = None


def source_format(names) -> str:
    """Name the spectral file format behind a model; opus_axis_mode applies to OPUS only."""
    formats = set()
    for name in names:
        suffix = Path(str(name).partition("::")[0]).suffix.lower()
        formats.add("perkinelmer_sp" if suffix == ".sp" else "csv" if suffix == ".csv"
                    else "bruker_opus")
    if not formats:
        return "unknown"
    return formats.pop() if len(formats) == 1 else "mixed"


def _normalise_group_labels(
    frame: pd.DataFrame,
    columns: ColumnConfig,
) -> tuple[np.ndarray, bool, bool, int, int]:
    """Keep all reference rows while normalising optional group metadata."""
    if columns.group not in frame.columns:
        return (
            np.full(len(frame), "", dtype=object),
            False,
            False,
            0,
            int(frame[columns.sample_id].nunique()),
        )

    labels = (
        frame[columns.group]
        .where(frame[columns.group].notna(), "")
        .astype(str)
        .str.strip()
        .copy()
    )
    samples = frame[columns.sample_id].astype(str)

    for sample in samples.unique():
        sample_mask = samples == sample
        known = labels.loc[
            sample_mask & (labels != "")
        ].unique()
        if len(known) > 1:
            raise ValueError(
                f"Sample {sample!r} has conflicting Group values."
            )
        if len(known) == 1:
            labels.loc[
                sample_mask & (labels == "")
            ] = known[0]

    missing_sample_mask = (
        pd.DataFrame(
            {
                "Sample": samples,
                "Group": labels,
            }
        )
        .groupby("Sample")["Group"]
        .first()
        .eq("")
    )
    missing_group_samples = int(
        missing_sample_mask.sum()
    )
    complete = bool(
        missing_group_samples == 0
        and len(labels) > 0
    )
    group_count = int(
        labels[labels != ""].nunique()
    )
    return (
        labels.to_numpy(dtype=object),
        True,
        complete,
        group_count,
        missing_group_samples,
    )


def load_calibration_dataset(
    spectra_dir: str | Path,
    reference_excel: str | Path,
    property_sheet: str,
    wn_min: float,
    wn_max: float,
    fallback_exclude_co2: bool,
    co2_min: float = 2300.0,
    co2_max: float = 2400.0,
    cache_root: str | Path | None = None,
    ref_min: float | None = None,
    ref_max: float | None = None,
    *,
    opus_axis_mode: str = OPUS_NATIVE,
    ks_axis_mode: str | None = None,
    qc_manifest: dict | None = None,
) -> CalibrationDataset:
    if not np.isfinite([wn_min, wn_max]).all() or wn_min >= wn_max:
        raise ValueError("The spectral minimum must be below the maximum and both must be finite.")
    columns = ColumnConfig()
    frame = read_property_sheet(
        reference_excel,
        property_sheet,
        columns,
    )
    required = [
        columns.sample_id,
        columns.reference_value,
        columns.reference_file,
    ]
    frame = frame.dropna(subset=required).copy()
    if frame.empty:
        raise ValueError(
            f"{property_sheet} has no complete reference rows."
        )

    filenames = frame[columns.reference_file].astype(str)
    resolved = reference_keys(spectra_dir, filenames)
    frame[columns.reference_file] = filenames.map(resolved)

    excluded_qc_rows = 0
    if qc_manifest is not None:
        if opus_axis_mode != OPUS_NATIVE:
            raise ValueError("QC requires the native OPUS axis mode.")
        validate_manifest(qc_manifest, spectra_dir, frozen=True)
        frame, excluded_qc_rows = filter_reference(frame, columns, qc_manifest)

    if ref_min is not None:
        ref_min = float(ref_min)
        if not np.isfinite(ref_min):
            raise ValueError("ref_min must be finite or None.")
    if ref_max is not None:
        ref_max = float(ref_max)
        if not np.isfinite(ref_max):
            raise ValueError("ref_max must be finite or None.")
    if (
        ref_min is not None
        and ref_max is not None
        and ref_min > ref_max
    ):
        raise ValueError("ref_min must not exceed ref_max.")

    reference_values = frame[
        columns.reference_value
    ].to_numpy(dtype=float)
    include = np.ones(len(frame), dtype=bool)
    if ref_min is not None:
        include &= reference_values >= ref_min
    if ref_max is not None:
        include &= reference_values <= ref_max

    excluded = frame.loc[~include]
    excluded_reference_rows = int((~include).sum())
    excluded_reference_samples = int(
        excluded[columns.sample_id].nunique()
    )
    frame = frame.loc[include].copy()

    if frame.empty:
        raise ValueError(
            f"{property_sheet} has no rows inside the selected "
            "reference-value range."
        )

    metadata = load_property_metadata(reference_excel)
    property_metadata = metadata.get(property_sheet, {})
    transform = str(property_metadata.get("transform", "none"))
    units = str(property_metadata.get("units", ""))
    metadata_exclude = property_metadata.get("exclude_co2")
    exclude_co2 = (
        fallback_exclude_co2
        if metadata_exclude is None
        else bool(metadata_exclude)
    )

    if qc_manifest is not None:
        check_retained_counts(frame, columns, qc_manifest)

    filenames = frame[columns.reference_file].astype(str).tolist()
    spectra_by_name, cache_stats = load_spectra_cached(
        spectra_dir,
        filenames,
        cache_root=cache_root,
        **({"opus_axis_mode": opus_axis_mode} if opus_axis_mode != OPUS_NATIVE else {}),
        **({"content_hashes": {f["filename"]: f["sha256"] for f in qc_manifest["files"]},
            "require_absorbance": True} if qc_manifest else {}),
    )

    design_mode = ks_axis_mode or opus_axis_mode
    design_spectra = spectra_by_name
    if design_mode != opus_axis_mode:
        design_spectra, _ = load_spectra_cached(
            spectra_dir, filenames, cache_root=cache_root, opus_axis_mode=design_mode,
            **({"content_hashes": {f["filename"]: f["sha256"] for f in qc_manifest["files"]},
                "require_absorbance": True} if qc_manifest else {}),
        )
    raw_spectra = {
        name: values
        for name, (values, _axis) in design_spectra.items()
    }
    raw_axes = {
        name: axis
        for name, (_values, axis) in design_spectra.items()
    }
    axis_lengths = [
        len(axis)
        for axis in raw_axes.values()
    ]
    alignment_reference_points = Counter(
        axis_lengths
    ).most_common(1)[0][0]
    raw_wavenumber_min = min(
        float(np.min(axis))
        for axis in raw_axes.values()
    )
    raw_wavenumber_max = max(
        float(np.max(axis))
        for axis in raw_axes.values()
    )

    aligned_spectra, target_axis = align_spectral_library(
        raw_spectra,
        raw_axes,
    )
    shared_spectral_points = int(
        len(target_axis)
    )
    endpoint_trimmed_points = int(
        alignment_reference_points
        - shared_spectral_points
    )
    matrices = [
        aligned_spectra[filename]
        for filename in filenames
    ]

    if not matrices:
        raise ValueError("No spectra could be loaded.")

    X = np.vstack(matrices)
    y = frame[columns.reference_value].to_numpy(dtype=float)
    sample_ids = frame[columns.sample_id].astype(str).to_numpy()
    (
        group_labels,
        group_column_present,
        group_labels_complete,
        group_count,
        missing_group_samples,
    ) = _normalise_group_labels(
        frame,
        columns,
    )

    mask = (
        (target_axis >= wn_min)
        & (target_axis <= wn_max)
    )
    if exclude_co2:
        mask &= ~(
            (target_axis >= co2_min)
            & (target_axis <= co2_max)
        )
    if mask.sum() < 11:
        raise ValueError(
            "The retained spectral range is too short."
        )

    return CalibrationDataset(
        X=X[:, mask],
        y=y,
        sample_ids=sample_ids,
        group_labels=group_labels,
        wavenumbers=target_axis[mask],
        scan_names=tuple(filenames),
        raw_spectra=tuple(spectra_by_name[name] for name in filenames),
        ks_axis_mode=design_mode,
        property_name=property_sheet,
        opus_axis_mode=opus_axis_mode,
        units=units,
        transform=transform,
        exclude_co2=exclude_co2,
        rows=len(frame),
        unique_samples=int(pd.Series(sample_ids).nunique()),
        reference_filter_min=ref_min,
        reference_filter_max=ref_max,
        qc_manifest_id=qc_manifest["manifest_id"] if qc_manifest else "",
        excluded_qc_rows=excluded_qc_rows,
        excluded_reference_rows=excluded_reference_rows,
        excluded_reference_samples=excluded_reference_samples,
        cache_hits=cache_stats.hits,
        cache_misses=cache_stats.misses,
        cache_path=(
            str(cache_stats.cache_path)
            if cache_stats.cache_path is not None
            else ""
        ),
        raw_wavenumber_min=raw_wavenumber_min,
        raw_wavenumber_max=raw_wavenumber_max,
        shared_wavenumber_min=float(
            np.min(target_axis)
        ),
        shared_wavenumber_max=float(
            np.max(target_axis)
        ),
        alignment_reference_points=(
            alignment_reference_points
        ),
        shared_spectral_points=(
            shared_spectral_points
        ),
        endpoint_trimmed_points=(
            endpoint_trimmed_points
        ),
        group_column_present=(
            group_column_present
        ),
        group_labels_complete=(
            group_labels_complete
        ),
        group_count=group_count,
        missing_group_samples=(
            missing_group_samples
        ),
    )


def _general_a_dataset_config(dataset, cfg, sg_windows, ks_sg_window, ks_sg_polyorder):
    cfg = dict(cfg, sg_windows=sg_windows or [])
    validate_training_options(cfg)
    active = cfg.get("preprocessing_methods")
    windowed = active is None or any(uses_window(m) for m in active)
    if cfg.get("fixed_preprocessing") is not None:
        windowed |= uses_window(cfg["fixed_preprocessing"])
    candidates = list(dict.fromkeys([cfg["sg_window"], *(sg_windows or ())])) if windowed else []
    cfg = dict(cfg, algorithm_version=ALGORITHM_VERSION, region_search_n_windows=10,
               sg_windows=candidates,
               ks_sg_window=ks_sg_window,
               ks_sg_polyorder=ks_sg_polyorder)
    cfg.pop("rmsecv_tolerance_pct", None)
    if dataset.scan_names:
        cfg["_scan_names"] = dataset.scan_names
    if dataset.raw_spectra:
        cfg["_raw_spectra"] = dataset.raw_spectra
    cfg["ks_axis_mode"] = dataset.ks_axis_mode or dataset.opus_axis_mode
    return split_design_config(cfg, dataset.wavenumbers)


def run_validation_analysis(
    dataset: CalibrationDataset,
    *,
    method: str,
    max_rank: int,
    region_search_n_windows: int = 10,
    rmsecv_tolerance_pct: float = 0.0,
    sg_window: int,
    sg_polyorder: int,
    random_seed: int,
    internal_cv_folds: int,
    outer_cv_folds: int,
    n_repeats: int,
    validation_fraction: float,
    ks_representation: str,
    ks_pca_variance: float,
    wn_min: float,
    wn_max: float,
    preprocessing_methods: list[str] | tuple[str, ...] | None = None,
    sg_windows: list[int] | None = None,
    ks_sg_window: int = 11,
    ks_sg_polyorder: int = 2,
    outer_n_jobs: int = 1,
    inner_thread_limit: int | None = 1,
    use_group_stratification: bool = True,
    progress_callback=None,
    cancel_event=None,
    fold_archive_dir=None,
    fold_fingerprint=None,
) -> dict:
    cfg = {
        "wn_min": float(wn_min),
        "wn_max": float(wn_max),
        "opus_axis_mode": dataset.opus_axis_mode,
        "exclude_co2": dataset.exclude_co2,
        "co2_exclude_min": 2300.0,
        "co2_exclude_max": 2400.0,
        "sg_window": sg_window,
        "sg_polyorder": sg_polyorder,
        **(
            {"preprocessing_methods": list(preprocessing_methods)}
            if preprocessing_methods is not None
            else {}
        ),
        "max_rank": int(max_rank),
        "region_search_n_windows": int(region_search_n_windows),
        "rmsecv_tolerance_pct": float(rmsecv_tolerance_pct),
        "outlier_max_pct": 0.0,
        "random_seed": int(random_seed),
        "internal_cv_folds": int(internal_cv_folds),
        "outer_cv_folds": int(outer_cv_folds),
        "n_repeats": int(n_repeats),
        "validation_fraction": float(validation_fraction),
        "ks_representation": ks_representation,
        "ks_pca_variance": float(ks_pca_variance),
        "outer_n_jobs": int(outer_n_jobs),
        "inner_thread_limit": (
            None
            if inner_thread_limit is None
            else int(inner_thread_limit)
        ),
        "use_group_stratification": bool(
            use_group_stratification
        ),
        "method": method,
        "property_name": dataset.property_name,
        "units": dataset.units,
        "transform": dataset.transform,
        "ref_min": dataset.reference_filter_min,
        "ref_max": dataset.reference_filter_max,
        "qc_manifest_id": dataset.qc_manifest_id,
        "excluded_qc_rows": dataset.excluded_qc_rows,
        "excluded_reference_rows": dataset.excluded_reference_rows,
        "excluded_reference_samples": dataset.excluded_reference_samples,
        "model_role": "final_all_samples",
        "group_column_present": dataset.group_column_present,
        "group_labels_complete": dataset.group_labels_complete,
        "group_count": dataset.group_count,
        "missing_group_samples": dataset.missing_group_samples,
    }
    cfg = _general_a_dataset_config(dataset, cfg, sg_windows, ks_sg_window, ks_sg_polyorder)

    if fold_archive_dir:
        if not fold_fingerprint:
            raise ValueError("A persisted fold needs its input and settings fingerprint.")
        cfg.update(_fold_archive_dir=str(fold_archive_dir), _fold_fingerprint=fold_fingerprint)
    result = run_validation(
        dataset.X,
        dataset.y,
        dataset.sample_ids,
        dataset.group_labels,
        dataset.wavenumbers,
        cfg,
        progress_callback=progress_callback,
        cancel_event=cancel_event,
    )
    result["final_model"]["source_format"] = source_format(dataset.scan_names)
    result.update(
        {
            "property": dataset.property_name,
            "method": method,
            "dataset": dataset,
            "config": cfg,
        }
    )
    return result


def refit_final_model_only(
    dataset: CalibrationDataset,
    *,
    method: str,
    max_rank: int,
    region_search_n_windows: int = 10,
    rmsecv_tolerance_pct: float = 0.0,
    sg_window: int,
    sg_polyorder: int,
    random_seed: int,
    internal_cv_folds: int,
    outer_cv_folds: int,
    n_repeats: int,
    validation_fraction: float,
    ks_representation: str,
    ks_pca_variance: float,
    wn_min: float,
    wn_max: float,
    preprocessing_methods: list[str] | tuple[str, ...] | None = None,
    sg_windows: list[int] | None = None,
    saved_rank: int | None = None,
    fixed_regions_cm1=None,
    fixed_preprocessing=None,
    ks_sg_window: int = 11,
    ks_sg_polyorder: int = 2,
    outer_n_jobs: int = 1,
    inner_thread_limit: int | None = 1,
    use_group_stratification: bool = True,
) -> dict:
    """Independently optimize the final calibration and optionally save an evaluated rank."""
    cfg = {
        "wn_min": float(wn_min),
        "wn_max": float(wn_max),
        "opus_axis_mode": dataset.opus_axis_mode,
        "exclude_co2": dataset.exclude_co2,
        "co2_exclude_min": 2300.0,
        "co2_exclude_max": 2400.0,
        "sg_window": sg_window,
        "sg_polyorder": sg_polyorder,
        **(
            {"preprocessing_methods": list(preprocessing_methods)}
            if preprocessing_methods is not None
            else {}
        ),
        "max_rank": int(max_rank),
        "region_search_n_windows": int(
            region_search_n_windows
        ),
        "rmsecv_tolerance_pct": float(
            rmsecv_tolerance_pct
        ),
        "outlier_max_pct": 0.0,
        "random_seed": int(random_seed),
        "internal_cv_folds": int(
            internal_cv_folds
        ),
        "outer_cv_folds": int(
            outer_cv_folds
        ),
        "n_repeats": int(n_repeats),
        "validation_fraction": float(
            validation_fraction
        ),
        "ks_representation": str(
            ks_representation
        ),
        "ks_pca_variance": float(
            ks_pca_variance
        ),
        "outer_n_jobs": int(
            outer_n_jobs
        ),
        "inner_thread_limit": (
            None
            if inner_thread_limit is None
            else int(inner_thread_limit)
        ),
        "use_group_stratification": bool(
            use_group_stratification
        ),
        "method": str(method),
        "property_name": dataset.property_name,
        "units": dataset.units,
        "transform": dataset.transform,
        "ref_min": dataset.reference_filter_min,
        "ref_max": dataset.reference_filter_max,
        "qc_manifest_id": dataset.qc_manifest_id,
        "excluded_qc_rows": dataset.excluded_qc_rows,
        "excluded_reference_rows": (
            dataset.excluded_reference_rows
        ),
        "excluded_reference_samples": (
            dataset.excluded_reference_samples
        ),
        "model_role": "final_all_samples",
        "group_column_present": dataset.group_column_present,
        "group_labels_complete": dataset.group_labels_complete,
        "group_count": dataset.group_count,
        "missing_group_samples": dataset.missing_group_samples,
    }
    if saved_rank is not None:
        cfg["saved_rank"] = saved_rank
    if fixed_regions_cm1 is not None:
        cfg["fixed_regions_cm1"] = fixed_regions_cm1
    if fixed_preprocessing is not None:
        cfg["fixed_preprocessing"] = fixed_preprocessing
    cfg = _general_a_dataset_config(dataset, cfg, sg_windows, ks_sg_window, ks_sg_polyorder)

    with numerical_thread_context(cfg):
        (
            final_model,
            final_settings,
            removed_samples,
            final_search,
        ) = fit_calibration_model(
            dataset.X,
            dataset.y,
            dataset.sample_ids,
            dataset.wavenumbers,
            cfg,
            dataset.group_labels,
        )

    final_model.update(
        artifact_role="final_only_refit",
        outer_validation_rerun=False,
        refit_saved_rank=final_model.get("selected_rank"),
        source_format=source_format(dataset.scan_names),
    )
    return {
        "property": dataset.property_name,
        "method": str(method),
        "final_model": final_model,
        "final_settings": final_settings,
        "final_search": final_search,
        "removed_samples": list(
            removed_samples
        ),
        "config": cfg,
        "dataset": dataset,
        "refit_saved_rank": final_model.get("selected_rank"),
        "outer_validation_rerun": False,
    }


def preflight_validation_methods(
    dataset: CalibrationDataset,
    *,
    methods: list[str],
    max_rank: int,
    region_search_n_windows: int = 10,
    rmsecv_tolerance_pct: float = 0.0,
    sg_window: int,
    sg_polyorder: int,
    random_seed: int,
    internal_cv_folds: int,
    outer_cv_folds: int,
    n_repeats: int,
    validation_fraction: float,
    ks_representation: str,
    ks_pca_variance: float,
    wn_min: float,
    wn_max: float,
    preprocessing_methods: list[str] | tuple[str, ...] | None = None,
    sg_windows: list[int] | None = None,
    ks_sg_window: int = 11,
    ks_sg_polyorder: int = 2,
    outer_n_jobs: int = 1,
    inner_thread_limit: int | None = 1,
    use_group_stratification: bool = True,
) -> pd.DataFrame:
    if not methods:
        raise ValueError("Select at least one validation method.")
    values = np.asarray(dataset.y, dtype=float)
    transform = dataset.transform.strip().lower()
    if not np.isfinite(values).all():
        raise ValueError("Reference values must be finite.")
    if transform == "boxcox" and np.any(values <= 0):
        raise ValueError("boxcox requires all reference values > 0 (no zeros)")
    if transform not in ("boxcox", "yeojohnson"):
        apply_transform(values, transform)
    if dataset.raw_spectra:
        # Same coarsest calibration spacing used by common_calibration_axis.
        spacing = max(abs(a[-1] - a[0]) / (len(a) - 1) for _, a in dataset.raw_spectra)
    else:
        spacing = float(np.median(np.abs(np.diff(dataset.wavenumbers))))
    records = []

    for method in methods:
        group_request = (
            "Required"
            if method == "logo"
            else (
                "Yes"
                if (
                    method in ("kfold", "monte_carlo")
                    and use_group_stratification
                )
                else "No"
            )
        )
        cfg = {
            "wn_min": float(wn_min),
            "wn_max": float(wn_max),
            "opus_axis_mode": dataset.opus_axis_mode,
            "exclude_co2": dataset.exclude_co2,
            "co2_exclude_min": 2300.0,
            "co2_exclude_max": 2400.0,
            "sg_window": sg_window,
            "sg_polyorder": sg_polyorder,
            **(
                {"preprocessing_methods": list(preprocessing_methods)}
                if preprocessing_methods is not None
                else {}
            ),
            "max_rank": int(max_rank),
            "region_search_n_windows": int(
                region_search_n_windows
            ),
            "rmsecv_tolerance_pct": float(
                rmsecv_tolerance_pct
            ),
            "outlier_max_pct": 0.0,
            "random_seed": int(random_seed),
            "internal_cv_folds": int(
                internal_cv_folds
            ),
            "outer_cv_folds": int(
                outer_cv_folds
            ),
            "n_repeats": int(n_repeats),
            "validation_fraction": float(
                validation_fraction
            ),
            "ks_representation": ks_representation,
            "ks_pca_variance": float(
                ks_pca_variance
            ),
            "outer_n_jobs": int(
                outer_n_jobs
            ),
            "inner_thread_limit": (
                None
                if inner_thread_limit is None
                else int(
                    inner_thread_limit
                )
            ),
            "method": method,
            "property_name": dataset.property_name,
            "units": dataset.units,
            "transform": dataset.transform,
            "ref_min": dataset.reference_filter_min,
            "ref_max": dataset.reference_filter_max,
            "qc_manifest_id": dataset.qc_manifest_id,
            "excluded_qc_rows": dataset.excluded_qc_rows,
            "excluded_reference_rows": dataset.excluded_reference_rows,
            "excluded_reference_samples": dataset.excluded_reference_samples,
            "model_role": "final_all_samples",
            "use_group_stratification": bool(
                use_group_stratification
            ),
        "group_column_present": dataset.group_column_present,
        "group_labels_complete": dataset.group_labels_complete,
        "group_count": dataset.group_count,
        "missing_group_samples": dataset.missing_group_samples,
        }

        try:
            cfg = _general_a_dataset_config(dataset, cfg, sg_windows, ks_sg_window, ks_sg_polyorder)
            splits, split_info = outer_splits(
                dataset.X,
                dataset.sample_ids,
                dataset.group_labels,
                cfg,
            )
        except Exception as exc:
            records.append(
                {
                    "Property": dataset.property_name,
                    "Method": method,
                    "Status": "Fail",
                    "Samples": dataset.unique_samples,
                    "Groups": dataset.group_count,
                    "Group data": (
                        "Complete"
                        if dataset.group_labels_complete
                        else (
                            "Partial"
                            if dataset.group_column_present
                            else "Not provided"
                        )
                    ),
                    "Group stratification requested": group_request,
                    "Outer Group stratification used": "No",
                    "Inner Group stratification used": "No",
                    "Outer splits": 0,
                    "Details": str(exc),
                }
            )
        else:
            records.append(
                {
                    "Property": dataset.property_name,
                    "Method": method,
                    "Status": "Pass",
                    "Samples": dataset.unique_samples,
                    "Groups": dataset.group_count,
                    "Group data": (
                        "Complete"
                        if dataset.group_labels_complete
                        else (
                            "Partial"
                            if dataset.group_column_present
                            else "Not provided"
                        )
                    ),
                    "Group stratification requested": group_request,
                    "Outer Group stratification used": (
                        "Yes"
                        if split_info.get(
                            "group_stratification_used",
                            False,
                        )
                        else "No"
                    ),
                    "Inner Group stratification used": (
                        "Yes"
                        if split_info.get(
                            "inner_group_stratification_used",
                            False,
                        )
                        else "No"
                    ),
                    "Outer splits": len(splits),
                    "Final grid spacing (cm⁻¹)": spacing,
                    "SG spans on final grid (cm⁻¹)": window_spans(cfg, spacing),
                    "Details": split_info.get(
                        "splitter",
                        method,
                    ),
                }
            )

    return pd.DataFrame(records)
