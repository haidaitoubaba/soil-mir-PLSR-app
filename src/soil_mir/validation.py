from __future__ import annotations

import hashlib
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.model_selection import (
    LeaveOneGroupOut,
    ShuffleSplit,
    StratifiedShuffleSplit,
)
from threadpoolctl import threadpool_limits
from soil_mir.general_a_settings import ALGORITHM_VERSION, is_general_a_version, split_design_config

from soil_mir.metrics import (
    grouped_average_frame,
    regression_metrics,
)
from soil_mir.modeling import (
    fit_calibration_model,
    predict_model_bundle,
)
from soil_mir.preprocessing import snv, spectral_derivative
from soil_mir.regions import select_region
from soil_mir.splits import (
    check_splits,
    grouped_splits,
    inner_split_info,
    treatment_labels_complete,
    validate_sample_ids,
)


def kennard_stone_split(
    X: np.ndarray,
    keys: np.ndarray,
    cfg: dict,
) -> tuple:
    X = np.asarray(X, dtype=float)
    keys = np.asarray(keys)
    if (
        X.ndim != 2
        or keys.ndim != 1
        or len(X) != len(keys)
        or not len(keys)
        or not X.shape[1]
    ):
        raise ValueError(
            "Spectra and sample IDs must have matching nonempty rows."
        )
    if (
        not np.isfinite(X).all()
        or pd.isna(keys).any()
        or any(not str(key).strip() for key in keys)
    ):
        raise ValueError(
            "KS requires finite spectra and nonempty sample IDs."
        )

    samples = np.unique(keys)
    fraction = float(cfg["validation_fraction"])
    if not 0 < fraction < 1:
        raise ValueError(
            "validation_fraction must lie between zero and one."
        )

    n_val = int(np.ceil(len(samples) * fraction))
    n_train = len(samples) - n_val
    if min(n_train, n_val) < 2:
        raise ValueError(
            "KS requires at least two calibration and two "
            "validation samples."
        )

    means = np.vstack(
        [
            X[keys == sample].mean(axis=0)
            for sample in samples
        ]
    )
    mode = cfg.get("ks_representation", "raw")
    representation = means

    if mode == "derivative_snv":
        cfg = dict(cfg, sg_window=cfg.get("ks_sg_window", cfg["sg_window"]),
                   sg_polyorder=cfg.get("ks_sg_polyorder", cfg["sg_polyorder"]))
        representation = snv(
            spectral_derivative(means, cfg)
        )
    elif mode == "pca":
        if not np.any(np.ptp(means, axis=0)):
            raise ValueError(
                "PCA split design requires spectral variation."
            )
        representation = PCA(
            n_components=float(cfg["ks_pca_variance"]),
            svd_solver="full",
            whiten=False,
        ).fit_transform(means)
    elif mode != "raw":
        raise ValueError("Unknown KS representation.")

    if not np.isfinite(representation).all():
        raise ValueError("KS representation is not finite.")

    farthest, first, second = -1.0, 0, 1
    for start in range(0, len(samples), 256):
        distances = cdist(
            representation[start : start + 256],
            representation,
            metric="sqeuclidean",
        )
        if not np.isfinite(distances).all():
            raise ValueError(
                "KS distances overflowed; inspect spectral magnitudes."
            )
        for local in range(len(distances)):
            distances[local, : start + local + 1] = -1
        flat = int(np.argmax(distances))
        row, col = np.unravel_index(
            flat,
            distances.shape,
        )
        if distances[row, col] > farthest:
            farthest = float(distances[row, col])
            first = start + row
            second = col

    selected = [first, second]
    nearest = np.minimum(
        cdist(
            representation,
            representation[[first]],
            "sqeuclidean",
        ).ravel(),
        cdist(
            representation,
            representation[[second]],
            "sqeuclidean",
        ).ravel(),
    )
    nearest[selected] = -np.inf

    while len(selected) < n_train:
        index = int(np.argmax(nearest))
        selected.append(index)
        nearest = np.minimum(
            nearest,
            cdist(
                representation,
                representation[[index]],
                "sqeuclidean",
            ).ravel(),
        )
        nearest[selected] = -np.inf

    train_mask = np.isin(
        keys,
        samples[selected],
    )
    ranks = {
        samples[index]: rank
        for rank, index in enumerate(selected, 1)
    }
    membership = pd.DataFrame(
        {
            "Sample Key": samples,
            "Set": [
                "Calibration"
                if sample in ranks
                else "Validation"
                for sample in samples
            ],
            "KS Selection Order": [
                ranks.get(sample, np.nan)
                for sample in samples
            ],
            "Spectra": [
                int(np.sum(keys == sample))
                for sample in samples
            ],
        }
    )
    metadata = {
        "algorithm": (
            "Kennard-Stone farthest-pair then maximin"
        ),
        "representation": mode,
        "derivative_window": cfg.get("sg_window") if mode == "derivative_snv" else None,
        "derivative_polyorder": cfg.get("sg_polyorder") if mode == "derivative_snv" else None,
        "distance": "Euclidean; no wavelength autoscaling",
        "pca_variance": (
            float(cfg["ks_pca_variance"])
            if mode == "pca"
            else None
        ),
        "representation_dimensions": representation.shape[1],
        "sample_representation": (
            "mean of replicate spectra; original rows retained for PLS"
        ),
        "requested_validation_fraction": fraction,
        "actual_validation_fraction": (
            n_val / len(samples)
        ),
        "calibration_samples": n_train,
        "validation_samples": n_val,
        "tie_break": "sorted sample ID",
        "treatment_stratified": False,
    }
    return (
        train_mask,
        ~train_mask,
        membership,
        metadata,
    )


def outer_splits(
    X: np.ndarray,
    keys: np.ndarray,
    labels: np.ndarray,
    cfg: dict,
) -> tuple[list, dict]:
    validate_sample_ids(keys)
    labels = np.asarray(labels, dtype=object)
    if len(keys) != len(labels):
        raise ValueError(
            "Sample IDs and treatment labels must be aligned."
        )
    labels_complete = treatment_labels_complete(
        keys,
        labels,
    )
    method = cfg["method"]
    seed = cfg["random_seed"]
    group_stratification_requested = bool(
        cfg.get(
            "use_group_stratification",
            True,
        )
    )
    info = {
        "method": method,
        "seed": seed,
        "group_labels_complete": labels_complete,
        "group_stratification_requested": (
            True
            if method == "logo"
            else (
                group_stratification_requested
                if method in ("kfold", "monte_carlo")
                else False
            )
        ),
    }

    if method == "kfold":
        splits, details = grouped_splits(
            keys,
            labels,
            cfg["outer_cv_folds"],
            seed,
            outer=True,
            use_group_stratification=(
                group_stratification_requested
            ),
        )
        info.update(details)
        info["group_stratification_used"] = (
            details["splitter"]
            == "StratifiedGroupKFold"
        )
        if not group_stratification_requested:
            info["fallback_reason"] = (
                "Group stratification disabled by configuration"
            )
    elif method == "monte_carlo":
        sample_df = (
            pd.DataFrame(
                {
                    "Sample": keys,
                    "Group": labels,
                }
            )
            .drop_duplicates("Sample")
            .reset_index(drop=True)
        )
        fraction = float(
            cfg["validation_fraction"]
        )
        n_samples = len(sample_df)
        n_test = int(
            np.ceil(n_samples * fraction)
        )
        n_train = n_samples - n_test

        use_stratified = False
        if (
            group_stratification_requested
            and labels_complete
        ):
            group_counts = (
                sample_df["Group"]
                .astype(str)
                .value_counts()
            )
            n_groups = len(group_counts)
            use_stratified = bool(
                n_groups > 1
                and group_counts.min() >= 2
                and n_test >= n_groups
                and n_train >= n_groups
            )

        splits = []
        for repeat in range(cfg["n_repeats"]):
            splitter = (
                StratifiedShuffleSplit(
                    n_splits=1,
                    test_size=fraction,
                    random_state=seed + repeat,
                )
                if use_stratified
                else ShuffleSplit(
                    n_splits=1,
                    test_size=fraction,
                    random_state=seed + repeat,
                )
            )
            split_args = (
                (
                    sample_df["Sample"],
                    sample_df["Group"],
                )
                if use_stratified
                else (sample_df["Sample"],)
            )
            train_samples, test_samples = next(
                splitter.split(*split_args)
            )
            splits.append(
                (
                    np.flatnonzero(
                        np.isin(
                            keys,
                            sample_df.iloc[
                                train_samples
                            ]["Sample"],
                        )
                    ),
                    np.flatnonzero(
                        np.isin(
                            keys,
                            sample_df.iloc[
                                test_samples
                            ]["Sample"],
                        )
                    ),
                )
            )
        info.update(
            splitter=(
                "StratifiedShuffleSplit(sample)"
                if use_stratified
                else "ShuffleSplit(sample)"
            ),
            group_stratification_used=use_stratified,
            repeats=len(splits),
            validation_fraction=fraction,
        )
    elif method in ("loso", "logo"):
        if method == "logo":
            if not labels_complete:
                raise ValueError(
                    "Leave-One-Group-Out (LOGO) requires a Group column "
                    "with non-missing group labels for every sample."
                )
            normalised_labels = np.asarray(
                [str(value).strip() for value in labels]
            )
            if len(np.unique(normalised_labels)) < 3:
                raise ValueError(
                    "Outer LOGO requires at least three treatments."
                )
            split_groups = normalised_labels
        else:
            split_groups = keys

        splits = list(
            LeaveOneGroupOut().split(
                np.zeros(len(keys)),
                groups=split_groups,
            )
        )
        info["splitter"] = (
            "LeaveOneGroupOut(sample)"
            if method == "loso"
            else "LeaveOneGroupOut(treatment)"
        )
        info["group_stratification_used"] = (
            method == "logo"
        )
    elif method == "kennard_stone":
        split_cfg = (select_region(X, cfg, "Full range")[1] if "_regions" in cfg else cfg)
        train_mask, test_mask, _, ks_info = (
            kennard_stone_split(
                X,
                keys,
                split_cfg,
            )
        )
        splits = [
            (
                np.flatnonzero(train_mask),
                np.flatnonzero(test_mask),
            )
        ]
        info.update(ks_info)
        info["group_stratification_used"] = False
    else:
        raise ValueError(
            f"Unsupported validation method: {method}"
        )

    check_splits(splits, keys)
    if method == "monte_carlo" and any(
        len(np.unique(keys[test])) < 2
        for _, test in splits
    ):
        raise ValueError(
            "Monte Carlo validation requires at least "
            "two unique validation samples."
        )

    inner_infos = []
    for number, (train, _) in enumerate(splits):
        inner_splits, inner_info = inner_split_info(
            keys[train],
            labels[train],
            cfg,
            seed + number,
        )
        inner_infos.append(inner_info)
        if "_inner_designs" in cfg:
            ids = np.zeros(len(train), dtype=np.int32)
            for fold, (_, hold) in enumerate(inner_splits, 1):
                ids[hold] = fold
            cfg["_inner_designs"].append((ids, inner_info))

    info["inner_splitters"] = sorted(
        {
            str(details.get("splitter", ""))
            for details in inner_infos
            if details.get("splitter")
        }
    )
    info["inner_group_stratification_used"] = any(
        bool(
            details.get(
                "group_stratification_used",
                details.get("splitter")
                == "StratifiedGroupKFold",
            )
        )
        for details in inner_infos
    )

    return splits, info


def run_outer_fold(
    number: int,
    split: tuple,
    X: np.ndarray,
    y: np.ndarray,
    keys: np.ndarray,
    labels: np.ndarray,
    axis: np.ndarray,
    cfg: dict,
) -> dict:
    started = time.time()
    train, test = split
    directory = None
    compact = cfg.get("_compact_folds", False)
    if cfg.get("_fold_archive_dir"):
        from soil_mir.services.fold_archive import read_fold

        directory = Path(cfg["_fold_archive_dir"]) / f"Split_{number:04}"
        digest = hashlib.sha256(cfg["_fold_fingerprint"].encode("utf-8"))
        members = [np.arange(len(X))[train], np.arange(len(X))[test]]
        if cfg.get("_inner_designs"):
            members.append(cfg["_inner_designs"][number - 1][0])
        elif "_inner_fold_ids" in cfg:
            members.append(np.asarray(cfg["_inner_fold_ids"])[train])
        for member in members:
            ordered = np.asarray(member, dtype="<i8")
            digest.update(len(ordered).to_bytes(8, "little"))
            digest.update(ordered.tobytes())
        fold_id = digest.hexdigest()
        previous = read_fold(directory, fold_id, compact)
        if previous is not None:
            return previous
    local = {
        **cfg,
        "random_seed": cfg["random_seed"] + number - 1,
        "model_role": "calibration_subset",
    }
    for field in ("_scan_names", "_raw_spectra", "_inner_fold_ids"):
        if field in cfg:
            local[field] = tuple(cfg[field][i] for i in np.arange(len(X))[train])
    local.pop("saved_rank", None)
    if cfg.get("_inner_designs"):
        local["_inner_fold_ids"], local["_inner_split_info"] = cfg["_inner_designs"][number - 1]
    if directory is not None:
        local["_candidate_cache_dir"] = directory.parent / "Candidate_Checkpoints" / directory.name
        local["_fold_fingerprint"] = fold_id

    model, selected, removed, _ = (
        fit_calibration_model(
            X[train],
            y[train],
            keys[train],
            axis,
            local,
            labels[train],
        )
    )

    if is_general_a_version(model.get("algorithm_version")):
        from soil_mir.quant2_training import predict_method_scale
        from soil_mir.transforms import back_transform

        rows = ([cfg["_raw_spectra"][i] for i in np.arange(len(X))[test]]
                if "_raw_spectra" in cfg else [(row, axis) for row in X[test]])
        z = predict_method_scale(model, rows)
        predicted_rows = back_transform(z, model["response_transform"],
                                        model["response_transform_parameter"])
    else:
        predicted_rows = predict_model_bundle(model, X[test], axis)
        z = None
    invalid = ~np.isfinite(predicted_rows)
    if invalid.any():
        indices = np.arange(len(X))[test][invalid]
        names = cfg.get("_scan_names", keys)
        bad = ", ".join(str(names[i]) for i in indices)
        raise ValueError(f"Outer split {number} produced non-finite predictions after "
                         f"the inverse response transform for: {bad}")
    prediction = grouped_average_frame(
        y[test],
        predicted_rows,
        keys[test],
    )
    prediction.insert(
        0,
        "Outer Split",
        number,
    )
    prediction["Group"] = [
        str(
            labels[
                np.flatnonzero(keys == key)[0]
            ]
        )
        for key in prediction["Sample Key"]
    ]
    prediction["Residual"] = (
        prediction["Measured"]
        - prediction["Predicted"]
    )

    metrics = (
        regression_metrics(
            prediction["Measured"],
            prediction["Predicted"],
        )
        if len(prediction) > 1
        else {}
    )

    train_keys = keys[train]
    train_labels = labels[train]
    keep = ~np.isin(
        train_keys,
        model["removed_sample_ids"],
    )
    inner_info = local.get("_inner_split_info")
    if inner_info is None or not keep.all():
        inner_info = inner_split_info(train_keys[keep], train_labels[keep], local,
                                      local["random_seed"])[1]

    record = {
        "Outer Split": number,
        "Seed": local["random_seed"],
        "Calibration Samples": len(set(train_keys)),
        "Retained Calibration Samples": model[
            "training_sample_count"
        ],
        "Validation Samples": len(prediction),
        "Region": selected["Region"],
        "Preprocessing": selected["Preprocessing"],
        "Rank": selected["Rank"],
        "Calibration recommended rank": model.get("recommended_rank", selected["Rank"]),
        "Smoothing points": model.get("selected_sg_window"),
        "Algorithm": model.get("algorithm_version", ""),
        "Internal scoring scale": model.get("scoring_scale", ""),
        "Internal RMSECV": selected["RMSECV"],
        "Removed Samples": "; ".join(
            map(str, removed)
        ),
        "Seconds": time.time() - started,
        **{
            f"Validation {key}": value
            for key, value in metrics.items()
        },
        **{
            f"Inner {key}": value
            for key, value in inner_info.items()
        },
    }

    if cfg["method"] == "loso":
        record.update(
            prediction.iloc[0][
                [
                    "Sample Key",
                    "Measured",
                    "Predicted",
                    "Residual",
                ]
            ].to_dict()
        )
    if cfg["method"] == "logo":
        record["Held-out Treatment"] = str(
            labels[test][0]
        )

    search = model[
        "calibration_search_results"
    ].assign(**{"Outer Split": number})
    model.update(
        validation_sample_ids=sorted(
            set(keys[test])
        ),
        holdout_metrics=metrics,
    )

    result = {
        "record": record,
        "predictions": prediction,
        "search": search,
        "calibration_model": (
            model
            if cfg["method"] == "kennard_stone"
            else None
        ),
    }
    if directory is not None:
        from soil_mir.services.fold_archive import write_fold

        indices = np.arange(len(X))[test]
        scans = pd.DataFrame({"Filename": [cfg["_scan_names"][i] for i in indices]
                              if "_scan_names" in cfg else indices,
                              "Sample Key": keys[test], "Measured": y[test],
                              "Method-scale prediction": z, "Predicted": predicted_rows})
        selected_rows = write_fold(directory, fold_id, result, model, scans)
        if compact:
            result["search"] = selected_rows
        result["archive"] = str(directory)
    return result


def summarize_validation(
    predictions: pd.DataFrame,
    folds: pd.DataFrame,
    method: str,
) -> pd.DataFrame:
    if method == "monte_carlo":
        records = []
        for metric in (
            "R2",
            "RMSE",
            "RPIQ",
            "Bias",
            "RPD",
            "MAE",
            "CCC",
        ):
            values = folds[
                f"Validation {metric}"
            ].dropna()
            records.append(
                {
                    "Metric": metric,
                    "Value": values.mean(),
                    "SD": values.std(ddof=1),
                    "Median": values.median(),
                    "2.5 Percentile": values.quantile(
                        0.025
                    ),
                    "97.5 Percentile": values.quantile(
                        0.975
                    ),
                    "Scope": (
                        "Mean over repeated random sample "
                        "holdouts; repeats are dependent"
                    ),
                }
            )
        return pd.DataFrame(records)

    scope = (
        "One spectrally selected holdout"
        if method == "kennard_stone"
        else (
            "Pooled outer predictions; one prediction "
            "per eligible sample"
        )
    )
    metrics = regression_metrics(
        predictions["Measured"],
        predictions["Predicted"],
    )
    return pd.DataFrame(
        [
            {
                "Metric": key,
                "Value": value,
                "Scope": scope,
            }
            for key, value in metrics.items()
        ]
    )


class RunCancelled(RuntimeError):
    """Raised when the user requests cancellation at a safe checkpoint."""


def _cancel_requested(
    cancel_event,
) -> bool:
    return bool(
        cancel_event is not None
        and cancel_event.is_set()
    )


def _raise_if_cancelled(
    cancel_event,
) -> None:
    if _cancel_requested(
        cancel_event
    ):
        raise RunCancelled(
            "Validation cancelled by user."
        )


def _parallel_settings(
    cfg: dict,
) -> tuple[int, int | None]:
    outer_n_jobs = cfg.get(
        "outer_n_jobs",
        1,
    )
    if (
        isinstance(outer_n_jobs, bool)
        or not isinstance(
            outer_n_jobs,
            (int, np.integer),
        )
        or outer_n_jobs == 0
    ):
        raise ValueError(
            "outer_n_jobs must be a nonzero integer."
        )

    inner_thread_limit = cfg.get(
        "inner_thread_limit",
        1,
    )
    if inner_thread_limit is not None and (
        isinstance(inner_thread_limit, bool)
        or not isinstance(
            inner_thread_limit,
            (int, np.integer),
        )
        or inner_thread_limit < 1
    ):
        raise ValueError(
            "inner_thread_limit must be a positive integer or None."
        )

    return (
        int(outer_n_jobs),
        (
            None
            if inner_thread_limit is None
            else int(inner_thread_limit)
        ),
    )


def numerical_thread_context(
    cfg: dict,
):
    _, limit = _parallel_settings(cfg)
    if limit is None:
        return nullcontext()
    return threadpool_limits(
        limits=limit,
    )


def _run_outer_splits(
    splits: list,
    X: np.ndarray,
    y: np.ndarray,
    keys: np.ndarray,
    labels: np.ndarray,
    axis: np.ndarray,
    cfg: dict,
    progress_callback=None,
    cancel_event=None,
) -> list[dict]:
    outer_n_jobs, _ = _parallel_settings(
        cfg
    )
    total_steps = len(splits) + 1

    if outer_n_jobs == 1 or len(splits) == 1:
        results = []
        for number, split in enumerate(
            splits,
            1,
        ):
            _raise_if_cancelled(
                cancel_event
            )
            if progress_callback is not None:
                progress_callback(
                    number - 1,
                    total_steps,
                    (
                        f"Outer split {number}/"
                        f"{len(splits)}"
                    ),
                )
            results.append(
                run_outer_fold(
                    number,
                    split,
                    X,
                    y,
                    keys,
                    labels,
                    axis,
                    cfg,
                )
            )
            if progress_callback is not None:
                progress_callback(
                    number,
                    total_steps,
                    (
                        f"Completed outer split "
                        f"{number}/{len(splits)}"
                    ),
                )
        return results

    if progress_callback is not None:
        progress_callback(
            0,
            total_steps,
            (
                f"Running {len(splits)} outer splits "
                f"with {outer_n_jobs} parallel workers"
            ),
        )

    generated = Parallel(
        n_jobs=outer_n_jobs,
        prefer="threads",
        require="sharedmem",
        return_as="generator_unordered",
        pre_dispatch=outer_n_jobs,
    )(
        delayed(run_outer_fold)(
            number,
            split,
            X,
            y,
            keys,
            labels,
            axis,
            cfg,
        )
        for number, split in enumerate(
            splits,
            1,
        )
    )

    completed = 0
    by_number = {}
    for result in generated:
        if _cancel_requested(
            cancel_event
        ):
            close = getattr(
                generated,
                "close",
                None,
            )
            if close is not None:
                close()
            raise RunCancelled(
                "Validation cancelled by user."
            )
        number = int(
            result["record"][
                "Outer Split"
            ]
        )
        by_number[number] = result
        completed += 1
        if progress_callback is not None:
            progress_callback(
                completed,
                total_steps,
                (
                    f"Completed outer split {number}/"
                    f"{len(splits)} "
                    f"({completed}/{len(splits)} complete)"
                ),
            )

    return [
        by_number[number]
        for number in range(
            1,
            len(splits) + 1,
        )
    ]


def run_validation(
    X: np.ndarray,
    y: np.ndarray,
    keys: np.ndarray,
    labels: np.ndarray,
    axis: np.ndarray,
    cfg: dict,
    progress_callback=None,
    cancel_event=None,
) -> dict:
    started = time.time()
    _raise_if_cancelled(
        cancel_event
    )
    cfg = split_design_config(dict(cfg, algorithm_version=ALGORITHM_VERSION), axis)
    if "_inner_fold_ids" not in cfg:
        cfg["_inner_designs"] = []

    splits, split_info = outer_splits(
        X,
        keys,
        labels,
        cfg,
    )
    cfg["_compact_folds"] = len(splits) > 50 and bool(cfg.get("_fold_archive_dir"))
    if cfg["method"] == "kennard_stone":
        split_info.update(
            ks_axis_mode=cfg.get("ks_axis_mode", cfg.get("opus_axis_mode")),
            ks_wavenumbers_cm1=np.asarray(axis).tolist(),
            ks_input_sha256=hashlib.sha256(np.asarray(X, dtype="<f8").tobytes()).hexdigest(),
        )

    assignments = []
    labels_by_sample = dict(zip(keys, labels))
    for number, (train, test) in enumerate(
        splits,
        1,
    ):
        for set_name, indices in (
            ("Calibration", train),
            ("Validation", test),
        ):
            sample_keys = np.unique(keys[indices])
            assignments.append(pd.DataFrame({
                "Outer Split": number, "Sample Key": sample_keys, "Set": set_name,
                "Group": [str(labels_by_sample[key]) for key in sample_keys],
            }))

    total_steps = len(splits) + 1
    outer_n_jobs, inner_thread_limit = (
        _parallel_settings(cfg)
    )
    split_info.update(
        {
            "outer_n_jobs": outer_n_jobs,
            "inner_thread_limit": (
                inner_thread_limit
            ),
        }
    )

    with numerical_thread_context(cfg):
        results = _run_outer_splits(
            splits,
            X,
            y,
            keys,
            labels,
            axis,
            cfg,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )

        _raise_if_cancelled(
            cancel_event
        )
        final_cfg = {
            **cfg,
            "model_role": "final_all_samples",
        }
        if cfg.get("_fold_archive_dir"):
            final_cfg["_candidate_cache_dir"] = (
                Path(cfg["_fold_archive_dir"]) / "Candidate_Checkpoints" / "Final"
            )
        if progress_callback is not None:
            progress_callback(
                len(splits),
                total_steps,
                "Fitting final all-data model",
            )
        final_model, final_settings, _, final_search = (
            fit_calibration_model(
                X,
                y,
                keys,
                axis,
                final_cfg,
                labels,
            )
        )
    if progress_callback is not None:
        progress_callback(
            total_steps,
            total_steps,
            "Validation and final refit complete",
        )

    predictions = pd.concat(
        [
            result["predictions"]
            for result in results
        ],
        ignore_index=True,
    )

    if cfg["method"] in (
        "kfold",
        "loso",
        "logo",
    ):
        if (
            predictions["Sample Key"]
            .duplicated()
            .any()
            or set(predictions["Sample Key"])
            != set(keys)
        ):
            raise ValueError(
                "Outer predictions must cover every "
                "sample exactly once."
            )

    folds = pd.DataFrame(
        [
            result["record"]
            for result in results
        ]
    )
    summary = summarize_validation(
        predictions,
        folds,
        cfg["method"],
    )
    final_model.update(
        validation_scope=(
            "All-data refit has no independent holdout; "
            "reported outer scores evaluate model "
            "selection on supplied data"
        ),
        outer_split_info=split_info,
    )

    return {
        "summary": summary,
        "folds": folds,
        "predictions": predictions,
        "assignments": pd.concat(assignments, ignore_index=True),
        "optimization_results": pd.concat(
            [
                result["search"]
                for result in results
            ],
            ignore_index=True,
        ),
        "final_model": final_model,
        "final_settings": final_settings,
        "final_search": final_search,
        "split_info": split_info,
        "elapsed_seconds": time.time() - started,
        "unique_validation_samples": int(
            predictions["Sample Key"].nunique()
        ),
    }
