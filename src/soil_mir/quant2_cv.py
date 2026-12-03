"""Mean-centered PLS1 rank paths for fixed rosters and fold-fitted responses."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import f
from threadpoolctl import threadpool_limits

from soil_mir.quant2_pls import (
    calibration_centers,
    calibration_coefficients,
    center_spectra,
)
from soil_mir.transforms import apply_transform, back_transform


def rank_from_press(press, spectra_count):
    press = np.asarray(press, dtype=float)
    if (
        press.ndim != 1
        or not press.size
        or not np.isfinite(press).all()
        or (press < 0).any()
        or spectra_count < 1
    ):
        raise ValueError("Invalid PRESS path or scored population count.")
    minimum = int(np.argmin(press))
    if press[minimum] == 0:
        return minimum + 1
    probabilities = f.cdf(press[: minimum + 1] / press[minimum], spectra_count, spectra_count)
    return int(np.flatnonzero(probabilities < 0.75)[0]) + 1


@dataclass
class Validation:
    # Predictions are always per spectrum on the method scale, including fitted transforms.
    predictions: np.ndarray
    rmse: np.ndarray
    r2_percent: np.ndarray
    bias: np.ndarray
    recommended_rank: int | None
    press: np.ndarray
    score_count: int
    limit_reason: str
    rank_errors: tuple[str, ...]


@dataclass
class ValidationPlan:
    active: np.ndarray
    held: np.ndarray
    scored: np.ndarray
    labels: np.ndarray
    response: np.ndarray
    measured: np.ndarray
    transform: str
    lambdas: dict
    soil_index: np.ndarray | None
    soil_counts: np.ndarray | None


def validation_plan(reference, roles, groups, test_set, *, transform="none", sample_ids=None):
    """Build the immutable row roster and fold responses shared by all candidates."""
    reference = np.asarray(reference, dtype=float)
    roles, groups = np.asarray(roles), np.asarray(groups)
    if (
        reference.ndim != 1
        or roles.shape != reference.shape
        or groups.shape != reference.shape
        or not np.isin(roles, (0, 1, 2)).all()
    ):
        raise ValueError("Provide one reference, role and validation group per spectrum.")
    active = roles != 2 if test_set else roles == 0
    y = reference[active]
    if not len(y) or not np.isfinite(y).all():
        raise ValueError("Active reference values must be finite.")
    labels = np.array([0]) if test_set else np.unique(groups[active])
    held = roles[active, None] == 1 if test_set else groups[active, None] == labels
    if (test_set and not held.any()) or (not test_set and len(labels) < 2):
        raise ValueError("Validation requires a test set or at least two calibration groups.")
    for j, label in enumerate(labels):
        training = y[~held[:, j]]
        if len(training) < 2:
            raise ValueError(f"Fold {label} needs at least two calibration spectra.")
        if np.ptp(training) == 0:
            raise ValueError(
                f"Centered PLS variation exhausted at rank 1 in fold {label}: "
                "the training response is constant."
            )
    scored = held.any(axis=1)
    measured, response = y[scored], y
    lambdas = {}
    soil_index = soil_counts = None
    if transform in ("boxcox", "yeojohnson"):
        if sample_ids is None or np.shape(sample_ids) != reference.shape:
            raise ValueError("Fold-fitted transforms require a physical soil ID for every scan.")
        soil_ids = np.asarray(sample_ids)[active][scored]
        _, soil_index, soil_counts = np.unique(soil_ids, return_inverse=True, return_counts=True)
        soil_index = soil_index.ravel()
        measured = np.bincount(soil_index, weights=measured) / soil_counts
        response = np.zeros(held.shape, dtype=float)
        for j, label in enumerate(labels.tolist()):
            train = ~held[:, j]
            response[train, j], lambdas[label] = apply_transform(y[train], transform)
            if not np.isfinite(response[train, j]).all():
                raise ValueError(f"Non-finite transformed training response in fold {label}.")
    return ValidationPlan(
        active,
        held,
        scored,
        labels,
        response,
        measured,
        transform,
        lambdas,
        soil_index,
        soil_counts,
    )


def _explicit_rank_predictions(x, plan, capacity, reasons, fit_rule):
    predicted = np.full((capacity, len(x)), np.nan)
    for j, label in enumerate(plan.labels):
        held = plan.held[:, j]
        train = x[~held]
        y = plan.response[~held] if plan.response.ndim == 1 else plan.response[~held, j]
        center, mean_y = calibration_centers(train, y)
        target = center_spectra(x[held], center, fit_rule)
        completed = 0
        coefficients = calibration_coefficients(train, y, center, mean_y, capacity, fit_rule)
        for completed, beta in enumerate(coefficients, start=1):
            predicted[completed - 1, held] = target @ beta + mean_y
        if completed < capacity:
            reason = f"Centered PLS variation exhausted at rank {completed + 1} in fold {label}."
            if completed == 0:
                raise ValueError(reason)
            capacity = completed
            reasons.append(reason)
    return predicted[:capacity, plan.scored], " ".join(reasons)


def _rank_predictions(x, plan, max_rank, fit_rule=None):
    """Build one Krylov basis per training fold and predict every rank in that basis."""
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Active spectra must be finite.")
    counts = (~plan.held).sum(axis=0)
    capacity = int(min(max_rank, x.shape[1], counts.min() - 1))
    if capacity < 1:
        raise ValueError("Rank 1 exceeds the smallest training fold or spectral width.")
    reasons = []
    if x.shape[1] == capacity and capacity < max_rank:
        reasons.append(f"Selected spectral width is {capacity}.")
    if counts.min() - 1 == capacity and capacity < max_rank:
        labels = plan.labels[counts == counts.min()].tolist()
        reasons.append(f"Training spectra minus one in fold(s) {labels} is {capacity}.")
    if fit_rule:
        return _explicit_rank_predictions(x, plan, capacity, reasons, fit_rule)
    # In fixed-test validation, condition the computation with calibration alone. For
    # grouped CV the common offset cancels independently with each fold's training intercept.
    offset = x[~plan.held[:, 0]].mean(axis=0) if len(plan.labels) == 1 else x.mean(axis=0)
    x = x - offset
    row_squares = np.einsum("ij,ij->i", x, x)
    predicted = np.full((capacity, len(x)), np.nan)
    kernel = x @ x.T if len(plan.labels) > 24 else None
    relative_tolerance = np.finfo(float).eps * max(x.shape)
    for first in range(0, len(plan.labels), 48):
        last = min(first + 48, len(plan.labels))
        hold = plan.held[:, first:last]
        train = ~hold
        counts = train.sum(axis=0)
        if plan.response.ndim == 1:
            mean = plan.response @ train / counts
            residual = (plan.response[:, None] - mean) * train
        else:
            responses = plan.response[:, first:last]
            mean = (responses * train).sum(axis=0) / counts
            residual = (responses - mean) * train
        estimate = np.broadcast_to(mean, residual.shape).copy()
        basis = []
        rows, folds = np.nonzero(hold)
        first_lengths = None
        for index in range(capacity):
            residual -= train * (residual.sum(axis=0) / counts)
            if index == 0:
                residual_norm = np.linalg.norm(residual, axis=0)
                first_floor = np.finfo(float).eps * (row_squares @ train) * residual_norm
            score = kernel @ residual if kernel is not None else x @ (x.T @ residual)
            score -= (score * train).sum(axis=0) / counts
            for vector, train_vector in basis:
                score -= vector * (train_vector * score).sum(axis=0)
            lengths = np.sqrt((score**2 * train).sum(axis=0))
            if first_lengths is None:
                first_lengths = lengths
            exhausted = ~np.isfinite(lengths) | (
                lengths <= np.maximum(np.finfo(float).tiny, first_lengths * relative_tolerance)
            )
            if index == 0:
                exhausted |= lengths <= first_floor
            if exhausted.any():
                labels = plan.labels[first:last][exhausted].tolist()
                reason = (
                    f"Centered PLS variation exhausted at rank {index + 1} in fold(s) {labels}."
                )
                if index == 0:
                    raise ValueError(reason)
                capacity = index
                reasons.append(reason)
                break
            score /= lengths
            training_score = score * train
            basis.append((score, training_score))
            update = score * (residual * score).sum(axis=0)
            residual -= update * train
            estimate += update
            predicted[index, rows] = estimate[rows, folds]
    return predicted[:capacity, plan.scored], " ".join(reasons)


def validate_with_plan(matrix, plan, max_rank, *, active_only=False, fit_rule=None):
    if (
        isinstance(max_rank, (bool, np.bool_))
        or not isinstance(max_rank, (int, np.integer))
        or max_rank < 1
    ):
        raise ValueError("Maximum rank must be a positive integer.")
    x = np.asarray(matrix, dtype=float)
    expected = np.count_nonzero(plan.active) if active_only else len(plan.active)
    if x.ndim != 2 or len(x) != expected:
        raise ValueError("The spectral matrix and validation roster must have the same row count.")
    predictions, reason = _rank_predictions(
        x if active_only else x[plan.active], plan, max_rank, fit_rule
    )
    scoring = predictions
    invalid_folds = [[] for _ in predictions]
    if plan.lambdas:
        inverses = np.empty_like(predictions)
        for j, label in enumerate(plan.labels.tolist()):
            held = plan.held[plan.scored, j]
            with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
                inverses[:, held] = back_transform(
                    predictions[:, held], plan.transform, plan.lambdas[label]
                )
            for rank_index in np.flatnonzero(~np.isfinite(inverses[:, held]).all(axis=1)):
                invalid_folds[rank_index].append(label)
        scoring = np.stack(
            [np.bincount(plan.soil_index, weights=row) / plan.soil_counts for row in inverses]
        )
    differences = plan.measured - scoring
    with np.errstate(over="ignore", invalid="ignore"):
        press = np.sum(differences**2, axis=1)
    valid = np.flatnonzero(np.isfinite(press))
    if not len(valid) and not plan.lambdas:
        raise ValueError("No rank produced finite predictions for every scored observation.")
    m = len(plan.measured)
    recommended = None
    if len(valid):
        recommended = int(valid[rank_from_press(press[valid], m) - 1]) + 1
    else:
        failed = sorted({fold for folds in invalid_folds for fold in folds}, key=str)
        reason = (
            reason
            + " No rank has finite original-unit predictions for every soil."
            + (f" Inverse transform outside its domain in fold(s) {failed}." if failed else "")
        ).strip()
    sst = np.sum((plan.measured - plan.measured.mean()) ** 2)
    r2 = 100 * (1 - press / sst) if sst else np.full(len(press), np.nan)
    errors = tuple(
        ""
        if np.isfinite(s)
        else (
            f"Inverse transform outside its domain in fold(s) {folds}."
            if folds
            else "Non-finite predictions in the scored population."
        )
        for s, folds in zip(press, invalid_folds)
    )
    return Validation(
        predictions,
        np.sqrt(press / m),
        r2,
        differences.mean(axis=1),
        recommended,
        press,
        m,
        reason,
        errors,
    )


def validate_matrix(matrix, reference, roles, groups, test_set, max_rank):
    plan = validation_plan(reference, roles, groups, test_set)
    with threadpool_limits(limits=2, user_api="blas"):
        return validate_with_plan(matrix, plan, max_rank)
