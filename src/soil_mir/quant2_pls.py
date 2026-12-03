"""PLS fits with explicit calibration centers for standalone QUANT2 recipes."""

import numpy as np


MSC_CENTERED_FIT = "msc-serial-f32-centers-v1"
MSC_BIDIAGONAL_FIT = "msc-bidiagonal-response-v2"
FIXED_D2_FIT = "second-derivative-bidiagonal-f32-stages-v1"


def calibration_fit_rule(method):
    return {5: MSC_BIDIAGONAL_FIT, 8: FIXED_D2_FIT}.get(method, "")


def supported_fit_rules(method: int) -> tuple[str, ...]:
    current = calibration_fit_rule(method)
    if method == 5:
        return "", MSC_CENTERED_FIT, current
    return ("", current) if current else ("",)


def validation_fit_rule(method, test_set):
    # Fixed-test and grouped CV are different OPUS validation paths. Grouped D2
    # remains on the original solver while its native parity is investigated.
    return calibration_fit_rule(method) if test_set or method == 5 else ""


def sequential_float32_mean(matrix):
    """Average stored spectra in calibration roster order at single precision."""
    total = np.zeros(matrix.shape[1], dtype=np.float32)
    for row in np.asarray(matrix, dtype=np.float32):
        total += row
    return (total / np.float32(len(matrix))).astype(float)


def calibration_centers(train, response):
    return sequential_float32_mean(train), float(np.float32(response.mean(dtype=float)))


def _centered_coefficients(matrix, response, max_rank):
    """Yield cumulative coefficients and their newest regression direction."""
    x, y = matrix.copy(), response.copy()
    rotation = np.empty((0, matrix.shape[1]))
    loadings = np.empty_like(rotation)
    coefficient = np.zeros(matrix.shape[1])
    relative_tolerance = np.finfo(float).eps * max(x.shape)
    minimum = relative_tolerance * np.linalg.norm(x)
    for _ in range(max_rank):
        covariance = x.T @ y
        length = np.linalg.norm(covariance)
        if not np.isfinite(length) or length <= np.finfo(float).tiny:
            break
        weight = covariance / length
        score = x @ weight
        score_norm = np.linalg.norm(score)
        if not np.isfinite(score_norm) or score_norm <= minimum:
            break
        unit_score = score / score_norm
        loading = unit_score @ x / score_norm
        response_loading = unit_score @ y / score_norm
        direction = weight - (loadings @ weight) @ rotation
        coefficient = coefficient + direction * response_loading
        yield coefficient, direction
        x -= np.outer(score, loading)
        y -= score * response_loading
        rotation = np.vstack((rotation, direction))
        loadings = np.vstack((loadings, loading))


def _single_stage(values):
    """Store a vector at single precision, then promote it for its next dot product."""
    return values.astype(np.float32).astype(float)


def center_spectra(matrix, mean, fit_rule):
    centered = np.asarray(matrix) - mean
    if fit_rule in (MSC_BIDIAGONAL_FIT, FIXED_D2_FIT):
        return _single_stage(centered)
    return centered


def _remove_projections(vector, basis):
    for previous in basis:
        vector = _single_stage(vector - (vector @ previous) * previous)
    return vector


def _bidiagonal_coefficients(x, y, max_rank, *, bidiagonal_response: bool):
    """Build the Golub–Kahan PLS1 path with mixed-precision, ordered reorthogonalization."""
    score_basis, weight_basis = [], []
    residual_weight = _single_stage(x.T @ y)
    score_floor = np.finfo(np.float32).eps * np.linalg.norm(x)
    coefficient = np.zeros(x.shape[1])
    regression_direction = np.zeros_like(coefficient)
    response_loading = 0.0
    for index in range(max_rank):
        beta = np.linalg.norm(residual_weight)
        if not np.isfinite(beta) or beta <= np.finfo(float).tiny:
            break
        weight = _single_stage(residual_weight / beta)
        score = _single_stage(x @ weight)
        if score_basis:
            score = _single_stage(score - beta * score_basis[-1])
            score = _remove_projections(score, score_basis)
        alpha = np.linalg.norm(score)
        if not np.isfinite(alpha) or alpha <= score_floor:
            break
        unit_score = _single_stage(score / alpha)
        regression_direction = (weight - beta * regression_direction) / alpha
        if bidiagonal_response:
            # Solve B.T @ q = beta[0] * e1 in component order.
            response_loading = (beta if index == 0 else -beta * response_loading) / alpha
        else:
            response_loading = unit_score @ y
        coefficient = coefficient + regression_direction * response_loading
        yield coefficient, regression_direction
        score_basis.append(unit_score)
        weight_basis.append(weight)
        loading = _single_stage(x.T @ unit_score)
        residual_weight = _remove_projections(
            _single_stage(loading - alpha * weight), weight_basis
        )


def calibration_coefficients(train, y, mean, mean_y, max_rank, fit_rule):
    """Fit with the saved centers and stop when the original data run out of rank."""
    if np.ptp(y) == 0 or np.all(train == train[0]):
        return
    unrounded = np.asarray(train, dtype=float) - mean
    response = y - mean_y
    if fit_rule in (MSC_BIDIAGONAL_FIT, FIXED_D2_FIT):
        path = _bidiagonal_coefficients(
            _single_stage(unrounded), _single_stage(response), max_rank,
            bidiagonal_response=fit_rule == MSC_BIDIAGONAL_FIT,
        )
    else:
        path = _centered_coefficients(unrounded, response, max_rank)

    # Rounding a mean or the bidiagonal vectors can introduce an apparent direction
    # in a constant or low-rank design. Verify independence on the original affine
    # data without changing the actual calibration center or regression coefficients.
    basis = []
    tolerance = np.finfo(float).eps * max(unrounded.shape) * np.linalg.norm(unrounded)
    for coefficient, direction in path:
        score = unrounded @ direction
        score -= score.mean()
        for previous in basis:
            score -= (score @ previous) * previous
        length = np.linalg.norm(score)
        if not np.isfinite(length) or length <= tolerance * np.linalg.norm(direction):
            break
        basis.append(score / length)
        yield coefficient
