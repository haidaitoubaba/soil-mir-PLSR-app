"""Fit, serialize and apply a single-component model from the QUANT2 workflow."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from threadpoolctl import threadpool_limits

from soil_mir.io.opus import validate_wavenumbers
from soil_mir.io.quant2_spectra import acquisition_matrix, read_absorbance
from soil_mir.quant2 import SUPPORTED, derivative, preprocess, region_slices


@dataclass
class Quant2Predictor:
    component: str
    axis: np.ndarray
    regions: tuple
    method: int
    window: int
    rank: int
    msc_reference: np.ndarray
    mean: np.ndarray
    coefficient: np.ndarray
    mean_y: float

    def predict_file(self, path):
        values, axis = read_absorbance(path)
        window = self.window if self.method >= 7 else None
        aligned, dx = acquisition_matrix(values[None, :], axis, self.axis, window)
        return self.predict_prepared(aligned, dx)[0]

    def predict_prepared(self, aligned, differentiated):
        base = differentiated if self.method >= 7 else aligned
        x, _ = preprocess(base, self.axis, self.regions, self.method, None, self.msc_reference)
        return self.predict(x)

    def predict(self, preprocessed):
        """Apply the fitted mean-centered regression to processed model channels."""
        return (np.asarray(preprocessed) - self.mean) @ self.coefficient + self.mean_y

    def to_bytes(self):
        stream = BytesIO()
        np.savez_compressed(stream, format_version=1, component=self.component, axis=self.axis,
                            regions=self.regions, method=self.method, window=self.window,
                            rank=self.rank, msc_reference=self.msc_reference, mean=self.mean,
                            coefficient=self.coefficient, mean_y=self.mean_y)
        return stream.getvalue()

    @classmethod
    def from_file(cls, path):
        try:
            with np.load(path, allow_pickle=False) as f:
                if int(f["format_version"]) != 1:
                    raise ValueError("Unsupported QUANT2 predictor version.")
                model = cls(str(f["component"]), validate_wavenumbers(f["axis"]),
                            tuple(map(tuple, f["regions"])), int(f["method"]), int(f["window"]),
                            int(f["rank"]), f["msc_reference"], f["mean"], f["coefficient"],
                            float(f["mean_y"]))
            parts = region_slices(model.axis, model.regions)
            width = sum(s.stop - s.start for s in parts)
            if (model.method not in SUPPORTED or not 1 <= model.rank <= width or model.window < 3
                    or (model.method >= 7 and model.window > len(model.axis))
                    or model.window % 2 == 0
                    or model.axis[0] <= model.axis[-1] or model.mean.shape != (width,)
                    or model.coefficient.shape != (width,)
                    or model.msc_reference.shape != ((width,) if model.method == 11 else (0,))
                    or not all(np.isfinite(k).all() for k in
                               (model.mean_y, model.msc_reference, model.mean, model.coefficient))):
                raise ValueError("Invalid predictor parameters.")
        except (KeyError, IndexError, TypeError, OSError, ValueError) as exc:
            raise ValueError(f"Invalid QUANT2 predictor: {exc}") from exc
        return model


def fit_predictor(model, regions, method, rank, differentiated=None, *, thread_limit=2):
    calibration = model.roles == 0
    x = model.spectra[calibration]
    if method >= 7:
        x = (derivative(x, model.axis, model.smoothing) if differentiated is None
             else differentiated[calibration])
    with threadpool_limits(limits=thread_limit, user_api="blas"):
        train, reference = preprocess(x, model.axis, regions, method, slice(None))
        if not 1 <= rank <= min(len(train) - 1, train.shape[1]):
            raise ValueError("Rank exceeds the calibration data.")
        y = model.reference[calibration].astype(float)
        pls = PLSRegression(n_components=rank, scale=False).fit(train, y)
        if not np.all(np.linalg.norm(pls.x_weights_, axis=0) > 0):
            raise ValueError("The calibration has too few independent PLS components.")
    return Quant2Predictor(model.component, model.axis, tuple(regions), method, model.smoothing,
                           rank, reference if reference is not None else np.empty(0),
                           train.mean(axis=0), pls.coef_.ravel(), float(y.mean()))


def calibration_statistics(model, predictor, differentiated=None):
    calibration = model.roles == 0
    y = model.reference[calibration].astype(float)
    x = model.spectra[calibration]
    dx = None
    if predictor.method >= 7:
        dx = (derivative(x, model.axis, model.smoothing) if differentiated is None
              else differentiated[calibration])
    residual = y - predictor.predict_prepared(x, dx)
    sse = residual @ residual
    centered = y - y.mean()
    sst = centered @ centered
    df = len(y) - predictor.rank - 1
    return {"Calibration spectra": len(y), "Rank": predictor.rank,
            "RMSEE": np.sqrt(sse / df) if df > 0 else np.nan,
            "Calibration R² (%)": 100 * (1 - sse / sst) if sst > 0 else np.nan}
