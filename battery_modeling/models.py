"""Numerical models used by the pipeline, implemented with NumPy/SciPy."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import least_squares, minimize


def _safe_float(value: float, default: float = float("nan")) -> float:
    return float(value) if np.isfinite(value) else default


@dataclass
class CurveFit:
    name: str
    params: tuple[float, ...]
    predict_fn: object
    eol: float
    rmse: float
    aic: float
    bic: float
    predict_std_fn: object = None

    def predict(self, x: np.ndarray | list[float]) -> np.ndarray:
        return np.asarray(self.predict_fn(np.asarray(x, dtype=float)), dtype=float)

    def predict_std(self, x: np.ndarray | list[float]) -> tuple[np.ndarray, np.ndarray]:
        """Return predictive mean and standard deviation when available."""
        values = np.asarray(x, dtype=float)
        if self.predict_std_fn is None:
            return self.predict(values), np.full_like(values, np.nan)
        mean, std = self.predict_std_fn(values)
        return np.asarray(mean, dtype=float), np.asarray(std, dtype=float)


def _information_criteria(residuals: np.ndarray, n_params: int) -> tuple[float, float]:
    n = max(len(residuals), 1)
    rss = max(float(np.sum(residuals**2)), 1e-12)
    return n * math.log(rss / n) + 2 * n_params, n * math.log(rss / n) + n_params * math.log(n)


def _crossing(x: np.ndarray, y: np.ndarray, threshold: float = 0.8) -> float:
    """Return a first threshold crossing by interpolation/extrapolation."""
    order = np.argsort(x)
    x, y = x[order], y[order]
    below = np.flatnonzero(y <= threshold)
    if len(below):
        i = int(below[0])
        if i == 0:
            return float(x[0])
        x0, x1, y0, y1 = x[i - 1], x[i], y[i - 1], y[i]
        if y1 == y0:
            return float(x1)
        return float(x0 + (threshold - y0) * (x1 - x0) / (y1 - y0))
    if len(x) < 2:
        return float("nan")
    slope, intercept = np.polyfit(x, y, 1)
    if slope >= -1e-12:
        return float("nan")
    return float((threshold - intercept) / slope)


def fit_linear(x: np.ndarray, y: np.ndarray, *, threshold: float = 0.8) -> CurveFit:
    design = np.column_stack([np.ones(len(x)), x])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    pred = design @ beta
    residuals = y - pred
    aic, bic = _information_criteria(residuals, 2)
    return CurveFit("linear", tuple(map(float, beta)), lambda z: beta[0] + beta[1] * z,
                    _crossing(x, pred, threshold), float(np.sqrt(np.mean(residuals**2))), aic, bic)


def fit_power(x: np.ndarray, y: np.ndarray, *, threshold: float = 0.8) -> CurveFit:
    # The intercept is fitted too; this avoids assuming the first measured
    # cycle is exactly SOH=1 while retaining the planned 1-a*n^b shape.
    def fn(z: np.ndarray, intercept: float, a: float, b: float) -> np.ndarray:
        return intercept - a * np.maximum(z, 1e-8) ** b

    initial_a = max((float(y[0]) - float(y[-1])) / max(x[-1] ** 0.8, 1.0), 1e-5)
    try:
        result = least_squares(
            lambda p: fn(x, *p) - y,
            x0=np.array([min(max(y[0], 0.8), 1.2), initial_a, 0.8]),
            bounds=([0.2, 1e-10, 0.05], [2.0, 10.0, 3.0]),
            max_nfev=800,
        )
        beta = result.x
    except (ValueError, RuntimeError):
        linear = fit_linear(x, y, threshold=threshold)
        return CurveFit("power", linear.params, linear.predict_fn, linear.eol, linear.rmse, linear.aic, linear.bic)
    pred = fn(x, *beta)
    residuals = y - pred
    aic, bic = _information_criteria(residuals, 3)
    intercept, rate, exponent = map(float, beta)
    if intercept <= threshold or rate <= 0 or exponent <= 0:
        eol = _crossing(x, pred, threshold)
    else:
        eol = float(((intercept - threshold) / rate) ** (1.0 / exponent))
    return CurveFit("power", tuple(map(float, beta)), lambda z: fn(z, *beta), eol,
                    float(np.sqrt(np.mean(residuals**2))), aic, bic)


@dataclass
class GPRCurve:
    """One-dimensional GP residual model with a linear mean function."""

    intercept: float
    slope: float
    x_train: np.ndarray
    alpha: np.ndarray
    length_scale: float
    signal: float
    noise: float
    chol: np.ndarray

    def _kernel(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        distance = np.subtract.outer(a, b)
        return self.signal**2 * np.exp(-0.5 * (distance / self.length_scale) ** 2)

    def predict(self, x: np.ndarray, return_std: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=float)
        mean = self.intercept + self.slope * x
        cross = self._kernel(x, self.x_train)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            pred = mean + cross @ self.alpha
        if not np.all(np.isfinite(pred)):
            pred = mean
        if not return_std:
            return pred
        v = np.linalg.solve(self.chol, cross.T)
        variance = np.maximum(self.signal**2 - np.sum(v**2, axis=0), 1e-12)
        return pred, np.sqrt(variance + self.noise**2)


def fit_gpr(x: np.ndarray, y: np.ndarray, *, threshold: float = 0.8) -> CurveFit:
    linear = fit_linear(x, y, threshold=threshold)
    residual = y - linear.predict(x)
    length_scale = max(float(np.ptp(x)) / 3.0, 3.0)
    # A non-zero nugget is essential here: SOH_smooth can be almost exactly
    # deterministic, making an RBF Gram matrix numerically singular.
    signal = max(float(np.std(residual)), 1e-3)
    noise = max(signal * 0.20, 1e-3)
    kernel = signal**2 * np.exp(-0.5 * ((x[:, None] - x[None, :]) / length_scale) ** 2)
    kernel += (noise**2 + 1e-8) * np.eye(len(x))
    chol = np.linalg.cholesky(kernel)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, residual))
    if not np.all(np.isfinite(alpha)):
        alpha = np.zeros_like(residual)
    model = GPRCurve(linear.params[0], linear.params[1], x, alpha, length_scale, signal, noise, chol)
    pred = np.asarray(model.predict(x), dtype=float)
    residuals = y - pred
    aic, bic = _information_criteria(residuals, 4)
    grid = np.linspace(float(np.min(x)), max(float(np.max(x)) * 3.0, 2000.0), 1600)
    grid_pred = np.asarray(model.predict(grid), dtype=float)
    eol = _crossing(grid, grid_pred, threshold)
    return CurveFit("gpr", (linear.params[0], linear.params[1], length_scale, signal, noise),
                    lambda z: np.asarray(model.predict(z), dtype=float), eol,
                    float(np.sqrt(np.mean(residuals**2))), aic, bic,
                    lambda z: model.predict(z, return_std=True))


def fit_all_curves(x: np.ndarray, y: np.ndarray, *, threshold: float = 0.8) -> dict[str, CurveFit]:
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x[valid], dtype=float), np.asarray(y[valid], dtype=float)
    if len(x) < 3:
        return {}
    return {name: fit(x, y, threshold=threshold)
            for name, fit in (("linear", fit_linear), ("power", fit_power), ("gpr", fit_gpr))}


def standardise(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.nanmean(X, axis=0)
    scale = np.nanstd(X, axis=0)
    scale[~np.isfinite(scale) | (scale < 1e-12)] = 1.0
    return (np.nan_to_num((X - mean) / scale), mean, scale)


def ridge_fit(X: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = np.linalg.solve(X.T @ X + alpha * np.eye(X.shape[1]), X.T @ y)
    return result if np.all(np.isfinite(result)) else np.zeros(X.shape[1])


def elastic_net_coordinate_descent(X: np.ndarray, y: np.ndarray, alpha: float = 0.05,
                                   l1_ratio: float = 0.5, iterations: int = 3000) -> np.ndarray:
    """Small, deterministic elastic-net solver for Q2 diagnostics."""
    Xs, _, _ = standardise(X)
    ys = y - np.mean(y)
    beta = np.zeros(Xs.shape[1])
    l1, l2 = alpha * l1_ratio, alpha * (1 - l1_ratio)
    norms = np.sum(Xs**2, axis=0) + l2
    for _ in range(iterations):
        old = beta.copy()
        for j in range(Xs.shape[1]):
            residual = ys - Xs @ beta + Xs[:, j] * beta[j]
            z = float(Xs[:, j] @ residual)
            beta[j] = np.sign(z) * max(abs(z) - l1, 0.0) / norms[j]
        if np.max(np.abs(beta - old)) < 1e-8:
            break
    return beta
