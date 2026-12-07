"""Gaussian-process interpolation with any covariance kernel that follows the scikit-learn kernel protocol.

korrige never imports scikit-learn: the user builds the kernel, for instance from `sklearn.gaussian_process.kernels`, and passes it. The arguments and fitted attributes that `sklearn.gaussian_process.GaussianProcessRegressor` also has (`kernel`, `optimizer`, `n_restarts_optimizer`, `random_state`, `kernel_`, `log_marginal_likelihood_value_`) have the same meaning. A kernel is any object with `kernel(X, Y=None, eval_gradient=False)`, `diag(X)`, `theta`, `bounds`, `hyperparameters` and `clone_with_theta(theta)`, as defined by scikit-learn. `kernel(X)` returns the covariance of the observations, measurement noise included (a `WhiteKernel` term), and `kernel(X, Y)` the covariance of the true values, without the noise.
"""

from __future__ import annotations

import logging
import warnings
from typing import Any, Sequence

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from ..distances import Distance, euclidean
from ..sites import Sites
from .base import Field, LinearInterpolator, Prediction, Solver, check_finite, check_neighbours
from .kriging import Constraint, _check_constraint, covariance_leave_one_out, covariance_solver

logger = logging.getLogger(__name__)

def _random_state(seed: Any) -> np.random.RandomState:
    """Same as sklearn.utils.check_random_state: the global generator for None, a new one for an integer, the instance itself otherwise."""
    if seed is None:
        return np.random.mtrand._rand
    if isinstance(seed, (int, np.integer)):
        return np.random.RandomState(seed)
    if isinstance(seed, np.random.RandomState):
        return seed
    raise ValueError(f"{seed!r} cannot be used to seed a numpy.random.RandomState instance")


# Largest number of float64 values held at once by the batched likelihood (about 256 MB)
_BATCH_VALUES = 32_000_000


def site_features(sites: Sites, features: Sequence[str]) -> np.ndarray:
    """Inputs of the kernel, shape (sites, features): "x" and "y" are the site coordinates, any other name a column of the site table."""
    columns = []
    for name in features:
        if name in ("x", "y"):
            columns.append(getattr(sites, name))
        elif sites.table is not None and name in sites.table.columns:
            columns.append(sites.table[name].to_numpy(dtype=float, na_value=np.nan))
        else:
            raise KeyError(f"Feature {name!r} is neither x, y nor a column of the site table")
    values = np.column_stack(columns)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{int(np.sum(~np.isfinite(values)))} missing or non-finite feature values")
    return values


def _patterns(field: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """For each set of observed stations: the boolean mask, the scatter matrix of the field over its days (zero outside the mask) and the number of days."""
    valid = np.isfinite(field)
    patterns, inverse = np.unique(valid.T, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    out = []
    for p, pattern in enumerate(patterns):
        if not pattern.any():
            continue
        days = np.flatnonzero(inverse == p)
        y = np.where(valid[:, days], field[:, days], 0.0)
        out.append((pattern, y @ y.T, float(days.size)))
    return out


def negative_log_likelihood(kernel: Any, X: np.ndarray, patterns: list[tuple[np.ndarray, np.ndarray, float]], theta: np.ndarray) -> tuple[float, np.ndarray]:
    """Minus the sum over days of the Gaussian log likelihood of the field observed that day (constant term left out), and its gradient with respect to `theta`.

    The covariance K of all stations is factorised once. For the stations observed on a day, the inverse of their covariance is the Schur complement A_pp - A_pq A_qq^-1 A_qp of A = K^-1, where q are the missing stations, and log|K_p| = log|K| + log|A_qq|. Sets of observed stations that miss the same number of stations are processed together. When more than half of the stations are missing, the observed block is factorised directly. The gradient terms of all days are summed into one matrix before the product with dK/dtheta.
    """
    K, dK = kernel.clone_with_theta(theta)(X, eval_gradient=True)
    n = K.shape[0]
    try:
        factor = cho_factor(K, lower=True)
    except np.linalg.LinAlgError:
        return np.inf, np.zeros_like(theta)
    A = cho_solve(factor, np.eye(n))
    log_det = 2.0 * np.sum(np.log(np.diag(factor[0])))
    total = 0.0
    W = np.zeros((n, n))
    by_missing: dict[int, list] = {}
    for pattern, S, days in patterns:
        q = int(n - pattern.sum())
        if 2 * q > n:
            p = np.flatnonzero(pattern)
            try:
                f = cho_factor(K[np.ix_(p, p)], lower=True)
            except np.linalg.LinAlgError:
                return np.inf, np.zeros_like(theta)
            inv = cho_solve(f, np.eye(p.size))
            Sp = S[np.ix_(p, p)]
            total += 0.5 * np.sum(inv * Sp) + days * np.sum(np.log(np.diag(f[0])))
            W[np.ix_(p, p)] += inv @ Sp @ inv - days * inv
        else:
            by_missing.setdefault(q, []).append((np.flatnonzero(~pattern), S, days))
    for q, group in by_missing.items():
        step = max(1, _BATCH_VALUES // (3 * n * n))
        for start in range(0, len(group), step):
            chunk = group[start:start + step]
            S = np.array([s for _, s, _ in chunk])
            days = np.array([d for _, _, d in chunk])
            if q == 0:
                inv = np.broadcast_to(A, S.shape)
                ld = np.full(len(chunk), log_det)
            else:
                missing = np.array([m for m, _, _ in chunk])
                U = A[:, missing].transpose(1, 0, 2)
                A_qq = A[missing[:, :, None], missing[:, None, :]]
                sign, ld_q = np.linalg.slogdet(A_qq)
                if np.any(sign <= 0):
                    return np.inf, np.zeros_like(theta)
                # Zero rows and columns at the missing stations, like S
                inv = A - U @ np.linalg.solve(A_qq, U.transpose(0, 2, 1))
                ld = log_det + ld_q
            total += 0.5 * np.sum(inv * S) + 0.5 * float(np.sum(days * ld))
            W += np.sum(inv @ S @ inv - days[:, None, None] * inv, axis=0)
    return float(total), -0.5 * np.einsum("ij,ijk->k", W, dK)


class KernelInterpolation(LinearInterpolator):
    """Gaussian-process interpolation: kriging with a covariance kernel whose hyperparameters are fitted by maximum likelihood.

    `fit` maximises the sum over days of the log likelihood of the field observed that day, with one set of hyperparameters for all days. `predict` then conditions the field of each day on the stations observed that day, as the other methods do. With the simple constraint, the field has zero mean, as the departures in optimal interpolation. With a kernel `C(s²_b) * Matern(nu=0.5, length_scale=L) + WhiteKernel(r s²_b)`, the estimates and variances are those of `OptimalInterpolation(ecf_form="exponential", ratio_var_bg=r, ecf_params={"r0": 1, "l": L})`; `nu=1.5` and a length scale L·sqrt(3) give the SOAR form.

    What the kernel adds: hyperparameters fitted by maximum likelihood, including the variance of the white-noise term, the observation error that `OptimalInterpolation` takes from `ratio_var_bg` (fix it in the kernel to set it yourself); terms that add up, such as a `ConstantKernel` for an error shared by all stations on a day; inputs other than the coordinates, with one length scale per input.

    Parameters
    ----------
    kernel : scikit-learn kernel
        Initial kernel. Its free hyperparameters are fitted within their bounds; fixed ones are kept. It must hold a `WhiteKernel` term for the measurement noise, and be stationary: same variance at every site.
    features : sequence of str
        Inputs of the kernel: "x", "y" or columns of the site table, in the order of the kernel's length scales.
    field : "departure" or "value"
        Interpolated field, see `Interpolator`.
    constraint : "simple" or "ordinary"
        "simple": zero mean. "ordinary": the weights sum to 1, the mean is estimated locally. Only for prediction: the likelihood assumes a zero mean.
    n_neighbours : int or None
        Number of nearest observed stations used for each target, nearest in `distance`. None: all of them.
    distance : callable
        Distance used to select the neighbours only.
    optimizer : "fmin_l_bfgs_b", callable or None
        As in `GaussianProcessRegressor`: L-BFGS-B from scipy, a callable `optimizer(obj_func, initial_theta, bounds) -> (theta_opt, func_min)` that minimises `obj_func(theta, eval_gradient=True)`, the negative log-likelihood, or None to keep the hyperparameters of the kernel.
    n_restarts_optimizer : int
        As in `GaussianProcessRegressor`: number of additional runs of the optimiser, from theta drawn uniformly within the bounds of log theta, which must then be finite.
    random_state : int, numpy RandomState or None
        As in `GaussianProcessRegressor`: random generator of the additional starts.
    """

    field: Field = "departure"

    def __init__(self, kernel: Any, features: Sequence[str] = ("x", "y"), field: Field = "departure", constraint: Constraint = "simple", n_neighbours: int | None = None, distance: Distance = euclidean, *, optimizer: Any = "fmin_l_bfgs_b", n_restarts_optimizer: int = 0, random_state: Any = None, label: str | None = None):
        missing = [name for name in ("theta", "bounds", "clone_with_theta", "diag", "hyperparameters") if not hasattr(kernel, name)]
        if missing or not callable(kernel):
            raise TypeError(f"kernel must follow the scikit-learn kernel protocol, for instance a kernel of sklearn.gaussian_process.kernels; missing: {missing or ['__call__']}")
        _check_constraint(constraint, field)
        check_neighbours(n_neighbours)
        if n_restarts_optimizer < 0:
            raise ValueError(f"n_restarts_optimizer must not be negative, got {n_restarts_optimizer}")
        if not (optimizer is None or optimizer == "fmin_l_bfgs_b" or callable(optimizer)):
            raise ValueError(f"Unknown optimizer {optimizer}.")
        self.kernel = kernel
        self.features = tuple(features)
        self.field = field
        self.constraint = constraint
        self.n_neighbours = n_neighbours
        self.distance = distance
        self.optimizer = optimizer
        self.n_restarts_optimizer = n_restarts_optimizer
        self.random_state = random_state
        self.label = label
        self.kernel_: Any = None

    def __repr__(self) -> str:
        extra = "" if self.constraint == "simple" and self.n_neighbours is None else f", {self.constraint}, n={self.n_neighbours}"
        return f"KernelInterpolation({self.kernel_ or self.kernel}, features={list(self.features)}, field={self.field}{extra})"

    def fit(self, stations: Sites) -> KernelInterpolation:
        """Fits the free hyperparameters of the kernel, as `GaussianProcessRegressor.fit` does, with the log-likelihood summed over days. `kernel_` holds the fitted kernel and `log_marginal_likelihood_value_` its log-likelihood."""
        field = self._station_field(stations)
        observed = np.isfinite(field).any(axis=1)
        if observed.sum() < 2:
            raise ValueError("Fitting the kernel needs at least two observed stations")
        X = site_features(stations, self.features)[observed]
        patterns = _patterns(field[observed])
        constant = 0.5 * float(np.isfinite(field).sum()) * np.log(2.0 * np.pi)
        kernel = self.kernel.clone_with_theta(self.kernel.theta)

        def obj_func(theta, eval_gradient=True):
            value, gradient = negative_log_likelihood(kernel, X, patterns, theta)
            return (value + constant, gradient) if eval_gradient else value + constant

        if self.optimizer is not None and kernel.n_dims > 0:
            bounds = np.asarray(kernel.bounds, dtype=float)
            optima = [self._constrained_optimization(obj_func, kernel.theta, bounds)]
            if self.n_restarts_optimizer > 0:
                if not np.isfinite(bounds).all():
                    raise ValueError("Multiple optimizer restarts (n_restarts_optimizer>0) requires that all bounds are finite.")
                rng = _random_state(self.random_state)
                for _ in range(self.n_restarts_optimizer):
                    optima.append(self._constrained_optimization(obj_func, rng.uniform(bounds[:, 0], bounds[:, 1]), bounds))
            values = [value for _, value in optima]
            if not np.isfinite(np.min(values)):
                raise ValueError("The likelihood could not be evaluated: the covariance of the stations is singular for every start")
            kernel = kernel.clone_with_theta(optima[int(np.argmin(values))][0])
            if hasattr(kernel, "_check_bounds_params"):
                kernel._check_bounds_params()
            self.log_marginal_likelihood_value_ = -float(np.min(values))
        else:
            self.log_marginal_likelihood_value_ = -float(obj_func(kernel.theta, eval_gradient=False))
        self.kernel_ = kernel
        self.obs_error_var_, self.prior_var_ = self._noise_and_prior(X)
        logger.info("%s: %s, log-likelihood %.1f", self.name, kernel, self.log_marginal_likelihood_value_)
        return self

    def _constrained_optimization(self, obj_func, initial_theta, bounds):
        if self.optimizer == "fmin_l_bfgs_b":
            result = minimize(obj_func, initial_theta, method="L-BFGS-B", jac=True, bounds=bounds)
            if not result.success:
                warnings.warn(f"lbfgs failed to converge: {result.message}", stacklevel=3)
            return result.x, result.fun
        return self.optimizer(obj_func, initial_theta, bounds=bounds)

    def _noise_and_prior(self, X: np.ndarray) -> tuple[float, float]:
        """Measurement-error variance (white part of the kernel) and variance of the true value at a site, both constant for a stationary kernel."""
        observations = self.kernel_.diag(X)
        true_values = np.diag(self.kernel_(X, X))
        noise = observations - true_values
        if np.ptp(observations) > 1e-9 * np.max(observations):
            raise ValueError("KernelInterpolation needs a stationary kernel: the variance differs between sites")
        if noise.mean() <= 0:
            raise ValueError("The kernel has no measurement noise: add a WhiteKernel term")
        return float(noise.mean()), float(true_values.mean())

    def _station_covariance(self, stations: Sites) -> np.ndarray:
        if self.kernel_ is None:
            raise RuntimeError("Call fit before predict")
        X = site_features(stations, self.features)
        return self.kernel_(X, X)

    def _solver(self, stations: Sites, targets: Sites) -> Solver:
        cov_oo = self._station_covariance(stations)
        cov_to = self.kernel_(site_features(targets, self.features), site_features(stations, self.features))
        d_to = check_finite(self.distance(targets, stations), "target-station") if self.n_neighbours is not None else np.zeros_like(cov_to)
        return covariance_solver(cov_oo, cov_to, d_to, self.n_neighbours, self.obs_error_var_, self.prior_var_, self.constraint)

    def _leave_one_out(self, stations: Sites) -> Prediction | None:
        if self.n_neighbours is not None:
            return None
        estimate, variance = covariance_leave_one_out(self._station_field(stations), self._station_covariance(stations), self.obs_error_var_, self.prior_var_, self.constraint)
        return self._prediction(estimate, variance, stations.background)
