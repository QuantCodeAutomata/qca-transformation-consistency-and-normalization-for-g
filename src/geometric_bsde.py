"""Geometric BSDE specific drivers and test helpers.

Custom — Context7 found no library equivalent (geometric BSDE paper methodology).
"""

from typing import Callable, Dict, Tuple
import numpy as np

from src.bsde_solver import RegressionMCBSDESolver
from src.utils import (
    compute_max_abs_diff,
    compute_min_value,
    compute_positivity_violation_rate,
    compute_rmse,
)


# ---------------------------------------------------------------------------
# Driver factories
# ---------------------------------------------------------------------------

def example30_geo_driver(beta: float) -> Callable:
    """Return geometric BSDE driver for Example 30.

    f̃(t, y, z̃) = β (ln(1 + y) − ln 2)

    Chosen so that f̃(t, 1, 0) = β (ln 2 − ln 2) = 0, satisfying the
    normalisation condition.  (Paper step-3 requirement.)

    Parameters
    ----------
    beta : float
        Positive coefficient β_t (treated as constant here).

    Returns
    -------
    driver : Callable(t, y, z_tilde) → np.ndarray shape (N,)
    """

    def driver(t: float, y: np.ndarray, z_tilde: np.ndarray) -> np.ndarray:
        # y: (N,), z_tilde: (N, n)
        y_safe = np.maximum(y, 1e-12)
        return beta * (np.log(1.0 + y_safe) - np.log(2.0))

    return driver


def example31_geo_driver(gamma: float) -> Callable:
    """Return the ordinary BSDE driver for Example 31 (dynamic γ-norm).

    The geometric BSDE for the γ-norm risk measure has geometric driver
        f̃(t, y, z̃) = (γ − 1)/2 |z̃|²
    which, after the standard transformation Z̄ = ρ̃ Z̃, yields the
    equivalent ordinary (one-driver) BSDE driver:
        ḡ(t, y, z̄) = (γ − 1)/2 |z̄|² / y

    This formulation is used directly with ``RegressionMCBSDESolver.solve``
    and has the exact solution ρ̃_t = E[X^γ | ℱ_t]^{1/γ}.

    A numerical floor of 0.1 on y prevents singular blowup from regression
    estimation errors; for strictly positive terminal conditions bounded away
    from zero (e.g. exp-type) this floor is never attained in expectation.

    Parameters
    ----------
    gamma : float  (γ > 1)

    Returns
    -------
    driver : Callable(t, y, z_bar) → np.ndarray shape (N,)
        Ordinary BSDE driver ḡ(t, y, z̄) = (γ − 1)/2 |z̄|² / y.
    """

    def driver(t: float, y: np.ndarray, z_bar: np.ndarray) -> np.ndarray:
        # y: (N,), z_bar: (N, n)
        y_safe = np.maximum(y, 0.1)  # floor: well below min realistic Y (~0.4)
        z_sq = np.sum(z_bar ** 2, axis=-1)
        return (gamma - 1.0) / 2.0 * z_sq / y_safe

    return driver


def example31_exact_rho0(a: float, b: float, T: float, gamma: float) -> float:
    """Exact ρ̃_0 for Example 31 with X = exp(a + b W_T).

    Since E[X^γ] = exp(γ a + γ² b² T / 2) for X = exp(a + b W_T):
        ρ̃_0 = E[X^γ]^{1/γ} = exp(a + γ b² T / 2)

    Parameters
    ----------
    a, b : float
        Log-normal parameters of terminal condition X = exp(a + b W_T).
    T : float
        Time horizon.
    gamma : float

    Returns
    -------
    float
    """
    return float(np.exp(a + gamma * b ** 2 * T / 2.0))


def example31_exact_rho_t(
    a: float, b: float, T: float, gamma: float, W_t: np.ndarray, t: float
) -> np.ndarray:
    """Exact ρ̃_t for Example 31 at time t on paths W_t.

    ρ̃_t = E[X^γ | ℱ_t]^{1/γ} = exp(a + b W_t + γ b² (T − t) / 2)

    Parameters
    ----------
    a, b : float
    T : float
    gamma : float
    W_t : np.ndarray, shape (N,)  — W_{t} (first dimension).
    t : float

    Returns
    -------
    rho_t : np.ndarray, shape (N,)
    """
    return np.exp(a + b * W_t + gamma * b ** 2 * (T - t) / 2.0)


# ---------------------------------------------------------------------------
# Normalisation test
# ---------------------------------------------------------------------------

def normalization_test(
    solver: RegressionMCBSDESolver,
    beta: float = 0.5,
    W: np.ndarray = None,
    dW: np.ndarray = None,
) -> Dict:
    """Verify that X ≡ 1 and f̃(·,1,0) = 0 imply ρ̃_t ≈ 1 and Z̃_t ≈ 0.

    Parameters
    ----------
    solver : RegressionMCBSDESolver
    beta : float
    W, dW : optional pre-simulated paths.

    Returns
    -------
    dict with normalization_error, z_norm, rho_mean, rho_min, rho_max.
    """
    terminal_fn = lambda W_T: np.ones(W_T.shape[0])
    driver = example30_geo_driver(beta)
    rho, Z_tilde = solver.solve_geometric(terminal_fn, driver, W=W, dW=dW)

    norm_error = float(np.mean(np.abs(rho - 1.0)))
    z_norm = float(np.mean(np.sqrt(np.sum(Z_tilde ** 2, axis=-1))))
    return {
        "normalization_error": norm_error,
        "z_norm": z_norm,
        "rho_mean": float(np.mean(rho)),
        "rho_min": float(rho.min()),
        "rho_max": float(rho.max()),
        "positivity_violation_rate": compute_positivity_violation_rate(rho),
    }


# ---------------------------------------------------------------------------
# Transformation consistency test
# ---------------------------------------------------------------------------

def transformation_consistency_test(
    solver: RegressionMCBSDESolver,
    terminal_fn: Callable,
    geo_driver_fn: Callable,
    W: np.ndarray = None,
    dW: np.ndarray = None,
) -> Dict:
    """Compare direct geometric BSDE vs ordinary BSDE after transformation.

    Method 1 — solve geometric BSDE via solve_geometric (which internally
    transforms Z̄ = ρ̃ Z̃ and calls the ordinary solver).

    Method 2 — manually build the ordinary driver ḡ(t, y, z̄) = y f̃(t, y, z̄/y)
    and call the ordinary solver, then reconstruct Z̃ = Z̄/ρ̃.

    Both methods must agree up to regression discretisation error.

    Parameters
    ----------
    solver : RegressionMCBSDESolver
    terminal_fn : Callable  W_T → X
    geo_driver_fn : Callable  (t, y, z_tilde) → f̃ values
    W, dW : optional pre-simulated paths

    Returns
    -------
    dict with Y_rmse, Z_rmse, Y_max_diff, Z_max_diff.
    """
    if W is None or dW is None:
        W, dW = solver.simulate_paths()

    # Method 1: geometric solver (reference)
    rho1, Z_tilde1 = solver.solve_geometric(terminal_fn, geo_driver_fn, W=W, dW=dW)

    # Method 2: build ordinary driver explicitly
    def ordinary_driver(t: float, y: np.ndarray, zbar: np.ndarray) -> np.ndarray:
        y_safe = np.maximum(y, 1e-12)
        z_tilde = zbar / y_safe[:, np.newaxis]
        return y_safe * geo_driver_fn(t, y_safe, z_tilde)

    rho2, Zbar2 = solver.solve(terminal_fn, ordinary_driver, W=W, dW=dW)
    rho2_safe = np.maximum(rho2[:-1], 1e-12)
    Z_tilde2 = Zbar2 / rho2_safe[:, :, np.newaxis]

    y_rmse = compute_rmse(rho1, rho2)
    z_rmse = compute_rmse(
        Z_tilde1.reshape(-1), Z_tilde2.reshape(-1)
    )
    y_max = compute_max_abs_diff(rho1, rho2)
    z_max = compute_max_abs_diff(Z_tilde1.reshape(-1), Z_tilde2.reshape(-1))

    return {
        "Y_rmse": y_rmse,
        "Z_rmse": z_rmse,
        "Y_max_diff": y_max,
        "Z_max_diff": z_max,
        "rho1_min": float(rho1.min()),
        "rho2_min": float(rho2.min()),
    }
