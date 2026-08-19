"""Two-driver BSDE reduction to one-driver BSDE.

Custom — Context7 found no library equivalent for two-driver BSDE systems
with the LN-Q growth structure described in the paper.

The two-driver BSDE is:
    Y_t = X + ∫_t^T g₁(s, Y_s, Z_s) ds − ∫_t^T g₂(s, Y_s, Z_s) dW_s

with diffusion driver g₂(t, y, z) = y Λ z  (scalar Λ in 1-D).

Reduction:
    V_t = g₂(t, Y_t, Z_t) = Y_t Λ Z_t
    g₂⁻¹(t, y, v) = v / (y Λ)
    Reduced driver: g(t, y, v) = g₁(t, y, g₂⁻¹(t, y, v)) = g₁(t, y, v/(yΛ))
"""

from typing import Callable, Dict
import numpy as np

from src.bsde_solver import RegressionMCBSDESolver
from src.utils import compute_max_abs_diff, compute_rmse


# ---------------------------------------------------------------------------
# g₂ and its inverse
# ---------------------------------------------------------------------------

def make_g2(Lambda: float = 1.0) -> Callable:
    """Return diffusion driver g₂(t, y, z) = y Λ z.

    Parameters
    ----------
    Lambda : float
        Uniformly invertible scalar transmission coefficient (Λ > 0).

    Returns
    -------
    Callable (t, y, z) → array shape (N,)
    """

    def g2(t: float, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        # z: (N, n), y: (N,)
        return y[:, np.newaxis] * Lambda * z  # (N, n)

    return g2


def make_g2_inverse(Lambda: float = 1.0) -> Callable:
    """Return g₂⁻¹(t, y, v) = v / (y Λ).

    Parameters
    ----------
    Lambda : float

    Returns
    -------
    Callable (t, y, v) → array shape (N, n)
    """

    def g2_inv(t: float, y: np.ndarray, v: np.ndarray) -> np.ndarray:
        y_safe = np.where(np.abs(y) < 1e-12, 1e-12 * np.sign(y + 1e-13), y)
        return v / (y_safe[:, np.newaxis] * Lambda)

    return g2_inv


# ---------------------------------------------------------------------------
# LN-Q compatible one-driver g₁
# ---------------------------------------------------------------------------

def make_lnq_g1(
    alpha: float = 0.1,
    beta: float = 0.1,
    gamma_coef: float = 0.05,
    delta: float = 0.0,
) -> Callable:
    """LN-Q growth driver g₁(t, y, z) = α y + β y |ln y| + γ |z| + δ |z|²/y.

    Satisfies |g₁(t,y,z)| ≤ α y + β y|ln y| + γ|z| + δ|z|²/y for y > 0.

    Parameters
    ----------
    alpha, beta, gamma_coef, delta : float
        Growth coefficients.

    Returns
    -------
    Callable (t, y, z) → array shape (N,)
    """

    def g1(t: float, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        # y: (N,), z: (N, n)
        y_safe = np.maximum(y, 1e-12)
        abs_lny = np.abs(np.log(y_safe))
        z2 = np.sum(z ** 2, axis=-1)  # (N,)
        abs_z = np.sqrt(z2)
        return (
            alpha * y_safe
            + beta * y_safe * abs_lny
            + gamma_coef * abs_z
            + delta * z2 / y_safe
        )

    return g1


# ---------------------------------------------------------------------------
# Reduction test
# ---------------------------------------------------------------------------

def two_driver_reduction_test(
    solver: RegressionMCBSDESolver,
    terminal_fn: Callable,
    g1_fn: Callable,
    Lambda: float = 1.0,
    W: np.ndarray = None,
    dW: np.ndarray = None,
) -> Dict:
    """Test reduction of two-driver BSDE to one-driver BSDE.

    **Method 1 — Geometric representation:**
    g₂(t,y,z) = y Λ z means the diffusion term is y Λ Z dW, which is the
    geometric BSDE form with Λ Z̃ = Λ Z (Z̃ = Z).  We encode this as a
    geometric BSDE with geo driver f̃(t,y,z̃) = g₁(t, y, z̃/Λ) / y.

    **Method 2 — Reduced one-driver BSDE:**
    V = y Λ Z  ⟹  Z = V/(yΛ).
    Reduced driver: g(t,y,v) = g₁(t, y, v/(yΛ)).

    Parameters
    ----------
    solver : RegressionMCBSDESolver
    terminal_fn : Callable  W_T → X (strictly positive)
    g1_fn : Callable  (t, y, z) → values
    Lambda : float  transmission coefficient
    W, dW : optional pre-simulated paths

    Returns
    -------
    dict with Y_rmse, Z_rmse, Y_max_diff, Z_max_diff.
    """
    if W is None or dW is None:
        W, dW = solver.simulate_paths()

    g2_inv_fn = make_g2_inverse(Lambda)

    # -------- Method 1: Geometric BSDE with f̃(t,y,ztilde) = g1(t,y,ztilde/Λ)/y -------
    def geo_driver_from_two(
        t: float, y: np.ndarray, z_tilde: np.ndarray
    ) -> np.ndarray:
        # z_tilde here represents Λ Z in geometric notation; recover Z = z_tilde/Λ
        y_safe = np.maximum(y, 1e-12)
        z_from_ztilde = z_tilde / Lambda  # (N, n)
        return g1_fn(t, y_safe, z_from_ztilde) / y_safe

    rho_direct, Ztilde_direct = solver.solve_geometric(
        terminal_fn, geo_driver_from_two, W=W, dW=dW
    )
    # In geometric representation Z̃ = Λ Z, so Z = Z̃ / Λ
    Z_direct = Ztilde_direct / Lambda  # (M, N, n)

    # -------- Method 2: Reduced one-driver BSDE ---------
    def reduced_driver(t: float, y: np.ndarray, v: np.ndarray) -> np.ndarray:
        z_reconstructed = g2_inv_fn(t, y, v)  # (N, n)
        return g1_fn(t, y, z_reconstructed)

    Y_reduced, V_reduced = solver.solve(terminal_fn, reduced_driver, W=W, dW=dW)
    # Reconstruct Z from V: Z = V / (Y Λ)
    Y_safe = np.maximum(np.abs(Y_reduced[:-1]), 1e-12)
    Z_reconstructed = V_reduced / (Y_safe[:, :, np.newaxis] * Lambda)  # (M, N, n)

    y_rmse = compute_rmse(rho_direct, Y_reduced)
    z_rmse = compute_rmse(Z_direct.reshape(-1), Z_reconstructed.reshape(-1))
    y_max = compute_max_abs_diff(rho_direct, Y_reduced)
    z_max = compute_max_abs_diff(Z_direct.reshape(-1), Z_reconstructed.reshape(-1))

    return {
        "Y_rmse": y_rmse,
        "Z_rmse": z_rmse,
        "Y_max_diff": y_max,
        "Z_max_diff": z_max,
        "Y_direct_min": float(rho_direct.min()),
        "Y_reduced_min": float(Y_reduced.min()),
    }
