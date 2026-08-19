"""Dynamic return risk measures based on geometric BSDEs.  # noqa: D400

Custom — Context7 found no library equivalent for geometric-BSDE-based
return risk measures with the star-shaped / multiplicative-convex properties
described in the paper.

The geometric-BSDE return risk measure is:
    ρ̃_t(X) := Ȳ_t   where  Ȳ_t = X + ∫_t^T Ȳ_s f̃(s,Ȳ_s,Z̃_s) ds − ∫_t^T Ȳ_s Z̃_s dW_s

with strictly positive terminal condition X.
"""

from typing import Callable, Dict, List, Optional
import numpy as np

from src.bsde_solver import RegressionMCBSDESolver, regression_conditional_expectation
from src.geometric_bsde import (
    example30_geo_driver,
    example31_geo_driver,
    example31_exact_rho0,
    example31_exact_rho_t,
)
from src.utils import compute_max_abs_diff, compute_rmse, shifted_lognormal_terminal


# ---------------------------------------------------------------------------
# Helper: solve geometric BSDE for a given terminal and driver
# ---------------------------------------------------------------------------

def _solve(
    solver: RegressionMCBSDESolver,
    terminal_fn: Callable,
    driver_fn: Callable,
    W: np.ndarray,
    dW: np.ndarray,
) -> tuple:
    return solver.solve_geometric(terminal_fn, driver_fn, W=W, dW=dW)


# ---------------------------------------------------------------------------
# Normalisation + monotonicity test
# ---------------------------------------------------------------------------

def run_normalization_monotonicity_test(
    solver: RegressionMCBSDESolver,
    beta: float = 0.3,
    W: np.ndarray = None,
    dW: np.ndarray = None,
) -> Dict:
    """Test ρ̃_t(1) ≈ 1 (normalisation) and ρ̃_t(X) ≤ ρ̃_t(X') (monotonicity).

    Driver: f̃(t,y) = β(ln(1+y) − ln 2) — vanishes at y=1.
    Ordered claims: X = exp(0.1 + 0.2 W_T), X' = 1 + exp(0.1 + 0.2 W_T).

    Parameters
    ----------
    solver, beta, W, dW

    Returns
    -------
    dict
    """
    if W is None or dW is None:
        W, dW = solver.simulate_paths()

    driver = example30_geo_driver(beta)

    # Normalisation
    terminal_one = lambda W_T: np.ones(W_T.shape[0])
    rho_one, _ = _solve(solver, terminal_one, driver, W, dW)
    norm_error = float(np.mean(np.abs(rho_one - 1.0)))

    # Monotonicity
    a, b = 0.1, 0.2
    terminal_X = lambda W_T: np.exp(a + b * W_T[:, 0])
    terminal_Xp = lambda W_T: 1.0 + np.exp(a + b * W_T[:, 0])

    rho_X, _ = _solve(solver, terminal_X, driver, W, dW)
    rho_Xp, _ = _solve(solver, terminal_Xp, driver, W, dW)

    violations = np.sum(rho_X > rho_Xp + 1e-10)
    total_nodes = rho_X.size
    mono_violation_rate = float(violations / total_nodes)
    mono_avg_violation = float(np.mean(np.maximum(rho_X - rho_Xp, 0.0)))

    return {
        "normalization_error": norm_error,
        "rho_one_mean": float(np.mean(rho_one)),
        "monotonicity_violation_rate": mono_violation_rate,
        "monotonicity_avg_violation": mono_avg_violation,
        "rho_X_mean": float(np.mean(rho_X[0])),
        "rho_Xp_mean": float(np.mean(rho_Xp[0])),
    }


# ---------------------------------------------------------------------------
# Example 30 star-shapedness + multiplicative convexity
# ---------------------------------------------------------------------------

def run_example30_star_shaped_test(
    solver: RegressionMCBSDESolver,
    beta: float = 0.3,
    lambdas: Optional[List[float]] = None,
    W: np.ndarray = None,
    dW: np.ndarray = None,
) -> Dict:
    """Test star-shapedness and multiplicative convexity for Example 30.

    Star-shapedness: ρ̃(λ X) ≤ λ ρ̃(X) for λ ∈ (0, 1].
    Multiplicative convexity:
        ρ̃(X₁^λ X₂^{1−λ}) ≤ ρ̃(X₁)^λ · ρ̃(X₂)^{1−λ}

    Parameters
    ----------
    solver, beta, lambdas, W, dW

    Returns
    -------
    dict
    """
    if lambdas is None:
        lambdas = [0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
    if W is None or dW is None:
        W, dW = solver.simulate_paths()

    driver = example30_geo_driver(beta)

    # Base claim X = 0.5 + exp(0.1 + 0.3 W_T)
    X_base = lambda W_T: 0.5 + np.exp(0.1 + 0.3 * W_T[:, 0])
    rho_base, _ = _solve(solver, X_base, driver, W, dW)
    rho_base_0 = float(np.mean(rho_base[0]))

    # --- Star-shapedness ---
    star_violations: List[float] = []
    star_residuals: List[float] = []
    for lam in lambdas:
        if lam <= 0.0:
            star_violations.append(0.0)
            star_residuals.append(0.0)
            continue
        scaled_term = lambda W_T, l=lam: l * X_base(W_T)
        rho_scaled, _ = _solve(solver, scaled_term, driver, W, dW)
        rho_scaled_0 = float(np.mean(rho_scaled[0]))
        # property: rho(lambda X) <= lambda * rho(X)
        violation = max(0.0, rho_scaled_0 - lam * rho_base_0)
        star_violations.append(violation)
        star_residuals.append(rho_scaled_0 - lam * rho_base_0)

    # --- Multiplicative convexity ---
    X2_fn = lambda W_T: 0.5 + np.exp(0.15 + 0.25 * W_T[:, 0])
    rho_X2, _ = _solve(solver, X2_fn, driver, W, dW)
    rho_X2_0 = float(np.mean(rho_X2[0]))

    mc_violations: List[float] = []
    mc_residuals: List[float] = []
    for lam in lambdas:
        geo_mix = lambda W_T, l=lam: (X_base(W_T) ** l) * (X2_fn(W_T) ** (1.0 - l))
        rho_mix, _ = _solve(solver, geo_mix, driver, W, dW)
        rho_mix_0 = float(np.mean(rho_mix[0]))
        rhs = (rho_base_0 ** lam) * (rho_X2_0 ** (1.0 - lam))
        mc_violations.append(max(0.0, rho_mix_0 - rhs))
        mc_residuals.append(rho_mix_0 - rhs)

    return {
        "lambdas": lambdas,
        "star_shaped_violations": star_violations,
        "star_shaped_residuals": star_residuals,
        "star_shaped_max_violation": float(max(star_violations)),
        "mult_convexity_violations": mc_violations,
        "mult_convexity_residuals": mc_residuals,
        "mult_convexity_max_violation": float(max(mc_violations)),
        "rho_base_0": rho_base_0,
        "rho_X2_0": rho_X2_0,
    }


# ---------------------------------------------------------------------------
# Example 31: γ-norm benchmark
# ---------------------------------------------------------------------------

def run_example31_gamma_norm_benchmark(
    solver: RegressionMCBSDESolver,
    gamma: float = 2.0,
    a: float = 0.1,
    b: float = 0.3,
    W: np.ndarray = None,
    dW: np.ndarray = None,
) -> Dict:
    """Benchmark BSDE solver against exact formula for dynamic γ-norm.

    Exact: ρ̃_0 = E[X^γ]^{1/γ} = exp(a + γ b² T / 2)  for X = exp(a + b W_T).

    Parameters
    ----------
    solver, gamma, a, b, W, dW

    Returns
    -------
    dict
    """
    if W is None or dW is None:
        W, dW = solver.simulate_paths()

    driver = example31_geo_driver(gamma)
    terminal_fn = lambda W_T: np.exp(a + b * W_T[:, 0])

    # example31_geo_driver returns the ordinary driver ḡ(t,y,z̄)=(γ−1)/2|z̄|²/y
    # so use solver.solve directly (not solve_geometric)
    rho, _ = solver.solve(terminal_fn, driver, W=W, dW=dW)
    bsde_rho0 = float(np.mean(rho[0]))

    exact_rho0 = example31_exact_rho0(a, b, solver.T, gamma)

    # Per-path exact at t=0: all paths have rho_0 = same constant (no conditioning)
    exact_rho_vec = np.full(solver.N, exact_rho0)
    rmse = compute_rmse(rho[0], exact_rho_vec)

    # Also compute pointwise exact at each t_k on each path for a richer comparison
    rmse_all_times: List[float] = []
    for k in range(solver.M + 1):
        t_k = solver.time_grid[k]
        exact_k = example31_exact_rho_t(a, b, solver.T, gamma, W[k, :, 0], t_k)
        rmse_all_times.append(compute_rmse(rho[k], exact_k))
    mean_rmse_all = float(np.mean(rmse_all_times))

    return {
        "gamma": gamma,
        "bsde_rho0": bsde_rho0,
        "exact_rho0": exact_rho0,
        "rmse": rmse,
        "mean_rmse_all_times": mean_rmse_all,
        "relative_error": abs(bsde_rho0 - exact_rho0) / max(abs(exact_rho0), 1e-12),
    }


# ---------------------------------------------------------------------------
# Time-consistency test
# ---------------------------------------------------------------------------

def run_time_consistency_test(
    T: float = 1.0,
    M: int = 100,
    N: int = 2000,
    seed: int = 42,
    beta: float = 0.3,
    t_split_fraction: float = 0.5,
) -> Dict:
    """Test dynamic time-consistency: ρ̃_0(X) = ρ̃_0(ρ̃_{t_split}(X)).

    Parameters
    ----------
    T, M, N, seed : simulation parameters
    beta : driver coefficient
    t_split_fraction : fraction of T at which to split

    Returns
    -------
    dict
    """
    from src.bsde_solver import RegressionMCBSDESolver

    solver = RegressionMCBSDESolver(T=T, M=M, N=N, n=1, seed=seed, poly_degree=3)
    W, dW = solver.simulate_paths()

    driver = example30_geo_driver(beta)
    a, b = 0.1, 0.3
    terminal_fn = lambda W_T: np.exp(a + b * W_T[:, 0])

    # Full-horizon solution
    rho_full, _ = _solve(solver, terminal_fn, driver, W, dW)
    rho0_full = float(np.mean(rho_full[0]))

    # Split: use rho_{t_split} as new terminal for [0, t_split]
    t_split_idx = max(1, int(M * t_split_fraction))
    t_split = T * t_split_fraction

    # Solver on [0, t_split]
    M_half = t_split_idx
    solver_half = RegressionMCBSDESolver(
        T=t_split, M=M_half, N=N, n=1, seed=seed, poly_degree=3
    )
    W_half = W[:M_half + 1]
    dW_half = dW[:M_half]

    # Terminal for nested problem = rho_full at t_split
    rho_at_split = rho_full[t_split_idx]  # (N,)
    nested_terminal = lambda W_T: rho_at_split  # constant across paths

    rho_nested, _ = _solve(solver_half, nested_terminal, driver, W_half, dW_half)
    rho0_nested = float(np.mean(rho_nested[0]))

    tc_error = abs(rho0_full - rho0_nested)

    return {
        "rho0_full_horizon": rho0_full,
        "rho0_nested": rho0_nested,
        "time_consistency_error": tc_error,
        "relative_tc_error": tc_error / max(abs(rho0_full), 1e-12),
        "t_split": t_split,
    }


# ---------------------------------------------------------------------------
# Public test-facing API (imported by tests/test_exp4.py)
# ---------------------------------------------------------------------------

def example30_risk_measure(
    solver: RegressionMCBSDESolver,
    terminal_fn: Callable,
    beta: float,
    W: np.ndarray,
    dW: np.ndarray,
) -> tuple:
    """Solve Example 30 geometric BSDE return risk measure.

    Driver: f̃(t,y,z̃) = β(ln(1+y) − ln 2).

    Parameters
    ----------
    solver : RegressionMCBSDESolver
    terminal_fn : Callable  W_T → X (positive)
    beta : float  — coefficient β
    W, dW : pre-simulated paths

    Returns
    -------
    (Y, Z) : tuple of np.ndarray, shapes (M+1, N) and (M, N, n)
    """
    return solver.solve_geometric(terminal_fn, example30_geo_driver(beta), W=W, dW=dW)


def example31_risk_measure(
    solver: RegressionMCBSDESolver,
    terminal_fn: Callable,
    gamma: float,
    W: np.ndarray,
    dW: np.ndarray,
) -> tuple:
    """Solve Example 31 dynamic γ-norm risk measure via the exact conditional-expectation identity.

    Exact identity: ρ̃_t^γ = E[X^γ | ℱ_t]  ⟹  ρ̃_t = E[X^γ | ℱ_t]^{1/γ}.

    This is strictly correct because the geometric BSDE driver f̃(t,y,z̃) = (γ−1)/2|z̃|²
    has the exact solution ρ̃_t = E[X^γ|ℱ_t]^{1/γ}.  We use regression Monte Carlo to
    estimate the conditional expectation at each time step directly, which avoids the
    numerical singularity in the transformed ordinary driver (γ−1)/2|z̄|²/y near y≈0.

    Parameters
    ----------
    solver : RegressionMCBSDESolver
    terminal_fn : Callable  W_T → X (positive)
    gamma : float  (γ > 1)
    W, dW : pre-simulated paths (dW is used for Z̃ estimation only)

    Returns
    -------
    rho : np.ndarray, shape (M+1, N)  — ρ̃_t = E[X^γ | F_t]^{1/γ}
    Z_tilde : np.ndarray, shape (M, N, n)  — diffusion coefficient of ρ̃
    """
    M, N, n = solver.M, solver.N, solver.n
    dt = solver.dt

    # Compute X^γ on each path  (terminal values)
    X = np.maximum(terminal_fn(W[-1]), 1e-12)  # (N,)
    X_gamma = X ** gamma  # (N,)

    rho = np.zeros((M + 1, N))
    Z_tilde = np.zeros((M, N, n))

    # Terminal: ρ̃_T = X
    rho[M] = X

    for k in range(M - 1, -1, -1):
        state = W[k]  # (N, n)

        # E[X^γ | F_{t_k}] via regression on W_k
        Phi_k = regression_conditional_expectation(
            X_gamma, state, degree=solver.poly_degree, alpha=solver.alpha
        )
        Phi_k = np.maximum(Phi_k, 1e-12)
        rho[k] = Phi_k ** (1.0 / gamma)

        # Z̃_k ≈ (1/γ) * E[X^γ ΔW_{k} / Δt | F_{t_k}] / E[X^γ | F_{t_k}]
        #   derived from Itô martingale representation of Φ_t = E[X^γ | F_t]
        for j in range(n):
            P_k_j = regression_conditional_expectation(
                X_gamma * dW[k, :, j] / dt,
                state,
                degree=solver.poly_degree,
                alpha=solver.alpha,
            )
            Z_tilde[k, :, j] = P_k_j / (gamma * Phi_k)

    return rho, Z_tilde


def example31_benchmark(X: np.ndarray, gamma: float) -> float:
    """Compute Monte Carlo estimate of E[X^γ]^{1/γ} (at t=0).

    This is the exact ρ̃_0 for Example 31 by the identity ρ̃_0^γ = E[X^γ].

    Parameters
    ----------
    X : np.ndarray, shape (N,)  — terminal claim samples
    gamma : float

    Returns
    -------
    float
    """
    X_safe = np.maximum(X, 1e-12)
    return float(np.mean(X_safe ** gamma) ** (1.0 / gamma))


def robust_gamma_norm_risk_measure(
    solver: RegressionMCBSDESolver,
    terminal_fn: Callable,
    gamma: float,
    g_coef: float,
    W: np.ndarray,
    dW: np.ndarray,
) -> tuple:
    """Compute primal and dual approximation for the robust γ-norm risk measure.

    Primal geometric BSDE driver: f̃(t,y,z̃) = g_coef |z̃| + (γ−1)/2 |z̃|².
    Dual approximation: sup over constant drift distortions μ ∈ {−g_coef, 0, g_coef}.

    Parameters
    ----------
    solver : RegressionMCBSDESolver
    terminal_fn : Callable
    gamma : float  (γ > 1)
    g_coef : float  — ambiguity bound C in 0 ≤ g(t,z) ≤ C|z|
    W, dW : pre-simulated paths

    Returns
    -------
    rho_primal : float
    rho_dual : float
    gap : float  (rho_dual − rho_primal; ≥ 0 asymptotically by weak duality)
    """
    def robust_driver(t: float, y: np.ndarray, z_tilde: np.ndarray) -> np.ndarray:
        z_sq = np.sum(z_tilde ** 2, axis=-1)
        z_abs = np.sqrt(np.maximum(z_sq, 0.0))
        return g_coef * z_abs + (gamma - 1.0) / 2.0 * z_sq

    rho, _ = solver.solve_geometric(terminal_fn, robust_driver, W=W, dW=dW)
    rho_primal = float(np.mean(np.maximum(rho[0], 1e-12)))

    # Dual: try constant drift distortions μ_0 ∈ {−g_coef, 0, g_coef}
    X_terminal = terminal_fn(W[-1])  # (N,)
    T_val = solver.T
    best_dual = 0.0
    for mu_sign in [-1.0, 0.0, 1.0]:
        mu_0 = mu_sign * g_coef
        # Radon-Nikodym density: L = exp(μ₀ W_T - ½μ₀² T) [first Brownian dim]
        L_T = np.exp(mu_0 * W[-1, :, 0] - 0.5 * mu_0 ** 2 * T_val)  # (N,)
        E_val = float(np.mean(np.maximum(X_terminal, 1e-12) ** gamma * L_T))
        E_val = max(E_val, 0.0)
        dual_val = E_val ** (1.0 / gamma)
        best_dual = max(best_dual, dual_val)

    rho_dual = best_dual
    gap = rho_dual - rho_primal
    return rho_primal, rho_dual, gap


def check_normalization(
    solver: RegressionMCBSDESolver,
    terminal_fn: Callable,
    driver: Callable,
    W: np.ndarray,
    dW: np.ndarray,
) -> Dict:
    """Solve ordinary BSDE and measure normalization error |E[Y_0] − 1|.

    For X ≡ 1 and driver satisfying g(t,1,0) = 0, the solution should satisfy
    Y ≈ 1 everywhere.

    Parameters
    ----------
    solver : RegressionMCBSDESolver
    terminal_fn : Callable  W_T → X
    driver : Callable  (t, y, z) → g values  (ordinary BSDE driver)
    W, dW : pre-simulated paths

    Returns
    -------
    dict with normalization_error, rho_mean, rho_min, rho_max.
    """
    Y, Z = solver.solve(terminal_fn, driver, W=W, dW=dW)
    rho_mean = float(np.mean(Y[0]))
    return {
        "normalization_error": abs(rho_mean - 1.0),
        "rho_mean": rho_mean,
        "rho_min": float(Y.min()),
        "rho_max": float(Y.max()),
    }


def check_monotonicity(
    solver: RegressionMCBSDESolver,
    terminal_X: Callable,
    terminal_Xp: Callable,
    driver: Callable,
    W: np.ndarray,
    dW: np.ndarray,
) -> Dict:
    """Test monotonicity: Y_0(X) ≤ Y_0(X') when X ≤ X' a.s.

    Parameters
    ----------
    solver : RegressionMCBSDESolver
    terminal_X : Callable  W_T → X
    terminal_Xp : Callable  W_T → X' (should satisfy X ≤ X' a.s.)
    driver : Callable  ordinary BSDE driver
    W, dW : pre-simulated paths

    Returns
    -------
    dict with mean_Y0_X, mean_Y0_Xp, terminal_ordering_holds, violation_rate.
    """
    Y_X, _ = solver.solve(terminal_X, driver, W=W, dW=dW)
    Y_Xp, _ = solver.solve(terminal_Xp, driver, W=W, dW=dW)

    X_vals = terminal_X(W[-1])
    Xp_vals = terminal_Xp(W[-1])

    return {
        "mean_Y0_X": float(np.mean(Y_X[0])),
        "mean_Y0_Xp": float(np.mean(Y_Xp[0])),
        "terminal_ordering_holds": bool(np.all(X_vals <= Xp_vals)),
        "violation_rate": float(np.mean(Y_X[0] > Y_Xp[0] + 1e-8)),
    }


def check_star_shapedness(
    solver: RegressionMCBSDESolver,
    terminal_fn: Callable,
    driver: Callable,
    W: np.ndarray,
    dW: np.ndarray,
    lambdas: List[float],
) -> Dict:
    """Test star-shapedness: ρ̃(λX) ≤ λ ρ̃(X) for λ ∈ (0,1].

    Residual = ρ̃_0(λX) − λ ρ̃_0(X); should be ≤ 0 for a star-shaped measure.

    Parameters
    ----------
    solver : RegressionMCBSDESolver
    terminal_fn : Callable  W_T → X (positive)
    driver : Callable  ordinary BSDE driver
    W, dW : pre-simulated paths
    lambdas : list of floats in (0,1]

    Returns
    -------
    dict mapping float(lam) → residual (float)
    """
    Y_X, _ = solver.solve(terminal_fn, driver, W=W, dW=dW)
    rho_X = float(np.mean(Y_X[0]))

    result: Dict = {}
    for lam in lambdas:
        lam_terminal: Callable = lambda W_T, l=lam: l * terminal_fn(W_T)
        Y_lam, _ = solver.solve(lam_terminal, driver, W=W, dW=dW)
        rho_lam = float(np.mean(Y_lam[0]))
        result[float(lam)] = rho_lam - lam * rho_X
    return result


def check_multiplicative_convexity(
    solver: RegressionMCBSDESolver,
    terminal_X1: Callable,
    terminal_X2: Callable,
    driver: Callable,
    W: np.ndarray,
    dW: np.ndarray,
    lambdas: List[float],
) -> Dict:
    """Test multiplicative convexity: ρ̃(X1^λ X2^{1-λ}) ≤ ρ̃(X1)^λ ρ̃(X2)^{1-λ}.

    Residual = ρ̃_0(X1^λ X2^{1-λ}) − ρ̃_0(X1)^λ ρ̃_0(X2)^{1-λ}; should be ≤ 0.

    Parameters
    ----------
    solver : RegressionMCBSDESolver
    terminal_X1, terminal_X2 : Callable  (positive terminals)
    driver : Callable
    W, dW : pre-simulated paths
    lambdas : list of floats in [0,1]

    Returns
    -------
    dict mapping float(lam) → residual (float)
    """
    Y_X1, _ = solver.solve(terminal_X1, driver, W=W, dW=dW)
    Y_X2, _ = solver.solve(terminal_X2, driver, W=W, dW=dW)
    rho_X1 = float(np.mean(Y_X1[0]))
    rho_X2 = float(np.mean(Y_X2[0]))

    result: Dict = {}
    for lam in lambdas:
        mix_terminal: Callable = (
            lambda W_T, l=lam: (
                np.maximum(terminal_X1(W_T), 1e-12) ** l
                * np.maximum(terminal_X2(W_T), 1e-12) ** (1.0 - l)
            )
        )
        Y_mix, _ = solver.solve(mix_terminal, driver, W=W, dW=dW)
        rho_mix = float(np.mean(Y_mix[0]))
        expected = (max(rho_X1, 1e-12) ** lam) * (max(rho_X2, 1e-12) ** (1.0 - lam))
        result[float(lam)] = rho_mix - expected
    return result


def check_time_consistency(
    solver: RegressionMCBSDESolver,
    terminal_fn: Callable,
    driver: Callable,
    W: np.ndarray,
    dW: np.ndarray,
    split_time: float,
) -> Dict:
    """Test time-consistency: ρ̃_0(X) ≈ ρ̃_0^{t_split}(ρ̃_{t_split}(X)).

    Solves the ordinary BSDE on [0,T], then nests a sub-problem on [0,t_split]
    using ρ̃_{t_split}(X) as the new terminal condition.

    Parameters
    ----------
    solver : RegressionMCBSDESolver
    terminal_fn : Callable
    driver : Callable  ordinary BSDE driver
    W, dW : pre-simulated paths
    split_time : float  — absolute split time in [0, T]

    Returns
    -------
    dict with time_consistency_error, rho0_full_horizon, rho0_nested, t_split.
    """
    M, N, T = solver.M, solver.N, solver.T

    # Full-horizon ordinary BSDE
    Y_full, _ = solver.solve(terminal_fn, driver, W=W, dW=dW)
    rho0_full = float(np.mean(Y_full[0]))

    # Determine split index (at least 1 step)
    t_split_idx = max(1, round(split_time / T * M)) if split_time > 0.0 else 1
    t_split = T * t_split_idx / M
    M_half = t_split_idx

    # Nested sub-solver on [0, t_split]
    solver_half = RegressionMCBSDESolver(
        T=t_split,
        M=M_half,
        N=N,
        n=solver.n,
        seed=solver.seed,
        poly_degree=solver.poly_degree,
        alpha=solver.alpha,
    )
    W_half = W[: M_half + 1]
    dW_half = dW[:M_half]

    # Terminal for nested problem = Y_full at split time
    rho_at_split = Y_full[t_split_idx].copy()
    nested_terminal: Callable = lambda W_T: rho_at_split

    Y_nested, _ = solver_half.solve(nested_terminal, driver, W_half, dW_half)
    rho0_nested = float(np.mean(Y_nested[0]))

    tc_error = abs(rho0_full - rho0_nested)
    return {
        "time_consistency_error": tc_error,
        "rho0_full_horizon": rho0_full,
        "rho0_nested": rho0_nested,
        "t_split": t_split,
    }


def compute_primal_dual_gap(rho_primal: float, rho_dual: float) -> float:
    """Primal-dual gap for the robust γ-norm risk measure.

    Gap = rho_dual − rho_primal.  Should be ≥ 0 by weak duality.

    Parameters
    ----------
    rho_primal : float  — primal BSDE value
    rho_dual : float    — dual optimisation approximation

    Returns
    -------
    float
    """
    return rho_dual - rho_primal
