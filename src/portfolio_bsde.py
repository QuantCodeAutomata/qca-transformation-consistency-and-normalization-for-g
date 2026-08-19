"""Portfolio Optimization via Two-Driver BSDE Opportunity Process.

Custom — Context7 found no library equivalent for the two-driver BSDE
opportunity-process portfolio optimisation described in the paper.

The admissibility condition is:
    f_t^p = p_t · θ_t − ½|p_t|² ≥ 0

For the family p_t = c θ_t:
    f_t^p = c(1 − c/2)|θ_t|² ≥ 0  ⟺  c ∈ [0, 2]

The opportunity process Y^p solves the two-driver BSDE:
    Y_t^p = ξ + ∫_t^T g₁^p(s,Y_s^p,Z_s^p) ds − ∫_t^T g₂(s,Y_s^p,Z_s^p) dW_s

with
    g₁^p(t,y,z) = y ln(1+y) + f_t^p y + ½ y |Λ z|²
    g₂(t,y,z)   = y Λ z

Reduction to one-driver BSDE via V = g₂(t,Y,Z) = Y Λ Z:
    g(t,y,v) = y ln(1+y) + f_t^p y + ½ y |v/y|²
             = y ln(1+y) + f_t^p y + ½ |v|²/y  (when n=1)
"""

from typing import Callable, Dict, List, Optional
import numpy as np

from src.bsde_solver import RegressionMCBSDESolver
from src.utils import simulate_brownian, lognormal_terminal


# ---------------------------------------------------------------------------
# Admissibility check
# ---------------------------------------------------------------------------

def admissibility_check(
    c: float,
    theta_paths: np.ndarray,  # (M, N, n)
) -> Dict:
    """Check admissibility for control p = c θ.

    f_t^p = p_t · θ_t − ½|p_t|² = c(1−c/2)|θ_t|²

    Parameters
    ----------
    c : float
        Control scale.
    theta_paths : np.ndarray, shape (M, N, n)
        Market price of risk process on grid.

    Returns
    -------
    dict with min_f, violation_rate, all_admissible.
    """
    theta2 = np.sum(theta_paths ** 2, axis=-1)  # (M, N)
    f_p = c * (1.0 - c / 2.0) * theta2
    min_f = float(f_p.min())
    violation_rate = float(np.mean(f_p < -1e-12))
    return {
        "min_f": min_f,
        "violation_rate": violation_rate,
        "all_admissible": min_f >= -1e-12,
        "mean_f": float(f_p.mean()),
    }


# ---------------------------------------------------------------------------
# Reduced one-driver BSDE driver for the opportunity process
# ---------------------------------------------------------------------------

def make_opportunity_reduced_driver(
    c: float,
    theta_paths: np.ndarray,  # (M, N, n)  pre-computed theta values
    Lambda: float,
    k_ref: int,  # current time index (used externally via closure list)
) -> Callable:
    """
    Factory for the reduced driver at a given time step.

    Reduced driver (n=1 for simplicity):
        g(t, y, v) = y ln(1+y) + f_t^p y + ½|v|²/y

    where f_t^p = c(1-c/2)|θ_t|².

    Note: this returns a single-step driver that is re-built for each k,
    OR we pass k as a mutable container so the closure always uses the
    current time step.

    Parameters
    ----------
    c : float
    theta_paths : (M, N, n)
    Lambda : float
    k_ref : int  (unused here; driver captures theta_paths directly)

    Returns
    -------
    Callable(t, y, v) → np.ndarray shape (N,)
    """
    theta2_all = np.sum(theta_paths ** 2, axis=-1)  # (M, N)

    def driver(t: float, y: np.ndarray, v: np.ndarray, k: int) -> np.ndarray:
        y_safe = np.maximum(y, 1e-12)
        f_p = c * (1.0 - c / 2.0) * theta2_all[k]  # (N,)
        v2 = np.sum(v ** 2, axis=-1)  # (N,)
        return y_safe * np.log(1.0 + y_safe) + f_p * y_safe + 0.5 * v2 / y_safe

    return driver


# ---------------------------------------------------------------------------
# Opportunity BSDE solver (time-step-aware reduced driver)
# ---------------------------------------------------------------------------

def solve_opportunity_bsde(
    solver: RegressionMCBSDESolver,
    terminal_fn: Callable,
    c: float,
    theta_paths: np.ndarray,
    Lambda: float,
    W: np.ndarray,
    dW: np.ndarray,
) -> tuple:
    """Solve the opportunity BSDE for control p = c θ.

    The reduced driver depends on the current time-step index k, so we
    implement a custom backward loop here instead of using solver.solve().

    Parameters
    ----------
    solver : RegressionMCBSDESolver
    terminal_fn : Callable  W_T → ξ (shape (N,))
    c : float  control scale
    theta_paths : (M, N, n)
    Lambda : float
    W, dW : (M+1, N, n) and (M, N, n) — pre-simulated paths

    Returns
    -------
    Y : np.ndarray, shape (M+1, N)
    V : np.ndarray, shape (M, N, n)   (V = g₂(t,Y,Z) = Y Λ Z)
    """
    M, N, n = solver.M, solver.N, solver.n
    dt = solver.dt
    theta2_all = np.sum(theta_paths ** 2, axis=-1)  # (M, N)

    Y = np.zeros((M + 1, N))
    V = np.zeros((M, N, n))

    Y[M] = terminal_fn(W[M])

    for k in range(M - 1, -1, -1):
        state = W[k]  # (N, n)

        # Estimate V[k] = E[Y[k+1] * dW[k+1] / dt | F_{t_k}] (per dimension)
        for j in range(n):
            target_v = Y[k + 1] * dW[k, :, j] / dt
            from src.bsde_solver import regression_conditional_expectation
            V[k, :, j] = regression_conditional_expectation(
                target_v, state, degree=solver.poly_degree, alpha=solver.alpha
            )

        # Evaluate reduced driver
        y_k1 = Y[k + 1]
        y_safe = np.maximum(y_k1, 1e-12)
        f_p = c * (1.0 - c / 2.0) * theta2_all[k]  # (N,)
        v2 = np.sum(V[k] ** 2, axis=-1)
        driver_val = y_safe * np.log(1.0 + y_safe) + f_p * y_safe + 0.5 * v2 / y_safe

        target_y = y_k1 + driver_val * dt
        from src.bsde_solver import regression_conditional_expectation
        Y[k] = regression_conditional_expectation(
            target_y, state, degree=solver.poly_degree, alpha=solver.alpha
        )

    return Y, V


# ---------------------------------------------------------------------------
# Full portfolio experiment
# ---------------------------------------------------------------------------

def run_portfolio_optimization_experiment(
    T: float = 1.0,
    M: int = 50,
    N: int = 2000,
    n: int = 1,
    seed: int = 42,
    theta_val: float = 0.5,
    Lambda_val: float = 1.0,
    x0: float = 1.0,
    c_grid: Optional[List[float]] = None,
    xi_fn: Optional[Callable] = None,
) -> Dict:
    """Run the full portfolio BSDE experiment.

    Parameters
    ----------
    T, M, N, n, seed : simulation settings
    theta_val : constant market price of risk (scalar, applied to each dim)
    Lambda_val : scalar transmission coefficient
    x0 : initial wealth
    c_grid : list of control scale values (default: 0, 0.25, …, 2.0)
    xi_fn : terminal claim ξ (default: ξ ≡ 1)

    Returns
    -------
    dict
    """
    if c_grid is None:
        c_grid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]

    solver = RegressionMCBSDESolver(T=T, M=M, N=N, n=n, seed=seed, poly_degree=3)
    W, dW = solver.simulate_paths()

    # Constant theta process  (M, N, n)
    theta_paths = np.full((M, N, n), theta_val / np.sqrt(n))

    if xi_fn is None:
        terminal_fn = lambda W_T: np.ones(W_T.shape[0])
    else:
        terminal_fn = xi_fn

    V0p_list: List[float] = []
    admissibility_list: List[Dict] = []

    for c in c_grid:
        adm = admissibility_check(c, theta_paths)
        admissibility_list.append(adm)

        Y_opp, V_opp = solve_opportunity_bsde(
            solver, terminal_fn, c, theta_paths, Lambda_val, W, dW
        )
        Y0_mean = float(np.mean(np.maximum(Y_opp[0], 1e-12)))
        V0p = float(np.log(x0 * Y0_mean))
        V0p_list.append(V0p)

    # Optimal c: maximises V_0^p
    best_idx = int(np.argmax(V0p_list))
    optimal_c = c_grid[best_idx]
    V0_theta = V0p_list[c_grid.index(1.0)] if 1.0 in c_grid else V0p_list[best_idx]
    utility_gaps = [V0_theta - v for v in V0p_list]

    return {
        "c_values": c_grid,
        "V0p_values": V0p_list,
        "optimal_c": optimal_c,
        "V0p_at_theta": V0_theta,
        "utility_gaps": utility_gaps,
        "admissibility": admissibility_list,
    }


# ---------------------------------------------------------------------------
# Public helper functions for tests (Exp 3 test API)
# ---------------------------------------------------------------------------

def check_admissibility(
    p_path: np.ndarray,   # (M, N) — scalar-valued control path
    theta_path: np.ndarray,  # (M, N) — scalar-valued market price of risk
) -> tuple:
    """Check admissibility condition f^p = p·θ − ½|p|² ≥ 0 (scalar 1-D case).

    Parameters
    ----------
    p_path : np.ndarray, shape (M, N)
    theta_path : np.ndarray, shape (M, N)

    Returns
    -------
    admissible : bool
        True iff all f_p ≥ −1e-10.
    f_p : np.ndarray, shape (M, N)
    """
    f_p = p_path * theta_path - 0.5 * p_path ** 2
    admissible = bool(np.all(f_p >= -1e-10))
    return admissible, f_p


def simulate_wealth(
    W: np.ndarray,      # (M+1, N, n)
    dW: np.ndarray,     # (M, N, n)
    dt: float,
    x0: float,
    theta_val: float,
    c: float,
) -> tuple:
    """Simulate log-wealth and wealth for control p = c θ via exact log-dynamics.

    d ln X_t = p_t · dW_t + f_t^p dt
    where p_t = c θ/√n per dimension, f_t^p = c(1−c/2)|θ|²/n × n = c(1−c/2)θ².

    Parameters
    ----------
    W : (M+1, N, n)
    dW : (M, N, n)
    dt : float
    x0 : float
    theta_val : float  — scalar market price of risk magnitude
    c : float  — control scale

    Returns
    -------
    X_t : np.ndarray, shape (M+1, N)
    log_X_t : np.ndarray, shape (M+1, N)
    """
    M, N, n = dW.shape
    theta_per_dim = theta_val / np.sqrt(n)
    p_per_dim = c * theta_per_dim
    # f_t^p = Σ_j p_j θ_j - 0.5 Σ_j p_j² = n * p_per_dim * theta_per_dim - 0.5 n p_per_dim²
    #       = c(1-c/2) theta_val²
    f_p_dt = c * (1.0 - c / 2.0) * (theta_val ** 2) * dt

    log_X = np.zeros((M + 1, N))
    log_X[0] = np.log(x0)
    for k in range(M):
        brownian_term = np.sum(p_per_dim * dW[k], axis=-1)  # (N,)
        log_X[k + 1] = log_X[k] + brownian_term + f_p_dt

    X_t = np.exp(log_X)
    return X_t, log_X


def compute_log_wealth(X_t: np.ndarray) -> np.ndarray:
    """Return ln(X_t).

    Parameters
    ----------
    X_t : np.ndarray

    Returns
    -------
    np.ndarray
    """
    return np.log(np.maximum(X_t, 1e-300))


def portfolio_opportunity_bsde(
    solver: RegressionMCBSDESolver,
    W: np.ndarray,
    dW: np.ndarray,
    x0: float,
    theta_val: float,
    c: float,
    Lambda: float,
    xi_fn: Optional[Callable] = None,
) -> Dict:
    """Solve the opportunity BSDE for control p = c θ and return scalar summaries.

    Parameters
    ----------
    solver : RegressionMCBSDESolver
    W, dW : pre-simulated paths
    x0 : initial wealth
    theta_val : market price of risk scalar
    c : control scale
    Lambda : transmission coefficient
    xi_fn : terminal claim callable (default: ξ ≡ 1)

    Returns
    -------
    dict with Y0, V0, Y_min.
    """
    n = solver.n
    theta_paths = np.full((solver.M, solver.N, n), theta_val / np.sqrt(n))

    if xi_fn is None:
        terminal_fn: Callable = lambda W_T: np.ones(W_T.shape[0])
    else:
        terminal_fn = xi_fn

    Y_opp, _ = solve_opportunity_bsde(
        solver, terminal_fn, c, theta_paths, Lambda, W, dW
    )
    # Enforce positivity before computing summaries
    Y_safe = np.maximum(Y_opp, 1e-12)
    Y0 = float(np.mean(Y_safe[0]))
    V0 = float(np.log(x0 * Y0))
    Y_min = float(Y_safe.min())

    return {"Y0": Y0, "V0": V0, "Y_min": Y_min}


def compute_utility_gap(V0_opt: float, V0_p: float) -> float:
    """Utility gap Δ_p = V₀^θ − V₀^p.

    Parameters
    ----------
    V0_opt : float  — value under optimal control p* = θ
    V0_p : float    — value under candidate control p

    Returns
    -------
    float
    """
    return V0_opt - V0_p


def compute_indifference_factor(Y0_xi: float, Y0_one: float) -> float:
    """Indifference factor x_ξ = Y₀^θ(ξ) / Y₀^θ(1).

    Parameters
    ----------
    Y0_xi : float  — opportunity process initial value for terminal ξ
    Y0_one : float — opportunity process initial value for ξ ≡ 1

    Returns
    -------
    float
    """
    return Y0_xi / max(Y0_one, 1e-12)


def run_indifference_factor_test(
    T: float = 1.0,
    M: int = 50,
    N: int = 2000,
    seed: int = 42,
    theta_val: float = 0.5,
    Lambda_val: float = 1.0,
    x0: float = 1.0,
) -> Dict:
    """Compute indifference factor x_ξ = Y_0^θ(ξ) / Y_0^θ(1).

    Parameters
    ----------
    T, M, N, seed : simulation settings
    theta_val, Lambda_val, x0 : model parameters

    Returns
    -------
    dict with x_xi, Y0_xi, Y0_one.
    """
    n = 1
    solver = RegressionMCBSDESolver(T=T, M=M, N=N, n=n, seed=seed, poly_degree=3)
    W, dW = solver.simulate_paths()
    theta_paths = np.full((M, N, n), theta_val)

    # Baseline: ξ ≡ 1
    terminal_one = lambda W_T: np.ones(W_T.shape[0])
    Y_one, _ = solve_opportunity_bsde(
        solver, terminal_one, c=1.0, theta_paths=theta_paths,
        Lambda=Lambda_val, W=W, dW=dW
    )
    Y0_one = float(np.mean(np.maximum(Y_one[0], 1e-12)))

    # Nontrivial: ξ = exp(0.1 + 0.3 W_T)
    terminal_xi = lambda W_T: np.exp(0.1 + 0.3 * W_T[:, 0])
    Y_xi, _ = solve_opportunity_bsde(
        solver, terminal_xi, c=1.0, theta_paths=theta_paths,
        Lambda=Lambda_val, W=W, dW=dW
    )
    Y0_xi = float(np.mean(np.maximum(Y_xi[0], 1e-12)))

    x_xi = Y0_xi / max(Y0_one, 1e-12)

    return {
        "Y0_xi": Y0_xi,
        "Y0_one": Y0_one,
        "x_xi": x_xi,
    }
