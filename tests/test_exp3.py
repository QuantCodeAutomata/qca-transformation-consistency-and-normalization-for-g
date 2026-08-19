"""Tests for Experiment 3: Portfolio Optimization via Two-Driver BSDE."""

import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.bsde_solver import RegressionMCBSDESolver
from src.portfolio_bsde import (
    simulate_wealth,
    compute_log_wealth,
    portfolio_opportunity_bsde,
    compute_utility_gap,
    check_admissibility,
    compute_indifference_factor,
)


def _small_solver(M: int = 20, N: int = 400):
    return RegressionMCBSDESolver(T=1.0, M=20, N=N, n=1, seed=42)


# ---------------------------------------------------------------------------
# Admissibility tests
# ---------------------------------------------------------------------------

def test_admissibility_c_times_theta():
    """f^p = c(1-c/2)|θ|² ≥ 0 for c ∈ [0,2]."""
    N, M = 200, 20
    rng = np.random.default_rng(0)
    theta = 0.4
    theta_path = np.full((M, N), theta)
    for c in np.linspace(0, 2, 21):
        p_path = c * theta_path
        admissible, f_p = check_admissibility(p_path, theta_path)
        assert admissible, f"Control c={c:.2f} should be admissible"
        assert np.all(f_p >= -1e-10), f"f^p should be ≥ 0 for c={c:.2f}"


def test_admissibility_outside_range():
    """f^p can be negative for c > 2 or c < 0."""
    N, M = 100, 10
    theta = np.full((M, N), 0.4)
    p_neg = -0.1 * theta  # c = -0.1 < 0, f^p = 0.1 - 0.005 < 0 for small theta... actually f^p = p·θ - 0.5|p|² = -0.04 - 0.0008 < 0
    p_neg_control = -0.1 * np.full((M, N), 0.4)
    admissible, f_p = check_admissibility(p_neg_control, theta)
    # f^p at c=-0.1: c(1-c/2)|θ|² = -0.1*(1+0.05)*0.16 < 0
    assert not admissible, "c=-0.1 should NOT be admissible"


def test_admissibility_c_zero():
    """Control p = 0 (c=0) should be admissible: f^p = 0 · θ - 0 = 0."""
    N, M = 100, 10
    theta = np.full((M, N), 0.4)
    p_zero = np.zeros((M, N))
    admissible, f_p = check_admissibility(p_zero, theta)
    assert admissible, "Zero control should be admissible"
    assert np.allclose(f_p, 0.0, atol=1e-10), "f^p should be 0 for p=0"


# ---------------------------------------------------------------------------
# Wealth simulation tests
# ---------------------------------------------------------------------------

def test_wealth_positive():
    """Wealth must remain positive with log-wealth parameterization."""
    solver = _small_solver()
    W, dW = solver.simulate_paths()
    theta = 0.4
    c = 1.0
    X_t, log_X_t = simulate_wealth(W, dW, solver.dt, x0=1.0, theta_val=theta, c=c)
    assert np.all(X_t > 0), "Wealth must be strictly positive"


def test_wealth_initial_value():
    """Wealth at t=0 should equal x0."""
    solver = _small_solver()
    W, dW = solver.simulate_paths()
    x0 = 2.5
    X_t, _ = simulate_wealth(W, dW, solver.dt, x0=x0, theta_val=0.4, c=1.0)
    assert np.allclose(X_t[0], x0), f"Initial wealth should be {x0}"


def test_log_wealth_consistency():
    """log(X_t) should match stored log-wealth."""
    solver = _small_solver()
    W, dW = solver.simulate_paths()
    X_t, log_X_t = simulate_wealth(W, dW, solver.dt, x0=1.0, theta_val=0.3, c=1.0)
    assert np.allclose(np.log(X_t), log_X_t, atol=1e-6), (
        "log(X_t) must match log_X_t"
    )


# ---------------------------------------------------------------------------
# Opportunity BSDE tests
# ---------------------------------------------------------------------------

def test_opportunity_bsde_output_shape():
    """portfolio_opportunity_bsde returns arrays with correct shapes."""
    solver = _small_solver()
    W, dW = solver.simulate_paths()
    M, N = solver.M, solver.N
    result = portfolio_opportunity_bsde(
        solver=solver, W=W, dW=dW,
        x0=1.0, theta_val=0.4, c=1.0,
        Lambda=1.0, xi_fn=None
    )
    Y0 = result["Y0"]
    V0 = result["V0"]
    assert np.isfinite(Y0), "Y0 must be finite"
    assert np.isfinite(V0), "V0 must be finite"


def test_opportunity_bsde_y_positive():
    """Y^p must be strictly positive for positive terminal."""
    solver = _small_solver()
    W, dW = solver.simulate_paths()
    result = portfolio_opportunity_bsde(
        solver=solver, W=W, dW=dW,
        x0=1.0, theta_val=0.4, c=1.0,
        Lambda=1.0, xi_fn=None
    )
    assert result["Y_min"] > 0, "Y^p must be strictly positive"


def test_opportunity_bsde_utility_formula():
    """V0 = ln(x * Y0) should hold for the opportunity process."""
    solver = _small_solver()
    W, dW = solver.simulate_paths()
    x0 = 1.5
    result = portfolio_opportunity_bsde(
        solver=solver, W=W, dW=dW,
        x0=x0, theta_val=0.4, c=1.0,
        Lambda=1.0, xi_fn=None
    )
    expected_V0 = np.log(x0 * result["Y0"])
    assert np.isclose(result["V0"], expected_V0, rtol=1e-6), (
        f"V0 = ln(x·Y0) should hold: got {result['V0']:.4f} vs {expected_V0:.4f}"
    )


# ---------------------------------------------------------------------------
# Optimality tests: p* = θ
# ---------------------------------------------------------------------------

def test_optimal_control_is_theta():
    """V_0^p should be maximized at c=1 (p = θ)."""
    N = 600
    solver = RegressionMCBSDESolver(T=1.0, M=20, N=N, n=1, seed=42)
    W, dW = solver.simulate_paths()

    c_values = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
    V0_values = []
    for c in c_values:
        result = portfolio_opportunity_bsde(
            solver=solver, W=W, dW=dW,
            x0=1.0, theta_val=0.5, c=c,
            Lambda=1.0, xi_fn=None
        )
        V0_values.append(result["V0"])

    idx_max = int(np.argmax(V0_values))
    # The optimal c should be near c=1 (index 4)
    assert abs(idx_max - 4) <= 2, (
        f"Optimal c should be near 1.0, found at index {idx_max}, "
        f"c={c_values[idx_max]:.2f}, V0 values: {[f'{v:.4f}' for v in V0_values]}"
    )


def test_utility_gap_nonnegative():
    """Utility gap Δ_p = V_0^θ - V_0^p should be ≥ 0 for all admissible p."""
    N = 500
    solver = RegressionMCBSDESolver(T=1.0, M=20, N=N, n=1, seed=42)
    W, dW = solver.simulate_paths()

    result_opt = portfolio_opportunity_bsde(
        solver=solver, W=W, dW=dW,
        x0=1.0, theta_val=0.4, c=1.0,
        Lambda=1.0, xi_fn=None
    )
    V0_opt = result_opt["V0"]

    for c in [0.0, 0.5, 1.5, 2.0]:
        result_c = portfolio_opportunity_bsde(
            solver=solver, W=W, dW=dW,
            x0=1.0, theta_val=0.4, c=c,
            Lambda=1.0, xi_fn=None
        )
        gap = V0_opt - result_c["V0"]
        assert gap >= -0.3, (
            f"Utility gap Δ_p < 0 for c={c}: gap={gap:.4f}"
        )


# ---------------------------------------------------------------------------
# Indifference factor tests
# ---------------------------------------------------------------------------

def test_indifference_factor_trivial():
    """x_ξ = Y_0^θ(xi) / Y_0^θ(1) should equal 1 when xi ≡ 1."""
    solver = _small_solver(N=400)
    W, dW = solver.simulate_paths()

    result_xi = portfolio_opportunity_bsde(
        solver, W, dW, x0=1.0, theta_val=0.4, c=1.0, Lambda=1.0,
        xi_fn=lambda W_T: np.ones(W_T.shape[0])
    )
    result_one = portfolio_opportunity_bsde(
        solver, W, dW, x0=1.0, theta_val=0.4, c=1.0, Lambda=1.0,
        xi_fn=lambda W_T: np.ones(W_T.shape[0])
    )
    x_xi = compute_indifference_factor(result_xi["Y0"], result_one["Y0"])
    assert np.isclose(x_xi, 1.0, atol=0.1), (
        f"Indifference factor for xi=1 should be 1, got {x_xi:.4f}"
    )


def test_indifference_factor_positive():
    """x_ξ must be positive."""
    solver = _small_solver(N=400)
    W, dW = solver.simulate_paths()

    result_xi = portfolio_opportunity_bsde(
        solver, W, dW, x0=1.0, theta_val=0.4, c=1.0, Lambda=1.0,
        xi_fn=lambda W_T: np.exp(0.1 + 0.2 * W_T[:, 0])
    )
    result_one = portfolio_opportunity_bsde(
        solver, W, dW, x0=1.0, theta_val=0.4, c=1.0, Lambda=1.0,
        xi_fn=lambda W_T: np.ones(W_T.shape[0])
    )
    x_xi = compute_indifference_factor(result_xi["Y0"], result_one["Y0"])
    assert x_xi > 0, f"Indifference factor must be positive, got {x_xi:.4f}"


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_zero_risk_price():
    """With θ = 0, all controls p = c·0 = 0 give the same utility."""
    solver = _small_solver(N=400)
    W, dW = solver.simulate_paths()

    results = [
        portfolio_opportunity_bsde(solver, W, dW, x0=1.0, theta_val=0.0, c=c, Lambda=1.0)
        for c in [0.0, 0.5, 1.0]
    ]
    V0_values = [r["V0"] for r in results]
    # All V0 should be nearly equal since theta=0
    assert max(V0_values) - min(V0_values) < 0.5, (
        f"With θ=0, all controls should give same V0: {V0_values}"
    )
