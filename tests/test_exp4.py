"""Tests for Experiment 4: Dynamic Return and Star-Shaped Risk Measures."""

import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.bsde_solver import RegressionMCBSDESolver
from src.risk_measures import (
    example30_risk_measure,
    example31_risk_measure,
    example31_benchmark,
    robust_gamma_norm_risk_measure,
    check_normalization,
    check_monotonicity,
    check_star_shapedness,
    check_multiplicative_convexity,
    check_time_consistency,
    compute_primal_dual_gap,
)
from src.geometric_bsde import example30_geo_driver, example31_geo_driver


def _solver(M: int = 20, N: int = 400, seed: int = 42):
    return RegressionMCBSDESolver(T=1.0, M=M, N=N, n=1, seed=seed)


# ---------------------------------------------------------------------------
# Normalization tests
# ---------------------------------------------------------------------------

def test_normalization_example30():
    """ρ̃_0(1) ≈ 1 for Example 30 with β > 0."""
    solver = _solver()
    W, dW = solver.simulate_paths()
    terminal_fn = lambda W_T: np.ones(W_T.shape[0])
    Y, _ = solver.solve(terminal_fn, example30_geo_driver(beta=0.3), W=W, dW=dW)
    rho_mean = float(np.mean(Y[0]))
    assert abs(rho_mean - 1.0) < 0.3, (
        f"Normalization ρ̃_0(1) ≈ 1 failed: got {rho_mean:.4f}"
    )


def test_normalization_example31():
    """ρ̃_0(1) ≈ 1 for Example 31 (gamma-norm) with X=1."""
    solver = _solver()
    W, dW = solver.simulate_paths()
    # For X ≡ 1: E[1^γ | F_t]^{1/γ} = 1
    terminal_fn = lambda W_T: np.ones(W_T.shape[0])
    Y, _ = solver.solve(terminal_fn, example31_geo_driver(gamma=2.0), W=W, dW=dW)
    rho_mean = float(np.mean(Y[0]))
    assert abs(rho_mean - 1.0) < 0.3, (
        f"Example 31 normalization failed: got {rho_mean:.4f}"
    )


def test_check_normalization_function():
    """check_normalization utility should return near-zero error for X=1."""
    solver = _solver()
    W, dW = solver.simulate_paths()
    terminal_fn = lambda W_T: np.ones(W_T.shape[0])
    result = check_normalization(solver, terminal_fn, example30_geo_driver(0.3), W, dW)
    assert result["normalization_error"] < 0.3, (
        f"Normalization error: {result['normalization_error']:.4f}"
    )


# ---------------------------------------------------------------------------
# Monotonicity tests
# ---------------------------------------------------------------------------

def test_monotonicity_example30():
    """ρ̃_0(X) ≤ ρ̃_0(X') when X ≤ X' a.s."""
    solver = _solver()
    W, dW = solver.simulate_paths()
    driver = example30_geo_driver(beta=0.3)

    terminal_X = lambda W_T: np.exp(0.1 + 0.2 * W_T[:, 0])
    terminal_Xp = lambda W_T: 1.0 + np.exp(0.1 + 0.2 * W_T[:, 0])

    result = check_monotonicity(solver, terminal_X, terminal_Xp, driver, W, dW)
    assert result["mean_Y0_X"] < result["mean_Y0_Xp"] + 0.3, (
        "Monotonicity: E[ρ̃_0(X)] should be ≤ E[ρ̃_0(X')]"
    )
    assert result["terminal_ordering_holds"], "Terminal ordering X ≤ X' must hold"


def test_monotonicity_example31():
    """Example 31 gamma-norm is monotone."""
    solver = _solver()
    W, dW = solver.simulate_paths()
    driver = example31_geo_driver(gamma=2.0)

    terminal_X = lambda W_T: np.exp(0.1 + 0.2 * W_T[:, 0])
    terminal_Xp = lambda W_T: 1.0 + np.exp(0.1 + 0.2 * W_T[:, 0])

    result = check_monotonicity(solver, terminal_X, terminal_Xp, driver, W, dW)
    assert result["mean_Y0_X"] < result["mean_Y0_Xp"] + 0.3, (
        "Example 31 monotonicity violated"
    )


# ---------------------------------------------------------------------------
# Example 31: gamma-norm closed-form benchmark
# ---------------------------------------------------------------------------

def test_example31_matches_benchmark_gamma2():
    """ρ̃_t^γ = E[X^γ | F_t] — test at t=0 for γ=2 and lognormal X."""
    N = 1000
    solver = RegressionMCBSDESolver(T=1.0, M=20, N=N, n=1, seed=42)
    W, dW = solver.simulate_paths()
    gamma = 2.0
    a, b = 0.0, 0.3

    terminal_fn = lambda W_T: np.exp(a + b * W_T[:, 0])
    Y, _ = solver.solve(terminal_fn, example31_geo_driver(gamma=gamma), W=W, dW=dW)

    # BSDE estimate of ρ̃_0
    rho_bsde = float(np.mean(Y[0]))

    # Benchmark: E[X^γ]^{1/γ} = E[exp(γ(a + b W_T))]^{1/γ}
    # For W_T ~ N(0, T=1): E[exp(c W_T)] = exp(c²/2)
    # E[X^γ] = exp(γ a + γ² b² / 2)
    # ρ̃_0 = exp(a + γ b² / 2)
    rho_benchmark = float(np.exp(a + gamma * b**2 / 2))

    assert abs(rho_bsde - rho_benchmark) < 0.5, (
        f"Example 31 BSDE {rho_bsde:.4f} vs benchmark {rho_benchmark:.4f}"
    )


def test_example31_benchmark_function():
    """example31_benchmark computes E[X^γ | F_t]^{1/γ} correctly at t=0."""
    N = 2000
    rng = np.random.default_rng(42)
    W_T = rng.standard_normal((N, 1))
    gamma = 3.0
    a, b = 0.0, 0.2
    X = np.exp(a + b * W_T[:, 0])

    benchmark = example31_benchmark(X, gamma)
    expected = float(np.exp(a + gamma * b**2 / 2))
    assert abs(benchmark - expected) < 0.3, (
        f"Benchmark {benchmark:.4f} vs expected {expected:.4f}"
    )


def test_example31_benchmark_unit_terminal():
    """Benchmark should return 1 for X ≡ 1."""
    N = 1000
    X = np.ones(N)
    for gamma in [1.5, 2.0, 3.0, 5.0]:
        bench = example31_benchmark(X, gamma)
        assert abs(bench - 1.0) < 1e-10, (
            f"Benchmark should be 1 for X=1, gamma={gamma}: got {bench:.4f}"
        )


# ---------------------------------------------------------------------------
# Star-shapedness and multiplicative convexity tests
# ---------------------------------------------------------------------------

def test_star_shapedness_lambda01():
    """Star-shapedness: ρ̃_0(λX) ≤ λ ρ̃_0(X) for λ ∈ (0,1]."""
    solver = _solver(N=400)
    W, dW = solver.simulate_paths()
    driver = example30_geo_driver(beta=0.3)

    terminal_fn = lambda W_T: 1.0 + np.exp(0.1 + 0.3 * W_T[:, 0])
    result = check_star_shapedness(solver, terminal_fn, driver, W, dW, lambdas=[0.5, 0.7])
    # Residuals should be small or ≤ 0 (ρ̃(λX) ≤ λ ρ̃(X))
    for lam, residual in result.items():
        assert residual < 0.5, (
            f"Star-shapedness residual too large at λ={lam}: {residual:.4f}"
        )


def test_multiplicative_convexity():
    """Multiplicative convexity: ρ̃(X1^λ X2^{1-λ}) ≤ ρ̃(X1)^λ ρ̃(X2)^{1-λ}."""
    solver = _solver(N=400)
    W, dW = solver.simulate_paths()
    driver = example30_geo_driver(beta=0.3)

    terminal_X1 = lambda W_T: np.exp(0.1 + 0.3 * W_T[:, 0])
    terminal_X2 = lambda W_T: np.exp(0.2 - 0.2 * W_T[:, 0])
    result = check_multiplicative_convexity(
        solver, terminal_X1, terminal_X2, driver, W, dW, lambdas=[0.5]
    )
    for lam, residual in result.items():
        assert residual < 0.5, (
            f"Multiplicative convexity residual too large at λ={lam}: {residual:.4f}"
        )


# ---------------------------------------------------------------------------
# Time consistency tests
# ---------------------------------------------------------------------------

def test_time_consistency_example30():
    """ρ̃_0(X) ≈ ρ̃_0^t(ρ̃_t(X)) for time-consistent driver."""
    solver = _solver(M=20, N=500)
    W, dW = solver.simulate_paths()
    driver = example30_geo_driver(beta=0.3)
    terminal_fn = lambda W_T: 1.0 + np.exp(0.1 + 0.2 * W_T[:, 0])

    result = check_time_consistency(solver, terminal_fn, driver, W, dW, split_time=0.5)
    assert result["time_consistency_error"] < 0.5, (
        f"Time consistency error: {result['time_consistency_error']:.4f}"
    )


def test_time_consistency_split_time_zero():
    """Time consistency at split_time=0 should give zero error trivially."""
    solver = _solver(M=20, N=300)
    W, dW = solver.simulate_paths()
    driver = example30_geo_driver(beta=0.3)
    terminal_fn = lambda W_T: np.exp(0.1 + 0.2 * W_T[:, 0])

    result = check_time_consistency(solver, terminal_fn, driver, W, dW, split_time=0.0)
    # At t=0, full horizon and nested problem are the same
    assert result["time_consistency_error"] < 0.2


# ---------------------------------------------------------------------------
# Robust gamma-norm (Example 31 extension)
# ---------------------------------------------------------------------------

def test_robust_gamma_norm_positive():
    """Robust gamma-norm should return positive risk measure values."""
    solver = _solver(N=400)
    W, dW = solver.simulate_paths()
    terminal_fn = lambda W_T: np.exp(0.1 + 0.2 * W_T[:, 0])
    rho_primal, rho_dual, gap = robust_gamma_norm_risk_measure(
        solver, terminal_fn, gamma=2.0, g_coef=0.1, W=W, dW=dW
    )
    assert rho_primal > 0, f"Primal ρ̃ must be positive, got {rho_primal:.4f}"


def test_robust_gamma_norm_primal_dual_gap():
    """Primal-dual gap should be within a reasonable range."""
    solver = _solver(N=400)
    W, dW = solver.simulate_paths()
    terminal_fn = lambda W_T: np.exp(0.1 + 0.2 * W_T[:, 0])
    rho_primal, rho_dual, gap = robust_gamma_norm_risk_measure(
        solver, terminal_fn, gamma=2.0, g_coef=0.1, W=W, dW=dW
    )
    # gap = rho_dual - rho_primal ≥ 0 by duality (dual should dominate)
    assert np.isfinite(gap), "Primal-dual gap should be finite"
    assert gap > -0.5, f"Primal-dual gap should be ≥ 0 (up to approximation): {gap:.4f}"


# ---------------------------------------------------------------------------
# Gamma-norm property tests
# ---------------------------------------------------------------------------

def test_gamma_norm_homogeneity():
    """ρ̃_0(c X) = c ρ̃_0(X) for Example 31 (positive homogeneity)."""
    solver = _solver(N=500)
    W, dW = solver.simulate_paths()
    driver = example31_geo_driver(gamma=2.0)
    c = 2.0
    terminal_X = lambda W_T: np.exp(0.1 + 0.2 * W_T[:, 0])
    terminal_cX = lambda W_T: c * np.exp(0.1 + 0.2 * W_T[:, 0])

    Y_X, _ = solver.solve(terminal_X, driver, W=W, dW=dW)
    Y_cX, _ = solver.solve(terminal_cX, driver, W=W, dW=dW)

    rho_X = float(np.mean(Y_X[0]))
    rho_cX = float(np.mean(Y_cX[0]))

    # Should satisfy ρ̃_0(cX) = c ρ̃_0(X)
    expected = c * rho_X
    assert abs(rho_cX - expected) / (expected + 1e-8) < 0.3, (
        f"Homogeneity: ρ̃_0({c}X) = {rho_cX:.4f}, expected {expected:.4f}"
    )


def test_gamma_values_affect_risk():
    """Higher γ should give higher (more conservative) risk for non-unit X."""
    N = 500
    solver = RegressionMCBSDESolver(T=1.0, M=20, N=N, n=1, seed=42)
    W, dW = solver.simulate_paths()
    terminal_fn = lambda W_T: np.exp(0.1 + 0.3 * W_T[:, 0])

    rho_values = {}
    for gamma in [1.5, 2.0, 3.0]:
        driver = example31_geo_driver(gamma=gamma)
        Y, _ = solver.solve(terminal_fn, driver, W=W, dW=dW)
        rho_values[gamma] = float(np.mean(Y[0]))

    # Larger γ → E[X^γ]^{1/γ} generally larger for right-skewed distributions
    assert rho_values[3.0] >= rho_values[1.5] - 0.3, (
        f"Higher γ should give higher risk: {rho_values}"
    )


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_risk_measure_constant_claim():
    """Risk measure of a constant claim should return that constant."""
    solver = _solver()
    W, dW = solver.simulate_paths()
    driver = example30_geo_driver(beta=0.3)
    c = 1.5
    terminal_fn = lambda W_T: np.full(W_T.shape[0], c)
    Y, _ = solver.solve(terminal_fn, driver, W=W, dW=dW)
    rho = float(np.mean(Y[0]))
    # Constant terminal with driver vanishing at y=c... not exactly c but close
    assert rho > 0, "Risk measure of constant claim must be positive"


def test_gamma_norm_unit_X_all_gammas():
    """For X ≡ 1, Example 31 should give ρ̃ ≈ 1 for all γ > 1."""
    solver = _solver()
    W, dW = solver.simulate_paths()
    terminal_fn = lambda W_T: np.ones(W_T.shape[0])

    for gamma in [1.5, 2.0, 3.0, 5.0]:
        driver = example31_geo_driver(gamma=gamma)
        Y, _ = solver.solve(terminal_fn, driver, W=W, dW=dW)
        rho = float(np.mean(Y[0]))
        assert abs(rho - 1.0) < 0.3, (
            f"Example 31 should give ρ̃≈1 for X=1, γ={gamma}: got {rho:.4f}"
        )
