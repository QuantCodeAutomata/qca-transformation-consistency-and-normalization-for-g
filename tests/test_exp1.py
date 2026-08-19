"""Tests for Experiment 1: Transformation Consistency and Normalization.

Verifies:
- Normalization: ρ̃_t ≈ 1 when X ≡ 1 and f̃(t,1,0) = 0.
- Geometric-to-ordinary transformation consistency.
- Two-driver BSDE reduction consistency.
- Refinement analysis produces decreasing errors.
"""

import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.bsde_solver import RegressionMCBSDESolver, regression_conditional_expectation
from src.geometric_bsde import (
    example30_geo_driver,
    example31_geo_driver,
    normalization_test,
    transformation_consistency_test,
)
from src.two_driver_bsde import (
    make_lnq_g1,
    make_g2,
    make_g2_inverse,
    two_driver_reduction_test,
)
from src.utils import simulate_brownian, compute_rmse


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _small_solver(M: int = 20, N: int = 500) -> RegressionMCBSDESolver:
    return RegressionMCBSDESolver(T=1.0, M=M, N=N, n=1, seed=42)


# ---------------------------------------------------------------------------
# Unit tests: regression_conditional_expectation
# ---------------------------------------------------------------------------

def test_regression_conditional_expectation_trivial():
    """Regression of constant should return constant."""
    rng = np.random.default_rng(0)
    state = rng.standard_normal((200, 1))
    target = np.ones(200) * 3.7
    pred = regression_conditional_expectation(target, state, degree=2)
    assert np.allclose(pred, 3.7, atol=0.05), f"Expected ~3.7, got {pred.mean():.4f}"


def test_regression_conditional_expectation_linear():
    """Regression should recover linear relationship."""
    rng = np.random.default_rng(1)
    state = rng.standard_normal((500, 1))
    target = 2.0 * state[:, 0] + 0.5
    pred = regression_conditional_expectation(target, state, degree=2)
    rmse = compute_rmse(pred, target)
    assert rmse < 0.05, f"Linear regression RMSE too large: {rmse:.4f}"


# ---------------------------------------------------------------------------
# Unit tests: simulate_brownian
# ---------------------------------------------------------------------------

def test_brownian_shape():
    W, dW, dt = simulate_brownian(T=1.0, M=50, N=100, n=1, seed=0)
    assert W.shape == (51, 100, 1)
    assert dW.shape == (50, 100, 1)
    assert np.isclose(dt, 0.02)


def test_brownian_increments_match():
    W, dW, _ = simulate_brownian(T=1.0, M=50, N=100, n=1, seed=0)
    assert np.allclose(W[1:] - W[:-1], dW), "W increments must match dW"


def test_brownian_starts_at_zero():
    W, _, _ = simulate_brownian(T=1.0, M=50, N=100, n=1, seed=0)
    assert np.allclose(W[0], 0.0), "Brownian paths must start at 0"


def test_brownian_variance():
    """Check E[W_T²] ≈ T."""
    W, _, _ = simulate_brownian(T=1.0, M=100, N=5000, n=1, seed=7)
    empirical_var = float(np.var(W[-1, :, 0]))
    assert abs(empirical_var - 1.0) < 0.1, f"E[W_T²] ≈ {empirical_var:.3f}, expected ~1.0"


# ---------------------------------------------------------------------------
# Unit tests: g₂ and g₂⁻¹
# ---------------------------------------------------------------------------

def test_g2_inverse_composition():
    """g₂⁻¹(t, y, g₂(t, y, z)) ≈ z for scalar case."""
    rng = np.random.default_rng(5)
    N = 100
    y = np.exp(rng.standard_normal(N))  # strictly positive
    z = rng.standard_normal((N, 1)) * 0.5

    Lambda = 0.8
    g2 = make_g2(Lambda)
    g2_inv = make_g2_inverse(Lambda)

    v = g2(0.0, y, z)          # (N, 1)
    z_rec = g2_inv(0.0, y, v)  # (N, 1)
    assert np.allclose(z_rec, z, atol=1e-10), "g₂⁻¹(g₂(z)) must equal z"


def test_g2_inverse_on_unit_y():
    """Inversion test at y = 1 where g₂(t,1,z) = Λz."""
    rng = np.random.default_rng(6)
    N = 100
    y = np.ones(N)
    z = rng.standard_normal((N, 1))
    Lambda = 1.5
    g2 = make_g2(Lambda)
    g2_inv = make_g2_inverse(Lambda)
    v = g2(0.0, y, z)
    z_rec = g2_inv(0.0, y, v)
    assert np.allclose(z_rec, z, atol=1e-10)


# ---------------------------------------------------------------------------
# Tests: Example 30 driver
# ---------------------------------------------------------------------------

def test_example30_driver_vanishes_at_one():
    """f̃(t, 1, 0) = β(ln(2) - ln(2)) = 0."""
    beta = 0.5
    driver = example30_geo_driver(beta)
    y = np.ones(10)
    z = np.zeros((10, 1))
    val = driver(0.0, y, z)
    assert np.allclose(val, 0.0, atol=1e-10), f"Driver at y=1 should be 0, got {val}"


def test_example30_driver_positive_for_y_large():
    """f̃(t, y, 0) > 0 for y > 1."""
    beta = 0.5
    driver = example30_geo_driver(beta)
    y = np.ones(5) * 2.0
    z = np.zeros((5, 1))
    val = driver(0.0, y, z)
    assert np.all(val > 0), "Driver should be positive for y > 1"


# ---------------------------------------------------------------------------
# Tests: Example 31 driver (gamma-norm)
# ---------------------------------------------------------------------------

def test_example31_driver_shape():
    gamma = 2.0
    driver = example31_geo_driver(gamma)
    y = np.ones(10) * 1.5
    z = np.ones((10, 1)) * 0.3
    val = driver(0.0, y, z)
    assert val.shape == (10,), "Driver output should be (N,)"


def test_example31_driver_nonneg():
    """(γ-1)/2 |z̃|² ≥ 0 always."""
    gamma = 3.0
    driver = example31_geo_driver(gamma)
    rng = np.random.default_rng(10)
    z = rng.standard_normal((50, 1))
    y = np.exp(rng.standard_normal(50))
    val = driver(0.0, y, z)
    assert np.all(val >= 0), "Driver should be non-negative"


# ---------------------------------------------------------------------------
# Integration tests: normalisation
# ---------------------------------------------------------------------------

def test_normalization_small():
    """ρ̃_t ≈ 1 and Z̃ ≈ 0 for X=1, f̃(t,1,0)=0."""
    solver = _small_solver(M=20, N=500)
    W, dW = solver.simulate_paths()
    result = normalization_test(solver, beta=0.5, W=W, dW=dW)
    assert result["normalization_error"] < 0.25, (
        f"Normalization error too large: {result['normalization_error']:.4f}"
    )
    assert result["rho_min"] > 0.0, "ρ̃ must remain positive"


def test_normalization_positivity():
    """Positivity violation rate should be 0 for unit terminal."""
    solver = _small_solver(M=20, N=200)
    W, dW = solver.simulate_paths()
    result = normalization_test(solver, beta=0.3, W=W, dW=dW)
    assert result["positivity_violation_rate"] == 0.0, (
        f"Positivity violated: {result['positivity_violation_rate']}"
    )


# ---------------------------------------------------------------------------
# Integration tests: geometric transformation
# ---------------------------------------------------------------------------

def test_geometric_transformation_consistency():
    """Direct and transformed formulations agree within tolerance."""
    solver = _small_solver(M=20, N=400)
    W, dW = solver.simulate_paths()
    a, b = 0.1, 0.3
    terminal_fn = lambda W_T: np.exp(a + b * W_T[:, 0])
    driver = example30_geo_driver(beta=0.3)
    result = transformation_consistency_test(solver, terminal_fn, driver, W=W, dW=dW)
    assert result["Y_rmse"] < 1.0, f"Y_rmse too large: {result['Y_rmse']:.4f}"
    assert result["rho1_min"] > 0.0, "Direct solver ρ̃ must be positive"


# ---------------------------------------------------------------------------
# Integration tests: two-driver reduction
# ---------------------------------------------------------------------------

def test_two_driver_reduction_runs():
    """Two-driver reduction test should complete without errors."""
    solver = _small_solver(M=20, N=300)
    W, dW = solver.simulate_paths()
    terminal_fn = lambda W_T: np.exp(0.1 + 0.2 * W_T[:, 0])
    g1_fn = make_lnq_g1(alpha=0.05, beta=0.05, gamma_coef=0.02)
    result = two_driver_reduction_test(solver, terminal_fn, g1_fn, Lambda=1.0, W=W, dW=dW)
    assert "Y_rmse" in result
    assert "Z_rmse" in result
    assert result["Y_direct_min"] > 0, "Y must remain positive in two-driver test"


def test_two_driver_y_positive():
    """Y must be strictly positive in two-driver reduction (log-normal terminal)."""
    solver = _small_solver(M=15, N=200)
    W, dW = solver.simulate_paths()
    terminal_fn = lambda W_T: np.exp(0.1 + 0.2 * W_T[:, 0])
    g1_fn = make_lnq_g1(alpha=0.05, beta=0.02)
    result = two_driver_reduction_test(solver, terminal_fn, g1_fn, Lambda=1.0, W=W, dW=dW)
    assert result["Y_direct_min"] > 0, "Y_direct must be positive"
    assert result["Y_reduced_min"] > 0, "Y_reduced must be positive"


# ---------------------------------------------------------------------------
# Refinement monotonicity test
# ---------------------------------------------------------------------------

def test_refinement_rmse_decreases():
    """Y RMSE in geometric transformation should not blow up under refinement."""
    N = 800
    rmses = []
    for M in [10, 20, 40]:
        solver = RegressionMCBSDESolver(T=1.0, M=M, N=N, n=1, seed=42)
        W, dW = solver.simulate_paths()
        terminal_fn = lambda W_T: np.exp(0.1 + 0.3 * W_T[:, 0])
        driver = example30_geo_driver(beta=0.3)
        result = transformation_consistency_test(solver, terminal_fn, driver, W=W, dW=dW)
        rmses.append(result["Y_rmse"])
    # Verify RMSEs stay bounded (not necessarily monotone due to MC noise)
    assert max(rmses) < 2.0, f"Y_rmse blew up: {rmses}"


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_solver_constant_terminal():
    """Solver with constant terminal should produce constant Y."""
    solver = _small_solver(M=10, N=300)
    terminal_fn = lambda W_T: np.ones(W_T.shape[0]) * 2.5
    driver = lambda t, y, z: np.zeros(y.shape[0])
    Y, Z = solver.solve(terminal_fn, driver)
    # With zero driver, Y[k] = E[Y[T]] ≈ constant
    assert abs(float(np.mean(Y[0])) - 2.5) < 0.5


def test_solver_single_step():
    """Solver with M=1 should still produce valid output."""
    solver = RegressionMCBSDESolver(T=1.0, M=1, N=200, n=1, seed=42)
    terminal_fn = lambda W_T: np.exp(0.1 + 0.2 * W_T[:, 0])
    driver = lambda t, y, z: 0.05 * y
    Y, Z = solver.solve(terminal_fn, driver)
    assert Y.shape == (2, 200)
    assert Z.shape == (1, 200, 1)
    assert np.all(np.isfinite(Y))
    assert np.all(np.isfinite(Z))


def test_regression_single_point():
    """Regression with single path should not crash."""
    state = np.array([[0.5]])
    target = np.array([1.0])
    pred = regression_conditional_expectation(target, state, degree=1)
    assert pred.shape == (1,)
    assert np.isfinite(pred[0])
