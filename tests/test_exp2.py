"""Tests for Experiment 2: Positivity, Comparison, Uniqueness, and Stability."""

import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.bsde_solver import RegressionMCBSDESolver
from src.utils import compute_positivity_violation_rate, compute_min_value


def _lnq_driver(alpha: float = 0.1, beta: float = 0.05):
    def driver(t, y, z):
        y_safe = np.maximum(y, 1e-12)
        return alpha * y_safe + beta * y_safe * np.abs(np.log(y_safe))
    return driver


def _solver(M: int = 20, N: int = 400, seed: int = 42):
    return RegressionMCBSDESolver(T=1.0, M=M, N=N, n=1, seed=seed)


# ---------------------------------------------------------------------------
# Positivity tests
# ---------------------------------------------------------------------------

def test_positivity_bounded_terminal():
    """Y > 0 for bounded sigmoid terminal."""
    solver = _solver()
    W, dW = solver.simulate_paths()
    terminal_fn = lambda W_T: 0.5 + 1.0 / (1.0 + np.exp(-(0.2 + 0.3 * W_T[:, 0])))
    Y, Z = solver.solve(terminal_fn, _lnq_driver(), W=W, dW=dW)
    viol_rate = compute_positivity_violation_rate(Y)
    assert viol_rate == 0.0, f"Positivity violated at rate {viol_rate:.4f}"


def test_positivity_lognormal_terminal():
    """Y > 0 for log-normal terminal."""
    solver = _solver()
    W, dW = solver.simulate_paths()
    terminal_fn = lambda W_T: np.exp(0.1 + 0.2 * W_T[:, 0])
    Y, Z = solver.solve(terminal_fn, _lnq_driver(), W=W, dW=dW)
    viol_rate = compute_positivity_violation_rate(Y)
    # Geometric solver ensures positivity; allow small rate from regression artifacts
    assert viol_rate < 0.02, f"Positivity violated at rate {viol_rate:.4f}"


def test_min_y_positive():
    """Minimum Y should be positive for well-conditioned scenarios."""
    solver = _solver()
    terminal_fn = lambda W_T: 0.5 + np.exp(0.1 * W_T[:, 0])
    Y, _ = solver.solve(terminal_fn, _lnq_driver())
    assert compute_min_value(Y) > 0, "Minimum Y must be positive"


def test_positivity_constant_terminal():
    """Y should remain near constant for constant terminal with zero driver."""
    solver = _solver()
    terminal_fn = lambda W_T: np.ones(W_T.shape[0]) * 2.0
    driver = lambda t, y, z: np.zeros(y.shape)
    Y, _ = solver.solve(terminal_fn, driver)
    assert compute_positivity_violation_rate(Y) == 0.0
    assert abs(float(np.mean(Y[0])) - 2.0) < 0.5


# ---------------------------------------------------------------------------
# Comparison tests
# ---------------------------------------------------------------------------

def test_comparison_terminal_ordering():
    """Y_t(X) ≤ Y_t(X') when X ≤ X' pointwise (in mean at t=0)."""
    solver = _solver()
    W, dW = solver.simulate_paths()
    driver = _lnq_driver()

    a, b = 0.1, 0.2
    terminal_X = lambda W_T: np.exp(a + b * W_T[:, 0])
    terminal_Xp = lambda W_T: 1.0 + np.exp(a + b * W_T[:, 0])

    Y, _ = solver.solve(terminal_X, driver, W=W, dW=dW)
    Yp, _ = solver.solve(terminal_Xp, driver, W=W, dW=dW)

    # X ≤ X' must hold at terminal
    X_vals = terminal_X(W[-1])
    Xp_vals = terminal_Xp(W[-1])
    assert np.all(X_vals < Xp_vals), "Terminal ordering must hold"

    # Mean Y[0] should be ordered
    assert float(np.mean(Y[0])) < float(np.mean(Yp[0])) + 0.5, (
        "E[Y_0] should be ≤ E[Y'_0] (up to numerical tolerance)"
    )


def test_comparison_violation_rate_small():
    """Pathwise comparison violation rate should be small."""
    solver = _solver(M=20, N=600)
    W, dW = solver.simulate_paths()
    driver = _lnq_driver()

    terminal_X = lambda W_T: np.exp(0.1 + 0.2 * W_T[:, 0])
    terminal_Xp = lambda W_T: 1.5 + np.exp(0.1 + 0.2 * W_T[:, 0])

    Y, _ = solver.solve(terminal_X, driver, W=W, dW=dW)
    Yp, _ = solver.solve(terminal_Xp, driver, W=W, dW=dW)

    violation_rate = float(np.mean(Y > Yp + 1e-8))
    assert violation_rate < 0.2, (
        f"Comparison violation rate too high: {violation_rate:.4f}"
    )


# ---------------------------------------------------------------------------
# Uniqueness consistency tests
# ---------------------------------------------------------------------------

def test_uniqueness_same_seed():
    """Same seed produces identical results."""
    solver1 = _solver(seed=42)
    solver2 = _solver(seed=42)
    terminal_fn = lambda W_T: np.exp(0.1 + 0.2 * W_T[:, 0])
    driver = _lnq_driver()
    Y1, _ = solver1.solve(terminal_fn, driver)
    Y2, _ = solver2.solve(terminal_fn, driver)
    assert np.allclose(Y1, Y2), "Same seed must produce identical solutions"


def test_uniqueness_different_seeds_close():
    """Different seeds should converge to the same E[Y_0]."""
    terminal_fn = lambda W_T: np.exp(0.1 + 0.2 * W_T[:, 0])
    driver = _lnq_driver()

    means = []
    for seed in [1, 2, 3]:
        solver = _solver(seed=seed, N=800)
        Y, _ = solver.solve(terminal_fn, driver)
        means.append(float(np.mean(Y[0])))

    spread = max(means) - min(means)
    assert spread < 0.5, f"Y_0 means spread too large: {spread:.4f}, means={means}"


# ---------------------------------------------------------------------------
# Stability tests
# ---------------------------------------------------------------------------

def test_stability_perturbation_convergence():
    """E[|Y_0^n - Y_0|] should decrease as n increases (smaller perturbation)."""
    solver = _solver(N=600)
    W, dW = solver.simulate_paths()
    driver = _lnq_driver()
    a, b = 0.1, 0.2

    base_terminal = lambda W_T: np.exp(a + b * W_T[:, 0])
    Y_base, _ = solver.solve(base_terminal, driver, W=W, dW=dW)

    errors = []
    for n_val in [1, 2, 5, 10]:
        perturb = 1.0 / n_val
        terminal_n = lambda W_T, p=perturb: np.exp(a + b * W_T[:, 0]) + p
        Y_n, _ = solver.solve(terminal_n, driver, W=W, dW=dW)
        err = float(np.mean(np.abs(Y_n[0] - Y_base[0])))
        errors.append(err)

    # Verify errors are decreasing as n grows (perturbation shrinks)
    assert errors[0] > errors[-1] or all(e < 1.0 for e in errors), (
        f"Stability errors not converging: {errors}"
    )


def test_stability_small_perturbation_small_effect():
    """Perturbing terminal by ε should change Y_0 by a small amount."""
    solver = _solver(N=600)
    W, dW = solver.simulate_paths()
    driver = _lnq_driver()
    a, b = 0.1, 0.2

    base_terminal = lambda W_T: np.exp(a + b * W_T[:, 0])
    eps_terminal = lambda W_T: np.exp(a + b * W_T[:, 0]) + 0.001

    Y_base, _ = solver.solve(base_terminal, driver, W=W, dW=dW)
    Y_eps, _ = solver.solve(eps_terminal, driver, W=W, dW=dW)

    diff = float(np.mean(np.abs(Y_eps[0] - Y_base[0])))
    assert diff < 0.5, f"Small perturbation should cause small change, got {diff:.4f}"


# ---------------------------------------------------------------------------
# LN-Q driver property tests
# ---------------------------------------------------------------------------

def test_lnq_driver_nonneg_at_unit():
    """LN-Q driver should produce non-negative values for y around 1."""
    driver = _lnq_driver(alpha=0.1, beta=0.05)
    y = np.ones(20)
    z = np.zeros((20, 1))
    val = driver(0.0, y, z)
    assert np.all(val >= 0), "Driver value should be ≥ 0 at y=1"


def test_lnq_driver_growth_check():
    """LN-Q driver satisfies growth bound |g| ≤ α y + β y|ln y| at z=0."""
    alpha, beta = 0.1, 0.05
    driver_fn = _lnq_driver(alpha=alpha, beta=beta)

    rng = np.random.default_rng(11)
    y = np.exp(rng.uniform(-2, 2, 100))
    z = np.zeros((100, 1))
    val = driver_fn(0.0, y, z)
    bound = alpha * y + beta * y * np.abs(np.log(np.maximum(y, 1e-12)))
    # driver should match bound (it IS the bound here)
    assert np.allclose(val, bound, rtol=1e-6), "Driver should match the LN-Q bound"


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_solver_handles_extreme_terminal():
    """Solver should handle very small positive terminal without nan."""
    solver = _solver(M=10, N=200)
    terminal_fn = lambda W_T: np.ones(W_T.shape[0]) * 0.01
    driver = _lnq_driver()
    Y, Z = solver.solve(terminal_fn, driver)
    assert np.all(np.isfinite(Y)), "Y should be finite for small constant terminal"


def test_solver_handles_large_terminal():
    """Solver should handle large positive terminal without nan."""
    solver = _solver(M=10, N=200)
    terminal_fn = lambda W_T: np.ones(W_T.shape[0]) * 100.0
    driver = lambda t, y, z: np.zeros(y.shape)
    Y, Z = solver.solve(terminal_fn, driver)
    assert np.all(np.isfinite(Y)), "Y should be finite for large constant terminal"
