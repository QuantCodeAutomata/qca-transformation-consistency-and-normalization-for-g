"""Experiment 2: Positivity, Comparison, Uniqueness Consistency, and Stability.

Tests LN-Q BSDE solver properties:
1. Positivity — Y_t > 0 for positive terminal conditions.
2. Comparison — X ≤ X' ⟹ Y_t(X) ≤ Y_t(X') pathwise.
3. Uniqueness consistency — same BSDE with different seeds or formulations.
4. Stability — perturbed terminals X^n → X converge in solution.
5. Regularity proxy — Z statistics in bounded vs unbounded regimes.
"""

import sys
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.bsde_solver import RegressionMCBSDESolver
from src.utils import (
    compute_max_abs_diff,
    compute_min_value,
    compute_positivity_violation_rate,
    compute_rmse,
)

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def _lnq_driver_fn(alpha: float = 0.1, beta: float = 0.1) -> callable:
    """LN-Q ordinary BSDE driver g(t,y,z) = α y + β y |ln y|."""

    def driver(t: float, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        y_safe = np.maximum(y, 1e-12)
        return alpha * y_safe + beta * y_safe * np.abs(np.log(y_safe))

    return driver


# ---------------------------------------------------------------------------
def run_positivity_test(
    family: str = "A", M: int = 50, N: int = 2000, seed: int = 42
) -> Dict:
    """Test Y_t > 0 for three terminal condition families.

    Family A: bounded X = 0.5 + sigmoid(0.2 + 0.3 W_T).
    Family B: unbounded X = 0.5 + exp(0.1 + 0.3 W_T).
    """
    solver = RegressionMCBSDESolver(T=1.0, M=M, N=N, n=1, seed=seed)
    W, dW = solver.simulate_paths()

    if family == "A":
        terminal_fn = lambda W_T: 0.5 + 1.0 / (1.0 + np.exp(-(0.2 + 0.3 * W_T[:, 0])))
        family_label = "bounded (sigmoid)"
    elif family == "B":
        terminal_fn = lambda W_T: 0.5 + np.exp(0.1 + 0.3 * W_T[:, 0])
        family_label = "unbounded (lognormal)"
    else:
        terminal_fn = lambda W_T: np.maximum(0.5 + np.exp(0.2 * W_T[:, 0]), 0.01)
        family_label = "bounded-away (clipped)"

    driver = _lnq_driver_fn(alpha=0.1, beta=0.1)
    Y, Z = solver.solve(terminal_fn, driver, W=W, dW=dW)

    violation_rate = compute_positivity_violation_rate(Y)
    min_val = compute_min_value(Y)
    z_quad_var = float(np.mean(np.sum(Z ** 2, axis=-1) * solver.dt))

    return {
        "family": family,
        "family_label": family_label,
        "violation_rate": violation_rate,
        "min_Y": min_val,
        "Y0_mean": float(np.mean(Y[0])),
        "z_quadratic_variation": z_quad_var,
    }


# ---------------------------------------------------------------------------
def run_comparison_test(M: int = 50, N: int = 2000, seed: int = 42) -> Dict:
    """Verify Y_t(X) ≤ Y_t(X') when X ≤ X' a.s. on the same paths."""
    solver = RegressionMCBSDESolver(T=1.0, M=M, N=N, n=1, seed=seed)
    W, dW = solver.simulate_paths()
    driver = _lnq_driver_fn(alpha=0.1, beta=0.1)

    a, b = 0.1, 0.2
    terminal_X = lambda W_T: np.exp(a + b * W_T[:, 0])
    terminal_Xp = lambda W_T: 1.0 + np.exp(a + b * W_T[:, 0])  # X' = 1 + X > X

    # Verify terminal ordering a.s.
    X_vals = terminal_X(W[-1])
    Xp_vals = terminal_Xp(W[-1])
    assert np.all(X_vals <= Xp_vals + 1e-14), "Terminal ordering violated"

    Y, _ = solver.solve(terminal_X, driver, W=W, dW=dW)
    Yp, _ = solver.solve(terminal_Xp, driver, W=W, dW=dW)

    violations = np.sum(Y > Yp + 1e-10)
    total = Y.size
    violation_rate = float(violations / total)
    avg_violation = float(np.mean(np.maximum(Y - Yp, 0.0)))
    max_violation = float(np.max(np.maximum(Y - Yp, 0.0)))

    return {
        "violation_rate": violation_rate,
        "avg_violation": avg_violation,
        "max_violation": max_violation,
        "Y0_mean": float(np.mean(Y[0])),
        "Y0p_mean": float(np.mean(Yp[0])),
        "ordering_preserved_Y0": float(np.mean(Y[0])) <= float(np.mean(Yp[0])),
    }


# ---------------------------------------------------------------------------
def run_uniqueness_consistency_test(M: int = 50, N: int = 2000) -> Dict:
    """Solve same BSDE with two seeds and compare Y_0 statistics."""
    a, b = 0.1, 0.3
    terminal_fn = lambda W_T: np.exp(a + b * W_T[:, 0])
    driver = _lnq_driver_fn(alpha=0.1, beta=0.1)

    results_seeds = []
    for seed in [42, 99]:
        solver = RegressionMCBSDESolver(T=1.0, M=M, N=N, n=1, seed=seed)
        Y, Z = solver.solve(terminal_fn, driver)
        results_seeds.append(
            {
                "seed": seed,
                "Y0_mean": float(np.mean(Y[0])),
                "Y0_std": float(np.std(Y[0])),
            }
        )

    Y0_diff = abs(results_seeds[0]["Y0_mean"] - results_seeds[1]["Y0_mean"])
    return {
        "seed1_Y0_mean": results_seeds[0]["Y0_mean"],
        "seed2_Y0_mean": results_seeds[1]["Y0_mean"],
        "Y0_diff": Y0_diff,
        "Y0_relative_diff": Y0_diff / max(abs(results_seeds[0]["Y0_mean"]), 1e-12),
        "seeds_consistent": Y0_diff < 0.1,  # tolerant threshold
    }


# ---------------------------------------------------------------------------
def run_stability_test(
    M: int = 50, N: int = 2000, seed: int = 42, n_perturb: int = 8
) -> Dict:
    """Perturbation stability: X^n = X + 1/n → X. Measures E[|Y_0^n − Y_0|]."""
    solver = RegressionMCBSDESolver(T=1.0, M=M, N=N, n=1, seed=seed)
    W, dW = solver.simulate_paths()
    driver = _lnq_driver_fn(alpha=0.1, beta=0.1)

    a, b = 0.1, 0.3
    base_terminal = lambda W_T: np.exp(a + b * W_T[:, 0])

    # Unperturbed baseline
    Y_base, _ = solver.solve(base_terminal, driver, W=W, dW=dW)
    Y0_base = float(np.mean(Y_base[0]))

    errors: List[float] = []
    n_values = list(range(1, n_perturb + 1))

    for n_val in n_values:
        perturb = 1.0 / n_val
        terminal_n = lambda W_T, p=perturb: np.exp(a + b * W_T[:, 0]) + p
        Y_n, _ = solver.solve(terminal_n, driver, W=W, dW=dW)
        err = float(np.mean(np.abs(Y_n[0] - Y_base[0])))
        errors.append(err)

    # Check that errors generally decrease
    last_half = errors[n_perturb // 2 :]
    first_half = errors[: n_perturb // 2]
    errors_decreasing = float(np.mean(last_half)) < float(np.mean(first_half))

    return {
        "n_values": n_values,
        "errors": errors,
        "errors_decreasing": errors_decreasing,
        "Y0_base": Y0_base,
        "max_error": float(max(errors)),
        "min_error": float(min(errors)),
    }


# ---------------------------------------------------------------------------
def run_regularity_proxy_test(M: int = 50, N: int = 2000, seed: int = 42) -> Dict:
    """Measure Z quadratic variation for bounded vs unbounded terminals."""
    solver = RegressionMCBSDESolver(T=1.0, M=M, N=N, n=1, seed=seed)
    W, dW = solver.simulate_paths()
    driver = _lnq_driver_fn(alpha=0.1, beta=0.1)

    scenarios = {
        "bounded_away": lambda W_T: 0.5 + 1.0 / (1.0 + np.exp(-(0.2 + 0.3 * W_T[:, 0]))),
        "unbounded": lambda W_T: 0.5 + np.exp(0.1 + 0.3 * W_T[:, 0]),
        "unit_terminal": lambda W_T: np.ones(W_T.shape[0]),
    }

    z_qvar: Dict[str, float] = {}
    z_tail95: Dict[str, float] = {}

    for name, term_fn in scenarios.items():
        _, Z = solver.solve(term_fn, driver, W=W, dW=dW)
        # Z: (M, N, n)
        z_abs = np.sqrt(np.sum(Z ** 2, axis=-1))  # (M, N)
        qvar = float(np.mean(np.sum(z_abs ** 2 * solver.dt, axis=0)))
        tail95 = float(np.percentile(z_abs.flatten(), 95))
        z_qvar[name] = qvar
        z_tail95[name] = tail95

    return {
        "Z_quadratic_variation": z_qvar,
        "Z_tail_95": z_tail95,
    }


# ---------------------------------------------------------------------------
def main() -> dict:
    """Run all Experiment 2 tests and save outputs."""
    print("=" * 60)
    print("Experiment 2: Positivity, Comparison, Uniqueness, Stability")
    print("=" * 60)

    results = {}

    for family in ["A", "B"]:
        pos = run_positivity_test(family=family)
        results[f"positivity_{family}"] = pos
        print(
            f"\n[Positivity {family}] ({pos['family_label']}) "
            f"violation_rate={pos['violation_rate']:.6f}, min_Y={pos['min_Y']:.6f}"
        )

    comp = run_comparison_test()
    results["comparison"] = comp
    print(f"\n[Comparison] violation_rate={comp['violation_rate']:.6f}, "
          f"ordering_at_Y0={comp['ordering_preserved_Y0']}")

    uniq = run_uniqueness_consistency_test()
    results["uniqueness"] = uniq
    print(f"\n[Uniqueness] Y0_diff={uniq['Y0_diff']:.6f}, consistent={uniq['seeds_consistent']}")

    stab = run_stability_test()
    results["stability"] = stab
    print(f"\n[Stability] errors_decreasing={stab['errors_decreasing']}, "
          f"max_error={stab['max_error']:.6f}")

    reg = run_regularity_proxy_test()
    results["regularity"] = reg
    print(f"\n[Regularity] Z qvar: {reg['Z_quadratic_variation']}")

    # --- Save JSON ---
    def _s(v):
        if isinstance(v, (np.floating, np.integer)):
            return float(v)
        if isinstance(v, list):
            return [_s(i) for i in v]
        if isinstance(v, dict):
            return {kk: _s(vv) for kk, vv in v.items()}
        return v

    safe = {k: _s(v) for k, v in results.items()}
    with open(RESULTS_DIR / "exp2_results.json", "w") as fh:
        json.dump(safe, fh, indent=2)
    print(f"\nResults saved to {RESULTS_DIR / 'exp2_results.json'}")

    # --- Plots ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    errors = stab["errors"]
    ns = stab["n_values"]
    axes[0].plot(ns, errors, "b-o")
    axes[0].set_xlabel("n")
    axes[0].set_ylabel("E[|Y₀ⁿ − Y₀|]")
    axes[0].set_title("Stability: Perturbation Convergence")
    axes[0].grid(True)

    z_qvar = reg["Z_quadratic_variation"]
    labels = list(z_qvar.keys())
    vals = [z_qvar[l] for l in labels]
    axes[1].bar(labels, vals, color=["steelblue", "tomato", "seagreen"])
    axes[1].set_ylabel("E[∫|Z|² dt]")
    axes[1].set_title("Regularity: Z Quadratic Variation by Scenario")
    axes[1].tick_params(axis="x", rotation=15)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp2_diagnostics.png", dpi=100)
    plt.close()
    print(f"Plot saved to {RESULTS_DIR / 'exp2_diagnostics.png'}")

    return results


if __name__ == "__main__":
    main()
