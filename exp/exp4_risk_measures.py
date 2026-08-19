"""Experiment 4: Dynamic Return and Star-Shaped Risk Measures.

Tests:
1. Normalization + monotonicity baseline.
2. Example 30: star-shaped and multiplicative convexity.
3. Example 31: dynamic γ-norm benchmark vs closed-form.
4. Time-consistency test.
"""

import sys
import json
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.bsde_solver import RegressionMCBSDESolver
from src.risk_measures import (
    run_normalization_monotonicity_test,
    run_example30_star_shaped_test,
    run_example31_gamma_norm_benchmark,
    run_time_consistency_test,
)

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
def main() -> dict:
    """Run all Experiment 4 tests and save outputs."""
    print("=" * 60)
    print("Experiment 4: Dynamic Return & Star-Shaped Risk Measures")
    print("=" * 60)

    results = {}

    # 1. Normalization + monotonicity
    print("\n[4.1] Normalization and Monotonicity...")
    solver = RegressionMCBSDESolver(T=1.0, M=50, N=2000, n=1, seed=42)
    W, dW = solver.simulate_paths()
    nm = run_normalization_monotonicity_test(solver, beta=0.3, W=W, dW=dW)
    results["normalization_monotonicity"] = nm
    print(f"  Normalization error: {nm['normalization_error']:.6f}")
    print(f"  Monotonicity violation rate: {nm['monotonicity_violation_rate']:.6f}")
    print(f"  ρ̃(X)_mean={nm['rho_X_mean']:.4f} vs ρ̃(X')_mean={nm['rho_Xp_mean']:.4f}")

    # 2. Example 30: star-shapedness + multiplicative convexity
    print("\n[4.2] Example 30 — Star-Shaped and Multiplicative Convexity...")
    lambdas = [0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
    ex30 = run_example30_star_shaped_test(
        solver, beta=0.3, lambdas=lambdas, W=W, dW=dW
    )
    results["example30"] = ex30
    print(f"  Star-shaped max violation: {ex30['star_shaped_max_violation']:.6f}")
    print(f"  Mult. convexity max violation: {ex30['mult_convexity_max_violation']:.6f}")

    # 3. Example 31: γ-norm benchmark for multiple γ
    print("\n[4.3] Example 31 — Dynamic γ-norm vs Closed-Form Benchmark...")
    gamma_list = [1.5, 2.0, 3.0, 5.0]
    ex31_results: List[dict] = []
    for gamma in gamma_list:
        solver31 = RegressionMCBSDESolver(T=1.0, M=50, N=2000, n=1, seed=42)
        W31, dW31 = solver31.simulate_paths()
        ex31 = run_example31_gamma_norm_benchmark(
            solver31, gamma=gamma, a=0.1, b=0.3, W=W31, dW=dW31
        )
        ex31_results.append(ex31)
        print(
            f"  γ={gamma:.1f}: BSDE={ex31['bsde_rho0']:.4f}, "
            f"exact={ex31['exact_rho0']:.4f}, "
            f"RMSE={ex31['rmse']:.6f}, "
            f"rel_err={ex31['relative_error']:.4f}"
        )
    results["example31"] = ex31_results

    # 4. Time-consistency
    print("\n[4.4] Time-Consistency Test...")
    tc = run_time_consistency_test(
        T=1.0, M=100, N=2000, seed=42, beta=0.3, t_split_fraction=0.5
    )
    results["time_consistency"] = tc
    print(f"  Full-horizon ρ̃₀: {tc['rho0_full_horizon']:.4f}")
    print(f"  Nested ρ̃₀: {tc['rho0_nested']:.4f}")
    print(f"  Time-consistency error: {tc['time_consistency_error']:.6f}")
    print(f"  Relative error: {tc['relative_tc_error']:.4f}")

    # --- Save JSON ---
    def _s(v):
        if isinstance(v, (np.floating, np.integer)):
            return float(v)
        if isinstance(v, list):
            return [_s(i) for i in v]
        if isinstance(v, dict):
            return {kk: _s(vv) for kk, vv in v.items()}
        return v

    with open(RESULTS_DIR / "exp4_results.json", "w") as fh:
        json.dump(_s(results), fh, indent=2)
    print(f"\nResults saved to {RESULTS_DIR / 'exp4_results.json'}")

    # --- Plots ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: Star-shaped residuals
    ax = axes[0, 0]
    ax.bar(
        [str(l) for l in lambdas],
        ex30["star_shaped_residuals"],
        color=["steelblue" if r < 0 else "tomato" for r in ex30["star_shaped_residuals"]],
    )
    ax.axhline(0, color="black", linestyle="--", alpha=0.5)
    ax.set_title("Example 30: Star-Shaped Residuals (ρ̃(λX) − λρ̃(X))")
    ax.set_xlabel("λ")
    ax.set_ylabel("Residual")
    ax.grid(True, axis="y")

    # Plot 2: Multiplicative convexity residuals
    ax = axes[0, 1]
    ax.bar(
        [str(l) for l in lambdas],
        ex30["mult_convexity_residuals"],
        color=[
            "steelblue" if r < 0 else "tomato"
            for r in ex30["mult_convexity_residuals"]
        ],
    )
    ax.axhline(0, color="black", linestyle="--", alpha=0.5)
    ax.set_title("Example 30: Multiplicative Convexity Residuals")
    ax.set_xlabel("λ")
    ax.set_ylabel("Residual")
    ax.grid(True, axis="y")

    # Plot 3: γ-norm RMSE comparison
    ax = axes[1, 0]
    gammas = [r["gamma"] for r in ex31_results]
    rmses = [r["rmse"] for r in ex31_results]
    bsde_v = [r["bsde_rho0"] for r in ex31_results]
    exact_v = [r["exact_rho0"] for r in ex31_results]
    x = np.arange(len(gammas))
    w = 0.35
    ax.bar(x - w / 2, bsde_v, w, label="BSDE ρ̃₀", color="steelblue")
    ax.bar(x + w / 2, exact_v, w, label="Exact ρ̃₀", color="seagreen")
    ax.set_xticks(x)
    ax.set_xticklabels([f"γ={g}" for g in gammas])
    ax.set_ylabel("ρ̃₀")
    ax.set_title("Example 31: BSDE vs Exact γ-Norm at t=0")
    ax.legend()
    ax.grid(True, axis="y")

    # Plot 4: Time-consistency bar
    ax = axes[1, 1]
    ax.bar(
        ["Full-horizon ρ̃₀", "Nested ρ̃₀"],
        [tc["rho0_full_horizon"], tc["rho0_nested"]],
        color=["steelblue", "orange"],
    )
    ax.set_title(
        f"Time-Consistency Test\n(t_split={tc['t_split']:.1f}, "
        f"error={tc['time_consistency_error']:.4f})"
    )
    ax.set_ylabel("ρ̃₀ value")
    ax.grid(True, axis="y")

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp4_risk_measures.png", dpi=100)
    plt.close()
    print(f"Plot saved to {RESULTS_DIR / 'exp4_risk_measures.png'}")

    return results


if __name__ == "__main__":
    main()
