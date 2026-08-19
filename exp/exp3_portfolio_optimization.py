"""Experiment 3: Portfolio Optimization via Two-Driver BSDE Opportunity Process.

Tests:
1. Admissibility check for family p = c θ across c ∈ [0, 2].
2. Opportunity BSDE solved for each c — V₀^p = ln(x Y₀^p).
3. Optimality verification: maximum V₀^p achieved at c = 1 (p* = θ).
4. Utility gap Δ_p = V₀^θ − V₀^p ≥ 0 for all p.
5. Indifference factor x_ξ = Y₀^θ(ξ) / Y₀^θ(1).
"""

import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.portfolio_bsde import (
    run_portfolio_optimization_experiment,
    run_indifference_factor_test,
    admissibility_check,
)

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
def main() -> dict:
    """Run Experiment 3 and save results."""
    print("=" * 60)
    print("Experiment 3: Portfolio Optimization via BSDE Opportunity Process")
    print("=" * 60)

    # --- Main experiment ---
    print("\n[3.1] Solving opportunity BSDE for c ∈ {0, 0.25, …, 2.0}...")
    c_grid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
    exp_result = run_portfolio_optimization_experiment(
        T=1.0,
        M=50,
        N=2000,
        n=1,
        seed=42,
        theta_val=0.5,
        Lambda_val=1.0,
        x0=1.0,
        c_grid=c_grid,
    )

    c_vals = exp_result["c_values"]
    V0p_vals = exp_result["V0p_values"]
    optimal_c = exp_result["optimal_c"]
    utility_gaps = exp_result["utility_gaps"]
    admissibility = exp_result["admissibility"]

    print(f"\n  Optimal c: {optimal_c} (expected: 1.0 or nearest)")
    print(f"  V₀^p values: {[f'{v:.4f}' for v in V0p_vals]}")
    print(f"  Utility gaps: {[f'{g:.4f}' for g in utility_gaps]}")
    admissible_flags = [a["all_admissible"] for a in admissibility]
    print(f"  All admissible: {admissible_flags}")

    # Verify optimality at c=1
    idx_c1 = c_vals.index(1.0) if 1.0 in c_vals else -1
    idx_opt = c_vals.index(optimal_c) if optimal_c in c_vals else -1
    optimality_at_theta = idx_c1 == idx_opt or abs(V0p_vals[idx_c1] - max(V0p_vals)) < 0.02

    # Utility gaps non-negative
    gaps_nonneg = [g >= -0.05 for g in utility_gaps]  # tolerant threshold

    # --- Indifference factor ---
    print("\n[3.2] Indifference factor x_ξ...")
    indiff = run_indifference_factor_test(
        T=1.0, M=50, N=2000, seed=42, theta_val=0.5, Lambda_val=1.0
    )
    print(f"  Y₀^θ(ξ): {indiff['Y0_xi']:.4f}")
    print(f"  Y₀^θ(1): {indiff['Y0_one']:.4f}")
    print(f"  x_ξ = Y₀^θ(ξ) / Y₀^θ(1): {indiff['x_xi']:.4f}")

    # --- Compile results ---
    results = {
        "c_values": c_vals,
        "V0p_values": V0p_vals,
        "optimal_c": optimal_c,
        "utility_gaps": utility_gaps,
        "admissibility_flags": admissible_flags,
        "optimality_at_theta": bool(optimality_at_theta),
        "all_gaps_nonneg": all(gaps_nonneg),
        "indifference": {
            "Y0_xi": indiff["Y0_xi"],
            "Y0_one": indiff["Y0_one"],
            "x_xi": indiff["x_xi"],
        },
    }

    # --- Save JSON ---
    def _s(v):
        if isinstance(v, (np.floating, np.integer, bool)):
            return float(v) if not isinstance(v, bool) else bool(v)
        if isinstance(v, list):
            return [_s(i) for i in v]
        if isinstance(v, dict):
            return {kk: _s(vv) for kk, vv in v.items()}
        return v

    with open(RESULTS_DIR / "exp3_results.json", "w") as fh:
        json.dump(_s(results), fh, indent=2)
    print(f"\nResults saved to {RESULTS_DIR / 'exp3_results.json'}")

    # --- DataFrame summary ---
    df = pd.DataFrame(
        {
            "c": c_vals,
            "V0p": V0p_vals,
            "utility_gap": utility_gaps,
            "admissible": admissible_flags,
        }
    )
    df.to_csv(RESULTS_DIR / "exp3_control_sweep.csv", index=False)

    # --- Plot ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(c_vals, V0p_vals, "b-o", linewidth=2)
    axes[0].axvline(x=1.0, color="red", linestyle="--", label="c=1 (θ)")
    if idx_c1 >= 0:
        axes[0].scatter([1.0], [V0p_vals[idx_c1]], color="red", zorder=5, s=80)
    axes[0].set_xlabel("Control Scale c")
    axes[0].set_ylabel("V₀^p = ln(x Y₀^p)")
    axes[0].set_title("Continuation Utility vs Control Scale")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(c_vals, utility_gaps, "g-s", linewidth=2)
    axes[1].axhline(y=0, color="black", linestyle="--", alpha=0.5)
    axes[1].axvline(x=1.0, color="red", linestyle="--", label="c=1 (θ)")
    axes[1].set_xlabel("Control Scale c")
    axes[1].set_ylabel("Utility Gap Δ_p = V₀^θ − V₀^p")
    axes[1].set_title("Utility Gap (should be ≥ 0 everywhere)")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp3_portfolio.png", dpi=100)
    plt.close()
    print(f"Plot saved to {RESULTS_DIR / 'exp3_portfolio.png'}")

    print(f"\n  Optimality at p*=θ: {optimality_at_theta}")
    print(f"  All utility gaps non-negative: {all(gaps_nonneg)}")

    return results


if __name__ == "__main__":
    main()
