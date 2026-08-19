"""Experiment 1: Transformation Consistency and Normalization.

Tests:
1. Normalization: X=1, driver vanishes at (1,0) → ρ̃_t ≈ 1, Z̃_t ≈ 0.
2. Geometric-to-ordinary transformation consistency.
3. Two-driver BSDE reduction test.
4. Refinement analysis: discrepancies shrink under finer grids.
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

from src.bsde_solver import RegressionMCBSDESolver
from src.geometric_bsde import (
    example30_geo_driver,
    example31_geo_driver,
    normalization_test,
    transformation_consistency_test,
)
from src.two_driver_bsde import two_driver_reduction_test, make_lnq_g1
from src.utils import simulate_brownian, lognormal_terminal

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
def run_normalization_test(M: int = 50, N: int = 2000, seed: int = 42) -> dict:
    """Test normalisation: X≡1, driver f̃(t,1,0)=0 → ρ̃_t ≈ 1, Z̃_t ≈ 0."""
    solver = RegressionMCBSDESolver(T=1.0, M=M, N=N, n=1, seed=seed)
    W, dW = solver.simulate_paths()
    result = normalization_test(solver, beta=0.5, W=W, dW=dW)
    result["M"] = M
    result["N"] = N
    return result


# ---------------------------------------------------------------------------
def run_geometric_transformation_test(
    M: int = 50, N: int = 2000, seed: int = 42
) -> dict:
    """Test geometric ↔ ordinary BSDE transformation with log-normal terminal."""
    solver = RegressionMCBSDESolver(T=1.0, M=M, N=N, n=1, seed=seed)
    W, dW = solver.simulate_paths()

    a, b = 0.1, 0.3
    terminal_fn = lambda W_T: np.exp(a + b * W_T[:, 0])
    driver = example30_geo_driver(beta=0.5)

    result = transformation_consistency_test(solver, terminal_fn, driver, W=W, dW=dW)
    result["M"] = M
    result["N"] = N
    return result


# ---------------------------------------------------------------------------
def run_two_driver_reduction_test(
    M: int = 50, N: int = 2000, seed: int = 42
) -> dict:
    """Test two-driver BSDE reduction with LN-Q g₁ and g₂(t,y,z) = y Λ z."""
    solver = RegressionMCBSDESolver(T=1.0, M=M, N=N, n=1, seed=seed)
    W, dW = solver.simulate_paths()

    a, b = 0.1, 0.3
    terminal_fn = lambda W_T: np.exp(a + b * W_T[:, 0])
    g1_fn = make_lnq_g1(alpha=0.1, beta=0.1, gamma_coef=0.05)

    result = two_driver_reduction_test(
        solver, terminal_fn, g1_fn, Lambda=1.0, W=W, dW=dW
    )
    result["M"] = M
    result["N"] = N
    return result


# ---------------------------------------------------------------------------
def run_refinement_analysis() -> pd.DataFrame:
    """Repeat geometric transformation test under multiple M values (N fixed)."""
    records = []
    N = 3000
    seed = 42
    for M in [25, 50, 100, 200]:
        res = run_geometric_transformation_test(M=M, N=N, seed=seed)
        records.append(
            {
                "M": M,
                "N": N,
                "Y_rmse": res["Y_rmse"],
                "Z_rmse": res["Z_rmse"],
                "Y_max_diff": res["Y_max_diff"],
                "Z_max_diff": res.get("Z_max_diff", float("nan")),
            }
        )
        print(f"  M={M}: Y_rmse={res['Y_rmse']:.6f}, Z_rmse={res['Z_rmse']:.6f}")
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
def main() -> dict:
    """Run all Experiment 1 tests and save outputs."""
    print("=" * 60)
    print("Experiment 1: Transformation Consistency and Normalization")
    print("=" * 60)

    results = {}

    # 1. Normalisation test
    norm = run_normalization_test()
    results["normalization"] = norm
    print(f"\n[Test 1] Normalization error: {norm['normalization_error']:.6f}")
    print(f"         Z_norm (should be ~0): {norm['z_norm']:.6f}")
    print(f"         ρ̃ min={norm['rho_min']:.4f}, max={norm['rho_max']:.4f}")

    # 2. Geometric transformation test
    geo = run_geometric_transformation_test()
    results["geometric_transformation"] = geo
    print(f"\n[Test 2] Geometric transform Y_rmse: {geo['Y_rmse']:.6f}")
    print(f"          Z_rmse: {geo['Z_rmse']:.6f}")
    print(f"          Y_max_diff: {geo['Y_max_diff']:.6f}")

    # 3. Two-driver reduction test
    two = run_two_driver_reduction_test()
    results["two_driver_reduction"] = two
    print(f"\n[Test 3] Two-driver reduction Y_rmse: {two['Y_rmse']:.6f}")
    print(f"          Z_rmse: {two['Z_rmse']:.6f}")

    # 4. Refinement analysis
    print("\n[Test 4] Refinement analysis (geometric transform):")
    refine_df = run_refinement_analysis()
    refine_df.to_csv(RESULTS_DIR / "exp1_refinement.csv", index=False)
    results["refinement"] = refine_df.to_dict(orient="list")

    # --- Serialise ---
    def _serialise(v):
        if isinstance(v, (np.floating, np.integer)):
            return float(v)
        if isinstance(v, (float, int)):
            return v
        if isinstance(v, list):
            return [_serialise(i) for i in v]
        return str(v)

    safe = {k: {kk: _serialise(vv) for kk, vv in v.items()} if isinstance(v, dict) else _serialise(v) for k, v in results.items()}
    with open(RESULTS_DIR / "exp1_results.json", "w") as fh:
        json.dump(safe, fh, indent=2)
    print(f"\nResults saved to {RESULTS_DIR / 'exp1_results.json'}")

    # --- Plot refinement ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(refine_df["M"], refine_df["Y_rmse"], "b-o", label="Y RMSE")
    axes[0].set_xlabel("Time Steps M")
    axes[0].set_ylabel("RMSE")
    axes[0].set_title("Geometric Transform: Y RMSE vs M")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(refine_df["M"], refine_df["Z_rmse"], "r-o", label="Z RMSE")
    axes[1].set_xlabel("Time Steps M")
    axes[1].set_ylabel("RMSE")
    axes[1].set_title("Geometric Transform: Z RMSE vs M")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp1_refinement.png", dpi=100)
    plt.close()
    print(f"Plot saved to {RESULTS_DIR / 'exp1_refinement.png'}")

    return results


if __name__ == "__main__":
    main()
