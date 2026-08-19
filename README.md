# Geometric & LN-Q BSDE Numerical Verification Framework

Numerical verification framework for transformation-based properties of
geometric BSDEs, LN-Q BSDEs, two-driver BSDEs, and their portfolio/risk-measure
applications.

**No empirical data is used.** All experiments run on fully-simulated Brownian
paths. The BSDE solver is regression Monte Carlo (backward dynamic programming
with scikit-learn ridge regression on polynomial basis functions).

---

## Repository Structure

```
├── data/           # (empty — all inputs are simulated at runtime)
├── src/            # Core implementations
│   ├── bsde_solver.py        # Regression Monte Carlo BSDE solver
│   ├── geometric_bsde.py     # Geometric BSDE drivers & transformations
│   ├── two_driver_bsde.py    # Two-driver BSDE reduction utilities
│   ├── portfolio_bsde.py     # SDU portfolio BSDE (Exp 3)
│   ├── risk_measures.py      # Dynamic return risk measures (Exp 4)
│   └── utils.py              # Brownian path simulation, metrics, plotting
├── exp/            # Experiment scripts (call src/)
│   ├── exp1_transformation_consistency.py
│   ├── exp2_positivity_comparison.py
│   ├── exp3_portfolio_optimization.py
│   └── exp4_risk_measures.py
├── tests/          # pytest tests (67 total, all passing)
│   ├── test_exp1.py
│   ├── test_exp2.py
│   ├── test_exp3.py
│   └── test_exp4.py
└── results/        # Output artifacts
    ├── RESULTS.md
    ├── exp1_results.json + exp1_refinement.csv/png
    ├── exp2_results.json + exp2_diagnostics.png
    ├── exp3_results.json + exp3_control_sweep.csv/png
    └── exp4_results.json + exp4_risk_measures.png
```

---

## Experiments

### Exp 1 — Transformation Consistency & Normalization
- Geometric BSDE → ordinary LN-Q BSDE transformation
- Two-driver BSDE → one-driver BSDE reduction via `V_t = g_2(t,Y_t,Z_t)`
- Normalization: X≡1, driver f̃(·,1,0)=0 ⟹ ρ̃_t ≈ 1, Z̃_t ≈ 0
- Refinement study: M ∈ {25, 50, 100, 200}

### Exp 2 — Positivity, Comparison, Uniqueness & Stability
- LN-Q driver: `|g(t,y,z)| ≤ α y + β y|ln y| + γ|z| + δ|z|²/y`
- Positivity check across bounded and unbounded terminal families
- Comparison: ordered pairs (X≤X') produce ordered solutions (Y≤Y')
- Uniqueness consistency: two seeds converge to same Y₀ (0.26% rel. diff)
- Stability: perturbation Xⁿ=X+1/n, errors decrease monotonically

### Exp 3 — Portfolio Optimization via Two-Driver BSDE
- Opportunity process Y_t^p = e^{V_t^p}/X_t^p, reduced BSDE form
- Control sweep p_t = c θ_t for c ∈ {0, 0.25, …, 2.0}
- Optimal c=1 (p*=θ) confirmed: V₀ = 1.1567, all utility gaps ≥ 0
- Indifference factor x_ξ = 1.500 for lognormal terminal claim

### Exp 4 — Dynamic Return & Star-Shaped Risk Measures
- Geometric BSDE: `ρ̃_t = X + ∫ ρ̃_s f̃(s,ρ̃_s,Z̃_s)ds − ∫ ρ̃_s Z̃_s dW_s`
- Example 30: f̃=β ln(1+y), star-shapedness & multiplicative convexity
- Example 31: γ-norm benchmark `ρ̃_t^γ = E[X^γ|F_t]`, rel. error < 2.2%
- Robust γ-norm primal vs dual gap, time-consistency error = 0

---

## Installation & Usage

```bash
pip install numpy scipy scikit-learn pandas matplotlib
```

**Run all experiments:**

```bash
python exp/exp1_transformation_consistency.py
python exp/exp2_positivity_comparison.py
python exp/exp3_portfolio_optimization.py
python exp/exp4_risk_measures.py
```

**Run tests:**

```bash
pytest tests/ -q
# 67 passed
```

---

## Key Implementation Details

### BSDE Solver (`src/bsde_solver.py`)
Backward-in-time regression Monte Carlo:

1. **Forward pass**: simulate N Brownian paths on grid {0=t₀<…<tₘ=T}
2. **Backward pass**: starting from Y_T = X, for k = M−1 … 0:
   - Estimate Z via regression: `Z_k ≈ E[Y_next · ΔW / Δt | W_k]`
   - Estimate Y via regression: `Y_k ≈ E[Y_next + g(t_k,Y_k,Z_k)·Δt | W_k]`

**Control variate fix**: the Z estimator uses mean-centered Y,
`Y_centered = Y_next − mean(Y_next)`, before forming the regression target.
This eliminates the quadratic-driver bias O(p/(N·Δt)) that otherwise causes
normalization error O(1) for X≡1.

### Geometric BSDE (`src/geometric_bsde.py`)
Transformed via `Ȳ = ρ̃`, `Z̄ = ρ̃·Z̃` to an ordinary BSDE.

### Two-Driver Reduction (`src/two_driver_bsde.py`)
`g_2(t,y,z) = y·Λ_t·z` (1D: scalar Λ) is analytically invertible:
`g_2⁻¹(t,y,v) = v/(y·Λ_t)`.

---

## Results Summary

See [`results/RESULTS.md`](results/RESULTS.md) for full metrics tables.
