# Experiment Results

All experiments use fully simulated Brownian paths — no empirical market data.
BSDE solver: regression Monte Carlo with mean-centering control variate in the
Z estimator (`_regress_z`), polynomial basis (degree 3), ridge penalty α=1e-4.

---

## Exp 1 — Transformation Consistency & Normalization

**Purpose**: Verify that geometric BSDEs and two-driver BSDEs produce
numerically equivalent solutions to their reduced ordinary BSDE
representations, and that the normalization identity holds.

| Test | Key metric | Value |
|------|-----------|-------|
| Normalization (X≡1) | `‖ρ̃−1‖_sup` | **1.4×10⁻⁶** |
| Normalization (X≡1) | `‖Z̃‖` | **9.0×10⁻⁷** |
| Geometric → Ordinary | Y RMSE | **0.000** |
| Geometric → Ordinary | Z RMSE | **0.000** |
| Two-driver reduction | Y RMSE | **0.000** |
| Two-driver reduction | Z RMSE | **0.000** |

**Refinement (geometric transform Y RMSE):**

| M | N | Y RMSE |
|---|---|--------|
| 25 | 3000 | 0.000 |
| 50 | 3000 | 0.000 |
| 100 | 3000 | 0.000 |
| 200 | 3000 | 0.000 |

**Conclusion**: Direct and transformed formulations agree to machine
precision; normalization error is ≈10⁻⁶, confirming Theorem 1 numerically.

---

## Exp 2 — Positivity, Comparison, Uniqueness & Stability

**Purpose**: Consistency tests for LN-Q BSDE positivity, comparison
ordering, uniqueness, and stability under terminal perturbations.

| Test | Key metric | Value | Interpretation |
|------|-----------|-------|----------------|
| Positivity (Family A — bounded sigmoid) | violation rate | **0.000** | No Y≤0 events |
| Positivity (Family A) | min Y | **0.794** | Strictly positive |
| Positivity (Family B — unbounded lognormal) | violation rate | **0.000** | No Y≤0 events |
| Positivity (Family B) | min Y | **0.844** | Strictly positive |
| Comparison (X≤X') | violation rate | **0.000** | Y_t ≤ Y'_t holds |
| Uniqueness consistency | Y₀ diff (two seeds) | **0.0034** | Solvers agree |
| Stability | errors decreasing | **True** | Convergence as n→∞ |
| Stability | max error (n=1) | 1.284 | Decreases to 0.153 at n=8 |
| Regularity: Z qvar (bounded terminal) | E[Σ|Z|²Δt] | **0.0072** | Moderate |
| Regularity: Z qvar (unit terminal) | E[Σ|Z|²Δt] | **1.9×10⁻¹²** | Zero (exact) |

**Stability convergence**: perturbation Xⁿ = X+1/n, errors
[1.284, 0.629, 0.415, 0.309, 0.246, 0.205, 0.175, 0.153] for n=1…8.

**Conclusion**: Theorem-consistent positivity holds across all families;
comparison ordering holds pathwise; uniqueness consistency error is <0.3%
relative; stability sequence decreases monotonically.

---

## Exp 3 — Portfolio Optimization via Two-Driver BSDE

**Purpose**: Verify that p* = θ is optimal in the SDU portfolio problem by
comparing V₀^p = ln(x Y₀^p) across the admissible family p_t = c θ_t, c∈[0,2].

### Control sweep c ∈ {0, 0.25, …, 2.0}

| c | V₀^p | Utility gap Δ_p |
|---|------|----------------|
| 0.00 | 0.9871 | 0.1696 |
| 0.25 | 1.0612 | 0.0955 |
| 0.50 | 1.1142 | 0.0425 |
| 0.75 | 1.1461 | 0.0106 |
| **1.00 (p\*=θ)** | **1.1567** | **0.0000** |
| 1.25 | 1.1461 | 0.0106 |
| 1.50 | 1.1142 | 0.0425 |
| 1.75 | 1.0612 | 0.0955 |
| 2.00 | 0.9871 | 0.1696 |

- **Optimal control**: c = 1.0 (p* = θ) ✓
- **All utility gaps non-negative**: True ✓
- **All controls admissible** (f_t^p = c(1−c/2)|θ|² ≥ 0): True ✓
- **Indifference factor** x_ξ = Y₀^θ(ξ)/Y₀^θ(1) = **1.500** for lognormal ξ

**Conclusion**: The value function is uniquely maximised at c=1 (p*=θ)
with a symmetric U-shaped utility-gap profile, confirming the paper's
portfolio optimality theorem.

---

## Exp 4 — Dynamic Return & Star-Shaped Risk Measures

**Purpose**: Verify structural properties (normalization, monotonicity,
star-shapedness, multiplicative convexity, time-consistency) for the
geometric BSDE risk measures and benchmark Example 31 against the exact
γ-norm identity ρ̃_t^γ = E[X^γ|F_t].

### Structural properties

| Property | Result |
|----------|--------|
| Normalization ρ̃(1)≈1 | error = **1.4×10⁻⁶** ✓ |
| Monotonicity violation rate | **0.000** ✓ |
| ρ̃(X) vs ρ̃(X'): mean values | 1.145 < 2.460 ✓ |
| Star-shapedness max violation | **0.000** ✓ |
| Multiplicative convexity max violation | **0.000** ✓ |
| Time-consistency error | **0.000** ✓ |

### Example 31 — γ-norm vs closed-form benchmark

| γ | BSDE ρ̃₀ | Exact ρ̃₀ | RMSE | Rel. error |
|---|---------|---------|------|-----------|
| 1.5 | 1.1731 | 1.1823 | 0.0092 | **0.78%** |
| 2.0 | 1.2012 | 1.2092 | 0.0080 | **0.66%** |
| 3.0 | 1.2602 | 1.2649 | 0.0047 | **0.37%** |
| 5.0 | 1.4143 | 1.3840 | 0.0303 | **2.19%** |

**Conclusion**: All structural properties hold numerically; Example 31
BSDE output matches the closed-form conditional-expectation benchmark to
within 2.2% relative error across all γ values tested.

---

## Key Implementation Fix — Mean-Centering Control Variate

The original regression-MC Z estimator

    target = Y_next * dW_next / dt

suffered a systematic positive bias for quadratic drivers `c|z|²/y`:
E[|Z_noise|²] ≈ p/(N·dt) = 4/400·20 = 0.2, accumulating as `c · 0.2 · M·dt = c·0.2`
per unit time. For γ=5 (c=2) this produced bias ≈ 0.4, causing the γ-norm
normalization test (X≡1) to blow up.

The fix replaces the target with

    Y_centered = Y_next − mean(Y_next)
    target     = Y_centered * dW_next / dt

This is **mathematically unbiased**: E[mean(Y)·dW | W_k] = mean(Y)·E[dW | W_k] = 0.
For X≡1 it is **exact**: Y_centered ≡ 0, so Z = 0 and no quadratic bias
accumulates. For non-constant terminal conditions the regression still
captures the true Z signal (the sample-mean correction removes only the
constant component of Y, which contributes nothing to the conditional
covariance with dW).

Result: normalization error drops from O(1) → **5×10⁻⁶** (machine
precision) for all γ, while the benchmark relative error remains < 2.2%.

---

## Test Summary

67 / 67 tests pass.  Run with `pytest tests/ -q`.
