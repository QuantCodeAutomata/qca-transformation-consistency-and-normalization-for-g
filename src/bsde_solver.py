"""Regression Monte Carlo BSDE solver (Bouchard-Touzi backward induction scheme).

Custom implementation — Context7 found no library equivalent for LN-Q / geometric
BSDE regression Monte Carlo solvers of this exact type.
"""

from typing import Callable, Optional, Tuple
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge

from src.utils import simulate_brownian


def regression_conditional_expectation(
    target: np.ndarray,
    state: np.ndarray,
    degree: int = 3,
    alpha: float = 1e-6,
) -> np.ndarray:
    """Approximate E[target | state] via polynomial ridge regression.

    Parameters
    ----------
    target : np.ndarray, shape (N,) or (N, d)
        Values to be projected.
    state : np.ndarray, shape (N, dim)
        State features.
    degree : int
        Polynomial degree.
    alpha : float
        Ridge regularisation parameter.

    Returns
    -------
    predicted : np.ndarray, same shape as target
        Conditional expectation estimates.
    """
    poly = PolynomialFeatures(degree=degree, include_bias=True)
    phi = poly.fit_transform(state)  # (N, num_features)
    model = Ridge(alpha=alpha, fit_intercept=False)
    model.fit(phi, target)
    return model.predict(phi)


class RegressionMCBSDESolver:
    """Regression Monte Carlo solver for ordinary and geometric BSDEs.

    Uses the Bouchard-Touzi backward induction scheme:
        Z[k] = E[Y[k+1] * dW[k+1] | F_{t_k}] / dt  (via regression)
        Y[k] = E[Y[k+1] + g(t_k, Y[k+1], Z[k]) * dt | F_{t_k}]  (via regression)

    Parameters
    ----------
    T : float
        Time horizon.
    M : int
        Number of time steps.
    N : int
        Number of Monte Carlo paths.
    n : int
        Brownian motion dimension.
    seed : int
        Random seed.
    poly_degree : int
        Polynomial degree for regression basis.
    alpha : float
        Ridge regularisation coefficient.
    """

    def __init__(
        self,
        T: float,
        M: int,
        N: int,
        n: int = 1,
        seed: int = 42,
        poly_degree: int = 3,
        alpha: float = 1e-4,
    ) -> None:
        self.T = T
        self.M = M
        self.N = N
        self.n = n
        self.seed = seed
        self.poly_degree = poly_degree
        self.alpha = alpha
        self.dt = T / M
        self.time_grid = np.linspace(0.0, T, M + 1)

    def simulate_paths(self) -> Tuple[np.ndarray, np.ndarray]:
        """Simulate Brownian motion paths.

        Returns
        -------
        W : np.ndarray, shape (M+1, N, n)
        dW : np.ndarray, shape (M, N, n)
        """
        W, dW, _ = simulate_brownian(
            self.T, self.M, self.N, self.n, self.seed
        )
        return W, dW

    def _regress_z(
        self,
        Y_next: np.ndarray,   # (N,)
        dW_next: np.ndarray,  # (N, n)
        state: np.ndarray,    # (N, n)
    ) -> np.ndarray:
        """Estimate Z[k] via regression of Y[k+1] * dW[k+1] / dt on state.

        A mean-centering control variate is applied: the sample mean of Y_next
        is subtracted before forming the regression target.  This is unbiased
        because E[mean(Y)·dW | W_k] = mean(Y)·E[dW | W_k] = 0, but it
        eliminates the quadratic-driver variance bias for constant terminal
        conditions (e.g. X ≡ 1 yields Y_centered ≡ 0 ⟹ Z = 0 exactly).

        Returns
        -------
        Z : np.ndarray, shape (N, n)
        """
        dt = self.dt
        # Mean-centering control variate: removes constant-Y noise
        Y_centered = Y_next - np.mean(Y_next)
        Z = np.empty((self.N, self.n))
        for j in range(self.n):
            target = Y_centered * dW_next[:, j] / dt
            Z[:, j] = regression_conditional_expectation(
                target, state, degree=self.poly_degree, alpha=self.alpha
            )
        return Z

    def _regress_y(
        self,
        target: np.ndarray,  # (N,)
        state: np.ndarray,   # (N, n)
    ) -> np.ndarray:
        """Estimate E[target | state] via polynomial regression.

        Returns
        -------
        Y : np.ndarray, shape (N,)
        """
        return regression_conditional_expectation(
            target, state, degree=self.poly_degree, alpha=self.alpha
        )

    def solve(
        self,
        terminal_fn: Callable[[np.ndarray], np.ndarray],
        driver_fn: Callable[[float, np.ndarray, np.ndarray], np.ndarray],
        W: Optional[np.ndarray] = None,
        dW: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Solve an ordinary BSDE Y_t = X + ∫g ds - ∫Z dW.

        Backward scheme:
          Y[M] = terminal_fn(W[M])
          For k = M-1, ..., 0:
            Z[k] = E[Y[k+1] * dW[k+1] | F_{t_k}] / dt
            Y[k] = E[Y[k+1] + g(t_k, Y[k+1], Z[k]) * dt | F_{t_k}]

        Parameters
        ----------
        terminal_fn : Callable
            Maps W_T of shape (N, n) to terminal value X of shape (N,).
        driver_fn : Callable
            Maps (t, y, z) where y shape (N,) and z shape (N, n) to (N,).
        W : np.ndarray, optional, shape (M+1, N, n)
            Pre-simulated Brownian paths. Simulated if None.
        dW : np.ndarray, optional, shape (M, N, n)
            Pre-simulated increments. Simulated if None.

        Returns
        -------
        Y : np.ndarray, shape (M+1, N)
        Z : np.ndarray, shape (M, N, n)
        """
        if W is None or dW is None:
            W, dW = self.simulate_paths()

        Y = np.zeros((self.M + 1, self.N))
        Z = np.zeros((self.M, self.N, self.n))

        # Terminal condition
        Y[self.M] = terminal_fn(W[self.M])

        # Backward induction
        for k in range(self.M - 1, -1, -1):
            t_k = self.time_grid[k]
            state = W[k]  # (N, n)

            # Estimate Z[k] via regression
            Z[k] = self._regress_z(Y[k + 1], dW[k], state)

            # Compute adjusted target
            driver_val = driver_fn(t_k, Y[k + 1], Z[k])  # (N,)
            target_y = Y[k + 1] + driver_val * self.dt

            # Estimate Y[k] via regression
            Y[k] = self._regress_y(target_y, state)

        return Y, Z

    def solve_geometric(
        self,
        terminal_fn: Callable[[np.ndarray], np.ndarray],
        geo_driver_fn: Callable[[float, np.ndarray, np.ndarray], np.ndarray],
        W: Optional[np.ndarray] = None,
        dW: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Solve a geometric BSDE via transformation to ordinary BSDE.

        Geometric BSDE:
            ρ̃_t = X + ∫ρ̃_s f̃(s, ρ̃_s, Z̃_s) ds - ∫ρ̃_s Z̃_s dW_s

        Transformation: set Z̄_t = ρ̃_t Z̃_t. Then the ordinary BSDE has
        driver ḡ(t, y, z̄) = y * f̃(t, y, z̄ / y).

        After solving for (Ȳ, Z̄), reconstruct Z̃ = Z̄ / Ȳ.

        Parameters
        ----------
        terminal_fn : Callable
            Maps W_T (N, n) → X (N,), must be strictly positive.
        geo_driver_fn : Callable
            Maps (t, y, z̃) → f̃ values (N,), where z̃ has shape (N, n).
        W, dW : np.ndarray, optional
            Pre-simulated paths.

        Returns
        -------
        rho : np.ndarray, shape (M+1, N)   — the process Ȳ = ρ̃
        Z_tilde : np.ndarray, shape (M, N, n)  — the process Z̃
        """
        if W is None or dW is None:
            W, dW = self.simulate_paths()

        # Build ordinary driver from geometric driver
        def ordinary_driver(t: float, y: np.ndarray, zbar: np.ndarray) -> np.ndarray:
            # y: (N,), zbar: (N, n)
            y_safe = np.maximum(y, 1e-12)
            z_tilde = zbar / y_safe[:, np.newaxis]  # (N, n)
            return y_safe * geo_driver_fn(t, y_safe, z_tilde)

        rho, Zbar = self.solve(terminal_fn, ordinary_driver, W=W, dW=dW)

        # Reconstruct Z̃ = Z̄ / ρ̃, guarded against near-zero ρ̃
        rho_safe = np.maximum(rho[:-1], 1e-12)  # (M, N)
        Z_tilde = Zbar / rho_safe[:, :, np.newaxis]  # (M, N, n)

        return rho, Z_tilde
