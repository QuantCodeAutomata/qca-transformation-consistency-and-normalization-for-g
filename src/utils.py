"""Utility functions for BSDE simulation and diagnostics."""

from typing import Any
import numpy as np


def simulate_brownian(
    T: float,
    M: int,
    N: int,
    n: int = 1,
    seed: int = 42,
) -> tuple:
    """Simulate Brownian motion paths on a uniform time grid.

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
        Random seed for reproducibility.

    Returns
    -------
    W : np.ndarray, shape (M+1, N, n)
        Brownian motion paths W[k, i, j] = W_{t_k} on path i, dim j.
    dW : np.ndarray, shape (M, N, n)
        Increments dW[k, i, j] = W_{t_{k+1}} - W_{t_k}.
    dt : float
        Time step size.
    """
    rng = np.random.default_rng(seed)
    dt = T / M
    dW = rng.standard_normal((M, N, n)) * np.sqrt(dt)
    W = np.zeros((M + 1, N, n))
    W[1:] = np.cumsum(dW, axis=0)
    return W, dW, dt


def lognormal_terminal(a: float, b: float, W_T: np.ndarray) -> np.ndarray:
    """Terminal condition X = exp(a + b * W_T[:, 0]).

    Parameters
    ----------
    a : float
        Drift parameter.
    b : float
        Diffusion coefficient.
    W_T : np.ndarray, shape (N, n)
        Brownian motion at terminal time.

    Returns
    -------
    X : np.ndarray, shape (N,)
    """
    return np.exp(a + b * W_T[:, 0])


def shifted_lognormal_terminal(
    c: float, a: float, b: float, W_T: np.ndarray
) -> np.ndarray:
    """Terminal condition X = c + exp(a + b * W_T[:, 0]).

    Parameters
    ----------
    c : float
        Positive shift ensuring strict positivity.
    a, b : float
        Log-normal parameters.
    W_T : np.ndarray, shape (N, n)

    Returns
    -------
    X : np.ndarray, shape (N,)
    """
    return c + np.exp(a + b * W_T[:, 0])


def sigmoid_terminal(a: float, b: float, c: float, W_T: np.ndarray) -> np.ndarray:
    """Terminal condition X = c + sigmoid(a + b * W_T[:, 0]).

    Parameters
    ----------
    a, b : float
        Sigmoid parameters.
    c : float
        Positive shift (c > 0 ensures positivity).
    W_T : np.ndarray, shape (N, n)

    Returns
    -------
    X : np.ndarray, shape (N,)
    """
    return c + 1.0 / (1.0 + np.exp(-(a + b * W_T[:, 0])))


def compute_rmse(x: np.ndarray, y: np.ndarray) -> float:
    """Compute root mean squared error between two arrays.

    Parameters
    ----------
    x, y : np.ndarray
        Arrays of the same shape.

    Returns
    -------
    float
    """
    return float(np.sqrt(np.mean((x - y) ** 2)))


def compute_max_abs_diff(x: np.ndarray, y: np.ndarray) -> float:
    """Compute maximum absolute difference between two arrays.

    Parameters
    ----------
    x, y : np.ndarray

    Returns
    -------
    float
    """
    return float(np.max(np.abs(x - y)))


def compute_positivity_violation_rate(Y: np.ndarray) -> float:
    """Fraction of (t, path) nodes where Y <= 0.

    Parameters
    ----------
    Y : np.ndarray, shape (M+1, N)

    Returns
    -------
    float
    """
    return float(np.mean(Y <= 0))


def compute_min_value(Y: np.ndarray) -> float:
    """Minimum value of Y across all paths and times.

    Parameters
    ----------
    Y : np.ndarray

    Returns
    -------
    float
    """
    return float(np.min(Y))


def make_scenario_metadata(**kwargs: Any) -> dict:
    """Create a dictionary of scenario metadata.

    Parameters
    ----------
    **kwargs
        Arbitrary keyword arguments describing the scenario.

    Returns
    -------
    dict
    """
    return dict(kwargs)
