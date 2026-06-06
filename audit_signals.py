"""Two ground-truth-free audit signals for LLM-produced ODE trajectories.

R (conservation residual) and S (step consistency), exactly as defined in
"Detecting LLM Hallucination on Dynamical Systems via Physics-Based Audit
Signals" (PAI 2026), Eqs. (1) and (2). Both read only the returned trajectory
and the system's known RHS / invariants -- no reference solver.
"""
from __future__ import annotations
import numpy as np

EPS = 1e-3  # floor matching the paper


def conservation_residual(Y, invariants, eps: float = EPS) -> float:
    r"""Eq. (1): max_k  max_i |phi_k(y_i) - phi_k(y_0)| / max(|phi_k(y_0)|, eps).

    Y          : (N, d) array, the returned trajectory.
    invariants : list of callables phi(y) -> scalar that should stay constant.
    """
    Y = np.asarray(Y, dtype=float)
    R = 0.0
    for phi in invariants:
        vals = np.array([float(phi(y)) for y in Y])
        phi0 = vals[0]
        dev = np.max(np.abs(vals - phi0)) / max(abs(phi0), eps)
        R = max(R, dev)
    return R


def step_consistency(t, Y, f, eps: float = EPS) -> float:
    r"""Eq. (2): max_i ||(y_{i+1}-y_i)/dt - f(t_i, y_i)|| / max(||f(t_i, y_i)||, eps).

    t : (N,) array of times, Y : (N, d) trajectory, f : RHS f(t, y) -> (d,).
    """
    t = np.asarray(t, dtype=float)
    Y = np.asarray(Y, dtype=float)
    S = 0.0
    for i in range(len(t) - 1):
        dt = t[i + 1] - t[i]
        fd = (Y[i + 1] - Y[i]) / dt
        rhs = np.asarray(f(t[i], Y[i]), dtype=float)
        num = np.linalg.norm(fd - rhs)
        den = max(np.linalg.norm(rhs), eps)
        S = max(S, num / den)
    return S
