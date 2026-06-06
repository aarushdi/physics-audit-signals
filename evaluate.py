"""Reference solve, true error E, and the audit-vs-error ranking (Spearman).

Usage:
    python evaluate.py                 # self-check + synthetic demo on all systems

To score a real LLM trajectory, load it as an (N, d) array on the system's grid
and call `audit(system, Y)`; compare across models with `spearman(...)`.
"""
from __future__ import annotations
import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import spearmanr

from systems import ALL_SYSTEMS, System
from audit_signals import conservation_residual, step_consistency


def reference(system: System) -> np.ndarray:
    """High-accuracy reference trajectory y* on the system grid (offline only)."""
    t = system.grid()
    sol = solve_ivp(system.f, (system.t0, system.tf), system.y0,
                    method="DOP853", t_eval=t, rtol=1e-11, atol=1e-13)
    return sol.y.T  # (N, d)


def true_error(Yhat: np.ndarray, Ystar: np.ndarray) -> float:
    """E = max_i ||y*_i - yhat_i|| / max_i ||y*_i||  (offline validation only)."""
    num = np.max(np.linalg.norm(Ystar - Yhat, axis=1))
    den = np.max(np.linalg.norm(Ystar, axis=1))
    return num / den


def audit(system: System, Y: np.ndarray) -> dict:
    """Ground-truth-free signals for a returned trajectory Y."""
    return {
        "R": conservation_residual(Y, system.invariants),
        "S": step_consistency(system.grid(), Y, system.f),
    }


def spearman(signal_vals, error_vals) -> float:
    rho, _ = spearmanr(signal_vals, error_vals)
    return float(rho)


def _demo():
    rng = np.random.default_rng(0)
    print(f"{'system':24s} {'R(ref)':>10s} {'S(ref)':>10s}   "
          f"{'R(noisy)':>10s} {'S(noisy)':>10s} {'E(noisy)':>10s}")
    print("-" * 84)
    for sys in ALL_SYSTEMS:
        ystar = reference(sys)
        # self-check: R(ref) ~ 0 (invariants preserved); S(ref) is the
        # forward-difference truncation floor at this grid resolution, not 0.
        a_ref = audit(sys, ystar)
        # synthetic "hallucination": a plausible-looking but wrong trajectory
        noisy = ystar + 0.05 * np.std(ystar) * rng.standard_normal(ystar.shape)
        a_noisy = audit(sys, noisy)
        e_noisy = true_error(noisy, ystar)
        print(f"{sys.name:24s} {a_ref['R']:10.2e} {a_ref['S']:10.2e}   "
              f"{a_noisy['R']:10.2e} {a_noisy['S']:10.2e} {e_noisy:10.2e}")
    print("\nR(ref) ~ 0 (invariants preserved). S(ref) is the finite-difference\n"
          "truncation floor at this resolution -- not 0 -- and the audit compares\n"
          "trajectories on the *same* grid: a hallucinated trajectory raises R\n"
          "and/or S above the reference. Replace `noisy` with a parsed LLM\n"
          "trajectory to reproduce the paper's per-task ranking.")


if __name__ == "__main__":
    _demo()
