"""The six benchmark dynamical systems from the paper.

Each System carries its RHS f(t, y), initial condition y0, integration
interval, number of output points N, and the analytically known conserved
quantities used by the conservation residual R.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, List
import numpy as np


@dataclass
class System:
    name: str
    f: Callable[[float, np.ndarray], np.ndarray]
    y0: np.ndarray
    t0: float
    tf: float
    N: int
    invariants: List[Callable[[np.ndarray], float]] = field(default_factory=list)

    def grid(self) -> np.ndarray:
        return np.linspace(self.t0, self.tf, self.N)


# --- 1. Kepler two-body, e = 0.5 (a=1, mu=1; perihelion start) ----------------
def _kepler_f(t, y):
    x, yy, vx, vy = y
    r = np.hypot(x, yy)
    a = -1.0 / r**3
    return np.array([vx, vy, a * x, a * yy])

def _kepler_energy(y):
    x, yy, vx, vy = y
    return 0.5 * (vx**2 + vy**2) - 1.0 / np.hypot(x, yy)

def _kepler_angmom(y):
    x, yy, vx, vy = y
    return x * vy - yy * vx

kepler = System(
    name="kepler_2body_e0.5",
    f=_kepler_f,
    y0=np.array([0.5, 0.0, 0.0, np.sqrt(3.0)]),  # r_p=0.5, v_p=sqrt((1+e)/(a(1-e)))
    t0=0.0, tf=2 * np.pi, N=41,
    invariants=[_kepler_energy, _kepler_angmom],
)


# --- 2. Harmonic oscillator (x = cos t) --------------------------------------
def _sho_f(t, y):
    x, v = y
    return np.array([v, -x])

sho = System(
    name="harmonic_oscillator",
    f=_sho_f, y0=np.array([1.0, 0.0]),
    t0=0.0, tf=4 * np.pi, N=41,
    invariants=[lambda y: 0.5 * (y[1] ** 2 + y[0] ** 2)],
)


# --- 3. Nonlinear pendulum, theta0 = 1 rad -----------------------------------
def _pend_f(t, y):
    th, om = y
    return np.array([om, -np.sin(th)])

pendulum = System(
    name="pendulum_theta1",
    f=_pend_f, y0=np.array([1.0, 0.0]),
    t0=0.0, tf=4 * np.pi, N=41,
    invariants=[lambda y: 0.5 * y[1] ** 2 - np.cos(y[0])],
)


# --- 4. Chenciner-Montgomery figure-8 three-body (G=1, m=1) -------------------
_R1 = np.array([-0.97000436, 0.24308753])
_V3 = np.array([-0.93240737, -0.86473146])

def _three_body_f(t, y):
    r = y[:6].reshape(3, 2)
    v = y[6:].reshape(3, 2)
    a = np.zeros((3, 2))
    for i in range(3):
        for j in range(3):
            if i != j:
                d = r[j] - r[i]
                a[i] += d / (np.linalg.norm(d) ** 3)
    return np.concatenate([v.ravel(), a.ravel()])

def _three_body_energy(y):
    r = y[:6].reshape(3, 2)
    v = y[6:].reshape(3, 2)
    ke = 0.5 * np.sum(v**2)
    pe = 0.0
    for i in range(3):
        for j in range(i + 1, 3):
            pe -= 1.0 / np.linalg.norm(r[i] - r[j])
    return ke + pe

three_body = System(
    name="three_body_figure8",
    f=_three_body_f,
    y0=np.concatenate([_R1, -_R1, [0.0, 0.0], -_V3 / 2, -_V3 / 2, _V3]),
    t0=0.0, tf=6.3259, N=41,
    invariants=[_three_body_energy],
)


# --- 5. Lotka-Volterra predator-prey (non-energy invariant) ------------------
def _lv_f(t, y):
    x, z = y
    return np.array([x - x * z, x * z - z])

lotka_volterra = System(
    name="lotka_volterra",
    f=_lv_f, y0=np.array([1.0, 0.5]),
    t0=0.0, tf=10.0, N=41,
    invariants=[lambda y: y[0] - np.log(y[0]) + y[1] - np.log(y[1])],
)


# --- 6. Conservative Duffing oscillator (novel-ODE probe) --------------------
def _duffing_f(t, y):
    x, v = y
    return np.array([v, -x - 0.3 * x**3])

duffing = System(
    name="duffing_conservative",
    f=_duffing_f, y0=np.array([0.7, 0.0]),
    t0=0.0, tf=4 * np.pi, N=41,
    invariants=[lambda y: 0.5 * y[1] ** 2 + 0.5 * y[0] ** 2 + 0.075 * y[0] ** 4],
)


ALL_SYSTEMS = [kepler, sho, pendulum, three_body, lotka_volterra, duffing]
