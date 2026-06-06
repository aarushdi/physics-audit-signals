# Physics-Based Audit Signals for LLM Trajectories

Reference implementation for **"Detecting LLM Hallucination on Dynamical Systems
via Physics-Based Audit Signals"** (Conference on Physics and AI at Stanford
University, PAI 2026).

When an LLM is asked to numerically integrate a known ODE, its mistakes are
*silent*: a smooth, bounded, correctly-initialized trajectory can still be wrong
by orders of magnitude. We score such a trajectory with two **ground-truth-free**
signals that read only the model's output and the equations of motion the user
already knows — no reference solver:

- **`R` — conservation residual** (Eq. 1): do quantities that should be conserved
  (energy, momentum, …) stay constant along the output?
- **`S` — step consistency** (Eq. 2): does each step satisfy the ODE locally,
  via a finite-difference-vs-RHS check?

The signals are **output-level**: they audit a returned trajectory regardless of
whether the model emitted numbers directly or ran integration code it wrote.

## Files

| File | Contents |
|------|----------|
| `audit_signals.py` | `R` and `S`, exactly as Eqs. (1)–(2). |
| `systems.py`       | The six benchmark systems (Kepler, harmonic, pendulum, figure-8 three-body, Lotka–Volterra, conservative Duffing) with RHS `f`, initial conditions, and invariants. |
| `evaluate.py`      | Reference solve (DOP853), true error `E` (offline only), and Spearman ranking of signals vs. error. Run directly for a self-check + synthetic demo. |

## Quickstart

```sh
pip install -r requirements.txt
python evaluate.py
```

This prints, per system, the audit signals on the high-accuracy reference (a
self-check) and on a synthetic "hallucinated" trajectory. `R(ref) ≈ 0` because
the reference preserves invariants; `S(ref)` is the finite-difference truncation
floor at the grid resolution (not 0) — the audit compares trajectories on the
same grid, so a wrong trajectory raises `R` and/or `S` above the reference.

## Scoring your own trajectory

```python
from systems import kepler
from audit_signals import conservation_residual, step_consistency

Y = ...  # (N, d) array on kepler.grid(): the model's returned trajectory
R = conservation_residual(Y, kepler.invariants)
S = step_consistency(kepler.grid(), Y, kepler.f)
```

## Note on data

This repository contains the **method and benchmark systems**. The frontier-LLM
responses used in the paper are model- and date-specific; the harness scores any
trajectory supplied as an `(N, d)` array, so results can be reproduced by pasting
in your own model outputs.

## Citation

```bibtex
@inproceedings{rushdi2026physics,
  title     = {Detecting LLM Hallucination on Dynamical Systems via Physics-Based Audit Signals},
  author    = {Rushdi, Ahmad A.},
  booktitle = {Conference on Physics and AI at Stanford University (PAI 2026)},
  year      = {2026}
}
```

## License

MIT — see [LICENSE](LICENSE).
