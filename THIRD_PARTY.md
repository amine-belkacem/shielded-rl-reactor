# Third-party software and sources

## Used now (J0)

| Package | License | Role |
|---|---|---|
| NumPy | BSD-3-Clause | arrays, model arithmetic |
| SciPy | BSD-3-Clause | Radau reference solver in the tests |
| Matplotlib | Matplotlib license (PSF-based, BSD-compatible) | figures |
| pytest | MIT | tests |

## Planned (license checked again when each one is added)

| Package | License | Milestone |
|---|---|---|
| Gymnasium | MIT | J1, environment API |
| CasADi (+ IPOPT) | LGPL-3.0 (IPOPT: EPL-2.0) | J2, nonlinear MPC, used as an unmodified library |
| Stable-Baselines3 | MIT | J3, PPO |
| PyTorch | BSD-3-Clause | J3, through Stable-Baselines3 |

## Model parameters

The liquid-phase parameters are a textbook example, not data:
D. E. Seborg, T. F. Edgar, D. A. Mellichamp, F. J. Doyle III,
*Process Dynamics and Control*, Wiley, example 2.5. I took the values as they
are reproduced in J. Kantor's course notes (CBE 30338, University of Notre
Dame): <https://jckantor.github.io/cbe30338-book/notebooks/02.07-Exothermic-CSTR.html>.
No code was copied from those notes. The jacket and gas headspace are my own
additions, described in [docs/model.md](docs/model.md).
