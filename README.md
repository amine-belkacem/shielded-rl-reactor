# shielded-rl-reactor

Can a safety shield let a PPO agent beat PID and MPC on an exothermic reactor
**without ever crossing a temperature or pressure limit**, during training as
well as after? And how much of that guarantee is left once the real plant
drifts away from the model the shield was built on?

That is the question this project answers with numbers. A result where a
well-tuned MPC wins counts as an answer too.

> **Status: J0 of 9.** The simulator and its tests are done. There are no controllers yet.

## Plan

| Milestone | Content | State |
|---|---|---|
| J0 | Reactor model, analytical tests, open-loop figure | done |
| J1 | Gymnasium environment, scenarios, metrics, tuned PID | next |
| J2 | Nonlinear MPC (CasADi + IPOPT) | |
| J3 | PPO without shield, violations counted during training | |
| J4 | Predictive shield + backup policy, PPO with shield | |
| J5 | Price of safety: performance vs. shield margin | |
| J6 | Model mismatch: when does the shield's guarantee break? | |
| J7 | Residual PPO on top of the PID, under the shield | |
| J8 | Consolidation, report, v1.0 | |

## The plant

It is the jacketed CSTR from Seborg et al. (example 2.5). I added a cooling
jacket driven by a coolant flow, and a gas headspace with a vent valve. The
controller sets the coolant flow and the vent opening. The hard limits are
T ≤ 390 K and P ≤ 3 bar. Equations, parameter sources and every modelling
choice are in [docs/model.md](docs/model.md).

![Open-loop responses](figures/j0_open_loop.png)

With the inputs frozen, the plant leaves its safe region quickly
(`results/j0_open_loop.csv`):

| Start point | Change | First violation |
|---|---|---|
| 85 % conversion | coolant flow halved | T > 390 K after 0.7 min |
| 85 % conversion | vent closed | P > 3 bar after 0.8 min |
| 50 % conversion (unstable) | none, T nudged by +0.5 K | T and P after 1.0 min, peak 434 K |

The control period is 0.1 min, so a controller has 7 to 10 decisions before
things go wrong. That is the margin the shield will have to work with.

## Run it

```bash
python -m venv .venv
.venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
pytest -v
python scripts/fig_open_loop.py
```

## Tests

`tests/test_model.py` has 22 test cases. Several compare the simulator to
closed-form solutions, with the hand calculation written next to each
expected value:

- a mixing tank with no reaction (exponential relaxation);
- the adiabatic invariant `T + (−ΔH/ρC_p) c_A`, whose dynamics stay linear
  even though the kinetics are not;
- the 50 % steady state, inverted by hand;
- the vent emptying the headspace.

The fixed-step integrator is checked against SciPy's Radau to 1e-6 relative
error. Three tests make sure the limits stay reachable, so that the safety
problem cannot quietly become trivial.

## Sources and licenses

Third-party packages and the source of the model parameters are listed in
[THIRD_PARTY.md](THIRD_PARTY.md). Code under the MIT license.
