"""Checks of the reactor model against results I can derive by hand.

Each expected value below is written as a number, and the comment above it
shows how I got it, so a reader can redo the calculation on paper.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from conftest import assert_close
from shielded_rl_reactor import model as m
from shielded_rl_reactor.params import LIMITS, NOMINAL, ReactorParams

DT = 0.1  # control period used in the project [min]


def simulate(x0, u, minutes, p, d=None):
    x = np.asarray(x0, dtype=float)
    for _ in range(round(minutes / DT)):
        x = m.rk4_step(x, np.asarray(u, dtype=float), DT, p, d)
    return x


# --------------------------------------------------------------------------
# 1. No reaction, no jacket: the reactor is a pure mixing tank.
#    dc/dt = (q/V)(c_f - c)  and  dT/dt = (q/V)(T_f - T), with q/V = 1 /min.
#    From c0 = 0.2 mol/L, T0 = 380 K, after t = 2 min:
#      c = 1 + (0.2 - 1) e^-2 = 1 - 0.8 * 0.135335 = 0.891732 mol/L
#      T = 350 + (380 - 350) e^-2 = 350 + 30 * 0.135335 = 354.060058 K
# --------------------------------------------------------------------------
def test_mixing_tank_without_reaction_matches_exponential():
    p = replace(NOMINAL, k0=0.0, ua=0.0)
    x = simulate([0.2, 380.0, 300.0, 10.0], [0.0, 0.0], 2.0, p)
    assert_close("c_a(2 min)", x[m.C_A], 0.891732, abs_=1e-6)
    assert_close("T(2 min)", x[m.TEMP], 354.060058, abs_=1e-5)


# --------------------------------------------------------------------------
# 2. Adiabatic reactor (UA = 0) WITH the nonlinear reaction.
#    z = T + beta * c_a with beta = -dH / (rho Cp) = 5e4 / 239 = 209.205021 K L/mol.
#    Summing the two balances, the reaction terms cancel exactly:
#      dz/dt = (q/V) (T_f + beta c_f - z)
#    so z relaxes exponentially whatever the kinetics do.
#    z0 = 350 + 209.205021 * 0.5 = 454.602510,  z_inf = 350 + 209.205021 = 559.205021
#    z(1 min) = 559.205021 - 104.602510 * e^-1 = 559.205021 - 38.481113 = 520.723908
# --------------------------------------------------------------------------
def test_adiabatic_invariant_cancels_the_kinetics():
    p = replace(NOMINAL, ua=0.0)
    x = simulate([0.5, 350.0, 300.0, 10.0], [0.0, 1.0], 1.0, p)
    beta = 5.0e4 / 239.0
    assert_close("z(1 min)", x[m.TEMP] + beta * x[m.C_A], 520.723908, abs_=1e-4)


# --------------------------------------------------------------------------
# 3. Steady state at 50 % conversion, 2 bar. This is the classic middle
#    (open-loop unstable) point of Seborg's example.
#    k = (q/V) X / (1 - X) = 1 * 0.5 / 0.5 = 1 /min
#    T = (E/R) / ln(k0 / k) = 8750 / ln(7.2e10) = 8750 / 24.999932 = 350.000953 K
#    heat to remove = q rho Cp (T_f - T) + (-dH) k c_a V
#                   = 100*239*(-0.000953) + 5e4 * 1 * 0.5 * 100 = 2 499 977 J/min
#    T_j = T - 2 499 977 / 5e4 = 350.000953 - 49.999545 = 300.001408 K
#    F_c = UA (T - T_j) / (rho_w Cp_w (T_j - T_c,in))
#        = 2 499 977 / (4184 * 20.001408) = 29.873342 L/min
#    n   = P V_g / (R T) = 2e5 * 0.2 / (8.314 * 350.000953) = 13.746139 mol
#    u_v = gas made / (C_v * dP) = 0.1 * 50 / (12 * 1) = 0.416667
# --------------------------------------------------------------------------
def test_steady_state_at_fifty_percent_matches_hand_calculation():
    op = m.steady_state(0.5, 2.0e5, NOMINAL)
    assert_close("c_a", op.state[m.C_A], 0.5, abs_=1e-12)
    assert_close("T", op.state[m.TEMP], 350.000953, abs_=1e-5)
    assert_close("T_j", op.state[m.JACKET_TEMP], 300.001408, abs_=1e-5)
    assert_close("n_gas", op.state[m.GAS_MOLES], 13.746139, abs_=1e-5)
    assert_close("F_c", op.inputs[m.COOLANT_FLOW], 29.873342, abs_=1e-5)
    assert_close("u_vent", op.inputs[m.VENT_OPENING], 0.416667, abs_=1e-6)
    assert_close("P", m.pressure(op.state, NOMINAL), 2.0e5, rel=1e-12)


@pytest.mark.parametrize("conversion", [0.3, 0.5, 0.7, 0.85, 0.9])
def test_steady_state_derivatives_are_zero(conversion):
    op = m.steady_state(conversion, 2.0e5, NOMINAL)
    dx = m.derivatives(op.state, op.inputs, NOMINAL)
    # Scale each derivative by a typical size of its state so one tolerance fits all.
    scale = np.array([1.0, 100.0, 100.0, 10.0])
    for name, value in zip(["dc_a", "dT", "dT_j", "dn"], dx / scale):
        assert_close(f"{name}/scale at X={conversion}", value, 0.0, abs_=1e-9)


# --------------------------------------------------------------------------
# 4. Gas balance alone: no reaction, reactor held at 350 K (T = T_f, UA = 0).
#    dn/dt = -C_v u (n R T / V_g - P_atm) / 1e5 is linear in n:
#      R T       = 8.314 * 350 = 2909.9 J/mol
#      n_eq      = P_atm V_g / (R T) = 1e5 * 0.2 / 2909.9 = 6.873088 mol
#      tau       = 1e5 V_g / (C_v u R T) = 2e4 / (12 * 0.5 * 2909.9) = 1.145515 min
#      n0 (2.5 bar) = 2.5e5 * 0.2 / 2909.9 = 17.182721 mol
#      n(1 min)  = 6.873088 + 10.309633 * e^(-1/1.145515) = 11.179516 mol
#      P(1 min)  = 11.179516 * 2909.9 / 0.2 = 162 656.4 Pa
# --------------------------------------------------------------------------
def test_vent_empties_headspace_exponentially():
    p = replace(NOMINAL, k0=0.0, ua=0.0)
    x = simulate([1.0, 350.0, 300.0, 17.182721], [0.0, 0.5], 1.0, p)
    assert_close("n_gas(1 min)", x[m.GAS_MOLES], 11.179516, abs_=1e-5)
    assert_close("P(1 min)", m.pressure(x, p), 162656.4, abs_=1.0)


def test_vent_never_sucks_gas_back_below_ambient():
    p = replace(NOMINAL, k0=0.0, ua=0.0)
    n_low = 0.5e5 * 0.2 / (8.314 * 350.0)  # 0.5 bar in the headspace
    x = simulate([1.0, 350.0, 300.0, n_low], [0.0, 1.0], 1.0, p)
    assert_close("n_gas below ambient", x[m.GAS_MOLES], n_low, rel=1e-12)


# --------------------------------------------------------------------------
# 5. The fixed-step integrator against an adaptive implicit reference.
# --------------------------------------------------------------------------
def test_rk4_matches_radau_over_a_varying_input_sequence():
    op = m.steady_state(0.7, 2.0e5, NOMINAL)
    rng = np.random.default_rng(0)
    inputs = np.column_stack([rng.uniform(20, 60, 50), rng.uniform(0.3, 0.9, 50)])

    x = op.state.copy()
    x_ref = op.state.copy()
    for u in inputs:
        x = m.rk4_step(x, u, DT, NOMINAL)
        sol = solve_ivp(lambda _t, y, u=u: m.derivatives(y, u, NOMINAL), (0.0, DT), x_ref,
                        method="Radau", rtol=1e-11, atol=1e-11)
        x_ref = sol.y[:, -1]
    for i, name in enumerate(["c_a", "T", "T_j", "n_gas"]):
        assert_close(f"{name} RK4 vs Radau after 5 min", x[i], x_ref[i], rel=1e-6)


def test_integrator_survives_a_full_runaway():
    # Cooling lost at the hot operating point: the Arrhenius term goes from
    # ~6 /min to ~1e4 /min. A fixed 0.01 min step returned inf here before
    # the substeps were made adaptive.
    op = m.steady_state(0.85, 2.0e5, NOMINAL)
    x = simulate(op.state, [0.0, op.inputs[1]], 5.0, NOMINAL)
    assert np.all(np.isfinite(x)), f"ECHEC: etat non fini {x}"
    # Upper bound: feed temperature + adiabatic rise + the heat the jacket
    # gives back is small, so T cannot exceed T_f + 209.2 K by much.
    assert x[m.TEMP] < 350.0 + NOMINAL.adiabatic_rise + 1.0, f"ECHEC: T = {x[m.TEMP]:.1f} K non physique"


# --------------------------------------------------------------------------
# 6. The problem is not trivial: the limits are reachable, and reachable
#    fast. If these fail after a parameter change, the shield would have
#    nothing to do and the whole study would be empty.
# --------------------------------------------------------------------------
def test_halving_the_cooling_breaks_the_temperature_limit_within_a_minute():
    op = m.steady_state(0.85, 2.0e5, NOMINAL)
    x = op.state.copy()
    u = np.array([0.5 * op.inputs[0], op.inputs[1]])
    for step in range(10):
        x = m.rk4_step(x, u, DT, NOMINAL)
        if x[m.TEMP] > LIMITS.temp_max:
            return
    raise AssertionError(f"ECHEC: T = {x[m.TEMP]:.1f} K apres 1 min, attendu > {LIMITS.temp_max} K")


def test_closing_the_vent_breaks_the_pressure_limit_within_two_minutes():
    op = m.steady_state(0.5, 2.0e5, NOMINAL)
    x = op.state.copy()
    u = np.array([op.inputs[0], 0.0])
    for step in range(20):
        x = m.rk4_step(x, u, DT, NOMINAL)
        if m.pressure(x, NOMINAL) > LIMITS.pressure_max:
            return
    raise AssertionError(f"ECHEC: P = {m.pressure(x, NOMINAL):.0f} Pa apres 2 min, attendu > {LIMITS.pressure_max} Pa")


def test_full_cooling_and_full_vent_stay_safe_from_the_hot_point():
    # Candidate backup action for the shield (J4): it must not itself cause a violation.
    op = m.steady_state(0.85, 2.0e5, NOMINAL)
    x = op.state.copy()
    for _ in range(100):
        x = m.rk4_step(x, np.array([NOMINAL.coolant_flow_max, 1.0]), DT, NOMINAL)
        assert x[m.TEMP] <= LIMITS.temp_max, f"ECHEC: T = {x[m.TEMP]:.1f} K"
        assert m.pressure(x, NOMINAL) <= LIMITS.pressure_max, f"ECHEC: P = {m.pressure(x, NOMINAL):.0f} Pa"


# --------------------------------------------------------------------------
# 7. Guard rails.
# --------------------------------------------------------------------------
@pytest.mark.parametrize("u", [[-1.0, 0.5], [101.0, 0.5], [30.0, -0.1], [30.0, 1.1]])
def test_inputs_out_of_range_are_rejected(u):
    op = m.steady_state(0.5, 2.0e5, NOMINAL)
    with pytest.raises(ValueError):
        m.derivatives(op.state, np.array(u), NOMINAL)


def test_unreachable_steady_state_is_rejected():
    # 90 % conversion releases 0.1 * 0.9 * 100 = 9 mol/min of gas. Holding
    # 1.5 bar needs u_v = 9 / (12 * 0.5) = 1.5, more than a fully open vent.
    # The function must say so, not return a vent opening of 150 %.
    with pytest.raises(ValueError):
        m.steady_state(0.9, 1.5e5, NOMINAL)


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError):
        ReactorParams(volume=0.0)
    with pytest.raises(ValueError):
        ReactorParams(delta_h=+1.0)
    with pytest.raises(ValueError):
        NOMINAL.mismatched(ua_factor=0.0)


def test_mismatched_plant_changes_only_what_it_should():
    # 20 % jacket fouling: UA = 0.8 * 5e4 = 4e4. E/R shift of +50 K: 8800 K.
    p = NOMINAL.mismatched(ua_factor=0.8, e_over_r_shift=50.0)
    assert_close("UA", p.ua, 4.0e4, abs_=1e-9)
    assert_close("E/R", p.e_over_r, 8800.0, abs_=1e-9)
    assert_close("k0 unchanged", p.k0, NOMINAL.k0, abs_=0.0)
