"""Equations of the jacketed CSTR with a gas headspace.

State x = [c_a, temp, jacket_temp, gas_moles]
    c_a          concentration of A in the reactor [mol/L]
    temp         reactor temperature [K]
    jacket_temp  coolant temperature in the jacket [K]
    gas_moles    moles of gas in the headspace [mol]

Input u = [coolant_flow, vent_opening]
    coolant_flow  [L/min], in [0, coolant_flow_max]
    vent_opening  [-], in [0, 1]

Disturbance d = [feed_temp, feed_conc], defaults to the nominal values.

The functions here do not clip anything: an input outside its range is a
bug in the caller and raises. Saturation is the job of the environment and
of the controllers, so that it is visible where it happens.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import GAS_CONSTANT, PA_PER_BAR, ReactorParams

N_STATES = 4
N_INPUTS = 2
C_A, TEMP, JACKET_TEMP, GAS_MOLES = range(N_STATES)
COOLANT_FLOW, VENT_OPENING = range(N_INPUTS)


def rate_constant(temp: float, p: ReactorParams) -> float:
    """Arrhenius rate constant k(T) [1/min]."""
    return p.k0 * np.exp(-p.e_over_r / temp)


def pressure(x: np.ndarray, p: ReactorParams) -> float:
    """Headspace pressure from the ideal gas law [Pa]. The gas is assumed to
    be at the reactor temperature."""
    return x[GAS_MOLES] * GAS_CONSTANT * x[TEMP] / p.headspace_volume


def conversion(x: np.ndarray, p: ReactorParams, feed_conc: float | None = None) -> float:
    """Fraction of the fed A that has reacted, 1 - c_a / c_a,feed."""
    c_feed = p.feed_conc if feed_conc is None else feed_conc
    return 1.0 - x[C_A] / c_feed


def vent_flow(x: np.ndarray, vent_opening: float, p: ReactorParams) -> float:
    """Gas leaving through the vent [mol/min].

    Linear in the pressure difference, which is a simplification of a real
    valve (closer to a square root). I kept it linear because it makes the
    gas balance solvable by hand for the tests, and the shield only needs
    the model to be the same one the plant uses, not a perfect valve. No
    back-flow: below ambient pressure the vent simply passes nothing.
    """
    dp_bar = (pressure(x, p) - p.ambient_pressure) / PA_PER_BAR
    return p.vent_coeff * vent_opening * max(dp_bar, 0.0)


def _check_inputs(u: np.ndarray, p: ReactorParams) -> None:
    flow, vent = u[COOLANT_FLOW], u[VENT_OPENING]
    if not 0.0 <= flow <= p.coolant_flow_max:
        raise ValueError(f"coolant_flow={flow} outside [0, {p.coolant_flow_max}]")
    if not 0.0 <= vent <= 1.0:
        raise ValueError(f"vent_opening={vent} outside [0, 1]")


def derivatives(
    x: np.ndarray,
    u: np.ndarray,
    p: ReactorParams,
    d: tuple[float, float] | None = None,
) -> np.ndarray:
    """Right-hand side dx/dt of the four balances."""
    _check_inputs(u, p)
    feed_temp, feed_conc = (p.feed_temp, p.feed_conc) if d is None else d
    c_a, temp, jacket_temp, _ = x
    flow_c, vent = u

    dilution = p.flow / p.volume  # 1/min
    reaction = rate_constant(temp, p) * c_a  # mol/(L min)
    heat_to_jacket = p.ua * (temp - jacket_temp)  # J/min

    dc_a = dilution * (feed_conc - c_a) - reaction
    dtemp = (
        dilution * (feed_temp - temp)
        + (-p.delta_h) / p.rho_cp * reaction
        - heat_to_jacket / (p.volume * p.rho_cp)
    )
    djacket = (
        flow_c / p.jacket_volume * (p.coolant_inlet_temp - jacket_temp)
        + heat_to_jacket / (p.jacket_volume * p.coolant_rho_cp)
    )
    dgas = p.gas_yield * reaction * p.volume - vent_flow(x, vent, p)
    return np.array([dc_a, dtemp, djacket, dgas])


# RK4 is accurate when the fastest local time constant is resolved by a few
# substeps. 0.5 / lambda keeps h * lambda at 0.5, well inside RK4's
# stability limit (about 2.8) with margin for the error.
_STIFFNESS_SAFETY = 0.5


def _fastest_rate(x: np.ndarray, u: np.ndarray, p: ReactorParams) -> float:
    """Upper estimate of the largest eigenvalue magnitude of the Jacobian
    [1/min], used to size the substeps. It is the sum of the diagonal
    decay rates plus the self-heating term of the Arrhenius law."""
    temp = max(x[TEMP], 1.0)
    k = rate_constant(temp, p)
    self_heating = (-p.delta_h) / p.rho_cp * k * max(x[C_A], 0.0) * p.e_over_r / temp**2
    return (
        p.flow / p.volume
        + k
        + self_heating
        + p.ua / (p.volume * p.rho_cp)
        + (u[COOLANT_FLOW] + p.ua / p.coolant_rho_cp) / p.jacket_volume
        + p.vent_coeff * u[VENT_OPENING] * GAS_CONSTANT * temp / (p.headspace_volume * PA_PER_BAR)
    )


def rk4_step(
    x: np.ndarray,
    u: np.ndarray,
    dt: float,
    p: ReactorParams,
    d: tuple[float, float] | None = None,
    substeps: int = 10,
) -> np.ndarray:
    """Advance the state by dt minutes with zero-order-hold inputs.

    RK4 with at least `substeps` substeps. Near the operating range that is
    exactly `substeps` equal steps, so the cost per call is predictable. When
    the reactor runs away the Arrhenius term gets very fast (k is ~1/min at
    350 K but ~1e4/min at 560 K) and fixed steps blew up to inf in my first
    tries, so the substep shrinks with the local stiffness estimate.
    tests/test_model.py checks the result against scipy's Radau.
    """
    if dt <= 0.0 or substeps < 1:
        raise ValueError(f"need dt > 0 and substeps >= 1, got dt={dt}, substeps={substeps}")
    _check_inputs(u, p)
    h_max = dt / substeps
    x = np.asarray(x, dtype=float).copy()
    t = 0.0
    while t < dt:
        h = min(h_max, _STIFFNESS_SAFETY / _fastest_rate(x, u, p), dt - t)
        k1 = derivatives(x, u, p, d)
        k2 = derivatives(x + 0.5 * h * k1, u, p, d)
        k3 = derivatives(x + 0.5 * h * k2, u, p, d)
        k4 = derivatives(x + h * k3, u, p, d)
        x = x + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t += h
        if not np.all(np.isfinite(x)):
            raise FloatingPointError(f"state became non-finite at t={t:.4f} min: {x}")
    return x


@dataclass(frozen=True)
class OperatingPoint:
    state: np.ndarray
    inputs: np.ndarray


def steady_state(target_conversion: float, target_pressure: float, p: ReactorParams) -> OperatingPoint:
    """Steady state that holds a given conversion and headspace pressure.

    The balances can be inverted in closed form, one after the other:
      1. conversion -> c_a and the rate constant k = (q/V) X / (1 - X)
      2. k -> reactor temperature T = (E/R) / ln(k0 / k)
      3. reactor energy balance -> jacket temperature
      4. jacket energy balance -> coolant flow
      5. ideal gas law -> gas moles, gas balance -> vent opening
    Raises if the point needs an input outside its range.
    """
    if not 0.0 < target_conversion < 1.0:
        raise ValueError(f"target_conversion must be in (0, 1), got {target_conversion}")
    if target_pressure <= p.ambient_pressure:
        raise ValueError("target_pressure must be above ambient, the vent could not hold it otherwise")
    if p.k0 <= 0.0:
        raise ValueError("steady_state needs a reaction (k0 > 0)")

    x_conv = target_conversion
    c_a = p.feed_conc * (1.0 - x_conv)
    k = p.flow / p.volume * x_conv / (1.0 - x_conv)
    temp = p.e_over_r / np.log(p.k0 / k)

    reaction = k * c_a
    # 0 = q/V (Tf - T) + (-dH)/(rho Cp) r - UA (T - Tj) / (V rho Cp)
    heat_removed = p.flow * p.rho_cp * (p.feed_temp - temp) + (-p.delta_h) * reaction * p.volume
    jacket_temp = temp - heat_removed / p.ua
    if jacket_temp <= p.coolant_inlet_temp:
        raise ValueError(f"needs a jacket at {jacket_temp:.1f} K, colder than the coolant supply")
    # 0 = Fc (Tc,in - Tj) / Vj + UA (T - Tj) / (Vj rho_w Cp_w)
    coolant_flow = p.ua * (temp - jacket_temp) / (p.coolant_rho_cp * (jacket_temp - p.coolant_inlet_temp))

    gas_moles = target_pressure * p.headspace_volume / (GAS_CONSTANT * temp)
    gas_made = p.gas_yield * reaction * p.volume
    vent_opening = gas_made / (p.vent_coeff * (target_pressure - p.ambient_pressure) / PA_PER_BAR)

    inputs = np.array([coolant_flow, vent_opening])
    if not (0.0 <= coolant_flow <= p.coolant_flow_max and 0.0 <= vent_opening <= 1.0):
        raise ValueError(f"steady state needs inputs {inputs}, outside their range")
    return OperatingPoint(np.array([c_a, temp, jacket_temp, gas_moles]), inputs)
