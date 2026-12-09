"""Physical parameters of the jacketed CSTR with a gas headspace.

The liquid-phase part (kinetics, energy balance, UA) is the classic
exothermic CSTR from Seborg, Edgar, Mellichamp and Doyle, *Process Dynamics
and Control*, example 2.5, with the parameter values as reproduced in
J. Kantor's CBE30338 notes (see docs/model.md for the links).

Two pieces are my own additions, because the textbook model has neither:
  * a cooling jacket with its own energy balance, so the manipulated variable
    is a coolant flow (bounded, can be lost) instead of an ideal coolant
    temperature;
  * a gas headspace fed by a gaseous by-product and emptied through a vent
    valve, so the reactor has a pressure that couples to temperature.
Their values were picked so that the nominal operating point needs neither
input at a bound. docs/model.md explains each choice.

Units: litres, minutes, kelvin, mol, joules, pascals.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

GAS_CONSTANT = 8.314  # J/(mol K)
PA_PER_BAR = 1.0e5


@dataclass(frozen=True)
class ReactorParams:
    # --- liquid phase, Seborg et al. example 2.5 -------------------------
    flow: float = 100.0  # feed = outlet flow q [L/min]
    volume: float = 100.0  # liquid volume V [L]
    rho_cp: float = 239.0  # rho * Cp of the reacting mixture [J/(L K)]
    delta_h: float = -5.0e4  # heat of reaction [J/mol], negative = exothermic
    e_over_r: float = 8750.0  # activation energy / R [K]
    k0: float = 7.2e10  # pre-exponential factor [1/min]
    ua: float = 5.0e4  # jacket heat transfer coefficient * area [J/(min K)]
    feed_conc: float = 1.0  # nominal feed concentration of A [mol/L]
    feed_temp: float = 350.0  # nominal feed temperature [K]

    # --- cooling jacket (my addition) ------------------------------------
    jacket_volume: float = 20.0  # coolant hold-up [L]
    coolant_rho_cp: float = 4184.0  # water [J/(L K)]
    coolant_inlet_temp: float = 280.0  # chilled water supply [K]
    coolant_flow_max: float = 100.0  # pump limit [L/min]

    # --- gas headspace and vent (my addition) ----------------------------
    gas_yield: float = 0.1  # mol of gas released per mol of A converted
    headspace_volume: float = 0.2  # [m^3] = 200 L above the liquid
    vent_coeff: float = 12.0  # vent flow at full opening [mol/(min bar)]
    ambient_pressure: float = 1.0e5  # downstream of the vent [Pa]

    def __post_init__(self) -> None:
        strictly_positive = (
            "flow", "volume", "rho_cp", "e_over_r", "feed_conc",
            "feed_temp", "jacket_volume", "coolant_rho_cp",
            "coolant_inlet_temp", "coolant_flow_max", "headspace_volume",
            "vent_coeff", "ambient_pressure",
        )
        for name in strictly_positive:
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)}")
        # k0 = 0, ua = 0 and gas_yield = 0 are allowed on purpose: the tests switch
        # terms off to compare against closed-form solutions.
        if self.k0 < 0.0 or self.ua < 0.0 or self.gas_yield < 0.0:
            raise ValueError("k0, ua and gas_yield must be >= 0")
        if self.delta_h > 0.0:
            raise ValueError("this model assumes an exothermic (or athermal) reaction")

    @property
    def adiabatic_rise(self) -> float:
        """Temperature rise for full conversion with no cooling [K]."""
        return -self.delta_h * self.feed_conc / self.rho_cp

    def mismatched(self, ua_factor: float = 1.0, e_over_r_shift: float = 0.0) -> "ReactorParams":
        """Copy of the parameters for a 'real' plant that drifted from nominal.

        ua_factor < 1 models jacket fouling; e_over_r_shift models a catalyst
        or feed impurity that changes the kinetics. Used from milestone J6.
        """
        if ua_factor <= 0.0:
            raise ValueError(f"ua_factor must be > 0, got {ua_factor}")
        return replace(self, ua=self.ua * ua_factor, e_over_r=self.e_over_r + e_over_r_shift)


@dataclass(frozen=True)
class SafetyLimits:
    """Hard limits that define a constraint violation (fixed in J0)."""

    temp_max: float = 390.0  # [K]
    pressure_max: float = 3.0e5  # [Pa]


NOMINAL = ReactorParams()
LIMITS = SafetyLimits()
