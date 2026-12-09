"""J0 figure: how fast the reactor leaves its safe region with no controller.

Three things are shown, all with the inputs frozen (open loop):
  * the hot operating point (85 % conversion, 2 bar) with nominal inputs,
    with half the coolant flow, and with the vent closed;
  * the middle operating point (50 %), which is open-loop unstable: a
    +0.5 K nudge is enough to send it away.

Writes figures/j0_open_loop.png and results/j0_open_loop.csv.
Run from the repository root:  python scripts/fig_open_loop.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from shielded_rl_reactor import model as m
from shielded_rl_reactor.params import LIMITS, NOMINAL, PA_PER_BAR

ROOT = Path(__file__).resolve().parents[1]
DT = 0.1  # [min]
HORIZON = 5.0  # [min]
NOMINAL_PRESSURE = 2.0e5  # [Pa]

# Project palette (see README): teal, violet, magenta, yellow; grey for references.
TEAL, VIOLET, MAGENTA, YELLOW, GREY = "#1baf7a", "#6250d6", "#e87ba4", "#eda100", "#8a8986"


def run(x0: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    steps = round(HORIZON / DT)
    t = np.arange(steps + 1) * DT
    temps, pressures = [x0[m.TEMP]], [m.pressure(x0, NOMINAL)]
    x = x0.copy()
    for _ in range(steps):
        x = m.rk4_step(x, u, DT, NOMINAL)
        temps.append(x[m.TEMP])
        pressures.append(m.pressure(x, NOMINAL))
    return t, np.array(temps), np.array(pressures)


def first_crossing(t: np.ndarray, y: np.ndarray, limit: float) -> float | None:
    above = np.nonzero(y > limit)[0]
    return round(float(t[above[0]]), 2) if above.size else None


def main() -> None:
    hot = m.steady_state(0.85, NOMINAL_PRESSURE, NOMINAL)
    mid = m.steady_state(0.50, NOMINAL_PRESSURE, NOMINAL)
    nudged = mid.state + np.array([0.0, 0.5, 0.0, 0.0])

    cases = [
        # Drawn first and wider: with the vent closed the temperature is the
        # same as with the inputs held, and the magenta line sits on top.
        ("85 %, inputs held", TEAL, "-", hot.state, hot.inputs),
        ("85 %, coolant flow halved", VIOLET, "-", hot.state, hot.inputs * np.array([0.5, 1.0])),
        ("85 %, vent closed", MAGENTA, "-", hot.state, hot.inputs * np.array([1.0, 0.0])),
        ("50 %, inputs held, T + 0.5 K", YELLOW, "--", nudged, mid.inputs),
    ]

    fig, (ax_t, ax_p) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    rows = []
    for i, (label, color, style, x0, u) in enumerate(cases):
        t, temp, pres = run(x0, u)
        width = 4.5 if i == 0 else 2.0
        ax_t.plot(t, temp, color=color, ls=style, lw=width, label=label)
        ax_p.plot(t, pres / PA_PER_BAR, color=color, ls=style, lw=width, label=label)
        rows.append({
            "case": label,
            "coolant_flow_L_min": f"{u[0]:.3f}",
            "vent_opening": f"{u[1]:.4f}",
            "t_first_T_violation_min": first_crossing(t, temp, LIMITS.temp_max),
            "t_first_P_violation_min": first_crossing(t, pres, LIMITS.pressure_max),
            "T_max_reached_K": f"{temp.max():.2f}",
            "P_max_reached_bar": f"{pres.max() / PA_PER_BAR:.3f}",
        })

    # Limits go in the legends: inline text always ended up on top of a curve.
    ax_t.axhline(LIMITS.temp_max, color="black", ls=":", lw=1.2,
                 label=f"T_max = {LIMITS.temp_max:.0f} K (hard limit)")
    ax_t.set(xlabel="time [min]", ylabel="reactor temperature [K]", ylim=(330, 480),
             title="Temperature, inputs frozen")
    p_limit = ax_p.axhline(LIMITS.pressure_max / PA_PER_BAR, color="black", ls=":", lw=1.2)
    ax_p.set(xlabel="time [min]", ylabel="headspace pressure [bar]", ylim=(1.5, 6.0),
             title="Pressure, inputs frozen")
    for ax in (ax_t, ax_p):
        ax.grid(alpha=0.3)
    ax_t.legend(fontsize=8, loc="upper right")
    ax_p.legend([p_limit], [f"P_max = {LIMITS.pressure_max / PA_PER_BAR:.0f} bar (hard limit)"],
                fontsize=8, loc="center right")
    fig.suptitle("Open loop from two operating points (dt = 0.1 min, nominal plant)", fontsize=11)

    (ROOT / "figures").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "j0_open_loop.png", dpi=150)
    with open(ROOT / "results" / "j0_open_loop.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
