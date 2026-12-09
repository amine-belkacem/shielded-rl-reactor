# The reactor model

A continuous stirred tank reactor with one exothermic reaction, A → B + ν C,
where C is a gas. Four states, two inputs, two hard limits. Units are litres,
minutes, kelvin, mol and pascals throughout.

## Balances

```
dc_A/dt = (q/V)(c_A,f − c_A) − k(T) c_A
dT/dt   = (q/V)(T_f − T) + (−ΔH)/(ρC_p) k(T) c_A − UA (T − T_j) / (V ρC_p)
dT_j/dt = (F_c/V_j)(T_c,in − T_j) + UA (T − T_j) / (V_j ρ_w C_p,w)
dn/dt   = ν k(T) c_A V − C_v u_v max(P − P_atm, 0) / 1e5
k(T)    = k_0 exp(−(E/R) / T)
P       = n R T / V_g
```

Inputs: coolant flow `F_c ∈ [0, 100] L/min` and vent opening `u_v ∈ [0, 1]`.
Disturbances: feed temperature `T_f` and feed concentration `c_A,f`.

## Where the numbers come from

| Parameter | Value | Source |
|---|---|---|
| q, V | 100 L/min, 100 L | Seborg et al., ex. 2.5 |
| ρC_p | 239 J/(L K) | Seborg et al., ex. 2.5 |
| ΔH | −5·10⁴ J/mol | Seborg et al., ex. 2.5 |
| E/R, k_0 | 8750 K, 7.2·10¹⁰ /min | Seborg et al., ex. 2.5 |
| UA | 5·10⁴ J/(min K) | Seborg et al., ex. 2.5 |
| c_A,f, T_f | 1 mol/L, 350 K | Seborg et al., ex. 2.5 |
| V_j, ρ_w C_p,w, T_c,in, F_c,max | 20 L, 4184 J/(L K), 280 K, 100 L/min | my choice (water jacket) |
| ν, V_g, C_v, P_atm | 0.1, 0.2 m³, 12 mol/(min bar), 1 bar | my choice (headspace) |
| T_max, P_max | 390 K, 3 bar | my choice (see below) |

The textbook values are taken as reproduced in J. Kantor's notes
(link in [THIRD_PARTY.md](../THIRD_PARTY.md)). At their coolant
temperature of 300 K, I recover the three steady states of the
example. The middle one, at 50 % conversion and 350.0 K, is open-loop
unstable.

## Why I added a jacket and a headspace

The textbook model uses the coolant temperature directly as the input. That
is convenient, but it hides two things a safety study needs:

- **Cooling has a limit and a delay.** With a real jacket, the controller
  sets a flow. The heat it removes depends on the jacket temperature, which
  lags. Losing the pump is a realistic fault (`F_c = 0`).
- **Pressure is coupled to temperature.** The gas comes from the reaction, so
  a temperature excursion makes more gas. It also raises the pressure directly
  through the ideal gas law. The two limits are not independent.

I chose the values for these two parts so that the operating range needs
neither input at a bound (see the table below). They also keep the gas
dynamics slow enough for a 0.1 min control period: with the vent closed at
85 % conversion, the pressure rises by about 0.13 bar per step.

## Operating range (from `steady_state`, P = 2 bar)

| Conversion | T [K] | T_j [K] | F_c [L/min] | u_v |
|---|---|---|---|---|
| 0.50 | 350.0 | 300.0 | 29.9 | 0.42 |
| 0.70 | 362.3 | 298.1 | 42.2 | 0.58 |
| 0.85 | 376.1 | 303.6 | 36.8 | 0.71 |
| 0.90 | 383.7 | 309.8 | 29.6 | 0.75 |

## Why these limits

`T_max = 390 K` sits 14 K above the 85 % point. Halving the coolant flow from
there crosses it in 0.7 min.

`P_max = 3 bar` is exactly where a half-closed vent ends up at the nominal
2 bar point. Closing the vent fully crosses it in 0.8 min. The figure
`figures/j0_open_loop.png` and `results/j0_open_loop.csv` show these cases.

If the limits were far from the operating range, a shield would never
intervene and the study would show nothing. `tests/test_model.py` contains
three tests that fail if a later parameter change makes the problem trivial.

## Simplifications I know about

- The vent flow is linear in ΔP. A real valve is closer to a square root. I
  kept it linear because the gas balance can then be checked by hand. The
  shield only needs the same model the plant uses.
- The gas is at the reactor temperature, and the liquid volume is constant.
- The model has no sensor noise or measurement delay. They are a candidate for
  the robustness part (J6).
- The integrator is RK4 with substeps that shrink when the reaction gets
  fast. During a full runaway, `k(T)` goes from about 1/min to about 10⁴/min.
  My first fixed-step version returned `inf` there. It is checked against
  SciPy's Radau to a relative error below 10⁻⁶.
