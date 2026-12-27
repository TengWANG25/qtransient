# Exciters, governors and stabilizers

`add_synchronous_generator` takes five exciters, four governors with their turbines and a power system stabilizer, and the core of the machine can saturate. They have the names and equations of models in PSS/E, so `load_psse_dyr` can take their data from a [DYR file](psse.md#read-dynamic-data). This page is for generators whose data you give yourself. The interface is experimental and can still change. Version 1.0.0rc8 on PyPI has only `SEXS` and `TGOV1`, so install the development version for the others:

```sh
python -m pip install git+https://github.com/TengWANG25/qtransient
```

## Damp a swing with a stabilizer

A fast exciter with a high gain holds the voltage well, but behind a weak connection it can make the rotor swing. A stabilizer listens to the speed and adds a signal to the set-point of the voltage. Here one of two lines between a generator and the grid trips.

```python
import qtransient as qt

def simulate(stabilizer):
    """A generator feeds a strong grid through two lines, one of which trips."""
    net, ohm = qt.Circuit("weak connection"), 24e3 ** 2 / 555e6
    for phase, angle in zip("abc", (0, -120, 120)):
        source = qt.sine(24e3 * (2 / 3) ** 0.5, 60, angle)
        net.add_voltage_source(f"V{phase}", f"grid {phase}", "0", source)
        net.add_inductor(f"line 1 {phase}", f"grid {phase}", phase, 0.65 * ohm / 377)
        net.add_switch(f"breaker {phase}", phase, f"line 2 {phase}")
        net.add_inductor(f"line 2 {phase}", f"grid {phase}", f"line 2 {phase}", 1.5 * ohm / 377)
    net.add_synchronous_generator("G1", ["a", "b", "c"], rated_va=555e6, rated_v=24e3, frequency_hz=60, poles=2,
                                  xd_pu=1.81, xd1_pu=0.3, xd2_pu=0.23, xq_pu=1.76, xq1_pu=0.65, xq2_pu=0.25,
                                  xl_pu=0.15, ra_pu=0.003, td10_s=8, td20_s=0.03, tq10_s=1, tq20_s=0.07,
                                  s10=0.1, s12=0.4, inertia_s=3.5, p_w=480e6,
                                  exciter=qt.EXST1(ka=200, tb_s=0, tc_s=0, tr_s=0.02), stabilizer=stabilizer)

    def relay(now):
        if now.t >= 0.1:
            for phase in "abc":
                now.trip(f"breaker {phase}")

    return qt.simulate(net, dt=250e-6, t_end=2.6, start="steady", control=relay)

damper = qt.IEEEST("speed", a1=0, a2=0, t1_s=0.15, t2_s=0.03, t3_s=0, t4_s=0, ks=20)
for name, stabilizer in {"without": None, "with": damper}.items():
    run = simulate(stabilizer)
    angle = run.signals["G1.delta"]
    first, last = (angle[(run.t >= start) & (run.t < start + 1)] for start in (0.1, 1.6))
    print(f"{name} a stabilizer the rotor swings by {first.max() - first.min():.1f} degrees in the first second "
          f"and by {last.max() - last.min():.1f} in the last one")
```

```text
without a stabilizer the rotor swings by 28.9 degrees in the first second and by 56.0 in the last one
with a stabilizer the rotor swings by 12.5 degrees in the first second and by 0.5 in the last one
```

The machine is the turbine generator of the [generator guide](synchronous_generator.md#find-the-data-of-a-generator). Its saturation, the controls and the lines are our choice. This [example](../examples/two_area_stabilizer.py) does the same in a grid with four generators, whose data come from PSS/E files.

## Choose a control

| Argument | Class | Models in PSS/E | What it is |
| --- | --- | --- | --- |
| `exciter` | `qt.SEXS` | SEXS, SCRX | [Simplified exciter](synchronous_generator.md#exciter-and-governor). `bus_fed=True` multiplies its output by the voltage of the terminals |
| | `qt.EXST1` | EXST1 | Static exciter: a controlled rectifier at the terminals |
| | `qt.ESDC1A` | ESDC1A, IEEET1, IEEEX1 | DC generator |
| | `qt.ESDC2A` | ESDC2A, EXDC2 | DC generator whose regulator takes its power from the terminals |
| | `qt.ESAC1A` | ESAC1A | Alternator with a diode rectifier |
| `governor` | `qt.TGOV1` | TGOV1 | [Simplified steam turbine](synchronous_generator.md#exciter-and-governor) |
| | `qt.IEEEG1` | IEEEG1 | Steam turbine with up to four stages |
| | `qt.GAST` | GAST | Gas turbine with a limit of its temperature |
| | `qt.HYGOV` | HYGOV | Hydro turbine with its penstock |
| `stabilizer` | `qt.IEEEST` | IEEEST | Stabilizer with one input. It needs an exciter |

The names of the arguments follow the symbols in the equations below: `ka` is $K_a$, `ta_s` is $T_a$ in seconds, and `vrmax_pu` is $V_{R\max}$ in per unit. `help(qt.EXST1)` describes them too. The default values are the typical values of the CIM standard for the classes that the text names. A time constant of zero in a lead-lag block $(1 + s T_c)/(1 + s T_b)$ takes this part away.

Powers are in per unit of `rated_va`. A field voltage or a field current of 1 per unit gives rated voltage without a load, if the core does not saturate.

## Saturation

Two numbers describe how much more field current the iron needs: `s10` at a flux linkage of 1 per unit and `s12` at 1.2. Without a load, rated voltage then takes a field current of 1 + `s10`. Both are zero by default, which means no saturation. `saturation` names the model:

| `saturation` | Saturation factor | Acts on |
| --- | --- | --- |
| `"GENROU"`, the default with `xq1_pu` | Quadratic | Both axes, by the flux linkage $\psi''$ behind the subtransient reactances |
| `"GENROE"` | Exponential | The same |
| `"GENSAL"`, the default without `xq1_pu` | Quadratic | The d axis, by the voltage $E_q'$ behind the transient reactance |
| `"GENSAE"` | Exponential | Both axes, by $\psi''$ |

The two factors are

$$
S(u) = \frac{B (u - A)^2}{u} \;\text{for}\; u > A, \text{ otherwise } 0,\qquad\text{and}\qquad
S(u) = S_{1.0}\, u^{\ln(S_{1.2} / S_{1.0}) / \ln 1.2} .
$$

$A$ and $B$ follow from `s10` and `s12`. The saturation adds $S(|\psi''|)\, \psi_d''$, or $S(E_q')\, E_q'$ in GENSAL, to the field current. In the q axis the first damper gets the share $(X_q - X_l) / (X_d - X_l)$ of $S(|\psi''|)\, \psi_q''$. The leakage reactances do not saturate. The [documentation of PowerSimulationsDynamics.jl](https://docs.juliahub.com/General/PowerSimulationsDynamics/stable/component_models/machines) has the same equations for GENROU and GENROE.

## Exciters

All of them act on the voltage error, to which the signal $V_s$ of a stabilizer is added:

$$
\varepsilon = V_\mathrm{ref} + V_s - \frac{V}{1 + s T_r} .
$$

Square brackets with two values stand for limits.

### EXST1

$$
V_A = \frac{K_a}{1 + s T_a} \cdot \frac{1 + s T_c}{1 + s T_b} \left[ \varepsilon - \frac{s K_f}{1 + s T_f} V_A \right]_{V_{I\min}}^{V_{I\max}},\qquad
E_{fd} = \Big[ V_A \Big]_{V V_{R\min} - K_c I_{fd}}^{V V_{R\max} - K_c I_{fd}} .
$$

```
qt.EXST1(ka=190, ta_s=0.02, tb_s=10, tc_s=1, vrmin_pu=-6.7, vrmax_pu=7.8, kc=0.05, kf=0, tf_s=1,
         vimin_pu=-999, vimax_pu=999, tr_s=0)
```

The default values are those of [ExcST1A](https://acs.pages.rwth-aachen.de/public/cim/cimpy/cimpy.cgmes_v2_4_15.ExcST1A.html).

### ESDC1A and ESDC2A

$$
V_R = \left[ \frac{K_a}{1 + s T_a} \cdot \frac{1 + s T_c}{1 + s T_b} \left( \varepsilon - \frac{s K_f}{1 + s T_f} E_{fd} \right) \right]_{V_{R\min}}^{V_{R\max}},\qquad
T_e \frac{dE_{fd}}{dt} = V_R - \big( K_e + S_e(E_{fd}) \big) E_{fd} .
$$

The saturation factor $S_e$ is quadratic, like that of GENROU. It is `se1` at the field voltage `e1_pu` and `se2` at `e2_pu`. The field voltage does not fall below `emin_pu`. In IEEET1, IEEEX1 and EXDC2 it can, so there `emin_pu=None`. With `ke=None` the regulator gives a tenth of `vrmax_pu` at the start, and $K_e$ follows from that. In ESDC2A both limits of $V_R$ are multiplied by the voltage of the terminals.

```
qt.ESDC1A(ka=46, ta_s=0.06, vrmin_pu=-0.9, vrmax_pu=1, ke=None, te_s=0.46, kf=0.1, tf_s=1, e1_pu=2.3, se1=0.1,
          e2_pu=3.1, se2=0.33, tb_s=0, tc_s=0, tr_s=0, emin_pu=0)
qt.ESDC2A(ka=300, ta_s=0.01, vrmin_pu=-4.9, vrmax_pu=4.95, ke=1, te_s=1.33, kf=0.1, tf_s=0.675, e1_pu=2.29,
          se1=0.117, e2_pu=3.05, se2=0.279, tb_s=0, tc_s=0, tr_s=0, emin_pu=0)
```

The default values are those of [ExcIEEEDC1A](https://acs.pages.rwth-aachen.de/public/cim/cimpy/cimpy.cgmes_v2_4_15.ExcIEEEDC1A.html) and [ExcIEEEDC2A](https://acs.pages.rwth-aachen.de/public/cim/cimpy/cimpy.cgmes_v2_4_15.ExcIEEEDC2A.html).

### ESAC1A

The regulator drives an alternator with the voltage $V_e$, whose load $F$ contains the field current:

$$
V_A = \left[ \frac{K_a}{1 + s T_a} \cdot \frac{1 + s T_c}{1 + s T_b} \left( \varepsilon - \frac{s K_f}{1 + s T_f} F \right) \right]_{V_{A\min}}^{V_{A\max}},\qquad
T_e \frac{dV_e}{dt} = \Big[ V_A \Big]_{V_{R\min}}^{V_{R\max}} - F,
$$

$$
F = \big( K_e + S_e(V_e) \big) V_e + K_d I_{fd},\qquad E_{fd} = V_e\, f\!\left( \frac{K_c I_{fd}}{V_e} \right),\qquad V_e \ge 0 .
$$

The function $f(i)$ is the share of the voltage that the rectifier keeps under load: $1 - 0.577 i$ up to $i = 0.433$, then $\sqrt{0.75 - i^2}$ up to $i = 0.75$, and then $1.732 (1 - i)$.

```
qt.ESAC1A(ka=400, ta_s=0.02, vamin_pu=-14.5, vamax_pu=14.5, te_s=0.8, kf=0.03, tf_s=1, kc=0.2, kd=0.38, ke=1,
          e1_pu=3.14, se1=0.03, e2_pu=4.18, se2=0.1, vrmin_pu=-5.43, vrmax_pu=6.03, tb_s=0, tc_s=0, tr_s=0)
```

The default values are those of [ExcIEEEAC1A](https://acs.pages.rwth-aachen.de/public/cim/cimpy/cimpy.cgmes_v2_4_15.ExcIEEEAC1A.html).

## Governors

$P_\mathrm{ref}$ is the power that the turbine gives at rated speed, and $\Delta\omega$ the deviation of the speed in per unit.

### GAST

The fuel valve $x_1$ follows the governor or the temperature limit, whichever asks for less. The turbine $x_2$ follows the valve, and the temperature of the exhaust $x_3$ the turbine:

$$
T_1 \frac{dx_1}{dt} = \min\!\left( P_\mathrm{ref} - \frac{\Delta\omega}{R},\; A_T + K_T (A_T - x_3) \right) - x_1,\quad V_{\min} \le x_1 \le V_{\max},
$$

$$
T_2 \frac{dx_2}{dt} = x_1 - x_2,\qquad T_3 \frac{dx_3}{dt} = x_2 - x_3,\qquad P_m = x_2 - D_t \Delta\omega .
$$

```
qt.GAST(r_pu=0.04, t1_s=0.5, t2_s=0.5, t3_s=3, at_pu=1, kt=3, vmax_pu=1, vmin_pu=0, dt_pu=0.18)
```

The default values are those of [GovGAST](https://acs.pages.rwth-aachen.de/public/cim/cimpy/cimpy.cgmes_v2_4_15.GovGAST.html).

### HYGOV

The governor has a permanent droop $R$ and a temporary one $r$. It moves the desired gate $c$ by at most $V_{ELM}$ per second and between $G_{\min}$ and $G_{\max}$. The gate $g$ follows, and the water in the penstock needs time to change its flow $q$:

$$
e = \frac{1}{1 + s T_f} \left( R \Big( \frac{P_\mathrm{ref}}{A_t} + q_{NL} - c \Big) - \Delta\omega \right),\qquad
\frac{dc}{dt} = \left[ \frac{1}{r} \Big( \frac{e}{T_r} + \frac{de}{dt} \Big) \right]_{-V_{ELM}}^{V_{ELM}},\qquad
T_g \frac{dg}{dt} = c - g,
$$

$$
h = \left( \frac{q}{g} \right)^2,\qquad T_w \frac{dq}{dt} = 1 - h,\qquad P_m = A_t\, h\, (q - q_{NL}) - D_t\, g\, \Delta\omega .
$$

```
qt.HYGOV(r_pu=0.04, r_temp_pu=0.3, tr_s=5, tf_s=0.05, tg_s=0.5, velm_pu=0.2, gmax_pu=1, gmin_pu=0, tw_s=1, at=1.2,
         dt_pu=0.5, qnl_pu=0.08)
```

The default values are those of [GovHydro1](https://acs.pages.rwth-aachen.de/public/cim/cimpy/cimpy.cgmes_v2_4_15.GovHydro1.html).

### IEEEG1

The valve $x$ opens by at most $U_o$ per second and closes by at most $U_c$. The steam passes four lags one after the other, and behind each of them a stage gives a share of the power:

$$
\frac{dx}{dt} = \left[ \frac{1}{T_3} \left( \frac{P_\mathrm{ref}}{K_1 + K_3 + K_5 + K_7} - K \frac{1 + s T_2}{1 + s T_1} \Delta\omega - x \right) \right]_{U_c}^{U_o},\qquad P_{\min} \le x \le P_{\max},
$$

$$
y_4 = \frac{x}{1 + s T_4},\quad y_5 = \frac{y_4}{1 + s T_5},\quad y_6 = \frac{y_5}{1 + s T_6},\quad y_7 = \frac{y_6}{1 + s T_7},\quad
P_m = K_1 y_4 + K_3 y_5 + K_5 y_6 + K_7 y_7 .
$$

A stage without a lag has the time constant 0. If the shares $K_1$ to $K_7$ add up to 1, the droop is $1 / K$.

```
qt.IEEEG1(k=25, t1_s=0, t2_s=0, t3_s=0.1, uo_pu=1, uc_pu=-10, pmax_pu=1, pmin_pu=0, t4_s=0.3, k1=0.2, t5_s=5, k3=0.3,
          t6_s=0.5, k5=0.5, t7_s=0, k7=0)
```

The default values are those of [GovSteamIEEE1](https://acs.pages.rwth-aachen.de/public/cim/cimpy/cimpy.cgmes_v2_4_15.GovSteamIEEE1.html).

## Stabilizer

`qt.IEEEST` filters its input $u$, shifts its phase and lets only changes pass:

$$
V_s = \left[ K_s \frac{s T_5}{1 + s T_6} \cdot \frac{1 + s T_3}{1 + s T_4} \cdot \frac{1 + s T_1}{1 + s T_2} \cdot \frac{1 + A_5 s + A_6 s^2}{(1 + A_1 s + A_2 s^2)(1 + A_3 s + A_4 s^2)}\, u \right]_{L_{S\min}}^{L_{S\max}} .
$$

`signal` is the input: the `"speed"` deviation of the rotor, the electrical `"power"`, the `"accelerating power"` of the shaft or the `"voltage"` of the terminals. $V_s$ is zero while this voltage is above `vcu_pu` or below `vcl_pu`. Zeros turn that off.

```
qt.IEEEST("speed", a1=0.061, a2=0.0017, a3=0, a4=0, a5=0, a6=0, t1_s=0.3, t2_s=0.03, t3_s=0.3, t4_s=0.03, t5_s=10,
          t6_s=10, ks=5, lsmax_pu=0.05, lsmin_pu=-0.05, vcu_pu=0, vcl_pu=0)
```

The default values are those of [PssIEEE1A](https://acs.pages.rwth-aachen.de/public/cim/cimpy/cimpy.cgmes_v2_4_15.PssIEEE1A.html), except that `t6_s` equals `t5_s`, because it belongs to the washout here. `run.signals["G1.vs"]` is the signal $V_s$.

## Limits and the start

A state that reaches a limit rests there and leaves it as soon as its input lets it (non-windup limits). The limits of EXST1 and the stabilizer hold for their outputs only.

At the start all states rest. If the load needs more than a limit allows, the run ends with a message that gives the value. With data from a DYR file the limit [moves there](psse.md#limits-that-exclude-the-load) and a warning tells it.

## Checks

The [validation script](../examples/validate_generator_controls.py) solves five generators with their controls as differential equations, together with the transients of the stator and the line. It writes the machine in the usual form of GENROU and GENSAL, by the voltages behind its reactances, and shares no code with the package. SciPy solves it with a tolerance of 1e-10, without a fixed time step, and stops wherever a state reaches or leaves a limit. The voltage of the grid falls to 35 % for 150 ms, or to 50 % and then rises to 120 %. The runs reach the limits of every regulator, valve and gate, the temperature limit of GAST and the limits of the stabilizer.

These are the largest errors at a 50 µs step, and the range that each quantity covers:

| Generator and controls | Current | Speed | Field voltage | Power of the turbine |
| --- | --- | --- | --- | --- |
| GENROU, EXST1, IEEEG1, IEEEST | 2.0 A of 152 kA | 0.0035 of 77 rpm | 0.00045 of 2.66 per unit | 1.1 kW of 29 MW |
| GENROE, ESAC1A, TGOV1, IEEEST | 1.9 A of 151 kA | 0.0025 of 73 rpm | 0.00021 of 4.67 per unit | 3.1 kW of 47 MW |
| GENSAL, ESDC2A, HYGOV | 0.23 A of 21 kA | 0.0011 of 36 rpm | 0.00004 of 1.88 per unit | 0.15 kW of 4.1 MW |
| GENSAE, ESDC1A, GAST | 0.29 A of 26 kA | 0.0027 of 79 rpm | 0.00007 of 1.03 per unit | 0.59 kW of 18 MW |
| GENROU, SEXS fed by the bus, IEEEST | 1.9 A of 133 kA | 0.0015 of 50 rpm | 0.00027 of 2.94 per unit | constant |

With twice the step the errors are four times as large. The [recorded results](../benchmarks/generator_controls.csv) hold all steps and quantities. The [PSS/E guide](psse.md#dynamic-data-against-psse) compares runs with results of PSS/E itself.

To repeat the comparison, run

```sh
python -m pip install -e ".[test]"
python examples/validate_generator_controls.py --out benchmark-run
```

The [tests](../tests/test_generator_controls.py) also cover wrong data, starts from rest and every limit.

## Limits of the models

- **Other models.** PSS/E has many more, such as ESST1A, GGOV1 or PSS2A. Write them as a [control](synchronous_generator.md#change-the-set-points-or-write-your-own-control), which acts one step late.
- **Only the terminals count.** An exciter holds the voltage of its own terminals, not that of a bus behind a transformer. There are no limiters for too much or too little excitation.
- **Governors have no dead band,** and a turbine drives one generator.
