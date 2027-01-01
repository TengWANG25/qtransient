# Synchronous generators

`add_synchronous_generator` adds a three-phase synchronous machine with its turbine or engine, such as a standby generator or a turbine generator. It has a field winding and two or three damper windings. An exciter can control its voltage and a governor its power, and a stabilizer can damp its swings. For a grid with PSS/E files, the [data come from the files](psse.md#read-dynamic-data). Synchronous generators need version 1.0.0rc5 or later. The interface is experimental and can still change.

## Voltage dip after a load step

A standby generator of 2,500 kW runs without a load when motors start. Its [data sheet](https://powergenenterprises.com/mpattachment/file/download/id/5195) lists the starting kVA that pull the voltage down by 2.5, 5, 10, 20 and 40 %, for a power factor of 0.4. This script connects these loads.

```python
import qtransient as qt

def simulate(kva):
    """A load with a power factor of 0.4 is connected to the unloaded generator."""
    net, ohm = qt.Circuit("load step"), 480 ** 2 / (1e3 * kva)
    net.add_synchronous_generator("G1", ["a", "b", "c"], rated_va=3.125e6, rated_v=480, frequency_hz=60, poles=4,
                                  xd_pu=2.8673, xd1_pu=0.1804, xd2_pu=0.1194, xq_pu=1.2709, xq2_pu=0.1139,
                                  xl_pu=0.07, ra_pu=0.0075, td10_s=5.393, td20_s=0.0079, tq20_s=0.067, inertia_s=1,
                                  exciter=qt.SEXS(k=100, ta_tb=5, tb_s=0.05, te_s=0.258, emin_pu=0, emax_pu=7),
                                  governor=qt.TGOV1(r_pu=0.04, t1_s=0.1, t2_s=0, t3_s=0, vmax_pu=0.88))
    for phase in "abc":
        net.add_switch(f"S{phase}", phase, f"m{phase}", closed=False)
        net.add_resistor(f"R{phase}", f"m{phase}", f"n{phase}", 0.4 * ohm)
        net.add_inductor(f"L{phase}", f"n{phase}", "0", 0.9165 * ohm / 377)
    return qt.simulate(net, dt=100e-6, t_end=0.3, events=[qt.SwitchEvent(0.05, f"S{phase}", True) for phase in "abc"])

for kva in (463, 950, 2006, 4513, 12034):
    run = simulate(kva)
    volts = run.signals["G1.v"][run.t > 0.07]  # after the first cycle
    print(f"{kva} kVA: the voltage dips by {100 * (1 - volts.min() / 480):.1f} %")
```

```text
463 kVA: the voltage dips by 2.6 %
950 kVA: the voltage dips by 5.0 %
2006 kVA: the voltage dips by 9.9 %
4513 kVA: the voltage dips by 19.4 %
12034 kVA: the voltage dips by 40.4 %
```

The dips agree with the data sheet to within 0.6 percentage points. It does not give the leakage reactance, the inertia of the engine, the governor, or the gain and limits of the exciter. They are our choice. The leakage reactance hardly matters here: values from 0.05 to 0.1 change the dips by at most 0.1 percentage points.

The [standby generator example](../examples/standby_generator.py) connects a load of 1,200 kW to the same generator and then starts the 500 hp motor of a chiller.

![Voltage and frequency of the bus, power and field of the generator](../examples/standby_generator.png)

The load pulls the voltage from 480 V to 462 V and the frequency to 58.68 Hz. The motor pulls them to 438 V and 58.42 Hz. The field voltage reaches its ceiling for a moment, and after 1.07 s the motor has 95 % of its final speed. The governor has a droop of 4 %, so the frequency stays below 60 Hz under load. Voltages are RMS values over one cycle.

## Critical clearing time

With `p_w` a generator starts with a load. Here a turbine generator of 555 MVA delivers 500 MW through a transformer and a line to a stiff grid. A fault behind the transformer short-circuits all three phases. The option [`at_current_zero`](control.md#plan-a-breaker-operation) needs version 1.0.0rc16 or later.

```python
import qtransient as qt

def simulate(clear_s):
    """The fault lasts for clear_s seconds, and until the next zeros of its currents."""
    net, ohm = qt.Circuit("fault"), 24e3 ** 2 / 555e6
    for phase, angle in zip("abc", (0, -120, 120)):
        source = qt.sine(24e3 * (2 / 3) ** 0.5, 60, angle)
        net.add_voltage_source(f"V{phase}", f"grid {phase}", "0", source, r_series=0.01 * ohm)
        net.add_inductor(f"line {phase}", f"grid {phase}", f"high {phase}", 0.15 * ohm / 377)
        net.add_inductor(f"T1 {phase}", f"high {phase}", phase, 0.15 * ohm / 377)
        net.add_switch(f"fault {phase}", f"high {phase}", "0", on_ohm=0.001 * ohm, closed=False)
    net.add_synchronous_generator("G1", ["a", "b", "c"], rated_va=555e6, rated_v=24e3, frequency_hz=60, poles=2,
                                  xd_pu=1.81, xd1_pu=0.3, xd2_pu=0.23, xq_pu=1.76, xq1_pu=0.65, xq2_pu=0.25,
                                  xl_pu=0.15, ra_pu=0.003, td10_s=8, td20_s=0.03, tq10_s=1, tq20_s=0.07,
                                  inertia_s=3.5, exciter=qt.SEXS(k=200), governor=qt.TGOV1(), p_w=500e6)

    events = [qt.SwitchEvent(0.6, f"fault {phase}", True) for phase in "abc"]
    events += [qt.SwitchEvent(0.6 + clear_s, f"fault {phase}", False, at_current_zero=True) for phase in "abc"]
    return qt.simulate(net, dt=200e-6, t_end=1.6, events=events)

for clear_s in (0.15, 0.2):
    run = simulate(clear_s)
    angle, before = run.signals["G1.delta"], run.t < 0.6
    print(f"{1e3 * clear_s:.0f} ms: the angle of the rotor grows from {angle[before][-1]:.0f} to {angle.max():.0f} degrees")
```

```text
150 ms: the angle of the rotor grows from 69 to 126 degrees
200 ms: the angle of the rotor grows from 69 to 869 degrees
```

After 150 ms the rotor swings back. After 200 ms it has gained so much speed that it keeps turning against the grid: the generator has lost synchronism. The longest fault from which it still returns is its critical clearing time. A few more runs find it.

## Change the set-points or write your own control

A [control](control.md) changes the load reference with `now.set("G1.p_w", watts)` and the voltage with `now.set("G1.v_pu", value)`. To trip the generator, connect it through three switches and open them with `now.trip`, or at a known time with [events](control.md#plan-a-breaker-operation).

Without a governor `p_w` is the power of the turbine itself, and without an exciter `now.set("G1.efd_pu", value)` sets the field voltage. So a function can replace either of them. This digital governor has integral control, so the frequency returns to 60 Hz after a load of 1,200 kW is connected.

```python
import qtransient as qt

net = qt.Circuit("isochronous generator")
net.add_synchronous_generator("G1", ["a", "b", "c"], rated_va=3.125e6, rated_v=480, frequency_hz=60, poles=4,
                              xd_pu=2.8673, xd1_pu=0.1804, xd2_pu=0.1194, xq_pu=1.2709, xq2_pu=0.1139,
                              xl_pu=0.07, ra_pu=0.0075, td10_s=5.393, td20_s=0.0079, tq20_s=0.067, inertia_s=1,
                              exciter=qt.SEXS(k=100, ta_tb=5, tb_s=0.05, te_s=0.258, emin_pu=0, emax_pu=7))
for phase in "abc":
    net.add_switch(f"S{phase}", phase, f"m{phase}", closed=False)
    net.add_resistor(f"R{phase}", f"m{phase}", "0", 480 ** 2 / 1.2e6)

regulator = qt.control.PI(kp=20, ki=60, low=0, high=0.88)

@qt.control.every(5e-3)
def isochronous(now):
    slower = 1 - now.signal("G1.rpm") / 1800
    now.set("G1.p_w", 3.125e6 * regulator(slower, 5e-3))

run = qt.simulate(net, dt=200e-6, t_end=1.5, control=isochronous,
                  events=[qt.SwitchEvent(0.1, f"S{phase}", True) for phase in "abc"])
hertz = run.signals["G1.rpm"] / 30
print(f"at least {hertz.min():.2f} Hz, at the end {hertz[-1]:.2f} Hz")
```

```text
at least 59.13 Hz, at the end 60.00 Hz
```

## The arguments

| Argument | Meaning |
| --- | --- |
| `nodes` | Nodes of the phases a, b and c |
| `rated_va` | Base power of the per-unit values |
| `rated_v` | Voltage between phases (RMS) |
| `frequency_hz`, `poles` | Rated frequency and number of poles |
| `xd_pu`, `xd1_pu`, `xd2_pu` | Synchronous, transient and subtransient reactance of the d axis: $X_d$, $X_d'$, $X_d''$ |
| `xq_pu`, `xq1_pu`, `xq2_pu` | The same for the q axis: $X_q$, $X_q'$, $X_q''$. Leave out `xq1_pu` for one damper winding in this axis, as with salient poles |
| `xl_pu`, `ra_pu` | Leakage reactance and resistance of the stator. `ra_pu` is 0 by default |
| `td10_s`, `td20_s` | Open-circuit time constants of the d axis: $T_{d0}'$, $T_{d0}''$ |
| `tq10_s`, `tq20_s` | The same for the q axis: $T_{q0}'$, $T_{q0}''$. `tq10_s` belongs to `xq1_pu` |
| `inertia_s` | Inertia constant $H$ of generator and turbine: the kinetic energy at rated speed over `rated_va` |
| `damping_pu` | Torque that resists a deviation of the speed, per per unit of it. Default 0 |
| `s10`, `s12`, `saturation` | [Saturation](generator_controls.md#saturation) of the core: how much more field current it takes at 1 and 1.2 per unit, and the model. By default the core does not saturate |
| `exciter` | `qt.SEXS(...)` or [another one](generator_controls.md#choose-a-control). By default the field voltage stays constant |
| `governor` | `qt.TGOV1(...)` or [another one](generator_controls.md#choose-a-control). By default the power of the turbine stays constant |
| `stabilizer` | `qt.IEEEST(...)`, a [power system stabilizer](generator_controls.md#stabilizer). It needs an exciter. By default there is none |
| `p_w` | Active power at the start in W. Later it is the load reference of the governor or the power of the turbine. A number or a function of time |
| `v_pu` | Voltage of the terminals at the start. Later it is the set-point of the exciter. A number or a function of time. Default 1 |
| `angle_deg` | Phase angle of the voltage at the start, like that of `qt.sine`. With `p_w` it adjusts itself, and a [start in steady state](steady_start.md#how-it-works) takes it as a first guess. Default 0 |
| `hold_s` | Time for which the generator is a voltage source at the [start](#start-with-a-load). By default 0.5 s, or 0 if `p_w` is missing or starts at zero |
| `neutral`, `x0_pu` | Node of the star point, such as `"0"` if it is grounded, and the zero-sequence reactance, by default `xl_pu`. Without `neutral` the star point is not connected |

## Exciter and governor

The simplest models are `qt.SEXS` and `qt.TGOV1`. The [guide to the controls](generator_controls.md) has more detailed ones, the stabilizer and the saturation of the core, which need version 1.0.0rc9 or later.

`qt.SEXS` is the simplified excitation system SEXS. The voltage error passes a lead-lag block and then the exciter, whose output is the field voltage:

$$
E_{fd} = \frac{K}{1 + s T_e} \cdot \frac{1 + s T_a}{1 + s T_b} \left( V_\mathrm{ref} - \frac{V}{1 + s T_r} \right),\qquad
E_\mathrm{min} \le E_{fd} \le E_\mathrm{max} .
$$

| Argument | Meaning | Default |
| --- | --- | --- |
| `k` | Gain $K$ | 100 |
| `ta_tb`, `tb_s` | Ratio $T_a / T_b$, and $T_b$. With `tb_s=0` there is no lead-lag block | 0.1, 10 s |
| `te_s` | Time constant $T_e$ of the exciter | 0.05 s |
| `emin_pu`, `emax_pu` | Limits of the field voltage. 1 per unit gives rated voltage without a load | −5, 5 |
| `tr_s` | Time constant $T_r$ of the voltage measurement | 0 |
| `bus_fed` | Whether the output is multiplied by the voltage of the terminals, as in the model SCRX | `False` |

`qt.TGOV1` is the simplified steam turbine with governor TGOV1. A deviation $\Delta\omega$ of the speed moves the valve, and the turbine follows:

$$
P_\mathrm{valve} = \frac{1}{1 + s T_1} \left( P_\mathrm{ref} - \frac{\Delta\omega}{R} \right),\qquad
P_m = \frac{1 + s T_2}{1 + s T_3} P_\mathrm{valve} - D_t \Delta\omega .
$$

| Argument | Meaning | Default |
| --- | --- | --- |
| `r_pu` | Droop $R$ | 0.05 |
| `t1_s` | Time constant $T_1$ of the valve | 0.5 s |
| `vmin_pu`, `vmax_pu` | Limits of the valve, in per unit of `rated_va` | 0, 1 |
| `t2_s`, `t3_s` | Time constants $T_2$ and $T_3$ of the turbine. With zeros it follows the valve at once | 3 s, 10 s |
| `dt_pu` | Damping $D_t$ of the turbine | 0 |

The defaults are the typical values that the CIM standard names for [SEXS](https://acs.pages.rwth-aachen.de/public/cim/cimpy/cimpy.cgmes_v2_4_15.ExcSEXS.html) and [TGOV1](https://acs.pages.rwth-aachen.de/public/cim/cimpy/cimpy.cgmes_v2_4_15.GovSteam0.html). The IEEE report [PES-TR1](https://site.ieee.org/fw-pes/files/2013/01/PES_TR1.pdf) describes TGOV1 and more detailed governors. For an engine that follows its fuel at once set `t2_s` and `t3_s` to 0, as in the first example. The states that reach a limit stop there and leave it as soon as their input lets them (non-windup limits).

At the start the references settle so that the generator has the voltage `v_pu` and the power `p_w`. Neither control has an integral part. So with a gain of 100 the voltage falls by 1 % for each per unit that the field voltage rises, and with a droop of 5 % the frequency falls by 1 % for a power that is higher by 0.2 per unit.

## Find the data of a generator

- **Reactances in ohms.** Divide them by `rated_v ** 2 / rated_va`.
- **Short-circuit time constants.** They become [open-circuit time constants](https://www.ocw.mit.edu/courses/6-685-electric-machines-fall-2013/ee954276168ad9682113ab26969c7743_MIT6_685F13_ps09ans.pdf) with the ratio of the reactances: $T_{d0}' = T_d' X_d / X_d'$, $T_{d0}'' = T_d'' X_d' / X_d''$ and with one damper winding $T_{q0}'' = T_q'' X_q / X_q''$.
- **Resistance.** The [time constant of the armature](https://www.ocw.mit.edu/courses/6-685-electric-machines-fall-2013/ee954276168ad9682113ab26969c7743_MIT6_685F13_ps09ans.pdf) $T_a$ gives $r_a = X_2 / (\omega_0 T_a)$ with the negative-sequence reactance $X_2 = (X_d'' + X_q'') / 2$.
- **From the moment of inertia** $J$ in kg m²: $H = J \omega_m^2 / (2 S)$ with the rated power $S$ and the speed $\omega_m = 4 \pi f / \text{poles}$. Add the turbine or the engine.

These are the data of the two generators above. The first column is from the [data sheet](https://powergenenterprises.com/mpattachment/file/download/id/5195) of a Cat 3516 generator set. The second one is from example 4.1 in P. Kundur, *Power System Stability and Control*, which the [PowerGrids library](https://build.openmodelica.org/Documentation/PowerGrids.Electrical.Test.SynchronousMachine4Windings.html) also uses as a test. Values with a star are our choice.

| | Standby generator, 2,500 kW | Turbine generator, 555 MVA |
| --- | --- | --- |
| `rated_va` | 3.125 MVA | 555 MVA |
| `rated_v` | 480 V | 24 kV |
| `poles` | 4 | 2 |
| `xd_pu`, `xd1_pu`, `xd2_pu` | 2.8673, 0.1804, 0.1194 | 1.81, 0.30, 0.23 |
| `xq_pu`, `xq1_pu`, `xq2_pu` | 1.2709, none, 0.1139 | 1.76, 0.65, 0.25 |
| `xl_pu` | 0.07* | 0.15 |
| `ra_pu` | 0.0075, from $T_a$ = 41.4 ms and $X_2$ = 0.1166 | 0.003 |
| `td10_s`, `td20_s` | 5.393 s, 7.9 ms | 8.0 s, 30 ms |
| `tq10_s`, `tq20_s` | none, 67 ms, from $T_q''$ = 6.0 ms | 1.0 s, 70 ms |
| `inertia_s` | 1.0 s*. The rotor of the generator alone has 0.38 s | 3.5 s* |

## Read the results

| Name | Meaning |
| --- | --- |
| `run.i("G1.a")` | Current out of phase a. The same holds for `b` and `c` |
| `run.signals["G1.rpm"]` | Speed of the rotor |
| `run.signals["G1.delta"]` | Angle of the rotor in degrees: that of its q axis against `qt.sine` with rated frequency and angle zero |
| `run.signals["G1.v"]` | Voltage between phases in V (RMS), at every instant |
| `run.signals["G1.p"]`, `run.signals["G1.q"]` | Active and reactive power that the generator delivers, in W and var |
| `run.signals["G1.efd"]`, `run.signals["G1.ifd"]` | Field voltage and field current. 1 per unit gives rated voltage without a load, if the core does not saturate |
| `run.signals["G1.vs"]` | Signal of the stabilizer in per unit, if there is one |
| `run.signals["G1.torque"]` | Torque of the machine in N m |
| `run.signals["G1.pm"]` | Power of the turbine or engine in W |

The voltage and both powers follow from the values of the three phases at one instant. Unbalanced loads and offsets of the currents make them oscillate.

## Start with a load

In a run that [starts in steady state](steady_start.md) the generator delivers `p_w` at the voltage `v_pu` from the first sample on. Without `p_w` it delivers what the others leave. It does not need `hold_s`. The rest of this section is about runs from rest, where a generator has no current at the start.

**Without `p_w`** the machine turns with its full flux from the start and has no load. Connect the rest of the circuit with switches, or let it take the inrush.

**With `p_w`** the generator is a voltage source behind its subtransient reactance until `hold_s`. The voltage of its terminals settles at `v_pu`, and its angle moves until it delivers `p_w`. Then it continues as the machine that is in steady state with the mean voltage and current of the last cycle. Its exciter and governor are at rest there as well, and the currents go on without a jump. Let faults and other changes begin after that. PSCAD [starts its machines](https://www.pscad.com/webhelp/Master_Library_Models/Machines/Synchronous_Machine/Start-up_and_Initialization.htm) as voltage sources too.

**In an island** the loads determine the power. If they take more than `p_w`, the frequency settles lower, as the droop of the governor demands. Several generators share the loads in this way, also with [grid-forming inverters](grid_forming.md).

If the load needs more field voltage or turbine power than the limits of the exciter and the governor allow, the run ends at `hold_s` with a message that gives the value.

## Choose the time step

The [validation script](../examples/validate_generator.py) solves the generator, its controls and the network as differential equations, without a fixed time step. These are the largest errors of the simulation in three runs:

- **Short circuit.** Phases b and c of an unloaded generator for a diesel engine, 2.5 MVA and 480 V, are connected through a small impedance.
- **Load.** The same generator with its exciter and governor picks up a load, and later a second one.
- **Sag.** The 555 MVA generator delivers 80 % of its rated power through a reactance of 0.3 per unit. Then the voltage of the grid falls to 40 % for 150 ms, and the exciter reaches its ceiling.

| Time step | Current, short circuit | Torque, short circuit | Current, load | Torque, load | Current, sag | Torque, sag |
| --- | --- | --- | --- | --- | --- | --- |
| 50 µs | 2.5 A | 8.3 N m | 0.67 A | 0.20 N m | 1.1 A | 75 N m |
| 20 µs | 0.40 A | 1.3 N m | 0.099 A | 0.031 N m | 0.17 A | 12 N m |
| 10 µs | 0.10 A | 0.32 N m | 0.018 A | 0.0084 N m | 0.043 A | 3.1 N m |
| 5 µs | 0.026 A | 0.076 N m | 0.0038 A | 0.0030 N m | 0.011 A | 0.81 N m |
| Largest value | 37.7 kA | 115 kN m | 4.30 kA | 12.4 kN m | 39.8 kA | 2.53 MN m |

The method is second order, and a step of 50 to 100 µs is enough for most runs.

## The model

The equations are those of Park, in per unit and with the currents out of the machine. With the rated angular frequency $\omega_0$ and the speed $\omega$ in per unit

$$
\frac{1}{\omega_0} \frac{d\psi_d}{dt} = v_d + r_a i_d + \omega \psi_q ,\qquad
\frac{1}{\omega_0} \frac{d\psi_q}{dt} = v_q + r_a i_q - \omega \psi_d ,\qquad
\frac{1}{\omega_0} \frac{d\psi_k}{dt} = v_k - r_k i_k .
$$

The index k stands for the field winding (fd), the damper winding of the d axis (1d) and those of the q axis (1q, 2q). Only the field winding has a voltage, $v_{fd} = E_{fd} r_{fd} / (X_d - X_l)$. The windings of an axis share the flux linkage across the air gap,

$$
\psi_{ad} = (X_d - X_l)(i_{fd} + i_{1d} - i_d),\qquad
\psi_d = \psi_{ad} - X_l i_d,\qquad
\psi_k = \psi_{ad} + X_k i_k ,
$$

and in the same way in the q axis. The reactances and resistances of the rotor windings follow from the data by the [classical formulas](https://www.ocw.mit.edu/courses/6-685-electric-machines-fall-2013/ee954276168ad9682113ab26969c7743_MIT6_685F13_ps09ans.pdf):

$$
X_{fd} = \left( \frac{1}{X_d' - X_l} - \frac{1}{X_d - X_l} \right)^{-1},\quad
X_{1d} = \left( \frac{1}{X_d'' - X_l} - \frac{1}{X_d' - X_l} \right)^{-1},\quad
r_{fd} = \frac{X_d - X_l + X_{fd}}{\omega_0 T_{d0}'},\quad
r_{1d} = \frac{X_d' - X_l + X_{1d}}{\omega_0 T_{d0}''} .
$$

The shaft turns with the power $P_m$ of the turbine and the torque of the machine:

$$
2H \frac{d\omega}{dt} = \frac{P_m}{\omega} - (\psi_d i_q - \psi_q i_d) - D (\omega - 1),\qquad
\frac{d\delta}{dt} = \omega_0 (\omega - 1) .
$$

With `neutral`, the zero-sequence current flows through $r_a$ and $X_0$. [Saturation](generator_controls.md#saturation) adds a voltage to the equations of the field winding and of the first damper winding of the q axis.

**Together with the network.** The simulation solves these equations and those of the network at once in every step, like the equations of a [user-defined model](models.md#how-the-equations-are-solved). The exciter and the governor belong to them, so they act without a delay. The generator does not enter the nodal matrix. So circuits with generators run with every linear solver, also with a simulated [quantum solver](quantum_solvers.md).

**Path to ground.** A resistor of 10 million per unit connects each terminal to ground. It gives a generator behind an open breaker a defined potential.

## Checks

The reference in the [validation script](../examples/validate_generator.py) does not use the d and q axes for the stator. It describes the machine by the three phases of the stator and the windings of the rotor, whose mutual inductances change with the angle of the rotor. SciPy solves these differential equations together with those of the network, the exciter and the governor, with a tolerance of 1e-11. It shares no code with the model. The [recorded results](../benchmarks/generator.csv) hold every time step and quantity.

The other exciters and governors, the stabilizer and the saturation have [checks of their own](generator_controls.md#checks). The [tests](../tests/test_generator.py) compare four more runs with this reference, among them faults to a grounded neutral and controls at each of their limits. They also compare

- the reactances and resistances of the rotor windings with those that Kundur gives for the 555 MVA generator,
- the steady state after a start with `p_w` with the phasors of the circuit, for two machines,
- the current after a short circuit of all phases with the [classical formula](https://www.ocw.mit.edu/courses/6-685-electric-machines-fall-2013/ee954276168ad9682113ab26969c7743_MIT6_685F13_ps09ans.pdf),
- the voltage without a load after a step of the field voltage with the solution for two windings,
- the speed without a load with the energy of the turbine,
- the power of two generators on an island with their droops,
- each block of the exciter and the governor with its transfer function, and
- HHL with sparse LU.

To repeat the comparison, run

```sh
python -m pip install -e ".[test]"
python examples/validate_generator.py --out benchmark-run
```

## Against PSCAD

PSCAD/EMTDC 5.0.2 ran three cases with four time steps each. They use the synchronous machine of its master library, and an exciter and a governor drawn from its basic blocks. The exact solution shows how far each program is off.

- **Two phases.** The generator of 2.5 MVA delivers 70 % of its rated power to a grid, with a constant field voltage. The voltage of two phases falls to 40 % for 100 ms.
- **Island.** The grid disappears, and the same generator with its exciter and governor feeds a load alone.
- **Sag.** The 555 MVA generator with its exciter delivers 80 % of its rated power. The voltage of the grid falls to 40 % for 150 ms.

PSCAD's generators start as voltage sources, and their rotors are free from 0.15 s on. The errors count after that. These are the largest at a 20 µs step:

| Case | Quantity | PSCAD | qtransient | Largest value |
| --- | --- | --- | --- | --- |
| Two phases | Phase current | 20 A | 0.056 A | 12.9 kA |
| Two phases | Torque | 66 N m | 0.23 N m | 30.4 kN m |
| Two phases | Speed | 0.032 rpm | 0.00030 rpm | 1,829 rpm |
| Island | Phase current | 59 A | 0.17 A | 3.60 kA |
| Island | Speed | 0.17 rpm | 0.00033 rpm | 1,800 rpm |
| Island | Field voltage | 0.018 per unit | 0.000017 per unit | 3.08 per unit |
| Sag | Phase current | 33 A | 0.23 A | 41.2 kA |
| Sag | Torque | 2.0 kN m | 14 N m | 2.78 MN m |
| Sag | Field voltage | 0.012 per unit | 0.000017 per unit | 5.00 per unit |

PSCAD represents a machine by a [current source with a compensating resistance](https://www.pscad.com/webhelp/EMTDC/Rotating_Machines/machine_interface_to_emtdc.htm), which uses the voltage of the step before. So the errors shrink with the step. The current in the island is off by 260 A at 50 µs, 59 A at 20 µs, 24 A at 10 µs and 11 A at 5 µs. Both programs approach the same solution.

The [PSCAD output](../examples/pscad/results) is archived with [every error](../examples/pscad/pscad_generator_summary.csv), so the comparison runs without PSCAD:

```sh
python examples/pscad/compare_generator_with_pscad.py --out benchmark-run
```

The [script that drew the cases](../examples/pscad/run_generator_benchmark.py) runs on Windows with PSCAD 5 and its Python library `mhi.pscad`. It opens a PSCAD window of its own. Double-click `run_generator_benchmark.bat` to start it.

## Speed

| Run | Time per step |
| --- | ---: |
| One generator | 0.24 ms |
| 5 generators | 0.25 ms |
| 20 generators | 0.34 ms |
| 20 generators with ten kinds of controls | 0.90 ms |
| 100 generators | 1.0 ms |

These are medians of seven runs with 2,000 steps each, on one thread of a cloud machine with an Intel Xeon processor at 2.1 GHz, Python 3.13, NumPy 2.5 and SciPy 1.18. The generators have an exciter and a governor each, all of the same two kinds except in the fourth row. They pick up a common load through cables of their own.

All generators of a circuit are calculated together. Their data and states stand side by side in arrays, and so do exciters, governors and stabilizers of the same kind. So twenty machines take only 1.4 times as long as one. Every further kind of control takes a time of its own.

## Limits

- **Saturation.** Without `s10` and `s12` the core is linear, and the field current is too low when the voltage is high. With them the flux linkage across the air gap saturates, but the leakage reactances do not.
- **Controls.** Write one that is [not included](generator_controls.md#limits-of-the-models) as a [control](#change-the-set-points-or-write-your-own-control), which acts one step late.
- **Losses.** There are no core losses and no friction. The losses in the stator and the rotor count.
- **One mass.** The shaft does not twist. Generator and turbine turn together.
- **No protection.** The generator never trips by itself, not even at overspeed.
- **No voltage tolerance.** Circuits with a generator run without `accuracy`.
