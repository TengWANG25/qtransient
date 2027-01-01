# Composite loads

`add_composite_load` adds all that a substation feeds: three-phase motors, air conditioners, electronic and static loads behind a transformer and a feeder. It is the composite load model of the [WECC specification](https://www.wecc.org/sites/default/files/documents/meeting/2024/WECC%20Comp%20Load%20Model%20Specification_final.pdf), which PSLF calls CMPLDW and PSS/E calls CMLDBLU2, with waveforms instead of phasors. Composite loads need version 1.0.0rc12 or later. The interface is experimental and can still change.

## A load after a fault

A fault at a 115 kV bus lasts for five cycles, and each phase of it ends at a zero of its current. The option [`at_current_zero`](control.md#plan-a-breaker-operation) needs version 1.0.0rc16 or later. The three runs differ only in the share of air conditioners. Everything else has the data that NERC recommends as a first choice. Each run prints the voltage and the reactive power one second after the fault, compared with those before it.

```python
import qtransient as qt

def simulate(model):
    """A load of 50 MW at 115 kV. For five cycles its bus has a fault to ground."""
    net, events = qt.Circuit("substation"), []
    for k, phase in enumerate("abc"):
        net.add_voltage_source(f"V{phase}", f"grid.{phase}", "0", qt.sine(100e3, 60, -120 * k), r_series=1.0)
        net.add_inductor(f"L{phase}", f"grid.{phase}", phase, 80e-3)
        net.add_switch(f"fault {phase}", phase, "0", on_ohm=5, closed=False)
        events += [qt.SwitchEvent(0.1, f"fault {phase}", True),
                   qt.SwitchEvent(0.1 + 5 / 60, f"fault {phase}", False, at_current_zero=True)]
    net.add_composite_load("LOAD", ["a", "b", "c"], p_w=50e6, q_var=10e6, rated_v=115e3, frequency_hz=60,
                           model=model)
    return qt.simulate(net, dt=100e-6, t_end=1.2, start="steady", events=events)

for share in (0, 0.15, 0.35):
    run = simulate(qt.CMLD(fmd=share))
    volts, var = run.signals["LOAD.v"], run.signals["LOAD.q"]
    print(f"{100 * share:.0f} % air conditioners: {100 * volts[-1] / volts[0]:.0f} % of the voltage "
          f"and {100 * var[-1] / var[0]:.0f} % of the reactive power")
```

```text
0 % air conditioners: 100 % of the voltage and 102 % of the reactive power
15 % air conditioners: 83 % of the voltage and 191 % of the reactive power
35 % air conditioners: 67 % of the voltage and 219 % of the reactive power
```

During the fault the air conditioners stall. A stalled one takes seven times its rated current at rated voltage and keeps the voltage low until its thermal protection trips. This is a [fault-induced delayed voltage recovery](https://selinc.com/api/download/114667). In events that [NERC's reference on load models](https://www.nerc.com/globalassets/our-work/technical-reference-documents/dynamic-load-modeling-technical-reference.pdf) shows, the recovery took up to 15 s and more. A load that is only an impedance does not show any of this.

## Loads of a grid

`powerflow.to_circuit` makes [circuits from power flow cases](case_to_circuit.md). With `loads=qt.CMLD()` every load that takes active power becomes a composite load. A dictionary does this for some buses. The run still begins at the operating point of the power flow.

```python
from pypower.api import case39

import qtransient as qt
from qtransient import powerflow as pf

case = pf.from_ppc(case39(), "IEEE 39-bus")
loads = {16: qt.CMLD(), 24: qt.CMLD(fmd=0.4, tstall_s=0.05)}
net = pf.to_circuit(case, frequency_hz=60, loads=loads)
run = qt.simulate(net, dt=50e-6, t_end=0.02, start="steady")
for bus in loads:
    total, cooling = (run.signals[f"load {bus}.{name}"][0] / 1e6 for name in ("p", "D.p"))
    print(f"bus {bus}: {total:.0f} MW behind the feeder, of which air conditioners take {cooling:.0f} MW")
```

```text
bus 16: 316 MW behind the feeder, of which air conditioners take 47 MW
bus 24: 294 MW behind the feeder, of which air conditioners take 118 MW
```

In this [example](../examples/composite_loads_ieee39.py) the IEEE 39-bus system has the same fault twice, once with loads as impedances and once with composite loads that have the default data. All three phases of the line from bus 16 to bus 17 touch ground, and the breakers open 80 ms later.

![Voltage at bus 16, share of the air conditioners that stall and power of the loads](../examples/composite_loads_ieee39.png)

| | Impedances | Composite loads |
| --- | --- | --- |
| Voltage at bus 16, 0.1 s after the trip | 0.98 per unit | 0.71 per unit |
| Voltage at 1 s | 1.07 per unit | 0.76 per unit |
| Below 0.9 per unit for the last time | 0.21 s | 4.3 s |
| Mean frequency at 12 s | 60.0 Hz | 61.1 Hz |

Of all air conditioners 64 % stall. From about 3.5 s on their thermal protection disconnects them. In the end the grid has lost 860 MW of its load, and the frequency is too high.

**A load that is mostly reactive** stays an impedance, and a warning names it. In this case the buses 9 and 12 have such loads, for example 6.5 MW with −66.6 Mvar. No feeder could carry that. If you name the bus in a dictionary, `to_circuit` tries it nevertheless.

**From PSS/E.** `powerflow.load_psse_dyr` reads the [records of composite loads](psse.md#composite-loads) from a DYR file, also those for all loads of an area, a zone or an owner.

## What the model consists of

| Part | Default | Meaning |
| --- | ---: | --- |
| Transformer | 8 % reactance | Its tap follows from the voltage at the start and then stays |
| Feeder | 4 % resistance, 4 % reactance | Capacitors at its end make up for the reactive power that the loads take beyond that of the bus |
| Motors A | 25 % of the power | Three-phase motors with little inertia and a constant torque, such as compressors of large air conditioners and refrigeration |
| Motors B | 15 % | Three-phase motors with much inertia whose torque grows with the square of the speed, such as fans |
| Motors C | 5 % | Three-phase motors with little inertia whose torque grows with the square of the speed, such as pumps |
| Motors D | 15 % | Single-phase motors of small air conditioners, a third of them on each phase |
| Electronic load | 10 % | Constant power that switches off at a low voltage, some of it for good |
| Static load | The rest, 30 % | Power that depends on voltage and frequency |

The examples for the motors are those of [NERC's reference](https://www.nerc.com/globalassets/our-work/technical-reference-documents/dynamic-load-modeling-technical-reference.pdf) (pages 37 to 39). The default data are its example for a hot summer day (appendix A). Two values are not from there. For the stall voltage NERC gives a range from 0.45 to 0.6 per unit, and the default is 0.5. The time constant with which loads see the frequency is 50 ms, as in an example of the [MISO modeling manual](https://cdn.misoenergy.org/20230809%20PSC%20Item%2003c%20MISO%20Planning%20Modeling%20Manual%20v4.3_CLEAN629772.pdf) (section 7.2).

For a real study take the data that your utility or region uses. The mix of a load changes with the season and the time of day.

## The arguments

| Argument | Meaning |
| --- | --- |
| `nodes` | Phases a, b and c of the bus |
| `p_w`, `q_var` | Active and reactive power that the whole load takes from the bus at the start |
| `rated_v`, `frequency_hz` | Voltage of the bus between phases (RMS) and frequency |
| `model` | Data of the load, a `qt.CMLD` |
| `v_pu` | Voltage of the bus at which the load takes these powers. Default 1 |
| `group` | Vector group of the transformer. Default `Dyn1`, so the bus sees a delta |
| `feeder_v` | Voltage of the feeder between phases. It has no effect on the powers. Default 12.47 kV, or half of `rated_v` if that is less |
| `hold_s` | In a run that begins from zero, the time in which all motors keep their speed and nothing trips. Default 0.2 s |

### Data of the load

`qt.CMLD(fmd=0.4, tstall_s=0.05)` changes some of the default values. The names are those of the specification in small letters, with the unit at the end. `print` shows only what differs from the defaults.

| Argument of `CMLD` | Meaning |
| --- | --- |
| `mva` | Base power in MVA. A negative value is the load factor instead: −0.8 makes the base 1.25 times the power of the load. Default −1 |
| `bss_pu` | Capacitor at the substation |
| `rfdr_pu`, `xfdr_pu`, `xxf_pu` | Feeder and transformer. A zero leaves them out |
| `tfixhs`, `tfixls` | Fixed taps on the side of the bus and of the feeder |
| `ltc`, `tmin`, `tmax`, `step` | Tap changer at the start. `ltc=0` switches it off |
| `vmin_pu`, `vmax_pu`, `rcmp_pu`, `xcmp_pu` | It aims at the middle of this range, at a point along the feeder |
| `fma`, `fmb`, `fmc`, `fmd`, `fel` | Shares of the motors A to D and of the electronic load. The rest is static load. If they add up to more than 1, all shrink together |
| `pfel`, `vd1_pu`, `vd2_pu`, `frcel` | Electronic load: power factor, voltages at which the first and the last device switches off, and the share of them that comes back |
| `pfs`, `p1e`, `p1c`, `p2e`, `p2c`, `pfrq`, `q1e`, `q1c`, `q2e`, `q2c`, `qfrq` | [Static load](#electronic-and-static-load) |
| `motor_a`, `motor_b`, `motor_c` | Data of the three-phase motors, each a `qt.CMLDMotor` |
| `lfmd`, `comppf` | Motors D: load factor and power factor |
| `vstall_pu`, `tstall_s`, `rstall_pu`, `xstall_pu` | They stall below this voltage after this time, and then have this impedance. A negative time stands for the [inverse-time curve](#air-conditioners) |
| `frst`, `vrst_pu`, `trst_s` | This share restarts after this time above this voltage |
| `fuvr`, `vtr1_pu`, `ttr1_s`, `vtr2_pu`, `ttr2_s` | Share with an undervoltage relay, and its two levels |
| `vc1off_pu`, `vc2off_pu`, `vc1on_pu`, `vc2on_pu` | Voltages between which the contactors open and close |
| `tth_s`, `th1t`, `th2t` | Thermal protection: time constant, and temperatures at which the first and the last motor trips |
| `tv_s`, `tf_s` | Time constants with which contactors and relays see the voltage, and with which loads see the frequency |
| `lfadj`, `kp1`, `np1`, `kq1`, `nq1`, `kp2`, `np2`, `kq2`, `nq2`, `vbrk_pu`, `cmpkpf`, `cmpkqf` | [Characteristic of the running motors D](#air-conditioners) |

| Argument of `CMLDMotor` | Meaning |
| --- | --- |
| `lf` | Load factor: power at the start over the rating of the motors |
| `rs_pu`, `ls_pu`, `lp_pu`, `lpp_pu` | Resistance of the stator, and synchronous, transient and subtransient reactance |
| `tpo_s`, `tppo_s` | Transient and subtransient time constant with an open stator. With `tppo_s=0` the motor has a single cage |
| `h_s`, `etrq` | Inertia constant, and the power of the speed with which the torque of the load grows |
| `vtr1_pu`, `ttr1_s`, `ftr1`, `vrc1_pu`, `trc1_s` | The share `ftr1` trips after the time `ttr1_s` below the voltage `vtr1_pu`. It comes back after `trc1_s` above `vrc1_pu` |
| `vtr2_pu`, `ttr2_s`, `ftr2`, `vrc2_pu`, `trc2_s` | The same for a second share |
| `ll_pu` | Leakage reactance of the stator. By default 0.8 times `lpp_pu`, or 0.6 times `lp_pu` with a single cage, as in PSS/E |

## Read the results

| Name | Meaning |
| --- | --- |
| `run.i("LOAD.a")` | Current from the bus into the load, also for b and c |
| `run.v("LOAD.low.a")`, `run.v("LOAD.end.a")` | Voltages behind the transformer and at the end of the feeder |
| `run.signals["LOAD.v"]` | Voltage at the loads between phases in V (RMS, positive sequence) |
| `run.signals["LOAD.p"]`, `run.signals["LOAD.q"]` | Power of all loads at the end of the feeder in W and var, without the capacitors there |
| `run.signals["LOAD.A.p"]`, `run.signals["LOAD.A.q"]` | Power of the motors A, also for `B`, `C` and `D`, for the electronic load `E` and the static load `S` |
| `run.signals["LOAD.A.speed"]` | Speed of the motors A in per unit, also for `B` and `C` |
| `run.signals["LOAD.A.on"]` | Share of the motors A that is connected, also for `B`, `C`, `D` and `E` |
| `run.signals["LOAD.D.stalled"]` | Share of the motors D that has stalled and is still connected |

A [control](control.md) reads the same names, for example `now.signal("LOAD.D.stalled")`. In a large grid `keep=["load *.D.*"]` [keeps only the signals](case_to_circuit.md#large-networks) of the air conditioners.

## Start and disturbances

With `start="steady"` the load takes its power from the first sample on. All motors turn with the speed that belongs to the voltage.

In a run from zero the voltages have to build up first. Until `hold_s` all motors keep the speed for rated conditions, and no relay counts the low voltage. Let faults begin a little later.

Faults can have any number of phases. Every phase has its own air conditioners, electronic and static load. So in a fault of phase a only those of the phases that see a low voltage stall. A breaker can disconnect the whole load and connect it again.

## Choose the time step

The [validation script](../examples/validate_composite_load.py) solves the equations of the load and its grid without a fixed time step. A load of 50 MW at 115 kV has a voltage sag of 80 ms. These are the largest errors in two of the four cases:

- **All phases.** The voltage of the grid falls to 30 %. The motors A to C trip and come back, 90 % of the motors D stall, some restart, and their thermal protection begins to trip.
- **One phase.** The voltage of phase a falls to 10 %.

| Time step | Current, all phases | Voltage, all phases | Current, one phase | Voltage, one phase |
| --- | --- | --- | --- | --- |
| 100 µs | 1.8 A | 79 V | 1.0 A | 36 V |
| 50 µs | 0.46 A | 20 V | 0.26 A | 9.0 V |
| 20 µs | 0.074 A | 3.2 V | 0.041 A | 1.4 V |
| 10 µs | 0.018 A | 0.81 V | 0.010 A | 0.36 V |
| Largest value | 558 A | 11.3 kV | 708 A | 9.73 kV |

The method is second order. 100 µs are enough for most runs.

## The model

All values are in per unit of the load, voltages and currents of their peak values.

### Transformer, feeder and compensation

At the start the tap is the step whose voltage behind the transformer is closest to the middle of `vmin_pu` and `vmax_pu`. If the voltage at the end of the feeder would be below 0.95 per unit, the feeder becomes shorter until it is 0.95. The powers of all loads at this voltage are known then, and capacitors at the end of the feeder, or reactors, make the reactive power at the bus right. When a part of the loads trips, the same share of the compensation goes with it.

### Size and frequency of a voltage

The specification defines most powers by the size $V$ of the voltage. In a run with waveforms every phase has a narrow filter, which gives the fundamental of the voltage $v$ as a complex number $z$:

$$
\frac{1}{\omega} \frac{dz}{dt} = \sqrt 2 \left( v - \mathrm{Re}\ z \right) + j z ,\qquad V = |z| .
$$

It follows a change with a time constant of 3.75 ms at 60 Hz. Its frequency $\omega$ is that of the positive sequence, which the model measures with the time constant `tf_s`. So the size is right at other frequencies too. A load with the power $P + jQ$ in this phase takes the current

$$
i = \mathrm{Re} \left( \frac{P - jQ}{V^2}\ z \right) + g \left( v - \mathrm{Re}\ z \right) .
$$

The second part acts on everything but the fundamental. There the static load is the conductance $g$ that it has at rated voltage.

### Three-phase motors

The motors A to C have the equations of the [induction motor](induction_motor.md#the-model) with two cages, so their stators have transients. The model turns the data into the windings of a circuit. With the leakage reactance $L_l$ and $L_m = L_s - L_l$ the two cages have

$$
\frac{1}{X_1} = \frac{1}{L_p - L_l} - \frac{1}{L_m} ,\qquad
R_1 = \frac{X_1 + L_m}{\omega_0 T_{po}} ,
$$

$$
\frac{1}{X_2} = \frac{1}{L_{pp} - L_l} - \frac{1}{L_p - L_l} ,\qquad
R_2 = \frac{X_2 + L_p - L_l}{\omega_0 T_{ppo}} .
$$

These windings give the same relation of flux and current as the block diagram of PSS/E in the specification (its figure 2), at all frequencies. The torque of the load is $T = T_0 \omega^{E_{trq}}$. Two undervoltage relays per motor see the positive sequence.

### Air conditioners

**Running,** a group of motors D takes the active and reactive power of a characteristic. With the voltage $V_b$ of `vbrk_pu`, above it

$$
P = L_f + K_{p1} (V - V_b)^{N_{p1}} ,\qquad Q = Q_0 + K_{q1} (V - V_b)^{N_{q1}} ,
$$

and below it

$$
P = L_f + K_{p2} (V_b - V)^{N_{p2}} ,\qquad Q = Q_0 + K_{q2} (V_b - V)^{N_{q2}} .
$$

$Q_0$ gives the power factor `comppf` at rated voltage. Both change with the frequency by the factors 1 + `cmpkpf` Δf and 1 + `cmpkqf` Δf.

**Stalled,** it is a resistance and a reactance in series, `rstall_pu` and `xstall_pu`, whose current has a transient of its own. Motors stall when the voltage of their phase was below `vstall_pu` for `tstall_s`. Below the voltage at which both curves for $P$ meet, a running motor takes the current of a stalled one too. With a negative `tstall_s` the time depends on the depth of the sag: 2, 3, 12 and 15 cycles at 0.45, 0.49, 0.55 and 0.565 per unit.

**Restart.** The share `frst` runs again when the voltage was above `vrst_pu` for `trst_s`. It does not stall a second time, as in the [test report](https://www.wecc.org/Reliability/WECC%20Air%20Conditioner%20Motor%20Model%20Test%20Report--%20Final.pdf) of the model.

**Contactors** open in a straight line from `vc1off_pu` to `vc2off_pu` and close from `vc2on_pu` to `vc1on_pu`. In between they stay as they are. When they close, stalled motors are still stalled.

**Thermal protection.** The square of the current times `rstall_pu` heats a motor with the time constant `tth_s`. The motors trip in a straight line between the temperatures `th1t` and `th2t` and do not come back.

**Undervoltage relays** disconnect the share `fuvr` for good.

### Electronic and static load

The electronic load takes a constant power. Below `vd1_pu` it switches off in a straight line until `vd2_pu`. When the voltage rises again, the share `frcel` of what was lost comes back.

The static load takes

$$
P = P_0 \left( P_{1c} V^{P_{1e}} + P_{2c} V^{P_{2e}} + 1 - P_{1c} - P_{2c} \right) \left( 1 + P_{frq} \Delta f \right)
$$

and the same for $Q$ with its own values.

### In a run

**Relays** look at the voltages every 0.2 ms, or at every step if that is longer. The connected shares follow them with a time constant of 2 ms, because many loads never switch at one instant.

**Low voltages.** Below 0.5 per unit the static load goes on as an impedance, and below 0.1 per unit so does an electronic load whose `vd2_pu` is lower.

**Together with the network.** Powers and shares are known one step ahead, and the simulation solves the equations of the motors and of the filters with those of the network at once. The load does not enter the nodal matrix. So circuits with composite loads run with every linear solver, also with a simulated [quantum solver](quantum_solvers.md).

**Path to ground.** A resistor of 1 million per unit connects each phase of the bus to ground, so that the potential of the load is defined behind an open breaker.

## Checks

### Against differential equations

The reference in the [validation script](../examples/validate_composite_load.py) has the equations of the specification as one system with those of the grid. Its motors are the block diagram for PSS/E together with the transients of the stator. SciPy solves it with a tolerance of 1e-10 from one look of the relays to the next. It shares no code with the model. The script has four cases, and the [recorded results](../benchmarks/composite_load.csv) hold every time step, also for speeds and connected shares. At 10 µs no share differs by more than 1.3e-4.

### Against a phasor model

Programs such as PSS/E calculate this load with phasors. The script has such a model too, with steps of 1 ms and without transients of the stators and the lines. A load with 35 % air conditioners has a fault of five cycles, and only after 15.6 s the voltage at the loads is above 0.95 per unit again. After the first second the voltage of both models differs by at most 0.0037 per unit. The motors C come back at 8.40 s, and in the phasor model at 8.38 s. In the end 0.5 % of the air conditioners are still connected in both.

### Against published results

The [test report of WECC](https://www.wecc.org/Reliability/WECC%20Air%20Conditioner%20Motor%20Model%20Test%20Report--%20Final.pdf) has results of the air conditioner model in PSLF. 100 MW of air conditioners take 435 MW and 400 Mvar at rated voltage after they have stalled. Here they take 437 MW and 402 Mvar. The contactors open and close at the voltages of the report.

The [tests](../tests/test_composite_load.py) also compare

- the operational inductance of the motors with that of the block diagram,
- the powers at the bus with those given, for eight sets of data and vector groups,
- tap and feeder at the start with a calculation by hand,
- relays, electronic load and thermal protection with their closed forms,
- powers at 0.9 and 1.05 per unit and at 57 Hz with the characteristics,
- three different loads in one circuit with each of them alone, and
- HHL with sparse LU.

We have not compared the model with PSS/E, PSLF or PSCAD yet. To repeat the comparisons, run

```sh
python -m pip install -e ".[test]"
python examples/validate_composite_load.py --out benchmark-run
```

## Speed

| Run | Time per step |
| --- | ---: |
| One load | 0.17 ms |
| 5 loads | 0.21 ms |
| 20 loads | 0.32 ms |
| 100 loads | 1.0 ms |
| IEEE 39-bus system with 19 composite loads and ten generators | 0.53 ms |
| IEEE 118-bus system with 99 composite loads and 54 generators | 1.8 ms |

These are medians of seven runs with 2,000 steps, for the two grids of five runs with 1,000 steps, on one thread of a cloud machine with an Intel Xeon processor at 2.3 GHz, Python 3.13, NumPy 2.5 and SciPy 1.18. All composite loads of a circuit are calculated together. While relays work, a step takes up to twice as long.

## Limits

- **The tap does not move in a run.** NERC gives a delay of 30 s for the control and 5 s for each step, so this matters only in runs that are longer.
- **No distributed generation.** The specification has a variant with rooftop solar plants (CMPLDWG, CMLDxxDGU2), which is missing here.
- **Motors A to C are three-phase motors.** The specification also allows single-phase ones there.
- **The capacitor at the end of the feeder** belongs to the loads as a whole. The specification can divide the compensation between both ends with a value that PSS/E always sets to zero.
- **Unbalanced operation at the start.** With unbalanced voltages the first cycles are not quite steady.
- **Data of the motors D** come from tests of whole air conditioners. For the physics of such a motor, for example the influence of the instant of a fault, use [`add_single_phase_motor`](single_phase_motor.md).
- **Large computational loads.** The electronic load comes back with the voltage. A data center on batteries does not, so add a [data center](data_center.md) at the same bus.
- **No load shedding by relays.** Use a [control](control.md) that opens a switch in front of the load.
- **No voltage tolerance.** Circuits with a composite load run without `accuracy`.
