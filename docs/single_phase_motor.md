# Single-phase motors

`add_single_phase_motor` adds a single-phase induction motor with a run capacitor, such as that of a residential air conditioner. One element can stand for many equal motors. Single-phase motors need version 1.0.0rc6 or later. The interface is experimental and can still change.

## Stalling after a fault

The voltage of the grid falls to 70 % or to 50 % for five cycles. If you give no data beyond the rating, the motor is a typical one.

```python
import numpy as np
import qtransient as qt

def simulate(depth):
    """The voltage of the grid falls to this share of its rated value for five cycles."""
    net = qt.Circuit("air conditioner")
    times, levels = (0, 0.02, 0.2, 0.2001, 0.2834, 0.2835), (0, 1, 1, depth, depth, 1)
    wave = qt.sine(240 * 2 ** 0.5, 60)
    net.add_voltage_source("V", "grid", "0", lambda t: np.interp(t, times, levels) * wave(t), r_series=0.05)
    net.add_inductor("L", "grid", "house", 0.1e-3)
    net.add_single_phase_motor("AC", ["house", "0"], rated_va=3500, rated_v=240, frequency_hz=60,
                               load_pu=1.0448, running=True)
    return qt.simulate(net, dt=100e-6, t_end=1)

for depth in (0.7, 0.5):
    run = simulate(depth)
    amps = np.sqrt(np.mean(run.i("AC")[run.t > 1 - 1 / 60] ** 2))
    print(f"sag to {100 * depth:.0f} %: {run.signals['AC.rpm'][-1]:.0f} rpm and {amps:.0f} A at the end")
```

```text
sag to 70 %: 3491 rpm and 16 A at the end
sag to 50 %: 1 rpm and 103 A at the end
```

After the deeper sag the motor stands still, and it draws more than six times its normal current. Programs that simulate phasors decide this by a rule. In the [composite load model](https://nerc.com/comm/PC/LoadModelingTaskForceDL/Dynamic%20Load%20Modeling%20Tech%20Ref%202016-11-14%20-%20FINAL.PDF) such motors stall when their voltage stays below a limit of 45 to 60 % for two cycles. Here it follows from the equations of the motor. For the loads of a whole substation the package has that [composite load model](composite_load.md) too.

## A neighborhood after a fault

In the [example](../examples/delayed_voltage_recovery.py) 1,260 air conditioners run behind a 115 kV substation, a third of them on each phase. A fault lowers the voltage of the grid to 70 % or to 60 % for five cycles.

![Voltage of the homes, speed and reactive power of the motors after both sags](../examples/delayed_voltage_recovery.png)

- **After the sag to 70 %** the voltage of the homes is above 90 % again 0.03 s after the fault.
- **After the sag to 60 %** all motors stand still. Each draws 75 A instead of 16 A, and the voltage stays at 72 %. From 5.7 s on the thermal protection disconnects them little by little. The voltage passes 90 % only 11.8 s after the fault.

This is a [fault-induced delayed voltage recovery](https://selinc.com/api/download/114667). In a real event that [NERC's reference on load models](https://nerc.com/comm/PC/LoadModelingTaskForceDL/Dynamic%20Load%20Modeling%20Tech%20Ref%202016-11-14%20-%20FINAL.PDF) shows, the recovery took up to 15 s and more.

The thermal protection is a [control](control.md) in the script, with the defaults of the same reference. The temperature of a motor follows its heat with a time constant of 15 s. The first motors trip at 0.7 per unit and the last ones at 1.9 per unit. The script leaves out the contactors. The reference says that these open at 45 to 55 % of the rated voltage within one to three cycles and close again at about 65 %.

## The load of a compressor

A piston compressor needs a torque that changes during every turn of the shaft. `qt.compressor_load` describes it: one part grows with the square of the speed, and the other one is a triangle over the angle of the shaft. With such a load the instant of a sag can decide whether the motor stalls. This motor has the data of a [published study](https://doi.org/10.1109/TPWRS.2013.2275256), which its [report](https://eta-publications.lbl.gov/sites/default/files/rtds-testing-final-report-2012.pdf) lists in ohm and microfarad. Its load has 14 N m on average, of which 8 N m pulsate.

```python
import numpy as np
import qtransient as qt

ohm, torque = 230 ** 2 / 5000, 5000 / (2 * np.pi * 60)  # 1 per unit of impedance and of torque
motor = dict(rated_va=5000, rated_v=230, frequency_hz=60, main_r_pu=0.3 / ohm, main_x_pu=0.5 / ohm,
             auxiliary_r_pu=0.3 / ohm, auxiliary_x_pu=0.5 / ohm, turns=1.4, magnetizing_x_pu=30 / ohm,
             rotor_r_pu=0.3 / ohm, rotor_x_pu=0.2 / ohm, capacitor_x_pu=1 / (2 * np.pi * 60 * 40e-6) / ohm,
             inertia_s=0.0389, load_pu=qt.compressor_load(14 / torque, pulsating=8 / 14), running=True)

for name, start in (("zero", 0.3), ("peak", 0.3 + 1 / 240)):
    net, wave = qt.Circuit("instant of a sag"), qt.sine(230 * 2 ** 0.5, 60)
    source = lambda t: (0.6 if start <= t < start + 3 / 60 else min(t / 0.02, 1)) * wave(t)
    net.add_voltage_source("V", "grid", "0", source, r_series=0.05)
    net.add_inductor("L", "grid", "house", 0.1e-3)
    net.add_single_phase_motor("AC", ["house", "0"], **motor)
    run = qt.simulate(net, dt=50e-6, t_end=0.7)
    print(f"sag from a {name} of the voltage: {run.signals['AC.rpm'][-1]:.0f} rpm at the end")
```

```text
sag from a zero of the voltage: -1 rpm at the end
sag from a peak of the voltage: 3535 rpm at the end
```

The authors [report](https://www.pscad.com/knowledge-base/download/pulse_aug2014.pdf) from their PSCAD runs that such a sag stalls the motor if it begins at 0°, and that the instant matters more than the depth. They do not say how long the sag lasts. Three cycles are our choice.

## Load torque on a hot day

The largest torque of the typical motor is 2.90 per unit at rated voltage, and it falls with the square of the voltage. So the motor can carry a constant load of 1.0448 per unit down to 60 % of the rated voltage. With 1.23 and 1.42 per unit this limit is 65 % and 70 %. [Tests by Southern California Edison](https://eta-publications.lbl.gov/sites/default/files/7-bravo-sce.pdf) found stall voltages of 60 %, 65 % and 70 % at 80 °F, 100 °F and 115 °F outdoors. A sag of only a few cycles has to be deeper, because the shaft needs time to slow down.

At standstill the typical motor has an impedance of 0.090 + j0.105 per unit. The composite load model uses 0.1 + j0.1 by [NERC's reference](https://nerc.com/comm/PC/LoadModelingTaskForceDL/Dynamic%20Load%20Modeling%20Tech%20Ref%202016-11-14%20-%20FINAL.PDF) and 0.124 + j0.114 in a [test report of WECC](https://www.wecc.org/Reliability/WECC%20Air%20Conditioner%20Motor%20Model%20Test%20Report--%20Final.pdf).

## Many motors

`units` connects many equal motors in parallel, and the run takes no longer. A function of time or a control changes their number, for example `now.set("AC.units", 80)`. The number follows with a time constant of 2 ms.

All units of an element do the same at every instant. For a mix of loads or data add several elements.

Use `units` for motors that are disconnected for good. For one that comes back, put a switch in front of it. `now.trip` opens the switch at the next zero of the current, and the motor slows down. `now.switch` connects it again.

## The arguments

| Argument | Meaning |
| --- | --- |
| `nodes` | The two terminals, for example two phases, or one phase and the neutral |
| `rated_va` | Base power of the per-unit values, for one motor |
| `rated_v` | Voltage between the terminals (RMS) |
| `frequency_hz`, `poles` | Rated frequency and number of poles. Default 2 poles |
| `main_r_pu`, `main_x_pu` | Resistance and leakage reactance of the main winding |
| `auxiliary_r_pu`, `auxiliary_x_pu` | Resistance and leakage reactance of the auxiliary winding itself, not referred to the main winding |
| `turns` | Turns of the auxiliary winding over those of the main winding |
| `magnetizing_x_pu` | Magnetizing reactance, seen from the main winding |
| `rotor_r_pu`, `rotor_x_pu` | Resistance and leakage reactance of the rotor, referred to the main winding |
| `capacitor_x_pu` | Reactance of the run capacitor, which is in series with the auxiliary winding |
| `inertia_s` | Inertia constant $H$ of motor and load: the kinetic energy at synchronous speed over `rated_va` |
| `load_pu` | Torque of the load. A positive number resists the rotation. Or give `qt.compressor_load(average_pu, pulsating, pulses)` or a function `f(t, speed, angle)` of the time in seconds, the speed in per unit and the angle of the shaft in radians. Default 0 |
| `units` | Number of motors in parallel, as a number or a function of time. Default 1 |
| `running` | `True` if the motor turns from the start, or its speed in per unit. By default it stands still |
| `hold_s` | Time for which a running motor keeps its speed, while the voltages build up. Default 0.1 s |

1 per unit of torque is `rated_va` over the synchronous speed of the shaft in rad/s, and 1 per unit of speed is the synchronous speed.

## Find the data of a motor

- **From ohms.** Divide by `rated_v ** 2 / rated_va`.
- **From the capacitance** $C$ of the run capacitor: its reactance is $1 / (2 \pi f C)$ in ohms.
- **From the moment of inertia** $J$ in kg m²: $H = J \omega_m^2 / (2 S)$ with the rated power $S$ and the synchronous speed $\omega_m = 4 \pi f / \text{poles}$.
- **From PSCAD.** Its [single-phase induction machine](https://www.pscad.com/webhelp-v502-ol/Master_Library_Models/Machines/Single-Phase_Induction_Machine.htm) has the same parameters in per unit, only with $2H$ in place of $H$.

These data can serve as examples. The typical air conditioner is the default of [GridLAB-D](https://gridlab-d.readthedocs.io/en/docs/docs/3.0%20-%20Modeling%20Reference/Modules/Powerflow/Theory/Tech_DeltaSPIM/), whose model follows [Lesieutre, Kosterev and Undrill](https://doi.org/10.1109/PES.2008.4596554). GridLAB-D gives transient reactances, from which we computed the leakage. The compressor motor is the one [above](#the-load-of-a-compressor). Its base of 5 kVA is our choice.

| | Typical air conditioner (default) | Compressor motor |
| --- | --- | --- |
| `rated_va` | 3.5 kVA | 5 kVA |
| `rated_v` | 240 V | 230 V |
| `main_r_pu` | 0.0365 | 0.0284 |
| `main_x_pu` | 0.0544 | 0.0473 |
| `auxiliary_r_pu` | 0.0729 | 0.0284 |
| `auxiliary_x_pu` | 0.0761 | 0.0473 |
| `turns` | 1.22 | 1.4 |
| `magnetizing_x_pu` | 2.28 | 2.84 |
| `rotor_r_pu` | 0.0486 | 0.0284 |
| `rotor_x_pu` | 0.05 | 0.0189 |
| `capacitor_x_pu` | 2.779 | 6.27 |
| `inertia_s` | 0.04 | 0.0389 |
| Load | 1.0448 pu | 14 N m, or 1.06 pu |
| Starting current | 7.2 pu | 11.4 pu |
| Starting torque | 0.21 pu | 0.10 pu |
| Largest torque | 2.9 pu | 4.1 pu |

The last three rows follow from the steady state at rated voltage.

## Read the results

| Name | Meaning |
| --- | --- |
| `run.i("AC")` | Current of all units into the first node |
| `run.signals["AC.v"]` | Voltage between the terminals in V (RMS) |
| `run.signals["AC.p"]`, `run.signals["AC.q"]` | Active and reactive power that all units draw, in W and var |
| `run.signals["AC.rpm"]` | Speed of the shaft |
| `run.signals["AC.torque"]`, `run.signals["AC.load"]` | Torque of one motor and of its load in N m |
| `run.signals["AC.main"]`, `run.signals["AC.auxiliary"]` | Currents of the two windings of one motor |
| `run.signals["AC.capacitor"]` | Voltage of the run capacitor |

Voltage and powers are those of the fundamental over the last cycle.

## Start with a running motor

In a run that [starts in steady state](steady_start.md) a motor with `running=True` carries its load from the first sample on. Its currents are then within 0.5 % of their final values. It does not need `hold_s`.

In a run from rest a motor has no flux at the start. So the flux of a running motor has to build up first. Until `hold_s` its speed stays constant. With `running=True` it is the speed at which the motor carries the mean torque of its load at rated voltage. After that the motor is close to its steady state. Let faults begin a little later, for example after 0.2 s.

## Choose the time step

The [validation script](../examples/validate_single_phase_motor.py) solves the motor and its grid as differential equations, without a fixed time step. These are the largest errors of the simulation in three of its four runs:

- **Start.** The typical motor starts with a small load, which grows with the square of the speed.
- **Sag.** The voltage of the compressor motor falls to 60 % for three cycles, from a peak on. It keeps running.
- **Hundred motors.** A hundred typical motors on a weak grid stall during a sag to 40 %. Then 80 of them are disconnected.

| Time step | Current, start | Speed, start | Current, sag | Torque, sag | Current, hundred | Voltage, hundred |
| --- | --- | --- | --- | --- | --- | --- |
| 50 µs | 0.032 A | 0.47 rpm | 0.23 A | 0.20 N m | 1.9 A | 0.055 V |
| 20 µs | 0.0052 A | 0.076 rpm | 0.036 A | 0.032 N m | 0.30 A | 0.0089 V |
| 10 µs | 0.0013 A | 0.019 rpm | 0.0090 A | 0.0079 N m | 0.075 A | 0.0023 V |
| 5 µs | 0.00034 A | 0.0051 rpm | 0.0023 A | 0.0020 N m | 0.019 A | 0.00061 V |
| Largest value | 122 A | 3,744 rpm | 220 A | 87.5 N m | 6.95 kA | 317 V |

The method is second order, and a step of 100 µs is enough for most runs. The neighborhood uses 200 µs, because it lasts 16 s.

## The model

The main winding (m) lies on the axis α. The auxiliary winding (a) has $n$ times its turns and lies on the axis β, with the sign that makes the motor turn forwards. Here $v$ is the voltage of the terminals, $v_c$ that of the capacitor, $\psi$ a flux linkage, $i$ a current, $\omega$ the speed and $\omega_0$ the rated angular frequency. All values but $\omega_0$ and $t$ are in per unit, voltages and currents of their rated peak values:

$$
\frac{1}{\omega_0} \frac{d\psi_m}{dt} = v - r_m i_m ,\qquad
\frac{1}{\omega_0} \frac{d\psi_a}{dt} = v - v_c - r_a i_a ,\qquad
\frac{1}{\omega_0} \frac{dv_c}{dt} = x_c i_a ,
$$

$$
\frac{1}{\omega_0} \frac{d\psi_\alpha}{dt} = -\omega \psi_\beta - r_r i_\alpha ,\qquad
\frac{1}{\omega_0} \frac{d\psi_\beta}{dt} = \omega \psi_\alpha - r_r i_\beta ,\qquad
2H \frac{d\omega}{dt} = 2 (\psi_\beta i_\alpha - \psi_\alpha i_\beta) - T_\mathrm{load} .
$$

The windings share the core with the reactance $x_m$. The leakage reactances of main winding, auxiliary winding and rotor are $x_1$, $x_2$ and $x_r$:

$$
\psi_m = x_1 i_m + x_m (i_m + i_\alpha) ,\qquad
\psi_a = x_2 i_a + n x_m (n i_a - i_\beta) ,
$$

$$
\psi_\alpha = x_r i_\alpha + x_m (i_m + i_\alpha) ,\qquad
\psi_\beta = x_r i_\beta - x_m (n i_a - i_\beta) .
$$

The equations use axes that stand still, so they hold for distorted voltages, sags and faults as well.

**Together with the network.** The simulation solves these equations and those of the network at once in every step, like the equations of a [user-defined model](models.md#how-the-equations-are-solved). The motor does not enter the nodal matrix. So circuits with motors run with every linear solver, also with a simulated [quantum solver](quantum_solvers.md).

**Load.** A load must not turn the shaft by itself. So a positive number and `compressor_load` fade to zero below about 0.1 % of the synchronous speed. The simulation uses a function `f(t, speed, angle)` of your own as it is.

**Path to ground.** A resistor of 1 million per unit connects each terminal to ground. It gives a motor behind an open switch a defined potential.

## Checks

The reference in the [validation script](../examples/validate_single_phase_motor.py) describes the motor by its windings, in ohm and henry. Their mutual inductances change with the angle of the rotor. SciPy solves these differential equations together with those of the grid, with a tolerance of 1e-11. It shares no code with the model. The [recorded results](../benchmarks/single_phase_motor.csv) hold every time step, also for the voltage of the capacitor.

The [tests](../tests/test_single_phase_motor.py) also compare

- the steady state at several speeds with the theory of two revolving fields, as a motor, a generator and a brake,
- three units with three single motors,
- a motor between two phases with one on a single-phase source,
- the deceleration without voltage with a straight line,
- the largest torque of the default motor with the stall voltage in laboratory tests, and
- HHL with sparse LU.

This motor has not been compared with PSCAD yet. To repeat the comparison with the exact solution, run

```sh
python -m pip install -e ".[test]"
python examples/validate_single_phase_motor.py --out benchmark-run
```

## Speed

| Run | Time per step |
| --- | ---: |
| One motor, or many with `units` | 0.13 ms |
| 5 elements | 0.21 ms |
| 20 elements | 0.53 ms |

These are medians of seven runs with 2,000 steps each, on one thread of a cloud machine with an Intel Xeon processor at 2.1 GHz, Python 3.13, NumPy 2.5 and SciPy 1.18. Each element has a cable of its own to a 240 V bus.

## Limits

- **No saturation.** The core and the leakage paths are linear.
- **No start capacitor.** The motor starts with its run capacitor alone. So it needs a small load at the start.
- **No protection and no contactor.** Write them as [controls](control.md), like the [example](../examples/delayed_voltage_recovery.py).
- **Equal units.** The motors of one element have the same data, load and shaft angle. The model of units that are disconnected goes on like that of the others.
- **Losses.** There are no core losses and no friction. Add friction to the load.
- **No voltage tolerance.** Circuits with a motor run without `accuracy`.
