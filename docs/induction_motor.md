# Induction motors

`add_induction_motor` adds a three-phase squirrel-cage motor with its shaft and load. The motor has one or two cages. Induction motors need version 1.0.0rc5 or later. The interface is experimental and can still change.

## A first motor start

A 50 hp motor starts across the line and drives a pump, whose torque grows with the square of the speed.

```python
import qtransient as qt

net = qt.Circuit("motor start")
for phase, angle in zip("abc", (0, -120, 120)):
    source = qt.sine(480 * (2 / 3) ** 0.5, 60, angle)
    net.add_voltage_source(f"V{phase}", f"grid {phase}", "0", source, r_series=5e-3)
    net.add_inductor(f"L{phase}", f"grid {phase}", phase, 50e-6)
net.add_induction_motor("M1", ["a", "b", "c"], rated_va=37.3e3, rated_v=460, frequency_hz=60, poles=4,
                        stator_r_pu=0.0153, stator_x_pu=0.0532, magnetizing_x_pu=2.31,
                        rotor_r_pu=0.0402, rotor_x_pu=0.0532, inertia_s=0.79,
                        load_pu=lambda t, speed: 0.9 * speed ** 2)

run = qt.simulate(net, dt=50e-6, t_end=1)
rpm = run.signals["M1.rpm"]
print(round(abs(run.i("M1.a")).max()), "A at most")
print(round(run.t[rpm > 0.95 * rpm[-1]][0], 2), "s to 95 % of the final speed")
print(round(rpm[-1]), "rpm and", round(run.signals["M1.torque"][-1]), "N m at the end")
```

```text
708 A at most
0.5 s to 95 % of the final speed
1739 rpm and 166 N m at the end
```

The [motor example](../examples/motor_start.py) connects the same motor to a 480 V bus behind a 225 kVA transformer. It starts at 50 ms, and at 1 s a three-phase fault on the 13.8 kV side lasts for about six cycles.

![Bus voltage, current, speed and torque of the motor](../examples/motor_start.png)

The starting current reaches 409 A, and the bus voltage dips from 479 V to 446 V. After 0.53 s the motor has 95 % of its final speed. At steady state it draws 54 A. During the fault the voltage falls to 211 V and the motor slows down to 1,617 rpm. After clearing it reaccelerates and draws up to 209 A. Voltages and currents are RMS values over one cycle. The script names the source of the motor data. The network, the pump and the fault are our choice.

## Stalling after a voltage sag

With `running=True` a motor turns from the start, at the speed at which it carries its load. Here a 500 hp motor with two cages drives a load of constant torque, such as a compressor. The voltage of the grid falls to 30 % for a short time.

```python
import numpy as np
import qtransient as qt

def simulate(sag_s):
    """The grid of 10 MVA falls to 30 % of its voltage for sag_s seconds."""
    times, levels = (0, 0.02, 0.2, 0.2001, 0.2 + sag_s, 0.2001 + sag_s), (0, 1, 1, 0.3, 0.3, 1)
    net, ohm = qt.Circuit("voltage sag"), 4160 ** 2 / 10e6
    for phase, angle in zip("abc", (0, -120, 120)):
        wave = qt.sine(4160 * (2 / 3) ** 0.5, 60, angle)
        source = lambda t, wave=wave: np.interp(t, times, levels) * wave(t)
        net.add_voltage_source(f"V{phase}", f"grid {phase}", "0", source, r_series=0.1 * ohm)
        net.add_inductor(f"L{phase}", f"grid {phase}", phase, ohm / 377)
    net.add_induction_motor("M1", ["a", "b", "c"], rated_va=450e3, rated_v=4160, frequency_hz=60, poles=4,
                            stator_r_pu=0.066, stator_x_pu=0.046, magnetizing_x_pu=3.86,
                            rotor_r_pu=0.298, rotor_x_pu=0.122, second_cage_pu=(0.018, 0.105),
                            inertia_s=0.265, load_pu=0.8, running=True)
    return qt.simulate(net, dt=50e-6, t_end=2)

for sag_s in (0.1, 0.15):
    run = simulate(sag_s)
    late = run.t > 1.9
    rms = np.sqrt(sum(run.i(f"M1.{phase}")[late] ** 2 for phase in "abc").mean() / 3)
    print(f"sag of {1e3 * sag_s:.0f} ms: {run.signals['M1.rpm'][-1]:.0f} rpm and {rms:.0f} A at the end")
```

```text
sag of 100 ms: 1768 rpm and 62 A at the end
sag of 150 ms: 1 rpm and 203 A at the end
```

After 150 ms the motor is too slow to carry its load, so it stalls. It then draws more than three times its normal current until something disconnects it. When a fault makes many motors stall, the voltage of the distribution grid does not recover promptly. This is known as [fault-induced delayed voltage recovery](https://selinc.com/api/download/114667). Mainly motors of air conditioners are behind it. The single-phase ones among them have [their own element](single_phase_motor.md), and a [composite load](composite_load.md) stands for all loads behind a substation.

## Trip the motor or change its load

A [control](control.md) reads the speed with `now.signal("M1.rpm")` and changes the load with `now.set("M1.load_pu", 0.5)`. To trip the motor, connect it through three switches and open them with `now.trip`, at the next zero of each current. At a known time an [event](control.md#plan-a-breaker-operation) can do the same. The motor then coasts down. The flux of its rotor still induces a voltage at the terminals. This flux decays with a time constant of 0.16 s in the 50 hp motor and 2.2 s in the 1000 hp motor [below](#find-the-data-of-a-motor).

## The arguments

| Argument | Meaning |
| --- | --- |
| `nodes` | Nodes of the phases a, b and c. The motor turns forwards if the voltages follow each other in this order. The star point is not connected |
| `rated_va` | Base power of the per-unit values |
| `rated_v` | Voltage between phases (RMS) |
| `frequency_hz`, `poles` | Rated frequency and number of poles |
| `stator_r_pu`, `stator_x_pu` | Resistance and leakage reactance of the stator |
| `magnetizing_x_pu` | Magnetizing reactance |
| `rotor_r_pu`, `rotor_x_pu` | Resistance and leakage reactance of the rotor, referred to the stator |
| `second_cage_pu` | Resistance and reactance of a second cage. In the equivalent circuit it is in parallel with `rotor_r_pu`, and `rotor_x_pu` is in series with both. Default none |
| `inertia_s` | Inertia constant $H$ of motor and load: the kinetic energy at synchronous speed over `rated_va` |
| `load_pu` | Torque of the load. A positive number resists the rotation, and a negative one drives the motor as a generator. For a pump or a fan give a function `f(t, speed)` of the time in seconds and the speed in per unit. Default 0 |
| `running` | `True` if the motor turns from the start, or its speed in per unit. By default it stands still |
| `hold_s` | Time for which a running motor keeps its speed, while the voltages build up. Default 0.1 s |

1 per unit of torque is `rated_va` over the synchronous speed of the shaft in rad/s, and 1 per unit of speed is the synchronous speed.

## Find the data of a motor

- **From ohms.** Divide by `rated_v ** 2 / rated_va`.
- **From the moment of inertia** $J$ in kg m²: $H = J \omega_m^2 / (2 S)$ with the rated power $S$ and the synchronous speed $\omega_m = 4 \pi f / \text{poles}$.
- **From a nameplate or a catalog.** These rarely contain an equivalent circuit. A [thesis from the University of Manitoba](https://mspace.lib.umanitoba.ca/bitstreams/d52aa1ba-b64a-4cf6-8711-17d6404dca2d/download) (Kumari, 2025) estimates it from their other data, for one and two cages.

The same thesis says that rotors with deep bars or two cages have a high resistance during the start and a low one at full load. Such motors need `second_cage_pu`.

These data can serve as examples. The first motor is from Krause, Wasynczuk and Sudhoff, *Analysis of Electric Machinery*, reprinted for example in a [thesis](https://researchrepository.wvu.edu/cgi/viewcontent.cgi?article=2220&context=etd). The others are typical data from the [documentation of PSCAD](https://www.pscad.com/webhelp-v502-ol/Master_Library_Models/Obsolete_Models/Squirrel_Cage_Induction_Machine/Squirrel_Cage_Induction_Machine.htm), which does not name the base power. There 450 kVA and 900 kVA are our choice.

| | 50 hp | 500 hp | 1000 hp |
| --- | --- | --- | --- |
| `rated_va` | 37.3 kVA | 450 kVA | 900 kVA |
| `rated_v` | 460 V | 4.16 kV | 4.16 kV |
| `poles` | 4 | 4 | 4 |
| `stator_r_pu` | 0.0153 | 0.066 | 0.015 |
| `stator_x_pu` | 0.0532 | 0.046 | 0.091 |
| `magnetizing_x_pu` | 2.31 | 3.86 | 6.319 |
| `rotor_r_pu` | 0.0402 | 0.298 | 0.0507 |
| `rotor_x_pu` | 0.0532 | 0.122 | 0.1418 |
| `second_cage_pu` | none | (0.018, 0.105) | (0.0095, 0.0539) |
| `inertia_s` | 0.792 | 0.265 | 0.495 |
| Starting current | 8.4 pu | 3.8 pu | 4.0 pu |
| Starting torque | 2.7 pu | 0.58 pu | 0.40 pu |
| Largest torque | 3.9 pu | 1.5 pu | 1.7 pu |

The last three rows follow from the equivalent circuit at rated voltage.

## Read the results

| Name | Meaning |
| --- | --- |
| `run.i("M1.a")` | Current into phase a. The same holds for `b` and `c` |
| `run.signals["M1.rpm"]` | Speed of the shaft |
| `run.signals["M1.torque"]` | Torque of the motor in N m |
| `run.signals["M1.load"]` | Torque of the load in N m |
| `run.signals["M1.p"]`, `run.signals["M1.q"]` | Active and reactive power that the motor draws, in W and var |

## Start with a running motor

In a run that [starts in steady state](steady_start.md) a motor with `running=True` carries its load from the first sample on, with the speed that belongs to its voltage. It does not need `hold_s`.

In a run from rest a motor has no flux at the start. So the flux of a running motor has to build up first. Until `hold_s` its speed stays constant. With `running=True` it is the speed at which the motor carries its load at rated voltage. During this time the rotor flux also settles faster than in reality, with a time constant of at most 10 ms. For the 1000 hp motor above it is really 90 ms on a stiff grid. So the motor is close to its steady state when it becomes free. Let faults begin after that.

If you give the speed as a number, the motor keeps its real equations from the beginning. The motors of PSCAD behave the same way in speed control mode. Then choose `hold_s` long enough for the flux to settle. With a `hold_s` longer than the run the speed stays constant.

## Choose the time step

The [validation script](../examples/validate_motor.py) solves the motor and its grid as differential equations, without a fixed time step. These are the largest errors of the simulation in three runs:

- **Start.** The 50 hp motor starts on a grid of 1 MVA and drives a pump.
- **Sag.** The 500 hp motor is running when the voltage of two phases falls to 40 % for 100 ms.
- **Generator.** A turbine drives the 1000 hp motor. Its torque falls at 0.3 s, and at 0.5 s the voltage of the grid falls to 20 % for 150 ms.

| Time step | Current, start | Torque, start | Current, sag | Torque, sag | Current, generator | Torque, generator |
| --- | --- | --- | --- | --- | --- | --- |
| 50 µs | 0.081 A | 0.13 N m | 0.12 A | 2.6 N m | 0.33 A | 8.9 N m |
| 20 µs | 0.013 A | 0.022 N m | 0.019 A | 0.41 N m | 0.054 A | 1.4 N m |
| 10 µs | 0.0033 A | 0.0054 N m | 0.0048 A | 0.10 N m | 0.013 A | 0.36 N m |
| 5 µs | 0.00083 A | 0.0014 N m | 0.0012 A | 0.026 N m | 0.0033 A | 0.089 N m |
| Largest value | 449 A | 554 N m | 263 A | 2.62 kN m | 763 A | 10.2 kN m |

The method is second order, and a step of 50 µs is enough for most runs.

### Beside diode bridges

Each change of a diode [cuts a time step](control.md#how-a-change-is-computed). This must not take anything of the flux of a motor at the same bus. At a bus with a fixed voltage nothing can influence the motor, so its reactive power has to be that of its equivalent circuit. The script puts one or five diode bridges beside the 1000 hp motor, which carries 0.8 per unit of torque. These are the errors of its reactive power, 310 kvar:

| Time step | One bridge | Five bridges |
| --- | --- | --- |
| 50 µs | 0.017 % | 0.16 % |
| 20 µs | 0.003 % | 0.03 % |
| 10 µs | 0.0007 % | 0.003 % |
| 5 µs | 0.0002 % | 0.001 % |

Without a bridge the error at 50 µs is 0.017 % as well. Version 1.0.0rc14 was off by 2.3 % with one bridge and by 4.0 % with five.

## The model

With the flux linkages $\psi$ and currents $i$ of the stator (s) and of each cage (k) as space vectors in per unit, the rated angular frequency $\omega_0$ and the speed $\omega$ in per unit

$$
\frac{1}{\omega_0} \frac{d\psi_s}{dt} = v - r_s i_s ,\qquad
\frac{1}{\omega_0} \frac{d\psi_k}{dt} = j \omega \psi_k - r_k i_k ,\qquad
2H \frac{d\omega}{dt} = \mathrm{Im}(\psi_s^* i_s) - T_\mathrm{load} .
$$

The windings share the core and the leakage. With the sum $i_r$ of the currents of the cages

$$
\psi_s = x_s i_s + x_m (i_s + i_r),\qquad
\psi_k = x_m (i_s + i_r) + x_r i_r + x_k i_k .
$$

Here $x_k$ is zero for the first cage. The equations use a frame that stands still, so they hold for unbalanced and distorted voltages as well.

**Together with the network.** The simulation solves these equations and those of the network at once in every step, like the equations of a [user-defined model](models.md#how-the-equations-are-solved). The motor does not enter the nodal matrix. So its speed does not change the matrix, and circuits with motors run with every linear solver, also with a simulated [quantum solver](quantum_solvers.md).

**Load.** A constant load torque must not turn the shaft by itself. So a positive number fades to zero below about 0.1 % of the synchronous speed. The simulation uses a function `f(t, speed)` as it is.

**Path to ground.** A resistor of 1 million per unit connects each terminal to ground. It gives a motor behind an open breaker a defined potential.

## Checks

The reference in the [validation script](../examples/validate_motor.py) does not use space vectors. It describes the motor by the three phases of the stator and of each cage, whose mutual inductances change with the angle of the rotor. SciPy solves these differential equations together with those of the grid, with a tolerance of 1e-11. It shares no code with the model. The [recorded results](../benchmarks/motor.csv) hold every time step, also for the voltage and the speed.

The [tests](../tests/test_motor.py) also compare

- the steady state at several speeds with the equivalent circuit, as a motor, a generator and a brake,
- the voltage at the terminals after the breaker opens with the time constant of the rotor,
- the motor with another set of parameters that is equivalent at its terminals,
- the 50 hp motor with the same motor written as a [user-defined model](models.md), through a fault,
- the deceleration without voltage with a straight line, and
- HHL with sparse LU.

To repeat the comparison, run

```sh
python -m pip install -e ".[test]"
python examples/validate_motor.py --out benchmark-run
```

## Against PSCAD

PSCAD/EMTDC 5.0.2 ran two cases with four time steps each. They are the start and the sag from above, only 0.1 s later. The start uses the wound rotor machine of its master library with a short-circuited rotor, and the sag its squirrel cage machine with two cages. The exact solution shows how far each program is off. These are the largest errors at a 20 µs step:

| Case | Quantity | PSCAD | qtransient | Largest value |
| --- | --- | --- | --- | --- |
| Start | Phase current | 2.4 A | 0.013 A | 445 A |
| Start | Torque | 0.96 N m | 0.022 N m | 554 N m |
| Start | Speed | 1.3 rpm | 0.020 rpm | 1,726 rpm |
| Sag | Phase current | 0.56 A | 0.019 A | 263 A |
| Sag | Torque | 10 N m | 0.41 N m | 2.62 kN m |
| Sag | Speed | 0.071 rpm | 0.014 rpm | 1,771 rpm |

PSCAD represents a machine by a [current source with a compensating resistance](https://www.pscad.com/webhelp/EMTDC/Rotating_Machines/machine_interface_to_emtdc.htm). The source uses the voltage of the step before, so the errors shrink with the step. The current during the start is off by 6.1 A at 50 µs, 2.4 A at 20 µs, 1.2 A at 10 µs and 0.61 A at 5 µs. Both programs approach the same solution.

In a first run the currents of both machines in PSCAD grew from zero to their full size during the first 50 ms, whatever the time step. So the voltage of the grid starts to rise at 0.1 s in these cases.

The [PSCAD output](../examples/pscad/results) is archived with [every error](../examples/pscad/pscad_motor_summary.csv), so the comparison runs without PSCAD:

```sh
python examples/pscad/compare_motor_with_pscad.py --out benchmark-run
```

The [script that drew the cases](../examples/pscad/run_motor_benchmark.py) runs on Windows with PSCAD 5 and its Python library `mhi.pscad`. It opens a PSCAD window of its own. Double-click `run_motor_benchmark.bat` to start it.

## Speed

| Run | Time per step |
| --- | ---: |
| One motor | 0.10 ms |
| 5 motors | 0.16 ms |
| 20 motors | 0.42 ms |

These are medians of seven runs with 2,000 steps each, on one thread of a cloud machine with an Intel Xeon processor at 2.1 GHz, Python 3.13, NumPy 2.5 and SciPy 1.18. Each motor has a cable of its own to a 480 V bus.

## Limits

- **No saturation.** The core and the leakage paths are linear. So a motor that is cut off together with large capacitors can excite itself without limit. In a real motor the saturation of the core limits the voltage.
- **Squirrel cages and three phases only.** There are no terminals for a wound rotor. For one phase use [`add_single_phase_motor`](single_phase_motor.md).
- **Losses.** There are no core losses and no friction. Add friction to the load.
- **One mass.** The shaft does not twist. Motor and load turn together.
- **No neutral.** The star point is not connected, so no zero-sequence current flows into the motor.
- **No protection.** The motor never trips by itself.
- **No voltage tolerance.** Circuits with a motor run without `accuracy`.
