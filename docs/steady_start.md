# Start in steady state

By default all voltages and currents are zero at the start, so a run first energizes the network. With `start="steady"` it starts in steady state, as if everything had been in operation for a long time. Generators and inverters then deliver the power that you set, as in a power flow, and motors turn with their loads. The option needs version 1.0.0rc7 or later. It is experimental and can still change.

## A fault on a line in operation

A 230 kV line of 100 km feeds a load of 97 MW. At 10 ms phase a touches ground at the far end.

```python
import qtransient as qt

near, far = ["near a", "near b", "near c"], ["far a", "far b", "far c"]
net = qt.Circuit("line in operation")
for i, k, angle in zip(near, far, (0, -120, 120)):
    net.add_voltage_source(f"V {i}", f"source {i}", "0", qt.sine(188e3, 60, angle), r_series=3.8)
    net.add_inductor(f"L {i}", f"source {i}", i, 0.1)
    net.add_resistor(f"R {k}", k, f"load {k}", 360)
    net.add_inductor(f"X {k}", f"load {k}", "0", 0.46)
net.add_line("line", near, far, length_km=100, r_ohm_per_km=(0.05, 0.363),
             l_h_per_km=(1.2945e-3, 3.51e-3), c_f_per_km=(8.9e-9, 6.16e-9))
net.add_switch("fault", "far a", "0", on_ohm=1, closed=False)

run = qt.simulate(net, dt=20e-6, t_end=60e-3, start="steady", events=[qt.SwitchEvent(10e-3, "fault", True)])
amps = abs(run.i("line.start.a"))
print(f"phase a: up to {amps[run.t < 10e-3].max():.0f} A before the fault and {amps.max():.0f} A after it")
```

```text
phase a: up to 400 A before the fault and 2572 A after it
```

You need no snapshot. In PSCAD a run from rest has to settle first and [save one](https://www.pscad.com/webhelp/EMTDC/Program_Structure/initialization_and_initial_conditions.htm). EMTP can [start from phasors](https://emtp.com/documents/EMTP-Documentation/doc/simoptions/simoptions.pdf) as well.

## Start from a power flow

`start="steady"` also solves a power flow of the circuit. You give the set-points of the generators and inverters, and the run begins at the operating point that follows from them. Here a generator, a solar inverter, a motor and a load share one bus. The inverter stops at 100 ms.

```python
import qtransient as qt

bus = ["a", "b", "c"]
rated = dict(rated_v=480, frequency_hz=60)
net = qt.Circuit("island")
for phase in bus:
    net.add_resistor(f"R{phase}", phase, "0", 480 ** 2 / 500e3)  # 500 kW in three phases
net.add_synchronous_generator(
    "G1", bus, rated_va=1e6, **rated, poles=4, xd_pu=2.8, xq_pu=1.3, xd1_pu=0.18, xd2_pu=0.12, xq2_pu=0.12,
    xl_pu=0.07, ra_pu=0.0075, td10_s=5.4, td20_s=0.008, tq20_s=0.067, inertia_s=1,
    exciter=qt.SEXS(), governor=qt.TGOV1(t1_s=0.1, t2_s=0, t3_s=0))
net.add_grid_following_inverter("PV", bus, rated_va=400e3, **rated, p_w=300e3)
net.add_induction_motor(
    "M1", bus, rated_va=250e3, **rated, poles=4, stator_r_pu=0.015, stator_x_pu=0.05, magnetizing_x_pu=2.3,
    rotor_r_pu=0.02, rotor_x_pu=0.05, inertia_s=0.8, load_pu=0.8, running=True)

def cloud(now):
    if now.t >= 0.1:
        now.set("PV.p", 0)

run = qt.simulate(net, dt=50e-6, t_end=1.0, start="steady", control=cloud)
hertz = run.signals["G1.rpm"] / 30
for name, sign in (("G1", 1), ("PV", 1), ("M1", -1)):
    print(name, round(sign * run.signals[f"{name}.p"][0] / 1e3, 1), "kW")
print(f"{hertz[0]:.2f} Hz until the inverter stops, then at least {hertz.min():.2f} Hz")
```

```text
G1 403.4 kW
PV 300.0 kW
M1 -203.4 kW
60.00 Hz until the inverter stops, then at least 58.80 Hz
```

`G1` has no `p_w`. So it delivers what the others leave, like the slack generator of a power flow.

A larger [example](../examples/two_area_system.py) is the two-area system of Kundur's book *Power System Stability and Control*, with four generators of 900 MVA. The [report of the IEEE PES Task Force](https://cloudpss.github.io/docs/assets/files/IEEE%20PES%20Task%20Force%20on%20Benchmark%20Systems%20for%20Stability%20Controls-816d8b5dc81ddc82a4d43bef30d9d553.pdf) gives its data and its power flow, and the run begins there. At 200 ms one of two parallel circuits trips. Then the two areas oscillate against each other.

![Currents of the circuit that trips, power between the areas and frequency of the generators](../examples/two_area_system.png)

The circles are results of [ANDES](https://github.com/curent/andes), which calculates with phasors ([check](#against-andes)).

A PSS/E or MATPOWER file of a grid can [become such a circuit](case_to_circuit.md) by itself.

### Operating points

| Device | In steady state |
| --- | --- |
| [Generator](synchronous_generator.md) with `p_w` | Delivers `p_w` and holds `v_pu` at its terminals. A governor changes the power with the frequency by its droop |
| Generator without `p_w` | Holds `v_pu` at its rated frequency and delivers what the others leave. Several of them share this in proportion to their ratings. Beside an AC source it delivers nothing. Its angle is `angle_deg` |
| [Grid-forming inverter](grid_forming.md) | Follows its droops: the rated frequency at `p_w`, and `v_pu` at `q_var` |
| [Grid-following inverter](grid_following.md) | Delivers `p_w` and `q_var`, as far as its current limit and its DC voltage allow |
| [Induction motor](induction_motor.md) and [single-phase motor](single_phase_motor.md) with `running=True` | Turns at the speed at which it carries its load at the voltage that it has. If `running` is a number, it keeps this speed until `hold_s` |
| [Composite load](composite_load.md) | Takes `p_w` and `q_var` if its bus has the voltage `v_pu`. At another voltage its motors keep the torques of their loads, and the other loads follow their characteristics |
| [Data center](data_center.md) | Takes `p_w` and `q_var` if its bus has the voltage `v_pu`. At another voltage its loads still take their power, as far as their current limits allow |
| [Battery](battery.md) | Has the voltage of its state of charge and the current that its inverters need |

An AC source sets the frequency of the network that it feeds. In an island, a generator without `p_w` keeps its rated frequency, and so does a grid-forming inverter whose droop is zero. Otherwise the droops of all governors and inverters set the frequency. For example, an inverter for 1 MVA with a droop of 1 % and `p_w=0` feeds 400 kW at 59.76 Hz. Without any droop the frequency is the rated one, and all generators and inverters share what their set-points leave open.

Set-points that are functions of time count with their value at t = 0. `hold_s` of a generator or of a motor with `running=True` has no effect, because nothing has to settle.

## Switch off a cable

A study that begins before the network has settled can give a wrong answer. In this [example](../examples/cable_switch_off.py) a 230 kV cable of 50 km is in operation without a load. A shunt reactor takes 80 % of its charging current. At 50 ms a breaker gets the command to switch both off, and each pole opens at its next current zero.

![Current in pole a of the breaker, from rest and from the steady state](../examples/cable_switch_off.png)

- **From the steady state** the three poles open 1.4, 4.2 and 7.0 ms after the command.
- **From rest** poles b and c open within 2 ms, but pole a only after 908 ms. The run switches cable and reactor on at t = 0, when the voltage of phase a is zero. Since then the current of its reactor has a constant part, which decays with a time constant of 0.7 s. Until most of it is gone, the current of pole a does not cross zero.

Missing zeros are real, but only after a cable was switched on. On the 400 kV cable line Lillebælt, which is also compensated for 80 %, the breaker [cannot open again for 4.5 s](https://www.ipstconf.org/papers/Proc_IPST2013/13IPST142.pdf) then. A cable that has been in operation for a while is switched off at once. In this example a run from rest needs 4.2 s until the current is within 1 % of the steady state.

## Sources that change later

The steady state follows from what every source was before t = 0. `qt.sine`, `qt.constant` and plain numbers have been the same for ever. `qt.step` has had the value that it has at t = 0. If you write a function of your own, give it the attribute `before_start`:

```python
import qtransient as qt

grid = qt.sine(325, 50)

def sag(t):
    """The voltage falls to 40 % from 20 ms to 60 ms."""
    return grid(t) * (0.4 if 20e-3 <= t < 60e-3 else 1)

sag.before_start = grid

net = qt.Circuit("voltage sag")
net.add_voltage_source("V", "grid", "0", sag, r_series=0.2)
net.add_inductor("L", "grid", "load", 1e-3)
net.add_resistor("R", "load", "0", 10)
run = qt.simulate(net, dt=50e-6, t_end=0.1, start="steady")
for begin, end in ((0, 20e-3), (30e-3, 60e-3)):
    print(round(abs(run.v("load"))[(run.t >= begin) & (run.t < end)].max()), "V")
```

```text
318 V
127 V
```

- **Several waves** go into a list and add up, for example `source.before_start = [qt.sine(325, 50), qt.sine(16, 250)]` for a fifth harmonic.
- **At t = 0** the function must agree with `before_start`. Let it change later. A switch may already change at t = 0, by an [event](control.md).

## What is in steady state

| Element | At t = 0 |
| --- | --- |
| Resistors, inductors, capacitors, coupled windings, sources | In steady state |
| [Transformers](transformer.md) and [lines](line.md) | In steady state, with their flux and the waves on their way |
| Switches | In steady state, open or closed as you added them |
| [Batteries](battery.md) | At the voltage of their state of charge. `rise_s` has no effect |
| Generators, inverters and running motors | At their [operating point](#operating-points) |
| Motors at standstill | No current yet. They start at t = 0 |
| Inverters that have to wait | No current yet. A grid-forming inverter waits if you give it a `start_s` above zero. A grid-following inverter waits if its DC side has not reached the voltage at which it starts |
| Devices in a part of the network without a voltage, for example behind an open breaker | As in a run from rest |
| Drives with a diode bridge in a [data center](data_center.md#drives-with-a-diode-bridge) | In steady state, with the harmonics of their current |
| Other [diodes](control.md#diodes) and [user-defined models](models.md) | No current yet. They act from the first step on |

## How it works

For every frequency $\omega$ of the sources a voltage or current is $\mathrm{Re}(X e^{j \omega t})$ with a complex number $X$. A run approximates the derivative with the trapezoidal rule. For samples that are $h$ apart, $(x_1 - x_0)/h = (\dot x_1 + \dot x_0)/2$ gives

$$
\dot X = j \Omega X ,\qquad \Omega = \frac{2}{h} \tan\frac{\omega h}{2} .
$$

The start uses $\Omega$ instead of $\omega$ for inductors and capacitors. At 60 Hz and 20 µs the two differ by only 5 parts per million. For lines it uses the same interpolation of the travelling waves as the run. So the first sample already lies on the solution that the run itself would reach, and nothing has to settle.

Each frequency leads to one sparse system of linear equations with complex numbers, which sparse LU solves. The results add up. The phases need not be balanced. For the 230 kV line [below](#checks) the start takes 2 ms on one thread of a cloud machine. From rest this line needs 2.0 s until it has settled, which take at least 3 s to compute.

**Motors, generators and inverters** are not linear. Newton's method solves for the currents of all devices, the DC voltages and the frequencies of the islands, until every device meets its set-points and the network equations hold. In a large grid the search needs a good first guess. A circuit from a [power flow case](case_to_circuit.md) has the voltages of all buses for it. In your own circuit give the angles of the generators as `angle_deg`, if you know them. The equations of the devices also contain $\Omega$. So this is a power flow for the samples of the run. Kocar et al. [initialize induction machines](https://doi.org/10.1109/TPWRS.2017.2721547) for EMT runs from a multiphase load flow in a similar way. For the IEEE 118-bus network with 54 generators the start takes 0.2 s.

**Unbalanced networks.** In the negative and the zero sequence each device is an impedance. The torque of a machine then pulsates at twice the frequency. The start includes the ripple of the speed, and for single-phase motors also the third harmonic of the current. It neglects all other harmonics, so a small transient remains ([check](#without-a-disturbance)).

**Harmonics of diode bridges.** The drives of a data center can have such a bridge. Then the start finds up to 50 harmonics of its current and what they cause in the whole network ([how](data_center.md#diode-bridge-of-the-drives)).

**Constant sources.** Inductors and lines without resistance are short circuits, and capacitors carry no current. Two rules settle what is left open, and both give what a run from rest arrives at. A part of the network that only capacitors connect to the rest has no charge. Inductors in parallel share a current like $1/L$.

**Quantum solvers.** Sparse LU always computes the start. The steps after it use the solver that you choose, and the bound of [`accuracy`](accuracy.md) holds from there as well.

## Checks

The [validation script](../examples/validate_steady_start.py) compares four runs with exact solutions, which start from phasors with $\omega$ and share no code with the package. The last column shows how long a run from rest needs until its currents are within 1 % of the steady state.

| Run at a 20 µs step | Largest error before the fault | Largest error in the whole run | From rest |
| --- | --- | --- | --- |
| 230 kV line without a load. It trips for a fault and recloses | 4 µA of 64.5 A | 7.8 A of 1.92 kA | 2.0 s |
| 230/33 kV transformer with a ground fault | 9.4 mV of 30.2 kV | 0.73 V of 46.1 kV | 0.8 ms |
| 13.8 kV/480 V transformer with a bolted fault | 0.07 mV of 390 V | 0.42 A of 89.6 kA | 0.5 ms |
| 48 V feeder with a fault that clears | under 1e-12 V of 44.3 V | 33 mV of 79.1 V | 8.3 ms |

The [recorded results](../benchmarks/steady_start.csv) hold four time steps and more quantities. The errors shrink with the step. Without a fault each of these networks repeats its samples for one second within 2e-9 of the peak.

### Against power flows

A second [script](../examples/validate_power_flow_start.py) checks the operating points. Here it compares the voltages at t = 0 with those of [Newton's method for phasors](power_flow.md), which shares no code with the start.

| Network | Generators | Largest difference at a 50 µs step | At 5 µs |
| --- | --- | --- | --- |
| Two areas | 4 | 6e-6 per unit, 0.0021 degrees | 5e-8 per unit, 1e-5 degrees |
| IEEE 14-bus | 5 | 2e-7 per unit, 0.0005 degrees | 4e-8 per unit, 7e-6 degrees |
| IEEE 39-bus | 10 | 1.3e-6 per unit, 0.0005 degrees | 6e-8 per unit, 2e-5 degrees |
| IEEE 118-bus | 54 | 8e-7 per unit, 0.0007 degrees | 2e-7 per unit, 3e-5 degrees |

The IEEE networks come from PYPOWER. Their taps are at 1, and their loads are impedances that take the same power. For the two areas the voltages and angles also agree with all printed digits of the report.

### Against differential equations

Each device feeds or loads a grid whose voltage sags 10 ms after the start. The reference is the one of the guide to this device. It begins at an equilibrium of its own equations, so a wrong state at t = 0 would show in the whole run.

| Device | Largest error of a phase current at a 20 µs step |
| --- | --- |
| Generator of 555 MVA with exciter and governor | 0.20 A of 41.8 kA |
| Induction motor of 450 kVA with two cages, sag of two phases | 2.7 mA of 249 A |
| Grid-following inverter of 1 MVA, sag with a phase jump | 0.35 A of 1.98 kA |
| Grid-forming inverter of 1 MVA with a battery | 0.19 A of 2.09 kA |

Half the step gives a quarter of the error.

### Without a disturbance

The peak of a current should then be the same in every cycle. The table has the largest difference between the first 59 cycles and the last one.

| Device for 1 MVA with 800 kW | Balanced network | 200 kW more between two phases |
| --- | --- | --- |
| Generator | 1e-7 A of 1.36 kA | 1.3 A of 1.42 kA |
| Induction motor | 2e-7 A of 1.77 kA | 0.09 A of 1.85 kA |
| Grid-following inverter | 1e-10 A of 1.36 kA | 1.8 A of 1.36 kA |
| Grid-forming inverter | 1e-10 A of 1.36 kA | 1.7 A of 1.44 kA |

For [single-phase motors](single_phase_motor.md) it is 0.2 % at 80 % load and 0.5 % at 40 % load.

### Against ANDES

[ANDES](https://github.com/curent/andes) 2.0.0 runs the two-area system with the same data ([script](../examples/compare_andes.py)). After the trip the power between the areas falls from 400 MW to 306 MW and then oscillates. In the first second both programs differ by at most 0.4 MW and 0.008 Hz. Over 5 s they differ by up to 15 MW and 0.04 Hz, because the oscillation is damped more strongly in qtransient. Half the time step does not change this. The models differ here. The generator of ANDES neglects the transients of the stator and the effect of the speed on the voltage, and the output of its governor is a torque. In qtransient it is a power.

### Tests and scripts

The [recorded results](../benchmarks/power_flow_start.csv) hold four time steps and more quantities. The tests for [networks](../tests/test_steady_start.py) and [operating points](../tests/test_power_flow_start.py) also compare

- four networks with their own samples one cycle later, among them one with sources of three frequencies and one with an unbalanced load,
- long runs from rest with the steady state, also for a generator, a motor and an inverter,
- a network of constant sources and the frequencies of islands with calculations by hand,
- the loop for events and controls with the one for fixed circuits, and
- HHL with sparse LU.

To repeat the comparisons, run

```sh
python -m pip install -e ".[test]" pypower
python examples/validate_steady_start.py --out benchmark-run
python examples/validate_power_flow_start.py --out benchmark-run
```

## Limits

- **Diodes and user-defined models are not in steady state**, except for the drives of a [data center](data_center.md#drives-with-a-diode-bridge). They join the network at t = 0. Let a fault come after they have settled. So a [rectifier](rectifier.md) cannot feed an inverter at the start.
- **Converters that a control switches** have a ripple in steady state. The start does not know it and leaves the switches as you added them.
- **Harmonics of the sources** do not reach the motors, generators and inverters until t = 0. In an unbalanced network a small transient [remains](#without-a-disturbance).
- **Not every network has a steady state.** A run stops with an error if the network cannot carry the powers, a motor cannot carry its load, or a device would need more than its limits. It also stops if only inductors lie across a constant voltage, if a constant current finds no way except through capacitors, or if a network without losses is in resonance with a source.
- **An operating point can be unstable.** Then the run stays there at first, and a small disturbance grows.
- **There can be several operating points.** Grid-following inverters far from a source can deliver the same power at different voltages, above all if the loads are impedances. The run begins at the point that the search finds, so check the voltages at t = 0. A circuit from a [power flow case](case_to_circuit.md) begins at its power flow.
- **`simulate_switched`**, the older [first-order loop](switching.md), always starts from rest.
