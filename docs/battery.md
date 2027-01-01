# Batteries and the DC side of an inverter

`add_battery` adds a battery whose voltage follows its state of charge. The argument `dc` of a [grid-following](grid_following.md) or [grid-forming](grid_forming.md) inverter connects its bridge to a DC side, for example to such a battery. Then the inverter takes its power from there, and the DC voltage limits what it can give. Both interfaces are experimental and can still change.

## A first battery storage

A battery of about 1 MWh feeds a 480 V grid through a 1 MVA inverter. The active power rises to 800 kW between 100 ms and 150 ms.

```python
import numpy as np
import qtransient as qt

net = qt.Circuit("battery storage")
for phase, angle in zip("abc", (0, -120, 120)):
    net.add_voltage_source(f"V{phase}", f"grid {phase}", "0", qt.sine(480 * (2 / 3)**0.5, 60, angle), r_series=2e-3)
    net.add_inductor(f"L{phase}", f"grid {phase}", phase, 100e-6)
curve = [(0, 531), (0.05, 703), (0.1, 735), (0.2, 745), (0.4, 755), (0.6, 768), (0.8, 789), (1, 821)]
net.add_battery("B", "plus", "0", open_circuit_v=curve, capacity_ah=1300, soc=0.5, r_ohm=10e-3)
net.add_capacitor("Cdc", "plus", "0", 10e-3)
net.add_grid_following_inverter("BESS", ["a", "b", "c"], rated_va=1e6, rated_v=480, frequency_hz=60, dc=("plus", "0"),
                                p_w=lambda t: 800e3 * np.interp(t, (0.1, 0.15), (0, 1)), q_var=100e3)

run = qt.simulate(net, dt=50e-6, t_end=0.3)
print(round(run.signals["BESS.p"][-1] / 1e3), "kW into the grid")
print(round(run.i("B")[-1]), "A out of the battery at", round(run.v("plus")[-1], 1), "V")
print(f"{run.signals['BESS.m'][-1]:.0%} of the largest bridge voltage")
print(f"state of charge {run.signals['B.soc'][-1]:.3%}")
```

```text
800 kW into the grid
1071 A out of the battery at 750.8 V
93% of the largest bridge voltage
state of charge 49.996%
```

`curve` gives the open-circuit voltage at eight states of charge. A negative `p_w` charges the battery.

## What a low DC voltage does

The bridge can give [at most](https://arxiv.org/pdf/2612.03129) the DC voltage divided by √2 between two phases (RMS). To deliver reactive power it needs more voltage than the grid has. So when the battery is almost empty, the inverter keeps the active power and gives up reactive power.

```python
import numpy as np
import qtransient as qt

def cell(soc):
    """Open-circuit voltage of a lithium-ion cell."""
    return 3.685 - 1.031 * np.exp(-35 * soc) + 0.2156 * soc - 0.1178 * soc**2 + 0.3201 * soc**3

for soc in (0.5, 0.1, 0.05, 0.03):
    net = qt.Circuit("low state of charge")
    for phase, angle in zip("abc", (0, -120, 120)):
        source = qt.sine(480 * (2 / 3)**0.5, 60, angle)
        net.add_voltage_source(f"V{phase}", f"grid {phase}", "0", source, r_series=2e-3)
        net.add_inductor(f"L{phase}", f"grid {phase}", phase, 100e-6)
    net.add_battery("B", "plus", "0", open_circuit_v=lambda s: 200 * cell(s), capacity_ah=1300, soc=soc, r_ohm=10e-3)
    net.add_capacitor("Cdc", "plus", "0", 10e-3)
    ramp = lambda t: np.interp(t, (0.1, 0.15), (0, 1))
    net.add_grid_following_inverter("BESS", ["a", "b", "c"], rated_va=1e6, rated_v=480, frequency_hz=60, dc=("plus", "0"),
                                    p_w=lambda t: 800e3 * ramp(t), q_var=lambda t: 200e3 * ramp(t))
    run = qt.simulate(net, dt=50e-6, t_end=0.3)
    p, q = (run.signals[name][-1] / 1e3 for name in ("BESS.p", "BESS.q"))
    print(f"{soc:.0%} charge, {run.v('plus')[-1]:.0f} V: {p:.0f} kW and {q:.0f} kvar")
```

```text
50% charge, 750 V: 800 kW and 200 kvar
10% charge, 724 V: 800 kW and 141 kvar
5% charge, 692 V: 800 kW and -12 kvar
3% charge, 666 V: -1 kW and 51 kvar
```

At 3 % the DC voltage stays below 679 V, the peak of the voltage between two phases. Then the bridge does not start, and only its filter is connected. Real inverters have the same limits. One of [SMA's battery inverters](https://files.sma.de/assets/275864.pdf) for 385 V needs 570 V for its full power and works down to 545 V, which is √2 times 385 V.

## A data center with a battery

Servers that train a large model compute and communicate in step. Their power [falls by about 80 % within milliseconds](https://arxiv.org/pdf/2604.15522) whenever they communicate, every few seconds. Here a load of 1.5 MW does this twice. A battery with an inverter of 1.25 MVA is on the same 480 V bus. Its control reads the power of the load and gives the difference to its slow average.

![Power, bus voltage and DC voltage while the load falls twice](../examples/data_center_battery.png)

Averaged over a cycle, the power of the grid changes by up to 73 MW per second without the battery and by 8 MW per second with it. The voltage of the bus stays between 471 V and 475 V instead of 468 V and 482 V. The [script behind the figure](../examples/data_center_battery.py) contains the network, the control and the sources of its data. The load is an active rectifier, so it is the same inverter model with negative power.

## The arguments of a battery

| Argument | Meaning |
| --- | --- |
| `plus`, `minus` | Its terminals. One of them may be ground |
| `open_circuit_v` | Voltage without current: a number, a function of the state of charge from 0 to 1, or pairs of both with straight lines between them |
| `capacity_ah` | Charge between empty and full, in ampere-hours |
| `soc` | State of charge at the start. Default 0.5 |
| `r_ohm` | Resistance that acts at once |
| `rc` | Pairs of a resistor in ohms and a capacitor in farads. Each pair is in parallel, and all are in series with the battery. They let the voltage settle slowly. Default none |
| `rise_s` | Time in which the voltage grows from zero in a run that starts at rest. Default 20 ms. With [`start="steady"`](steady_start.md) it is there from the beginning |

All values belong to the whole battery. With $n_s$ cells in series and $n_p$ of these strings in parallel, multiply the voltage of a cell by $n_s$, its resistances by $n_s/n_p$, its capacitors by $n_p/n_s$ and its capacity by $n_p$. A [paper by Chen and Rincón-Mora](https://rincon-mora.gatech.edu/publicat/jrnls/tec05_batt_mdl.pdf) has measured values of a lithium-ion cell for all of them (equations 2 to 7). The voltage of the cell above is its equation 2, and the script of the data center uses all six.

## Connect the inverter

`dc=("plus", "minus")` names the two nodes of the DC side.

- Put a capacitor between them. Real inverters have one, and it carries the ripple during unbalanced faults.
- Connect one of the nodes to ground, or both through large resistors. The model does not link the potential of the DC side to that of the AC side.
- Anything can feed the DC side. For a solar array use a source of your own that a [control](control.md) sets.

The bridge starts when the DC voltage reaches the peak of the voltage between two phases.

## Read the results

| Name | Meaning |
| --- | --- |
| `run.i("B")` | Current out of the battery at `plus`, positive while it discharges |
| `run.signals["B.soc"]` | State of charge from 0 to 1 |
| `run.i("BESS.dc")` | Current into the inverter at `plus` |
| `run.signals["BESS.e"]` | Voltage of the bridge between two phases (RMS) |
| `run.signals["BESS.m"]` | Share that this voltage has of the largest possible one |

The other signals of the inverter are the [same as before](grid_following.md#read-the-results). In steady state `BESS.m` stays at or below 0.98. A run stops with an error if the battery is empty or full. A control can read `now.signal("B.soc")` and stop the current before.

## A DC side can become unstable

The controls keep the power of the inverter constant. When the DC voltage falls, its current rises and pulls the voltage down further. Such a load [acts like a negative resistance](https://arxiv.org/pdf/1803.01918). With the inductance $L$ and the resistance $R$ between the battery and the capacitor $C$, a small oscillation at the voltage $V$ and the power $P$ grows with the rate

$$
\sigma = \frac{1}{2}\left(\frac{P}{C V^2} - \frac{R}{L}\right).
$$

Here a battery with 11 mΩ feeds a capacitor of only 5 mF through a cable of 100 µH. The oscillation has 224 Hz.

| Power | Exact growth rate | Run at 50 µs | Run at 20 µs |
| --- | --- | --- | --- |
| 100 kW | -37.4 1/s | -37.5 1/s | -37.5 1/s |
| 400 kW | 15.5 1/s | 15.5 1/s | 15.5 1/s |
| 700 kW | 69.9 1/s | 70.0 1/s | 70.0 1/s |

A positive rate means that the oscillation grows. A larger capacitor or a shorter cable helps.

## Choose the time step

The [validation script](../examples/validate_battery.py) solves the same plant as differential equations, without a fixed time step. These are the largest errors of the simulation in two runs. In the first a small battery falls from 25 % to 7 % of its charge while two phases of the grid rise by 12 %, so the DC voltage limits the bridge. In the second the terminals of the inverter are shorted for 50 ms.

| Time step | Current, almost empty | DC voltage, almost empty | Current, short circuit | DC voltage, short circuit |
| --- | --- | --- | --- | --- |
| 50 µs | 0.71 A | 0.37 V | 41 A | 5.8 V |
| 20 µs | 0.054 A | 0.060 V | 9.3 A | 0.66 V |
| 10 µs | 0.015 A | 0.015 V | 2.6 A | 0.13 V |
| 5 µs | 0.012 A | 0.0037 V | 0.72 A | 0.045 V |
| Largest value | 1.39 kA | 840 V | 7.12 kA | 925 V |

A step of 50 µs is enough for most runs. While the DC voltage limits the bridge, the inductor of the filter and the capacitors at the terminals act on each other from one sample to the next. So do not use steps above 100 µs there. At 400 µs both runs above become unstable.

## The model

**Battery.** The current $i$ takes charge out of the capacity $Q$. The open-circuit voltage $u$ follows the state of charge $s$, and every RC pair adds a voltage $v_k$ of its own:

$$
\frac{ds}{dt} = -\frac{i}{Q},\qquad
v = u(s) - R i - \sum_k v_k,\qquad
C_k \frac{dv_k}{dt} = i - \frac{v_k}{R_k} .
$$

A voltage source with the resistance $R$ and the RC pairs stand in the network. After every sample the simulation counts the charge with the trapezoidal rule, extrapolates it by one step and sets the source for the next sample.

**Power.** The DC side gives the power of the bridge. With its voltage $e$ and the current $i$ of the filter inductor as [space vectors](grid_following.md#the-model)

$$
v_{dc} i_{dc} = \tfrac{3}{2} \mathrm{Re}(e i^*) .
$$

So the losses are those of the filter. Switching losses are left out.

**Largest voltage.** The peak value of a phase is at most $\hat e = v_{dc}/\sqrt 3$. If the current controllers ask for more, the bridge gives $\hat e$ in the same direction. The difference between both voltages goes back to the integral parts of the controllers, so they do not wind up. This is known as [back-calculation](https://web.mit.edu/kirtley/binlustuff/literature/other%20people's%20thesis/CTH_Pettersson_doublyfed_PhD.pdf) (section 4.1.6). With the inductance $L$ and the time constant $\tau$ of the current control the inductor then obeys

$$
\tau \frac{di}{dt} = i^* + \frac{\tau}{L}(e_\mathrm{given} - e_\mathrm{wanted}) - i ,
$$

where $i^\ast$ is the current reference. The current still follows like a first-order lag, only behind a reference that the bridge can reach.

**Reactive power gives way.** In steady state the current $i^\ast$ takes the bridge voltage $\bar v + (R + j\omega_0 L) i^\ast$, with the filtered voltage $\bar v$ at the terminals. If its magnitude exceeds $0.98 \hat e$, the reactive part of $i^\ast$ changes just as far as necessary. The remaining 2 % are for the current controllers. Without this rule the active power would fall, although it hardly changes the voltage that the bridge needs.

**No delay between both sides.** The current now depends on the voltages at the same instant. So the simulation carries it from sample to sample with the measured voltages. The sources in the network get a prediction from voltages extrapolated to the next sample. If the network changes within a step, the voltages jump, and the start of that step moves behind the jump. The DC source pays back the charge that its predictions missed. The result stays second order in the time step, also through short circuits.

## Checks

The reference writes the plant as fifteen differential equations: the eleven of the [inverter](grid_following.md#checks) and those of the battery, its RC pair, the cable and the capacitor. SciPy solves them with a tolerance of 1e-11. It shares no code with the model. The [recorded results](../benchmarks/battery.csv) hold every time step, also for the battery current, the state of charge and the bridge voltage. The [growth rates](../benchmarks/battery_stability.csv) of the DC side come from the roots of its quadratic equation.

The [tests](../tests/test_battery.py) also run

- a battery alone with a constant current and with a resistor, which have closed forms,
- a battery behind a stiff voltage, where the inverter acts as if it had no DC side,
- the balance of power between the battery, the terminals and the losses,
- the reactive power that phasors allow at a low DC voltage,
- a DC voltage that rises after that of the grid,
- two inverters on one battery whose middle is grounded, and
- a control that stops the discharge in time.

To repeat the comparison, run

```sh
python -m pip install -e ".[test]"
python examples/validate_battery.py --out benchmark-run
```

## Against PSCAD

PSCAD/EMTDC 5.0.2 ran two cases with four time steps each. Both use the battery of its master library with a table of the open-circuit voltage at ten states of charge. The resistances and the RC pair are drawn outside of it.

In the first case a current source discharges a battery with 1.2 kA and then charges it with 0.6 kA. The second is the run with the almost empty battery from above. Only its start differs, and the voltage comes from this table. There 118 blocks of the master library form the controls and the DC side of the bridge. The exact solution shows how far each program is off. These are the largest errors at a 20 µs step:

| Case | Quantity | PSCAD | qtransient | Largest value |
| --- | --- | --- | --- | --- |
| Battery alone | DC voltage | 4.2 mV | 0.00011 mV | 748 V |
| Battery alone | State of charge | 0.00067 % | under 1e-10 % | 25 % |
| Storage | Phase current | 34 A | 0.055 A | 1.39 kA |
| Storage | Battery current | 27 A | 0.18 A | 1.20 kA |
| Storage | DC voltage | 1.7 V | 0.011 V | 747 V |

PSCAD's battery counts the charge one step late, and the control blocks [act one step late too](grid_following.md#against-pscad). So its errors shrink with the step: the phase current is off by 94 A at 50 µs, 34 A at 20 µs, 16 A at 10 µs and 8.0 A at 5 µs. Both programs approach the same solution.

In the second case the battery has its full voltage from the start, and the empty capacitor of the DC side first draws a large current. So the errors count from 40 ms on.

The [PSCAD output](../examples/pscad/results) is archived with [every error](../examples/pscad/pscad_battery_summary.csv), so the comparison runs without PSCAD:

```sh
python examples/pscad/compare_battery_with_pscad.py --out benchmark-run
```

The [script that drew the cases](../examples/pscad/run_battery_benchmark.py) runs on Windows with PSCAD 5 and its Python library `mhi.pscad`. It opens a PSCAD window of its own. Double-click `run_battery_benchmark.bat` to start it.

## Limits

- **Averaged bridge.** There is no switching ripple and no switching loss. The [PWM inverter](inverter.md) has switches.
- **No diodes.** When the DC voltage falls below the peak of the voltage between two phases, the diodes of a real bridge conduct. The model does not, so its result is not reliable there. Let a [control](control.md) disconnect the inverter first.
- **Fixed resistances.** They do not change with the state of charge or the temperature.
- **One battery for all cells.** There is no balancing, no ageing, no self-discharge and no battery management.
- **No protection.** Neither the battery nor the inverter trips. Connect them through switches and let a control open them.
- **No voltage tolerance.** Circuits with a battery run with every linear solver, also with a simulated [quantum solver](quantum_solvers.md), but without `accuracy`.
