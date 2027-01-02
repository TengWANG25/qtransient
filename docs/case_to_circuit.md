# From a power flow case to a circuit

`powerflow.to_circuit` turns a power flow case, for example from a PSS/E or MATPOWER file, into a circuit with three phases. With `start="steady"` a run begins at the operating point of the power flow. So you can study a fault in a known grid without building it element by element. The function needs version 1.0.0rc8 or later. It is experimental and can still change.

## A fault in the IEEE 39-bus system

The case comes from PYPOWER (`python -m pip install pypower`). At 20 ms phase a of the line from bus 16 to bus 17 touches ground, right behind the breaker at bus 16. The breakers at both ends get the command to open 80 ms later, and each pole waits for a current zero. The option [`at_current_zero`](control.md#plan-a-breaker-operation) needs version 1.0.0rc16 or later.

```python
from pypower.api import case39

import qtransient as qt
from qtransient import powerflow as pf

case = pf.from_ppc(case39(), "IEEE 39-bus")
net = pf.to_circuit(case, frequency_hz=60, breakers=["line 16-17"])
net.add_switch("fault", "line 16-17.start.a", "0", on_ohm=0.1, closed=False)

events = [qt.SwitchEvent(0.02, "fault", True)]
for pole in ("start.a", "start.b", "start.c", "end.a", "end.b", "end.c"):
    events.append(qt.SwitchEvent(0.1, f"breaker line 16-17.{pole}", False, at_current_zero=True))

run = qt.simulate(net, dt=50e-6, t_end=0.15, start="steady", events=events)
amps = abs(run.i("breaker line 16-17.start.a")) / 1e3
print(f"phase a: up to {amps[run.t < 0.02].max():.2f} kA before the fault and {amps.max():.1f} kA after it")
print(f"the last pole opens at {1e3 * run.events[-1].time_s:.1f} ms")
```

```text
phase a: up to 0.52 kA before the fault and 16.2 kA after it
the last pole opens at 105.8 ms
```

For your own grid, `pf.load_psse_raw("grid.raw")` reads a [PSS/E file](psse.md#read-a-psse-file) and `pf.load_matpower("grid.m")` a MATPOWER file. A PSS/E file also has the rated frequency, so you can leave out `frequency_hz`.

### Names

`print(net.summary())` lists all elements with their data. Their names contain the numbers of the buses:

| Name | What it is |
| --- | --- |
| `16a`, `16b`, `16c` | The nodes of bus 16 |
| `line 16-17`, `transformer 2-30` | Branches, with the buses in the order of the case |
| `load 16`, `shunt 9`, `generator 30` | Elements at a bus |
| `line 7-8 2`, `generator 15 3` | The second of several parallel lines, the third generator at a bus |
| `line 16-17.start.a`, `transformer 2-30.hv.a`, `load 16.a` | Currents in `run.i`. They count into the element, and those of generators into the network |
| `breaker line 16-17.start.a` | A pole of a breaker. The node behind it is `line 16-17.start.a`. A line without capacitance also gets a large resistance to ground there, so that the breakers at both ends can open |

## Generators

By default every generator is a voltage source behind an impedance. [E-TRAN](https://www.ipstconf.org/papers/Proc_IPST2003/03IPST01-04.pdf), which translates PSS/E files for PSCAD, does the same unless it gets other models. The frequency of such a source never changes. If the speed of the machines matters, choose other models:

| Option | Generators |
| --- | --- |
| `dynamics=pf.load_psse_dyr("grid.dyr")` | All have the machines, exciters, governors and stabilizers of a [DYR file of PSS/E](psse.md#read-dynamic-data). `machines` and `inverters` can replace the data of some. This option needs version 1.0.0rc9 or later |
| `machines="typical"` | All are [synchronous generators](synchronous_generator.md) with typical data, an exciter `SEXS` and a governor `TGOV1` |
| `machines={30: {"inertia_s": 4.2}, 31: {}}` | Only those at buses 30 and 31 are. The data replace typical ones |
| `inverters=[37, 38]` | Those at buses 37 and 38 are [grid-following inverters](grid_following.md) that keep their power. This also works together with `machines="typical"` |
| `source_z_pu=0.01+0.25j` | Impedance of the voltage sources in per unit of the rating. By default it is that of the PSS/E file, or 0.002 + 0.2j if there is none |

The typical data are those of the two-area system of Kundur's book, which a [report of the IEEE PES Task Force](https://cloudpss.github.io/docs/assets/files/IEEE%20PES%20Task%20Force%20on%20Benchmark%20Systems%20for%20Stability%20Controls-816d8b5dc81ddc82a4d43bef30d9d553.pdf) repeats. They belong to a turbine generator with an inertia constant of 6.5 s. The rating of a generator is the largest of its base power `MBASE`, its limit `PMAX` if that is below 9999 MW, and the apparent power that it delivers. Generators at one bus share the reactive power in proportion to their ratings.

In a part of the network without a voltage source, the generator at the reference bus gives what the others leave, as in the power flow.

This [example](../examples/ieee39_fault.py) runs the IEEE 39-bus system with ten typical machines. All three phases of the line from bus 16 to bus 17 touch ground, and the breakers open 80 ms later.

![Voltages at bus 16, currents into the line and frequency of the generators](../examples/ieee39_fault.png)

The circles are results of [ANDES](https://github.com/curent/andes), which calculates with phasors ([check](#against-andes)).

## Loads

By default a load is an impedance that takes the power of the case at the voltage of the power flow. Its power falls with the square of the voltage. A real load behaves differently after a fault: motors slow down or stall, electronics switch off, and the voltage can stay low for many seconds. With the option `loads` a load becomes the [composite load model of WECC](composite_load.md) with its motors, air conditioners, electronic and static load, or a [data center](data_center.md) that changes to its batteries in a voltage dip. Composite loads need version 1.0.0rc12 or later, and data centers 1.0.0rc13.

| Option | Loads |
| --- | --- |
| `loads=qt.CMLD()` | Every load that takes active power has these data. Only a load whose reactive power is larger than the active one stays an impedance, and a warning names it |
| `loads={16: qt.CMLD(fmd=0.4), 20: qt.DataCenter()}` | The load at bus 16 is a composite load, and that at bus 20 a data center |
| `loads={(16, "DC"): qt.DataCenter()}` | Only the load with the ID `DC` at bus 16. A case from a RAW file has such IDs, and `case.with_load(16, p_mw=500, ident="DC")` adds a load to any case |
| `dynamics=pf.load_psse_dyr("grid.dyr")` | Those for which the file has a [record of a composite load](psse.md#composite-loads). `loads` can replace the data of some buses, also with `None` for an impedance |

Two examples show what the same fault does with [composite loads](composite_load.md#loads-of-a-grid) and with [data centers](data_center.md#data-centers-in-a-grid).

## Put your own device into the grid

`leave_out` names elements that the circuit does not get. The power flow still contains them. Here a factory with rectifiers of its own replaces the load at bus 16. It takes the same power through them, so the run begins at the same operating point. At 100 ms it disconnects.

```python
from pypower.api import case39

import qtransient as qt
from qtransient import powerflow as pf

case = pf.from_ppc(case39(), "IEEE 39-bus")
net = pf.to_circuit(case, frequency_hz=60, machines="typical", leave_out=["load 16"])
net.add_grid_following_inverter("factory", ["16a", "16b", "16c"], rated_va=400e6, rated_v=345e3,
                                frequency_hz=60, p_w=-329e6, q_var=-32.3e6)

def protection(now):
    if now.t >= 0.1:
        now.set("factory.p", 0)

run = qt.simulate(net, dt=50e-6, t_end=0.35, start="steady", control=protection)
hertz = run.signals["generator 35.rpm"] / 60
print(f"{-run.signals['factory.p'][0] / 1e6:.0f} MW at {run.signals['factory.v'][0] / 1e3:.1f} kV")
print(f"generator 35: {hertz[0]:.3f} Hz, and {hertz[-1]:.3f} Hz a quarter of a second after the factory has left")
```

```text
329 MW at 356.2 kV
generator 35: 60.000 Hz, and 60.058 Hz a quarter of a second after the factory has left
```

You can do the same with a generator, a line or a transformer. If you leave out the generator at the reference bus, your device has to set the frequency there, for example a [grid-forming inverter](grid_forming.md).

## What the circuit contains

| In the case | In the circuit |
| --- | --- |
| Line on which a wave needs at least 50 µs from one end to the other, which is about 15 km | [Line with travelling waves](line.md). The time step must not be longer than this time. `waves_from_s` changes the limit, and `waves_from_s=None` makes all lines pi sections |
| Shorter line | Pi section with coupled phases |
| Line with a negative reactance | Series capacitor |
| Transformer | [Transformer](transformer.md) with the vector group YNyn0. `groups={"transformer 2-30": "YNd1"}` sets another one |
| Transformer that shifts the phase | Grounded wyes whose coupling turns the voltages by this angle |
| Transformer with three windings | Three transformers that meet at a bus, as in the case. If one of them has a negative impedance, one transformer with three windings. Its name has the number of this bus, for example `transformer 1001` |
| Load | Resistor with an inductor or a capacitor from each phase to ground. They take the power of the case at the voltage of the power flow. Or a [composite load or a data center](#loads) with this power |
| Load with a negative active power | [Grid-following inverter](grid_following.md) that delivers this power |
| Shunt, charging of a transformer | Capacitor or inductor, and a resistor, from each phase to ground |
| Branch or generator out of service, bus of type 4 | Nothing |

With `groups` the angles of the power flow turn by what the vector groups add, for example by 30 degrees at the generators behind YNd1 transformers.

**What counts as a transformer.** A branch is a transformer if the base voltages at its ends differ, if it shifts the phase, or if its ratio is neither 0 nor 1. A ratio of 1 also makes it a transformer if it has no charging. Some MATPOWER cases give the transformers of the generators a ratio of 0 and equal voltages, such as the IEEE 9-bus case. They become lines. Set their ratio to 1 in the case to change this.

**What a power flow case does not know.** It has data for the positive sequence at one frequency only. Check these three assumptions before you rely on results for ground faults:

- **Lines in the zero sequence.** By default their resistance and inductance are 3 times those of the positive sequence, and their capacitance is 0.6 times. `zero_sequence=(7.3, 2.7, 0.69)` would fit the 230 kV line of the [line guide](line.md#a-first-line).
- **Connections of the transformers.** YNyn0 also passes the zero sequence. A delta winding blocks it. An inverter behind a delta winding has no path to ground, so [add small capacitors to ground](transformer.md#disconnect-a-delta-side) at its bus.
- **Data of the machines.** The neutral of a typical machine is grounded.

Two cases need more data. If buses have no base voltage, as in the IEEE 14-bus and 57-bus cases, give it with `base_kv`. If you already have a solution of the power flow, pass it as `flow`.

## How it works

**Lines.** A case describes a line by a pi section, which holds at the rated frequency. For travelling waves the function looks for a resistance, an inductance and a capacitance with which the [line model](line.md) has the same series impedance and the same charging at this frequency. Only a tiny conductance remains, because the charging current of a line also flows through its resistance. It moves the voltages by some 1e-5 per unit ([check](#against-the-power-flow)).

A case does not have the lengths of the lines either. The summary shows the length on which waves with 98 % of the speed of light would need the same time.

**Pi sections.** Coupled inductors and capacitors give a line the right reactances in both sequences. Its resistance is that of the positive sequence in both.

**Phase shifts.** Three coils on each side share three cores. With the angle $\varphi$ the coupling of the coils is

$$
M(\varphi) = \cos\varphi\ I + \frac{\sin\varphi}{\sqrt 3} \begin{pmatrix} 0 & -1 & 1 \cr 1 & 0 & -1 \cr -1 & 1 & 0 \end{pmatrix} + \frac{1 - \cos\varphi}{3} \begin{pmatrix} 1 & 1 & 1 \cr 1 & 1 & 1 \cr 1 & 1 & 1 \end{pmatrix} .
$$

It turns the positive sequence ahead by $\varphi$ and the negative sequence back, and it leaves the zero sequence as it is. $M$ is orthogonal, so it neither adds nor takes energy at any frequency.

**Three windings.** In the star equivalent of a transformer one branch often has a small negative reactance. There is no such coil, but three coupled coils with these pairs of leakage reactances exist as long as $x_1 x_2 + x_2 x_3 + x_3 x_1 > 0$. If one of the three resistances is negative too, the function sets it to zero and takes its size off the other two. The losses between this winding and each of the others then stay as they are, but those between the other two become a little smaller.

**The start.** `start="steady"` [solves the power flow of the circuit](steady_start.md#how-it-works) and shares no code with `newton_power_flow`. The circuit knows the voltages of your power flow, and the search begins there. This matters with many inverters. They deliver a given power, and loads are impedances, so the same network can have [other operating points](steady_start.md#limits).

## Checks

The [validation script](../examples/validate_case_to_circuit.py) makes the first three comparisons. The [recorded results](../benchmarks/case_to_circuit.csv) hold more time steps. They also have the voltage sources, whose largest difference is 2.1e-4 per unit.

### Against the power flow

The table has the largest difference of a bus voltage at t = 0 from the power flow, at a 50 µs step.

| Network | Generators | Typical machines | Machines and inverters in turn | Typical machines, all lines as pi sections |
| --- | --- | --- | --- | --- |
| IEEE 9-bus | 3 | 1.6e-5 per unit, 0.012 degrees | 1.6e-5 per unit, 0.013 degrees | 2.0e-6 per unit, 0.00020 degrees |
| IEEE 14-bus | 5 | 1.5e-5 per unit, 0.0019 degrees | 1.8e-5 per unit, 0.0019 degrees | 1.0e-6 per unit, 0.00050 degrees |
| IEEE 30-bus | 6 | 2.4e-5 per unit, 0.00062 degrees | 2.6e-5 per unit, 0.00055 degrees | 1.4e-7 per unit, 0.00014 degrees |
| IEEE 39-bus | 10 | 4.8e-5 per unit, 0.017 degrees | 5.4e-5 per unit, 0.015 degrees | 1.8e-6 per unit, 0.00060 degrees |
| IEEE 57-bus | 7 | 3.0e-5 per unit, 0.0035 degrees | 3.8e-5 per unit, 0.0031 degrees | 1.6e-6 per unit, 0.00069 degrees |
| IEEE 118-bus | 54 | 4.7e-5 per unit, 0.044 degrees | 5.5e-5 per unit, 0.043 degrees | 1.4e-6 per unit, 0.00069 degrees |
| IEEE 300-bus | 69 | 1.9e-4 per unit, 0.28 degrees | 1.9e-4 per unit, 0.28 degrees | 1.1e-5 per unit, 0.0013 degrees |

The differences shrink with the time step. At 5 µs they are at most 1.1e-6 per unit with pi sections. With travelling waves up to 7.8e-5 per unit remain, because of the conductance [above](#how-it-works).

### Against symmetrical components

This check covers the zero sequence too. The script calculates the fault current at each of the 39 buses of the IEEE 39-bus case from the arrays of the case alone, with matrices for the positive and the zero sequence. The run is in steady state with the fault.

| Bus with the largest relative difference | All three phases to ground | Phase a to ground |
| --- | --- | --- |
| 50 µs step | 1.0 A of 10.5 kA | 6.5 A of 8.76 kA |
| 20 µs step | 0.25 A of 11.1 kA | 0.19 A of 8.99 kA |
| 5 µs step | 0.03 A of 8.35 kA | 0.03 A of 7.72 kA |

In this check `waves_from_s` equals the step. At 50 µs some short lines are pi sections, whose resistance is too small in the zero sequence. The results with YNd1 transformers at the generators are as close.

### Without a disturbance

With typical machines the voltages of the 9-bus, 14-bus and 39-bus networks move by less than 3e-10 per unit in half a second, and the frequencies by less than 4e-10 Hz.

### Against ANDES

[ANDES](https://github.com/curent/andes) 2.0.0 runs the fault of the [figure](#generators) with the same data ([script](../examples/compare_andes_ieee39.py)). The script builds its system from the arrays of the case. The frequencies of the ten generators swing between 59.75 and 60.37 Hz. During the fault both programs differ by up to 0.048 Hz, and from then until the end at 3 s by up to 0.036 Hz. Half the time step changes the frequencies by at most 0.0002 Hz. As in the [two-area system](steady_start.md#against-andes), the models differ. ANDES neglects the transients of the stator, and with them the torque that the direct components of the fault currents cause.

### Other files

The script [check_raw_files.py](../examples/psse/check_raw_files.py) reads PSS/E files, solves them and starts a run from each. Of 145 public files, 118 start, among them networks with 179, 243 and 2,007 buses. The [PSS/E guide](psse.md#checks) has the results. To check your own file, run

```sh
python examples/psse/check_raw_files.py grid.raw
```

### Tests and scripts

The [tests](../tests/test_case_to_circuit.py) also compare the options with calculations by hand, among them phase shifts, transformers with three windings and generators that share a bus. To repeat the comparisons, run

```sh
python -m pip install -e ".[test]" pypower andes
python examples/validate_case_to_circuit.py --out benchmark-run
python examples/compare_andes_ieee39.py --out benchmark-run
```

## Large networks

By default a run keeps every voltage, current and signal, and each value needs 8 bytes at every step. For a long run or a large network, name the results that you need with `keep`. This option needs version 1.0.0rc11 or later.

```python
from pypower.api import case39

import qtransient as qt
from qtransient import powerflow as pf

case = pf.from_ppc(case39(), "IEEE 39-bus")
net = pf.to_circuit(case, frequency_hz=60, machines="typical")
run = qt.simulate(net, dt=50e-6, t_end=1, start="steady",
                  keep=["16?", "line 16-17.start", "*.rpm"])
print(", ".join([*run.nodes, *run.currents]))
print(len(run.signals), "signals, the first is", list(run.signals)[0])
```

```text
16a, 16b, 16c, line 16-17.start.a, line 16-17.start.b, line 16-17.start.c
10 signals, the first is generator 30.rpm
```

| Entry | What the run keeps |
| --- | --- |
| `"16a"` | The voltage of this node. In the same way you name an element or a signal |
| `"16?"` | The voltages at bus 16. `?` stands for one character |
| `"line 16-17.start"` | The three currents into this end of the line. A name also stands for everything that follows it after a dot, so `"generator 35"` means all currents and signals of this generator |
| `"*.rpm"` | The speeds of all generators. `*` stands for any number of characters |

These results need 2.6 MB for the second, and all results 105 MB. [Controls](control.md) can still read every voltage, current and signal, and what they record is kept in any case. If nothing has one of the names, the run stops before it begins.

The table has the median times on one thread of a cloud machine, for a 50 µs step. The start is that with typical machines.

| Network | Generators | Convert and start | One step with voltage sources | One step with typical machines | Memory for each second with all results |
| --- | --- | --- | --- | --- | --- |
| IEEE 39-bus | 10 | 0.03 s | 0.1 ms | 0.3 ms | 0.1 GB |
| IEEE 118-bus | 54 | 0.08 s | 0.3 ms | 0.5 ms | 0.4 GB |
| IEEE 300-bus | 69 | 0.2 s | 0.5 ms | 1.1 ms | 0.9 GB |
| [Synthetic grid of Texas](https://github.com/powsybl/powsybl-core/tree/c2a3c5e0ca8624cef9b7bd8bd0bfdf0356411397/psse/psse-model-test/src/main/resources/illinois/synthetic), 2,007 buses | 282 | 2.6 s | 3 ms | 15 ms | 6 GB |

## Limits

- **Loads are impedances unless you choose [composite loads or data centers](#loads).** For a load of another kind, leave it out and add an [inverter](grid_following.md), a [motor](induction_motor.md) or [your own model](models.md).
- **DC lines and FACTS devices** have no place in a power flow case. Add your own model for them.
- **Not every dynamic model exists.** The [reader for DYR files](psse.md#models-that-the-reader-does-not-know) names those that it does not know. MATPOWER files have no dynamic data, so there the data come from you or are typical.
- **Some branches cannot take part in a run over time.** Reduced networks have branches with a negative resistance, and some data of three windings fit no transformer. The function stops with an error that names them. Correct the case, or name them in `leave_out`.
- **Cores do not saturate,** and the data of a line do not depend on the frequency.
