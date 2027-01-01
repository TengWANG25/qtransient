# qtransient

qtransient simulates electromagnetic transients (EMT) and power flow in Python. Describe a circuit in a few lines, run it and read every voltage and current as a NumPy array. Controllers and relays are Python functions that act on the running circuit.

![Open-end voltages of a 230 kV line after energization](https://raw.githubusercontent.com/TengWANG25/qtransient/main/examples/first_simulation.png)

## Install

Use Python 3.10 or later. The package needs only NumPy and SciPy.

```bash
python -m pip install qtransient
```

From a source checkout run `python -m pip install .` instead.

## First simulation

Energize a 230 kV, 100 km line whose far end is open. The three breaker poles close together at the voltage peak of phase a.

```python
import qtransient as qt

def pi_section(net, start, end, r, l, c):
    net.add_resistor(f"R{start}", start, f"{start}m", r)
    net.add_inductor(f"L{start}", f"{start}m", end, l)
    net.add_capacitor(f"C{start}s", start, "0", c / 2)
    net.add_capacitor(f"C{start}r", end, "0", c / 2)

peak = 230e3 * (2 / 3) ** 0.5  # V, phase to ground
net = qt.Circuit("line energization")
for phase, angle in zip("abc", (90, -30, 210)):
    source = qt.sine(peak, 60, angle)
    net.add_voltage_source(f"V{phase}", f"s{phase}", "0", source, r_series=3.8)
    net.add_inductor(f"Ls{phase}", f"s{phase}", f"{phase}0", 0.1)
    for k in range(10):  # ten sections of 10 km
        pi_section(net, f"{phase}{k}", f"{phase}{k + 1}", 0.5, 12.945e-3, 89e-9)

run = qt.simulate(net, dt=10e-6, t_end=50e-3)
for phase in "abc":
    print(phase, round(abs(run.v(f"{phase}10")).max() / peak, 2), "pu")
```

```text
a 2.31 pu
b 1.55 pu
c 1.59 pu
```

The open end of phase a reaches 2.31 times the peak of the source voltage. The [script behind the figure](https://github.com/TengWANG25/qtransient/blob/main/examples/first_simulation.py) names the source of the line data.

## What it simulates

- Transients in fixed linear circuits, with [results that match PSCAD/EMTDC](https://github.com/TengWANG25/qtransient/blob/main/docs/pscad.md) on two test circuits
- [Events, controls and diodes](https://github.com/TengWANG25/qtransient/blob/main/docs/control.md): faults and breakers at set times, relays and converters with digital controllers
- A [start in steady state](https://github.com/TengWANG25/qtransient/blob/main/docs/steady_start.md) at the operating point of a power flow, so that a fault can come right away
- [Transmission lines](https://github.com/TengWANG25/qtransient/blob/main/docs/line.md) with travelling waves, for one conductor or three phases, with the same results as PSCAD's Bergeron model
- [Three-phase transformers](https://github.com/TengWANG25/qtransient/blob/main/docs/transformer.md) from their nameplate, in every vector group of wye and delta windings, with the same results as PSCAD's classical model in seven of them
- [Diode rectifiers](https://github.com/TengWANG25/qtransient/blob/main/docs/rectifier.md) for one or three phases, checked against exact solutions and PSCAD
- [Grid-following inverters](https://github.com/TengWANG25/qtransient/blob/main/docs/grid_following.md) with an averaged bridge, a phase-locked loop and a current limit, checked against exact solutions and PSCAD
- [Grid-forming inverters](https://github.com/TengWANG25/qtransient/blob/main/docs/grid_forming.md) that supply an island or share a load, with droops and a current limit, checked against exact solutions and PSCAD
- [Battery storage](https://github.com/TengWANG25/qtransient/blob/main/docs/battery.md) with its state of charge, on the DC side of an inverter, checked against exact solutions and PSCAD
- [Induction motors](https://github.com/TengWANG25/qtransient/blob/main/docs/induction_motor.md) with one or two cages, their shaft and load, checked against exact solutions and PSCAD
- [Single-phase motors](https://github.com/TengWANG25/qtransient/blob/main/docs/single_phase_motor.md) of air conditioners, which can stall after a fault and delay the recovery of the voltage, checked against exact solutions
- [Composite loads](https://github.com/TengWANG25/qtransient/blob/main/docs/composite_load.md) of WECC with motors, air conditioners, electronics and static load, also from PSS/E files, checked against exact solutions and a phasor model
- [Data centers](https://github.com/TengWANG25/qtransient/blob/main/docs/data_center.md) whose power supplies change to their batteries in a voltage dip and return later, with the logic of the standard models PERC1 and PERC2 and with a diode bridge for the drives of their cooling, checked against exact solutions, a phasor model and PSCAD
- [Synchronous generators](https://github.com/TengWANG25/qtransient/blob/main/docs/synchronous_generator.md) with their exciter, governor, turbine and stabilizer, checked against exact solutions and PSCAD
- [User-defined models](https://github.com/TengWANG25/qtransient/blob/main/docs/models.md): write the equations of a surge arrester or a load in Python, and the simulation solves them together with the network
- A ready-made [three-phase PWM inverter](https://github.com/TengWANG25/qtransient/blob/main/docs/inverter.md) and a synchronous buck converter
- AC and DC [power flow](https://github.com/TengWANG25/qtransient/blob/main/docs/power_flow.md), with cases from MATPOWER and [PSS/E files](https://github.com/TengWANG25/qtransient/blob/main/docs/psse.md)
- [Faults in a known grid](https://github.com/TengWANG25/qtransient/blob/main/docs/case_to_circuit.md): a power flow case becomes a circuit with three phases that starts at its operating point, with generators from a [DYR file of PSS/E](https://github.com/TengWANG25/qtransient/blob/main/docs/psse.md#read-dynamic-data)

It has no transformers with saturation, thyristor bridges or frequency-dependent lines yet. The [project page](https://github.com/TengWANG25/qtransient#what-it-cannot-do-yet) lists all limits.

## Quantum solver research

The linear solver can be exchanged. qtransient also simulates the Harrow, Hassidim and Lloyd (HHL) algorithm, a variational quantum linear solver (VQLS) and the [QSVT solver of NWQLib](https://github.com/TengWANG25/qtransient/blob/main/docs/qsvt.md). They work for circuits without switching or diodes, also with user-defined models. In a fixed linear circuit a voltage tolerance limits the error that they add. All quantum runs are simulated on a classical computer. No study here shows a speedup. To test a solver of your own, run it on [14 linear systems](https://github.com/TengWANG25/qtransient/blob/main/docs/linear_systems.md) from EMT and power flow runs with `qt.score`. Building circuits needs Qiskit, which `python -m pip install "qtransient[quantum]"` adds. See the [research guide](https://github.com/TengWANG25/qtransient/blob/main/docs/quantum_solvers.md).

## Links

[Documentation](https://tengwang25.github.io/qtransient/) · [Source](https://github.com/TengWANG25/qtransient) · [Changelog](https://github.com/TengWANG25/qtransient/blob/main/CHANGELOG.md) · [Issues](https://github.com/TengWANG25/qtransient/issues) · [MIT license](https://github.com/TengWANG25/qtransient/blob/main/LICENSE)
