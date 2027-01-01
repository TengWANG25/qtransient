# Diode rectifiers

`add_rectifier` puts a bridge of diodes between three phases, or the two wires of a single phase, and a DC side. The simulation finds the instants at which each diode turns on and off. The interface is experimental and can still change.

## A first rectifier

A 480 V supply feeds a smoothing capacitor and a load of 1.6 Ω.

```python
import qtransient as qt

net = qt.Circuit("rectifier")
for phase, angle in zip("abc", (0, -120, 120)):
    net.add_voltage_source(f"V{phase}", f"grid {phase}", "0", qt.sine(480 * (2 / 3)**0.5, 60, angle))
    net.add_inductor(f"L{phase}", f"grid {phase}", phase, 100e-6)
net.add_rectifier("R1", ["a", "b", "c"], "plus", "minus", forward_v=1)
net.add_capacitor("C", "plus", "minus", 5e-3)
net.add_resistor("load", "plus", "minus", 1.6)

run = qt.simulate(net, dt=20e-6, t_end=0.1)
cycle = run.t > 0.1 - 1 / 60
volts, amps = run.vdiff("plus", "minus")[cycle], run.i("R1.a")[cycle]
print(round(volts.mean(), 1), "V on the DC side, ripple", round(volts.max() - volts.min(), 1), "V")
print(round((amps**2).mean()**0.5), "A RMS in phase a, peak", round(abs(amps).max()), "A")
```

```text
628.9 V on the DC side, ripple 28.5 V
333 A RMS in phase a, peak 541 A
```

Include the source inductance of each phase. It determines how fast the current commutates from one phase to the next. The DC side needs no ground, because the leakage resistances of the diodes define its voltage to ground.

## A drive during a voltage sag

A 1 MVA transformer feeds a motor drive that takes a constant 500 kW. A three-phase fault on another feeder pulls the voltage in front of the drive down from 474 V to 352 V for about five cycles.

![Voltages, DC voltage and line currents before, during and after the sag](../examples/rectifier_sag.png)

For 4.7 ms the rectifier draws no current. The capacitor alone supplies the drive, and its voltage falls to 505 V, as its stored energy predicts. Then the rectifier draws 894 A RMS instead of 662 A for the same power. When the voltage returns, the capacitor recharges with a peak of 3.0 kA, three times the peak before the sag. Such peaks [stress the rectifier of a drive](https://core.ac.uk/download/55826264.pdf).

The drive is a current source that a [control](control.md) sets after every sample to the power divided by the DC voltage. An empty capacitor acts like a short circuit, so the [script behind the figure](../examples/rectifier_sag.py) charges it through a resistor first.

## The arguments

| Argument | Meaning |
| --- | --- |
| `ac` | Three nodes for phases a, b and c, or two for the wires of a single phase |
| `plus`, `minus` | Nodes of the DC side. One of them can be ground |
| `on_ohm` | Resistance of a conducting diode. Default 1 mΩ |
| `off_ohm` | Leakage resistance of a diode. Default 1 MΩ |
| `forward_v` | Forward voltage of a diode. Default 0 |
| `snubber_ohm`, `snubber_f` | Resistor and capacitor in series across each diode. Default none, because the solver does not need them |

Ground `plus` or `minus` only if the AC side is isolated from ground, for example behind a delta winding. With a grounded neutral on the AC side the diodes would short the phases to ground.

## Read the currents

| Name | Current |
| --- | --- |
| `R1.a`, `R1.b`, `R1.c` | Into the AC terminals. A single phase has a and b |
| `R1.dc` | Out of `plus` |
| `R1.a+` | Through the diode from phase a to `plus` |
| `R1.a-` | Through the diode from `minus` to phase a |

The first two rows include the snubbers. A control reads the same names with `now.i`, and `now.closed("R1.a+")` tells whether a diode conducts. `run.events` lists every instant at which a diode turns on or off.

## Twelve-pulse rectifier

Two bridges behind a wye and a delta winding draw currents that are 30 degrees apart. In the sum the [fifth and seventh harmonics cancel](https://images.eaton.com/us/en-us/products/controls-drives-automation-sensors/harmonics/harmonics-faq-video-library/how-can-i-eliminate-or-cancel-harmonics-with-phase-shifting-tran.html).

```python
import numpy as np
import qtransient as qt

high = ["high a", "high b", "high c"]
net = qt.Circuit("twelve pulses")
for node, angle in zip(high, (0, -120, 120)):
    net.add_voltage_source(f"V {node}", node, "0", qt.sine(13.8e3 * (2 / 3)**0.5, 60, angle), r_series=0.1)
for name, group, plus, minus in (("1", "Yy0", "plus", "0"), ("2", "Yd1", "0", "minus")):
    low = [f"low {phase}{name}" for phase in "abc"]
    net.add_transformer(f"T{name}", high, low, group, rated_va=500e3, hv_v=13.8e3, lv_v=480,
                        frequency_hz=60, reactance_pu=0.05)
    net.add_rectifier(f"R{name}", low, plus, minus)
net.add_inductor("choke", "plus", "dc", 1e-3)
net.add_resistor("load", "dc", "minus", 2)

run = qt.simulate(net, dt=1 / 60 / 1000, t_end=0.2)
for title, amps in (("One bridge:", run.i("R1.a")), ("Both:", run.i("V high a"))):
    share = abs(np.fft.rfft(amps[-1000:]))  # over the last cycle
    print(title, *(f"{100 * share[n] / share[1]:.1f}" for n in (5, 7, 11, 13)))
```

```text
One bridge: 18.9 12.8 7.0 4.8
Both: 0.0 0.0 7.0 4.8
```

The numbers are the harmonics of order 5, 7, 11 and 13 in percent of the fundamental. The bridges are in series and their common node is grounded. Without this ground the voltages behind the two isolated windings would be undefined, and the simulation would stop with an error.

## Choose the time step

The [validation script](../examples/validate_rectifier.py) compares two circuits with solutions that have no time step. The largest errors are

| Time step | Line current at a constant DC current | Overlap angle | Line current through a sag | DC voltage through a sag |
| --- | --- | --- | --- | --- |
| 50 µs | 0.012 A | 0.0068° | 0.44 A | 0.057 V |
| 20 µs | 0.0018 A | 0.0013° | 0.17 A | 0.013 V |
| 10 µs | 0.0004 A | 0.0003° | 0.11 A | 0.0083 V |
| 5 µs | 0.00007 A | 0.00004° | 0.034 A | 0.0028 V |
| Largest value | 400 A | 17.1° | 2.40 kA | 875 V |

At 50 µs every error is below 0.05 % of the largest value. The method is second order. When the fault ends, the voltage returns with a time constant of 35 µs, so the errors through the sag fall at this rate only when the step is much shorter than that.

## The model

Each AC terminal has two diodes, one to `plus` and one from `minus`. Each diode has the [characteristic of `add_diode`](control.md#diodes). The guide to controls also explains [how the loop finds the instants](control.md#how-a-change-is-computed) and carries on after them.

Take a constant DC current $I$, an inductance $L$ per phase and the peak $\hat V$ of the voltage from phase to neutral. While the current commutates from one phase to the next, the diodes of both conduct, and the voltage between the two phases drives the commutation through both inductances. It takes the overlap angle $\mu$ and lowers the mean DC voltage $V_d$ ([lecture slides](https://ocw.tudelft.nl/wp-content/uploads/4._Diode_Rectifiers.pdf), 21 to 24):

$$
\cos\mu = 1 - \frac{2\omega L I}{\sqrt 3 \hat V},\qquad
V_d = \frac{3\sqrt 3}{\pi}\hat V - \frac{3}{\pi}\omega L I .
$$

The line current then has a closed form, to which the table above refers.

## Checks

In the second circuit of the table a fault pulls a 480 V bus down at 20 ms. From 35 ms on each phase of the fault ends at the next zero of its current. The rectifier on this bus feeds a load through a choke and a capacitor. The exact solution carries inductor currents and capacitor voltages from one switching instant to the next with matrix exponentials and finds the instants as roots. It shares no code with the package. The [recorded results](../benchmarks/rectifier.csv) hold every time step.

The [tests](../tests/test_rectifier.py) also run

- the mean voltage at a constant DC current, which follows the formula above,
- bridges with and without snubbers, which give the same samples as diodes placed one by one,
- the currents at the terminals, which obey Kirchhoff's current law,
- a twelve-pulse rectifier, whose fifth and seventh harmonics cancel, and
- a grounded DC side behind an isolated winding.

To repeat the comparison with the exact solutions, run

```sh
python -m pip install -e ".[test]"
python examples/validate_rectifier.py --out benchmark-run
```

## Against PSCAD

PSCAD/EMTDC 5.0.2 ran six circuits with its [power electronic switch](https://www.pscad.com/webhelp/Master_Library_Models/HVDC_and_FACTS/PE_Switch/peswitch.htm) as a diode, each with four time steps. The sources grow from zero within 5 ms, so nothing jumps at the start.

The two programs do not give the same samples here. Both find the instants between two samples, but they carry on in different ways. PSCAD [takes a whole step from there and interpolates back to its time grid](https://www.pscad.com/webhelp/EMTDC/Advanced_Features/interpolation_and_switching.htm). qtransient [damps the rest of the step](control.md#how-a-change-is-computed). The exact solution of each circuit shows how far each program is off. These are the largest errors at a 20 µs step, over samples every 100 µs.

| Circuit | Line current, PSCAD | Line current, qtransient | DC voltage, PSCAD | DC voltage, qtransient |
| --- | --- | --- | --- | --- |
| Resistor on the DC side | 0.28 A | 0.037 A of 421 A | 0.45 V | 0.059 V of 673 V |
| Capacitor and resistor | 0.44 A | 0.072 A of 1.24 kA | 0.063 V | 0.014 V of 676 V |
| The same behind a choke, diodes with 1 V | 0.27 A | 0.042 A of 1.36 kA | 0.050 V | 0.013 V of 824 V |
| Capacitor, with PSCAD's default snubbers | 0.44 A | 0.072 A of 1.24 kA | 0.063 V | 0.014 V of 676 V |
| Single phase with a capacitor | 0.062 A | 0.062 A of 1.54 kA | 0.013 V | 0.0086 V of 474 V |
| Behind a 13.8 kV/480 V transformer | 0.074 A | 0.017 A of 204 A | 0.075 V | 0.017 V of 686 V |

At this step the two programs are at most 0.45 A and 0.45 V apart. The picture is the same from 10 ms on, when all sources have reached their full voltage. Both programs approach the exact solution. At 5 µs the largest errors of all six circuits are 0.027 A and 0.024 V in PSCAD, and 0.0045 A and 0.0039 V in qtransient.

The data of PSCAD's diode convert as follows.

| PSCAD | `add_rectifier` |
| --- | --- |
| Thyristor ON Resistance, Thyristor OFF Resistance | `on_ohm`, `off_ohm` |
| Forward Voltage Drop, in kV | `forward_v`, in V |
| Snubber Resistance, Snubber Capacitance | `snubber_ohm`, `snubber_f`, in Ω and F |

The [PSCAD output](../examples/pscad/results) is archived with [every error](../examples/pscad/pscad_rectifier_summary.csv), so the comparison runs without PSCAD:

```sh
python examples/pscad/compare_rectifier_with_pscad.py --out benchmark-run
```

The [script that built the cases](../examples/pscad/run_rectifier_benchmark.py) runs on Windows with PSCAD 5 and its Python library `mhi.pscad`. It opens a PSCAD window of its own. Double-click `run_rectifier_benchmark.bat` to start it.

## Limits

- **Diodes only.** There are no thyristors with a firing angle.
- **Ideal diodes.** They have no switching losses and no reverse recovery.
- **Empty capacitor.** No diode conducts before a run, so the capacitor is empty at its start, also with [`start="steady"`](steady_start.md). Charge it through a resistor or let the sources grow from zero.
- **Default solver.** Circuits with diodes need the default solver, without a voltage tolerance and without `start="pscad"`.
- **Short conduction.** A diode that would conduct for less than a time step can be missed.
