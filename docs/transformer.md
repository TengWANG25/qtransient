# Three-phase transformers

`add_transformer` puts a three-phase transformer with two windings per phase between six nodes. It takes the numbers of the nameplate and a vector group such as `"Dyn11"`. The interface is experimental and can still change.

## A first transformer

A 2.5 MVA transformer feeds a 480 V switchboard from a 13.8 kV grid. Phase a of the switchboard touches ground at 33 ms. A relay reads the current in the transformer's neutral and trips the breaker.

```python
import qtransient as qt

net = qt.Circuit("480 V switchboard")
for phase, angle in zip("abc", (0, -120, 120)):
    net.add_voltage_source(f"V{phase}", f"grid {phase}", "0",
                           qt.sine(13.8e3 * (2 / 3)**0.5, 60, angle), r_series=0.05)
    net.add_inductor(f"L{phase}", f"grid {phase}", f"high {phase}", 1e-3)
    net.add_switch(f"breaker {phase}", f"low {phase}", f"board {phase}", on_ohm=1e-5)
    net.add_resistor(f"load {phase}", f"board {phase}", "0", 0.15)
net.add_transformer("T1", ["high a", "high b", "high c"], ["low a", "low b", "low c"], "Dyn1",
                    rated_va=2.5e6, hv_v=13.8e3, lv_v=480, frequency_hz=60,
                    reactance_pu=0.0575, resistance_pu=0.006)
net.add_switch("fault", "board a", "0", on_ohm=1e-3, closed=False)

seen = []
def relay(now):
    if not seen and abs(now.i("T1.lv.n")) > 1200:
        seen.append(now.t)
    if seen and now.t >= seen[0] + 50e-3:  # three cycles later
        for phase in "abc":
            now.trip(f"breaker {phase}")

run = qt.simulate(net, dt=20e-6, t_end=0.12, control=relay,
                  events=[qt.SwitchEvent(33e-3, "fault", True)])
print("Fault:", round(abs(run.i("fault")).max() / 1e3, 1), "kA")
for phase in "abc":
    print("Phase", phase, "at 13.8 kV:", round(abs(run.i(f"T1.hv.{phase}")).max()), "A")
```

```text
Fault: 89.4 kA
Phase a at 13.8 kV: 1777 A
Phase b at 13.8 kV: 91 A
Phase c at 13.8 kV: 1859 A
```

![Currents on both sides of the transformer before, during and after the fault](../examples/transformer_fault.png)

The delta winding turns the fault to ground into a fault between phases a and c. Phase b on the 13.8 kV side does not see it. The [script behind the figure](../examples/transformer_fault.py) also gives RMS values and the opening times.

## The arguments

| Argument | Meaning |
| --- | --- |
| `hv`, `lv` | Three node names each, for phases a, b and c. `hv` is the side with the higher voltage, also in a step-up transformer |
| `group` | Vector group, see below |
| `rated_va` | Rated power of all three phases together, in VA |
| `hv_v`, `lv_v` | Rated voltages between two phases, RMS |
| `frequency_hz` | Rated frequency, to which the reactances belong |
| `reactance_pu` | Leakage reactance of both windings together |
| `resistance_pu` | Winding resistance of both windings together. It equals the copper loss at rated current in per unit of `rated_va`. Default 0 |
| `magnetizing_pu` | Magnetizing current at rated voltage, in per unit of the rated current. Default 0.005 |
| `core_loss_pu` | Core loss at rated voltage, in per unit of `rated_va`. Default 0 |
| `hv_neutral`, `lv_neutral` | Node of a neutral that is brought out. Grounded by default |

A nameplate in percent divides by 100. Its impedance includes the resistance, so an impedance of 5.75 % with 0.6 % resistance leaves a reactance of 5.72 %. Transformers of 750 to 3750 kVA for less than 700 V usually have [5.75 %](https://www.smu.edu/-/media/site/businessfinance/facilitiesmanagementsustainability/design_guidelines2021/26---x---appendix-26-c---three-phase-pad-mounted-distribution-tra.pdf). The magnetizing current ranges from [well below 0.2 %](https://www.site.uottawa.ca/~rhabash/ELG4125LN22012.pdf) in large units to a few percent in small ones.

## Vector groups

The [vector group](https://en.wikipedia.org/wiki/Vector_group) of IEC 60076-1 has three parts.

- **High-voltage side, in capitals.** `D` is a delta, `Y` a wye with an isolated star point, `YN` a wye whose neutral is brought out.
- **Low-voltage side, in small letters.** `d`, `y` or `yn`.
- **Clock number.** The low voltage lags the high voltage by this number times 30 degrees.

A delta and a wye side need an odd number, two equal sides an even one. All 54 combinations work. Zigzag windings and autotransformers are not available.

| Group | Low voltage |
| --- | --- |
| `YNyn0`, `Dd0` | in phase |
| `Dyn1`, `YNd1` | lags by 30 degrees. This is the [usual delta-wye connection in North America](https://www.eaton.com/content/dam/eaton/products/medium-voltage-power-distribution-control-systems/cooper-power-series-transformers/functional-specification-for-critical-application-and-envirotran-hdc-substation-distribution-transformers-300-12000-kva-ps202009.pdf) |
| `Dyn11`, `YNd11` | leads by 30 degrees |

## Read the currents

| Name | Current |
| --- | --- |
| `T1.hv.a` to `T1.lv.c` | Into the terminal of this phase |
| `T1.hv.n`, `T1.lv.n` | Into a neutral that is brought out |
| `T1.hv.ab`, `T1.lv.bc`, ... | Through one winding of a delta side, from the first phase to the second |

All currents count into the transformer on both sides. With power flowing from `hv` to `lv` they are therefore nearly opposite. A control reads the same names with `now.i`. The voltage of an isolated star point is `run.v("T1.hv.n")`.

## Disconnect a delta side

The windings of a delta connect its three nodes only with each other. If a breaker cuts them off from the rest of the network, their voltage to ground is undefined and the simulation stops with an error. Real windings have a capacitance to ground. Add a small one to each node.

```python
import qtransient as qt

net = qt.Circuit("energization")
for phase, angle in zip("abc", (90, -30, 210)):
    net.add_voltage_source(f"V{phase}", f"grid {phase}", "0",
                           qt.sine(13.8e3 * (2 / 3)**0.5, 60, angle), r_series=0.05)
    net.add_switch(f"breaker {phase}", f"grid {phase}", f"high {phase}", closed=False)
    net.add_capacitor(f"C{phase}", f"high {phase}", "0", 1e-9)
    net.add_resistor(f"load {phase}", f"low {phase}", "0", 0.15)
net.add_transformer("T1", ["high a", "high b", "high c"], ["low a", "low b", "low c"], "Dyn1",
                    rated_va=2.5e6, hv_v=13.8e3, lv_v=480, frequency_hz=60, reactance_pu=0.0575)

run = qt.simulate(net, dt=20e-6, t_end=0.1,
                  events=[qt.SwitchEvent(5e-3, f"breaker {phase}", True) for phase in "abc"])
print(round(abs(run.v("low a")).max()), "V")
```

```text
391 V
```

## The model

Each phase has its own core with one winding per side, as in a bank of three single-phase units. In per unit and with currents that enter both windings at the dots, one pair obeys

$$
v_1 = \frac r2 i_1 + \frac{x_s}{\omega}\frac{di_1}{dt} + \frac{x_m}{\omega}\frac{di_2}{dt},\qquad
v_2 = \frac r2 i_2 + \frac{x_m}{\omega}\frac{di_1}{dt} + \frac{x_s}{\omega}\frac{di_2}{dt},
$$

with the leakage reactance $x$, the winding resistance $r$ and the magnetizing current $i_m$ of the arguments and

$$
x_s = \frac{1}{i_m},\qquad x_m = x_s - \frac x2 .
$$

Each winding thus keeps half of $x$ and half of $r$. A resistor across each winding takes half of the core loss at rated voltage. The clock number decides which windings share a core and with which polarity. `add_transformer` builds all this from the [coupled inductors](mutual.md) and resistors of the package. Every solver and time loop therefore accepts it, also the simulated quantum solvers and the [voltage bound](accuracy.md).

## Checks

The [validation script](../examples/validate_transformer.py) energizes two transformers and lets a ground fault begin between two samples. The exact solution integrates the currents of the six windings with matrix exponentials and shares no code with the package. The [recorded results](../benchmarks/transformer.csv) hold every time step.

| Case, at a 20 µs step | Fault current | Line current, high side | Phase voltage, low side |
| --- | --- | --- | --- |
| 230/33 kV, `YNd1`, all losses, unbalanced load | 0.08 A of 4.15 kA | 0.07 A of 572 A | 11 V of 46 kV |
| 13.8 kV/480 V, `Dyn1`, fault through 1 mΩ | 0.42 A of 89.6 kA | 0.009 A of 1.86 kA | 0.03 V of 402 V |

Half the step makes these differences three and a half to four times smaller.

The [tests](../tests/test_transformer.py) also run

- the open-circuit and short-circuit tests from both sides, which return the numbers of the nameplate,
- a ground fault behind a `Dyn11` transformer, which follows the sequence networks,
- all 54 vector groups, which show the ratio and the clock number, and
- every time loop against the same transformer built by hand from coupled inductors.

To repeat the comparison with the exact solutions, run

```sh
python -m pip install -e ".[test]"
python examples/validate_transformer.py --out benchmark-run
```

## Against PSCAD

PSCAD/EMTDC 5.0.2 ran eight cases with its [classical transformer model](https://www.pscad.com/webhelp-v502-ol/Master_Library_Models/Transformers/Classical/3p2w_tx.htm). Three sources with resistance and inductance feed the transformer, which has copper loss, core loss and a magnetizing current. The load differs from phase to phase and has a capacitor on phase a. Each run starts from rest and covers 30 ms at a 50 µs step. With `start="pscad"`, which [forms the first sample as PSCAD does](pscad.md#how-pscad-forms-the-first-sample), both programs give the same values up to rounding errors.

| Group | Windings in PSCAD | Largest difference of nine node voltages | Largest difference of six winding currents |
| --- | --- | --- | --- |
| `YNyn0` | Y and Y | 2.3 µV of 187 kV | 6.6 nA of 2.23 kA |
| `Yyn0` | Y with an open neutral and Y | 0.6 µV of 187 kV | 5.7 nA of 1.97 kA |
| `YNd1` | Y and delta that lags | 1.7 µV of 188 kV | 3.6 nA of 1.15 kA |
| `YNd11` | Y and delta that leads | 2.2 µV of 188 kV | 3.7 nA of 1.15 kA |
| `Dyn11` | Delta that lags and Y | 0.6 µV of 188 kV | 6.6 nA of 2.23 kA |
| `Dyn1` | Delta that leads and Y | 0.6 µV of 188 kV | 6.6 nA of 2.23 kA |
| `Dd0` | Delta and delta | 0.6 µV of 187 kV | 3.4 nA of 1.15 kA |
| `Dyn1`, 13.8 kV/480 V | Delta that leads and Y | 8 nV of 11.3 kV | 1.6 nA of 3.26 kA |

PSCAD reports the winding currents without the current of the core loss and one sample late. The comparison takes both into account.

The arguments therefore take over the numbers of a PSCAD case.

| PSCAD | `add_transformer` |
| --- | --- |
| Winding types, *Delta Lags or Leads Y* | `group`, as in the table above |
| 3-Phase Transformer MVA, Line to Line Voltages, Base Operation Frequency | `rated_va`, `hv_v`, `lv_v`, `frequency_hz`, in VA, V and Hz |
| Positive Sequence Leakage Reactance | `reactance_pu` |
| Copper Losses | `resistance_pu` |
| Eddy Current Losses | `core_loss_pu` |
| Magnetizing Current, in percent | `magnetizing_pu`, in per unit |

If winding #1 of the PSCAD case has the lower voltage, it is the `lv` side here. PSCAD's *Ideal Transformer Model*, which has no magnetizing current, and its saturation have no counterpart.

The [PSCAD output](../examples/pscad/results) is archived with [every difference](../examples/pscad/pscad_transformer_summary.csv), so the comparison runs without PSCAD:

```sh
python examples/pscad/compare_transformer_with_pscad.py --out benchmark-run
```

The [script that built the cases](../examples/pscad/run_transformer_benchmark.py) runs on Windows with PSCAD 5 and its Python library `mhi.pscad`. It opens a PSCAD window of its own. Double-click `run_transformer_benchmark.bat` to start it.

## Limits

- **No saturation.** The magnetizing current stays in proportion to the flux. A run shows no inrush current, no harmonics from the core and no ferroresonance.
- **Separate cores.** The phases do not couple through the core, as in PSCAD's classical model. A core with three limbs has another zero-sequence impedance.
- **Low frequencies.** Resistance and inductance do not depend on the frequency, and the windings have no capacitance of their own.
- **Fixed ratio.** For a fixed tap, enter the voltage of that tap. The ratio cannot change during a run.
