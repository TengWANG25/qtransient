# Grid-following inverters

`add_grid_following_inverter` puts a three-phase inverter into a network, for example that of a solar plant. It feeds in the active and reactive power that you ask for, limits its current, and follows the voltage of the grid with a phase-locked loop. The model is averaged, so it has the controls and the filter of the inverter but no switching ripple. The interface is experimental and can still change.

## A first inverter

A 1 MVA inverter feeds a 480 V grid. Its active power rises to 800 kW between 100 ms and 150 ms.

```python
import numpy as np
import qtransient as qt

net = qt.Circuit("solar inverter")
for phase, angle in zip("abc", (0, -120, 120)):
    net.add_voltage_source(f"V{phase}", f"grid {phase}", "0", qt.sine(480 * (2 / 3)**0.5, 60, angle), r_series=2e-3)
    net.add_inductor(f"L{phase}", f"grid {phase}", phase, 100e-6)
net.add_grid_following_inverter("PV", ["a", "b", "c"], rated_va=1e6, rated_v=480, frequency_hz=60,
                                p_w=lambda t: 800e3 * np.interp(t, (0.1, 0.15), (0, 1)), q_var=100e3)

run = qt.simulate(net, dt=50e-6, t_end=0.3)
for name, scale, unit in (("p", 1e3, "kW"), ("q", 1e3, "kvar"), ("v", 1, "V"), ("hz", 1, "Hz")):
    print(name, round(run.signals["PV." + name][-1] / scale, 1), unit)
cycle = run.t > 0.3 - 1 / 60
print(round((run.i("PV.a")[cycle]**2).mean()**0.5), "A RMS out of phase a")
```

```text
p 800.0 kW
q 100.0 kvar
v 487.1 V
hz 60.0 Hz
955 A RMS out of phase a
```

Both set-points take a number or a function of time. The run starts at rest. When the voltage at the terminals reaches 1 % of the rated one, the inverter starts with the angle that it finds. In a run that [starts in steady state](steady_start.md) it delivers both powers from the first sample on.

## A solar plant during a grid fault

A 2.5 MVA solar inverter feeds a 13.8 kV grid through a transformer. A three-phase fault pulls its voltage down for nine cycles. In one run the reactive set-point stays at zero. In the other a control adds reactive current, twice the voltage that is missing below 90 %. Such a rule is [usual for riding through faults](https://arxiv.org/pdf/2106.09624), its factor is our choice.

![Voltage, power and currents of the inverter before, during and after the fault](../examples/solar_plant_fault.png)

In both runs the inverter reaches 1.1 times its rated current. Without support this gives 1.23 MW at 246 V. With support the voltage is 12 % higher, 276 V. The price is active power: 0.98 MW and 1.00 Mvar. After the fault the power is back within 5 % of its set-point in 6 ms. The short peak of 5.5 kA at the beginning is the discharge of the filter capacitors into the fault. The limit applies to the bridge behind them.

The [script behind the figure](../examples/solar_plant_fault.py) contains the network, the control and the sources of its data.

## The arguments

Per-unit values refer to `rated_va` and `rated_v`.

| Argument | Meaning |
| --- | --- |
| `nodes` | Three nodes for phases a, b and c |
| `rated_va`, `rated_v`, `frequency_hz` | Rated power of all phases, voltage between phases (RMS) and frequency |
| `p_w`, `q_var` | Set-points of the power into the network, as numbers or functions of time. Default 0 |
| `dc` | Two nodes of a [DC side](battery.md#connect-the-inverter), for example of a battery. Without them the DC side is stiff |
| `filter_x_pu`, `filter_r_pu` | Reactance and resistance between bridge and terminals. Default 0.15 and 0.005 |
| `capacitor_pu`, `damping_pu` | Susceptance of the filter capacitors at the terminals and the resistor in series with each. Default 0.05 and 0.5 |
| `current_loop_s` | Time constant with which the current follows its reference. Default 1 ms |
| `pll_hz` | Natural frequency of the phase-locked loop. Default 30 Hz |
| `voltage_filter_s` | Time constant of the voltage measurement behind the current references. Default 5 ms |
| `current_limit_pu` | Largest current of the bridge. Default 1.1 |
| `priority` | `"q"` keeps the reactive current at the limit, `"p"` the active one. Default `"q"` |

Replace the default values by data of your inverter. They are typical values where we found a source:

- A [model of a 310 MVA plant](https://arxiv.org/abs/2611.03279) has a reactance of 0.158 per unit and controls with time constants of 1 ms.
- The capacitors should [take at most 5 % of the rated power](https://open.metu.edu.tr/bitstream/handle/11511/32892/joe.2018.9321.pdf). For the resistor [one rule](https://doi.org/10.1007/s40565-017-0298-8) takes a third of the capacitor's impedance at the resonance of the filter. With 0.05 per unit this gives 0.5 per unit at 800 Hz.
- A maker of controllers calls [30 Hz typical for the loop on real grids](https://imperix.com/doc/implementation/synchronous-reference-frame-pll).
- The [open-source inverter models of NREL for PSCAD](https://www.nrel.gov/docs/fy21osti/78402.pdf) limit the current to 1.1 per unit.

The resistance and the voltage filter are our choice.

## Read the results

`run.i("PV.a")`, `run.i("PV.b")` and `run.i("PV.c")` are the currents out of the terminals. `run.signals` holds one value per sample of

| Name | Signal |
| --- | --- |
| `PV.p`, `PV.q` | Active and reactive power into the network, in W and var |
| `PV.v` | Magnitude of the voltage between phases (RMS) |
| `PV.hz` | Frequency of the phase-locked loop |
| `PV.id`, `PV.iq` | Current of the bridge along the voltage and across it, as peak values. A negative `iq` delivers reactive power |
| `PV.e` | Voltage between phases that the bridge has to give (RMS) |

Without `dc` the model does not limit `PV.e`, so compare it with the DC voltage of your inverter. Space vector modulation gives [at most](https://arxiv.org/pdf/2612.03129) the DC voltage divided by √2. In the run with support above, `PV.e` peaks at 867 V when the fault ends, which takes a DC voltage of 1.23 kV.

## Change the set-points during a run

A [control](control.md) reads the same signals with `now.signal` and changes a set-point with `now.set`. Here the voltage of the grid is 5 % too high, and the control takes reactive power to lower it.

```python
import qtransient as qt

@qt.control.every(1e-3)
def volt_var(now):
    """Move by a twentieth towards the droop: 40 kvar for every percent of voltage above 102 %."""
    wanted = -4e6 * max(now.signal("PV.v") / 480 - 1.02, 0)
    now.set("PV.q", now.signal("PV.q") + (wanted - now.signal("PV.q")) / 20)

for control in (None, volt_var):
    net = qt.Circuit("high voltage")
    for phase, angle in zip("abc", (0, -120, 120)):
        source = qt.sine(1.05 * 480 * (2 / 3)**0.5, 60, angle)
        net.add_voltage_source(f"V{phase}", f"grid {phase}", "0", source, r_series=2e-3)
        net.add_inductor(f"L{phase}", f"grid {phase}", phase, 100e-6)
    net.add_grid_following_inverter("PV", ["a", "b", "c"], rated_va=1e6, rated_v=480, frequency_hz=60, p_w=500e3)
    run = qt.simulate(net, dt=50e-6, t_end=0.3, control=control)
    print(f"voltage {run.signals['PV.v'][-1] / 4.8:.1f} %, reactive power {run.signals['PV.q'][-1] / 1e3:.0f} kvar")
```

```text
voltage 105.1 %, reactive power 0 kvar
voltage 103.9 %, reactive power -76 kvar
```

## A fast loop on a weak grid

On a weak grid a phase-locked loop [can become unstable](https://arxiv.org/abs/2007.03997). Its current changes the voltage that it follows. This grid has a short-circuit power of only 1.7 times the rated power of the inverter.

```python
import numpy as np
import qtransient as qt

def weak_grid(pll_hz):
    """The inverter delivers 0.8 MW and 0.2 Mvar at a short-circuit ratio of 1.7."""
    ohm = 480**2 / 1e6 / 1.7
    net = qt.Circuit("weak grid")
    for phase, angle in zip("abc", (0, -120, 120)):
        source = qt.sine(480 * (2 / 3)**0.5, 60, angle)
        net.add_voltage_source(f"V{phase}", f"grid {phase}", "0", source, r_series=ohm / 101**0.5)
        net.add_inductor(f"L{phase}", f"grid {phase}", phase, 10 * ohm / 101**0.5 / (2 * np.pi * 60))
    return net.add_grid_following_inverter("PV", ["a", "b", "c"], rated_va=1e6, rated_v=480, frequency_hz=60,
                                           pll_hz=pll_hz, q_var=200e3,
                                           p_w=lambda t: 800e3 * np.interp(t, (0.1, 0.2), (0, 1)))

for pll_hz in (10, 30, 50):
    run = qt.simulate(weak_grid(pll_hz), dt=50e-6, t_end=0.4)
    hz = run.signals["PV.hz"][run.t > 0.35]
    print(f"loop with {pll_hz} Hz: frequency from {hz.min():.1f} to {hz.max():.1f} Hz")
```

```text
loop with 10 Hz: frequency from 60.0 to 60.0 Hz
loop with 30 Hz: frequency from 60.0 to 60.0 Hz
loop with 50 Hz: frequency from 45.3 to 76.1 Hz
```

With the fast loop an oscillation of 207 Hz grows. The eigenvalues of the linearized equations predict it, as the next section shows.

## Choose the time step

The [validation script](../examples/validate_grid_following.py) solves the same inverter as differential equations, without a fixed time step. These are the largest errors of the simulation in two runs. In one the grid falls to half of its voltage and jumps by 20°. In the other one phase falls to 40 %.

| Time step | Current, sag with a jump | Voltage, sag with a jump | Current, sag of one phase | Voltage, sag of one phase |
| --- | --- | --- | --- | --- |
| 50 µs | 1.3 A | 0.60 V | 0.36 A | 0.093 V |
| 20 µs | 0.21 A | 0.096 V | 0.030 A | 0.014 V |
| 10 µs | 0.052 A | 0.024 V | 0.0075 A | 0.0036 V |
| 5 µs | 0.013 A | 0.0060 V | 0.0053 A | 0.0013 V |
| Largest value | 1.90 kA | 446 V | 1.73 kA | 417 V |

The time step also changes how fast an oscillation grows or dies out. For the weak grid with a loop of 50 Hz the eigenvalues of the linearized equations give the exact rate. The first row is the grid from above.

| Short-circuit ratio | Oscillation | Eigenvalue | Run at 50 µs | Run at 20 µs | Run at 10 µs |
| --- | --- | --- | --- | --- | --- |
| 1.7 | 207 Hz | 16.1 1/s | 17.4 1/s | 16.3 1/s | 16.2 1/s |
| 1.8 | 220 Hz | -11.3 1/s | -9.8 1/s | -11.1 1/s | -11.2 1/s |
| 2.0 | 246 Hz | -57.1 1/s | -55.4 1/s | -56.8 1/s | -57.0 1/s |

A positive rate means that the oscillation grows. At a ratio of 1.7 it does, at 1.8 it dies out, and a step of 50 µs already tells which.

## The model

**Frame.** The voltages of the three phases form one complex number, the space vector

$$
v = \tfrac{2}{3}\left(v_a + v_b e^{j 2\pi/3} + v_c e^{-j 2\pi/3}\right),
$$

and the currents another. The controls see both in a frame that turns with the angle $\theta$ of the phase-locked loop: $v_d + j v_q = v e^{-j\theta}$.

**Phase-locked loop.** The loop turns faster or slower until $v_q$ is zero. With the peak $\hat V$ of the rated voltage to neutral, the rated angular frequency $\omega_0$ and the natural frequency $\omega_n$ of the loop

$$
\dot\theta = \omega = \omega_0 + \sqrt 2 \omega_n \frac{v_q}{\hat V} + x,\qquad
\dot x = \omega_n^2 \frac{v_q}{\hat V} .
$$

These are the [usual gains](https://imperix.com/doc/implementation/synchronous-reference-frame-pll) for a damping ratio of $1/\sqrt 2$.

**Current references.** A first-order lag with `voltage_filter_s` turns $v_d$ into $\bar v$. The set-points $P$ and $Q$ give

$$
i^* = \frac{2}{3} \frac{P - jQ}{\bar v} + Y \bar v .
$$

The admittance $Y$ of the capacitor and its resistor at the rated frequency adds the current that they take, so that $P$ and $Q$ hold at the terminals. If $|i^*|$ exceeds the limit, the current with priority is kept and the other one is reduced. Below 10 % voltage the references stop growing.

**Current control.** PI controllers set the voltage $e$ of the bridge. They feed the voltage at the terminals forward and decouple both axes. With the inductance $L$ and the resistance $R$ of the filter and the time constant $\tau$ from `current_loop_s`

$$
e = v + \frac{L}{\tau}(i^* - i) + \frac{R}{\tau}\int (i^* - i) dt + j\omega L i .
$$

These gains [cancel the pole of the filter](https://arxiv.org/abs/2611.03279). The equation of the inductor then becomes

$$
\tau \frac{di}{dt} = i^* - i .
$$

So the inverter acts on the network like three current sources beside the filter capacitors. The inductor only decides which voltage the bridge has to give, `PV.e`.

**No delay between network and controls.** A control that reads one sample and acts on the next is a step late, and this delay makes the result first order in the time step. The equation above contains only the filtered voltage and the angle of the loop, which change slowly. The simulation extrapolates both to the next sample and knows the current there before it solves the network. The result stays second order.

## Checks

The reference writes the grid, the filter with its inductor, the phase-locked loop and both parts of every PI controller as eleven differential equations. SciPy solves them with a tolerance of 1e-11. It shares no code with the model. The [recorded results](../benchmarks/grid_following.csv) hold every time step, also for the frequency of the loop and the voltage of the bridge. For the weak grid the script linearizes the same equations and fits the oscillation of each run ([growth rates](../benchmarks/grid_following_stability.csv)).

The [tests](../tests/test_grid_following.py) also run

- the steady state, whose voltage, current and bridge voltage agree with phasors,
- a step of the set-point on an ideal grid, where the current has a closed form,
- the current limit with both priorities,
- a grid at 59 Hz, a complete loss of the voltage and a breaker that connects the inverter later,
- two inverters of half the size, which act like one, and
- set-points that a control moves.

To repeat the comparison, run

```sh
python -m pip install -e ".[test]"
python examples/validate_grid_following.py --out benchmark-run
```

## Against PSCAD

PSCAD/EMTDC 5.0.2 ran three cases with four time steps each. There the inverter is drawn from 72 blocks of the master library. Three sources that follow a signal stand for the averaged bridge, and the blocks form the phase-locked loop, the current references with their limit and the PI controllers.

In the first two cases the grid sags. The exact solution shows how far each program is off. These are the largest errors at a 20 µs step, over samples every 400 µs.

| Case | Current, PSCAD | Current, qtransient | Voltage, PSCAD | Voltage, qtransient |
| --- | --- | --- | --- | --- |
| The grid falls to half of its voltage and jumps by 20° | 29 A | 0.053 A of 1.90 kA | 3.6 V | 0.026 V of 446 V |
| One phase falls to 40 % | 29 A | 0.026 A of 1.73 kA | 2.1 V | 0.011 V of 417 V |

PSCAD computes the controls before it solves the network, so they [can lag the measured voltages and currents by one step](https://www.pscad.com/webhelp/EMTDC/Program_Structure/dsdyn_and_dsout_subroutines.htm). This makes its error proportional to the step. The largest error of the current is 73 A at 50 µs and 7.2 A at 5 µs. Both programs approach the same solution.

The third case is the weak grid from above with its loop of 50 Hz. The equations are unstable there, but in PSCAD the oscillation dies out at all four steps:

| Time step | Growth rate, PSCAD | Growth rate, qtransient |
| --- | --- | --- |
| 50 µs | -76 1/s | 17.0 1/s |
| 20 µs | -73 1/s | 16.0 1/s |
| 10 µs | -38 1/s | 15.9 1/s |
| 5 µs | -13 1/s | 15.9 1/s |
| 0, extrapolated | 16.9 1/s | 15.8 1/s |
| Exact solution | 15.8 1/s | 15.8 1/s |

The extrapolated rates lie on parabolas through the rates at 20, 10 and 5 µs. At a step of zero PSCAD's drawing agrees with the equations, so the delay alone hides the instability. The exact solution grows a little more slowly than the eigenvalue of 16.1 1/s, because the oscillation has become large by the end of the run. In qtransient a source that [your own control](control.md#what-a-control-can-do) sets follows it one step late too. Near a stability limit, halve the step and see whether the result stays.

The [PSCAD output](../examples/pscad/results) is archived with [every error](../examples/pscad/pscad_grid_following_summary.csv) and [every growth rate](../examples/pscad/pscad_grid_following_stability.csv), so the comparison runs without PSCAD:

```sh
python examples/pscad/compare_grid_following_with_pscad.py --out benchmark-run
```

The [script that built the cases](../examples/pscad/run_grid_following_benchmark.py) runs on Windows with PSCAD 5 and its Python library `mhi.pscad`. It opens a PSCAD window of its own. Double-click `run_grid_following_benchmark.bat` to start it.

## Limits

- **Averaged bridge.** There is no switching ripple and no harmonic of the modulation. The [PWM inverter](inverter.md) has switches.
- **Stiff DC side.** Without the argument `dc` the DC voltage is not modelled and does not limit the bridge. The [battery guide](battery.md) connects a DC side.
- **Ideal feedforward.** The controls see the voltage without delay and without a filter. A real controller has both, so do not use this model to study resonances between the filter and the controller.
- **One controller for both sequences.** During an unbalanced fault the loop and the references ripple with twice the grid frequency.
- **No protection.** The inverter never trips. Connect it through switches and let a [control](control.md) open them.
- **It needs a grid.** The inverter follows a voltage and does not form one, so it cannot supply an island. A [grid-forming inverter](grid_forming.md) can.
- **Start at rest.** Let the power rise after the voltage. The runs above wait for 100 ms. With [`start="steady"`](steady_start.md) the inverter is at its operating point from the beginning.
- **No voltage tolerance.** Circuits with an inverter run with every linear solver, also with a simulated [quantum solver](quantum_solvers.md), but without `accuracy`.
