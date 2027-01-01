# User-defined models

`add_model` connects a device whose equations you write in Python, such as a surge arrester, a load or a special machine. The simulation solves these equations together with the network at every step, also with the simulated [quantum solvers](quantum_solvers.md). User-defined models need version 1.0.0rc4 or later. The interface is experimental and can still change.

## A model without states

Here servers are a constant-power load of 20 kW. Their current rises when the voltage falls. Below 200 V they act like a resistor. This model has no state variables, so a function of time and voltage is enough.

```python
import qtransient as qt

def servers(t, v):
    """20 kW at any voltage above 200 V. Below it a resistor."""
    return 20e3 * v / max(v, 200) ** 2

net = qt.Circuit("380 V DC feeder")
net.add_voltage_source("V", "in", "0", 380, r_series=0.05)
net.add_inductor("L", "in", "bus", 50e-6)
net.add_capacitor("C", "bus", "0", 5e-3)
net.add_model("servers", "bus", servers)

run = qt.simulate(net, dt=10e-6, t_end=50e-3)
print(round(run.v("bus")[-1], 2), "V,", round(run.i("servers")[-1], 2), "A")
```

```text
377.35 V, 53.0 A
```

The function returns the current that flows from the node into the model. In steady state $v = 380 - 0.05 \cdot 20000 / v$, which gives 377.35 V as well.

## A model with states

A device with state variables is a class. The state of this surge arrester is the energy that it has absorbed. Three arresters limit the overvoltage at the open end of the [line on the front page](../README.md#add-a-transmission-line).

```python
import numpy as np
import qtransient as qt

class Arrester(qt.Model):
    """Surge arrester. Its state is the energy that it has absorbed."""

    states = {"joules": 0.0}

    def __init__(self, volts):
        self.volts = volts  # voltage at 1 kA

    def currents(self, t, v, x):
        return 1e3 * np.sign(v) * abs(v / self.volts) ** 25

    def derivatives(self, t, v, x):
        return v * self.currents(t, v, x)

peak = 230e3 * (2 / 3) ** 0.5
near, far = ["near a", "near b", "near c"], ["far a", "far b", "far c"]
net = qt.Circuit("line with arresters")
for node, angle in zip(near, (90, -30, 210)):
    net.add_voltage_source(f"V {node}", f"source {node}", "0", qt.sine(peak, 60, angle), r_series=3.8)
    net.add_inductor(f"L {node}", f"source {node}", node, 0.1)
net.add_line("line", near, far, length_km=100, r_ohm_per_km=(0.05, 0.363),
             l_h_per_km=(1.2945e-3, 3.51e-3), c_f_per_km=(8.9e-9, 6.16e-9))
for node in far:
    net.add_model(f"MO {node}", node, Arrester(1.8 * peak))

run = qt.simulate(net, dt=10e-6, t_end=50e-3)
for node in far:
    volts, joules = abs(run.v(node)).max(), run.signals[f"MO {node}.joules"][-1]
    print(node, round(volts / peak, 2), "pu,", round(joules / 1e3, 1), "kJ")
```

```text
far a 1.69 pu, 26.1 kJ
far b 1.55 pu, 1.7 kJ
far c 1.62 pu, 6.0 kJ
```

Without arresters phase a reaches 2.25 pu. The exponent 25 is the default of [MathWorks' surge arrester](https://it.mathworks.com/help/sps/powersys/ref/surgearrester.html) for medium currents. The voltage at 1 kA is our choice.

## Protection and other changes during a run

`update` runs once after every sample and may change attributes. Here an undervoltage protection trips the servers if the voltage stays below 300 V for 2 ms.

```python
import qtransient as qt

class Servers(qt.Model):
    """20 kW load that trips when the voltage stays below 300 V for 2 ms."""

    def __init__(self):
        self.watts, self.on, self.low_since = 20e3, True, None

    def currents(self, t, v, x):
        return self.watts * v / max(v, 200) ** 2 if self.on else 0

    def update(self, t, v, x):
        if v >= 300:
            self.low_since = None
        elif self.low_since is None:
            self.low_since = t
        elif t - self.low_since > 2e-3:
            self.on = False

net = qt.Circuit("380 V DC feeder")
net.add_voltage_source("V", "in", "0", 380, r_series=0.05)
net.add_inductor("L", "in", "bus", 50e-6)
net.add_capacitor("C", "bus", "0", 5e-3)
net.add_switch("fault", "bus", "0", on_ohm=0.1, closed=False)
net.add_model("servers", "bus", Servers())

for end in (21.5e-3, 25e-3):
    fault = [qt.SwitchEvent(20e-3, "fault", True), qt.SwitchEvent(end, "fault", False)]
    run = qt.simulate(net, dt=10e-6, t_end=50e-3, events=fault)
    print(f"fault of {1e3 * end - 20:.1f} ms: {abs(run.i('servers')[-1]):.1f} A at the end")
```

```text
fault of 1.5 ms: 53.0 A at the end
fault of 5.0 ms: 0.0 A at the end
```

After a run every attribute gets its earlier value back, so all runs start alike. Only a list or an array that you change in place stays changed.

A [control](control.md) can change a model as well. For example, `now.set("servers.watts", 30e3)` raises the power.

## An induction motor

The package has an [induction motor](induction_motor.md) of its own, which uses the same interface. The class `InductionMotor` in the [validation script](../examples/validate_models.py) is a simpler one with a single cage, in 40 lines. It has five states: the stator and rotor flux linkages in two axes, and the speed. Start from it if you need a machine with other equations.

## The class

| Part | Meaning |
| --- | --- |
| `currents(self, t, v, x)` | Current from the node into each terminal, in amperes |
| `derivatives(self, t, v, x)` | Time derivative of each state. Only for models with states |
| `states` | Dictionary of the states and their initial values, such as `{"speed": 0.0}`. The results leave out a state whose name begins with an underscore |
| `update(self, t, v, x)` | Optional. Runs once after every sample and may change attributes |
| `outputs(self, t, v, x)` | Optional. Dictionary of further values to record, such as `{"torque": 12.0}` |
| `terminals` | Optional. Names of the terminals, such as `("a", "b", "c")` |

- `t` is the time in seconds.
- `v` is the terminal voltage in volts. If you connect the model to one node, as in `add_model("servers", "bus", ...)`, it is one number. If you give a list of nodes, it is an array with one voltage per terminal.
- `x` is an array with the states in the order of `states`.

The simulation calls `currents` and `derivatives` several times per step, in any order. So these functions must not change anything.

`net.add_model(name, nodes, model, reference="0")` measures the voltages against the node `reference`, and the currents return there. A list gives each terminal its own reference. Every device needs its own object.

## Read the results

| Name | Meaning |
| --- | --- |
| `run.i("servers")` | Current into a model with one terminal |
| `run.i("M1.a")` | Current into terminal a. Without names of their own three terminals are called a, b and c. Other numbers of terminals count from 1 |
| `run.signals["M1.speed"]` | A state at every sample |
| `run.signals["M1.torque"]` | An output at every sample |

Controls use the same names with `now.i` and `now.signal`.

## With a quantum solver

User-defined models do not enter the nodal matrix. So the linear solver prepares one matrix for the whole run. It solves one system per step, plus one per terminal at the start. HHL, QSVT and VQLS all work this way.

```python
import qtransient as qt

def servers(t, v):
    return 20e3 * v / max(v, 200) ** 2

net = qt.Circuit("380 V DC feeder")
net.add_voltage_source("V", "in", "0", 380, r_series=0.05)
net.add_inductor("L", "in", "bus", 50e-6)
net.add_capacitor("C", "bus", "0", 5e-3)
net.add_model("servers", "bus", servers)

exact = qt.simulate(net, dt=10e-6, t_end=20e-3)
for n in (0, 1, 2):
    run = qt.simulate(net, dt=10e-6, t_end=20e-3, solver=qt.HHLSolver(clock_qubits=8, refine_iters=n))
    calls, error = run.solver["quantum_calls"], run.max_error(exact)
    print(f"refine_iters={n}: {calls} calls for 2000 steps, at most {error:.1g} V off")
```

```text
refine_iters=0: 2001 calls for 2000 steps, at most 7 V off
refine_iters=1: 4002 calls for 2000 steps, at most 0.02 V off
refine_iters=2: 6003 calls for 2000 steps, at most 0.0001 V off
```

With eight clock qubits HHL is not exact. Each step of iterative refinement (`refine_iters`) solves again for the remaining residual. In the first 50 ms of the motor start [below](#checks) the current differs from sparse LU by 0.70 A of 559 A without refinement, by 0.040 mA with one step and by less than 0.1 µA with two.

These quantum solvers are simulated on a classical computer. They are for research and are not faster than sparse LU. Switches, diodes and changing resistors change the nodal matrix and therefore need the default solver.

## How the equations are solved

The simulation uses the compensation method (Dommel, 1971). For given currents of the models the network is linear. If the currents $i_0$ give the terminal voltages $v_0$, other currents $i$ give

$$
v = v_0 - Z (i - i_0) .
$$

Column $k$ of $Z$ holds the voltage drops at all terminals for one ampere into terminal $k$. It takes one solve. The models add the equations

$$
i = g(t, v, x),\qquad x = \tilde x + w f(t, v, x)
$$

where $g$ gives the currents and $f$ the derivatives of the states. For the trapezoidal rule with the step $h$ the weight $w$ is $h/2$, and $\tilde x$ is $x + w f$ of the last sample.

Newton's method solves all these equations at once for $v$ and $x$. The Jacobian comes from finite differences, so you do not have to write it. It stays the same for many steps. No model acts directly on another one. So every iteration first eliminates the states of each model for itself, and the network then joins the voltages that remain.

The iteration starts from values that are extrapolated from the last four samples. They continue a straight line and, for the built-in machines, also a wave with the rated frequency or twice this frequency. The iteration stops when the error is below 1e-10 of the largest voltages and states so far. Most steps evaluate a model one to three times. A line search (Deuflhard, 1974) helps with strongly nonlinear devices.

The currents $i_0$ are extrapolated from the last samples. So $i - i_0$ is small, and $Z$ does not amplify the error of a quantum solver.

**Discrete changes.** If `update` or a control changes a model, its currents are discontinuous. The next step then begins [like one after a switching operation](control.md#how-a-change-is-computed). Solvers other than the default one take two half steps instead, which need no new matrix.

**Discontinuous equations.** Do not write a current that is discontinuous in the voltage, such as `10 if v > 300 else 0`. At the threshold the equations may have no solution. The run then continues with the values of one side and ends with a warning. Use `update` for such logic.

## Checks

The [validation script](../examples/validate_models.py) writes model and network as one system of differential equations. SciPy solves it with adaptive steps and a tolerance of 1e-11. The reference shares no code with the package. For the motor it uses currents in the synchronous reference frame, while the model uses flux linkages in the stationary one.

- **Motor.** It starts on a 460 V feeder. During the start a single line-to-ground fault lasts for 52 ms.
- **Servers.** On a 380 V DC bus their power triples, and later a fault lasts for 0.5 ms.
- **Arrester.** A 230 kV line with an open end is energized at the voltage peak. One pi section represents the line.

These are the largest errors:

| Time step | Motor, current | Motor, torque | Servers, voltage | Arrester, voltage | Arrester, energy |
| --- | --- | --- | --- | --- | --- |
| 50 µs | 0.035 A | 0.11 N m | 0.36 V | 16 kV | 438 J |
| 20 µs | 0.016 A | 0.017 N m | 0.058 V | 2.7 kV | 71 J |
| 10 µs | 0.0054 A | 0.0042 N m | 0.015 V | 0.66 kV | 18 J |
| 5 µs | 0.0014 A | 0.0011 N m | 0.0038 V | 0.16 kV | 4.4 J |
| Largest value | 559 A | 1,068 N m | 485 V | 321 kV | 27.6 kJ |

The method is second order: half the time step reduces the errors by about a factor of four, as soon as it resolves the fastest transients of the circuit. The [recorded results](../benchmarks/models.csv) also hold the other quantities and the runs with HHL.

A control that reads the voltage and sets a current source acts one time step late. At 20 µs the current of the servers is then off by 4.6 A instead of 0.026 A, and the error shrinks only in proportion to the time step.

The [tests](../tests/test_models.py) also compare

- user-defined resistors, inductors and snubbers with the built-in elements, also next to lines, transformers and rectifiers and through switching,
- the motor in steady state with its equivalent circuit,
- a change of a model with an event that does the same,
- one model for many devices with one model for each,
- random networks, in which every sample has to satisfy the equations of the models, and
- HHL, QSVT and VQLS with sparse LU.

The built-in motor is a model of this kind too. It was [compared with PSCAD](induction_motor.md#against-pscad). To repeat the study, run

```sh
python -m pip install -e ".[test]"
python examples/validate_models.py --out benchmark-run
```

## Speed

| Run | Time per step |
| --- | ---: |
| DC feeder with a resistor | 13 µs |
| The same feeder with the servers | 69 µs |
| One motor of the class `InductionMotor` | 0.15 ms |
| 20 motors of this class | 0.94 ms |
| 100 server racks, one model for each | 0.54 ms |
| 100 server racks in one model | 0.12 ms |

These are medians of seven runs on one thread of a cloud machine with an Intel Xeon processor at 2.1 GHz, Python 3.13, NumPy 2.5 and SciPy 1.18. The first row has a control that does nothing, so that it uses the same time loop.

Every model adds a few Python calls per step. So put many similar devices into one model. Connected to a list of nodes, it gets all voltages as one array and can use NumPy.

## Limits

- **Initial conditions.** A run starts with all voltages at zero, or [in steady state](steady_start.md) as if the models were not connected before. Choose initial states that fit, such as a motor without flux.
- **Path to ground.** Every node needs one that does not lead through a user-defined model. Behind an open breaker add a large resistor to ground. The built-in motor has one at each terminal.
- **Constant-power loads.** Their current falls when the voltage rises. So they need a capacitor at their terminals, like the input filter of a real converter. Behind an inductor alone the voltage can jump, and the run may stop with an error.
- **Fast states.** The time step has to resolve the time constants of the model. The trapezoidal rule does not damp much faster states, so they can cause numerical oscillation.
- **Samples.** `update` and controls act once per sample. Their changes take effect in the next step.
- **Studies.** Only `qt.simulate` accepts user-defined models, and without a voltage tolerance (`accuracy`).

## References

- H. W. Dommel, "Nonlinear and Time-Varying Elements in Digital Simulation of Electromagnetic Transients," *IEEE Trans. Power Apparatus and Systems*, vol. PAS-90, no. 6, pp. 2561-2567, 1971. https://doi.org/10.1109/TPAS.1971.292905
- P. Deuflhard, "A modified Newton method for the solution of ill-conditioned systems of nonlinear equations with application to multiple shooting," *Numerische Mathematik*, vol. 22, pp. 289-315, 1974. https://doi.org/10.1007/BF01406969
