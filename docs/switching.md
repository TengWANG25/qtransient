# Scheduled switching and faults

For new simulations use [`qt.simulate` with `events`](control.md). It takes
the same events, is second order and also runs controls and diodes. This guide
covers `simulate_switched`, the first-order loop for studies that exchange the
linear solver or bound its voltage error.

Use `qtransient.switching.simulate_switched` for passive linear circuits with
known switching times. It integrates with backward Euler from zero stored
energy. A switch can remove a resistor from the conducting network or
restore it later. The ordering of nodes and branches stays fixed. The
input circuit remains unchanged.

## A fault between samples

The [48 V feeder](../examples/fault_clearing.py) includes a 0.6 Ω shunt
named `fault`. A resistor starts connected. An opening at time zero
disconnects the shunt before the first solve. This is the event schedule.

```python
from qtransient.switching import SwitchEvent

events = [SwitchEvent(0, "fault", closed=False),
          SwitchEvent(8.01e-3, "fault", closed=True),
          SwitchEvent(12.01e-3, "fault", closed=False)]
```

With `align_events=True`, a 20 µs step and a 20 ms end time, the simulator
keeps all 1,001 nominal time points and inserts both edges. The intervals
on each side of each edge are 10 µs wide. The sample at 8.01 ms still has
zero fault current. The next sample at 8.02 ms uses 0.6 Ω. Clearing at
12.01 ms leaves the fault open from the next interval onward. The stored
capacitor voltage and inductor current carry across both events.

[Notebook 5](../notebooks/05_fault_clearing.ipynb) compares the waveforms
and shows how scaling changes logical calls and estimated attempts.
[The ngspice study](spice.md) tests three nominal step widths. In the
[20 µs comparison](../benchmarks/fault_clearing.csv), sparse LU produced
a sampled peak of 77.724 V after clearing at a sample time of 12.78 ms.
This is a transient in the idealized model.

### Check the quantum circuit implementation

Run `python examples/fault_clearing.py --check-circuits --out benchmark-run`
to compare the analytic HHL map with ideal Qiskit statevectors for both
five and six clock qubits, with and without diagonal scaling. Each mode
prepares a cached linear map for each segment. The script compares all
1,003 samples, the correction counts at each step and the total logical
calls. It requires absolute voltage and current differences below
$10^{-8}$ V and $10^{-8}$ A, respectively. The optional
`fault_circuit_check.csv` records the differences and number of statevector
simulations. This is an implementation check under ideal readout. It
excludes device noise and the sampling cost of reconstructing voltages.

### Scheduling rules

- The default requires grid-aligned events and end time. Set `align_events=True` to split intervals at specified times and allow a partial final interval. Source discontinuities are not detected automatically.
- Events may arrive in any order. Changes to different resistors at the same boundary are simultaneous. Two assignments to one resistor at a boundary are an error. An event must occur before the end time.
- Times close to nominal grid points use a relative tolerance of `1e-12` and absolute tolerance of `dt * 1e-12`. Off-grid times within eight floating-point spacings of the first time in a group are combined. Avoid very short intervals that can produce poorly conditioned nodal matrices.
- `SwitchEvent` sets a resistor's connection. An open resistor has zero conductance and carries exactly zero current. Reclosing restores the last finite value. `ResistanceEvent` can change that value even when the resistor is disconnected.
- `SwitchEvent(..., at_current_zero=True)` needs `qt.simulate`, which [finds the zero of the current](control.md#plan-a-breaker-operation) during the run. `simulate_switched` has to know all switching times beforehand.
- A topology that leaves nodes without a conductive path to a fixed voltage or ground raises an error with the failing boundary time. Ideal shorts, changes to L or C, arbitrary node creation and state-triggered switching are outside this model.

## Change a finite shunt resistance

```python
import qtransient as qt
from qtransient.switching import ResistanceEvent, simulate_switched

c = qt.Circuit("RC shunt")
c.add_voltage_source("Vs", "src", "0", 12)
c.add_resistor("R", "src", "out", 2)
c.add_capacitor("C", "out", "0", 1e-3)
c.add_resistor("fault", "out", "0", 1e4)

events = [ResistanceEvent(1e-3, "fault", 1),
          ResistanceEvent(2e-3, "fault", 1e4)]
run = simulate_switched(c, 10e-6, 3e-3, events)
print(run.v("out")[[100, 200, 300]])
print(run.i("fault")[[100, 101, 200, 201]])
```

The first and last arguments of `ResistanceEvent` are in seconds and ohms. The named resistor must already exist. This example approximates the disconnected state with a finite 10 kΩ resistance, which leaves a leakage current. Reducing leakage by using extreme resistance ratios can degrade numerical conditioning.

Each stored sample ends an integration interval. A change at 1 ms begins **after** sample 100 for this 10 µs grid. Sample 101 is the first to use the new resistance. Changes at time zero set the first interval. The initial sample is de-energized. Independent sources are evaluated at the right endpoint of each step, so source discontinuities exactly on a sample can differ from a scheduled switch by one step.

## Integration and checks

The experimental integrator uses backward Euler throughout, including intervals with no switching. For voltage drop $v$ and current $i$ directed from the first terminal to the second, applying a backward difference to the branch equations gives

$$
 i_{L,k}=i_{L,k-1}+\frac{\Delta t}{L}v_{L,k},\qquad
 i_{C,k}=\frac{C}{\Delta t}(v_{C,k}-v_{C,k-1}).
$$

A change in resistance retains the previous inductor current and capacitor voltage. The next step uses the new conductances. Algebraic node voltages and resistor currents can jump. The solver prepares a matrix per segment. A change in time step also changes the matrix. The capacitor history current is recomputed with the new step width.

Backward Euler is first order and introduces numerical damping. Repeat with a smaller step to assess peak and ripple sensitivity. The usual `qt.simulate` method uses trapezoidal integration. Use `simulate_switched` for **both** trajectories when comparing solvers, with identical events, sources and time steps.

```python
approx = simulate_switched(c, 10e-6, 3e-3, events,
                            solver=qt.HHLSolver(clock_qubits=6))
print(approx.max_error(run, ["out"]))
print(approx.solver["quantum_calls"])
print(approx.residual_inf_a.max())
```

This one-unknown example checks the interface. The [tests](../tests/test_switching.py) also compare HHL and LU on a two-unknown circuit and verify per-segment statistics. `run.solver["segments"]` records segment boundaries, switch assignments and inner solver statistics. Switching resets solver preparation, including VQLS warm starts. Each segment also records `step_s` and the connection changes in `switches_closed`.

## Bound the solver error across events

The following continues the RC example. The gain calculation needs the
schedule but does not evaluate the source waveform.

```python
from qtransient.switching import switched_voltage_gain

g = switched_voltage_gain(c, 10e-6, 3e-3, events, "out")
goal = qt.VoltageTolerance("out", 1e-3, max_refinements=8, on_failure="raise")
checked = simulate_switched(c, 10e-6, 3e-3, events, qt.HHLSolver(6), accuracy=goal)
print(g.peak_ohm, checked.accuracy.met, checked.accuracy.error_bound_v)
```

The [energy-based bound](switched_accuracy.md) accounts for earlier errors
stored in inductors and capacitors. It applies to the specified event grid,
including inserted times. Use the same `align_events` option for gain analysis
and simulation. Without a requested tolerance, `accuracy` is `None`. As in
the fixed solver, set `refine_iters=0` when specifying a voltage target.

## Three phases and a buck converter

For electrically and magnetically coupled loads, start with the
[three-phase inverter](inverter.md). The older shunt example below
deliberately isolates the three phases.

Run `python examples/switched_circuits.py` from the checkout. The [example](../examples/switched_circuits.py) models three uncoupled 230 V RMS sources at 50 Hz separated by 120 degrees, each with a 1 Ω, 2 mH feeder and a grounded 20 Ω load. A phase A shunt changes from 1 MΩ to 0.25 Ω at 20 ms and clears at 40 ms. At 20 µs per step, the three consecutive one-cycle RMS voltages on A are 218.930 V, 40.960 V and 239.231 V using sparse LU. The last window includes the clearing transient. The other phases are electrically independent in this model.

```python
from qtransient.switching import synchronous_buck

buck, edges = synchronous_buck(vin=24, duty=0.4, period_s=100e-6, cycles=100)
out = simulate_switched(buck, dt=2e-6, t_end=10e-3, events=edges)
print(out.v("out")[-50:].mean())
```

Each cycle starts with the upper switch conducting. The lower switch conducts for the remaining fraction. By default the step must divide both pulse widths. Use `align_events=True` to split steps at the pulse edges. This model allows reverse current and omits dead time, diodes, controller feedback and nonlinear device behavior.

With the default 0.04 Ω and 1 MΩ states, 0.5 mH inductor, 50 µF capacitor and 6 Ω load, the last cycle gives 9.536424 V mean and 0.290102 V sampled peak-to-peak ripple using sparse LU. These are numerical outputs for the specified model. The tests independently propagate the two-state continuous model over each pulse using matrix exponentials. They also check RC and RL transients against closed-form solutions and verify current balance. The results do not validate a physical converter or protection system.
