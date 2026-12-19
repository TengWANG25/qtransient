# Experimental switched circuits

A finite shunt resistance can model the application and clearing of a fault. The same mechanism can represent complementary switching in a converter. These examples use scheduled events, a fixed grid and passive linear branches between events.

## Run a shunt fault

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

The first and last arguments of `ResistanceEvent` are in seconds and ohms. The named resistor must already exist. Both the open and closed states have finite positive resistance. An open branch therefore leaks current. Reducing leakage by using extreme resistance ratios can degrade numerical conditioning.

Each stored sample ends an integration interval. A change at 1 ms begins **after** sample 100 for this 10 µs grid. Sample 101 is the first to use the new resistance. Changes at time zero set the first interval. The initial sample is de-energized. Independent sources are evaluated at the right endpoint of each step, so source discontinuities exactly on a sample can differ from a scheduled switch by one step.

Events can arrive in any order. Changes to distinct resistors at the same boundary are simultaneous. The simulator rejects duplicate assignments at one boundary, off-grid times, events at or beyond the end, and end times off the grid. The input circuit is unchanged.

## Integration and checks

The experimental integrator uses backward Euler throughout, including intervals with no switching. For voltage drop $v$ and current $i$ directed from the first terminal to the second, applying a backward difference to the branch equations gives

$$
 i_{L,k}=i_{L,k-1}+\frac{\Delta t}{L}v_{L,k},\qquad
 i_{C,k}=\frac{C}{\Delta t}(v_{C,k}-v_{C,k-1}).
$$

A change in resistance retains the previous inductor current and capacitor voltage. The next step uses the new conductances. Algebraic node voltages and resistor currents can jump. The solver prepares a matrix once per segment, including when a configuration recurs. Only existing resistor values change, so the number and ordering of branches stay fixed.

Backward Euler is first order and introduces numerical damping. Repeat with a smaller step to assess peak and ripple sensitivity. The usual `qt.simulate` method uses trapezoidal integration. Use `simulate_switched` for **both** trajectories when comparing solvers, with identical events, sources and time steps.

```python
approx = simulate_switched(c, 10e-6, 3e-3, events,
                            solver=qt.HHLSolver(clock_qubits=6))
print(approx.max_error(run, ["out"]))
print(approx.solver["quantum_calls"])
print(approx.residual_inf_a.max())
```

This one-unknown example checks the interface. The [tests](../tests/test_switching.py) also compare HHL and LU on a two-unknown circuit and verify per-segment statistics. `run.solver["segments"]` records segment boundaries, switch assignments and inner solver statistics. Switching resets solver preparation, including VQLS warm starts. The fixed-topology voltage gain cannot bound this time-varying trajectory. No adaptive tolerance is accepted and `run.accuracy` is `None`.

## Three phases and a buck converter

Run `python examples/switched_circuits.py` from the checkout. The [example](../examples/switched_circuits.py) models three uncoupled 230 V RMS sources at 50 Hz separated by 120 degrees, each with a 1 Ω, 2 mH feeder and a grounded 20 Ω load. A phase A shunt changes from 1 MΩ to 0.25 Ω at 20 ms and clears at 40 ms. At 20 µs per step, the three consecutive one-cycle RMS voltages on A are 218.930 V, 40.960 V and 239.231 V using sparse LU. The last window includes the clearing transient. The other phases are electrically independent in this model.

```python
from qtransient.switching import synchronous_buck

buck, edges = synchronous_buck(vin=24, duty=0.4, period_s=100e-6, cycles=100)
out = simulate_switched(buck, dt=2e-6, t_end=10e-3, events=edges)
print(out.v("out")[-50:].mean())
```

Each cycle starts with the upper switch conducting. The lower switch conducts for the remaining fraction. The step must divide both pulse widths. This model allows reverse current and omits dead time, diodes, controller feedback and nonlinear device behavior.

With the default 0.04 Ω and 1 MΩ states, 0.5 mH inductor, 50 µF capacitor and 6 Ω load, the last cycle gives 9.536424 V mean and 0.290102 V sampled peak-to-peak ripple using sparse LU. These are numerical outputs for the specified model. The tests independently propagate the two-state continuous model over each pulse using matrix exponentials. They also check RC and RL transients against closed-form solutions and verify current balance. The results do not validate a physical converter or protection system.
