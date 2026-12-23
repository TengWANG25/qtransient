# A coupled three-phase PWM inverter

Use [tutorial 6](../notebooks/06_inverter.ipynb) to change a winding
resistance and inspect the line currents. The [independent simulator
comparison](inverter_spice.md) focuses on the balanced delta. Both cases
use a two-level bridge with six complementary switches.

## Run the default case

```python
import qtransient as qt
from qtransient.inverter import three_phase_inverter, cycle_metrics
from qtransient.switching import simulate_switched

c, gates = three_phase_inverter()
params = dict(dt=20e-6, t_end=.04, events=gates, align_events=True)
lu = simulate_switched(c, **params)
i_ab = lu.i("Lab")
i_a = i_ab - lu.i("Lca")
v_ab = lu.vdiff("a", "b")
print(len(lu.t) - 1, cycle_metrics(lu.t, i_ab))
```

The default case runs two 50 Hz cycles from zero current. At 20 µs nominal
spacing it takes 2,240 steps, including 240 extra gate boundaries.
The last cycle has 3.8468 A RMS in winding AB, including switching ripple.
Its 50 Hz component is 3.7065 A RMS. The [solver table](../benchmarks/inverter.csv)
records these values for the LU reference.

The same gates run in `qt.simulate(c, dt=20e-6, t_end=.04, events=gates)`,
which is [second order](control.md#checks) and gives 3.8551 A RMS at this
step. A [control](control.md) can take the place of the gate list to close a
loop around the inverter.

**Always pass the gates to the simulator.** The bare circuit lists
the on-resistance of all six devices. Without the initial gate assignments
both devices in every leg conduct. Set `t_end=cycles/fundamental_hz` for
the generated schedule. A longer run holds the last state after the final
event. A shorter run requires trimming later events.

## What the model represents

| Setting | Default | Meaning |
| --- | --- | --- |
| `dc_v` | 48 V | Ideal source `Vdc` from `dc` to ground |
| `carrier_hz`, `fundamental_hz` | 1,000 Hz, 50 Hz | Carrier and reference frequency |
| `modulation`, `phase_deg` | 0.8, 0° | Sine amplitude relative to the carrier and initial phase of A |
| `on_ohm` | 0.1 Ω | Each selected switch conducts in both directions |
| `resistance_ohm` | 6 Ω | One value or a three-element sequence in winding order |
| `inductance_h` | 2 mH | Self inductance of each winding |
| `mutual_h` | +0.4 mH | Signed mutual inductance between every pair |

For each pole `a`, `b` or `c`, the upper switch connects the positive
DC rail to the pole. The lower switch connects the pole to ground. For
example, `Ha` and `La_sw` are complementary. The inactive device has zero
conductance. Simultaneous gate commands apply after the stored sample at
that time. Inductor currents carry through the transition. The model
excludes dead time, diode drops, switching losses and device dynamics.
The PWM command is open loop. No hardware is required.

- **Delta.** Windings run from A to B, B to C, and C to A. For AB the path
  is `a → Lab → xab → Rab → b`. Current entering terminal A is
  $i_{ab}-i_{ca}$. The average $(i_{ab}+i_{bc}+i_{ca})/3$ is the circulating
  component. It cancels in each line-current difference.
- **Floating wye.** Pass `connection="wye"`. Each winding runs from its pole
  to an isolated star point `n`. The first path is `a → La → xa → Ra → n`.
  Read phase voltage as `run.vdiff("a", "n")`. The three winding currents
  sum to zero up to the solver residual.

The dots refer to the first terminals. With identical diagonal $L$ and
off-diagonal $M$, the [inductance matrix](mutual.md) has eigenvalues
$L+2M$ for common current and $L-M$ for each differential mode. Positive
definiteness requires $-L/2<M<L$. Specify zero mutual inductance to remove
magnetic coupling while retaining the electrical connections.

## Change the PWM command

The implementation samples one sinusoidal reference per phase at each
carrier midpoint $t_j=(j+1/2)/f_c$. With offsets $0,-120,+120$ degrees
relative to the specified initial phase, it computes

$$
d_{jp}=\frac{1+m\sin(2\pi f_1t_j+\phi_p)}{2}.
$$

The upper device conducts from $(j+(1-d_{jp})/2)/f_c$ through
$(j+(1+d_{jp})/2)/f_c$. The lower device fills the rest of the period.
The default generator accepts $0\le m\le1$, requires $f_c>2f_1$ and uses a
whole number of carrier periods over the run.

For another **prescribed** control law, replace the gate list with
`pwm_events`. Each row contains the A, B and C duties for one carrier
period. A duty of zero or one holds the corresponding state.

```python
from qtransient.inverter import sinusoidal_duties, pwm_events

star, _ = three_phase_inverter(connection="wye", resistance_ohm=(3, 6, 6))
duty = sinusoidal_duties()
duty[:20] = .5 + .5 * (duty[:20] - .5)  # Half modulation in cycle one
gates = pwm_events(duty, carrier_hz=1000)
run = simulate_switched(star, 20e-6, len(duty)/1000, gates, align_events=True)
print(cycle_metrics(run.t, run.i("La")))
```

### Measuring a cycle

A simple average of the stored samples overweights the short steps beside
switches. `cycle_metrics` uses the last complete period ending at the final
time. It holds each right-endpoint value over its preceding interval, clips
any interval crossing the start of the window and weights by duration.
For this representation it integrates the mean, mean square and complex
50 Hz coefficient directly. The fundamental RMS equals $\sqrt{2}$ times
the magnitude of that coefficient. Pass `fundamental_hz` for other frequencies.
The measurements include any startup transient still present in the window.

## Compare the linear solvers

```python
c, gates = three_phase_inverter()
goal = qt.VoltageTolerance("a", 1e-3, max_refinements=8, on_failure="raise")
scaled = qt.DiagonalScaling(qt.HHLSolver(clock_qubits=6))
approx = simulate_switched(c, 20e-6, .04, gates, scaled, align_events=True,
                           accuracy=goal)
print(approx.accuracy.met, approx.max_error(lu, "a"))
```

Run the full [driver](../examples/inverter_study.py) from the source tree.

```sh
python examples/inverter_study.py --check-circuits --out benchmark-run
python examples/validate_inverter.py --out benchmark-run
```

The second command uses the optional ngspice executable. The first uses
ideal HHL with a 1 mV target at pole A, up to eight corrections per step
and a 20 µs nominal grid over 40 ms. Its two warnings identify runs that
missed the sufficient residual condition. Each number below is a maximum
over the same time grid. Errors compare pole A with sparse LU. See
[the complete data](../benchmarks/inverter.csv) for winding current errors,
condition numbers and estimated post-selection attempts.

| Clock qubits | Original error (mV) | Original bound (mV) | Scaled error (mV) | Scaled bound (mV) |
| ---: | ---: | ---: | ---: | ---: |
| 6 | 0.001520 | 0.999915 | 0.000929 | 0.983863 |
| 7 | 0.000918 | 0.999796 | 0.000708 | 0.998493 |
| 8 | 0.005763 | 7.832529 | 0.000652 | 0.978535 |
| 9 | 15.713651 | 22586.061930 | 0.000557 | 0.831929 |

At eight clock qubits, unscaled HHL missed the sufficient condition at
1,264 steps, although the measured error stayed below 1 mV. At nine it
missed at 1,652 steps and the measured error exceeded 1 mV. All four
scaled runs met the bound. A larger clock register did not consistently
reduce waveform error in this case.

The [bound](switched_accuracy.md) applies only to solver error at the
chosen pole on the specified grid. It does not cover current, PWM design
or integration error. With six clock qubits and scaling, the maximum
winding current discrepancy from LU was 0.389 µA. On the same grid LU
differed from ngspice by 104.300 mA. Step refinement is essential when
interpreting these currents.

The optional `--check-circuits` run compares ideal Qiskit statevectors
against analytic HHL for **the first carrier period only**, with diagonal
scaling and five clock qubits. It checks every node and all three winding
currents within $10^{-8}$ V and $10^{-8}$ A, and requires matching
correction counts. `inverter_circuit_check.csv` records the differences.
The model caches a dense map per segment and uses classical computation
for the gain and residuals. The logical call counts exclude setup and
readout. The study makes no hardware speedup claim.
