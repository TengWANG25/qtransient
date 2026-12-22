# Shot budgets for iterative refinement

The quantum solvers return the solution state |x⟩ with exact amplitudes. On
hardware the amplitudes have to be estimated from measurements on many copies
of |x⟩, which is where the cost of a full solution vector goes
([Aaronson, 2015](https://doi.org/10.1038/nphys3272)). This guide reads |x⟩
out with a finite number of copies, refines the solution until the residual
is small, and lets a controller choose how many copies or HHL runs each
refinement step gets. The [signed voltage measurement](readout.md) answers a
different question: one voltage from a one-bit interference test.

## Reproduce the studies

```bash
python examples/feedback_refinement.py --out benchmark-run/feedback   # about two minutes
python examples/feedback_time.py --out benchmark-run/feedback         # about a minute
python examples/feedback_deadline.py --out benchmark-run/feedback     # a few minutes
python examples/feedback_unseen.py --out benchmark-run/feedback       # about half an hour on two cores
```

Without `--out`, the scripts write to [benchmarks/feedback](../benchmarks/feedback),
where the archived results are. Every run is seeded. The archive was made with
Python 3.13, NumPy 2.5.3 (OpenBLAS 0.3.34), SciPy 1.18.1, Qiskit 2.6.3 and
PYPOWER 5.1.21. The IEEE 118 runs take thousands of sampled steps, so a
different eigensolver build can change late draws and shift those results by
a few percent. The same code run earlier in another environment gave line
results that agree with this archive to about 1e-6, and IEEE 118 results within
26 % for single solves and 16 % for averages.

## Readout and the refinement loop

`qt.tomography` simulates the readout with the vector state tomography of
[Kerenidis and Prakash (2018), Algorithm 4.1](https://arxiv.org/abs/1808.09266):
half of the copies are measured in the computational basis to estimate each
|x_i|, and the other half go to an interference test that fixes the sign of
each entry. `qt.FeedbackSolver` wraps HHL or VQLS with this readout and
refines x ← x + αd until ‖b − Ax‖ ≤ tol ‖b‖, where d is the read-out solution
for the current residual.

```python
import qtransient as qt

ctl = qt.IntegralShots(first=40)
fb = qt.FeedbackSolver(qt.HHLSolver(clock_qubits=5), ctl, tol=1e-8, seed=1)
res = qt.simulate(ckt, 20e-6, 20e-3, solver=fb)   # ckt: the line of examples/line_energization.py
res.solver["copies"], res.solver["hhl_runs"]
```

Iterative refinement is a feedback loop:

| Control term | In the refinement loop |
| --- | --- |
| Plant | the error x* − x, which changes only when a correction is applied |
| Sensor | the residual r = b − Ax, computed exactly on the classical side |
| Actuator | one HHL solve on r / ‖r‖, read out from N copies |
| Gain | the step α that minimizes the new residual, so the residual cannot grow ([test_feedback.py](../tests/test_feedback.py)) |
| Control input | N, the copies spent on the step |
| Measured output | the contraction ρ = ‖r_new‖ / ‖r‖ |

The controllers model the mean of ρ² as θ1 + θ2/N: θ1 is the solver's own
error (for HHL, the finite clock register) and θ2/N the readout error. With
exact readout, HHL contracts the residual by 0.017 per step on the two-section
line and by 0.019 on IEEE 118 (the two systems below), so θ1 is about 3e-4 and
4e-4 ([feedback_systems.csv](../benchmarks/feedback/feedback_systems.csv)) and
can be set to zero. The copies spent per unit reduction of ln ‖r‖ are then
N / (−½ ln(θ2/N)), which is smallest at N = e θ2, where each step multiplies
the residual by exp(−½) = 0.61 (our derivation; the tests check the code's
optimum against it). Many cheap steps beat a few accurate ones.
[Harkness et al.](https://arxiv.org/abs/2609.10250) found the same trade-off
for HHL refinement by sweeping fixed shot counts and precisions.

Two controllers choose N while the loop runs, and neither is told anything
about the system:

- `IntegralShots` changes ln N by 2 · 0.5 · (ln ρ − ln 0.61) after each step, at
  most a factor 2 at a time. This is integral action on the measured
  contraction, the kind of feedback that
  [PI step size control](https://doi.org/10.1007/BF01934091) uses in ODE solvers.
- `KalmanShots` estimates θ2 with a Kalman filter from the measured ρ² and sets
  N to the minimum of the estimated cost, an estimator followed by an optimal
  law, like a [self-tuning regulator](https://doi.org/10.1016/0005-1098(73)90073-3).
  With full trust in the latest measurement this law is N ← e ρ² N, the
  integral controller with a gain of 1. `estimate_floor=True` estimates θ1 too.

**One solve from x = 0 to a residual of 1e-8**, the two-section line (4 nodes,
HHL with 5 clock qubits, the right-hand side at t = 10 ms) and the IEEE 118 DC
power flow matrix (117 buses, κ 2896, 12 clock qubits). Mean of 20 seeded runs
each, from [feedback_sweep_summary.csv](../benchmarks/feedback/feedback_sweep_summary.csv):

| Strategy | Line: copies | Line: vs best fixed | IEEE 118: copies | IEEE 118: vs best fixed |
| --- | --- | --- | --- | --- |
| Best fixed N, found by sweeping | 350 (N = 10) | 1 | 1.25e5 (N = 6042) | 1 |
| `IntegralShots` | 404 | 1.16 | 1.15e5 | 0.92 |
| `KalmanShots` | 425 | 1.22 | 1.75e5 | 1.40 |
| Best fixed N of the other system | 3.38e4 (N = 6042) | 96.8 | no convergence in 3000 steps (N = 10) | |
| Fixed N = 500 | 3600 | 10.3 | no convergence in 3000 steps | |

![Copies to reach a residual of 1e-8 against copies per step, and a whole EMT run](../benchmarks/feedback/feedback_refinement.png)

A fixed copy count does not carry over: the best count for one system costs 97
times as much on the other, or never converges, because θ2 differs by orders
of magnitude between them. Integral control came within 16 % of the best fixed
count on the line and 8 % below it on IEEE 118. The Kalman self-tuner came
within 22 % and 40 %. Two things hold it back, in our reading. The model
ρ² = θ2/N is only rough: ρ² N, which the model holds constant, varies from 1.9
to 17 on the line and falls from 2089 at 3798 copies to 250 at 156016 copies on
IEEE 118 (`rho2_mean`). And the filter tracks the mean of ρ², which a few poor
steps pull up, while the progress of the loop is the sum of ln ρ. Integral
action works on ln ρ itself and needs only that more copies give a smaller
contraction.

**The whole 20 ms line energization**, 1000 solves to a residual of 1e-8 each,
every solve starting from the extrapolated last two solutions unless marked
cold start. Mean of 5 seeded runs, from
[feedback_emt_summary.csv](../benchmarks/feedback/feedback_emt_summary.csv):

| Strategy | Copies | HHL runs | Refinement steps per solve | Max error vs sparse LU (V) |
| --- | --- | --- | --- | --- |
| `IntegralShots` | 2.19e5 | 2.16e6 | 16.8 | 2.1e-07 |
| `KalmanShots` | 2.62e5 | 2.83e6 | 12.0 | 2.2e-07 |
| `IntegralShots`, cold start | 4.15e5 | 4.07e6 | 29.8 | 2.1e-07 |
| Fixed N = 10 | 2.04e5 | 1.94e6 | 20.4 | 3.1e-07 |
| Fixed N = 500 | 2.05e6 | 3.77e7 | 4.1 | 1.3e-07 |
| Fixed N = 6042 | 1.93e7 | 2.69e8 | 3.2 | 2.7e-07 |

Every solve converged. Integral control used 1.07 times the copies of fixed
N = 10, the best count for a single line solve, without being tuned for this
circuit, and the warm start cut its copies by a factor of 1.9. Reading the
state out dominates the cost: with ideal readout, HHL with 5 clock qubits and
2 refinements needs 3000 HHL calls for the same 1000 steps, while read-out
copies and a 1e-8 residual take about 2e6 runs.

Notes:

- Copies are post-selected outputs of HHL. Each costs on average 1/p HHL runs,
  where p is the post-selection probability for that right-hand side. p depends
  on the direction of the residual, which depends on the strategy, so the count
  that minimizes copies need not minimize runs. The next section budgets runs
  directly. Amplitude amplification would lower the runs per copy.
- The readout is sampling tomography, whose copies grow as 1/ε² for an error ε.
  Tomography that uses the state-preparation unitary needs on the order of d/ε
  applications ([van Apeldoorn et al., 2023](https://arxiv.org/abs/2207.08800)).
  With a cost of 1/ε per step the same argument gives an optimal contraction of
  1/e instead of exp(−½) (our derivation).
- Adaptive shot counts are established for variational algorithms, for example
  [iCANS](https://doi.org/10.22331/q-2020-05-11-263). For iterative refinement
  with a quantum linear solver we found fixed per-step precision and shot
  counts, and no study that picks the copies of each step by feedback.
- HHL is noiseless here. The readout is the only noise.

## Counting HHL runs instead of copies

What a quantum computer spends is HHL runs, failed post-selections included.
Every controller also takes `unit="runs"`: it then sets the runs of each step,
and the step gets whatever copies those runs produce (binomial in p; with fewer
than 2 copies, x stays as it was). If p varied from step to step but did not
depend on the budget, the same runs at every step would beat the same copies
at every step by p_g / p_h, the geometric over the harmonic mean of p, and the
integral law above would still be optimal (our derivation; the tests check it).
`SeekingShots` assumes neither: it is extremum seeking on the budget, which
compares the runs spent per unit of ln ‖r‖ reduction at two budgets and moves
towards the cheaper one.

HHL runs to reach a residual of 1e-8 from x = 0, mean of 20 seeded runs, from
[feedback_hhl_runs_summary.csv](../benchmarks/feedback/feedback_hhl_runs_summary.csv):

| Strategy | Line: HHL runs | Line: vs best fixed runs | IEEE 118: HHL runs | IEEE 118: vs best fixed runs |
| --- | --- | --- | --- | --- |
| Best fixed runs per step, found by sweeping | 1476 (30 per step) | 1 | 1.04e9 (4.6e5 per step) | 1 |
| Best fixed copies per step | 2069 (4 per step) | 1.40 | 7.01e9 (2387 per step) | 6.72 |
| `IntegralShots`, copies | 3896 | 2.64 | 7.87e9 | 7.54 |
| `IntegralShots`, runs | 2032 | 1.38 | 4.74e9 | 4.55 |
| `SeekingShots`, runs | 1700 | 1.15 | no convergence in 3000 steps | |
| `KalmanShots`, runs | 4590 | 3.11 | 1.08e10 | 10.4 |

The whole 20 ms line energization, 1000 solves to 1e-8, 5 seeded runs each,
from [feedback_emt_hhl_runs_summary.csv](../benchmarks/feedback/feedback_emt_hhl_runs_summary.csv):

| Strategy | HHL runs | Copies | Refinement steps per solve | Max error vs sparse LU (V) |
| --- | --- | --- | --- | --- |
| `IntegralShots`, copies | 2.16e6 | 2.19e5 | 16.8 | 2.1e-07 |
| Fixed 10 copies | 1.94e6 | 2.04e5 | 20.4 | 3.1e-07 |
| `IntegralShots`, runs | 1.27e6 | 2.25e5 | 17.0 | 2.5e-07 |
| `KalmanShots`, runs | 2.93e6 | 3.80e5 | 10.1 | 1.8e-07 |
| `SeekingShots`, runs | 1.09e6 | 2.28e5 | 24.2 | 3.6e-07 |
| Fixed 30 runs | 8.96e5 | 2.19e5 | 29.9 | 4.1e-07 |

![HHL runs against the budget per step, the post-selection success rate, and a whole EMT run](../benchmarks/feedback/feedback_hhl_runs.png)

Budgeting runs instead of copies cut the runs of integral control by 1.9 times
on the line, 1.7 times on IEEE 118 and 1.7 times over the whole simulation. The
best fixed run budget is still lower, by 1.4 times on the line and 4.5 times on
IEEE 118, because p depends on the budget: on IEEE 118 the copies per run fall
from 5.3e-3 at 4.6e5 runs per step to 3.4e-5 at 1e8 (`success_rate`). Cheap,
coarse steps are paid back by HHL accepting their residuals more often, and the
cheapest fixed budget there took 2248 steps. `SeekingShots` came within 15 % of
the best fixed budget on the line and needed 2.0 times fewer runs than integral
control on copies over the whole simulation. On IEEE 118 it stayed at budgets
of about 1000 runs per step on average, too slow to reach 1e-8 within 3000
steps. It is a local search. The Kalman self-tuner stayed far from the best
fixed budget either way.

## Counting time: a cost per step

On hardware every refinement step costs time whatever its budget: it solves
for a new right-hand side, so it needs a new state-preparation circuit and a
new job. `qt.TimeModel(step_seconds, run_seconds)` counts that, and
`qt.TimeModel.ibm_estimate()` follows IBM Quantum's guide to
[estimating job run time](https://quantum.cloud.ibm.com/docs/en/guides/estimate-job-run-time):
about 2 s of overhead per sub-job plus `rep_delay` and the circuit for every
shot, with a default `rep_delay` of 250 µs on most backends and typical
circuits of 50 to 100 µs. With 100 µs circuits a step costs 2 s and an HHL run
350 µs, so a step is worth c = 5714 runs. An HHL circuit is deeper than a
typical one, which makes runs longer and c smaller.

Every controller takes `step_cost`, in its budget unit, and then minimizes
budget + step_cost per unit of ln ‖r‖ reduction. With θ1 = 0 the best budget is
B* = c / W(c/B0), where B0 is the best budget without the step cost and W the
[Lambert W function](https://doi.org/10.1007/BF02124750), and each step there
contracts the residual by exp(−(1 + c/B*)/2) (our derivation; the tests check
it against a root finder). For the line, with B0 = 33 runs and c = 5714, that
is about 1500 runs per step and a contraction of 0.09 per step instead of 0.61.

- `IntegralShots` aims at ln ρ = −½ − c/(2N) after a step with budget N, which
  has B* as its fixed point without knowing θ2 or p. It also divides its gain by
  1 + c/N, the sensitivity of that error to ln N. Without the division the loop
  oscillates at the default gain of 0.5 once c/N passes 3 (our analysis).
- `KalmanShots` adds the step cost to the cost it minimizes, and `SeekingShots`
  charges it to every step it measures.
- `budget_with_step_cost(b0, c)` gives B*. With b0 = e · dim it is a first budget
  before any measurement.

```python
import math
import qtransient as qt
from qtransient.linsolve.feedback import budget_with_step_cost

tm = qt.TimeModel.ibm_estimate()                          # 2 s per step, 350 us per HHL run
first = budget_with_step_cost(math.e * 4, tm.step_cost)   # 4 unknowns
ctl = qt.IntegralShots(first=round(first), unit="runs", step_cost=tm.step_cost)
fb = qt.FeedbackSolver(qt.HHLSolver(clock_qubits=5), ctl, tol=1e-8, time_model=tm)
res = qt.simulate(ckt, 20e-6, 20e-3, solver=fb)
res.solver["seconds"]
```

Time per solve from x = 0 to a residual of 1e-8 at 2 s per step and 350 µs
per run, mean of 20 seeded runs, from
[time_single_solve_summary.csv](../benchmarks/feedback/time_single_solve_summary.csv):

| Strategy | Line: time (s) | Line: vs best fixed | IEEE 118: time (h) | IEEE 118: vs best fixed |
| --- | --- | --- | --- | --- |
| Best fixed run budget, found by sweeping | 25.2 (2299 runs per step, 9.0 steps) | 1 | 103 (4.6e5 runs per step, 2248 steps) | 1 |
| `IntegralShots`, no step cost | 65.9 | 2.61 | 461 | 4.49 |
| `IntegralShots`, step cost | 25.6 | 1.015 | 465 | 4.53 |
| `SeekingShots`, no step cost | 212 | 8.39 | no convergence in 3000 steps | |
| `SeekingShots`, step cost | 25.1 | 0.994 | no convergence in 3000 steps | |
| `KalmanShots`, no step cost | 46.0 | 1.82 | 1054 | 10.3 |
| `KalmanShots`, step cost | 25.8 | 1.022 | 1336 | 13.0 |

The whole 20 ms line energization at the same timing, 1000 solves, 5 seeded
runs each, from [time_emt_summary.csv](../benchmarks/feedback/time_emt_summary.csv):

| Strategy | Time (h) | Refinement steps per solve | HHL runs | Share of time in step overhead | Max error vs sparse LU (V) |
| --- | --- | --- | --- | --- | --- |
| `IntegralShots`, no step cost | 9.56 | 17.0 | 1.27e6 | 99 % | 2.5e-07 |
| `SeekingShots`, no step cost | 13.6 | 24.2 | 1.09e6 | 99 % | 3.6e-07 |
| `KalmanShots`, no step cost | 5.89 | 10.1 | 2.93e6 | 95 % | 1.8e-07 |
| `IntegralShots`, step cost | 4.01 | 5.5 | 1.01e7 | 76 % | 1.5e-07 |
| `SeekingShots`, step cost | 4.16 | 5.3 | 1.23e7 | 71 % | 1.7e-07 |
| `KalmanShots`, step cost | 4.13 | 4.9 | 1.44e7 | 66 % | 1.6e-07 |
| Fixed 30 runs (fewest HHL runs) | 16.7 | 29.9 | 8.96e5 | 99 % | 4.1e-07 |
| Fixed 3000 runs (least time of 30 to 10000) | 4.09 | 4.8 | 1.45e7 | 66 % | 1.3e-07 |

![Wall-clock time against the budget per step for the line, IEEE 118 and a whole EMT run, and against the time per step](../benchmarks/feedback/feedback_time.png)

Over the whole line simulation, the budgets chosen to minimize HHL runs spent
95 to 99 % of the time on step overhead. With the step cost all three
controllers came within 2.2 % of the best fixed budget for one solve, and over
the whole simulation integral control took 2.4 times less time than without it
(4.0 h against 9.6 h), with 8 times more HHL runs and 3 times fewer steps per
solve. Panel d repeats the single solve for step times from 2 ms to 20 s: from
0.2 s per step on, all three stayed within 15 % of the best fixed budget. At
2 ms per step (c = 5.7) the step cost did not help integral control. On a
machine with slower shots a step is worth fewer runs: one benchmark measured
34 ms per circuit and shot on IonQ's aria-1
([Baglio, 2024](https://arxiv.org/abs/2405.04401)), so a 2 s step there would be
worth 59 runs.

On IEEE 118 every fixed budget that converged used 4.6e5 runs per step or more,
so 2 s steps add 1.2 % at the best budget. The step cost did not help there:
integral control stayed 4.5 times off the best fixed budget, because p depends
on the budget. One solve of the DC power flow at the best fixed budget took
103 h of QPU time at this timing, nearly all of it HHL runs.

## Pacing to the step limit

**Why integral control stays 4.5 times off on IEEE 118.** HHL's ancilla
amplitude for eigenvalue λ is C/λ, so its success rate for a residual r is
about (C/λ_eff)², where λ_eff = ‖r‖ / ‖A⁻¹r‖ is the residual's effective
eigenvalue (eigenvalues scaled as in HHL). On IEEE 118 the measured success
rate matched this within 0.86 % at every budget and seed
([deadline_mechanism.csv](../benchmarks/feedback/deadline_mechanism.csv), second
half of 400-step runs at fixed budgets, 5 seeds). The budget moves the
residual: λ_eff rose from 2.4 at 4.6e5 runs per step to 38 at 4.6e7 (the
matrix's eigenvalues span 0.20 to 583), so p fell from 3.6e-3 to 1.6e-5,
faster than the budget rose. From 1e6 to 4.6e7 runs per step the copies per
step fell from 2136 to 743 while the progress per step, −ln ρ, rose from 0.014
to 0.19. So copies alone do not set the contraction here, and learning how p
changes with the budget would not by itself have fixed it. What holds is that
the progress per HHL run stayed between 0.91e-8 and 1.40e-8 from 1e5 to 4.6e6
runs per step and fell to 4.1e-9 at 4.6e7. Integral control used about 7.5e7
runs per step on average, past that point. Below it, smaller budgets are no
dearer per unit of progress, they only take more steps, so the cheapest plan
is set by the step limit.

**`DeadlineShots`** spends just enough per step to finish within the step limit:

- it aims each step at L* = 1.25 ln(‖r‖ / (tol ‖b‖)) / steps_left, the progress
  the rest of the solve needs with a 25 % margin, raised to step_cost / (2N)
  where steps cost time;
- it follows L* by integral action on ln N, changing it by 0.5 (L* − L) /
  max(L*, L) after a step that made progress L, at most a factor 2 at a time;
- `refine` passes it the starting residual, `tol` and `max_steps` through a
  `begin()` hook;
- `min_copies` sets an optional floor on the copies per step, which with
  `unit="runs"` becomes min_copies / p runs, p learned from the copies the steps
  get. It is off by default: in tuning runs on these two systems, floors of
  0.25 to 1 copy per unknown changed the line's runs by −2 to +14 % and made
  IEEE 118 up to 5 % dearer.

```python
ctl = qt.DeadlineShots(first=348, unit="runs", step_cost=tm.step_cost)   # or step_cost=0
out = qt.refine(A, b, state, ctl, tol=1e-8, max_steps=3000)
```

One solve from x = 0 to a residual of 1e-8, at most 3000 steps, 20 seeded runs,
time or HHL runs over the best fixed budget, from
[deadline_single_solve_summary.csv](../benchmarks/feedback/deadline_single_solve_summary.csv)
(steps free: HHL runs; 2 s per step: time at the IBM estimate above):

| Strategy | Line, steps free | Line, 2 s per step | IEEE 118, steps free | IEEE 118, 2 s per step |
| --- | --- | --- | --- | --- |
| Best fixed budget, found by sweeping | 1307 runs (33 per step) | 25.2 s (2299 per step) | 1.04e9 runs (4.6e5 per step) | 103 h (4.6e5 per step) |
| `IntegralShots` | 1.55 | 1.015 | 4.55 | 4.53 |
| `SeekingShots` | 1.30 | 0.994 | no convergence in 3000 steps | no convergence in 3000 steps |
| `KalmanShots` | 3.51 | 1.022 | 10.4 | 13.0 |
| `DeadlineShots` | 1.18 | 1.022 | 1.010 | 1.009 |

The step limit on IEEE 118, steps free, 20 seeded runs, from
[deadline_step_limit_summary.csv](../benchmarks/feedback/deadline_step_limit_summary.csv).
The best fixed budget is the cheapest whose 20 runs all converged within the
limit.

| Step limit | Best fixed budget (runs per step) | Its HHL runs | `DeadlineShots` HHL runs | Ratio | `DeadlineShots` steps, most |
| --- | --- | --- | --- | --- | --- |
| 1000 | 2.2e6 | 1.50e9 | 1.47e9 | 0.981 | 889 |
| 2000 | 1.0e6 | 1.21e9 | 1.16e9 | 0.962 | 1827 |
| 3000 | 4.6e5 | 1.04e9 | 1.05e9 | 1.010 | 2715 |
| 5000 | 4.6e5 | 1.04e9 | 1.03e9 | 0.984 | 4597 |
| 10000 | 4.6e5 | 1.04e9 | 1.08e9 | 1.038 | 9042 |

The whole 20 ms line energization, 1000 solves, 5 seeded runs each, from
[deadline_emt_summary.csv](../benchmarks/feedback/deadline_emt_summary.csv):

| Strategy | Steps free: HHL runs | Ratio | 2 s per step: time (h) | Ratio | Steps per solve (free / 2 s) |
| --- | --- | --- | --- | --- | --- |
| Best fixed budget, found by sweeping 10 to 10000 runs | 8.96e5 (30 per step) | 1 | 4.09 (3000 per step) | 1 | 29.9 / 4.8 |
| `IntegralShots` | 1.27e6 | 1.41 | 4.01 | 0.98 | 17.0 / 5.5 |
| `DeadlineShots` | 9.78e5 | 1.09 | 4.01 | 0.98 | 40.4 / 5.7 |

![Runs against the budget per step, HHL's success rate against the residual, the step limit, and six cases against the best fixed budget](../benchmarks/feedback/feedback_deadline.png)

On these two systems `DeadlineShots` came within 1.18 times the best fixed budget in all six cases,
against 4.5 times for integral control on IEEE 118, and every solve converged
(its largest error in the 20 ms runs was 6.1e-07 V against sparse LU). Its cost
follows the limit it is given: from 1000 to 10000 steps it stayed between 0.96
and 1.04 times the best fixed budget that fits each limit. Above 3000 steps the
runs no longer fall: the 2.2e5 budget, which needs 4919 steps on average, cost
1.06e9 runs, about the same as 4.6e5 in 2248 steps.

## Networks the controllers had not seen

The controllers above were tuned and tested on the same two systems.
[feedback_unseen.py](../examples/feedback_unseen.py) keeps their settings and
changes only the network. Its rules were
[committed before the first run](https://github.com/TengWANG25/qtransient/commit/0596580):

- six systems in a first set, and five in a reserve set that is used only if a
  controller has to change;
- HHL's clock register is the smallest with 2^m − 1 ≥ κ, at least 5 qubits;
- the reference is the cheapest fixed budget in a sweep of 5 budgets per decade
  whose solves all converge within 3000 steps, measured again with new seeds;
- a controller passes if all its solves converge and its mean cost is at most
  1.25 times the reference on every system, both in HHL runs and in time.

**First set: `DeadlineShots` missed on two of the six systems.** It cost 1.31
times the reference on IEEE 300 and 1.99 times on the 8 x 8 grid (1.29 and 2.04 in
time), and at most 1.09 times on the other four. It assumes that a smaller
budget per step never costs more per unit of progress, so with steps free it
used 2307 to 2472 of the 3000 steps on average on the five networks of this set.
On the 8 x 8 grid the best fixed budget takes 56 steps, and one that takes 762
steps costs 2.15 times as much (panel a of the figure).

**`PredictiveShots`** is a model predictive controller
([Rawlings, Mayne and Diehl, 2017](https://sites.engineering.ucsb.edu/~jbraw/mpc/)):
it simulates the solve at several budgets and applies the cheapest one.

1. `DeadlineShots`, with a limit of 200 steps, runs until the relative residual
   is 0.3.
2. Five products of MINRES
   ([Paige and Saunders, 1975](https://doi.org/10.1137/0712047)) improve that
   solution to x. This x solves a nearby system exactly, Ay = Ax, so it is a
   manufactured solution
   ([Roache, 2002](https://doi.org/10.1115/1.1436090)). When x is known, so is
   HHL's output at every step: the state is the error (x − y) / ‖x − y‖, and the
   success rate is (g ‖x − y‖ / ‖A(x − y)‖)², where g is HHL's rotation constant
   times the spectral radius of A (`HHLSolver.inverse_gain`).
   `qt.simulate_refinement` runs the refinement loop this way, with sampled
   readout and without a quantum solver.
3. The controller simulates the solve at the present budget and at doublings and
   halvings of it until the cost exceeds 1.5 times the lowest. Each budget is
   repeated until its standard error is 5 % (at most 64 times), and budgets that
   need more than 80 % of the steps left are excluded. The largest budget within
   one standard error of the cheapest is chosen, the one-standard-error rule of
   model selection
   ([Hastie, Tibshirani and Friedman, 2009, section 7.10](https://hastie.su.domains/ElemStatLearn/)).
4. If the chosen budget is below the one in use, the solve starts again from
   x = 0, as the simulated ones did. The steps already made stay in the count.
5. The budget then stays fixed unless the measured runs per unit of progress
   show that the solve would miss the step limit. In a time-domain run the choice
   is repeated after 8, 16, 32, ... solves by simulating the last 8.

```python
ctl = qt.PredictiveShots(first=348, solver=hhl, unit="runs", step_cost=tm.step_cost)   # hhl: prepared for A
out = qt.refine(A, b, state, ctl, tol=1e-8, max_steps=3000)
ctl.plan.budget, ctl.plan.steps, ctl.products
```

It was developed on the first set and the two tuned systems, so those eight do
not test it. Its code and settings were
[committed](https://github.com/TengWANG25/qtransient/commit/32a6ca7), under the
name `RehearsedShots`, before the reserve set was run for the first time.

**Reserve set: `PredictiveShots` passed on all five systems**, at 1.00 to 1.13
times the reference in the ten comparisons of single solves and 1.02 to 1.03
times in the two for the whole run of the 8-section line. `DeadlineShots` missed
on the 16 x 16 grid, at 4.40 and 4.56 times.

One solve from x = 0 to a residual of 1e-8: cost over the reference in HHL runs
with steps free / in time at 2 s per step. Bold is above 1.25. 50 seeds, or 20
for IEEE 118, IEEE 300 and the 16 x 16 grid. From
[unseen_summary.csv](../benchmarks/feedback/unseen_summary.csv) and
[unseen_systems.csv](../benchmarks/feedback/unseen_systems.csv).

| System | Unknowns | κ | Best fixed budget, steps free: runs per step (steps) | `IntegralShots` | `DeadlineShots` | `PredictiveShots` |
| --- | --- | --- | --- | --- | --- | --- |
| *First set* | | | | | | |
| IEEE 14 | 13 | 119 | 398 (767) | **5.15** / **1.37** | 1.09 / 1.06 | 1.12 / 1.00 |
| IEEE 30 | 29 | 493 | 4.0e4 (355) | **3.15** / **2.84** | 1.07 / 1.03 | 1.05 / 1.07 |
| IEEE 57 | 56 | 799 | 1.6e5 (497) | **4.16** / **4.09** | 0.90 / 0.98 | 1.08 / 1.11 |
| IEEE 300 | 299 | 1.1e5 | 4.0e9 (324) | **2.18** / **2.35** | **1.31** / **1.29** | 1.03 / 0.98 |
| Grid 8 x 8 | 63 | 595 | 2.5e7 (56) | 1.08 / 1.09 | **1.99** / **2.04** | 1.01 / 1.01 |
| Series RLC circuit | 2 | 19.9 | 1000 (9) | 1.03 / 1.07 | 1.08 / 1.06 | 1.20 / 0.97 |
| *Tuned systems* | | | | | | |
| 2-section line | 4 | 6.8 | 40 (38) | **1.40** / 1.00 | 1.04 / 1.03 | 0.99 / 1.03 |
| IEEE 118 | 117 | 2896 | 4.0e5 (2577) | **4.62** / **4.60** | 1.03 / 1.03 | 1.14 / 1.12 |
| *Reserve set* | | | | | | |
| 9-bus | 8 | 59.1 | 1585 (195) | **1.52** / 1.08 | 1.14 / 1.03 | 1.00 / 1.07 |
| 24-bus RTS | 23 | 184 | 2.5e4 (462) | **1.39** / **1.36** | 0.89 / 0.96 | 1.02 / 1.06 |
| 39-bus | 38 | 1580 | 1.0e6 (508) | **1.83** / **1.80** | 0.95 / 1.06 | 1.08 / 1.09 |
| Grid 16 x 16 | 255 | 3318 | 1.6e9 (58) | 1.10 / 1.12 | **4.40** / **4.56** | 1.02 / 1.00 |
| 8-section line | 16 | 6.8 | 25 (527) | **2.51** / 1.05 | 1.08 / 1.07 | 1.13 / 1.04 |

Whole time-domain runs, 5 seeds, from
[unseen_emt_summary.csv](../benchmarks/feedback/unseen_emt_summary.csv):

| Run | `IntegralShots` | `DeadlineShots` | `PredictiveShots` |
| --- | --- | --- | --- |
| Series RLC circuit, 5 ms, 500 solves (first set) | 1.03 / **1.25** | 1.07 / 1.16 | 1.07 / 1.03 |
| 2-section line, 20 ms, 1000 solves (tuned) | **1.46** / 1.00 | 1.13 / 1.00 | 1.04 / 1.03 |
| 8-section line, 20 ms, 1000 solves (reserve set) | **2.24** / 1.01 | 1.02 / 1.03 | 1.03 / 1.02 |

![Cost of fixed budgets against the steps they take, and DeadlineShots and PredictiveShots over the best fixed budget on 13 systems](../benchmarks/feedback/feedback_unseen.png)

**Where `PredictiveShots` misses.** On small grids the cost of a fixed budget
rises and then falls again as the budget shrinks, so there is a second minimum at
thousands of steps. The controller searches outwards from the present budget and
stops where the cost is 1.5 times the lowest, so it does not find that minimum.
Two sets of runs were added after the test to look for this case
(unseen_summary.csv). With 3000 steps allowed it did no harm: on four grids from
4 x 4 to 7 x 7 the cost was 1.02 to 1.05 times the reference, because budgets that
small left some solves unfinished. With 10,000 steps allowed and steps free,
`PredictiveShots` cost 1.37 times the reference on the 5 x 5 grid. On the 6 x 6 grid
it cost 1.05 times, against 0.81 for `DeadlineShots` and 0.70 for `SeekingShots`.

**HHL runs are not the whole cost.** Every refinement step also takes products
with A on the classical computer, and so do the simulations. MINRES alone, without
a preconditioner, reaches the same residual in 2 to 669 products
(unseen_systems.csv). On 11 of the 13 systems that is fewer products than the best
fixed budget takes steps, and `PredictiveShots` adds 646 to 38,625 products per
solve. On these networks a classical solver alone therefore does less classical
work than the loop around HHL. The two exceptions are IEEE 300 (324 steps against
669 products) and the 16 x 16 grid (58 against 88), at 1.3e12 and 9.2e10 HHL runs
per solve. GMRES, which keeps every direction, needs only 252 products on IEEE 300.
The controllers answer how to spend HHL runs, not whether to use HHL.
[HHL inside a classical solver](hhl_krylov.md) takes up that question.

**Related work.** [Harkness et al. (2026)](https://arxiv.org/abs/2609.10250)
analyse iterative refinement around a quantum linear solver with tomography at a
fixed precision per step, and test HHL with a fixed number of shots per step.
[Miyashita and Shimada (2026)](https://arxiv.org/abs/2602.09696) run HHL once, on
the small eigenvalues only, to start a conjugate gradient solve.

## Limitations

- `FeedbackSolver` models only the sampling noise of the readout and the
  post-selection of HHL.
- The largest system has 299 unknowns. `PredictiveShots`' settings were chosen on
  eight systems and tested on five others. With steps free, `SeekingShots` left
  solves unfinished after 3000 steps on 10 of the 13 systems.
- `TimeModel` has two numbers, a time per step and a time per HHL run. It has
  no queue waits, no compile time that grows with the circuit, and no batching
  of several refinement steps into one job. Its default per-run time is that of
  a typical IBM circuit, not of a compiled HHL circuit.
- `DeadlineShots`' update rule and its default of no copies floor were picked
  in tuning runs on the line and IEEE 118. Its cost follows the step limit it is
  given: with steps free and a loose limit it takes many steps (about 8900 on
  IEEE 118 with a 10000-step limit), and on the 16 x 16 grid it cost 4.4 times the
  best fixed budget.
- `PredictiveShots` needs HHL's rotation constant and a matrix that the classical
  computer can multiply by. Its simulations leave out the error of the finite
  clock register.
