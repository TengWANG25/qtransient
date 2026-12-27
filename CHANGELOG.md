# Unreleased

- Compare the grid-forming inverter with PSCAD. The results of three cases with four time steps each are archived, so the comparison runs without PSCAD. In a voltage sag PSCAD's current is up to 194 A of 2.08 kA off at a 20 µs step, because its control blocks act one step late. A copy of the controls that acts just as late in qtransient makes the same error, so both programs solve the same equations. See the [guide](docs/grid_forming.md#against-pscad).

# 1.0.0rc8 · Release candidate

- Turn a power flow case into a circuit with three phases. `powerflow.to_circuit` builds the lines, transformers, loads, shunts and generators of a case, and a run with `start="steady"` begins at the operating point of the power flow. Lines have travelling waves if these need at least 50 µs. Generators are voltage sources, or synchronous generators with typical or your own data, or inverters. `groups` sets the vector groups of transformers, `breakers` puts switches at both ends of a branch, and `leave_out` makes room for your own devices. Seven IEEE cases with up to 300 buses start within 2.1e-4 per unit of their power flow at a 50 µs step. In the IEEE 39-bus case the fault currents at all buses agree with symmetrical components to within 3e-5 of their size at a 20 µs step. The frequencies of its ten generators agree with ANDES to within 0.05 Hz during a fault and 0.04 Hz after it, see the [example](examples/ieee39_fault.py). See the [guide](docs/case_to_circuit.md).
- Read PSS/E files. `powerflow.load_psse_raw` turns a RAW file of revision 30 or 32 to 35 into a power flow case, with transformers that have two or three windings. It stops with an error if a DC line or a FACTS device is in service, unless `leave_out` names its kind. In 75 public files with up to 2,007 buses a new solution agrees with the voltages that PSS/E stored to within 1e-4 per unit. A case now has the optional fields `frequency_hz` and `gen_z_pu`, and `write_psse_raw` takes the frequency from the case. See the [guide](docs/psse.md).
- Start large grids in steady state. The search for the operating point uses `angle_deg` of the generators as a first guess, so grids with angles far apart find it. In an island whose generators have no source beside them, the search could end where all voltages have the opposite sign. Then the angles were 180 degrees off from `angle_deg`, while powers and currents were right. This happened in the IEEE 39-bus system and no longer does.
- Start generators without a load in steady state. A generator whose load was only a large resistor could stop at the first step with "found no solution". One with `p_w=0` and a governor could stop because its turbine power was below zero by a rounding error. Neither happens any more.
- Couple coils faster. `add_transformer` and `add_mutual_inductance` no longer slow down as the circuit grows.

# 1.0.0rc7 · Release candidate

- Start a run in steady state. With `simulate(..., start="steady")` everything has been in operation for a long time when the run begins, so a fault can come right away. In an [example](examples/cable_switch_off.py) a breaker switches off a cable with a shunt reactor. From rest one of its poles opens after 908 ms, from the steady state after 4 ms. The start follows from phasors for the trapezoidal rule, so nothing has to settle. If a source is a function of your own, its attribute `before_start` tells what it was before. At a 20 µs step the current of a line that trips and recloses is within 7.8 A of 1.92 kA of the exact solution. Diodes and user-defined models carry no current at t = 0 and join then. See the [guide](docs/steady_start.md).
- Start generators, motors and inverters at the operating point of a power flow. With `start="steady"` a generator delivers `p_w` at the voltage `v_pu` from the first sample on, or what the others leave if it has no `p_w`. Inverters deliver their powers or follow their droops, also with a battery on the DC side, and motors with `running=True` turn with their loads. In an island the droops decide on the frequency. Three IEEE networks with up to 54 generators start within 2e-6 per unit of their power flow at a 50 µs step, and in a balanced network nothing moves until something changes. An [example](examples/two_area_system.py) trips a line between two areas, and in the first second the power agrees with ANDES to within 0.4 MW of 400 MW. `start_s` of a grid-forming inverter is now `None` by default. A run from rest still starts the inverter after 50 ms. See the [guide](docs/steady_start.md#start-from-a-power-flow).
- Support SciPy 2.0, whose first release candidate came out in December 2026. It deprecates sparse matrices such as `csr_matrix`, so the package now uses sparse arrays. Results stay the same bit by bit. `make_ybus`, `make_b_xb`, `make_bdc` and `VoltageProbe.matrix` give a `csr_array`, and a custom solver receives a sparse array. If your code multiplies one of them with `*`, write `@` instead, because `*` multiplies arrays entry by entry. The solvers still accept sparse matrices. See the [migration notes](docs/api_compatibility.md#migration-notes).
- Run the tests with the pre-releases of NumPy and SciPy too. The DC power flow of PYPOWER 5.1.21, with which some tests and examples compare, fails in SciPy 2.0. They now call it through a [short function](examples/pypower_dc.py) that corrects it.

# 1.0.0rc6 · Release candidate

- Add grid-forming inverters. `Circuit.add_grid_forming_inverter` puts an inverter into a network that makes its own voltage, so a battery can supply an island alone, share a load with other sources or work on a grid. Droops set its frequency and its voltage as in the model REGFM_A1, and its current stays below a limit at every instant. It joins a live network without a jump or builds up a voltage itself. With `dc` it takes its power from a DC side, such as a battery. A control changes `p_w`, `q_var` and `v_pu` with `now.set`. The simulation solves its equations together with the network, also with the simulated quantum solvers. At a 20 µs step its current through a voltage sag is within 0.045 A of 2.08 kA of the exact solution. An [example](examples/data_center_island.py) lets a data center leave the grid. See the [guide](docs/grid_forming.md).
- Add single-phase motors with a run capacitor. `Circuit.add_single_phase_motor` adds one motor of an air conditioner or, with `units`, many equal ones. Without further data it is a typical motor, whose stall voltage of 60 % fits laboratory tests. `qt.compressor_load` gives the pulsating torque of a piston compressor. Results give the current, voltage, power, speed and torque. A control changes the load or the number of motors with `now.set`, so it can act as a thermal protection. At a 20 µs step the current through a voltage sag is within 0.036 A of 220 A of the exact solution. An [example](examples/delayed_voltage_recovery.py) shows how 1,260 stalled air conditioners delay the recovery of the voltage. See the [guide](docs/single_phase_motor.md).

# 1.0.0rc5 · Release candidate

- Add induction motors. `Circuit.add_induction_motor` takes the per-unit data of a squirrel-cage motor with one or two cages, its inertia and the torque of its load. The motor starts from standstill, or it turns from the beginning with `running=True`. Results give its currents, speed, torque and power, and a control changes the load with `now.set`. The simulation solves its equations together with the network, also with the simulated quantum solvers. At a 20 µs step the current of a motor start, 449 A at its peak, is within 0.013 A of the exact solution. PSCAD ran [two cases](docs/induction_motor.md#against-pscad) with four time steps each, and both programs approach the same solution. The [motor example](examples/motor_start.py) uses the new element. See the [guide](docs/induction_motor.md).
- Add synchronous generators. `Circuit.add_synchronous_generator` takes the reactances, time constants and inertia of a data sheet. `qt.SEXS` and `qt.TGOV1` are its exciter and its governor with a turbine. The generator starts without a load, or with `p_w` in steady state at its load. Results give its currents, speed, rotor angle, voltage, power, torque and field, and a control changes the set-points with `now.set`. The simulation solves all these equations together with the network, also with the simulated quantum solvers. At a 20 µs step the current of a generator that picks up a load, 4.30 kA at its peak, is within 0.099 A of the exact solution. PSCAD ran [three cases](docs/synchronous_generator.md#against-pscad) with four time steps each, and both programs approach the same solution. The [standby generator example](examples/standby_generator.py) feeds a data center and starts a chiller. See the [guide](docs/synchronous_generator.md).
- Leave states of a user-defined model whose names begin with an underscore out of the results.

# 1.0.0rc4 · Release candidate

- Add user-defined models. `Circuit.add_model` takes a function `f(t, v)` or an object of a subclass of the new `Model`, which gives the currents of the device and the derivatives of its states. The simulation solves these equations together with the network at every step, so a nonlinear device acts without a delay and the result stays second order. At a 20 µs step the current of an induction motor, 559 A at its peak, is within 0.020 A of the exact solution. A model can change after a sample, for example to trip, and a control changes its attributes with `now.set`. An [example](examples/motor_start.py) starts a motor and takes it through a fault. See the [guide](docs/models.md).
- Run controls, inverters, batteries and user-defined models with every linear solver, also with the simulated quantum solvers. They leave the nodal matrix as it is, so the solver prepares it once. Until now these runs needed the default solver. Diodes and changes of switches and resistors still do.

# 1.0.0rc3 · Release candidate

- Publish the package on PyPI, so that `python -m pip install qtransient` installs it.
- Support Python 3.15. In Python 3.15.0 AC power flow failed with an `LUSolver` object that had been used before, because `copy.deepcopy` works differently in that version.
- Add transmission lines on which waves travel. `Circuit.add_line` takes the length and the resistance, inductance and capacitance per kilometre, for one conductor or for the positive and the zero sequence of three phases. Every run of `simulate` accepts them, with switches, diodes and controls or with a simulated quantum solver. In [six runs](docs/line.md#against-pscad) they give the same samples as PSCAD's Bergeron model, up to rounding errors. With travel times of whole steps, a line that trips and recloses comes within 8 A of 1.94 kA of the exact solution at a 20 µs step. See the [guide](docs/line.md).
- Add three-phase transformers. `Circuit.add_transformer` takes the numbers of the nameplate and a vector group such as `"Dyn11"`. It covers all 54 combinations of wye and delta windings with their clock numbers, winding resistance, magnetizing current, core loss and grounded or isolated neutrals. Results give the currents into the terminals, the neutrals and the delta windings. In [eight runs](docs/transformer.md#against-pscad) it gives the same samples as PSCAD's classical transformer model, up to rounding errors. See the [guide](docs/transformer.md).
- Add diode rectifiers. `Circuit.add_rectifier` builds a bridge for three phases or a single one, with optional snubbers. Results give the line currents, the DC current and the current of each diode. PSCAD ran [six circuits](docs/rectifier.md#against-pscad) with four time steps each. Both programs approach the exact solution, and at a 20 µs step they are at most 0.38 A and 0.45 V apart. The loop for events now also damps the step after a change that comes late in its own step. Until then a diode that turned off there could leave a voltage that alternated in sign from sample to sample. See the [guide](docs/rectifier.md).
- Add grid-following inverters. `Circuit.add_grid_following_inverter` puts a solar or battery inverter with an averaged bridge into a network: its filter, a phase-locked loop, current control and a current limit. Active and reactive power are numbers or functions of time, and a control changes them during a run with the new `now.set`. `now.signal` reads the power, voltage and frequency that the inverter measures, and `run.signals` keeps them. The controls act without a delay of one time step, so the result stays second order: at a 20 µs step the current through a voltage sag is within 0.21 A of 1.90 kA of the exact solution. On a weak grid an oscillation grows at the rate that eigenvalues predict. PSCAD ran [three cases](docs/grid_following.md#against-pscad) with four time steps each. Its control blocks act one step late, and as the step shrinks it approaches the same solution. See the [guide](docs/grid_following.md).
- Add batteries and a DC side for the grid-following inverter. `Circuit.add_battery` takes the open-circuit voltage over the state of charge, the capacity, the resistance and optional RC pairs, and `run.signals` has the state of charge. With the new argument `dc` an inverter takes its power from two DC nodes, and their voltage limits its bridge. When it is too low, the reactive power gives way first. The result stays second order in the time step, also through a short circuit: at a 20 µs step the current of an almost empty battery storage is within 0.054 A of 1.39 kA of the exact solution. PSCAD ran [two cases](docs/battery.md#against-pscad) with four time steps each. Its battery and its control blocks act one step late, and as the step shrinks it approaches the same solution. See the [guide](docs/battery.md).
- Close control loops. `simulate(..., control=f)` calls the function `f` after every sample. It reads voltages and currents and acts on switches, resistors and sources, also at instants between two samples. `simulate(..., events=[...])` makes changes at known times, `add_diode` adds diodes and `add_switch` a switch that can start open. `qtransient.control` has a PI controller with output limits and a decorator for digital sampling. A step is cut at every change, and the method stays second order. In [seven checks](docs/control.md#checks) against exact solutions and ngspice a fault clearing at a 20 µs step is off by 33 mV of 79 V, where `simulate_switched` is off by 1.56 V. The front page now runs its fault and inverter examples with `qt.simulate`.
- Require SciPy 1.11. SciPy 1.10 can crash Python in a sparse LU factorization on AMD Zen 5 processors, such as the Ryzen 9000 series. Its OpenBLAS 0.3.18 does not know them and falls back to an old kernel.
- Make Qiskit optional. Simulation and power flow need only NumPy and SciPy. The simulated HHL and VQLS solvers calculate with NumPy too. Building circuits, gate counts, finite shots, noise and device studies need the new `quantum` extra and say so if Qiskit is missing.
- Put simulation first on the front page, on the PyPI page and on the documentation home page. They open with a [230 kV line energization](examples/first_simulation.py), list what the simulator can and cannot do and show how it was checked. The solver studies moved to [Quantum solver research](docs/quantum_solvers.md). The tests run every example on the front page without Qiskit and compare its output.
- Score any linear solver, quantum or classical, on [14 linear systems](docs/linear_systems.md) from EMT and power flow runs with 2 to 299 unknowns. `linear_systems` returns them, each with the largest imbalance of current or power that the simulation allows. `score` runs a function `solve(A, b)` or a solver of this package and calls it again until the limit is met. It adds up the costs and compares the calls with the products that the classical solver GMRES needs. In the [first results](docs/linear_systems.md#first-results) GMRES is far ahead of HHL and QSVT. `QSVTSolver` has the new option `kappa`, which makes the circuit shorter by leaving out the smallest eigenvalues, and `HHLSolver.info()` has `matrix_uses` too.
- Add the quantum linear solver of [NWQLib](https://github.com/pnnl/NWQLib), a library from Pacific Northwest National Laboratory. `QSVTSolver` applies a polynomial close to 1/x to the matrix by quantum singular value transformation. It needs no clock qubits and takes eigenvalues of either sign. At the same accuracy HHL has to use the matrix at least 2.7 to 7.3 times as often in [four cases](docs/qsvt.md#against-hhl), a line and the IEEE 14-bus power flow with and without scaling. Neither is faster than sparse LU. It needs Python 3.12 and the new `nwqlib` extra. See the [guide](docs/qsvt.md).
- Read a full solution vector out from a finite number of copies with `tomography` (vector state tomography) and refine it with `FeedbackSolver` until a residual tolerance. `FixedShots`, `IntegralShots`, `KalmanShots`, `SeekingShots` and `DeadlineShots` set the copies or HHL runs of each refinement step, and `TimeModel` adds a cost per step and per run. See the [shot budget guide](docs/feedback.md) and the [archived runs](benchmarks/feedback).
- Test the shot controllers on [11 systems they were not tuned on](docs/feedback.md#networks-the-controllers-had-not-seen), by rules committed before the runs. `DeadlineShots` missed its mark, 1.25 times the best fixed budget, on IEEE 300 and on two synthetic grids (1.3 to 4.6 times). The new `PredictiveShots` simulates the refinement classically at several budgets (`simulate_refinement`) and passed on the five systems kept for its test, at 1.00 to 1.13 times. `HHLSolver.inverse_gain` gives the constant in HHL's success probability.
- Put [HHL inside a classical Krylov solver](docs/hhl_krylov.md) on the same 13 systems, by rules committed before the runs. HHL pays off on none: a run would have to finish in 0.12 ns or less, and one whole sparse LU solve takes less time than one HHL run. On grids from 63 to 16,383 unknowns, a solver that never fails halves GMRES's products with about 1.1e4 copies of the solution state whatever the size.
- Repeat the copy count on [44 PGLib networks](docs/hhl_krylov.md#transmission-networks) of 1354 to 78,484 buses, by rules committed before the run. With the read-out of the grids the copies grow as n^0.62, because the slow modes sit on few buses. A reference state learned from earlier cycles keeps the count level, and eliminating buses with a negative diagonal brings the French networks in line. Sparse LU still does at least 24 times less work than GMRES on all of them.
- Count what [one line flow](docs/one_line_flow.md) takes instead of the whole solution on the same 44 networks, by rules committed before the run. Amplitude estimation on the best quantum solver with known constants needs 1.4 to 41 million queries for an error of 1 %. To match sparse LU each would have to finish in 2.6 ns or less, against about 1 µs for one cycle of error correction today. With every constant set to one it still falls short.
- Credit the square root of the condition number in that count to Wang (2017). The guide had called it our derivation. A new script tests [why it is enough](docs/one_line_flow.md#why-the-square-root-is-enough): on 41 of the 44 networks the solver of Dalzell (2024) reaches the state of the flows in the number of queries that the proof gives. On the other three, which keep negative eigenvalues, it remains an assumption.
- Say how much longer [one line flow](docs/one_line_flow.md) takes than sparse LU: at least 378 times as long on every network, and at least 13,000 times on the 21 models of real grids. One use of the state alone takes longer on 29 networks, so sharing the uses between quantum computers does not help there. Continued far beyond the data, the trend of the synthetic networks reaches sparse LU at about 10⁸ buses. The new [gap.csv](benchmarks/one_line_flow/gap.csv) holds the factors. With only the proven steps the factor is 587, which the guide had rounded up to 588.
- Credit the [original sources of the 44 PGLib networks](docs/one_line_flow.md#networks) in both guides that use them, as the file headers ask.
- Add `simulate(..., start="pscad")`, which forms the sample at t = 0 from two backward Euler half steps, and a [PSCAD/EMTDC 5.0.2 benchmark](docs/pscad.md) that this start reproduces to under 1e-12 V in nine runs. `constant`, `step` and `sine` record their value before t = 0. The voltage accuracy bound still requires the default start.
- Add statistical switching studies (`closing_angle_peaks`, `two_percent_value`, `exceedance_probability`), ideal canonical amplitude estimation (`qtransient.qae`) and a resource estimate for a reversible EMT oracle (`qtransient.resources`). See [statistical switching](docs/statistical_switching.md).
- Export a power flow case as a PSS/E RAW revision 33 file with `powerflow.write_psse_raw`, with [scripts to compare with PSS/E](docs/psse.md).
- State in the README that each in-service island needs a reference or online PV bus, which 1.0.0rc2 already resolves per island.

# 1.0.0rc2 · Release candidate

- Keep the original circuit matrix, right-hand side and solution intact during refinement. Both integrators now check for nonfinite currents at prescribed nodes and use scaled residual norms.
- Align built-in steps with coincident switching events at floating-point precision. A step at 5 µs on a 1 µs grid now reaches the load before a switch opens after that sample.
- Resolve a reference for each active network island. Preserve its angle during AC flat starts, ignore generator voltage targets at PQ buses and reject invalid bus types and fractional identifiers. Stop the fast decoupled iteration before accepting a nonpositive voltage magnitude.
- Stabilize HHL rotation selection at clock-grid boundaries and retain small nonzero Pauli terms in VQLS estimator calculations. Require a single finite real vector for quantum solves.
- Preserve the source directory structure in the offline guide. Check local links in the homepage, Markdown files and tutorial notebooks during the build.

# 1.0.0rc1 · Release candidate

- Define a [proposed 1.x compatibility policy](docs/api_compatibility.md). Test public call signatures, result fields, voltage conventions, solver extensions and power flow. Run the original 0.3.0 tests against an installed wheel in CI.
- Reset solver state after failed setup. Preserve complex components and accept single-precision inputs in standalone sparse LU. Reject invalid solver output before real-valued transient and power-flow calculations. Require a nonnegative integer iteration budget in fast decoupled AC power flow.
- Add a [replication protocol](docs/replication.md), a JSON result with explicit skip reasons and a research replication issue form.
- [Rehearse the IBM experiment locally](docs/hardware.md#rehearse-a-physical-trial-locally). Verify the archived circuits, receipt, polarity order and individual bits when replaying a run. No physical device data are included.

# 0.9.0a1 · Development preview

- Compile batches of signed HHL readouts, inspect routing and decode ordered V2 sampler results.
- Compare [12 local device simulations](docs/hardware.md) using historical Lima and Manila snapshots. Explore the results in [tutorial 9](notebooks/09_hardware.ipynb) and the interactive documentation.
- Prepare a separate opt-in IBM Runtime pilot with an explicit shot budget, saved circuits and a job receipt. No physical device results are included.
- Check [16 RC endpoint calculations](docs/readout_spice.md) against an analytical solution and ngspice. Verify [26 hybrid AC and DC runs](docs/mesh_validation.md) against PYPOWER and independently reconstruct branch powers.

# 0.8.0a1 · Development preview

- Add [signed HHL](docs/signed_hhl.md) for nonsingular symmetric systems with either sign of eigenvalue. The existing positive definite solvers keep their original matrix requirements.
- Allow a caller-supplied Newton solver, including symmetric dilation and sparse Schur elimination. Report classical factor storage and work alongside ideal quantum resource estimates.
- Generate [synthetic meshes](docs/synthetic.md) with known DC angles. Compare [72 power flows](benchmarks/large_networks.csv), including missed tolerances and the 300-bus indefinite DC case. Explore the comparisons in [tutorial 8](notebooks/08_scaling.ipynb).
- Handle common extreme changes of units during quantum norm recovery and reject complex right-hand sides. Preserve solver labels and reduced gate counts in EMT reports.

# 0.7.0a1 · Development preview

- Extract a fixed-network nodal system and its sparse LU voltage with `voltage_probe`.
- Estimate a [signed voltage](docs/readout.md) with a one-bit HHL interference measurement. Decode stored counts, inspect target circuits and run a supplied V2 sampler. The original `sample_hhl` probability interface remains available.
- Compare [36 finite-shot estimates](benchmarks/readout.csv) with analytic and density-matrix predictions. The optional `noise` extra enables Qiskit Aer.
- Explore shot uncertainty and bias in [tutorial 7](notebooks/07_readout.ipynb) and the offline documentation. All published experiments use simulators.

# 0.6.0a1 · Development preview

- Define signed [mutual inductances](docs/mutual.md) for multi-winding groups. Both transient integrators and both solver-error bounds include the coupling.
- Model a [two-level three-phase inverter](docs/inverter.md) with a delta or floating-wye load. Generate sinusoidal PWM or specify per-leg duties. Compute duration-weighted RMS and fundamental RMS on variable grids.
- Compare eight analytic HHL configurations, check a carrier period with ideal Qiskit and [compare three winding currents with ngspice](docs/inverter_spice.md).
- Explore an unbalanced delta in [tutorial 6](notebooks/06_inverter.ipynb) and the offline documentation.

# 0.5.0a1 · Development preview

- Open or reclose resistor branches exactly with `SwitchEvent`. Insert scheduled events between nominal samples with `align_events=True`. Strict grid checks remain the default.
- Bound solver errors across switching boundaries and vary the correction count using `VoltageTolerance`. See [the derivation](docs/switched_accuracy.md).
- Compare a 48 V fault with continuous state equations in [tutorial 5](notebooks/05_fault_clearing.ipynb). Explore the effect of time step in the offline documentation.
- Check three circuits against [ngspice](docs/spice.md) on three grids. The external executable is optional.

# 0.4.0rc1 · For review

- Wrap a solver with `DiagonalScaling` and compare the original and scaled systems with `benchmark`. See [the paired study](docs/benchmarking.md).
- Compare load voltage and branch current with [independent state equations](docs/validation.md).
- Run the classical [polar Newton reference](docs/power_flow.md). Power flow matrices now disconnect type-4 buses and omit their shunts. The fast decoupled solver skips empty subproblems.
- Try the separate [switched-circuit](docs/switching.md) and [finite-shot](docs/measurement.md) modules. These APIs are experimental.
- Added a fourth notebook and expanded the offline benchmark explorer. Existing fixed-topology examples and the original 36-row dataset remain available.

# Changes in 0.3.0

## EMT

- `voltage_gain` computes a finite-horizon gain from nodal current residuals to the voltage at one unknown node. The derivation and scope are in [the accuracy notes](docs/accuracy.md).
- Pass `accuracy=VoltageTolerance(...)` to `simulate` for adaptive corrections. The default remains a single call per step unless the solver itself uses refinement.
- `compare_histories` separates candidate solves along the LU trajectory from a simulation with the candidate's own feedback. The [benchmark](examples/emt_accuracy.py) checks two circuits, two line time steps and four HHL clock sizes.
- `SimulationResult.residual_inf_a` gives the largest absolute nodal imbalance at each sample. For a zero right-hand side with nonzero imbalance, the relative residual is now infinite.
- Wall time includes setup. Solver preparation, gain calculation and solve time are available separately. Timing comparisons with v0.2 should account for this change.

## Power flow

- DC convergence now checks the maximum non-reference active power mismatch in per unit. Check `result.converged` and `result.mismatch[0]` before using approximate DC results. The default tolerance is 1e-8.
- DC solves use relative angles internally. Moving the angle origin preserves line flows. Approximate solutions may differ from v0.2 even with identical solver settings.
- The MATPOWER text reader rejects indexed or duplicate assignments to the four required data fields. Use `from_ppc` for evaluated data.

## Simulated solvers

- HHL reports map construction, modeled width and the expected post-selection attempts for one accepted sample per logical call.
- Estimator-driven VQLS checks the returned ideal state before reporting convergence. Nonfinite estimates and nonpositive denominators raise errors.
- Quantum solvers check the system-register limit before converting a sparse matrix to dense form.

## Documentation and reproducibility

- Three [interactive tutorials](notebooks/README.md) cover line energization, voltage tolerance and IEEE 118-bus power flow.
- The [documentation site](website/README.md) includes a waveform comparison and an explorer for all 36 benchmark runs.
- The [contribution guide](CONTRIBUTING.md), [roadmap](ROADMAP.md) and [release instructions](docs/maintainers.md) describe how to participate and check a release.

The project remains an alpha research package. No results in this release require quantum hardware.
