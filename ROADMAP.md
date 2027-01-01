# Roadmap

This page lists what each version added, the next studies and the models that are still missing. Priorities may change with benchmark results and contributions.

## Version 0.3.0

- Fixed-step, linear RLC simulations with sparse LU, simulated HHL and VQLS.
- [History replay and a finite-horizon voltage bound](docs/accuracy.md) for one unknown node on a fixed network.
- [EMT benchmark data](benchmarks/emt_accuracy.csv) and [IEEE 118-bus power flow](examples/ieee118_power_flow.py).

## Version 1.0

The candidates of version 1.0 contain the six development milestones through 0.9, a compatibility contract and a repeatable verification workflow. The final column lists open research and review questions.

| Milestone | Included | Still to demonstrate |
| --- | --- | --- |
| 0.4 | Diagonal scaling, 72 EMT cases, six independent continuous-time checks | Review API and reproduce the [ngspice comparisons](docs/spice.md) on more platforms |
| 0.5 | Scheduled openings and reclosing, off-grid events, fault clearing and [voltage bounds through switching](docs/switched_accuracy.md) | Arbitrary topologies and validation on measured data |
| 0.6 | Synchronous buck, [coupled PWM inverter](docs/inverter.md), delta and floating-wye loads, [ngspice current checks](docs/inverter_spice.md) | Semiconductor models and experimental waveforms |
| 0.7 | [Signed voltage estimates](docs/readout.md), shot intervals, simulated gate and readout noise, V2 sampler and target compilation | Current device data and uncertainty over a trajectory |
| 0.8 | [Signed HHL](docs/signed_hhl.md), hybrid Newton, sparse elimination and [72 AC/DC runs](docs/large_networks.md) through 16,384 synthetic buses | Alternative partitions, irregular meshes and repeated studies with measured device costs |
| 0.9 | [Device snapshot simulations](docs/hardware.md), [RC ramp error analysis](docs/readout_spice.md) and [26 PYPOWER comparisons](docs/mesh_validation.md) | Repeated physical runs with measured costs, accuracy over time and external replication |
| 1.0 | [API and migration tests](docs/api_compatibility.md), [replication protocol](docs/replication.md) and [offline rehearsal](docs/hardware.md#rehearse-a-physical-trial-locally) | Review the contract, collect results from external researchers and compare with authorized physical runs |

The candidate 1.0.0rc16 also simulates [events, controls and diodes](docs/control.md) in one second-order loop. A control reacts to simulated voltages and currents, so relays, breakers that wait for a current zero and converters in closed loop are possible. [Three-phase transformers](docs/transformer.md) come from their nameplate in every vector group and match PSCAD's classical model. Their cores do not saturate yet. [Transmission lines](docs/line.md) carry travelling waves and match PSCAD's Bergeron model. Their data do not depend on the frequency yet. [Diode rectifiers](docs/rectifier.md) for one or three phases come in one call and were checked against exact solutions and PSCAD. A [grid-following inverter](docs/grid_following.md) brings its phase-locked loop, current control and filter. Its bridge is averaged. A [battery](docs/battery.md) or another source can feed its DC side, whose voltage then limits the bridge.

[User-defined models](docs/models.md) came with 1.0.0rc4. Their equations are solved together with the network, also with the simulated quantum solvers. An [induction motor](docs/induction_motor.md) with one or two cages and a [synchronous generator](docs/synchronous_generator.md) with its exciter and governor followed in 1.0.0rc5. Both were checked against exact solutions and PSCAD. Version 1.0.0rc6 added a [grid-forming inverter](docs/grid_forming.md), so that a battery can supply an island, and a [single-phase motor](docs/single_phase_motor.md), so that a run shows how stalled air conditioners delay the recovery of the voltage. Both were checked against exact solutions, and the inverter against PSCAD too. Version 1.0.0rc7 added a [start in steady state](docs/steady_start.md), so that networks, generators, motors and inverters begin at the operating point of a power flow, and support for SciPy 2.0. Version 1.0.0rc8 added the [conversion of a power flow case](docs/case_to_circuit.md) from a [PSS/E](docs/psse.md) or MATPOWER file into a circuit with three phases, so that a known grid does not have to be built element by element. Version 1.0.0rc9 added a reader for the [dynamic data of PSS/E](docs/psse.md#read-dynamic-data), with more [exciters and governors, a stabilizer](docs/generator_controls.md) and generators whose core saturates. Version 1.0.0rc10 calculates all generators of a circuit together, so that [large grids run up to 20 times as fast](docs/synchronous_generator.md#speed). Version 1.0.0rc11 lets a run [keep only the results that you name](docs/case_to_circuit.md#large-networks), so that long runs of large grids fit into memory. Version 1.0.0rc12 added the [composite load model of WECC](docs/composite_load.md), also from DYR files, so that stalled air conditioners delay the recovery of the voltage in a whole grid. Version 1.0.0rc13 added [data centers](docs/data_center.md), whose power supplies change to their batteries in a voltage dip, so that a run shows how much load a grid loses after a fault. Version 1.0.0rc14 gave the drives of their cooling a [diode bridge](docs/data_center.md#drives-with-a-diode-bridge), so that a run also shows their harmonics and the surge of power after a dip. Version 1.0.0rc15 followed every wave through the [instants at which diodes and switches turn](docs/control.md#how-a-change-is-computed), so that a diode bridge no longer changes the reactive power of a motor beside it. Version 1.0.0rc16 lets [planned breaker operations](docs/control.md#plan-a-breaker-operation) wait for a current zero, so that a fault can begin and end with events alone.

## Next studies

| Research question | Proposed experiment | Evidence to report |
| --- | --- | --- |
| How conservative is the voltage bound? | Vary damping, time step and horizon across RC, RLC and line models. | Peak error, residual bound, LU preparation time, correction counts and missed targets. |
| When does scaling save work? | Extend the [paired study](benchmarks/scaling.csv) across damping ratios, clock sizes and line lengths. | Condition number, load waveform error, logical calls and expected post-selection attempts, including regressions. |
| How much extra work does the [switched bound](docs/switched_accuracy.md) require? | Sweep fault duration, damping and grid spacing. | Voltage error relative to LU and ngspice, bound conservatism, setup time and solve counts. |
| Is there a power engineering problem where a quantum solver could matter? | On transmission networks sparse LU is far cheaper than the [hybrid](docs/hhl_krylov.md#transmission-networks) and than reading out [one line flow](docs/one_line_flow.md). Repeat both where LU fills in, for example on three-dimensional finite element models of a transformer, with a preconditioner on both sides and one global number, such as the stored energy, for the read-out. | Copies that halve the preconditioned solver's products, queries for the one number, and the work of the best classical solver, over mesh size. |
| Does `PredictiveShots` hold on other matrices? | Run the [same protocol](examples/feedback_unseen.py) on Newton-Raphson Jacobians and on cases above 299 unknowns. | Cost over the best fixed budget, solves that miss the step limit and classical products per solve. |
| How long does one HHL run take? | Compile the refinement circuits for a named backend and read their schedules. | Duration, depth and two-qubit gates per system, and the budgets that `TimeModel` then gives. |
| Can the solution be read out with fewer HHL runs? | Replace sampling from copies with [tomography that uses the state-preparation unitary](https://arxiv.org/abs/2207.08800). | HHL calls for the same residual, including the deeper circuits it needs. |

## Models and methods

**Converters and line models.** Add a thyristor bridge. Give the [grid-forming inverter](docs/grid_forming.md) limits of its active and reactive power. Let the cores of transformers saturate and the data of a line depend on the frequency. Compare each with PSCAD.

**Machines and arresters.** Add a surge arrester with a measured characteristic. Compare the [single-phase motor](docs/single_phase_motor.md) with PSCAD. Let the cores of the motors saturate. Add the governor of a diesel engine and more of the [controls](docs/generator_controls.md) that grids use, such as ESST1A, GGOV1 and PSS2A.

**Large grids.** A MATPOWER or PSS/E case already [becomes a circuit](docs/case_to_circuit.md) that starts at its operating point. Cut a part out of a large case with equivalents at its borders. Let the plant controls of inverters hold the voltage. Compare the [composite load](docs/composite_load.md) with PSS/E, let its tap changer act during a run and add the rooftop solar plants of its newer version. Compare the [data center](docs/data_center.md) with PERC1 in PSS/E, and read the records of PERC1 and PERC2 from DYR files. Calculate inverters and motors of the same kind together, as generators and composite loads already are. Let all diodes start in steady state, as those in the [drives of a data center](docs/data_center.md#drives-with-a-diode-bridge) already do, and user-defined models too. Make diodes in large grids cheaper, where each change of one needs a factorization of the whole network.

**Quantum measurement.** Repeat the [two-polarity pilot](docs/hardware.md) on a named physical device. Record the calibration date, routed circuit, execution costs and changes in bias over time.

**Quantum solvers and oracles.** The [QSVT solver of NWQLib](docs/qsvt.md) now stands next to HHL and VQLS, and anyone can [score a solver on 14 linear systems](docs/linear_systems.md). Collect results from others. Add the solver of [Dalzell (2024)](https://arxiv.org/abs/2406.12086), which NWQLib also has, and a cheaper way to read out the solution. Evaluate the VQLS cost with Hadamard-test circuits. Build the reversible EMT oracle that the [resource estimate](docs/statistical_switching.md) counts, reduce its arithmetic and extend it to nonlinear networks.

**Phasor-domain dynamics.** Add machines, exciters and governors for electromechanical transients next to the EMT engine.

**Power flow.** Vary the retained variables and their locations in the Schur complement. Compare sparse fill, residuals, clock resolution and state preparation on irregular networks. Keep the acceptance test in the original power equations.

## Contribute

Pick one research question and propose a small reproducible case through the **Research or feature proposal** issue form. Include the baseline and the result that would change your recommendation. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and testing.
