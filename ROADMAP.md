# Research and development roadmap

The first question for qtransient is how much linear-solver accuracy a transient study needs. The work below is proposed. Priorities may change with benchmark results and contributions.

## Current baseline · 0.3.0

- Fixed-step, linear RLC simulations with sparse LU, simulated HHL and VQLS.
- [History replay and a finite-horizon voltage bound](docs/accuracy.md) for one unknown node on a fixed network.
- [EMT benchmark data](benchmarks/emt_accuracy.csv) and [IEEE 118-bus power flow](examples/ieee118_power_flow.py).

## Release candidate · 0.4.0rc1

The [benchmark API](docs/benchmarking.md) and [validation study](docs/validation.md) are ready for review. The later milestones below are proposed release goals. Experimental modules in this branch demonstrate parts of them.

| Milestone | In this branch | Still to demonstrate |
| --- | --- | --- |
| 0.4 | Diagonal scaling, 72 EMT cases, six independent continuous-time checks | Review API and benchmark reproducibility, validate against a separate circuit simulator |
| 0.5 | Scheduled finite-resistance changes and fault clearing | General topology changes, event localization and propagation of error across events |
| 0.6 | Synchronous buck and three uncoupled phases | Coupled networks, device models and validation of switching waveforms |
| 0.7 | Finite-shot basis probabilities, readout flips, caller-supplied V2 sampler | Signed observable recovery, realistic noise and device runs |
| 0.8 | Classical sparse Newton and a 14–300 bus comparison | More network families, scalability measurements and handling of unsupported quantum matrices |
| 1.0 | Regression tests, versioned benchmark schema and tutorials | Public API stability review, independent replications and migration policy |

## Next studies

| Research question | Proposed experiment | Evidence to report |
| --- | --- | --- |
| How conservative is the voltage bound? | Vary damping, time step and horizon across RC, RLC and line models. | Peak error, residual bound, LU preparation time, correction counts and missed targets. |
| When does scaling save work? | Extend the [paired study](benchmarks/scaling.csv) across damping ratios, clock sizes and line lengths. | Condition number, load waveform error, logical calls and expected post-selection attempts, including regressions. |
| How should topology changes affect the analysis? | Extend the [switching experiment](docs/switching.md) to derive how prior errors propagate across an event. | A reference waveform, state continuity test and bound for the full run. |

## Longer-term directions

**Converters and line models.** Add dead time and a feedback controller to the buck example. Compare steady-state ripple and transient peaks with independent waveforms. Investigate a travelling-wave line using propagation delay and reflection tests.

**Quantum measurement.** Measure the additional work needed to estimate selected voltages with finite shots. Report sampling uncertainty and compare against ideal readout. Separate simulator and device results.

**Power flow.** A quantum backend for the classical Newton reference would need a representation and validation strategy for a generally nonsymmetric Jacobian. Preserve a power-balance check in the original equations.

## Start a contribution

Pick one research question and propose a small reproducible case through the **Research or feature proposal** issue form. Include the baseline and the result that would change your recommendation. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and testing.
