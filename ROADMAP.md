# Research and development roadmap

The first question for qtransient is how much linear-solver accuracy a transient study needs. The work below is proposed. Priorities may change with benchmark results and contributions.

## Current baseline · 0.3.0

- Fixed-step, linear RLC simulations with sparse LU, simulated HHL and VQLS.
- [History replay and a finite-horizon voltage bound](docs/accuracy.md) for one unknown node on a fixed network.
- [EMT benchmark data](benchmarks/emt_accuracy.csv) and [IEEE 118-bus power flow](examples/ieee118_power_flow.py).

## Next studies

| Research question | Proposed experiment | Evidence to report |
| --- | --- | --- |
| How conservative is the voltage bound? | Vary damping, time step and horizon across RC, RLC and line models. | Peak error, residual bound, LU preparation time, correction counts and missed targets. |
| Does scaling help when clock resolution is limited? | Compare diagonal scaling with the original equations, checking residuals in the original units. | Condition number, load waveform error, logical calls and expected post-selection attempts, including regressions. |
| How should topology changes affect the analysis? | Start with one scheduled switch and a resistive load. Preserve stored energy across the event and rebuild the network matrices. | A reference waveform and a test of state continuity. Derive how prior errors propagate across the event before applying a bound to the full run. |

## Longer-term directions

**Converters and line models.** Extend the switching experiment to a buck converter. Compare steady-state ripple and transient peaks with an independent calculation. Investigate a travelling-wave line using propagation delay and reflection tests.

**Quantum measurement.** Measure the additional work needed to estimate selected voltages with finite shots. Report sampling uncertainty and compare against ideal readout. Separate simulator and device results.

**Power flow.** Investigate Newton–Raphson with a classical reference first. A quantum backend would need a representation and validation strategy for a generally nonsymmetric Jacobian. Preserve a power-balance check in the original equations.

## Start a contribution

Pick one research question and propose a small reproducible case through the **Research or feature proposal** issue form. Include the baseline and the result that would change your recommendation. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and testing.
