# Interactive tutorials

These notebooks run independently in a Python 3.10+ environment. Each contains a worked example with saved numerical output and a figure. Run all cells in JupyterLab to activate the controls. All computation stays on your computer, with no quantum account or credentials required.

| Notebook | Question | What to change |
|---|---|---|
| [Line energization](01_line.ipynb) | How far can errors travel through the circuit history? | HHL clock size and residual corrections |
| [Adaptive voltage accuracy](02_accuracy.ipynb) | How much work does a capacitor voltage target require? | Allowed error and maximum corrections per step |
| [IEEE 118-bus power flow](03_power_flow.ipynb) | Can apparently accurate angles still fail the power-balance check? | DC correction count and acceptance threshold |
| [Scaling and independent validation](04_solver_study.ipynb) | Does a better-conditioned matrix always save calls? | Change the time step or clock sizes in the code |
| [Fault clearing](05_fault_clearing.ipynb) | How does a shunt fault affect voltage recovery? | Compare clock sizes, scaling and the reference waveform |
| [Three-phase PWM inverter](06_inverter.ipynb) | Can a winding current change without changing the current in line C? | Vary a delta branch resistance, modulation and HHL corrections |

## Launch

From the unpacked source directory containing `pyproject.toml`, run these commands in a virtual environment.

```bash
python -m pip install -e ".[tutorial]"
python -m jupyter lab notebooks
```

Choose the kernel from that environment. Select **Run All Cells** before changing a slider. If the widget panel is unavailable, change the arguments to `compare()`, `assess()` or `check_dc()` in the worked example and rerun that cell. The saved charts show the default settings. Interactive widget state is intentionally omitted so that each kernel creates fresh controls.

## Interpret the results

The tutorials use analytic HHL with ideal readout. A logical solver call counts an application of the simulated map. The voltage bound covers errors introduced by the solver on the specified integration grid. The fault tutorial uses a [separate bound](../docs/switched_accuracy.md) that accounts for stored state across events. The DC example deliberately includes a failed tolerance check so you can investigate how correction changes the result.

See the [accuracy derivation](../docs/accuracy.md), [benchmark data](../benchmarks/emt_accuracy.csv) and [package guide](../README.md) for details.
