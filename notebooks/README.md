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
| [Signed HHL readout](07_readout.ipynb) | Can more shots remove voltage bias? | Change the shot counts, clock size and readout flip probability |
| [Large synthetic grids](08_scaling.ipynb) | How much of a large grid reaches the quantum solver? | Change the retained angles, clock size and correction budget |
| [Device simulations](09_hardware.ipynb) | How much error comes from the time step, device model and sampling? | Switch current polarity, snapshot and compilation seed |

## Launch

From the unpacked source directory containing `pyproject.toml`, run these commands in a virtual environment.

```bash
python -m pip install -e ".[tutorial]"
python -m jupyter lab notebooks
```

Choose the kernel from that environment. Select **Run All Cells** before changing a slider. If the widget panel is unavailable, change the arguments to `compare()`, `assess()` or `check_dc()` in the worked example and rerun that cell. Tutorial 9 reads two CSV files from the source checkout. Keep its `benchmarks` folder beside `notebooks`. The saved charts show the default settings. Interactive widget state is intentionally omitted so that each kernel creates fresh controls.

## Interpret the results

In the waveform tutorials, analytic HHL assumes ideal readout. A logical solver call counts an application of the simulated map. The voltage bound covers errors introduced by the solver on the specified integration grid. The fault tutorial uses a [separate bound](../docs/switched_accuracy.md) that accounts for stored state across events. The DC example deliberately includes a failed tolerance check so you can investigate how correction changes the result.

The [signed readout tutorial](07_readout.ipynb) samples a local Qiskit circuit for a single node. The 95% intervals quantify sampling uncertainty. Compare them with the shifts caused by the finite clock and simulated readout flips. See [signed HHL readout](../docs/readout.md) for the measurement model.

The [large grid tutorial](08_scaling.ipynb) compares DC power flow on five [synthetic meshes](../docs/synthetic.md). Check the known angles and full-network mismatch alongside the sparse LU storage, solve counts and modeled HHL width. See [the larger network study](../docs/large_networks.md) for the benchmark protocol.

See the [accuracy derivation](../docs/accuracy.md), [benchmark data](../benchmarks/emt_accuracy.csv) and [package guide](../README.md) for details.
