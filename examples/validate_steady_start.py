"""Check runs that begin in steady state against exact solutions.

Run python examples/validate_steady_start.py --out benchmark-run from the checkout. A line, two
transformers and a DC feeder are in operation when a fault comes. The exact solutions are those of
validate_line.py, validate_transformer.py and fault_clearing.py. Here they begin with the phasors
of the network before the fault and not at rest. They share no code with the package.

The script also runs each network without a fault. For one second its samples have to repeat
themselves, and a run from rest shows how long the network needs until it has settled.
docs/steady_start.md explains the cases.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import fault_clearing as feeder
import qtransient as qt
import validate_line as line
import validate_transformer as transformer

STEPS = (40e-6, 20e-6, 10e-6, 5e-6)
REPEAT = 50e-3  # three cycles of 60 Hz are whole numbers of steps
PHASES = "abc"


def line_case():
    """Network, changes, control, end, time of the first change, function for our values and the exact ones."""
    net, events = line.network(steady=True)
    times = line.GRID * np.arange(round(line.END / line.GRID) + 1)
    reference = line.exact(times, steady=True)[0]

    def exact(t):
        return {"line current": reference["current"][np.rint(t / line.GRID).astype(int)].T}

    def ours(run):
        return {"line current": np.array([run.i(f"line.start.{phase}") for phase in PHASES])}
    return net, events, line.relay, line.END, line.FAULT, ours, exact


def transformer_case(name, at):
    build, solve = transformer.CASES[name]
    net, events = build(steady=True)

    def exact(t):
        found = solve(t, steady=True)
        return {quantity: found[quantity] for quantity in ("fault current", "phase voltage, low side")}

    def ours(run):
        return {"fault current": run.i("fault"),
                "phase voltage, low side": np.array([run.v("l" + phase) for phase in PHASES])}
    return net, events, None, 0.08, at, ours, exact


def feeder_case():
    net = qt.Circuit("48 V feeder")
    net.add_voltage_source("Vs", "send", "0", feeder.VS, r_series=feeder.RS)
    net.add_inductor("L", "send", "out", feeder.L)
    net.add_capacitor("C", "out", "0", feeder.C)
    net.add_resistor("load", "out", "0", feeder.LOAD)
    net.add_switch("fault", "out", "0", on_ohm=feeder.FAULT, closed=False)
    events = [qt.SwitchEvent(feeder.ON, "fault", True), qt.SwitchEvent(feeder.CLEAR, "fault", False)]

    def exact(t):
        return dict(zip(("line current", "load voltage"), feeder.continuous(np.minimum(t, feeder.END), steady=True)))

    def ours(run):
        return {"line current": run.i("L"), "load voltage": run.v("out")}
    return net, events, None, feeder.END, feeder.ON, ours, exact


CASES = {
    "230 kV line, fault, trip and reclosing": line_case,
    "230/33 kV transformer, ground fault": lambda: transformer_case("wye to delta, 230/33 kV", transformer.FAULT_AT),
    "13.8 kV/480 V transformer, bolted fault": lambda: transformer_case("delta to wye, 13.8 kV/480 V",
                                                                        transformer.BOLTED_AT),
    "48 V feeder, fault and clearing": feeder_case,
}


def drift(net, dt=20e-6):
    """Largest difference between samples three cycles apart in one second without a change, as a share of the peak."""
    run = qt.simulate(net, dt, 1.0, start="steady")
    values = np.column_stack([run.voltages / np.abs(run.voltages).max(),
                              *(run.i(name) / max(np.abs(run.i(other)).max() for other in run.currents)
                                for name in run.currents)])
    return float(np.abs(values - values[:round(REPEAT / dt)][np.arange(len(run.t)) % round(REPEAT / dt)]).max())


def settling(net, dt=20e-6, end=3.0, share=0.01):
    """Time after which the currents of a run from rest stay within this share of their peak in steady state."""
    rest, steady = (np.column_stack(list(qt.simulate(net, dt, end, start=start).currents.values()))
                    for start in ("rest", "steady"))
    return dt * (np.flatnonzero(np.abs(rest - steady).max(axis=1) > share * np.abs(steady).max())[-1] + 1)


def validate(steps=STEPS):
    """Yield the largest differences of each case, before the first change and in the whole run."""
    for case, build in CASES.items():
        net, events, control, end, change, ours, exact = build()
        for dt in steps:
            run = qt.simulate(net, dt, end, start="steady", events=events, control=control)
            found = ours(run)
            for quantity, values in exact(run.t).items():
                error = np.abs(found[quantity] - values)
                yield dict(case=case, quantity=quantity, unit="V" if "voltage" in quantity else "A", dt_s=dt,
                           error_before=float(error[..., run.t < change].max()),
                           peak_before=float(np.abs(values[..., run.t < change]).max()),
                           max_error=float(error.max()), peak=float(np.abs(values).max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "benchmarks")
    args = parser.parse_args()
    rows = list(validate())
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "steady_start.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()})
    for row in rows:
        print(f"{row['case']:40s} {row['quantity']:24s} {row['dt_s'] * 1e6:3.0f} us  before the fault within "
              f"{row['error_before']:.2g} of {row['peak_before']:.4g} {row['unit']}, in the whole run within "
              f"{row['max_error']:.3g} of {row['peak']:.5g} {row['unit']}")
    for case, build in CASES.items():
        net = build()[0]
        print(f"{case:40s} repeats itself within {drift(net):.1e} of the peak for one second. From rest its currents "
              f"are within 1 % after {settling(net):.2g} s")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
