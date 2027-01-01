#!/usr/bin/env python3
"""Compare qtransient's data center with DC-EMT, a detailed model of one in PSCAD.

Run from the repository root after run_data_center_benchmark.py has written examples/pscad/results/pscad_dc_*.csv
(the results of PSCAD 5.0.2 are included):

    python examples/pscad/compare_data_center_with_pscad.py

DC-EMT (X. Zhao, Y. Tang and J. Zhao, https://arxiv.org/abs/2611.10179) is made of its parts: 40 power supplies with
their rectifiers, DC links, batteries and inverters, the servers behind them, and 40 drives with diode bridges and
motors. qtransient has one element for all of this, and the script puts it behind the same grid voltage. In a second
circuit the element stands for the power supplies only, and the drives are a diode bridge with a capacitor. The data
follow from the parameters of the PSCAD project. Only the powers before the dip come from the PSCAD results.

It prints when the supplies leave the grid and return, and the largest differences between the powers from the grid in
both programs. It writes pscad_data_center_summary.csv and, if Matplotlib is installed, pscad_data_center.png next to
this script, or into --out DIR. It takes about two minutes. With --cases ride_through it runs only this dip, without
the figure.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

import qtransient as qt
from run_data_center_benchmark import CASES, FIRST_S, PUBLISHED, SPACING_US

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
DT, FINE_DT = 50e-6, 20e-6  # time steps
PULSES_S = 12.0  # from this time on the servers compute in pulses
SMOOTH_S, RISE_S = 0.02, 0.2  # time constant of the power meters, and the rise of the voltage in a run from zero
FIELDS = ["case", "drives", "leave_pscad_s", "leave_s", "return_pscad_s", "return_s", "largest_mw", "at_s",
          "above_2_mw_ms", "highest_pscad_mw", "highest_mw", "largest_in_pulses_mw"]

# From the PSCAD project
GRID_V, HZ, GRID_OHM = 35e3, 60.0, 1e-6 * 35e3 ** 2 / 100e6  # the grid has this resistance and this reactance
W = 2 * math.pi * HZ
SUPPLIES_VA, FILTER_PU, CURRENT_HZ, PLL_HZ = 40 * 1.5e6, 0.2, 400, 15
#: Lower limits of the ride-through curve: per unit, and the time from which each holds. The project has the points
#: (0 s, 0.5), (0.5 s, 0.5), (1.5 s, 0.7) and (2 s, 0.9), and between two points PSCAD's table gives the next value
CURVE = (0.5, 0.0), (0.7, 0.5), (0.9, 1.5)
DELAY_S, WAIT_S = 0.2, 1.0  # the supplies leave and return this much later
#: Each drive has 10 per unit of capacitance on the base of 0.32 kV, 0.5 MVA and 40 Hz, and diodes with 1 mohm
DRIVES, FARAD, DIODE_OHM, LOW_V = 40, 10 * 0.5e6 / 320 ** 2 / (2 * math.pi * 40), 1e-3, 480.0


def load_pscad(name: str) -> dict:
    """The columns of a file written by run_data_center_benchmark.py."""
    with open(RESULTS / f"pscad_dc_{name}.csv", newline="", encoding="utf-8") as fh:
        header, *rows = csv.reader(fh)
    return dict(zip(header, np.array(rows, dtype=float).T))


def servers(t: float) -> float:
    """What the servers want over their power before the dip."""
    if t < PULSES_S:
        return 1.0
    return 0.3 if math.cos(math.pi * (t - PULSES_S)) > math.cos(0.3 * math.pi) else 1.3


def supplies(power: float, data: dict) -> qt.PERC2:
    """The power supplies. They take up their power again with ``ramp_rate_limit`` per unit of their rating per second.

    DC-EMT counts the time since the voltage left its normal range at 0.9 per unit, and PERC2 the time below each limit.
    So the time that the voltage needs from 0.9 per unit to the limit is missing there.
    """
    (first, at), *later = CURVE
    low = [(v, s + DELAY_S - (0.9 - v) / data["rate_dip"]) for v, s in later]
    return qt.PERC2(lfm=1.0, vcease_pu=first, tcease_s=at + DELAY_S, low=low, vrecon_pu=0.9, trecon_s=WAIT_S,
                    tramp_s=power / SUPPLIES_VA / data["ramp_rate_limit"], ipmax_pu=10, tt_s=0, tv_s=0)


def build(data: dict, before: dict, begin: float, bridge: bool) -> qt.Circuit:
    """The circuit for a run that begins at this time. ``before`` has the powers before the dip in W and var."""
    low, down, up = 1 - data["V_dip"], data["V_dip"] / data["rate_dip"], data["V_dip"] / data["rate_rec"]
    size = [(data["t_dip"], 1), (data["t_dip"] + down, low), (data["t_clear"], low), (data["t_clear"] + up, 1)]
    if bridge:  # a run with diodes starts from zero, and a slow start leaves no DC currents behind
        size = [(begin, 0), (begin + RISE_S, 1)] + size
    net, peak = qt.Circuit("DC-EMT"), math.sqrt(2 / 3) * GRID_V
    for k, x in enumerate("abc"):
        steady = qt.sine(peak, HZ, 90 - 120 * k)

        def wave(t, steady=steady):
            return steady(t) * float(np.interp(t + begin, *zip(*size)))

        wave.before_start = steady
        net.add_voltage_source("V" + x, "grid " + x, "0", wave, r_series=GRID_OHM)
        net.add_inductor("L" + x, "grid " + x, x, GRID_OHM / W)
        net.add_resistor("static " + x, x, "0", GRID_V ** 2 / before["mP_static"])
        net.add_inductor("reactive " + x, x, "0", GRID_V ** 2 / before["mQ_pcc"] / W)
    it, cooling = before["mP_ups"], 0.0 if bridge else before["mP_vfd"]
    model = qt.DataCenter(
        it=supplies(it, data), cooling=qt.PERC1(lfm=1.0, fcease=0, ipmax_pu=10, tt_s=0, tv_s=0),
        fit=it / (it + cooling), fcooling=cooling / (it + cooling), watch="phases", xxf_pu=1e-4, ltc=0,
        current_loop_s=1 / (2 * math.pi * CURRENT_HZ), pll_hz=PLL_HZ,
        filter_x_pu=FILTER_PU * (it + cooling) / SUPPLIES_VA)
    net.add_data_center("DC", list("abc"), p_w=it + cooling, rated_v=GRID_V, frequency_hz=HZ, model=model,
                        it_load=lambda t: servers(t + begin), hold_s=2 * RISE_S * bridge)
    if bridge:  # all drives together, as seen from the other side of the transformer
        ratio = (GRID_V / LOW_V) ** 2
        net.add_rectifier("drives", list("abc"), "plus", "minus", on_ohm=DIODE_OHM / DRIVES * ratio, off_ohm=1e9)
        net.add_capacitor("DC link", "plus", "minus", FARAD * DRIVES / ratio)
        net.add_current_source("motors", "plus", "minus", 0.0)
        for node in ("plus", "minus"):
            net.add_resistor("leak " + node, node, "0", 1e7)
    return net


def metered(values: np.ndarray, dt: float) -> np.ndarray:
    """What PSCAD's power meters show: a first-order lag, here for straight lines between the samples."""
    lag, y = qt.perc.Lag(dt, SMOOTH_S, values[0]), np.empty_like(values)
    y[0] = values[0]
    for k in range(1, len(values)):
        y[k] = lag.step(values[k - 1], values[k])
    return y


def simulate(data: dict, before: dict, bridge: bool, dt: float) -> dict:
    """The power from the grid in MW and the state of the supplies, at the times of the PSCAD files."""
    begin = FIRST_S - 5 * RISE_S * bridge

    def motors(now):
        now.source("motors", before["mP_vfd"] / max(now.v("plus") - now.v("minus"), 0.3 * GRID_V))

    run = qt.simulate(build(data, before, begin, bridge), dt, data["end"] - begin, control=motors if bridge else None,
                      start="rest" if bridge else "steady", keep=["grid ?", "V?", "DC.it.on"])
    power = sum(run.v("grid " + x) * run.i("V" + x) for x in "abc")
    every = slice(round((FIRST_S - begin) / dt), None, round(SPACING_US * 1e-6 / dt))
    return {"mP_pcc": metered(power, dt)[every] / 1e6, "UPS_mode": 1.0 * (run.signals["DC.it.on"][every] == 0)}


def compare(name: str, bridge: bool, dt: float = DT) -> tuple:
    """The row of a case for the summary, and the curves of PSCAD and of qtransient."""
    data, pscad = {**PUBLISHED, **dict(CASES)[name]}, load_pscad(name)
    t = pscad["TIME"]
    before = {key: 1e6 * pscad[key][t < data["t_dip"]].mean() for key in ("mP_ups", "mP_vfd", "mP_static", "mQ_pcc")}
    ours = simulate(data, before, bridge, dt)
    row = {"case": name, "drives": "diode bridge" if bridge else "in the element"}
    for who, curves in (("_pscad", pscad), ("", ours)):
        changes = [f"{at:.3f}" for at in t[1:][np.diff(curves["UPS_mode"]) != 0]]
        row["leave" + who + "_s"], row["return" + who + "_s"] = changes or ("", "")
        row["highest" + who + "_mw"] = f"{curves['mP_pcc'][t < PULSES_S].max():.2f}"
    apart, pulses = np.abs(ours["mP_pcc"] - pscad["mP_pcc"]), t >= PULSES_S
    row["largest_mw"], row["at_s"] = f"{apart[~pulses].max():.2f}", f"{t[apart[~pulses].argmax()]:.3f}"
    row["above_2_mw_ms"] = str((apart[~pulses] > 2).sum())
    row["largest_in_pulses_mw"] = f"{apart[pulses].max():.2f}" if pulses[:-1].any() else ""
    return row, pscad, ours


def plot(curves: dict, path: Path) -> None:
    """The power from the grid in two cases, and a closer look at three moments."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, axes = plt.subplots(2, 2, figsize=(8, 6), gridspec_kw=dict(hspace=0.42, wspace=0.24))
    looks = ((axes[0, 0], "published", (4.5, 16), "Voltage at 45 % for 1 s, and pulses from 12 s on"),
             (axes[0, 1], "published", (4.95, 5.45), "The first half second of this dip"),
             (axes[1, 0], "ride_through", (4.95, 5.6), "Voltage at 70 % for 0.3 s"),
             (axes[1, 1], "published", (13.6, 14.7), "One pulse of the servers"))
    for ax, name, (first, last), title in looks:
        pscad, element, bridge = curves[name]
        t = pscad["TIME"]
        shown = (t >= first) & (t <= last)
        ax.plot(t[shown], pscad["mP_pcc"][shown], color="#1a1a1a", lw=2.2, label="PSCAD, DC-EMT")
        ax.plot(t[shown], element[shown], color="#c2570c", lw=1.4, ls=(0, (4, 1.5)), label="qtransient, one element")
        ax.plot(t[shown], bridge[shown], color="#4f9bd9", lw=1.0, label="qtransient, drives as a diode bridge")
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xlim(first, last)
        ax.set_ylim(0, None)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e4e4e4", lw=0.6)
        ax.set_axisbelow(True)
    for ax in axes[:, 0]:
        ax.set_ylabel("Power from the grid (MW)")
    for ax in axes[1]:
        ax.set_xlabel("Time (s)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, loc="lower center", ncols=3,
               bbox_to_anchor=(0.5, 0.925))
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    names = [name for name, _ in CASES if name != "half_step"]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", nargs="+", choices=names, default=names)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    full, half = load_pscad("published")["mP_pcc"], load_pscad("half_step")["mP_pcc"]
    print(f"PSCAD: half the step changes the power by up to {np.abs(full[:len(half)] - half).max():.2f} MW")
    rows, curves = [], {}
    for name in args.cases:
        for bridge in (False, True):
            row, pscad, ours = compare(name, bridge)
            rows.append(row)
            curves.setdefault(name, [pscad]).append(ours["mP_pcc"])
            when = ", ".join(f"{what} at {row[key + '_pscad_s']} s in PSCAD and {row[key + '_s']} s here"
                             for what, key in (("they leave", "leave"), ("return", "return")) if row[key + "_s"])
            print(f"{name}, drives {row['drives']}: {when or 'the supplies stay'}; the power differs by up to "
                  f"{row['largest_mw']} MW at {row['at_s']} s, and by more than 2 MW for {row['above_2_mw_ms']} ms"
                  + (f"; in the pulses up to {row['largest_in_pulses_mw']} MW" if row["largest_in_pulses_mw"] else ""))
    if "ride_through" in curves:
        fine = compare("ride_through", True, FINE_DT)[2]["mP_pcc"]
        print(f"qtransient: a step of {FINE_DT * 1e6:.0f} instead of {DT * 1e6:.0f} us changes the power in the last "
              f"dip by up to {np.abs(fine - curves['ride_through'][-1]).max():.2f} MW")
    with open(args.out / "pscad_data_center_summary.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {args.out / 'pscad_data_center_summary.csv'}")
    if len(args.cases) < len(names):
        return
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print("pip install matplotlib to save the figure")
        return
    plot(curves, args.out / "pscad_data_center.png")
    print(f"Saved {args.out / 'pscad_data_center.png'}")


if __name__ == "__main__":
    main()
