"""Energize a 230 kV, 100 km line whose far end is open.

Run python examples/first_simulation.py from the checkout. The simulation needs
only NumPy and SciPy. If Matplotlib is installed, the waveforms are also saved
as first_simulation.png. Use --out DIR to save them elsewhere.

Line data per km are typical for 230 kV: 0.050 ohm, 1.2945 mH and 8.9 nF
(HYPERSIM documentation, "Typical Electrical Parameters",
https://opal-rt.atlassian.net/wiki/x/mIP1C). The source behind 3.8 ohm and
100 mH has a short-circuit power of 1.4 GVA. That value is our choice.

The three poles of the breaker close together at the voltage peak of phase a.
The source voltages then add up to zero at every instant, so a transposed line
has no zero-sequence current and each phase follows from positive-sequence data.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import qtransient as qt

PEAK = 230e3 * (2 / 3) ** 0.5  # V, phase to ground
SECTIONS = 10
LENGTH_KM = 100
OHM, HENRY, FARAD = 0.050, 1.2945e-3, 8.9e-9  # per km
SOURCE_OHM, SOURCE_HENRY = 3.8, 100e-3
DT, END = 10e-6, 50e-3  # s


def pi_section(net, start, end, ohm, henry, farad):
    """R and L in series, with half of the capacitance at each end."""
    net.add_resistor(f"R{start}", start, f"{start}m", ohm)
    net.add_inductor(f"L{start}", f"{start}m", end, henry)
    net.add_capacitor(f"C{start}s", start, "0", farad / 2)
    net.add_capacitor(f"C{start}r", end, "0", farad / 2)


def build_circuit(sections: int = SECTIONS) -> qt.Circuit:
    """Return the three-phase circuit. The open end is node a10, b10 or c10."""
    km = LENGTH_KM / sections
    net = qt.Circuit("line energization")
    for phase, angle in zip("abc", (90, -30, 210)):
        source = qt.sine(PEAK, 60, angle)
        net.add_voltage_source(f"V{phase}", f"s{phase}", "0", source, r_series=SOURCE_OHM)
        net.add_inductor(f"Ls{phase}", f"s{phase}", f"{phase}0", SOURCE_HENRY)
        for k in range(sections):
            pi_section(net, f"{phase}{k}", f"{phase}{k + 1}", OHM * km, HENRY * km, FARAD * km)
    return net


def plot(run, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, ax = plt.subplots(figsize=(8, 3.3))
    t = run.t * 1e3
    peaks = {}
    for phase, color, dash in zip("abc", ("#2068b2", "#d4511b", "#008478"),
                                  ("-", (0, (5, 1.6)), (0, (1.4, 1.2)))):
        v = run.v(f"{phase}{SECTIONS}") / 1e3
        peaks[phase] = abs(v).max() * 1e3 / PEAK
        ax.plot(t, v, color=color, lw=1.4, ls=dash,
                label=f"Phase {phase}, peak {peaks[phase]:.2f} pu")
    for level in (PEAK / 1e3, -PEAK / 1e3):
        ax.axhline(level, color="#8a8a8a", lw=0.8, zorder=0)
    ax.annotate("Source peak", (t[-1], PEAK / 1e3), xytext=(4, 0), textcoords="offset points",
                va="center", color="#5c5c5c", fontsize=8, annotation_clip=False)
    ax.set(xlim=(0, t[-1]), ylim=(-480, 480), xlabel="Time after closing (ms)",
           ylabel="Open-end voltage (kV)")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()

    run = qt.simulate(build_circuit(), DT, END)
    print(f"{len(run.nodes)} nodes, {len(run.t) - 1} steps of {DT * 1e6:.0f} µs in {run.wall_time:.2f} s")
    for phase in "abc":
        v = abs(run.v(f"{phase}{SECTIONS}"))
        print(f"phase {phase}: {v.max() / 1e3:.0f} kV after {run.t[v.argmax()] * 1e3:.2f} ms, "
              f"{v.max() / PEAK:.2f} pu")
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print("Install matplotlib to save the figure.")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    plot(run, args.out / "first_simulation.png")
    print(f"Saved {args.out / 'first_simulation.png'}")


if __name__ == "__main__":
    main()
