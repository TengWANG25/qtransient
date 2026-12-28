"""Run the two-area system of two_area_system.py in ANDES and compare the oscillations.

Run python examples/compare_andes.py --out benchmark-run from the checkout. It needs ANDES
(pip install andes, https://github.com/curent/andes), which calculates with phasors. The
generators, exciters, governors, lines and loads have the same data in both programs, and
ANDES solves its own power flow. In qtransient the six poles of the breakers open at their
current zeros, one after the other. In ANDES the circuit trips at the mean of these instants.

The results of ANDES go to two_area_andes.csv, the differences are printed.
docs/steady_start.md explains them.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import two_area_system as two
from qtransient import SEXS, TGOV1

STEP, EVERY = 1e-3, 50  # s, and steps from one row of the file to the next


def system(trip_s: float, end: float):
    """The two-area system in ANDES, after its power flow."""
    import andes

    andes.config_logger(30)
    avr, turbine = SEXS(), TGOV1()
    ss = andes.System(options=dict(no_output=True), default_config=True)
    ss.config.freq, ss.config.mva = 60, two.BASE / 1e6
    for bus in range(1, 12):
        ss.add("Bus", dict(idx=bus, name=f"Bus {bus}", Vn=20 if bus in two.UNITS else 230, v0=1.0, a0=0.0))
    for a, c, km, circuits in two.LINES:
        for k in range(circuits):
            ss.add("Line", dict(idx=f"{a}-{c} {k + 1}", bus1=a, bus2=c, r=two.R * km, x=two.X * km, b=two.B * km,
                                Vn1=230, Vn2=230, Sn=two.BASE / 1e6, fn=60))
    for unit, bus in two.STEP_UP.items():
        ss.add("Line", dict(idx=f"T{unit}", bus1=unit, bus2=bus, r=0, x=0.15, b=0, Sn=900, Vn1=20, Vn2=230, trans=1,
                            fn=60))
    for bus, (p_w, q_var, shunt) in two.LOADS.items():
        ss.add("PQ", dict(idx=f"load {bus}", bus=bus, Vn=230, p0=p_w / two.BASE, q0=q_var / two.BASE))
        ss.add("Shunt", dict(idx=f"shunt {bus}", bus=bus, Vn=230, Sn=two.BASE / 1e6, b=shunt / two.BASE, g=0))
    data = two.MACHINE
    for unit, (p_w, v_pu, inertia_s) in two.UNITS.items():
        ss.add("Slack" if unit == two.SLACK else "PV",
               dict(idx=unit, bus=unit, Vn=20, Sn=900, p0=p_w / two.BASE, v0=v_pu, pmax=99, qmax=99, qmin=-99))
        ss.add("GENROU", dict(
            idx=f"G{unit}", bus=unit, gen=unit, Sn=900, Vn=20, fn=60, D=0, M=2 * inertia_s, ra=data["ra_pu"],
            xl=data["xl_pu"], xd=data["xd_pu"], xq=data["xq_pu"], xd1=data["xd1_pu"], xq1=data["xq1_pu"],
            xd2=data["xd2_pu"], xq2=data["xq2_pu"], Td10=data["td10_s"], Tq10=data["tq10_s"], Td20=data["td20_s"],
            Tq20=data["tq20_s"], S10=0, S12=0))
        ss.add("SEXS", dict(idx=f"E{unit}", syn=f"G{unit}", TATB=avr.ta_tb, TB=avr.tb_s, K=avr.k, TE=avr.te_s,
                            EMIN=avr.emin_pu, EMAX=avr.emax_pu))
        ss.add("TGOV1", dict(idx=f"V{unit}", syn=f"G{unit}", R=turbine.r_pu, T1=turbine.t1_s, VMAX=turbine.vmax_pu,
                             VMIN=turbine.vmin_pu, T2=turbine.t2_s, T3=turbine.t3_s, Dt=turbine.dt_pu))
    ss.add("Toggle", dict(model="Line", dev="7-8 1", t=trip_s))
    ss.setup()
    for name in ("p2p", "p2i", "q2q", "q2i"):
        setattr(ss.PQ.config, name, 0)
    ss.PQ.config.p2z = ss.PQ.config.q2z = 1  # constant impedances
    ss.PFlow.config.tol = 1e-11
    ss.PFlow.run()
    ss.TDS.config.tf, ss.TDS.config.tstep, ss.TDS.config.tol = end, STEP, 1e-8
    ss.TDS.config.fixt, ss.TDS.config.shrinkt, ss.TDS.config.no_tqdm = 1, 0, 1
    return ss


def oscillation(ss, trip_s):
    """Time, power from bus 7 to bus 8 in MW and frequencies of the generators in Hz."""
    ss.TDS.run()
    if ss.exit_code:
        raise SystemExit("ANDES did not finish")
    t, hz = np.array(ss.dae.ts.t), 60 * ss.dae.ts.x[:, ss.GENROU.omega.a]
    volts = ss.dae.ts.y[:, ss.Bus.v.a] * np.exp(1j * ss.dae.ts.y[:, ss.Bus.a.a])
    near, far, km = volts[:, 6], volts[:, 7], 110
    amps = (near - far) / complex(two.R * km, two.X * km) + near * 0.5j * two.B * km
    circuits = np.where(t > trip_s, 1, 2)
    return t, circuits * (near * amps.conj()).real * two.BASE / 1e6, hz


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)

    run = two.simulate()
    trip_s = float(np.mean([event.time_s for event in run.events]))
    ss = system(trip_s, two.END)
    flow = two.power_flow()
    print(f"power flow: voltages differ by {np.abs(ss.Bus.v.v - flow.vm).max():.1e} per unit and "
          f"{np.abs(np.degrees(ss.Bus.a.v - ss.Bus.a.v[two.SLACK - 1]) - flow.va).max():.1e} degrees")
    t, tie, hz = oscillation(ss, trip_s)
    path = args.out / "two_area_andes.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["t_s", "tie_mw", *(f"hz_{unit}" for unit in two.UNITS)])
        for row in range(0, len(t), EVERY):
            writer.writerow([f"{t[row]:.3f}", f"{tie[row]:.3f}", *(f"{value:.6f}" for value in hz[row])])

    cycle = round(1 / 60 / two.DT)
    ours = np.convolve(two.tie_power(run), np.ones(cycle) / cycle, "same") / 1e6  # mean over a cycle
    speeds = np.array([two.frequency(run, unit) for unit in two.UNITS])
    for label, begin, end in (("before the trip", 0.02, 0.19), ("in the first second after it", 0.25, 1.2),
                              ("until the end", 0.25, two.END - 0.02)):
        at = np.arange(round(begin / two.DT), round(end / two.DT))
        power = np.abs(ours[at] - np.interp(run.t[at], t, tie)).max()
        speed = max(np.abs(speeds[k, at] - np.interp(run.t[at], t, hz[:, k])).max() for k in range(4))
        print(f"{label}: the tie power differs by up to {power:.2f} MW, the frequency by up to {speed:.4f} Hz")
    print(f"range in qtransient: {ours[cycle:-cycle].min():.0f} to {ours[cycle:-cycle].max():.0f} MW, "
          f"{speeds.min():.3f} to {speeds.max():.3f} Hz")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
