"""Run the fault of ieee39_fault.py in ANDES and compare the frequencies of the generators.

Run python examples/compare_andes_ieee39.py --out benchmark-run from the checkout. It needs ANDES
and PYPOWER (pip install andes pypower). ANDES (https://github.com/curent/andes) calculates with
phasors and solves its own power flow. This script builds its system from the arrays of the case,
not from the circuit of qtransient, so an error of the conversion would show.

In qtransient the six poles of the breakers open at their current zeros, one after the other. In
ANDES the fault ends and the line trips at the mean of these instants.

The results of ANDES go to ieee39_andes.csv, the differences are printed.
docs/case_to_circuit.md explains them.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import ieee39_fault as study
import qtransient as qt
from qtransient import powerflow as pf

STEP, EVERY = 1e-3, 50  # s, and steps from one row of the file to the next
#: The machine of P. Kundur, Power System Stability and Control, example 12.6, in the names of ANDES. The
#: conversion takes it for all generators. H is 6.5 s.
MACHINE = dict(M=13, D=0, ra=0.0025, xl=0.2, xd=1.8, xq=1.7, xd1=0.3, xq1=0.55, xd2=0.25, xq2=0.25, Td10=8.0, Tq10=0.4,
               Td20=0.03, Tq20=0.05, S10=0, S12=0)


def system(case, clear_s, end):
    """The case in ANDES, after its power flow."""
    import andes

    andes.config_logger(30)
    avr, turbine = qt.SEXS(), qt.TGOV1(vmax_pu=1.1)
    ss = andes.System(options=dict(no_output=True), default_config=True)
    ss.config.freq, ss.config.mva = 60, case.base_mva
    for number, kind, pd, qd, gs, bs, _, vm, va, kv, *_ in case.bus:
        bus = int(number)
        ss.add("Bus", dict(idx=bus, name=f"Bus {bus}", Vn=kv, v0=vm, a0=np.radians(va)))
        if pd or qd:
            ss.add("PQ", dict(idx=f"load {bus}", bus=bus, Vn=kv, p0=pd / case.base_mva, q0=qd / case.base_mva))
        if gs or bs:
            ss.add("Shunt", dict(idx=f"shunt {bus}", bus=bus, Vn=kv, Sn=case.base_mva, g=gs / case.base_mva,
                                 b=bs / case.base_mva))
    volts = dict(zip(case.bus[:, 0], case.bus[:, 9]))
    for f, t, r, x, b, *_, tap, shift, _ in case.branch[:, :11]:
        ss.add("Line", dict(idx=f"{f:.0f}-{t:.0f}", bus1=int(f), bus2=int(t), r=r, x=x, b=b, Vn1=volts[f], Vn2=volts[t],
                            Sn=case.base_mva, fn=60, trans=int(tap != 0), tap=tap or 1.0, phi=np.radians(shift)))
    flow = pf.newton_power_flow(case, tol=1e-11)
    v = flow.vm * np.exp(1j * np.radians(flow.va))
    given = v * (pf.make_ybus(case) @ v).conj() * case.base_mva + case.bus[:, 2] + 1j * case.bus[:, 3]
    for number, p, _, _, _, held, base, _, most, *_ in case.gen:
        k = int(np.flatnonzero(case.bus[:, 0] == number)[0])
        bus, rated = int(number), max(base, most, abs(given[k]))  # as docs/case_to_circuit.md says
        slack = case.bus[k, 1] == 3
        ss.add("Slack" if slack else "PV",
               dict(idx=bus, bus=bus, Vn=case.bus[k, 9], Sn=rated, p0=p / case.base_mva, v0=held, pmax=99, qmax=99,
                    qmin=-99, **(dict(a0=np.radians(case.bus[k, 8])) if slack else {})))
        ss.add("GENROU", dict(idx=f"G{bus}", bus=bus, gen=bus, Sn=rated, Vn=case.bus[k, 9], fn=60, **MACHINE))
        ss.add("SEXS", dict(idx=f"E{bus}", syn=f"G{bus}", TATB=avr.ta_tb, TB=avr.tb_s, K=avr.k, TE=avr.te_s,
                            EMIN=avr.emin_pu, EMAX=avr.emax_pu))
        ss.add("TGOV1", dict(idx=f"V{bus}", syn=f"G{bus}", R=turbine.r_pu, T1=turbine.t1_s, VMAX=turbine.vmax_pu,
                             VMIN=turbine.vmin_pu, T2=turbine.t2_s, T3=turbine.t3_s, Dt=turbine.dt_pu))
    near, far = study.LINE.split()[1].split("-")
    ss.add("Fault", dict(bus=int(near), tf=study.FAULT, tc=clear_s, xf=1e-4, rf=0))
    ss.add("Toggle", dict(model="Line", dev=f"{near}-{far}", t=clear_s))
    ss.setup()
    for name in ("p2p", "p2i", "q2q", "q2i"):
        setattr(ss.PQ.config, name, 0)
    ss.PQ.config.p2z = ss.PQ.config.q2z = 1  # constant impedances
    ss.PFlow.config.tol = 1e-11
    ss.PFlow.run()
    print(f"power flow: voltages differ by {np.abs(ss.Bus.v.v - flow.vm).max():.1e} per unit and "
          f"{np.abs(np.degrees(ss.Bus.a.v) - flow.va).max():.1e} degrees")
    ss.TDS.config.tf, ss.TDS.config.tstep, ss.TDS.config.tol = end, STEP, 1e-8
    ss.TDS.config.fixt, ss.TDS.config.shrinkt, ss.TDS.config.no_tqdm = 1, 0, 1
    return ss


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)

    case = study.load_case()
    run, units = study.simulate(case), study.units(case)
    clear_s = float(np.mean([*study.opened(run).values()]))
    ss = system(case, clear_s, study.END)
    ss.TDS.run()
    if ss.exit_code:
        raise SystemExit("ANDES did not finish")
    t, hz = np.array(ss.dae.ts.t), 60 * ss.dae.ts.x[:, ss.GENROU.omega.a]
    path = args.out / "ieee39_andes.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["t_s", *(f"hz_{unit}" for unit in units)])
        for row in range(0, len(t), EVERY):
            writer.writerow([f"{t[row]:.3f}", *(f"{value:.6f}" for value in hz[row])])

    ours = np.array([study.frequency(run, unit) for unit in units])
    apart = np.abs([ours[k] - np.interp(run.t, t, hz[:, k]) for k in range(len(units))])
    for label, begin, end in (("before the fault", 0, study.FAULT - 1e-3), ("during the fault", study.FAULT, clear_s),
                              ("in the first second after it", clear_s, clear_s + 1), ("until the end", clear_s,
                                                                                      study.END)):
        at = (run.t >= begin) & (run.t <= end)
        k, _ = np.unravel_index(np.argmax(apart[:, at]), apart[:, at].shape)
        print(f"{label}: the frequency differs by up to {apart[:, at].max():.4f} Hz, at bus {units[k]}")
    print(f"range in qtransient: {ours.min():.3f} to {ours.max():.3f} Hz, in ANDES {hz.min():.3f} to {hz.max():.3f} Hz")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
