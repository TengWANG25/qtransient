#!/usr/bin/env python3
"""Draw synchronous generators in PSCAD/EMTDC and run them.

Run it like run_pscad_benchmark.py, whose helper functions it uses: on a
Windows computer with PSCAD 5 and the mhi.pscad automation library, or by
double-clicking run_generator_benchmark.bat. It creates three new cases in a new
folder ``pscad_cases_<time>``, runs each case with four time steps, writes
``results\\pscad_sg_<case>.csv`` and unloads the cases. It does not change PSCAD
settings. A log goes to ``generator_benchmark.log``.

Each case has the synchronous machine of PSCAD's master library behind resistance and
inductance on three sources that follow a signal. The exciter and the governor are drawn
from the blocks of the library. In the first case a generator without controls on a grid
rides through a sag of two phases. In the second case the sources fall to zero, so what is
left of the grid is a load that an exciter and a governor pick up. In the third case a
turbine loads the generator, and a sag drives the exciter to its ceiling.

The machine begins as a source, as PSCAD recommends. It becomes a machine at 0.1 s and
its rotor is free from 0.15 s on. It has no load until the first event.
"""

from __future__ import annotations

import math
import sys
from functools import partial

import run_grid_following_benchmark as gf
import run_transformer_benchmark as tx
from run_grid_following_benchmark import HERE, OUTPUT, ammeter, driven_source, in_line, signal
from run_pscad_benchmark import INPUT, describe, log, port_named, ports_of, value_text
from run_transformer_benchmark import ROWS, voltmeter, wire

HZ, RISE = 60.0, 0.05  # Hz, s until the voltages have their full size
MACHINE, FREE = 0.1, 0.15  # s, the source becomes a machine, and its rotor becomes free
W = 2 * math.pi * HZ
#: Generator with salient poles for a diesel engine, and a turbine generator with a round rotor. Per unit and seconds
GENSET = dict(rated_va=2.5e6, rated_v=480.0, poles=4, xd_pu=2.75, xq_pu=1.65, xd1_pu=0.18, xd2_pu=0.13, xq2_pu=0.22,
              xl_pu=0.08, ra_pu=0.008, td10_s=3.2, td20_s=0.02, tq20_s=0.10, inertia_s=1.1)
TURBINE = dict(rated_va=555e6, rated_v=24e3, poles=2, xd_pu=1.81, xq_pu=1.76, xd1_pu=0.30, xq1_pu=0.65, xd2_pu=0.23,
               xq2_pu=0.25, xl_pu=0.15, ra_pu=0.003, td10_s=8.0, tq10_s=1.0, td20_s=0.03, tq20_s=0.07, inertia_s=3.5)
CASES = [
    # Resistance and reactance towards the sources, their voltage as pairs of time and magnitude after an event, the
    # phases that follow it, power as (level, start and end of its ramp), and the data of the controls
    ("two_phases", dict(machine=GENSET, end=1.0, spacing_us=800.0, r=0.03, x=0.2, phases="BC",
                        size=((0.5, 1.0), (0.505, 0.4), (0.6, 0.4), (0.605, 1.0)), power=(0.7, 0.2, 0.4))),
    ("load", dict(machine=GENSET, end=1.6, spacing_us=1000.0, r=1.0, x=0.6, phases="ABC",
                  size=((0.3, 1.0), (0.305, 0.0)), power=(0.0, 0.2, 0.3),
                  exciter=dict(k=200.0, ta_tb=0.1, tb_s=5.0, te_s=0.05, emin_pu=-5.0, emax_pu=5.0),
                  governor=dict(r_pu=0.05, t1_s=0.1, t2_s=0.2, t3_s=0.4, vmin_pu=0.0, vmax_pu=1.1))),
    ("swing", dict(machine=TURBINE, end=2.0, spacing_us=1000.0, r=0.03, x=0.3, phases="ABC",
                   size=((1.0, 1.0), (1.005, 0.4), (1.15, 0.4), (1.155, 1.0)), power=(0.8, 0.3, 0.7),
                   exciter=dict(k=200.0, ta_tb=0.1, tb_s=10.0, te_s=0.05, emin_pu=0.0, emax_pu=5.0))),
]
#: Currents out of the machine in kA, its voltages in kV, speed, torque, field voltage and turbine power in per unit
SIGNALS = ("I_GA", "I_GB", "V_TA", "V_TB", "V_TC", "W_G", "T_E", "E_F", "P_M")


def windings(core, steps):
    """Resistance and leakage reactance of the windings of one axis, from reactances without the leakage and times."""
    out, before = [], core
    for after, seconds in steps:
        x = before * after / (before - after)
        out.append(((x + before) / (W * seconds), x))
        before = after
    return out


def equivalent_circuit(m):
    """The parameters of PSCAD's machine in its format of an equivalent circuit."""
    xl = m["xl_pu"]
    core_d, core_q = m["xd_pu"] - xl, m["xq_pu"] - xl
    field, damper = windings(core_d, [(m["xd1_pu"] - xl, m["td10_s"]), (m["xd2_pu"] - xl, m["td20_s"])])
    steps = [(m["xq1_pu"] - xl, m["tq10_s"])] if "xq1_pu" in m else []
    dampers = windings(core_q, [*steps, (m["xq2_pu"] - xl, m["tq20_s"])])
    names = [("Rs1", m["ra_pu"]), ("XS1", xl), ("XMD0", core_d), ("R2D", field[0]), ("X2D", field[1]),
             ("R3D", damper[0]), ("X3D", damper[1]), ("X230", 0.0), ("XMQ", core_q)]
    for n, (r, x) in enumerate(dampers, 2):
        names += [(f"R{n}Q", r), (f"X{n}Q", x)]
    if len(dampers) == 2:
        names.append(("X231", 0.0))
    return {"Nqaxw": str(len(dampers)), **{name: f"{value!r} [pu]" for name, value in names}}


def shape(b, data):
    """Signals of the sources: the rise at the start, and then the magnitudes that the case asks for."""
    b.ramp(0, RISE, "RS")
    parts = []
    for n, ((t1, v1), (t2, v2)) in enumerate(zip(data["size"], data["size"][1:])):
        if v1 != v2:
            b.ramp(t1, t2, f"R{n}")
            b.gain(f"R{n}", v2 - v1, f"P{n}")
            parts.append(f"P{n}")
    b.add("MS", RS=1, **dict.fromkeys(parts, 1))
    b.gain("TM", W, "GW")
    b.const(0, "NIL")
    b.const(-data["machine"]["rated_v"] * math.sqrt(2 / 3) / 1e3, "VP")  # so phase a is a sine
    b.to_abc("NIL", "VP", "GW", ["UA", "UB", "UC"])
    for phase in "ABC":
        b.mult("U" + phase, "MS" if phase in data["phases"] else "RS", "VG" + phase)


def after(b, seconds, out):
    """1 from this time on and 0 before, as an integer."""
    b("compare", {"X": repr(seconds), "OL": "0", "OH": "1", "INTR": "0", "Dim": "1", "conv": "1"}, ["TM"], [out])


def lag(b, x, gain, seconds, start, out, limits=None):
    low, high = limits or (-1e6, 1e6)
    b("realpole", {"Limit": "1" if limits else "0", "COM": "Real_Pole", "Reset": "2", "YO": repr(start), "G": repr(gain),
                   "T": f"{seconds!r} [s]", "Max": repr(high), "Min": repr(low), "Dim": "1"}, [x], [out])


def lead_lag(b, x, gain, lead_s, lag_s, start, out):
    b("leadlag", {"Limit": "0", "COM": "Lead_Lag", "Reset": "2", "YO": repr(start), "G": repr(gain), "Dim": "1",
                  "T1": f"{lead_s!r} [s]", "T2": f"{lag_s!r} [s]"}, [x], [out])


def controls(b, data):
    """Field voltage E_F and turbine power P_M, then the torque TQ of the turbine."""
    if "exciter" in data:
        e, peak = data["exciter"], data["machine"]["rated_v"] * math.sqrt(2 / 3) / 1e3
        for phase in "ABC":
            b("square", {"DPath": "1", "Dim": "1"}, ["V_T" + phase], ["Q" + phase])
        b.add("QS", QA=1, QB=1, QC=1)
        b.gain("QS", 2 / 3 / peak ** 2, "QG")
        b("sqrt", {"DPath": "1", "Dim": "1"}, ["QG"], ["VM"])
        b.const(1 + 1 / e["k"], "VR")
        b.add("ER", VR=1, VM=-1)
        # Until the rotor is free the exciter rests at the field voltage for no load
        b.const(1 / e["k"], "EC")
        b("select", {"A": "1", "DPath": "1", "COM": "Selector", "Dim": "1"}, ["ER", "EC", "FRE"], ["EI"])
        lead_lag(b, "EI", e["k"], e["ta_tb"] * e["tb_s"], e["tb_s"], 1.0, "EL")
        lag(b, "EL", 1.0, e["te_s"], 1.0, "E_F", (e["emin_pu"], e["emax_pu"]))
    else:
        b.const(1, "E_F")
    level, start, end = data["power"]
    b.ramp(start, end, "PB")
    b.gain("PB", level, "PR" if "governor" in data else "P_M")
    if "governor" in data:
        g = data["governor"]
        b.const(1, "ONE")
        b.add("DW", W_G=1, ONE=-1)
        b.gain("DW", 1 / g["r_pu"], "DR")
        b.add("PO", PR=1, DR=-1)
        lag(b, "PO", 1.0, g["t1_s"], 0.0, "PV", (g["vmin_pu"], g["vmax_pu"]))
        lead_lag(b, "PV", 1.0, g["t2_s"], g["t3_s"], 0.0, "P_M")
    b.div("P_M", "W_G", "TQ")


def machine(canvas, blocks, data, at):
    """The machine with its terminals on the right."""
    m = data["machine"]
    part = canvas.create_component("master:sync_machine", *at)
    part.parameters(parameters={
        "Name": "G1", "Cnfg": "1", "MM": "1", "MSat": "0", "icTyp": "0", "View": "0", "Neut": "0", "Term": "0",
        "Ospd": "1", "Iscl": "0", "IorMVA": "1", "machsw": signal("S2M"), "Enab": signal("FRE"),
        "Vbase": f"{m['rated_v'] / math.sqrt(3) / 1e3!r} [kV]", "MVA": f"{m['rated_va'] / 1e6!r} [MVA]",
        "OMO": f"{W!r} [rad/s]", "H": f"{m['inertia_s']!r} [s]", "D": "0.0 [pu]", "RNeut": "1.0E6 [pu]",
        "XNeut": "0.0 [pu]", "Ri": "1.0E6 [pu]", **equivalent_circuit(m), "VT": "1.0 [pu]", "Pheta": "0.0 [rad]",
        "Trmpv": f"{RISE!r} [s]"})
    log.info("  machine %s: %s", describe(part), part.parameters())
    ports = {p.name.lower(): p for p in part.ports().values()}
    for name, label, kind in (("efldn", "E_F", INPUT), ("tmech", "TQ", INPUT), ("speed", "W_G", OUTPUT),
                              ("telect", "T_E", OUTPUT)):
        if int(ports[name].type) != kind:
            raise RuntimeError(f"unexpected ports of the machine: {describe(part)}")
        blocks.label(ports[name], label, tuple(part.location))
    return part


def build(canvas, short, data):
    """Draw one case. Each phase is a row from the machine on the left to its source on the right."""
    canvas.parameters(size="34X44")
    b, m = gf.Blocks(canvas), data["machine"]
    b("time-sig", {}, [], ["TM"])
    shape(b, data)
    after(b, MACHINE, "S2M")
    after(b, FREE, "FRE")
    controls(b, data)
    ohm = m["rated_v"] ** 2 / m["rated_va"]
    part = machine(canvas, b, data, (28, ROWS["B"]))
    for phase, y in ROWS.items():
        port = port_named(part, "N" + phase)
        wire(canvas, (port.x, port.y), (36, port.y), (36, y), (42, y), (46, y))
        voltmeter(canvas, "V_T" + phase, (42, y))
        end = ammeter(canvas, "I_G" + phase, (46, y))
        wire(canvas, (end.x, y), (52, y))
        end = in_line(canvas, "master:inductor", {"L": value_text("L", data["x"] * ohm / W)}, (52, y))
        wire(canvas, (end.x, y), (58, y))
        far = driven_source(canvas, b, data["r"] * ohm, "S" + phase, "VG" + phase, (58, y), False)
        wire(canvas, (far.x, far.y), (far.x, far.y + 4))
        tx.ground(canvas, (far.x, far.y + 4))
    for k, name in enumerate(SIGNALS):
        channel = canvas.create_component("master:pgb", 110 + 18 * (k % 3), 30 + 10 * (k // 3))
        channel.parameters(parameters={"Name": name, "Group": "SG",
                                       "Units": {"I": "kA", "V": "kV"}.get(name[0], "pu")})
        (pin,) = ports_of(channel, INPUT)
        b.label(pin, name, (pin.x + 2, pin.y))
    log.info("  %d control blocks", b.count)
    return SIGNALS


run_case = partial(gf.run_case, prefix="sg_", build=build)

if __name__ == "__main__":
    sys.exit(tx.main(CASES, run_case, HERE / "generator_benchmark.log"))
