#!/usr/bin/env python3
"""Build and run the rectifier benchmark in PSCAD/EMTDC.

Run it like run_pscad_benchmark.py, whose helper functions it uses: on a
Windows computer with PSCAD 5 and the mhi.pscad automation library, or by
double-clicking run_rectifier_benchmark.bat. It creates six new cases in a new
folder ``pscad_cases_<time>``, runs each case with four time steps, writes
``results\\pscad_rc_<case>.csv`` and unloads the cases. It does not change
PSCAD settings. A log goes to ``rectifier_benchmark.log``.

In every case sources with resistance and inductance feed a bridge of PSCAD's
diodes, whose DC side is not grounded. The sources grow from zero within 5 ms,
so nothing jumps at t = 0. Each source has a twin without a load. The voltage
between the two, divided by the source resistance, is the line current.
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import run_transformer_benchmark as tx
from run_pscad_benchmark import (ELECTRICAL, INPUT, RESULTS, SCRATCH, describe, log, move_port_to, oriented_source,
                                 port_named, ports_of, safe, source_params, two_terminal, value_text, wait_until_idle)
from run_transformer_benchmark import DELTA, WYE, ground, voltmeter, wire

HERE = Path(__file__).resolve().parent

STEPS_US = {50.0: 50.0, 20.0: 100.0, 10.0: 100.0, 5.0: 100.0}  # time step -> spacing of the saved samples
T_END, HZ = 0.05, 60.0
RISE = 5e-3  # s, "Voltage Input Time Constant" of the sources, in which PSCAD lets their voltage grow linearly
ON_OHM, OFF_OHM = 1e-3, 1e6
# Peak voltage from phase to ground, source resistance and inductance, and what is on the DC side
BASE = dict(phases="ABC", peak_v=480 * math.sqrt(2 / 3), ohm=5e-3, henry=100e-6, load_ohm=1.6, farad=None,
            choke_h=None, forward_v=0.0, snubber=None, transformer=None)
CASES = [
    ("resistor", {**BASE}),
    ("capacitor", {**BASE, "farad": 5e-3}),
    ("choke", {**BASE, "farad": 5e-3, "choke_h": 200e-6, "forward_v": 1.0}),
    ("snubbers", {**BASE, "farad": 5e-3, "snubber": (5000.0, 0.05e-6)}),  # PSCAD's default values
    ("single_phase", {**BASE, "phases": "A", "peak_v": 240 * math.sqrt(2), "ohm": 10e-3, "henry": 200e-6,
                      "farad": 10e-3, "load_ohm": 4.0}),
    ("transformer", {**BASE, "peak_v": 13.8e3 * math.sqrt(2 / 3), "ohm": 0.1, "henry": 1.5e-3, "farad": 20e-3,
                     "load_ohm": 0.4, "transformer": tx.DISTRIBUTION}),  # 2.5 MVA, 13.8 kV to 480 V, Dyn1
]
ROWS, PLUS, MINUS = tx.ROWS, 20, 86  # y of the phases and of the two DC rails, grid units


def diode(canvas, data, x, low):
    """A diode that conducts upwards. Its anode is at (x, low) and its cathode two units above."""
    part = canvas.create_component("master:peswitch", *SCRATCH, 0)
    ohm, farad = data["snubber"] or (5000.0, 0.05e-6)
    part.parameters(parameters={
        "L": "D", "Type": "0", "SNUB": "1" if data["snubber"] else "0", "INTR": "1", "RON": f"{ON_OHM!r} [ohm]",
        "ROFF": f"{OFF_OHM!r} [ohm]", "EFVD": f"{data['forward_v'] / 1e3!r} [kV]", "EBO": "1.0E5 [kV]",
        "Erw": "1.0E5 [kV]", "TEXT": "0.0 [us]", "RD": f"{ohm!r} [ohm]", "CD": value_text("C", farad)})
    ports = sorted(ports_of(part, ELECTRICAL), key=lambda p: -p.y)
    # In PSCAD's own example cases the part lies on its anode and points upwards.
    if len(ports) != 2 or (ports[0].x, ports[0].y) != tuple(part.location) or ports[0].y - ports[1].y != 2:
        raise RuntimeError(f"unexpected ports of the diode: {describe(part)}")
    move_port_to(part, ports[0], (x, low))
    return part


def source(canvas, data, k, y, x):
    """The source of phase number k at height y, with its open terminal at x."""
    params = source_params(dict(ac=True, vpk=data["peak_v"] / 1e3, phase_deg=(0.0, -120.0, 120.0)[k], freq=HZ,
                                rs=data["ohm"]))
    part = oriented_source(canvas, {**params, "Name": f"V{x}{'ABC'[k]}", "CUR": "", "Tc": f"{RISE!r} [s]"})
    move_port_to(part, port_named(part, "NA"), (x - 4, y))
    na, nb = port_named(part, "NA"), port_named(part, "NB")
    wire(canvas, (na.x, na.y), (x, y))
    wire(canvas, (nb.x, nb.y), (nb.x, nb.y + 2))
    ground(canvas, (nb.x, nb.y + 2))


def between(canvas, kind, value, x):
    """A resistor or capacitor between the two DC rails."""
    defn, pname = {"R": ("master:resistor", "R"), "C": ("master:capacitor", "C")}[kind]
    part = two_terminal(canvas, defn, {pname: value_text(kind, value)}, "v")
    top = min(ports_of(part, ELECTRICAL), key=lambda p: p.y)
    move_port_to(part, top, (x, PLUS + 10))
    top, bottom = sorted(ports_of(part, ELECTRICAL), key=lambda p: p.y)
    wire(canvas, (x, PLUS), (top.x, top.y))
    wire(canvas, (bottom.x, bottom.y), (x, MINUS))


def build_case(canvas, data):
    """Draw the network. The rail of each phase runs from its source on the left to its two diodes."""
    canvas.parameters(size="34X44")
    signals, first, ports = [], 50, None
    if data["transformer"]:
        first = 80
        ports, _ = tx.transformer(canvas, DELTA, WYE, 2, data["transformer"])
        neutral = ports["G2"]
        wire(canvas, (neutral.x, neutral.y), (neutral.x, neutral.y + 2))
        ground(canvas, (neutral.x, neutral.y + 2))
    legs = [first, first + 10, first + 20][:max(2, len(data["phases"]))]  # x of the diodes
    for k, phase in enumerate(data["phases"]):
        y = ROWS[phase]
        source(canvas, data, k, y, 28)
        source(canvas, data, k, y, 140)
        signals += [voltmeter(canvas, f"V_S{phase}", (28, y)), voltmeter(canvas, f"V_E{phase}", (140, y))]
        reactor = two_terminal(canvas, "master:inductor", {"L": value_text("L", data["henry"])}, "h")
        move_port_to(reactor, ports_of(reactor, ELECTRICAL)[0], (32, y))
        left, right = ports_of(reactor, ELECTRICAL)
        wire(canvas, (28, y), (left.x, left.y))
        if ports:
            p, q = ports[phase + "1"], ports[phase + "2"]
            wire(canvas, (right.x, right.y), (p.x - 4, y), (p.x - 4, p.y), (p.x, p.y))
            wire(canvas, (q.x, q.y), (q.x + 4, q.y), (q.x + 4, y), (legs[k], y))
        else:
            wire(canvas, (right.x, right.y), (legs[k], y))
    if len(data["phases"]) == 1:  # the second wire of a single phase is grounded
        y = ROWS["B"]
        wire(canvas, (legs[1] - 6, y + 2), (legs[1] - 6, y), (legs[1], y))
        ground(canvas, (legs[1] - 6, y + 2))
    for x, y in zip(legs, ROWS.values()):
        for low in (y - 4, y + 6):  # the anodes of the upper and the lower diode
            diode(canvas, data, x, low)
        wire(canvas, (x, y), (x, y - 4))
        wire(canvas, (x, y - 6), (x, PLUS))
        wire(canvas, (x, y), (x, y + 4))
        wire(canvas, (x, y + 6), (x, MINUS))
    # The DC side, from left to right: voltmeters, choke, capacitor, load
    x = legs[-1] + 6
    bus = x + 4
    wire(canvas, *((leg, PLUS) for leg in legs), (x, PLUS), (bus, PLUS))
    signals += [voltmeter(canvas, "V_P", (x, PLUS)), voltmeter(canvas, "V_N", (x, MINUS))]
    if data["choke_h"]:
        choke = two_terminal(canvas, "master:inductor", {"L": value_text("L", data["choke_h"])}, "h")
        move_port_to(choke, ports_of(choke, ELECTRICAL)[0], (bus, PLUS))
        _, right = ports_of(choke, ELECTRICAL)
        bus = right.x + 4
        wire(canvas, (right.x, right.y), (bus, PLUS))
        signals.append(voltmeter(canvas, "V_D", (bus, PLUS)))
    wire(canvas, *((leg, MINUS) for leg in legs), (x, MINUS), (bus + 6, MINUS), (bus + 14, MINUS))
    wire(canvas, (bus, PLUS), (bus + 6, PLUS), (bus + 14, PLUS))
    if data["farad"]:
        between(canvas, "C", data["farad"], bus + 6)
    between(canvas, "R", data["load_ohm"], bus + 14)
    # Output channels
    for k, (signal, unit) in enumerate(signals):
        channel = canvas.create_component("master:pgb", 20 + 18 * (k % 8), 100 + 10 * (k // 8))
        channel.parameters(parameters={"Name": signal, "Group": "RC", "Units": unit})
        (pin,) = ports_of(channel, INPUT)
        label = canvas.create_component("master:datalabel", *SCRATCH)
        label.parameters(parameters={"Name": signal})
        move_port_to(label, list(label.ports().values())[0], (pin.x - 4, pin.y))
        tip = list(label.ports().values())[0]
        wire(canvas, (tip.x, tip.y), (pin.x, pin.y))
    return [s for s, _ in signals]


def run_case(pscad, case, folder, out_file_cls, projects):
    short, data = case
    name = "rc_" + short
    log.info("=== case %s", name)
    prj = pscad.create_case(name, folder=str(folder))
    projects.append(prj)
    prj.parameters(time_duration=T_END, PlotType="OUT")
    signals = build_case(prj.canvas("Main"), data)
    prj.save()
    log.info("  settings %s", safe(prj.parameters))
    rows = []
    for dt, spacing in STEPS_US.items():
        stem = f"{name}_{dt:g}us"
        prj.parameters(time_step=dt, sample_step=spacing, output_filename=f"{stem}.out")
        prj.run()
        wait_until_idle(prj)
        temp = Path(prj.temp_folder)
        if not (temp / f"{stem}.inf").is_file():
            for m in safe(prj.messages) or []:
                log.info("  message [%s] %s", getattr(m, "status", ""), getattr(m, "text", m))
            raise RuntimeError(f"no EMTDC output {stem} in {temp}: {safe(prj.output)}")
        with out_file_cls(str(temp / stem)) as out:
            columns = [0] + [out.column(signal) for signal in signals]
            samples = [[f"{dt:g}"] + [f"{float(values[k]):.11g}" for k in columns]
                       for values in out if values]  # the first line of the files is blank
        rows += samples
        log.info("  step %g us: %d samples up to %s s", dt, len(samples), samples[-1][1])
    messages = safe(prj.messages)
    for m in messages if isinstance(messages, list) else [messages]:
        log.info("  message [%s] %s", getattr(m, "status", ""), getattr(m, "text", m))
    path = RESULTS / f"pscad_{name}.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["STEP_US", "TIME", *signals])
        writer.writerows(rows)
    log.info("  saved %s", path)


if __name__ == "__main__":
    sys.exit(tx.main(CASES, run_case, HERE / "rectifier_benchmark.log"))
