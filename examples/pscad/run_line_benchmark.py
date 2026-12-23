#!/usr/bin/env python3
"""Build and run the transmission line benchmark in PSCAD/EMTDC.

Run it like run_pscad_benchmark.py, whose helper functions it uses: on a
Windows computer with PSCAD 5 and the mhi.pscad automation library, or by
double-clicking run_line_benchmark.bat. It creates six new cases in a new
folder ``pscad_cases_<time>``, runs each case, writes
``results\\pscad_tl_<case>.csv`` and unloads the cases. It does not change
PSCAD settings. A log goes to ``line_benchmark.log``.

In every case a 230 kV source behind 3.8 ohm and 100 mH energizes a line from
rest. The line is PSCAD's Bergeron model with interpolated travel times. Its
data are entered as resistance, travel time and surge impedance of the positive
and the zero sequence. The values are our choice, close to PSCAD's defaults.
"""

from __future__ import annotations

import math
import shutil
import sys
from pathlib import Path

import run_transformer_benchmark as tx
from run_pscad_benchmark import (ELECTRICAL, INPUT, RESULTS, SCRATCH, describe, log, move_port_to, oriented_source,
                                 port_named, ports_of, safe, source_params, two_terminal, value_text, wait_until_idle)
from run_transformer_benchmark import DELTA, TRANSMISSION, WYE, ground, shunt, voltmeter, wire

HERE = Path(__file__).resolve().parent

DT_US, T_END, HZ, KV = 50.0, 0.03, 60.0, 230.0
SOURCE_OHM, SOURCE_H = 3.8, 100e-3
# Per metre: resistance in ohm, travel time in s, surge impedance in ohm, for the positive and the zero sequence.
# Waves need 6.8 and 9.2 time steps for 100 km. When a travel time was exactly 7 steps, PSCAD 5.0.2 stopped with
# an error message about dimensions.
DATA = dict(r1=5e-5, t1=3.4e-9, z1=380.0, r0=3.5e-4, t0=4.6e-9, z0=750.0)
LOAD_OHM, LOAD_F = (400.0, 500.0, 700.0), 1e-6
# name, conductors, length in km, what is connected to the far end
CASES = [
    ("single", 1, 100.0, "open"),
    ("open", 3, 100.0, "open"),
    ("loaded", 3, 100.0, "load"),
    ("onto_fault", 3, 100.0, "fault"),
    ("short", 3, 22.0, "load"),  # 1.496 and 2.024 time steps
    ("system", 3, 100.0, "transformer"),
]
FAULT_OHM = 1.0  # from phase a to ground
LINE = """<Definition classid="RowDefn" name="LINE1" group="" url="" version="" build="" view="false" instances="0">
<paramlist name=""><param name="Description" value="" /><param name="type" value="TLine" /></paramlist>
<schematic classid="RowCanvas"><paramlist><param name="show_grid" value="0" /><param name="size" value="0" />
<param name="orient" value="1" /><param name="show_border" value="0" /></paramlist></schematic></Definition>"""


def line(prj, canvas, conductors, km):
    """The line in its own corner of the page, and one interface per end. Returns the ports of both ends."""
    part = canvas.create_component(prj.create_definition(LINE), 48, 84)
    part.vertices((48, 84), (50, 84), (60, 84), (62, 84))
    part.parameters(parameters={"Name": "LINE1", "Freq": f"{HZ} [Hz]", "Length": f"{km} [km]",
                                "Dim": conductors, "Mode": "REMOTE_ENDS"})
    page = part.canvas()
    options = page.create_component("master:Line_Berg_Options", 35, 10)
    options.parameters(parameters={"BDamp": "NO", "Interp1": "YES", "Inflen": "NO"})
    values = page.create_component("master:Line_ManualYZ", 35, 30)
    values.parameters(parameters={
        "NCond": conductors, "PU": "ZSURGE_AND_TRAVEL_TIME", "Estim": "ENTER_0_DATA", "LONGLN": "NO",
        "RTP": f"{DATA['r1']!r} [ohm/m]", "TTP": f"{DATA['t1']!r} [s/m]", "ZTP": f"{DATA['z1']!r} [ohm]",
        "RTZ": f"{DATA['r0']!r} [ohm/m]", "TTZ": f"{DATA['t0']!r} [s/m]", "ZTZ": f"{DATA['z0']!r} [ohm]"})
    for title, thing in (("line", part), ("options", options), ("data", values)):
        log.info("  %s %s", title, safe(thing.parameters))
    ends = []
    for x, orient in ((50, 0), (62, 4)):  # the second one is mirrored
        end = canvas.create_component("master:tline_interface", x, 50, orient)
        end.parameters(parameters={"Name": "LINE1", "NC": str(conductors), "View": "INDIVIDUAL_PHASES"})
        log.info("  end %s", describe(end))
        ends.append(sorted(ports_of(end, ELECTRICAL), key=lambda p: p.y))
        if len(ends[-1]) != conductors:
            raise RuntimeError("the line interface shows another number of conductors")
    return ends


def join(canvas, start, port, side):
    """Wire from a point on a phase's rail to a port. side is -1 if the port faces left, 1 if it faces right."""
    bend = port.x + 4 * side
    wire(canvas, start, (bend, start[1]), (bend, port.y), (port.x, port.y))


def build_case(prj, conductors, km, far_end):
    canvas = prj.canvas("Main")
    canvas.parameters(size="34X44")
    sending, receiving = line(prj, canvas, conductors, km)
    rows = tx.ROWS if conductors == 3 else {"A": 50}
    ports = None
    if far_end == "transformer":
        tx.X_TRANSFORMER = 100
        ports, _ = tx.transformer(canvas, WYE, DELTA, 1, TRANSMISSION)
        wire(canvas, (ports["G1"].x, ports["G1"].y), (ports["G1"].x, ports["G1"].y + 2))
        ground(canvas, (ports["G1"].x, ports["G1"].y + 2))
    signals = []
    for k, (phase, y) in enumerate(rows.items()):
        params = source_params(dict(ac=True, vpk=KV * math.sqrt(2 / 3), phase_deg=(0.0, -120.0, 120.0)[k],
                                    freq=HZ, rs=SOURCE_OHM))
        source = oriented_source(canvas, {**params, "Name": "V" + phase, "CUR": ""})
        move_port_to(source, port_named(source, "NA"), (24, y))
        na, nb = port_named(source, "NA"), port_named(source, "NB")
        wire(canvas, (na.x, na.y), (28, y))
        wire(canvas, (nb.x, nb.y), (nb.x, nb.y + 2))
        ground(canvas, (nb.x, nb.y + 2))
        reactor = two_terminal(canvas, "master:inductor", {"L": value_text("L", SOURCE_H)}, "h")
        move_port_to(reactor, ports_of(reactor, ELECTRICAL)[0], (32, y))
        left, right = ports_of(reactor, ELECTRICAL)
        wire(canvas, (28, y), (left.x, left.y))
        wire(canvas, (right.x, right.y), (38, y))
        join(canvas, (38, y), sending[k], -1)
        join(canvas, (72, y), receiving[k], 1)
        meters = [("S", 28), ("K", 38), ("M", 72)]
        end, resistance, farad = 72, None, None
        if far_end == "transformer":
            join(canvas, (72, y), ports[phase + "1"], -1)
            end = 116
            join(canvas, (end, y), ports[phase + "2"], 1)
            meters.append(("L", end))
            resistance, farad = TRANSMISSION["load_ohm"][k], TRANSMISSION["load_f"]
        elif far_end == "load":
            resistance, farad = LOAD_OHM[k], LOAD_F
        elif far_end == "fault" and phase == "A":
            resistance = FAULT_OHM
        if resistance is not None:
            wire(canvas, (end, y), (end + 6, y))
            shunt(canvas, "R", resistance, (end + 6, y))
            if farad and phase == "A":
                wire(canvas, (end + 6, y), (end + 14, y))
                shunt(canvas, "C", farad, (end + 14, y))
        for node, x in meters:
            signals.append(voltmeter(canvas, f"V_{node}{phase}", (x, y)))
    for k, (signal, unit) in enumerate(signals):
        channel = canvas.create_component("master:pgb", 20 + 18 * (k % 8), 100 + 10 * (k // 8))
        channel.parameters(parameters={"Name": signal, "Group": "LINE", "Units": unit})
        (pin,) = ports_of(channel, INPUT)
        label = canvas.create_component("master:datalabel", *SCRATCH)
        label.parameters(parameters={"Name": signal})
        move_port_to(label, list(label.ports().values())[0], (pin.x - 4, pin.y))
        tip = list(label.ports().values())[0]
        wire(canvas, (tip.x, tip.y), (pin.x, pin.y))
    return [s for s, _ in signals]


def run_case(pscad, case, folder, out_file_cls, projects):
    short, *settings = case
    name = "tl_" + short
    log.info("=== case %s", name)
    prj = pscad.create_case(name, folder=str(folder))
    projects.append(prj)
    prj.parameters(time_step=DT_US, time_duration=T_END, sample_step=DT_US, PlotType="OUT",
                   output_filename=f"{name}.out")
    signals = build_case(prj, *settings)
    prj.save()
    prj.run()
    wait_until_idle(prj)
    messages = safe(prj.messages)
    for m in messages if isinstance(messages, list) else [messages]:
        log.info("  message [%s] %s", getattr(m, "status", ""), getattr(m, "text", m))
    temp = Path(prj.temp_folder)
    log.info("  files %s", sorted(p.name for p in temp.glob("*")))
    keep = RESULTS / name
    keep.mkdir(parents=True, exist_ok=True)
    for pattern in ("*.dta", "*.map", "*.inf", "Main.f", "*.tl*", "*.cl*", "LINE1*"):
        for f in temp.glob(pattern):
            if f.is_file():
                shutil.copy2(f, keep / f.name)
    infs = sorted(temp.glob("*.inf"))
    if not infs:
        raise RuntimeError(f"no EMTDC output in {temp}: {safe(prj.output)}")
    out = out_file_cls(str(temp / infs[0].stem))
    path = RESULTS / f"pscad_{name}.csv"
    out.toCSV(str(path))
    log.info("  columns %s -> %s (expected %s)", out.columns(), path, signals)


if __name__ == "__main__":
    sys.exit(tx.main(CASES, run_case, HERE / "line_benchmark.log"))
