#!/usr/bin/env python3
"""Run DC-EMT, an open model of a data center, in PSCAD/EMTDC and save what it takes from the grid.

The model comes from X. Zhao, Y. Tang and J. Zhao, "Open-Source Multi-Fidelity EMT Modeling of Data Center Loads for
Power System Studies", https://arxiv.org/abs/2611.10179. It is not part of qtransient. Download ``DC-EMT_v1.zip`` from
https://github.com/xingyuz-phd/Generic-EMT-Modeling-of-Data-Center-Load and put ``DC_EMT_lib.pslx`` and
``DC_EMT_demo.pscx`` into a folder ``dc_emt`` beside this script.

Then run it like run_pscad_benchmark.py, whose helper functions it uses: on a Windows computer with PSCAD 5 and the
mhi.pscad automation library, or by double-clicking run_data_center_benchmark.bat. It works on copies of both files in a
new folder ``pscad_cases_<time>``, writes ``results\\pscad_dc_<case>.csv`` for each case and closes the project. It does
not change PSCAD settings. A log goes to ``data_center_benchmark.log``.

Everything is as in the published project except for the values in ``CASES``: the voltage dip, how fast the grid
voltage returns, how fast the uninterruptible power supplies (UPS) take over their load again, and the end of the run.
"""

from __future__ import annotations

import csv
import shutil
import sys
import time
from pathlib import Path

import run_transformer_benchmark as tx
from run_pscad_benchmark import HERE, RESULTS, log, safe

MODEL = HERE / "dc_emt"
FILES = "DC_EMT_lib.pslx", "DC_EMT_demo.pscx"
SPACING_US, FIRST_S = 1000.0, 4.5  # the files begin half a second before the dip
# The voltage in per unit, 0 while the UPS take their power from the grid and 1 while it comes from their batteries, the
# meters in MW and Mvar, and the DC voltages of a UPS and of a drive in kV
SIGNALS = "Vrms", "UPS_mode", "mP_pcc", "mQ_pcc", "mP_ups", "mP_vfd", "mP_static", "vdc_ups", "vdc_vfd"
# Values of the published project. V_dip is the depth of the dip: 0.55 leaves 0.45 per unit
PUBLISHED = dict(t_dip=5, t_clear=6, V_dip=0.55, rate_dip=10, rate_rec=0.2, ramp_rate_limit=10)
CASES = [
    ("published", dict(step_us=10, end=16)),
    ("half_step", dict(step_us=5, end=11)),
    ("slow_return", dict(step_us=10, end=12, ramp_rate_limit=0.5)),
    ("late_transfer", dict(step_us=10, end=11, t_clear=7, V_dip=0.4, rate_rec=10)),
    ("ride_through", dict(step_us=10, end=7, t_clear=5.3, V_dip=0.3, rate_rec=10)),
]


def wait_and_tell(project, timeout=4 * 3600.0):
    """Wait until the run has ended, and write its progress into the log every half a minute."""
    start = told = time.time()
    while time.time() - start < timeout:
        status = safe(project.run_status)
        if not isinstance(status, tuple) or status[0] is None:
            return
        if time.time() - told > 30:
            told = time.time()
            log.info("    %.0f s: %s", told - start, status)
        time.sleep(0.5)
    raise TimeoutError(f"{project} still runs after {timeout} s")


def open_model(pscad, folder, projects):
    """The published project from copies of its files in this folder. Later cases use the same one."""
    if projects:
        return projects[0]
    missing = [name for name in FILES if not (MODEL / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{', '.join(missing)} missing in {MODEL}. The first lines of this script say where "
                                "to get them")
    names = [Path(name).stem for name in FILES]
    open_already = [info["name"] for info in pscad.projects() if info["name"] in names]
    if open_already:
        raise RuntimeError(f"{', '.join(open_already)} is open in PSCAD. Close it there first")
    for name in FILES:
        shutil.copy2(MODEL / name, folder / name)
    pscad.load(*(str(folder / name) for name in FILES))
    library, project = (pscad.project(name) for name in names)
    projects += project, library  # closed in this order at the end
    log.info("  loaded %s with the settings %s", project.filename, safe(project.parameters))
    return project


def change(canvas, definition, values):
    """Give new values to the only block of this kind."""
    block = canvas.find(definition)
    before = block.parameters()
    block.parameters(parameters={name: f"{value:g}" for name, value in values.items()})
    after = block.parameters()
    log.info("  %s: %s", definition, {name: f"{before[name]} -> {after[name]}" for name in values})


def write_results(results, path):
    """Save the signals above from EMTDC's output files. Return the number of samples and the last time."""
    with results as out:
        columns = [0] + [out.column(signal) for signal in SIGNALS]
        later = (values for values in out if values and float(values[0]) > FIRST_S - 1e-6)
        rows = [[f"{float(values[k]):.6g}" for k in columns] for values in later]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["TIME", *SIGNALS])
        writer.writerows(rows)
    return len(rows), rows[-1][0]


def run_case(pscad, case, folder, out_file_cls, projects):
    name, own = case
    data = {**PUBLISHED, **own}
    log.info("=== case %s: %s", name, data)
    project = open_model(pscad, folder, projects)
    canvas = project.canvas("Main")
    dip = "t_dip", "t_clear", "V_dip", "rate_dip", "rate_rec"
    change(canvas, "DC_EMT_lib:Voltage_Dip_Generator", {key: data[key] for key in dip})
    change(canvas, "DC_EMT_lib:DCDC_Avg_Model", {"ramp_rate_limit": data["ramp_rate_limit"]})
    stem = f"dc_{name}"
    project.parameters(time_step=data["step_us"], sample_step=SPACING_US, time_duration=data["end"], PlotType="OUT",
                       output_filename=f"{stem}.out")
    project.save()
    start = time.time()
    project.run()
    wait_and_tell(project)
    took = time.time() - start
    temp = Path(project.temp_folder)
    if not (temp / f"{stem}.inf").is_file():
        for m in safe(project.messages) or []:
            log.info("  message [%s] %s", getattr(m, "status", ""), getattr(m, "text", m))
        raise RuntimeError(f"no EMTDC output {stem} in {temp}: {safe(project.output)}")
    path = RESULTS / f"pscad_{stem}.csv"
    samples, last = write_results(out_file_cls(str(temp / stem)), path)
    log.info("  %d samples up to %s s after %.0f s", samples, last, took)
    for m in safe(project.messages) or []:
        log.info("  message [%s] %s", getattr(m, "status", ""), getattr(m, "text", m))
    log.info("  output: %s", str(safe(project.output))[-1500:])
    log.info("  saved %s", path)


if __name__ == "__main__":
    sys.exit(tx.main(CASES, run_case, HERE / "data_center_benchmark.log"))
