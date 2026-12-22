"""Solve case118.raw in PSS/E and save the bus voltages for compare_with_psse.py.

Run this file in PSS/E (the same way you run any Python script in PSS/E), or
from a Python that can import psspy. It reads case118.raw from this folder and
writes psse_case118_solution.csv next to it.

Settings, chosen to match qtransient's AC power flow:
  * full Newton-Raphson (FNSL), starting from the voltages in the RAW file
  * tap, area interchange, phase shift, dc tap and switched shunt adjustment off
  * the RAW file widens generator var limits to +/-9999 Mvar, because qtransient
    does not enforce var limits; the var limit option then cannot change the answer
  * the Newton tolerance is tightened as far as PSS/E accepts, and the value PSS/E
    actually used is written to the CSV header
"""

from __future__ import print_function

import os

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "case118.raw")
OUT = os.path.join(HERE, "psse_case118_solution.csv")
TOLERANCES_MW = [0.001, 0.01, 0.1]  # tightest first; 0.1 is the PSS/E default

try:
    import psspy
except ImportError:
    import psse36  # noqa: F401  adds the PSS/E 36 folders to sys.path (use psse35 for PSS/E 35)
    import psspy


def read_case():
    ierr = None
    for _ in range(2):
        try:
            ierr = psspy.readrawversion(0, "33", RAW)
        except Exception as exc:  # PSS/E not initialized yet
            print("readrawversion:", exc)
            ierr = None
        if ierr == 0:
            return
        psspy.psseinit(2000)
    raise SystemExit("Could not read %s (ierr=%s)" % (RAW, ierr))


def set_newton_tolerance(tol):
    """Set TOLN with whichever solution_parameters API this PSS/E has; return the value PSS/E reports back."""
    for name in ("solution_parameters_5", "solution_parameters_4", "solution_parameters_3"):
        func = getattr(psspy, name, None)
        if func is None:
            continue
        try:
            func(realar6=tol)
        except Exception:
            continue
        break
    try:
        got = psspy.prmdat("TOLN")
        return got[1] if isinstance(got, (tuple, list)) else got
    except Exception:
        return None


def main():
    status, used_tol, iterations = None, None, None
    for tol in TOLERANCES_MW:
        read_case()
        used_tol = set_newton_tolerance(tol)
        psspy.fnsl([0, 0, 0, 0, 0, 0, 99, 0])
        status = psspy.solved()
        try:
            iterations = psspy.iterat()
        except Exception:
            iterations = None
        print("TOLN requested %g MW, PSS/E reports %s, solved() = %s" % (tol, used_tol, status))
        if status == 0:
            break

    ierr, (numbers,) = psspy.abusint(-1, 2, "NUMBER")
    ierr2, (vm, va) = psspy.abusreal(-1, 2, ["PU", "ANGLED"])
    if ierr or ierr2:
        raise SystemExit("bus data retrieval failed (ierr=%s, %s)" % (ierr, ierr2))
    try:
        version = psspy.psseversion()
    except Exception:
        version = "unknown"

    with open(OUT, "w") as f:
        f.write("# PSS/E version: %s\n" % (version,))
        f.write("# solved(): %s (0 means converged), iterations: %s\n" % (status, iterations))
        f.write("# Newton tolerance TOLN (MW/Mvar): %s\n" % (used_tol,))
        f.write("bus,vm_pu,va_deg\n")
        for n, v, a in zip(numbers, vm, va):
            f.write("%d,%.9f,%.9f\n" % (n, v, a))
    print("Wrote %d buses to %s" % (len(numbers), OUT))


main()
