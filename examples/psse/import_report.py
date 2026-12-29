"""Check a RAW/DYR pair and write a machine-readable compatibility report."""

import argparse
import json
from pathlib import Path

from qtransient import powerflow as pf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("dyr", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="destination JSON file")
    parser.add_argument("--skip-model", action="append", default=[], help="explicit DYR omission (repeatable)")
    parser.add_argument("--leave-out", action="append", default=[], help="explicit RAW exclusion (repeatable)")
    parser.add_argument("--check-start", action="store_true", help="also simulate 20 ms at 50 us")
    parser.add_argument("--strict", action="store_true", help="fail on review items as well as errors")
    args = parser.parse_args()
    if args.out.resolve() in (args.raw.resolve(), args.dyr.resolve()):
        parser.error("choose an output file different from the inputs")
    report = pf.psse_report(args.raw, args.dyr, replace=dict.fromkeys(args.skip_model),
                            leave_out=args.leave_out, check_start=args.check_start)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{report['status']}: {len(report['units'])} units, {len(report['records'])} records. See {args.out}")
    for message in report["errors"] + report["warnings"]:
        print(message)
    return int(report["status"] == "blocked" or (args.strict and report["status"] == "review"))


if __name__ == "__main__":
    raise SystemExit(main())
