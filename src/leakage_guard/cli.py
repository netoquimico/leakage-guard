"""Command line: leakage-guard data.csv --target y --group batch"""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from .checks import audit

ICON = {"ok": "[ OK ]", "warning": "[WARN]", "critical": "[FAIL]"}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="leakage-guard", description=__doc__)
    p.add_argument("csv")
    p.add_argument("--target", required=True)
    p.add_argument("--group", required=True, help="column identifying batch/lot/sample/replicate set")
    p.add_argument("--features", nargs="*", help="feature columns (default: all others)")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    a = p.parse_args(argv)
    df = pd.read_csv(a.csv)
    findings = audit(df, a.target, a.group, a.features)
    if a.json:
        print(json.dumps([f.__dict__ for f in findings], indent=2, default=float))
    else:
        for f in findings:
            print(f"{ICON[f.severity]} {f.check}: {f.message}")
    return 1 if any(f.severity == "critical" for f in findings) else 0


if __name__ == "__main__":
    sys.exit(main())
