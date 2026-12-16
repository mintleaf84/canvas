"""Reconcile a fixed baseline with completed wheel cases and explicit limitations."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from verify_ase_wheel import save_csv


KEY = ("canvas_entry", "option", "owner")
DISPOSITIONS = {"inapplicable", "blocked", "partial", "unverified"}


def key(row):
    return tuple(row.get(field, "") for field in KEY)


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return {key(row): row for row in csv.DictReader(stream)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("dispositions", nargs="*", type=Path)
    parser.add_argument("--matrix", type=Path, help="use a reconciled capability matrix")
    args = parser.parse_args()

    baseline = read_rows(args.baseline)
    final = read_rows(args.matrix or args.result / "capability_matrix.csv")
    dispositions = {}
    for path in args.dispositions:
        for row in json.loads(path.read_text(encoding="utf-8")):
            identity = key(row)
            if (identity not in baseline or identity in dispositions
                    or row["disposition"] not in DISPOSITIONS
                    or not row["reason"].strip() or not row["evidence"]):
                raise ValueError(f"Invalid disposition in {path}: {row}")
            dispositions[identity] = row

    outcomes = []
    for identity in baseline:
        if identity not in final:
            raise ValueError(f"Baseline entry disappeared from the wheel: {identity}")
        row = final[identity]
        passed = [item.removesuffix("=pass") for item in row["case_status"].split(";")
                  if item.endswith("=pass")]
        if row["classification"] == "case_linked" and passed:
            disposition = {"disposition": "verified", "reason": row["reason"],
                           "evidence": "; ".join(passed)}
        else:
            disposition = dispositions.get(identity, {
                "disposition": "unassessed",
                "reason": "No verified evidence or disposition.",
                "evidence": "",
            })
        outcomes.append({**row, **{k: disposition[k]
                                   for k in ("disposition", "reason", "evidence")}})
    save_csv(args.result / "remaining-baseline-resolution.csv", outcomes)
    counts = Counter(row["disposition"] for row in outcomes)
    print(json.dumps(dict(sorted(counts.items())), indent=2))
    return int(bool(counts["unassessed"] or counts["unverified"]))


if __name__ == "__main__":
    raise SystemExit(main())
