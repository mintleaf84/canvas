"""Run the Al scouting deck and compare a resolved melting point with ITS-90."""

import argparse
import json
from pathlib import Path

from canvas.cli.requests import execute
from canvas.io.json_config import read_json_config


def comparison(summary, reference):
    """Report signed and relative errors only for a resolved isobaric bracket."""
    p_ref = reference["pressure_gpa"]
    if abs(summary["target_pressure_gpa"] - p_ref) > 1e-10:
        raise ValueError("The simulated and experimental reference pressures differ.")
    measured = summary.get("melting_temperature_k")
    result = dict(experimental_temperature_k=reference["temperature_k"],
                  melting_status=summary["melting_status"], model_temperature_k=None,
                  signed_error_k=None, absolute_error_k=None, relative_error_pct=None)
    if measured is not None and summary["melting_status"] == "bracketed":
        lo, hi = summary["bracket_k"]
        endpoints = {row["temperature_k"]: row for row in summary["temperatures"]}
        for temperature, sign in ((lo, 1), (hi, -1)):
            row = endpoints[temperature]
            if row["replicas"] < 3 or row["sign"] != sign:
                raise ValueError("The bracket lacks independent, resolved velocities.")
        delta = measured - reference["temperature_k"]
        result.update(model_temperature_k=measured, signed_error_k=delta,
                      absolute_error_k=abs(delta),
                      relative_error_pct=100 * delta / reference["temperature_k"],
                      bracket_k=[lo, hi], bootstrap_95_k=summary.get(
                          "melting_temperature_bootstrap_95_k"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--validate-only", action="store_true")
    modes.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    deck = base / "task.json"
    params = read_json_config(deck, expected_task="coexistence")
    if not args.report_only:
        request = json.loads(deck.read_text())
        receipt = execute(request, base, source=deck, check=args.validate_only)
        if args.validate_only:
            print(json.dumps(receipt, indent=2))
            return
    result_path = Path(params["output_directory"]) / "coexistence.json"
    summary = json.loads(result_path.read_text())
    reference = json.loads((base / "reference.json").read_text())
    print(json.dumps(comparison(summary, reference), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
