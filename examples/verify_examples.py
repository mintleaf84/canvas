"""Validate every example or execute selected three-format comparisons."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import runpy
import tempfile

from _common import (
    EXAMPLES_ROOT,
    assert_equivalent,
    configuration_signature,
    read_deck,
    run_payload,
    runtime_payload,
    validate_payload,
)


def verify_case(entry, *, compare=False, output_dir=None, model=None, device=None):
    """Check a case's actual Python source and both emitted parameter files."""
    base = EXAMPLES_ROOT / entry["folder"]
    name = entry["name"]
    script = base / ("run.py" if name == "input" else f"run_{name}.py")
    ini = base / ("task.in" if name == "input" else f"task_{name}.in")
    manifests = {
        "python": runpy.run_path(str(script))["CONFIG"],
        "input": read_deck(ini),
        "json": read_deck(base / ("task.json" if name == "input" else f"{name}.json")),
    }
    values = {}
    for kind, manifest in manifests.items():
        values[kind] = configuration_signature(manifest, base)
        validate_payload(runtime_payload(manifest, model=model, device=device), base)
    if values["python"] != values["input"] or values["python"] != values["json"]:
        raise AssertionError("Resolved task parameters differ between formats")
    result = {
        "case": f'{entry["folder"]}:{name}',
        "jobs": len(values["python"]["jobs"]),
        "parameter_equivalence": "passed",
        "prerequisites": "passed",
        "numerical_equivalence": "not_run",
    }
    if compare:
        with tempfile.TemporaryDirectory(prefix="canvas_examples_verify_") as temporary:
            snapshots = {
                kind: run_payload(
                    payload,
                    base,
                    output_dir=Path(temporary) / kind,
                    model=model,
                    device=device,
                )
                for kind, payload in manifests.items()
            }
            for kind in ("input", "json"):
                assert_equivalent(snapshots["python"], snapshots[kind])
            if output_dir:
                import numpy as np

                target = Path(output_dir) / entry["folder"] / name
                target.mkdir(parents=True, exist_ok=True)
                for kind, snapshot in snapshots.items():
                    np.savez_compressed(target / f"{kind}.npz", **snapshot)
        result["numerical_equivalence"] = "passed"
        result["numeric_fields"] = len(snapshots["python"])
    return result


def main():
    """Write an honest audit report distinguishing validation from inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", help="folder[:case], repeatable")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Execute selected full workloads three times",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"))
    parser.add_argument(
        "--report",
        type=Path,
        default=EXAMPLES_ROOT.parent / "benchmark" / "example_verification.json",
    )
    args = parser.parse_args()
    entries = json.loads((EXAMPLES_ROOT / "catalog.json").read_text())
    selected = [
        entry
        for entry in entries
        if not args.case
        or any(
            selector in (entry["folder"], f'{entry["folder"]}:{entry["name"]}')
            for selector in args.case
        )
    ]
    if not selected:
        parser.error("No example matches the requested cases")
    results = []
    for entry in selected:
        try:
            result = verify_case(
                entry,
                compare=args.compare,
                output_dir=args.output_dir,
                model=args.model,
                device=args.device,
            )
            print(
                f'PASS {result["case"]}: parameters; numerical={result["numerical_equivalence"]}'
            )
        except Exception as exc:
            result = {
                "case": f'{entry["folder"]}:{entry["name"]}',
                "status": "failed",
                "error": str(exc),
            }
            print(f'FAIL {result["case"]}: {exc}')
        results.append(result)
    from canvas.io.template import discover_available_tasks

    available_tasks = set(discover_available_tasks())
    catalog_folders = {task: set() for task in available_tasks}
    for entry in entries:
        base = EXAMPLES_ROOT / entry["folder"]
        signature = configuration_signature(read_deck(base / "task.json"), base)
        # Count only the task named by a dedicated folder. Preparatory
        # relaxation stages do not constitute a dedicated relaxation example.
        primary = entry["folder"].split("_", 1)[0]
        if primary in catalog_folders and any(
            primary in job["parameters"]["task_type"]
            for job in signature["jobs"]
        ):
            catalog_folders[primary].add(entry["folder"])
    catalog_tasks = {task for task, folders in catalog_folders.items() if folders}
    missing_tasks = sorted(available_tasks - catalog_tasks)
    underrepresented_tasks = sorted(
        task for task, folders in catalog_folders.items() if len(folders) < 2
    )
    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "numerical" if args.compare else "configuration",
        "cases": results,
        "task_coverage": {
            "available": sorted(available_tasks),
            "represented": sorted(catalog_tasks),
            "missing": missing_tasks,
            "examples_per_task": {
                task: sorted(folders) for task, folders in sorted(catalog_folders.items())
            },
            "below_two_examples": underrepresented_tasks,
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    return (
        1
        if underrepresented_tasks or any(
            item.get("status") == "failed" for item in results
        )
        else 0
    )


if __name__ == "__main__":
    raise SystemExit(main())
