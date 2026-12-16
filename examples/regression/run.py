"""Run the CANVAS scientific regression suite and save paired measurements."""

import argparse
from contextlib import redirect_stdout
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AL = "Al_zhou.eam.alloy"
CU = "CuNi.eam.alloy"
ELASTIC = "Al_mm.eam.fs"


def digest(path):
    """Return a content identity for one input."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fracture(out, model, check, names, step, mobile):
    """Run the existing adaptive comparison and locate the first discrepancy."""
    sys.path.insert(0, str(HERE.parent / "fracture"))
    from compare_relaxed import cases, compare, lammps, paired_values

    ref = lammps(cmdargs=["-screen", "none", "-log", "none"])
    try:
        for case in cases():
            name = case[0]
            if name not in names:
                continue
            passed = compare(ref, model, out, case, step, mobile, 0, True)
            path = out / f"{name}_comparison.json"
            record = json.loads(path.read_text())
            result = json.loads((out / f"{name}_fracture.json").read_text())
            limits = record["limits"]
            for label, c in record["curves"].items():
                row = result["curves"][label]
                tag = name + "_" + label
                first = None
                failures = []
                for i, (s, static) in enumerate(zip(c["steps"], c["single_points"])):
                    values = {
                        k: (row[k][i], s[k])
                        for k in ("energy_ev", "traction_gpa", "gap_a")
                    }
                    values["plane_gap_a"] = (
                        row["plane_trace"][i]["gap_a"],
                        s["largest_gap_a"],
                    )
                    values["single_point_ev"] = (
                        row["energy_ev"][i],
                        static["energy_ev"],
                    )
                    mismatches = []
                    for key, (a, b) in values.items():
                        if abs(a - b) >= limits[key]:
                            failures.append((f"frame_{i+1}_{key}", a, b, limits[key]))
                            mismatches.append(key)
                    if static["force_error_ev_a"] >= limits["force_ev_a"]:
                        mismatches.append("force_error_ev_a")
                    if max(s["fmax_ev_a"], static["fmax_ev_a"]) > row["force_tol"]:
                        mismatches.append("force")
                    if mismatches and first is None:
                        first = dict(
                            frame=i + 1, shift=row["shift_a"][i], keys=mismatches
                        )
                failed = next(
                    (e for e in row["step_events"] if "Fmax" in e["reason"]), None
                )
                (out / f"{tag}_events.json").write_text(
                    json.dumps(
                        dict(
                            first_rejected_trial=failed,
                            first_mismatch=first,
                            termination=row["status"],
                            events=row["step_events"],
                        ),
                        indent=2,
                    )
                )
                converged = (
                    row["actual_separation_converged"]
                    and row["peak_interior"]
                    and c["lammps_fmax"] <= row["force_tol"]
                    and c["steps"]
                    and all(
                        x["fmax_ev_a"] <= row["force_tol"] for x in c["single_points"]
                    )
                )
                pairs = paired_values(row, c)
                pairs["final_gap_A"] = (
                    row["plane_trace"][-1]["gap_a"],
                    c["steps"][-1]["largest_gap_a"],
                )
                for key, (a, b) in pairs.items():
                    tolerance = limits.get(key, 1e-5)
                    if key == "path_fmax_ev_a":
                        tolerance = row["force_tol"]
                    if key == "final_gap_A":
                        tolerance = limits["plane_gap_a"]
                    check(tag, key, a, b, tolerance, path, converged=converged)
                for key, a, b, tol in failures:
                    check(tag, key, a, b, tol, path, converged=converged)
                if (first or not passed) and not failures and converged:
                    for key, error in c["errors"].items():
                        if error >= limits[key]:
                            check(
                                tag,
                                key + "_absolute_error",
                                error,
                                0.0,
                                limits[key],
                                path,
                                "zero error",
                            )
                    if not any(v >= limits[k] for k, v in c["errors"].items()):
                        raise RuntimeError("Unresolved path discrepancy")
    finally:
        ref.close()


def status(a, b, tolerance, converged=True):
    """Classify a measurement without treating unavailable results as successes."""
    if not converged:
        return "NOT_CONVERGED"
    if a is None or b is None:
        return "SKIPPED"
    if not all(map(math.isfinite, (a, b, tolerance))):
        return "ERROR"
    return "PASS" if (a == b or abs(a - b) < tolerance) else "OUT_OF_TOLERANCE"


def plan(extended):
    """Keep the fast suite as a strict subset of the extended suite."""
    yield "elastic", ELASTIC, {}
    for kind, sizes in [("vacancy", [2, 3, 4]), ("slab", [8, 12, 16])]:
        for size in sizes if extended else sizes[:1]:
            for relax in (False, True):
                mode = "relaxed" if relax else "static"
                yield f"{kind}_{size}_{mode}", AL, dict(
                    kind=kind, size=size, relax=relax
                )
    for name in ("Cu001", "Ni001", "CuNi"):
        for step, mobile in [(1.0, 1)] + (
            [(0.5, 1), (0.1, 1), (1.0, 5)] if extended else []
        ):
            yield f"{name}_{step}_{mobile}", CU, dict(
                names=[name], step=step, mobile=mobile
            )


def run(output, models=None, extended=False):
    """Run in a fresh directory. Preserve completed cases after a failure."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    tasks = list(plan(extended))
    environment = dict(
        python=sys.version,
        executable=sys.executable,
        platform=platform.platform(),
        command=sys.argv,
        started=datetime.now(timezone.utc).isoformat(),
        profile="extended" if extended else "quick",
        models={},
        revision=subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True
        ).stdout.strip()
        or "unknown",
    )
    try:
        import canvas
        import numpy
        import scipy
        import lammps

        environment.update(
            canvas=canvas.__file__,
            canvas_version=canvas.__version__,
            numpy=numpy.__version__,
            scipy=scipy.__version__,
            lammps=lammps.__version__,
        )
        if models is None:
            models = Path(lammps.__file__).parent / "share/lammps/potentials"
    except (ImportError, OSError) as exc:
        environment["unavailable"] = str(exc)
    if "canvas" in environment:
        src = Path(environment["canvas"]).parent
        environment["source_sha256"] = {
            str(f.relative_to(src)): digest(f) for f in src.rglob("*.py")
        }
    environment["inputs"] = {
        str(f.relative_to(ROOT)): digest(f)
        for f in [
            HERE.parent / "surface/reference.py",
            *HERE.glob("*.py"),
            HERE / "Al.vasp",
            HERE.parent / "defect/POSCAR",
            *(HERE.parent / "fracture").glob("*.py"),
            *(HERE.parent / "interface").glob("*.vasp"),
        ]
    }
    rows = []
    for name, file, options in tasks:
        start = time.monotonic()
        folder = output / name
        folder.mkdir()
        model = Path(models).resolve() / file if models else None
        request = dict(case=name, model=str(model), parameters=options)
        if model and model.is_file():
            environment["models"][file] = digest(model)
        (folder / "input.json").write_text(json.dumps(request, indent=2))
        first = len(rows)

        def check(case, key, a, b, tol, path, ref="LAMMPS", converged=True):
            rows.append(
                dict(
                    task=name,
                    case=case,
                    observable=key,
                    CANVAS=a,
                    reference=ref,
                    value=b,
                    error=abs(a - b) if a is not None and b is not None else None,
                    tolerance=tol,
                    status=status(a, b, tol, converged),
                    raw=str(path.relative_to(output)),
                )
            )

        log = folder / "run.log"
        try:
            if "unavailable" in environment:
                raise ImportError(environment["unavailable"])
            if not model or not model.is_file():
                raise FileNotFoundError(f"Supply --models DIR containing {file}")
            with log.open("w") as stream, redirect_stdout(stream):
                from aluminum import elastic, excess

                if file == CU:
                    fracture(folder, model, check, **options)
                elif file == ELASTIC:
                    elastic(folder, model, check)
                else:
                    excess(folder, model, check, **options)
            if len(rows) == first:
                raise RuntimeError("No measurements returned")
        except Exception as exc:
            with log.open("a") as stream:
                traceback.print_exc(file=stream)
            check(name, str(exc) or type(exc).__name__, None, None, None, log)
            if "converge" in str(exc) or "Fmax=" in str(exc):
                rows[-1]["status"] = "NOT_CONVERGED"
            elif not isinstance(exc, (ImportError, FileNotFoundError)):
                rows[-1]["status"] = "ERROR"
        elapsed = time.monotonic() - start
        states = {r["status"] for r in rows[first:]}
        print(name, sorted(states), f"{elapsed:.2f}s", flush=True)
        request.update(seconds=elapsed, status=sorted(states))
        (folder / "run.json").write_text(json.dumps(request, indent=2))
        with (output / "report.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        (output / "environment.json").write_text(json.dumps(environment, indent=2))
    lines = [
        "# CANVAS scientific regression",
        "",
        "| Task | Case | Quantity | CANVAS | Reference | Value | Error | Limit | Status | Raw |",
        "|---|---|---|---:|---|---:|---:|---:|---|---|",
    ]
    for row in rows:
        values = [
            (
                f"{v:.10g}"
                if isinstance(v, float)
                else str(v).replace("|", "/").replace("\n", " ")
            )
            for v in list(row.values())[:-1]
        ]
        values[0] = f"[{row['task']}]({row['task']}/run.json)"
        lines.append("| " + " | ".join(values) + f" | [file]({row['raw']}) |")
    lines.extend(["", "## Adaptive paths", ""])
    for event in sorted(output.glob("*/*_events.json")):
        data = json.loads(event.read_text())
        trial = data["first_rejected_trial"]
        shift = trial["shift_a"] if trial else "none"
        lines.append(
            f"- [{event.parent.name}]({event.relative_to(output)}) {data['termination']}. First force rejection (Å) {shift}. First discrepancy {data['first_mismatch']}."
        )
    (output / "README.md").write_text("\n".join(lines) + "\n")
    print(output / "README.md")
    return all(row["status"] == "PASS" for row in rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--extended", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT
        / "benchmark/regression"
        / datetime.now().strftime("%Y%m%d-%H%M%S-%f"),
    )
    args = parser.parse_args()
    sys.exit(0 if run(args.output, args.models, args.extended) else 1)
