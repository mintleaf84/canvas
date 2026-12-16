"""Validate small workflows and compare their supported invocation formats.

Configuration-only checks are the default. ``--compare`` executes Python and
JSON, plus the native task.in for serial examples, using isolated run folders.
Scientific snapshots exclude timings, paths and workflow bookkeeping.
"""

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import importlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

import numpy as np

from canvas.core.structure import Structure
from canvas.io.config import from_config, read_input
from canvas.io.json_config import task_specs
from canvas.io.plot_config import load_plot_config
from canvas.io.plot_runtime import plot_config_context
from canvas.workflow import WorkflowEngine
from canvas.workflow.adapters import prepare_parameters
from canvas.workflow.artifacts import load_artifact, save_artifact
from canvas.workflow.schema import read_json, reference

EXAMPLES_ROOT = Path(__file__).resolve().parent
RTOL = 1e-10
ATOL = 1e-11
IGNORED_FIELDS = {
    "params",
    "info",
    "stages",
    "wall_time",
    "elapsed_time",
    "state_file",
    "work_directory",
    "artifact_file",
    "artifact_sha256",
    "candidate_id",
    "node_id",
    "geometry_sha256",
    "input_structure_sha256",
    "reused",
    "outputs",
}
MD_FIELDS = (
    "ensemble",
    "time_points_fs",
    "potential_energies",
    "kinetic_energies",
    "temperatures",
    "pressures",
    "volumes",
    "conserved_quantities",
    "trajectory_coords",
    "trajectory_cells",
    "trajectory_velocities",
    "trajectory_times_fs",
    "elements",
    "pbc",
)
SOEC_FIELDS = (
    "method",
    "relaxed",
    "stiffness_matrix",
    "compliance_matrix",
    "eigenvalues",
    "is_stable",
    "bulk_modulus_vrh",
    "shear_modulus_vrh",
    "youngs_modulus",
    "poisson_ratio",
    "cell_volume",
    "num_atoms",
)


@contextmanager
def working_directory(path):
    """Keep native relative paths isolated; comparison runs are sequential."""
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def scientific_snapshot(outputs):
    """Collect geometry and numerical data without run-specific provenance."""
    arrays = {}

    def collect(prefix, value):
        if isinstance(value, Structure):
            collect(prefix + "/lattice", value.lattice)
            collect(prefix + "/coordinates", value.frac_coords)
            collect(prefix + "/elements", value.elements)
            collect(prefix + "/pbc", value.pbc)
            collect(prefix + "/selective_mask", value.selective_mask)
            if hasattr(value, "velocities"):
                collect(prefix + "/velocities", value.velocities)
        elif isinstance(value, dict):
            for key, item in value.items():
                if key not in IGNORED_FIELDS and not key.startswith("_"):
                    collect(prefix + "/" + key, item)
        elif isinstance(value, (list, tuple)):
            if not value:
                return
            if any(isinstance(item, (dict, Structure)) for item in value):
                for index, item in enumerate(value):
                    collect(f"{prefix}/{index}", item)
            else:
                array = np.asarray(value)
                if array.dtype.kind in "biufcSU":
                    arrays[prefix] = array.copy()
        elif isinstance(value, (np.ndarray, np.generic, bool, int, float, str)):
            array = np.asarray(value)
            if array.dtype.kind in "biufcSU":
                arrays[prefix] = array.copy()

    collect("result", outputs)
    if not arrays:
        raise AssertionError("No scientific data were exported")
    return arrays


def compare_snapshots(expected, actual):
    """Compare every exported field, including trajectories and elastic tensors."""
    if expected.keys() != actual.keys():
        difference = sorted(expected.keys() ^ actual.keys())
        raise AssertionError(f"Scientific result fields differ: {difference}")
    for key, left in expected.items():
        right = actual[key]
        if left.dtype.kind in "SUb" or right.dtype.kind in "SUb":
            np.testing.assert_array_equal(left, right, err_msg=key)
        else:
            np.testing.assert_allclose(
                left, right, rtol=RTOL, atol=ATOL, equal_nan=True, err_msg=key
            )


def validate_case(entry):
    """Check independent Python/JSON definitions and serial-deck parameters."""
    base = EXAMPLES_ROOT / entry["folder"]
    python = runpy.run_path(str(base / "run.py"))["CONFIG"]
    payload = read_json(base / "workflow.json")
    if python != payload:
        raise AssertionError("Python CONFIG differs from workflow.json")
    engine = WorkflowEngine(base / "workflow.json")
    plan = engine.check()
    task_file = base / "task.in"
    serial = "task.in" in entry["formats"]
    if task_file.is_file() != serial:
        raise AssertionError("task.in must exist only for a complete serial case")
    if serial:
        native = read_input(str(task_file))
        tasks = [node["task_type"] for node in engine.definition["nodes"]]
        if native["task_type"] != tasks:
            raise AssertionError("Native serial task order differs")
        for node in engine.definition["nodes"]:
            task = node["task_type"]
            module = importlib.import_module(f"canvas.{task}.schema")
            resolver = getattr(module, f"resolve_{task}_params")
            expected = resolver(prepare_parameters(node, base))
            actual = resolver(dict(native))
            for spec in task_specs(task):
                if not spec.is_path:
                    left = expected.get(spec.name, spec.default)
                    right = actual.get(spec.name, spec.default)
                    np.testing.assert_equal(left, right, err_msg=f"{task}.{spec.name}")
            for key, value in payload["defaults"]["potential"].items():
                if native[key] != value:
                    raise AssertionError(f"Potential parameter differs: {key}")
        if native["cpu_threads"] != 1:
            raise AssertionError("Serial comparison requires one numerical thread")
    return {"folder": entry["folder"], "formats": entry["formats"], "plan": plan}


def published_outputs(directory):
    """Read verified outputs only after a fully successful formal workflow."""
    state = read_json(directory / "workflow_state.json")
    if not state.get("success"):
        raise AssertionError(f"Workflow failed: {directory}")
    return load_artifact(state["artifact_file"], state["artifact_sha256"])


def verify_connections(directory):
    """Check exact structural inheritance and dependency timing in saved states."""
    checked = 0
    for state_file in directory.rglob("workflow_state.json"):
        state = read_json(state_file)
        if not state.get("success"):
            raise AssertionError(f"Nested workflow failed: {state_file}")
        for name, record in state["nodes"].items():
            if record["status"] != "succeeded":
                raise AssertionError(f"Unsuccessful node: {name}")
            work = Path(record["work_directory"])
            node = read_json(work / "resolved_node.json")
            for dependency in node["depends_on"]:
                if record["started_at"] < state["nodes"][dependency]["finished_at"]:
                    raise AssertionError("Consumer started before its dependency")
            inputs = load_artifact(work / "inputs.json")
            for port, binding in node["inputs"].items():
                ref = reference(binding)
                if ref is None or ref[0] == "inputs":
                    continue
                parent = state["nodes"][ref[0]]
                values = load_artifact(
                    parent["artifact_file"], parent["artifact_sha256"]
                )
                expected, actual = values[ref[1]], inputs[port]
                if isinstance(expected, Structure) or (
                    isinstance(expected, list)
                    and expected
                    and isinstance(expected[0], Structure)
                ):
                    # Calculation nodes may explicitly clear velocities.
                    left = scientific_snapshot({"structure": expected})
                    right = scientific_snapshot({"structure": actual})
                    for key in list(left):
                        if key.endswith("/velocities"):
                            left.pop(key)
                    for key in list(right):
                        if key.endswith("/velocities"):
                            right.pop(key)
                    compare_snapshots(left, right)
                    checked += 1
    return checked


def run_native(base, directory):
    """Run the native task list through the same from_config path as the CLI."""
    directory.mkdir(parents=True)
    with (directory / "run.log").open("w") as stream:
        with redirect_stdout(stream), redirect_stderr(stream):
            with working_directory(base):
                structure = from_config(str(base / "task.in"))
            params = structure.calculate.params
            for key in ("output_prefix", "output_structure", "output_logfile"):
                params[key] = str(directory / Path(params[key]).name)
            params["__config_directory__"] = str(base)
            with working_directory(directory), plot_config_context(
                load_plot_config(launch_dir=base)
            ):
                result = structure.calculate.run()
    if params["task_type"][-1] == "md":
        values = {"md_result": {key: getattr(result, key) for key in MD_FIELDS}}
        values["final_structure"] = result.final_structure
    else:
        values = {"soec_result": {key: getattr(result, key) for key in SOEC_FIELDS}}
        values["relaxed_structure"] = structure
    save_artifact(directory / "outputs.json", values)
    return values


def execute_case(entry, destination):
    """Actually execute available formats and compare immutable scientific data."""
    base = EXAMPLES_ROOT / entry["folder"]
    destination.mkdir(parents=True)
    environment = dict(os.environ)
    environment.update(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    with (destination / "python.log").open("w") as stream:
        subprocess.run(
            [
                sys.executable,
                str(base / "run.py"),
                "--output-dir",
                str(destination / "python"),
            ],
            cwd=destination,
            env=environment,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )
    engine = WorkflowEngine(
        base / "workflow.json", output_directory=destination / "json"
    )
    result = engine.run()
    if not result.success:
        raise AssertionError(f"JSON execution failed: {result.nodes}")
    python = published_outputs(destination / "python")
    compare_snapshots(scientific_snapshot(python), scientific_snapshot(result.outputs))
    snapshot = scientific_snapshot(result.outputs)
    np.savez_compressed(destination / "scientific_snapshot.npz", **snapshot)
    evidence = {
        "scientific_fields_compared": len(snapshot),
        "structure_connections_checked": verify_connections(destination / "json"),
        "python_json_equivalence": "passed",
    }
    if "task.in" in entry["formats"]:
        native = run_native(base, destination / "task_in")
        reference_outputs = {}
        for key, value in native.items():
            reference_outputs[key] = (
                {name: result.outputs[key][name] for name in value}
                if isinstance(value, dict)
                else result.outputs[key]
            )
        compare_snapshots(
            scientific_snapshot(reference_outputs), scientific_snapshot(native)
        )
        evidence["native_serial_equivalence"] = "passed"
    resumed = engine.run(resume=True)
    if not resumed.success or not all(r.get("reused") for r in resumed.nodes.values()):
        raise AssertionError("Unchanged successful nodes were not reused")
    compare_snapshots(snapshot, scientific_snapshot(resumed.outputs))
    evidence["resume_reuse"] = "passed"
    if "cold" in result.nodes and "hot" in result.nodes:
        cold, hot = result.nodes["cold"], result.nodes["hot"]
        overlap = max(cold["started_at"], hot["started_at"]) < min(
            cold["finished_at"], hot["finished_at"]
        )
        if not overlap:
            raise AssertionError("Independent branch worker lifetimes did not overlap")
        evidence["parallel_worker_lifetimes_overlap"] = True
    if entry["folder"] == "workflow_map_md_Ar":
        if result.outputs["statistics"] != {"succeeded": 2, "total": 2, "failed": 0}:
            raise AssertionError("Both nested candidate workflows must succeed")
        evidence["nested_candidates_succeeded"] = 2
    return evidence


def main():
    """Write an explicit configuration-only or actual-execution verification report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", help="Example folder; repeatable")
    parser.add_argument(
        "--compare", action="store_true", help="Execute all available formats"
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    catalog = read_json(EXAMPLES_ROOT / "workflow_catalog.json")
    if args.case and set(args.case) - {entry["folder"] for entry in catalog}:
        parser.error("Unknown workflow example folder")
    selected = [e for e in catalog if not args.case or e["folder"] in args.case]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    directory = (
        args.output_dir
        or EXAMPLES_ROOT.parent / "benchmark/workflow_example_checks" / stamp
    ).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    results = []
    for entry in selected:
        try:
            result = validate_case(entry)
            result["configuration"] = "passed"
            result["numerical_equivalence"] = "not_run"
            if args.compare:
                result.update(execute_case(entry, directory / entry["folder"]))
                result["numerical_equivalence"] = "passed"
            result["status"] = "passed"
        except Exception as exc:
            result = {"folder": entry["folder"], "status": "failed", "error": str(exc)}
        results.append(result)
        print(
            f'{result["status"].upper()} {entry["folder"]}: {result.get("error", "")}',
            flush=True,
        )
        report = {
            "checked_at_utc": datetime.now(timezone.utc).isoformat(),
            "mode": "actual_execution" if args.compare else "configuration_only",
            "rtol": RTOL,
            "atol": ATOL,
            "cases": results,
        }
        (directory / "verification.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
    print(f"Report: {directory / 'verification.json'}", flush=True)
    return int(any(result["status"] == "failed" for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
