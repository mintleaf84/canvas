"""Shared, deterministic execution of CANVAS example configurations.

Native single-task decks can also be launched with ``canvas task.in`` or
``canvas task.json``. Multi-job examples use this adapter to preserve explicit
structure dependencies; individual task parameters use native schemas.
"""

from __future__ import annotations

import argparse
import ast
from contextlib import chdir
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import random
import sys
import tempfile

import numpy as np

EXAMPLES_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = EXAMPLES_ROOT.parent


def load_checkout():
    """Import the actual src-to-canvas checkout, independently of installation."""
    source = PROJECT_ROOT / "src"
    loaded = sys.modules.get("canvas")
    if loaded is not None:
        if Path(loaded.__file__).resolve() != (source / "__init__.py").resolve():
            raise RuntimeError("Another CANVAS installation is already imported.")
        return
    spec = importlib.util.spec_from_file_location(
        "canvas", source / "__init__.py", submodule_search_locations=[str(source)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["canvas"] = module
    spec.loader.exec_module(module)


load_checkout()

from canvas.core.structure import Structure
from canvas.io.json_config import parse_json_config
from canvas.io.plot_config import _uncomment, load_plot_config
from canvas.io.plot_runtime import plot_config_context
from canvas.potentials.lennard_jones import LennardJonesPotential
from canvas.potentials.mace import MACEPotential

WORKFLOW_VERSION = "1.0"


def _literal(text):
    """Parse the emitted INI subset safely, retaining native JSON value types."""
    stripped = _uncomment(text).strip()
    values = {
        "true": True,
        "false": False,
        "none": None,
        "null": None,
        ".true.": True,
        ".false.": False,
    }
    if stripped.lower() in values:
        return values[stripped.lower()]
    try:
        return ast.literal_eval(stripped)
    except (ValueError, SyntaxError):
        return stripped


def read_deck(path):
    """Read a native grouped deck or an explicitly marked multi-job deck."""
    path = Path(path)
    if path.suffix.lower() == ".json":

        def unique_pairs(pairs):
            mapping = {}
            for key, value in pairs:
                if key in mapping:
                    raise ValueError(f"Duplicate JSON key: {key}")
                mapping[key] = value
            return mapping

        return json.loads(path.read_text(), object_pairs_hook=unique_pairs)
    payload = {}
    section = None
    jobs = {}
    workflow = False
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            parts = line[1:-1].strip().lower().split(".")
            if parts[0] == "workflow":
                workflow = True
                section = payload
            elif parts[0] == "job" and len(parts) in (3, 4):
                workflow = True
                job = jobs.setdefault(parts[1], {"id": parts[1], "config": {}})
                if parts[2] == "meta":
                    section = job
                else:
                    section = job["config"].setdefault(parts[2], {})
            elif len(parts) == 1:
                section = payload.setdefault(parts[0], {})
            else:
                raise ValueError(f"{path}:{number}: invalid section")
            continue
        if section is None or "=" not in line:
            raise ValueError(f"{path}:{number}: expected section or key=value")
        key, value = line.split("=", 1)
        key = key.strip()
        if key in section:
            raise ValueError(f"{path}:{number}: duplicate parameter {key}")
        section[key] = _literal(value)
    if workflow:
        payload["jobs"] = list(jobs.values())
    else:
        from canvas.io.config import read_input

        native = read_input(str(path))
        for values in payload.values():
            if isinstance(values, dict):
                for key in values:
                    if key in native:
                        values[key] = native[key]
    return payload


def jobs_from(payload):
    """Normalize a native manifest to a one-job workflow without changing it."""
    if "jobs" not in payload:
        return [{"id": "calculation", "config": deepcopy(payload)}]
    if payload.get("example_version") != WORKFLOW_VERSION:
        raise ValueError("Unsupported example workflow version")
    if set(payload) - {"example_version", "jobs"}:
        raise ValueError("Unknown example workflow fields")
    jobs = deepcopy(payload["jobs"])
    ids = set()
    allowed = {"id", "config", "structure_from", "final_from"}
    for job in jobs:
        unknown = set(job) - allowed
        if unknown or not isinstance(job.get("config"), dict):
            raise ValueError(f"Invalid workflow job: {unknown}")
        name = job["id"]
        if name in ids:
            raise ValueError(f"Duplicate job id: {name}")
        for key in ("structure_from", "final_from"):
            if key in job and job[key] not in ids:
                raise ValueError(f"{name}: dependency {job[key]} must precede it")
        ids.add(name)
    return jobs


def parse_job(job, base_dir, *, validate=True):
    """Resolve native task types, defaults, paths, aliases, and validators."""
    return parse_json_config(
        deepcopy(job["config"]), base_dir=base_dir, validate=validate
    )


def validate_payload(payload, base_dir):
    """Check configuration and actual prerequisites without loading models."""
    from experiments import read_reference

    read_reference(Path(base_dir) / "reference.json")
    resolved = []
    for job in jobs_from(payload):
        params = parse_job(job, base_dir)
        tasks = params["task_type"]
        if tasks == ["train"]:
            dataset = Path(params["train_file"])
            if not dataset.is_file():
                raise FileNotFoundError(f"Missing training input dataset: {dataset}")
        else:
            path = Path(params["input_structure"])
            if not path.is_file():
                raise FileNotFoundError(f'{job["id"]}: missing structure: {path}')
            structure = Structure.from_file(path)
            dimension = int(params.get("pbc_dimension", structure.pbc_dimension))
            if dimension not in (0, 1, 2, 3):
                raise ValueError("Invalid boundary dimension")
            if "neb" in tasks and "final_from" not in job:
                final = params.get("final_structure")
                if not final or not Path(final).is_file():
                    raise FileNotFoundError(f"Missing NEB endpoint: {final}")
                target = Structure.from_file(final)
                if target.elements != structure.elements:
                    raise ValueError("NEB endpoints must have identical atom order")
        if tasks != ["train"] and params.get("potential_type") == "mace":
            model = params.get("potential_file")
            if not model or not Path(model).is_file():
                raise FileNotFoundError(f"Missing explicitly selected model: {model}")
        resolved.append(params)
    return resolved


def _potential(params, job):
    """Construct precisely the selected potential; never select a fallback."""
    if params.get("potential_type") == "lj":
        return LennardJonesPotential(
            epsilon=params.get("lj_epsilon", 0.01032),
            sigma=params.get("lj_sigma", 3.405),
            cutoff=params.get("lj_cutoff", 5.5),
        )
    return MACEPotential(
        model_path=params["potential_file"],
        device=params.get("compute_device", "cpu"),
        dtype=params.get("tensor_dtype", "float64"),
        dataset_type=params.get("dataset_type"),
    )


def _structure(result):
    """Extract a returned geometry through the native result contracts."""
    if isinstance(result, Structure):
        return result.copy()
    for key in ("structure", "final_structure", "lowest_structure"):
        value = getattr(result, key, None)
        if isinstance(value, Structure):
            return value.copy()
    raise TypeError("The dependency did not return a structure")


def _isolated_paths(params, directory, name):
    """Relocate only output/checkpoint paths for isolated comparison runs."""
    from canvas.io.json_config import task_specs

    updated = dict(params)
    for key in ("output_logfile", "output_structure"):
        if updated.get(key):
            updated[key] = str(directory / name / Path(updated[key]).name)
    for task in params["task_type"]:
        if task == "single_point":
            continue
        for spec in task_specs(task):
            if spec.is_path and (
                spec.name.startswith("output") or spec.name.startswith("checkpoint")
            ):
                value = updated.get(spec.name)
                if value:
                    updated[spec.name] = str(directory / name / Path(value).name)
    if params["task_type"] == ["train"]:
        updated["output_prefix"] = params["output_prefix"]
        updated["output_dir"] = str(directory / name)
    else:
        updated["output_prefix"] = str(directory / name / name)
    (directory / name).mkdir(parents=True, exist_ok=True)
    return updated


def run_payload(
    payload, base_dir, *, output_dir=None, model=None, device=None, return_results=False
):
    """Run identical native jobs for all three input representations."""
    from canvas.controller import CalculateController
    from experiments import compare_experiment

    base = Path(base_dir).resolve()
    results = {}
    potentials = {}
    payload = runtime_payload(payload, model=model, device=device)
    validate_payload(payload, base)
    random.seed(42)
    np.random.seed(42)
    with chdir(base):
        for job in jobs_from(payload):
            params = parse_job(job, base)
            destination = (
                Path(output_dir).resolve()
                if output_dir
                else (
                    Path(params["output_dir"])
                    if params["task_type"] == ["train"]
                    else Path(params["output_prefix"]).parent
                )
            )
            params = _isolated_paths(params, destination, job["id"])
            work_directory = destination / job["id"]
            if params["task_type"] == ["train"]:
                from canvas.train.engine import TrainEngine

                from canvas.core.execution import execution_context

                with plot_config_context(load_plot_config(params, launch_dir=base)):
                    with execution_context(params), chdir(work_directory):
                        results[job["id"]] = TrainEngine(params=params).run()
                continue
            structure = (
                _structure(results[job["structure_from"]])
                if "structure_from" in job
                else Structure.from_file(params["input_structure"])
            )
            structure.pbc_dimension = int(params.get("pbc_dimension", 3))
            if "final_from" in job:
                params["final_structure"] = _structure(results[job["final_from"]])
            potential_key = (
                params.get("potential_type"),
                params.get("potential_file"),
                params.get("tensor_dtype"),
                params.get("compute_device"),
                params.get("dataset_type"),
            )
            if potential_key not in potentials:
                potentials[potential_key] = _potential(params, job)
            with plot_config_context(load_plot_config(params, launch_dir=base)):
                with chdir(work_directory):
                    results[job["id"]] = CalculateController(
                        structure, potentials[potential_key], params
                    ).run()
        with plot_config_context(load_plot_config(launch_dir=base)):
            results["experiment"] = compare_experiment(
                results,
                base / "reference.json",
                destination / "experiment",
            )
    return results if return_results else numeric_snapshot(results)


def numeric_snapshot(results):
    """Collect reproducible numerical outputs, excluding timings and paths."""
    arrays = {}
    skipped = ("elapsed", "throughput", "wall", "params", "diagnostic",
               "deduplication_seconds", "total_time")

    def collect(prefix, value, depth=0):
        if depth > 3:
            return
        if isinstance(value, Structure):
            arrays[f"{prefix}/lattice"] = value.lattice.copy()
            arrays[f"{prefix}/fractional_coordinates"] = value.frac_coords.copy()
            arrays[f"{prefix}/elements"] = np.asarray(value.elements)
            return
        if isinstance(value, np.ndarray) and value.dtype.kind in "biufcSU":
            arrays[prefix] = value.copy()
        elif isinstance(value, (float, int, np.number, bool)):
            arrays[prefix] = np.asarray(value)
        elif isinstance(value, (list, tuple)):
            try:
                array = np.asarray(value)
            except ValueError:
                return
            if array.dtype.kind in "biufcSU":
                arrays[prefix] = array.copy()
        elif isinstance(value, dict):
            for key, item in value.items():
                if not any(word in str(key).lower() for word in skipped):
                    collect(f"{prefix}/{key}", item, depth + 1)
        elif hasattr(value, "__dict__"):
            for key, item in vars(value).items():
                if not key.startswith("_") and not any(
                    word in key.lower() for word in skipped
                ):
                    collect(f"{prefix}/{key}", item, depth + 1)

    for name, result in results.items():
        collect(name, result)
    if not arrays:
        raise ValueError("No numerical result was produced for comparison")
    return arrays


def assert_equivalent(reference, other, *, rtol=1e-9, atol=1e-11):
    """Compare structures, spectra, energies, tensors, and trajectories by key."""
    if reference.keys() != other.keys():
        raise AssertionError("Result fields differ between invocation formats")
    for key in reference:
        left, right = reference[key], other[key]
        if left.dtype.kind in "SU" or right.dtype.kind in "SU":
            np.testing.assert_array_equal(left, right, err_msg=key)
        else:
            np.testing.assert_allclose(
                left, right, rtol=rtol, atol=atol, equal_nan=True, err_msg=key
            )


def normal_form(value):
    """Convert resolved scientific parameter values to comparable plain data."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: normal_form(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [normal_form(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def configuration_signature(payload, base_dir):
    """Include both native parameters and scientific workflow dependencies."""
    jobs = []
    for job in jobs_from(payload):
        definition = {key: value for key, value in job.items() if key != "config"}
        definition["parameters"] = normal_form(dict(parse_job(job, base_dir)))
        jobs.append(definition)
    return {"jobs": jobs}


def runtime_payload(payload, *, model=None, device=None, head=None):
    """Apply explicit runtime overrides without altering source templates."""
    updated = deepcopy(payload)
    jobs = updated.get("jobs", [{"config": updated}])
    for job in jobs:
        potential = job["config"].setdefault("potential", {})
        if model:
            tasks = job["config"].get("system", {}).get("task_type")
            key = (
                "potential_path" if tasks in ("train", ["train"]) else "potential_file"
            )
            alternate = (
                "potential_file" if key == "potential_path" else "potential_path"
            )
            potential.pop(alternate, None)
            potential[key] = str(Path(model).expanduser().resolve())
        if device:
            potential["compute_device"] = device
        if head is not None and potential.get("potential_type") == "mace":
            for key in ("dataset_type", "dataset", "target_dataset", "model_head",
                        "head", "model_task"):
                potential.pop(key, None)
            if head.lower() not in ("none", "null"):
                potential["dataset_type"] = head
    return updated


def main(config, script, *, stem="input"):
    """Execute Python, task.in, or JSON, or compare all three in isolation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--format", choices=("python", "input", "json"), default="python"
    )
    parser.add_argument("--config", type=Path, help="Explicit task.in or JSON file")
    parser.add_argument("--job", help="Run one independent job in a multi-job example")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate prerequisites without calculation",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run and compare all three representations",
    )
    parser.add_argument(
        "--model", type=Path, help="Explicit model override applied to every job"
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"))
    parser.add_argument(
        "--head", help="Explicit MACE head override, or 'none' for auto-selection"
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.config and args.compare:
        parser.error(
            "--config selects one deck; --compare uses the three companion templates"
        )
    if args.model:
        args.model = args.model.expanduser().resolve()
    if args.output_dir:
        args.output_dir = args.output_dir.expanduser().resolve()
    base = Path(script).resolve().parent
    ini = base / ("task.in" if stem == "input" else f"task_{stem}.in")
    json_file = base / ("task.json" if stem == "input" else f"{stem}.json")
    representations = {
        "python": deepcopy(config),
        "input": read_deck(ini),
        "json": read_deck(json_file),
    }
    for name, payload in representations.items():
        # Comparison of parsed parameters runs even without model inference.
        current = configuration_signature(payload, base)
        expected = configuration_signature(config, base)
        if current != expected:
            raise ValueError(f"{name} parameters or dependencies differ from Python")
    selected = (
        read_deck(args.config.resolve())
        if args.config
        else representations[args.format]
    )
    if args.job:
        for name, payload in representations.items():
            jobs = [job for job in jobs_from(payload) if job["id"] == args.job]
            if len(jobs) != 1 or any(
                key in jobs[0] for key in ("structure_from", "final_from")
            ):
                parser.error(f"{args.job!r} must be an independent job in {name}")
            representations[name] = {"example_version": WORKFLOW_VERSION, "jobs": jobs}
        if args.config:
            parser.error("--job applies to the bundled inputs, not --config")
        selected = representations[args.format]
    selected = runtime_payload(
        selected, model=args.model, device=args.device, head=args.head
    )
    if args.check:
        validate_payload(
            selected, args.config.resolve().parent if args.config else base
        )
        print(f"Validated Python / task.in / JSON equivalence: {Path(script).name}")
        return 0
    if args.compare:
        snapshots = {}
        with tempfile.TemporaryDirectory(prefix="canvas_example_compare_") as temporary:
            for name, payload in representations.items():
                snapshots[name] = run_payload(
                    runtime_payload(payload, head=args.head),
                    base,
                    output_dir=Path(temporary) / name,
                    model=args.model,
                    device=args.device,
                )
            for name in ("input", "json"):
                assert_equivalent(snapshots["python"], snapshots[name])
            if args.output_dir:
                args.output_dir.mkdir(parents=True, exist_ok=True)
                for name, snapshot in snapshots.items():
                    np.savez_compressed(args.output_dir / f"{name}.npz", **snapshot)
        print("PASSED: Python / task.in / JSON numerical equivalence")
    else:
        base_dir = args.config.resolve().parent if args.config else base
        mode = args.format
        if args.config:
            mode = "json" if args.config.suffix.lower() == ".json" else "input"
        destination = args.output_dir or (
            PROJECT_ROOT / "benchmark" / "example_outputs" / base.name / mode
        )
        destination.mkdir(parents=True, exist_ok=True)
        snapshot = run_payload(
            selected,
            base_dir,
            output_dir=destination,
            model=args.model,
            device=args.device,
        )
        np.savez_compressed(destination / "results.npz", **snapshot)
    return 0
