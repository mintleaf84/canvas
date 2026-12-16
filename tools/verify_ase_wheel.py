"""Compare CANVAS wheel behavior with ASE in separate Python processes."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import traceback
from collections import Counter
from contextlib import chdir
from pathlib import Path
from time import perf_counter

from ase_capability_inventory import APPLICABILITY_FILES, build_matrix
from verify_structure_wheel import DEPENDENCIES, seed_dependencies

ASE_VERSION = "3.29.0"
TRAJECTORY_DEPENDENCIES = {
    "MDAnalysis": ("MDAnalysis",),
    "GridDataFormats": ("gridData",),
    "mda-xdrlib": ("mda_xdrlib",),
    "mmtf-python": ("mmtf",),
    "mrcfile": ("mrcfile",),
    "msgpack": ("msgpack",),
    "joblib": ("joblib",),
    "cloudpickle": ("cloudpickle",),
    "tqdm": ("tqdm",),
    "filelock": ("filelock",),
}
MACE_DEPENDENCIES = {
    "torch": ("torch", "torchgen", "functorch"),
    "e3nn": ("e3nn",),
    "mace-torch": ("mace",),
    "h5py": ("h5py",),
    "lightning-utilities": ("lightning_utilities",),
    "lmdb": ("lmdb",),
    "matscipy": ("matscipy",),
    "opt_einsum": ("opt_einsum",),
    "opt-einsum-fx": ("opt_einsum_fx",),
    "orjson": ("orjson",),
    "pandas": ("pandas",),
    "prettytable": ("prettytable",),
    "torch-ema": ("torch_ema",),
    "torchmetrics": ("torchmetrics",),
    "tqdm": ("tqdm",),
    "wcwidth": ("wcwidth",),
}
PHASES = {
    "zero": (
        "ase_geometry_cases", "ase_zero_analysis_cases", "ase_representative_cases",
        "ase_md_utility_cases", "ase_additional_analysis_cases",
        "ase_schema_plot_cases", "ase_schema_workflow_cases",
        "ase_schema_lattice_cases", "ase_structure_behavior_cases",
        "ase_schema_md_followup_cases", "ase_api_followup_cases", "ase_api_crystor_more_cases",
        "ase_train_or_elastic_followup_cases",
        "ase_closure_cases",
        "ase_closure_md_cases", "ase_closure_lattice_cases",
        "ase_closure_mechanics_cases",
        "ase_remaining23_spectrum_cases", "ase_remaining23_modal_cases",
        "ase_remaining23_scatter_cases", "ase_unfolding_helper_cases",
    ),
    "force": (
        "ase_potential_cases", "ase_physics_cases", "ase_workflow_cases",
        "ase_sscha_physics_cases", "ase_pressure_cases", "ase_mace_cases",
        "ase_schema_physics_cases", "ase_schema_md_cases",
        "ase_schema_lattice_force_cases", "ase_schema_mc_followup_cases",
        "ase_schema_elastic_cases", "ase_schema_lattice_followup_cases",
        "ase_schema_reciprocal_cases", "ase_schema_md_controls_cases",
        "ase_mc_genetic_behavior_cases", "ase_crystor_behavior_more_cases",
        "ase_lattice_behavior_more_cases",
        "ase_schema_spectral_more_cases",
        "ase_schema_relax_neb_cases",
        "ase_crystor_lj_more_cases",
        "ase_closure_force_cases",
        "ase_closure_qha_tolerance",
        "ase_closure_lattice_cases", "ase_closure_mechanics_cases",
        "ase_remaining23_flow_cases", "ase_remaining23_scatter_cases",
        "ase_unfolding_helper_cases",
    ),
}
KEYS = ("case_id", "canvas_entry", "ase_entry", "reference_kind",
        "observable", "unit", "atol", "rtol")
THREADS = {
    name: "1" for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                           "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
}


def save_json(path, data):
    """Write an auditable UTF-8 JSON artifact."""
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def save_csv(path, rows):
    """Write heterogeneous records without losing optional columns."""
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def jsonable(value):
    """Convert NumPy output without concealing non-finite results."""
    import numpy as np

    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite": repr(value)}
    return value


def inventory(provider, directory):
    """Probe installed interfaces before doing any force calculations."""
    from threadpoolctl import threadpool_info
    import numpy

    metadata = {
        "python": sys.version, "executable": sys.executable,
        "platform": platform.platform(), "threadpools": threadpool_info(),
        "thread_environment": {name: os.environ.get(name) for name in THREADS},
        "numpy": numpy.__version__,
        "packages": {d.metadata["Name"]: d.version
                     for d in importlib.metadata.distributions()
                     if d.metadata["Name"]},
    }
    if provider == "ase":
        import ase
        from ase.io.formats import ioformats

        if ase.__version__ != ASE_VERSION:
            raise RuntimeError(f"Expected ASE {ASE_VERSION}, got {ase.__version__}")
        if "canvas" in sys.modules:
            raise RuntimeError("CANVAS was imported by the ASE inventory")
        metadata["provider_path"] = str(Path(ase.__file__).resolve())
        save_json(directory / "ase_inventory.json", {
            "environment": metadata,
            "atoms_methods": public_members(ase.Atoms),
            "formats": {name: {"read": f.can_read, "write": f.can_write,
                               "multi": not f.single}
                        for name, f in sorted(ioformats.items())},
        })
        return

    import canvas
    from canvas.geometry.io.structure_reader import StructureReader
    from canvas.geometry.io.structure_writer import StructureWriter
    from canvas.geometry.io.interchange import (
        MULTIFRAME_FORMATS, WRITE_MULTIFRAME_FORMATS,
    )
    from canvas.geometry.io.optional_trajectories import DEPENDENCIES as optional
    from canvas.io.template import discover_available_tasks

    metadata["provider_path"] = str(Path(canvas.__file__).resolve())
    if not Path(canvas.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError("CANVAS was not imported from the wheel environment")
    if sys.prefix == sys.base_prefix or importlib.util.find_spec("backend") is not None:
        raise RuntimeError("CANVAS wheel environment is not isolated")
    root = Path(canvas.__file__).parent
    symbols = {}
    for path in sorted(root.rglob("*.py")):
        parts = path.relative_to(root).parts
        if any(part.startswith("_") and part != "__main__.py" for part in parts):
            continue
        spec = ast.parse(path.read_text(encoding="utf-8"))
        symbols["canvas." + ".".join((*parts[:-1], path.stem))] = [
            node.name for node in spec.body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef))
            and not node.name.startswith("_")
        ]
    schemas = {}
    for name in discover_available_tasks():
        try:
            schema = importlib.import_module(f"canvas.{name}.schema")
        except ModuleNotFoundError as error:
            schemas[name] = {"discovery_error": str(error)}
            continue
        options = {}
        for attr, value in vars(schema).items():
            if attr.startswith("_") or not isinstance(value, (list, tuple)):
                continue
            for field in value:
                if type(field).__name__ == "ParamSpec":
                    key = getattr(field, "key", getattr(field, "name", repr(field)))
                    options[key] = jsonable(getattr(field, "choices", None))
        schemas[name] = options
    formats = {
        "read.multiple": list(MULTIFRAME_FORMATS),
        "write.multiple": list(WRITE_MULTIFRAME_FORMATS),
        "read.optional_dependencies": {
            name: {"dependency": dep, "installed": importlib.util.find_spec(dep) is not None}
            for name, dep in optional.items()
        },
    }
    for direction, cls in (("read", StructureReader), ("write", StructureWriter)):
        for name, method in inspect.getmembers(cls, callable):
            if "format" in name and not name.startswith("_"):
                try:
                    inspect.signature(method).bind()
                    formats[f"{direction}.{name}"] = jsonable(method())
                except TypeError:
                    continue
    save_json(directory / "canvas_inventory.json", {
        "environment": metadata,
        "exports": sorted(canvas.__all__),
        "export_owners": {
            name: getattr(getattr(canvas, name, None), "__module__", None)
            for name in canvas.__all__
        },
        "structure_members": public_members(canvas.Structure),
        "controller_members": public_members(canvas.CalculateController),
        "task_schemas": schemas,
        "workflow_and_other_entry_points": sorted(
            path.parent.name for path in root.glob("*/__main__.py")
        ),
        "symbols": symbols, "format_probes": formats,
    })


def public_members(cls):
    """Capture public members and callable signatures without invoking them."""
    result = {}
    for name in dir(cls):
        if name.startswith("_"):
            continue
        member = getattr(cls, name)
        try:
            result[name] = str(inspect.signature(member))
        except (TypeError, ValueError):
            result[name] = type(member).__name__
    return result


def registered(phase):
    """Load registered case metadata without importing a solver."""
    cases = {}
    for name in PHASES[phase]:
        module = importlib.import_module(name)
        options = getattr(module, "CASE_OPTIONS", {})
        bindings = getattr(module, "CASE_ROWS", {})
        phases = getattr(module, "CASE_PHASES", None)
        for *columns, function in module.CASES:
            case = dict(zip(KEYS, columns, strict=True))
            if phases is not None and phases.get(case["case_id"], "zero") != phase:
                continue
            if case["case_id"] in cases:
                raise ValueError(f"Duplicate case {case['case_id']}")
            case["schema_options"] = options.get(case["case_id"], ())
            case["inventory_rows"] = tuple(bindings.get(case["case_id"], ()))
            cases[case["case_id"]] = (case, function)
    return cases


def bind_inventory_rows(ledger):
    """Link audited existing cases to explicitly identified inventory rows."""
    cases = {case["case_id"]: case for case in ledger}
    for name in dict.fromkeys(name for modules in PHASES.values() for name in modules):
        module = importlib.import_module(name)
        for case_id, rows in getattr(module, "EXISTING_CASE_ROWS", {}).items():
            case = cases[case_id]
            case["inventory_rows"] = tuple(dict.fromkeys(
                [*case["inventory_rows"], *map(tuple, rows)]
            ))


def run_cases(provider, phase, directory, selected):
    """Execute one provider and persist every outcome, including exceptions."""
    files = directory / provider / phase
    files.mkdir(parents=True, exist_ok=True)
    results = {}
    for case_id, (case, function) in registered(phase).items():
        if selected and case_id not in selected:
            continue
        work = files / case_id
        work.mkdir()
        start = perf_counter()
        try:
            with chdir(work):
                value = jsonable(function(provider, work))
            payload = {"value": value}
        except Exception as error:
            payload = {
                "error": type(error).__name__,
                "traceback": traceback.format_exc(),
            }
        input_path = work / "input.json"
        if input_path.is_file():
            payload["input_sha256"] = hashlib.sha256(input_path.read_bytes()).hexdigest()
        if (work / "metrics.json").is_file():
            payload["metrics"] = json.loads((work / "metrics.json").read_text())
        payload["seconds"] = perf_counter() - start
        save_json(work / "result.json", {**case, **payload})
        results[case_id] = payload
    if provider == "ase" and "canvas" in sys.modules:
        raise RuntimeError("ASE case code imported CANVAS")
    if provider == "canvas" and "backend" in sys.modules:
        raise RuntimeError("The wheel cases imported external PyStrukit")
    save_json(directory / f"{provider}_{phase}.json", results)


def numeric_diff(reference, actual, atol, rtol):
    """Compare shapes and numeric/semantic leaves with per-case tolerances."""
    summary = {"absolute_max": 0.0, "relative_max": 0.0,
               "worst_path": "", "mismatches": 0, "first_mismatch": ""}

    def mismatch(path):
        summary["mismatches"] += 1
        if not summary["first_mismatch"]:
            summary["first_mismatch"] = path

    def visit(a, b, path):
        if isinstance(a, dict) and isinstance(b, dict):
            if "nonfinite" in a or "nonfinite" in b:
                mismatch(path)
            if set(a) != set(b):
                mismatch(path)
            for k in sorted(a.keys() & b.keys()):
                visit(a[k], b[k], f"{path}.{k}")
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                mismatch(path)
            for i, (old, new) in enumerate(zip(a, b)):
                visit(old, new, f"{path}[{i}]")
        elif type(a) in (int, float) and type(b) in (int, float):
            delta = abs(a - b)
            if delta > summary["absolute_max"]:
                summary["absolute_max"], summary["worst_path"] = delta, path
            if abs(a) > atol:
                summary["relative_max"] = max(summary["relative_max"], delta / abs(a))
            if delta > atol + rtol * abs(a):
                mismatch(path)
        elif type(a) is not type(b) or a != b:
            mismatch(path)
    visit(reference, actual, "$")
    return summary


def compare(phase, directory):
    """Keep both original values and numerical diagnostics for failed cases."""
    refs, vals = [
        json.loads((directory / f"{provider}_{phase}.json").read_text())
        for provider in ("ase", "canvas")
    ]
    rows = []
    for case_id, (case, _) in registered(phase).items():
        if case_id not in refs or case_id not in vals:
            continue
        ref, val = refs[case_id], vals[case_id]
        evidence = f"{{ase,canvas}}/{phase}/{case_id}/result.json"
        row = {**case, "evidence": evidence, "ase_seconds": ref["seconds"],
               "canvas_seconds": val["seconds"]}
        for provider, payload in (("ase", ref), ("canvas", val)):
            row[f"{provider}_force_evaluations"] = payload.get(
                "metrics", {}
            ).get("force_evaluations", 0 if phase == "zero" else "")
        errors = {ref.get("error"), val.get("error")} - {None}
        if errors:
            missing_dependency = bool(errors & {"ModuleNotFoundError", "ImportError"})
            if case_id.startswith("mace-") and "FileNotFoundError" in errors:
                missing_dependency = True
            row.update(
                status="blocked" if missing_dependency else "error",
                ase_error=ref.get("error", ""), canvas_error=val.get("error", ""),
            )
        elif (ref.get("input_sha256") is not None
              and ref.get("input_sha256") != val.get("input_sha256")):
            row.update(status="error", cause="inputs differ across providers")
        else:
            row.update(numeric_diff(ref["value"], val["value"], case["atol"], case["rtol"]))
            row["status"] = "fail" if row["mismatches"] else "pass"
        rows.append(row)
    indexed = {row["case_id"]: row for row in rows}
    raw_mtk = indexed.get("md_npt_isotropic_mtk")
    matched_mtk = indexed.get("md_npt_isotropic_mtk_mass_matched")
    if (raw_mtk and raw_mtk["status"] == "fail"
            and matched_mtk and matched_mtk["status"] == "pass"):
        raw_mtk.update(
            status="definition_difference",
            cause="Scalar barostat thermostat mass: ASE 9 kBT pdamp², CANVAS kBT taut²",
        )
    for row in rows:
        print(f"{row['status'].upper():5} {row['case_id']}", flush=True)
    return rows


def worker(python, args, env, log):
    """Use separate providers and retain stdout/stderr."""
    with log.open("w") as stream:
        subprocess.run([python, str(Path(__file__).resolve()), "--worker", *args],
                       env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


def main():
    """Install the supplied wheel and run the requested validation phase."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mode", choices=("inventory", "zero", "quick", "full",
                                           "experiment"), default="full")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument(
        "--trajectory-site", type=Path,
        help="optional site-packages directory with installed MDAnalysis dependencies",
    )
    default_model = Path(__file__).resolve().parents[1] / "models" / "mace_model.model"
    parser.add_argument("--mace-model", type=Path, default=default_model,
                        help="local model for the small CPU MACE shared-backend case")
    args = parser.parse_args()
    wheel = args.wheel.resolve()
    if not wheel.is_file() or wheel.suffix != ".whl":
        parser.error("supply an existing CANVAS wheel")
    directory = args.output or Path(tempfile.mkdtemp(prefix="canvas-ase-"))
    directory = directory.resolve()
    if args.output:
        directory.mkdir(parents=True)
    print(f"Results: {directory}", flush=True)
    model = args.mace_model.expanduser().resolve()
    ref_env = dict(os.environ, **THREADS, MPLBACKEND="Agg")
    ref_env["CANVAS_ASE_MACE_MODEL"] = str(model)
    clean_env = {k: v for k, v in ref_env.items()
                 if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONOPTIMIZE")}
    clean_env["PYTHONNOUSERSITE"] = "1"
    base_tools = ("ase_capability_inventory", "ase_experiment_evidence",
                  "ase_schema_audit", "verify_structure_wheel")
    validation_sources = [Path(__file__), *[
        Path(__file__).with_name(module + ".py")
        for module in (*base_tools, *(name for group in PHASES.values() for name in group))
    ]]
    validation_sources.extend(APPLICABILITY_FILES)
    fixture_dir = Path(__file__).resolve().parents[1] / "src" / "tests"
    validation_sources.extend(fixture_dir / f"test_active_learning{suffix}.py"
                              for suffix in ("", "_campaign", "_feedback", "_round"))
    environment = directory / "wheel-env"
    subprocess.run([sys.executable, "-I", "-m", "venv", str(environment)],
                   env=clean_env, check=True)
    python = str(environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
    subprocess.run([python, "-I", "-m", "pip", "install", "--no-deps", str(wheel)],
                   env=clean_env, check=True)
    site_packages = subprocess.check_output(
        [python, "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
        env=clean_env, text=True,
    ).strip()
    packages = dict(DEPENDENCIES)
    wants_mace = (
        (args.mode == "full" and not args.case)
        or any(case.startswith(("mace-", "closure.train-", "closure.energy-offset-"))
               for case in args.case)
    )
    missing_mace = []
    if wants_mace and model.is_file():
        for name, files in MACE_DEPENDENCIES.items():
            try:
                importlib.metadata.distribution(name)
            except importlib.metadata.PackageNotFoundError:
                missing_mace.append(name)
            else:
                packages[name] = files
    dependencies = seed_dependencies(Path(site_packages), packages)
    trajectory_site = args.trajectory_site
    wants_dcd = args.mode in ("zero", "full") and (
        not args.case or any(case.startswith("io.read.dcd") for case in args.case)
    )
    trajectory_packages = {}
    missing_trajectory = []
    if wants_dcd:
        for name, files in TRAJECTORY_DEPENDENCIES.items():
            isolated = trajectory_site is not None and any(
                importlib.metadata.distributions(name=name, path=[str(trajectory_site)])
            )
            if not isolated:
                try:
                    importlib.metadata.distribution(name)
                except importlib.metadata.PackageNotFoundError:
                    missing_trajectory.append(name)
                    continue
            trajectory_packages[name] = files
        if not missing_trajectory:
            dependencies.update(seed_dependencies(
                Path(site_packages), trajectory_packages, trajectory_site
            ))
    save_json(directory / "run.json", {
        "wheel": str(wheel), "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
        "dependencies": dependencies, "mode": args.mode, "selection": args.case,
        "mace_model": str(model),
        "mace_model_sha256": hashlib.sha256(model.read_bytes()).hexdigest()
        if wants_mace and model.is_file() else None,
        "missing_optional_mace_dependencies": missing_mace,
        "missing_optional_trajectory_dependencies": missing_trajectory,
        "trajectory_dependency_site": str(trajectory_site) if trajectory_site else None,
        "validator_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in validation_sources
        },
    })
    providers = (("ase", sys.executable, ref_env), ("canvas", python, clean_env))
    for provider, executable, env in providers:
        worker(executable, [provider, "inventory", str(directory)], env,
               directory / f"{provider}_inventory.log")
    if args.mode in ("inventory", "zero", "full") and not args.case:
        worker(python, ["canvas", "schema", str(directory)], clean_env,
               directory / "canvas_schema.log")
    ledger = [{"phase": phase, **case, "status": "not_run",
               "evidence": f"{{ase,canvas}}/{phase}/{case_id}/result.json"}
              for phase in PHASES
              for case_id, (case, _) in registered(phase).items()]
    bind_inventory_rows(ledger)
    save_csv(directory / "capability_matrix.csv", build_matrix(directory, ledger))
    if ledger:
        save_csv(directory / "inventory.csv", ledger)
    if args.mode == "inventory":
        return 0
    if args.mode == "experiment":
        from ase_experiment_evidence import collect
        save_csv(directory / "experiments.csv", collect())
        return 0

    rows = []
    phases = ("zero",) if args.mode in ("zero", "quick") else tuple(PHASES)
    for phase in phases:
        selected = args.case
        if args.mode == "quick" and not selected:
            selected = list(registered(phase))[:8]
        for provider, executable, env in providers:
            worker(executable, [provider, phase, str(directory), *selected],
                   env, directory / f"{provider}_{phase}.log")
        out = compare(phase, directory)
        rows.extend(out)
        if rows:
            save_csv(directory / "comparison.csv", rows)
    observed = {row["case_id"]: row for row in rows}
    final_ledger = [
        {**row, **observed.get(row["case_id"], {}), "inventory_rows": row["inventory_rows"]}
        for row in ledger
    ]
    if final_ledger:
        save_csv(directory / "inventory.csv", final_ledger)
    capability = build_matrix(directory, final_ledger)
    save_csv(directory / "capability_matrix.csv", capability)
    pending_rows = [
        row for row in capability if row["classification"].endswith("_pending")
    ]
    if pending_rows:
        save_csv(directory / "remaining-coverage.csv", pending_rows)
    from ase_experiment_evidence import collect
    save_csv(directory / "experiments.csv", collect())
    counts = Counter(row["status"] for row in rows)
    counts["not_run"] = len(ledger) - len(rows)
    coverage = Counter(row["classification"] for row in capability)
    counts["unclassified_inventory_rows"] = coverage["unclassified"]
    pending = sum(count for kind, count in coverage.items() if kind.endswith("_pending"))
    counts["classified_pending_inventory_rows"] = pending
    schema_path = directory / "schema-audit.json"
    schema_failures = 0
    if schema_path.is_file():
        schema_audit = json.loads(schema_path.read_text())
        counts["schema_option_rows_audited"] = len(schema_audit)
        counts["schema_rows_manifest_pass"] = sum(
            all(probe["ini_status"] == probe["json_status"] == "pass"
                for probe in row["probes"])
            for row in schema_audit
        )
        counts["schema_rows_all_resolver_probes_accepted"] = sum(
            all(probe["resolver_status"] == "accepted" for probe in row["probes"])
            for row in schema_audit
        )
        counts["schema_wrong_types_rejected"] = sum(
            row["invalid_status"] == "rejected" for row in schema_audit
        )
        counts["schema_expected_restrictions"] = sum(
            any(probe["resolver_status"] == "expected_unsupported_alias"
                for probe in row["probes"])
            for row in schema_audit
        )
        schema_failures = sum(
            row["invalid_status"] != "rejected" or row["template_status"] != "pass"
            or any(probe["ini_status"] != "pass" or probe["json_status"] != "pass"
                   or probe["resolver_status"] == "rejected"
                   for probe in row["probes"])
            for row in schema_audit
        )
        counts["schema_failures"] = schema_failures
    summary = "\n".join(
        f"- {status}: {count}" for status, count in sorted(counts.items())
    )
    cost_lines = []
    for provider in ("ase", "canvas"):
        measured = [row[f"{provider}_force_evaluations"] for row in rows
                    if type(row[f"{provider}_force_evaluations"]) is int]
        total_seconds = sum(row[f"{provider}_seconds"] for row in rows)
        cost_lines.append(
            f"- {provider}: {sum(measured)} force evaluations across "
            f"{len(measured)}/{len(rows)} metered rows, {total_seconds:.2f} s"
        )
    cost = "\n".join(cost_lines)
    (directory / "report.md").write_text(
        f"# CANVAS–ASE wheel comparison\n\n{summary}\n\n{cost}\n\n"
        "Coverage is limited to the registered cases in inventory.csv. "
        "See capability_matrix.csv for capability and option gaps.\n",
        encoding="utf-8",
    )
    if schema_failures or not rows or any(row["status"] not in ("pass", "definition_difference")
                       for row in rows):
        return 1
    return 2 if args.mode == "full" and (
        counts["unclassified_inventory_rows"] or pending
    ) else 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        provider, phase, folder, *selected = sys.argv[2:]
        if phase == "inventory":
            inventory(provider, Path(folder))
        elif phase == "schema":
            from ase_schema_audit import run_schema_audit

            run_schema_audit(Path(folder))
        else:
            run_cases(provider, phase, Path(folder), selected)
    else:
        raise SystemExit(main())
