"""Cross-check a CANVAS wheel against an independent PyStrukit checkout."""

import argparse
import contextlib
import importlib.metadata
import importlib.util
import inspect
import io
import json
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from shutil import copy2, copytree
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock


def cases(adsorbate, payload, source):
    """Provide one representative call for each public Structure method."""
    import numpy as np

    return {
        "add_adsorbate": ((adsorbate, 1.5, [0.25, 0.25]), {}),
        "add_atom": (("H", [0.5, 0.5, 0.5]), {}),
        "add_site_property": (("charge", [0, 1, 2, 3]), {}),
        "add_vacuum": ((2, 6.0), {}),
        "apply_strain": ((0.01,), {}),
        "apply_transformation": ((np.eye(3),), {}),
        "center_atoms": ((), {}),
        "conventional_cell": ((), {}),
        "copy": ((), {}),
        "delete_selected_atoms": ((), {}),
        "density": ((), {}),
        "duplicate_selected_atoms": ((), {}),
        "fix_selected_atoms": ((), {}),
        "free_selected_atoms": ((), {}),
        "from_dict": ((payload,), {}),
        "from_file": ((source,), {"format": "cif"}),
        "from_materialsproject": (("mp-149", "test-key"), {}),
        "get_angle": ((0, 1, 2), {}),
        "get_dihedral": ((0, 1, 2, 3), {}),
        "get_distance": ((0, 1), {}),
        "get_neighbors": ((0, 3.2), {}),
        "get_site_property": (("charge",), {}),
        "get_spacegroup_info": ((), {}),
        "get_spglib_cell": ((), {}),
        "lattice_parameters": ((), {}),
        "make_slab": (((0, 0, 1), 2, 8.0), {}),
        "make_supercell": (((2, 1, 1),), {}),
        "merge_overlapping_atoms": ((0.1,), {}),
        "mirror_lattice": (([1, 0, 0],), {}),
        "mirror_selected_atoms": (([1, 0, 0],), {}),
        "modify_lattice": ((), {"a": 4.6}),
        "move_selected_atoms": (([0.1, 0, 0],), {}),
        "orthogonalize": ((), {}),
        "permute_axes": (([2, 0, 1],), {}),
        "perturb_selected_atoms": ((), {}),
        "primitive_cell": ((), {}),
        "print": ((), {}),
        "record_history": (("validation", {"step": 1}), {}),
        "remove_site_property": (("charge",), {}),
        "rotate_lattice": (([0, 0, 1], 15.0), {}),
        "rotate_selected_atoms": (([0, 0, 1], 15.0), {}),
        "select_atoms": (("Ge",), {}),
        "select_connected_atoms": ((0,), {"cutoff": 2.0}),
        "set_angle": ((0, 1, 2, 108.0), {}),
        "set_dihedral": ((0, 1, 2, 3, 60.0), {}),
        "set_distance": ((0, 1, 1.4), {}),
        "sort_atoms": ((), {}),
        "sort_by_species": ((["Ge", "Si"],), {}),
        "substitute_selected_atoms": (("C",), {}),
        "swap_axes": (("a", "b"), {}),
        "symmetry_dataset": ((), {}),
        "to_cartesian": ((), {}),
        "to_dict": ((), {}),
        "to_direct": ((), {}),
        "to_file": ((), {"format": "cif"}),
        "translate_atoms": (([0.1, 0.1, 0],), {}),
        "wrap_positions": ((), {}),
    }


def run_provider(mode, directory):
    import numpy as np

    if mode == "reference":
        from backend.core.structures import Structure

        expected_root = Path(os.environ["CANVAS_STRUCTURE_REFERENCE"])
        assert Path(inspect.getfile(Structure)).resolve().is_relative_to(expected_root)
    else:
        assert sys.prefix != sys.base_prefix
        assert importlib.util.find_spec("backend") is None
        assert importlib.util.find_spec("pystrukit") is None
        try:
            importlib.metadata.distribution("atomkit-core")
        except importlib.metadata.PackageNotFoundError:
            pass
        else:
            raise AssertionError("atomkit-core installed")
        from canvas import Structure
        import canvas
        assert Path(canvas.__file__).is_relative_to(Path(sys.prefix))
    print("Provider:", inspect.getfile(Structure))

    def fixture():
        s = Structure(
            [[4.5, 0, 0], [0.2, 4.7, 0], [0.1, 0.3, 5.2]],
            ["Si", "Ge", "Si", "Ge"],
            [[0, 0, 0], [.23, .19, .1], [.4, .48, .19], [.48, .53, .41]],
        )
        s.selected_atoms = [1, 3]
        return s

    def snapshot(obj):
        history = [{k: v for k, v in step.items() if k != "timestamp"}
                   for step in getattr(obj, "history", [])]
        return dict(payload=obj.to_dict(), storage=obj.atomic_coords,
                    cartesian=obj._cartesian, selection=obj.selected_atoms,
                    comment=obj.comment, history=history)

    def encode(obj):
        if isinstance(obj, Structure):
            return {"structure": snapshot(obj)}
        if isinstance(obj, np.ndarray):
            return {"array": obj.tolist(), "dtype": obj.dtype.name}
        if isinstance(obj, np.generic):
            return obj.item()
        raise TypeError(type(obj).__name__)

    reference = fixture()
    # Shared inputs are generated only once from the reference provider.
    source = directory / "source.cif"
    payload_file = directory / "input.json"
    if mode == "reference":
        reference.to_file(str(source), format="cif")
        payload_file.write_text(json.dumps(reference.to_dict()))
    payload = json.loads(payload_file.read_text())
    adsorbate = Structure(np.eye(3) * 10, ["H"], [[0, 0, 0]], True)
    mpr = MagicMock()
    mp_session = mpr.return_value.__enter__.return_value
    mp_session.get_structure_by_material_id.return_value = (
        SimpleNamespace(
            lattice=SimpleNamespace(matrix=reference.lattice_vectors),
            species=[SimpleNamespace(symbol=s) for s in reference.atomic_species],
            frac_coords=reference.frac_coords,
        )
    )
    client = ModuleType("mp_api.client")
    client.MPRester = mpr
    sys.modules["mp_api.client"] = client
    all_cases = cases(adsorbate, payload, str(source))
    assert len(all_cases) == 57
    if mode == "reference":
        assert set(all_cases) == {
            name for name in dir(Structure)
            if not name.startswith("_") and callable(getattr(Structure, name))
        }

    results = {}
    for name, (args, kwargs) in all_cases.items():
        obj = fixture()
        obj.add_site_property("charge", [0, 1, 2, 3])
        if name == "to_direct":
            obj.to_cartesian()
        file = directory / mode / "out.cif"
        file.parent.mkdir(exist_ok=True)
        file.unlink(missing_ok=True)
        if name == "to_file":
            args = (str(file),)
        try:
            np.random.seed(523)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                value = getattr(obj, name)(*args, **kwargs)
            result = {
                "return_type": type(value).__name__,
                "value": value,
                "output": out.getvalue(),
                "same_object": value is obj,
                "after": snapshot(obj),
                "file": file.read_bytes().hex() if file.exists() else None,
            }
            results[name] = json.loads(json.dumps(result, default=encode))
        except Exception:
            results[name] = {"error": traceback.format_exc()}

    if mode == "wheel":
        assert not any(n == "backend" or n.startswith("backend.") for n in sys.modules)
    (directory / (mode + ".json")).write_text(json.dumps(results, indent=2))


def compare_results(root):
    """Write per-method results and return a nonzero status for differences."""
    ref, actual = (json.loads((root / (name + ".json")).read_text())
                   for name in ("reference", "wheel"))
    assert set(ref) == set(actual) and len(ref) == 57
    report = {}
    for name in ref:
        fields = [key for key in ref[name] if ref[name][key] != actual[name].get(key)]
        if "error" in ref[name]:
            report[name] = {"reference_error": ref[name]["error"]}
            print(f"FAIL {name}: reference {ref[name]['error'].splitlines()[-1]}")
        elif "error" in actual[name]:
            report[name] = actual[name]
            print(f"FAIL {name}: {actual[name]['error'].splitlines()[-1]}")
        elif fields:
            report[name] = {"different_fields": fields}
            print(f"FAIL {name}: {', '.join(fields)}")
        else:
            report[name] = {"status": "pass"}
            print(f"PASS {name}")
    (root / "comparison.json").write_text(json.dumps(report, indent=2))
    passed = sum(item.get("status") == "pass" for item in report.values())
    print(f"{passed}/57 matched")
    return 0 if passed == 57 else 1


# Explicit package files exclude editable-install hooks and PyStrukit even
# when the reference interpreter already has it installed.
DEPENDENCIES = {
    "numpy": ("numpy", "numpy.libs"),
    "scipy": ("scipy", "scipy.libs"),
    "ase": ("ase",),
    "spglib": ("spglib",),
    "periodictable": ("periodictable",),
    "sympy": ("sympy",),
    "mpmath": ("mpmath",),
    "typing_extensions": ("typing_extensions.py",),
    "matplotlib": ("matplotlib", "mpl_toolkits", "pylab.py"),
    "contourpy": ("contourpy",),
    "cycler": ("cycler",),
    "fonttools": ("fontTools",),
    "kiwisolver": ("kiwisolver",),
    "packaging": ("packaging",),
    "pillow": ("PIL",),
    "pyparsing": ("pyparsing",),
    "python-dateutil": ("dateutil",),
    "six": ("six.py",),
    "threadpoolctl": ("threadpoolctl.py",),
    "requests": ("requests",),
    "certifi": ("certifi",),
    "idna": ("idna",),
    "urllib3": ("urllib3",),
    "charset-normalizer": ("charset_normalizer",),
    "PyYAML": ("yaml", "_yaml"),
}


def seed_dependencies(destination, dependencies=DEPENDENCIES, source_path=None):
    """Copy only the scientific dependencies used by the parity fixtures."""
    versions = {}
    for name, package_files in dependencies.items():
        try:
            distribution = None
            if source_path is not None:
                distribution = next(importlib.metadata.distributions(
                    name=name, path=[str(source_path)]
                ), None)
            if distribution is None:
                distribution = importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            message = f"Install {name!r} in the reference environment."
            raise SystemExit(message) from None
        versions[name] = distribution.version
        metadata_dir = next(
            entry.parent for entry in distribution.files
            if entry.name in ("METADATA", "PKG-INFO")
            and len(entry.parts) == 2
        )
        for entry in (*package_files, metadata_dir):
            path = Path(distribution.locate_file(entry))
            if path.is_dir():
                copytree(path, destination / path.name, dirs_exist_ok=True)
            elif path.is_file():
                copy2(path, destination / path.name)
    return versions


def main():
    """Create an isolated wheel environment and run the two providers."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Run with the Python environment used for the PyStrukit baseline.",
    )
    parser.add_argument("wheel", type=Path, help="path to the built CANVAS wheel")
    parser.add_argument(
        "--reference", type=Path, required=True,
        help="PyStrukit checkout root containing backend/core",
    )
    parser.add_argument(
        "--output", type=Path,
        help="new directory for reports and the clean environment (default: temp)",
    )
    args = parser.parse_args()
    wheel = args.wheel.resolve()
    reference = args.reference.resolve()
    if not wheel.is_file() or wheel.suffix != ".whl":
        parser.error("wheel must point to an existing .whl file")
    if not (reference / "backend" / "core" / "structures").is_dir():
        parser.error("--reference must contain backend/core/structures")
    if args.output is None:
        directory = Path(tempfile.mkdtemp(prefix="canvas-wheel-parity-"))
    else:
        directory = args.output.resolve()
        directory.mkdir(parents=True, exist_ok=False)
    print(f"Reports and environment: {directory}", flush=True)

    worker = [str(Path(__file__).resolve()), "--worker"]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    env.pop("PYTHONOPTIMIZE", None)
    reference_env = env.copy()
    reference_env["CANVAS_STRUCTURE_REFERENCE"] = str(reference)
    reference_env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(reference), env.get("PYTHONPATH")) if part
    )
    subprocess.run(
        [sys.executable, *worker, "reference", str(directory)],
        env=reference_env, check=True,
    )
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    venv = directory / "wheel-env"
    subprocess.run([sys.executable, "-I", "-m", "venv", str(venv)], env=env, check=True)
    python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.run(
        [str(python), "-I", "-m", "pip", "install", "--no-deps", str(wheel)],
        env=env, check=True,
    )
    site_locator = "import sysconfig; print(sysconfig.get_path('purelib'))"
    site_packages = Path(subprocess.check_output(
        [str(python), "-I", "-c", site_locator], env=env, text=True,
    ).strip())
    versions = seed_dependencies(site_packages)
    (directory / "dependency-versions.json").write_text(
        json.dumps(versions, indent=2) + "\n"
    )
    subprocess.run([str(python), *worker, "wheel", str(directory)], env=env, check=True)
    return compare_results(directory)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        run_provider(sys.argv[2], Path(sys.argv[3]))
    else:
        raise SystemExit(main())
