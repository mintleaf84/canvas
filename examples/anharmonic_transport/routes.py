"""Exercise Python, INI, JSON, direct CLI and a real stdio MCP server."""

import json
import os
import sys
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

import h5py
import numpy as np

from canvas import Structure
from canvas.anharmonic import AnharmonicEngine
from canvas.phonon import PhononEngine
from canvas.potentials.lennard_jones import LennardJonesPotential
from real_space import cases, reference

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "regression"))
from interfaces import invoke

ROUTES = ("python", "in", "json", "cli", "mcp")


@contextmanager
def directory(folder):
    """Keep all run artifacts, including failures, in a fresh directory."""
    folder.mkdir(parents=True, exist_ok=False)
    previous = Path.cwd()
    try:
        os.chdir(folder)
        yield
    finally:
        os.chdir(previous)


def prepare(folder, case):
    """Use the same serialized geometry and calculator in all five lanes."""
    task = "phonon" if case == "tdep" else "anharmonic"
    doc = dict(
        schema_version="1.0",
        system=dict(task_type=task, input_structure="POSCAR", pbc_dimension=3),
        plot=dict(auto_plot=False),
    )
    common = dict(
        output_prefix="sample",
        supercell_matrix=[3] * 3,
        auto_relax=False,
        symmetry_prec=1.0e-5,
        displacement_symmetry=True,
    )
    params = common.copy()
    if task == "anharmonic":
        params.update(
            calculate_scattering=True,
            qpoint_mesh=[3] * 3,
            temperatures=[300.0],
            qpoint_symmetry=True,
            triplet_symmetry=True,
            disp_step=0.0025,
            ifc2_disp=0.0025,
            scattering_memory_mb=64,
        )
    if case == "si":
        s, sizes, _ = cases()["Si"]
        p = reference(s, sizes)
        sc = Structure(
            p.supercell.cell, list(p.supercell.symbols), p.supercell.scaled_positions
        )
        sc.to_poscar("SPOSCAR")
        with np.load(folder / "ifcs/Si/ifcs.npz") as data:
            for order, key in [(2, "force_constants"), (3, "fc3")]:
                with h5py.File(f"fc{order}.hdf5", "w") as out:
                    out[key] = data[f"ref{order}"]
                    out["p2s_map"] = p.primitive.p2s_map
        params.update(
            input_fc2_file="fc2.hdf5",
            input_fc3_file="fc3.hdf5",
            fc2_supercell_file="SPOSCAR",
            fc3_supercell_file="SPOSCAR",
            pair_cutoff=2.6,
            smearing_width=0.3,
            integration_method="tetrahedron",
            isotope_scattering=True,
            mass_variances=[1.7e-4, 1.7e-4],
            bte_solver="iterative",
            bte_tolerance=1.0e-10,
            bte_max_iterations=300,
        )
    else:
        s = cases()["Ar"][0]
        doc["potential"] = dict(potential_type="lj", lj_cutoff=4.5)
        params.update(symmetry_check=True)
        if case == "tdep":
            params.update(
                phonon_method="tdep",
                finite_disp=0.0025,
                temperature_k=8.0,
                tdep_mode="stochastic",
                tdep_samples=10,
                tdep_symmetrize=True,
                tdep_random_seed=18,
                calculate_dos=False,
                auto_kpath=False,
                qpath_segments=[["G", [0, 0, 0], "X", [0.5, 0, 0.5], 5]],
                asr_mode="iterative",
                output_fc_file="fc.npz",
            )
        elif case == "ar":
            params.update(
                asr_mode="iterative",
                asr_iters=50,
                asr_tol=1.0e-10,
                s3_symmetrize=True,
                pair_cutoff=4.0,
                smearing_width=0.08,
            )
        elif case == "raw":
            params.update(
                asr_mode="none",
                s3_symmetrize=False,
                displacement_symmetry=False,
                qpoint_symmetry=False,
                triplet_symmetry=False,
                symmetry_check=False,
                pair_cutoff=4.0,
                smearing_width=0.08,
            )
        else:
            raise ValueError(case)
    s.to_poscar("POSCAR")
    doc[task] = params
    Path("task.json").write_text(json.dumps(doc, indent=2) + "\n")
    lines = []
    for section, kv in doc.items():
        if not isinstance(kv, dict):
            continue
        lines.append(f"[{section}]")
        for k, v in kv.items():
            value = json.dumps(v)
            if isinstance(v, bool):
                value = "." + value.upper() + "."
            if k == "asr_mode":
                value = v
            lines.append(f"{k} = {value}")
    Path("task.in").write_text("\n".join(lines) + "\n")
    return doc


def python_run(doc, case):
    """Verify returned data and the selected solver before comparing files."""
    task = doc["system"]["task_type"]
    model = None if case == "si" else LennardJonesPotential(cutoff=4.5)
    cls = PhononEngine if task == "phonon" else AnharmonicEngine
    engine = cls(Structure.from_poscar("POSCAR"), model, doc[task], auto_plot=False)
    Path("resolved.json").write_text(
        json.dumps(engine.params, indent=2, default=str) + "\n"
    )
    result = engine.run()
    if case == "tdep":
        assert engine.tdep_diagnostics["compatible_symmetry_operations"] > 1
        np.testing.assert_allclose(result.fc_data.ifc.sum(axis=2), 0, atol=1.0e-10)
        return
    stats = result.symmetry_statistics
    if case == "si":
        assert not result.s3_symmetrize and result.asr_mode == "none"
        assert result.bte_solver == "iterative" and result.bte_residuals.max() < 1.0e-10
        np.testing.assert_allclose(
            result.three_phonon_linewidths_thz + result.isotope_linewidths_thz,
            result.linewidths_thz,
        )
        np.testing.assert_allclose(
            np.loadtxt("sample_conductivity.dat")[1:10],
            result.kappa_tensors.ravel(),
            rtol=0,
            atol=0,
        )
    elif case == "ar":
        assert stats["probes"] == 8 and stats["actual_calls"] == 65
        assert stats["reduced_ifc3"] < stats["full_ifc3"]
        assert result.s3_symmetrize and result.asr_violation_after < 1.0e-10
    elif case == "raw":
        assert not result.s3_symmetrize and result.asr_mode == "none"
        assert stats["actual_calls"] == stats["full_calls"]
        assert stats["irreducible_triplets"] == 729


def run(folder, root, case, route):
    """Compare raw arrays, file digests and floating-point differences."""
    target = root / case / route
    reference_dir = root / case / "python"
    with directory(target):
        doc = prepare(folder, case)
        if route == "python":
            python_run(doc, case)
        else:
            invoke(route, doc, target)
        if case == "tdep":
            files = ["sample_phonon_band.dat"]
            binary, key = "fc.npz", "ifc"
        else:
            files = [
                "sample_scattering.dat",
                "sample_conductivity.dat",
                "sample_report.txt",
            ]
            binary, key = "sample_force_constants_3rd.npz", "ifc3"
            assert not list(Path.cwd().glob("sample_summary*.pdf"))
        with np.load(binary) as a, np.load(reference_dir / binary) as b:
            np.testing.assert_allclose(a[key], b[key], rtol=1.0e-12, atol=1.0e-13)
            digests = {
                binary: dict(
                    sha256=sha256(a[key].tobytes()).hexdigest(),
                    identical=bool(np.array_equal(a[key], b[key])),
                    max_absolute=float(np.max(abs(a[key] - b[key]))),
                )
            }
        for file in files:
            raw = Path(file).read_bytes()
            identical = raw == (reference_dir / file).read_bytes()
            maximum = 0.0
            if file.endswith(".dat"):
                actual, ref = np.loadtxt(file), np.loadtxt(reference_dir / file)
                np.testing.assert_allclose(actual, ref, rtol=1.0e-12, atol=1.0e-12)
                maximum = float(np.nanmax(abs(actual - ref)))
            elif not identical:
                raise ValueError(f"Different {file} for {case} via {route}")
            digests[file] = dict(
                sha256=sha256(raw).hexdigest(),
                identical=identical,
                max_absolute=maximum,
            )
        assert not list(Path.cwd().glob("*.pdf"))
        Path("verified.json").write_text(json.dumps(digests, indent=2) + "\n")
        print("PASS", case, route, flush=True)


if __name__ == "__main__":
    import traceback

    errors = []
    for case in sys.argv[3:] or ["si", "ar", "tdep", "raw"]:
        for route in ROUTES:
            try:
                run(
                    Path(sys.argv[1]).resolve(),
                    Path(sys.argv[2]).resolve(),
                    case,
                    route,
                )
            except Exception:
                traceback.print_exc()
                errors.append((case, route))
                if route == "python":
                    break
    if errors:
        raise SystemExit(f"Failures {errors}")
