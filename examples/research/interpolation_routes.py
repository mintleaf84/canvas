"""Check identical IFC3 interpolation through five entry points."""

import json
import sys
from pathlib import Path

import numpy as np

from canvas.anharmonic import AnharmonicEngine
from canvas.anharmonic.result import AnharmonicResult
from interpolation import load_case
from routes import ROUTES, directory, invoke


def check(source, root):
    """Run a noncommensurate 2x2x2 on stored 3x3x3 Si force constants."""
    fc, third = load_case(source)
    params = dict(
        output_prefix="sample",
        supercell_matrix=[3] * 3,
        input_fc2_file="fc2.hdf5",
        input_fc3_file="fc3.hdf5",
        fc2_supercell_file="SPOSCAR",
        fc3_supercell_file="SPOSCAR",
        auto_relax=False,
        calculate_scattering=True,
        qpoint_mesh=[2] * 3,
        ifc3_interpolation="r0_average",
        temperatures=[300.0],
        pair_cutoff=2.6,
        smearing_width=0.3,
        asr_mode="none",
        s3_symmetrize=False,
    )
    doc = dict(
        schema_version="1.0",
        system=dict(task_type="anharmonic", input_structure="POSCAR", pbc_dimension=3),
        plot=dict(auto_plot=False),
        anharmonic=params,
    )
    for route in ROUTES:
        folder = root / route
        with directory(folder):
            fc.primitive.to_poscar("POSCAR")
            fc.supercell.to_poscar("SPOSCAR")
            fc.save_phonopy("fc2.hdf5")
            AnharmonicResult(
                fc.primitive,
                fc.supercell,
                np.diag([3] * 3),
                fc.prim_indices,
                fc.r_lattice_shifts,
                third,
            ).save_phono3py("fc3.hdf5")
            Path("task.json").write_text(json.dumps(doc, indent=2))
            lines = []
            for name, group in doc.items():
                if isinstance(group, dict):
                    lines.append(f"[{name}]")
                    for k, v in group.items():
                        val = v if k == "asr_mode" else json.dumps(v)
                        lines.append(f"{k} = {val}")
            Path("task.in").write_text("\n".join(lines) + "\n")
            if route == "python":
                result = AnharmonicEngine(
                    fc.primitive, None, params, auto_plot=False
                ).run()
                assert result.ifc3_interpolation == "r0_average"
                baseline = result.kappa_tensors.ravel()
            else:
                invoke(route, doc, folder)
            assert "r0_average" in Path("sample_report.txt").read_text()
            values = np.loadtxt("sample_conductivity.dat")[1:10]
            np.testing.assert_allclose(values, baseline, rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(
                np.loadtxt("sample_scattering.dat"),
                np.loadtxt(root / "python/sample_scattering.dat"),
                rtol=1e-10,
                atol=1e-12,
            )
            print("PASS", route, values[0], flush=True)


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
