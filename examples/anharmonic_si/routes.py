"""Check five entry points with a small Si IFC archive."""

import json
import os
import sys
from hashlib import sha256
from pathlib import Path

import h5py
import numpy as np

from canvas import Structure
from canvas.anharmonic import AnharmonicEngine
from si import SI, reference

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "regression"))
from interfaces import invoke


def check(source, output, routes):
    """Use compact phono3py force constants in all five input formats."""
    data = np.load(source / "ifcs.npz")
    n = int(data["n"])
    p = reference(n)
    sc = Structure(
        p.supercell.cell, list(p.supercell.symbols), p.supercell.scaled_positions
    )
    params = dict(
        input_fc2_file="fc2.hdf5",
        input_fc3_file="fc3.hdf5",
        fc2_supercell_file="SPOSCAR",
        fc3_supercell_file="SPOSCAR",
        supercell_matrix=[n] * 3,
        qpoint_mesh=[3] * 3,
        temperatures=[300.0],
        smearing_width=0.3,
        output_prefix="si",
        disp_step=float(data["step"]),
        pair_cutoff=2.6,
        auto_relax=False,
    )
    doc = dict(
        schema_version="1.0",
        system=dict(task_type="anharmonic", input_structure="POSCAR", pbc_dimension=3),
        anharmonic=params,
        plot=dict(auto_plot=False),
    )
    for route in routes:
        folder = output / route
        folder.mkdir(parents=True, exist_ok=False)
        previous = Path.cwd()
        try:
            os.chdir(folder)
            SI.to_poscar("POSCAR")
            sc.to_poscar("SPOSCAR")
            for order, key in [(2, "force_constants"), (3, "fc3")]:
                with h5py.File(f"fc{order}.hdf5", "w") as f:
                    f[key] = data[f"p{order}"]
                    f["p2s_map"] = p.primitive.p2s_map
            Path("task.json").write_text(json.dumps(doc, indent=2))
            lines = []
            for section, values in doc.items():
                if isinstance(values, dict):
                    lines.append(f"[{section}]")
                    lines.extend(f"{k} = {json.dumps(v)}" for k, v in values.items())
            Path("task.in").write_text("\n".join(lines) + "\n")
            if route == "python":
                result = AnharmonicEngine(
                    Structure.from_poscar("POSCAR"), None, params, auto_plot=False
                ).run()
                print(result.kappa_tensors)
            else:
                invoke(route, doc, folder)
            for file in ["si_scattering.dat", "si_report.txt"]:
                raw = Path(file).read_bytes()
                if raw != (output / "python" / file).read_bytes():
                    raise ValueError(f"Mismatch in {route} {file}")
                print(route, file, sha256(raw).hexdigest(), flush=True)
            if any(Path.cwd().glob("si_summary*.pdf")):
                raise ValueError("auto_plot=false was ignored")
        finally:
            os.chdir(previous)


if __name__ == "__main__":
    check(
        Path(sys.argv[1]),
        Path(sys.argv[2]).resolve(),
        sys.argv[3:] or ["python", "in", "json", "cli", "mcp"],
    )
