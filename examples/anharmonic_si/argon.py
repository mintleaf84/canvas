"""Check the live displacement scheduler through five CANVAS routes."""

import json
import os
import sys
from pathlib import Path

import numpy as np
from phono3py import Phono3py
from phonopy.structure.atoms import PhonopyAtoms

from canvas import Structure
from canvas.anharmonic import AnharmonicEngine
from canvas.potentials.lennard_jones import LennardJonesPotential

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "regression"))
from interfaces import invoke

out = Path(sys.argv[1]).resolve()
cell = (1 - np.eye(3)) * 2.65
s = Structure(cell, ["Ar"], [[0.0, 0.0, 0.0]])
params = dict(
    auto_relax=False,
    calculate_scattering=False,
    disp_step=0.0025,
    supercell_matrix=[3] * 3,
    pair_cutoff=4.0,
    asr_iters=50,
    asr_tol=1e-10,
    output_prefix="ar",
    checkpoint_interval=9999,
)
doc = dict(
    schema_version="1.0",
    system=dict(task_type="anharmonic", input_structure="POSCAR", pbc_dimension=3),
    potential=dict(
        potential_type="lj", lj_epsilon=0.01032, lj_sigma=3.405, lj_cutoff=4.5
    ),
    anharmonic=params,
    plot=dict(auto_plot=False),
)
for route in ("full", "python", "in", "json", "cli", "mcp"):
    folder = out / route
    folder.mkdir(parents=True)
    os.chdir(folder)
    s.to_poscar("POSCAR")
    Path("task.json").write_text(json.dumps(doc, indent=2))
    lines = []
    for section, values in doc.items():
        if isinstance(values, dict):
            lines.append(f"[{section}]")
            lines.extend(f"{k} = {json.dumps(v)}" for k, v in values.items())
    Path("task.in").write_text("\n".join(lines) + "\n")
    if route in ("full", "python"):
        pot = LennardJonesPotential(cutoff=4.5)
        if route == "full":
            pot.ifc3_space_group = False
        engine = AnharmonicEngine(
            Structure.from_poscar("POSCAR"), pot, params, auto_plot=False
        )
        arr = engine.run().ifc3
        if route == "full":
            baseline = arr
            continue
        print("Ar reduction max", abs(arr - baseline).max())
        np.testing.assert_allclose(arr, baseline, atol=1e-8, rtol=1e-8)
        p = Phono3py(
            PhonopyAtoms(symbols=["Ar"], cell=cell, scaled_positions=[[0.0, 0.0, 0.0]]),
            [3] * 3,
            primitive_matrix=np.eye(3),
        )
        p.generate_displacements(distance=0.0025, is_plusminus=True, is_diagonal=False)
        p.forces = np.array(
            [
                pot.compute(Structure(a.cell, list(a.symbols), a.scaled_positions))[1]
                for a in p.supercells_with_displacements
            ]
        )
        p.produce_fc3(fc_calculator="traditional", is_compact_fc=True)
        p.symmetrize_fc3()
        delta = p.supercell.scaled_positions[:, None] - engine.supercell.frac_coords
        dist = np.linalg.norm((delta - np.rint(delta)) @ p.supercell.cell, axis=-1)
        ids = dist.argmin(axis=1)
        assert len(set(ids)) == 27 and dist.min(axis=1).max() < 1e-8
        a = arr.transpose(0, 2, 4, 1, 3, 5)[:, ids][:, :, ids]
        rel = np.linalg.norm(a - p.fc3) / np.linalg.norm(p.fc3)
        print(
            "Ar CANVAS phono3py peak and relative difference",
            abs(a).max(),
            abs(p.fc3).max(),
            rel,
        )
        np.savez_compressed("reference.npz", canvas=a, phono3py=p.fc3)
        assert rel < 5e-5
    else:
        invoke(route, doc, folder)
    for file in ("ar_report.txt", "ar_force_constants_3rd.txt"):
        assert Path(file).read_bytes() == (out / "python" / file).read_bytes()
    print(route, "PASS", flush=True)
