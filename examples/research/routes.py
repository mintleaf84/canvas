"""Verify user entry points on small deterministic inputs."""

import json
import sys
from pathlib import Path

import numpy as np

from canvas import Structure
from canvas.local_structure import analyze_structure
from canvas.phase import run_phase
from canvas.convergence import run_convergence
from canvas.potentials.lennard_jones import LennardJonesPotential

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "regression"))
from interfaces import invoke


def check(root, selected):
    """Run only requested scenarios and compare physical results."""
    structure = Structure((1 - np.eye(3)) * 2.65, ["Ar"], [[0.0, 0.0, 0.0]])
    phases = [
        dict(name=name, composition=counts, energy_ev=energy)
        for name, counts, energy in [
            ("Al", {"Al": 1}, -3.0),
            ("Ni", {"Ni": 1}, -4.0),
            ("AlNi", {"Al": 1, "Ni": 1}, -8.0),
            ("Al2Ni", {"Al": 2, "Ni": 1}, -10.6),
        ]
    ]
    cases = dict(
        phase=dict(phases=phases),
        local_structure=dict(neighbor_cutoff=5.1),
        convergence=dict(
            scan_values=[0.003, 0.002, 0.001],
            fixed_parameters=dict(
                num_points=4, relax_atoms=False, directional_analysis=False
            ),
        ),
    )
    for task, params in cases.items():
        if selected and task not in selected:
            continue
        doc = dict(
            schema_version="1.0",
            system=dict(task_type=task),
            plot=dict(auto_plot=False),
        )
        if task != "phase":
            doc["system"].update(input_structure="POSCAR", pbc_dimension=3)
        if task == "convergence":
            doc["potential"] = dict(potential_type="lj", lj_cutoff=5.50)
        doc[task] = dict(params, output_prefix="sample")
        for route in ("python", "in", "json", "cli", "mcp"):
            if (
                selected
                and route not in selected
                and any(x in selected for x in ("python", "in", "json", "cli", "mcp"))
            ):
                continue
            folder = root / task / route
            folder.mkdir(exist_ok=True, parents=True)
            if task != "phase":
                structure.to_poscar(folder / "POSCAR")
            (folder / "task.json").write_text(json.dumps(doc, indent=2))
            lines = []
            for section, group in doc.items():
                if isinstance(group, dict):
                    lines.append(f"[{section}]")
                    lines.extend(f"{k} = {json.dumps(v)}" for k, v in group.items())
            (folder / "task.in").write_text("\n".join(lines) + "\n")
            path = folder / f"sample_{task}.json"
            try:
                if path.exists():
                    path.unlink()
                if route == "python":
                    args = dict(
                        params, output_prefix=str(folder / "sample"), auto_plot=False
                    )
                    if task == "phase":
                        run_phase(args)
                    elif task == "local_structure":
                        analyze_structure(structure, args)
                    else:
                        run_convergence(
                            structure, LennardJonesPotential(cutoff=5.50), args
                        )
                else:
                    invoke(route, doc, folder)
                data = json.loads(path.read_text())
                if task == "phase":
                    value = [row["above_hull_ev_atom"] for row in data["phases"]]
                    np.testing.assert_allclose(value, [0, 0, 0, 0.4 / 3], atol=1e-10)
                elif task == "local_structure":
                    value = data["counts"]
                    assert value == {"FCC": 1}
                else:
                    value = [r["mean"] for r in data["rows"]]
                    if route != "python":
                        baseline = json.loads(
                            (folder.parent / "python" / path.name).read_text()
                        )
                        np.testing.assert_allclose(
                            value, [r["mean"] for r in baseline["rows"]]
                        )
                print("PASS", task, route, value)
            except Exception as exc:
                print("FAIL", task, route, str(exc)[-320:])
                raise


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve(), sys.argv[2:])
