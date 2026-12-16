"""Reconstruct interface test cells independently and compare with LAMMPS."""

import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "regression"))
from reference_cells import bulk, make_supercell
from lammps import lammps
import numpy as np

from canvas import EAMPotential, InterfaceEngine, Structure
from canvas.potentials.lennard_jones import LennardJonesPotential

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "regression"))
from lammps_contacts import relaxed_reference


def reference(lmp, model, cell, xyz, types, periodic, relax):
    """Return the reference energy in eV."""
    return _state(lmp, model, cell, xyz, types, periodic, relax)["energy_ev"]


def _state(lmp, model, cell, xyz, types, periodic, relax):
    """Evaluate a lower triangular box in metal units with explicit species IDs."""
    a, b, c = np.diag(cell)
    if model:
        commands = f'pair_style eam/alloy\npair_coeff * * "{model}" Cu Ni'
    else:
        commands = (
            "pair_style lj/cut 9\npair_coeff * * 0.001 3.2\npair_modify shift yes"
        )
    lmp.commands_string(f"""clear
units metal
atom_style atomic
atom_modify map array
boundary p p {'p' if periodic else 'f'}
region box prism 0 {a} 0 {b} 0 {c} {cell[1,0]} 0 0 units box
create_box 2 box
mass * 1
{commands}
neighbor 0.4 bin
neigh_modify every 1 delay 0 check yes
thermo_style custom step pe fmax
thermo 100
""")
    assert lmp.create_atoms(len(types), None, types, xyz.ravel().tolist()) == len(types)
    if relax:
        lmp.commands_string(
            "fix hold all setforce 0 0 NULL\nmin_style cg\nminimize 0 1e-8 3000 30000"
        )
    else:
        lmp.command("run 0")
    if relax and not periodic and model:
        return relaxed_reference(lmp, model, xyz, cell, slab=True, tol=1e-5)
    if relax:
        assert lmp.get_thermo("fmax") < 1e-5
    return dict(energy_ev=lmp.get_thermo("pe"), raw_fmax_ev_a=lmp.get_thermo("fmax"))


def sheet(a, elements):
    """Return a two-site hexagonal sheet and a separate reference motif."""
    cell = np.array([[a, 0.0, 0.0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, 20.0]])
    frac = np.array([[0.0, 0.0, 0.5], [1 / 3, 2 / 3, 0.5]])
    return Structure._from_native(
        lattice=cell, elements=elements, frac_coords=frac, pbc_dimension=2
    )


def compare(lmp, model, out, case, mode, relax=False):
    """Use analytical FCC layer spacings and known Sigma5 integer cells."""
    gb = mode == "grain_boundary"
    periodic = mode != "adhesion"
    twist = case.startswith("sigma5")
    layers = case == "graphene_hBN"
    gap = 3.35 if layers else 3.615 / 2 if gb else 1.95
    lower = Structure.from_poscar(HERE / "Cu.vasp")
    upper = None if gb else Structure.from_poscar(HERE / "Ni.vasp")
    angle = np.degrees(np.arctan2(3, 4)) if twist else 0.0
    if layers:
        lower = sheet(2.46, ["C", "C"])
        upper = sheet(2.50, ["B", "N"])
        model = None
    potential = (
        EAMPotential(str(model)) if model else LennardJonesPotential(0.001, 3.2, 9.0)
    )
    folder = out / case / "python"
    result = InterfaceEngine(
        lower,
        potential,
        upper=upper,
        interface_type=mode,
        translation_grid=[2, 2],
        translation=[0.125, 0.125] if case == "offset" else [0.0, 0.0],
        twist_angle=float(angle),
        gap=gap,
        relax_atoms=relax,
        max_iters=1500,
        force_tol=1e-5,
        output_prefix=str(folder / "sample"),
    ).run()
    matrix = np.array(result.match["lower_matrix"])
    expected = 5 if twist else 1
    assert round(np.linalg.det(matrix)) == expected
    if twist:
        np.testing.assert_array_equal(matrix, [[1, 2], [-2, 1]])
        np.testing.assert_array_equal(result.match["upper_matrix"], [[2, 1], [-1, 2]])
    assert result.contacts == (2 if periodic else 1)
    if layers:
        common = lower.lattice.copy()
        motif = np.array([[0.0, 0.0, 0.0], [0.0, 2.46 / np.sqrt(3), 0.0]])
        pieces = [motif.copy(), motif.copy()]
        species = [[1, 1], [2, 2]]
    else:
        # Construct independent FCC repeats in the common normal frame.
        a = 3.615
        common = np.diag([a * np.sqrt(expected), a * np.sqrt(expected), 20.0])
        pieces = []
        species = []
        for num, zperiod in enumerate([a, a if gb else 3.52]):
            atoms = make_supercell(bulk("Cu", "fcc", a=a, cubic=True), (1, 1, 4))
            if twist:
                m = np.eye(3, dtype=int)
                m[:2, :2] = (
                    matrix
                    if not num
                    else np.rint(matrix @ np.array([[0.8, -0.6], [0.6, 0.8]])).astype(
                        int
                    )
                )
                assert round(np.linalg.det(m)) == 5
                atoms = make_supercell(atoms, m)
            coordinates = atoms.get_scaled_positions() @ np.diag(
                [common[0, 0], common[1, 1], 4 * zperiod]
            )
            pieces.append(coordinates)
            species.append([1 if gb or not num else 2] * len(atoms))
    area = np.linalg.det(common[:2, :2])
    np.testing.assert_allclose(result.area_a2, area, atol=1e-9)
    ref_states = []
    for index, (part, types) in enumerate(zip(pieces, species)):
        box = common.copy()
        positions = part.copy()
        height = np.ptp(part[:, 2])
        if periodic:
            box[2, 2] = 4 * (3.615 if gb or not index else 3.52)
        else:
            box[2, 2] = height + 15
            positions[:, 2] += 7.5 - positions[:, 2].min()
        ref_states.append(
            _state(lmp, model, box, positions, types, periodic, relax and not periodic)
        )
    refs = [item["energy_ev"] for item in ref_states]
    rows = []
    for row in result.rows:
        u, v = row["shift"]
        x, y = pieces[0].copy(), pieces[1].copy()
        offset = (gap if periodic else 15) / 2
        x[:, 2] += offset - x[:, 2].min()
        y[:, 2] += x[:, 2].max() + gap - y[:, 2].min()
        y += u * common[0] + v * common[1]
        box = common.copy()
        box[2, 2] = y[:, 2].max() + offset
        state = _state(
            lmp, model, box, np.vstack([x, y]), species[0] + species[1], periodic, relax
        )
        energy = state["energy_ev"]
        value = (energy - sum(refs)) * 16.02176634 / area * (0.5 if periodic else -1)
        rows.append(
            dict(
                shift=[u, v],
                lammps_ev=energy,
                canvas_ev=row["energy_ev"],
                lammps_state=state,
                canvas_fmax_ev_a=row["normal_force_ev_a"],
                canvas_relaxation=row.get("relaxation"),
                lammps_j_m2=value,
                canvas_j_m2=row["value_j_m2"],
                error=abs(value - row["value_j_m2"]),
            )
        )
    limit = 1e-5 if relax else 1e-6
    errors = [
        abs(r["energy_ev"] * r["multiplier"] - v)
        for r, v in zip(result.references, refs)
    ]
    passed = bool(
        max(errors) < limit
        and max(r["error"] for r in rows) < limit
        and max(abs(r["canvas_ev"] - r["lammps_ev"]) for r in rows) < limit
    )
    record = dict(
        case=case,
        lammps=lmp.version(),
        references=refs,
        canvas_references=result.references,
        lammps_reference_states=ref_states,
        reference_errors_ev=errors,
        model_sha256=hashlib.sha256(model.read_bytes()).hexdigest() if model else None,
        rows=rows,
        tolerance=limit,
        passed=passed,
    )
    (out / case / "comparison.json").write_text(json.dumps(record, indent=2))
    print("COMPARE", case, passed, errors, [r["error"] for r in rows], flush=True)
    return passed


if __name__ == "__main__":
    file, directory = map(Path, sys.argv[1:3])
    directory.mkdir(exist_ok=True, parents=True)
    lmp = lammps(cmdargs=["-screen", "none", "-log", str(directory / "lammps.log")])
    cases = [
        ("CuNi", "adhesion", False),
        ("periodic", "formation", False),
        ("perfect", "grain_boundary", False),
        ("sigma5", "grain_boundary", False),
        ("graphene_hBN", "adhesion", False),
        ("offset", "adhesion", True),
    ]
    for case, mode in [
        ("sigma5_relaxed", "grain_boundary"),
        ("periodic_relaxed", "formation"),
    ]:
        if case in sys.argv[3:]:
            cases.append((case, mode, True))
    if "relaxed" in sys.argv[3:]:
        cases.append(("relaxed", "adhesion", True))
    checks = [
        compare(lmp, file, directory, *item)
        for item in cases
        if not sys.argv[3:] or item[0] in sys.argv[3:]
    ]
    assert checks and all(checks)
