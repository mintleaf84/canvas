"""Compare CANVAS with separately assembled ASE cells and LAMMPS EAM."""

import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "regression"))
from reference_cells import bulk, make_supercell, center_slab
from lammps import lammps
import numpy as np
from scipy.optimize import linear_sum_assignment

from canvas import EAMPotential, SegregationEngine, Structure
from canvas.core.builder import StructureBuilder
from canvas.interface.builder import build_blocks, stack
from canvas.interface.schema import resolve_interface_params
from canvas.surface.builder import slabs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "regression"))
from lammps_contacts import relaxed_reference

A = 3.615


def systems():
    """Build Cu(001), a periodic Sigma5 twist and bulk Cu independently."""
    cu = Structure.from_poscar(Path(__file__).parent / "../interface/Cu.vasp")
    fcc = bulk("Cu", "fcc", a=A, cubic=True)
    slab = next(slabs(cu, [0, 0, 1], 8, 16))[0]
    surface = StructureBuilder.make_supercell(slab, [2, 2, 1])[0]
    free = make_supercell(fcc, (2, 2, 4))
    center_slab(free, 8)
    yield "surface", surface, free.positions, np.diag(free.cell)

    settings = resolve_interface_params(
        dict(interface_type="grain_boundary", twist_angle=np.degrees(np.arctan2(3, 4)))
    )
    blocks = build_blocks(cu, cu, settings)[0]
    boundary = stack(blocks, np.zeros(2), A / 2, 0, True)
    grains = []
    box = np.array([np.sqrt(5), np.sqrt(5), 8]) * A
    for n, (a, b) in enumerate([(1, 2), (2, 1)]):
        atoms = make_supercell(fcc, [[a, b, 0], [-b, a, 0], [0, 0, 4]])
        xyz = atoms.get_scaled_positions() * (box * [1, 1, 0.5])
        xyz[:, 2] += A * (0.25 + 4 * n)
        grains.append(xyz)
    yield "gb", boundary, np.vstack(grains), box

    crystal = StructureBuilder.make_supercell(cu, [3, 3, 3])[0]
    solid = make_supercell(fcc, (3, 3, 3))
    yield "bulk", crystal, solid.positions, np.diag(solid.cell)


def compare(lmp, model, output, name, host, xyz, box, dopant, relax):
    """Map host IDs by geometry and recompute every term with LAMMPS."""
    periodic = host.pbc[2]
    np.testing.assert_allclose(host.lattice, np.diag(box), atol=1e-9)
    delta = host.cartesian_coords[:, None, :] - xyz
    delta -= np.rint(delta / box) * box * host.pbc
    cost = np.linalg.norm(delta, axis=2)
    ids, mapping = linear_sum_assignment(cost)
    assert len(ids) == host.num_atoms == len(xyz)
    assert max(cost[ids, mapping]) < 1e-8
    planes = np.round(host.cartesian_coords[:, 2], 6)
    sites = [int(i + 1) for i in np.unique(planes, return_index=True)[1]]
    ref = sites[3]
    vacancy = 0
    if name == "bulk":
        vacancy = 1
        distances = np.linalg.norm(delta[:, mapping[0]], axis=1)
        sites = [
            int(i + 1) for i in np.unique(distances.round(6), return_index=True)[1][1:5]
        ]
        ref = sites[-1]
    elif name == "gb":
        sites.extend(int(i + 1) for i in np.flatnonzero(planes == planes.min())[1:3])
    refine = "--refine" in sys.argv
    if refine and "--outliers" in sys.argv:
        sites = [31, 61, 91, 3]
    label = name + ("_Ni" if dopant else "_vacancy") + ("_relaxed" if relax else "")
    fixed = np.zeros(len(xyz), dtype=bool)
    if name == "gb" and relax and "--free" not in sys.argv:
        label += "_anchored"
        # Pin the two central planes in each grain to suppress rigid sliding.
        fixed = np.isin(np.floor(xyz[:, 2] / (A / 2)).astype(int), [3, 4, 11, 12])
        host = host.copy()
        host.selective_mask[fixed[mapping]] = False
    root = output / label
    force_tol = 3e-5 if refine or "--tight-ni" in sys.argv else 1e-4
    states = {}
    free_solute = name == "gb" and relax and not fixed.any() and bool(dopant)

    def total(solute=0, remove=0):
        types = np.ones(len(xyz), dtype=int)
        if solute:
            types[mapping[solute - 1]] = 2
        if remove:
            types[mapping[remove - 1]] = 0
        keep = types > 0
        lmp.commands_string(f"""clear
units metal
atom_style atomic
atom_modify map array
boundary p p {'p' if periodic else 'f'}
region cell block 0 {box[0]} 0 {box[1]} 0 {box[2]} units box
create_box 2 cell
mass * 1
pair_style eam/alloy
pair_coeff * * "{model}" Cu Ni
thermo_style custom step pe fmax
thermo 100
""")
        pos = xyz[keep].copy()
        pos[:, :2] %= box[:2]
        count = len(pos)
        created = lmp.create_atoms(
            count, None, types[keep].tolist(), pos.ravel().tolist()
        )
        assert created == count
        if relax:
            if fixed.any():
                indices = np.flatnonzero(fixed[keep]) + 1
                lmp.command("group pinned id " + " ".join(map(str, indices)))
                lmp.command("fix anchor pinned setforce 0 0 0")
            lmp.commands_string("min_style cg\nminimize 0 1e-7 3000 30000")
            if free_solute:
                state = relaxed_reference(
                    lmp, model, pos, np.diag(box), slab=False, tol=force_tol
                )
                states[solute] = state
                return state["energy_ev"]
            assert lmp.get_thermo("fmax") < 1e-4
        else:
            lmp.command("run 0")
        return lmp.get_thermo("pe")

    if name == "gb" and relax and "--free" in sys.argv and not refine and not dopant:
        try:
            print(
                label,
                "free LAMMPS site 1 energy",
                total(remove=1),
            )
        except AssertionError:
            print(
                label, "free LAMMPS site 1 failed", lmp.get_thermo("fmax"), flush=True
            )
    if free_solute:
        host.to_poscar(output / "Cu_Sigma5.vasp")
    result = SegregationEngine(
        host,
        EAMPotential(str(model)),
        reference_site=ref,
        dopant=dopant,
        defect_sites=sites,
        vacancy_site=vacancy,
        output_prefix=str(root),
        relax_atoms=relax,
        force_tol=force_tol,
        max_iters=2000 if "--long" in sys.argv else 500,
    ).run()

    single = {i: total(i) if dopant else total(remove=i) for i in sites}
    controls = {"reference_ev": single[ref]}
    if vacancy:
        controls.update(host_ev=total(), vacancy_ev=total(remove=vacancy))
    errors = [abs(v - result.controls[k]) for k, v in controls.items()]
    rows = []
    for row in result.rows:
        i = row["site"]
        expected = dict(single_ev=single[i], segregation_ev=single[i] - single[ref])
        if vacancy:
            pair = total(i, vacancy)
            expected.update(
                pair_ev=pair,
                binding_ev=(single[i] - pair)
                - (controls["host_ev"] - controls["vacancy_ev"]),
            )
        errors.extend(abs(v - row[k]) for k, v in expected.items())
        rows.append(dict(site=i, lammps=expected, canvas=row))
        if free_solute:
            rows[-1]["lammps_state"] = states[i]
    limit = 1e-6 if relax else 1e-8
    assert len(rows) == len(sites)
    record = dict(
        case=label,
        lammps=lmp.version(),
        controls=controls,
        force_tol_ev_a=force_tol if relax else None,
        max_iters=2000 if "--long" in sys.argv else 500,
        lammps_ids_for_canvas_sites=(mapping + 1).tolist(),
        canvas_controls=result.controls,
        rows=rows,
        model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        max_error_ev=max(errors),
        tolerance_ev=limit,
        passed=max(errors) < limit,
    )
    Path(f"{root}_comparison.json").write_text(json.dumps(record, indent=2))
    print(label, max(errors), flush=True)
    assert record["passed"]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable the comparison checks")
    if "--tight-ni" in sys.argv and not {"--gb", "--free", "--ni-only"} <= set(
        sys.argv
    ):
        raise ValueError("Use --tight-ni with --gb --free --ni-only")
    if "--ni-only" in sys.argv and "--refine" in sys.argv:
        raise ValueError("--refine is a vacancy-only calculation")
    if "--refine" in sys.argv and not {"--gb", "--free", "--long"} <= set(sys.argv):
        raise ValueError("Use --refine with --gb --free --long")
    model, output = map(Path, sys.argv[1:3])
    output.mkdir(parents=True, exist_ok=True)
    lmp = lammps(cmdargs=["-screen", "none", "-log", str(output / "lammps.log")])
    failures = []
    for name, host, xyz, box in systems():
        if "--gb" in sys.argv and name != "gb":
            continue
        for species in (["Ni"] if name == "bulk" else ["Ni", ""]):
            if "--ni-only" in sys.argv and not species:
                continue
            if "--refine" in sys.argv and species:
                continue
            for relax in ([True] if "--gb" in sys.argv else [False, True]):
                try:
                    compare(lmp, model, output, name, host, xyz, box, species, relax)
                except (RuntimeError, AssertionError) as exc:
                    failures.append((name, species, relax, str(exc)))
                    print("FAILED", failures[-1], flush=True)
    if failures:
        raise RuntimeError(f"Unverified cases: {failures}")
