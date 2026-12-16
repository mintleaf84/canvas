"""Re-read every relaxed ExtXYZ file and compare full, unfixed forces."""

import csv
import hashlib
import json
from pathlib import Path
import sys

from canvas.core.neighborlist import half_neighbors
from lammps import lammps
import numpy as np

from canvas import EAMPotential, Structure


def cases(root, directories):
    """Return the exported configurations with full-precision expected values."""
    for name in directories:
        if name == "adhesion":
            stem = root / name / "relaxed" / "python" / "sample_interface"
            data = json.loads(stem.with_suffix(".json").read_text())
            assert len(data["references"]) == 2 and len(data["rows"]) == 4
            for k, ref in enumerate(data["references"], 1):
                yield name, stem / f"reference_{k}.extxyz", ref, 1e-5
            for row in data["rows"]:
                yield name, stem / f"{row['id']:04d}_final.extxyz", row, 1e-5
        else:
            stem = root / name / "gb_Ni_relaxed_segregation"
            data = json.loads(stem.with_suffix(".json").read_text())
            assert len(data["rows"]) == 18
            for row in data["rows"]:
                tol = 3e-5 if name == "tight" else 1e-4
                yield name, stem / f"single_{row['site']}.extxyz", row, tol


def single(lmp, model, structure):
    """Evaluate the same positions with no masks, fixes, or minimization."""
    cell = structure.lattice
    a, b, c = lengths = np.diag(cell)
    np.testing.assert_allclose(cell, np.diag(lengths), atol=1e-12)
    flags = np.array(structure.pbc, dtype=bool)
    assert flags[:2].all()
    xyz = structure.cartesian_coords.copy()
    xyz[:, flags] %= lengths[flags]
    types = [{"Cu": 1, "Ni": 2}[s] for s in structure.elements]
    lmp.commands_string(f"""clear
units metal
atom_style atomic
atom_modify map array
boundary p p {'p' if flags[2] else 'f'}
region cell block 0 {a} 0 {b} 0 {c} units box
create_box 2 cell
mass * 1
pair_style eam/alloy
pair_coeff * * "{model}" Cu Ni
""")
    count = lmp.create_atoms(len(types), None, types, xyz.ravel().tolist())
    assert count == len(types)
    lmp.command("run 0 post no")
    force = np.ctypeslib.as_array(lmp.gather_atoms("f", 1, 3)).reshape(-1, 3)
    return lmp.get_thermo("pe"), force.copy()


def probes(structure, info):
    """Probe each distinct contact on either side using periodic image vectors."""
    if not info:
        return
    rc = info["cutoff_a"]
    xyz = structure.cartesian_coords
    i,j,_,delta,r = half_neighbors(xyz,structure.lattice,structure.pbc,rc+1e-6)
    i,j,delta,r = np.r_[i,j],np.r_[j,i],np.vstack([delta,-delta]),np.tile(r,2)
    ids = (i < j) & (abs(r - rc) < 1e-8)
    pairs = sorted(set(zip(i[ids], j[ids])))
    assert [(a + 1, b + 1) for a, b in pairs] == sorted(
        tuple(pair) for pair in info["contact_ids"]
    )
    for a, b in pairs:
        d = delta[ids & (i == a) & (j == b)][0] * structure.selective_mask[a]
        unit = d / np.linalg.norm(d)
        for sign in (-1, 1):
            trial = structure.copy()
            pos = xyz.copy()
            pos[a] -= sign * 5e-7 * unit
            pos[b] += sign * 5e-7 * unit
            trial.cartesian_coords = pos
            yield trial, a, b, unit, sign


def main():
    """Run the same-coordinate and one-sided comparisons in metal units."""
    if not __debug__:
        raise RuntimeError("Assertions are required")
    model, root = map(Path, sys.argv[1:3])
    model = model.resolve()
    directories = sys.argv[3:] or ["adhesion", "segregation", "tight", "long"]
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    lmp = lammps(cmdargs=["-screen", "none", "-log", "none"])
    potential = EAMPotential(model)
    print("LAMMPS", lmp.version(), "model", digest)
    rows = []
    for name, path, row, tol in cases(root, directories):
        structure = Structure.from_file(path, backend="native")
        check = row.get("relaxation")
        expected = row.get("energy_ev", row.get("single_ev"))
        energy, force, _ = potential.compute(structure)
        mask = structure.selective_mask
        raw = float(np.linalg.norm(force * mask, axis=1).max())
        assert abs(energy - expected) < 1e-8
        if check:
            assert abs(raw - check["raw_fmax_ev_a"]) < 1e-8
            assert max(check["outside_ev_a"]) < 0 < min(check["inside_ev_a"])
            assert check["tangent_fmax_ev_a"] <= tol
        else:
            assert raw <= tol
        ref = single(lmp, model, structure)[0]
        for trial, a, b, unit, sign in [
            (structure, None, None, None, 0),
            *probes(structure, check),
        ]:
            e, f, _ = potential.compute(trial)
            g, h = single(lmp, model, trial)
            de, df = abs(e - g), float(abs(f - h).max())
            assert de < 1e-8 and df < 1e-8, (name, path, de, df)
            left = right = None
            if sign:
                left = float((f[b] - f[a]) @ unit / 2)
                right = float((h[b] - h[a]) @ unit / 2)
                assert sign * left < 0 and sign * right < 0
                assert e > energy and g > ref
            rows.append(
                dict(
                    run=name,
                    file=path.name,
                    pair=f"{a+1}-{b+1}" if sign else "",
                    delta_a=sign * 1e-6,
                    canvas_ev=e,
                    lammps_ev=g,
                    error_ev=de,
                    max_component_error_ev_a=df,
                    canvas_mobile_fmax_ev_a=float(
                        np.linalg.norm(f * mask, axis=1).max()
                    ),
                    lammps_mobile_fmax_ev_a=float(
                        np.linalg.norm(h * mask, axis=1).max()
                    ),
                    canvas_radial_ev_a=left,
                    lammps_radial_ev_a=right,
                    canvas_rise_ev=e - energy,
                    lammps_rise_ev=g - ref,
                )
            )
    lmp.close()
    with (root / "singlepoints.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("files", sum(r["delta_a"] == 0 for r in rows), "points", len(rows))
    for key in ("error_ev", "max_component_error_ev_a"):
        print(key, max(r[key] for r in rows))


if __name__ == "__main__":
    main()
