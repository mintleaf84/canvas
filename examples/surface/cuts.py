"""Independent static checks of binary and diamond cuts with LAMMPS."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "regression"))
from reference_cells import bulk, surface
import numpy as np

from canvas import Structure, SurfaceEngine
from canvas.potentials.lennard_jones import LennardJonesPotential
from canvas.surface.builder import slabs
from canvas.surface.termination import terminations
from reference import Reference


def check(name, atoms, hkl, n, out, ref):
    """Use shifted LJ solely to detect geometry, count or sign errors."""
    cell = atoms.cell.array
    host = Structure._from_native(
        lattice=cell,
        elements=atoms.get_chemical_symbols(),
        frac_coords=atoms.get_scaled_positions(),
    )
    base = ref.run(cell, atoms.positions, True)["energy"]
    mu = (
        {}
        if name == "Si"
        else {"Na": base / len(atoms) - 0.1, "Cl": base / len(atoms) + 0.1}
    )
    root = out / f"{name}_{''.join(map(str,hkl))}_{n}"
    result = SurfaceEngine(
        host,
        LennardJonesPotential(0.001, 3.2, 9.0),
        miller_index=hkl,
        layers=n,
        relax_atoms=False,
        chemical_potentials=mu,
        output_prefix=str(root / "sample"),
    ).run()
    cuts = list(terminations(slabs(host, hkl, n, 15.0)))
    assert len(cuts) == len(result.rows)
    if name == "NaCl" and hkl == [1, 1, 1]:
        assert len(cuts) == (2 if n % 2 else 1)
        assert all(r["symmetric"] == bool(n % 2) for r in result.rows)
    reference_slab = surface(atoms, hkl, 1, vacuum=7.5)
    planes = len(np.unique(reference_slab.positions[:, 2].round(6)))
    match = None
    if n % planes == 0:
        other = surface(atoms, hkl, n // planes, vacuum=7.5)
        match = ref.run(other.cell.array, other.positions)["energy"]
        assert min(abs(r["initial_ev"] - match) for r in result.rows) < 1e-7
    records = []
    for cut, r in zip(cuts, result.rows):
        slab = cut[0]
        energy = ref.run(slab.lattice, slab.cartesian_coords)["energy"]
        bulk_ref = sum(mu.get(x, base / len(atoms)) for x in slab.elements)
        area = np.linalg.det(slab.lattice[:2, :2])
        excess = 16.02176634 * (energy - bulk_ref) / area
        error = abs(excess - r["excess_sum_j_m2"])
        records.append(
            dict(
                termination=r["termination"],
                lammps_ev=energy,
                lammps_sum=excess,
                canvas_sum=r["excess_sum_j_m2"],
                error=error,
                reference_lammps_ev=match,
                passed=bool(error < 1e-6),
            )
        )
    (root / "comparison.json").write_text(json.dumps(records, indent=2))
    print("COMPARE", name, hkl, n, len(records), flush=True)
    assert all(r["passed"] for r in records)


if __name__ == "__main__":
    out = Path(sys.argv[1]) / "cuts"
    out.mkdir(parents=True, exist_ok=True)
    ref = Reference(out)
    ref.model()
    for name, phase, a in [("Si", "diamond", 5.43), ("NaCl", "rocksalt", 5.64)]:
        atoms = bulk(name, phase, a=a, cubic=True)
        for hkl in [[1, 0, 0], [1, 1, 1], [2, 1, 0]]:
            check(name, atoms, hkl, 8, out, ref)
        if name == "NaCl":
            check(name, atoms, [1, 1, 1], 9, out, ref)
