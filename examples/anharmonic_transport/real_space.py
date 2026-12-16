"""Compare independent, full and symmetry-reduced IFC2 and IFC3 extractions."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from canvas.core.neighborlist import half_neighbors
from phono3py import Phono3py
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms

from canvas import Structure
from canvas.anharmonic import AnharmonicEngine
from canvas.core.builder import StructureBuilder
from canvas.potentials.lennard_jones import LennardJonesPotential


def hexagonal(a, c):
    """Return a conventional right-handed hexagonal lattice in Angstrom."""
    return np.array([[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, c]])


def cases():
    """Return the primitive cell, repeats and the equilibrium pair range."""
    cubic = (1 - np.eye(3)) * 2.7155
    basis = [[0, 0, 0], [0.25] * 3]
    bulk = [3] * 3
    sheet = [3, 3, 1]
    slab = (True, True, False)
    hcp = [[0, 0, 0], [2 / 3, 1 / 3, 0.5]]
    wurtzite = hcp + [[0, 0, 0.382], [2 / 3, 1 / 3, 0.882]]
    sulphur = [[1 / 3, 2 / 3, 0.5 + t] for t in (-0.078, 0.078)]
    return {
        "Si": (Structure(cubic, ["Si"] * 2, basis), bulk, 2.6),
        "Ar": (Structure((1 - np.eye(3)) * 2.65, ["Ar"], [[0] * 3]), bulk, 4.0),
        "Mg": (Structure(hexagonal(3.21, 5.21), ["Mg"] * 2, hcp), bulk, 3.3),
        "ZnO": (
            Structure(hexagonal(3.25, 5.21), ["Zn"] * 2 + ["O"] * 2, wurtzite),
            bulk,
            2.2,
        ),
        "graphene": (
            Structure(
                hexagonal(2.46, 20),
                ["C"] * 2,
                [[0, 0, 0.5], [1 / 3, 2 / 3, 0.5]],
                pbc=slab,
            ),
            sheet,
            1.6,
        ),
        "MoS2": (
            Structure(
                hexagonal(3.16, 20), ["Mo", "S", "S"], [[0, 0, 0.5]] + sulphur, pbc=slab
            ),
            sheet,
            2.6,
        ),
        "distorted": (
            Structure(
                cubic @ [[1.02, 0.01, 0], [0, 0.97, 0.02], [0.015, 0, 1.03]],
                ["Si"] * 2,
                [[0, 0, 0], [0.242, 0.26, 0.254]],
            ),
            bulk,
            2.6,
        ),
    }


class Polynomial:
    """A covariant cubic test potential on the fixed nearest-neighbor graph.

    The bond energy in eV for relative displacement d in Angstrom and
    longitudinal component l is |d|^2/2 + 2*l^2 + l^3 + l*|d|^2. This is a numerical
    fixture and makes no claims about the properties of real materials.
    """

    ifc3_space_group = True
    checkpoint_fingerprint = "polynomial-2"

    def __init__(self, cell, positions, pbc, cutoff):
        self.equilibrium = np.asarray(positions)
        self.inv_cell = np.linalg.inv(cell)
        self.cell = cell
        self.pbc = np.asarray(pbc, dtype=bool)
        i,j,_,vectors,_ = half_neighbors(positions,cell,pbc,cutoff)
        self.i,self.j = np.r_[i,j],np.r_[j,i]
        vectors = np.vstack([vectors,-vectors])
        self.axis = vectors / np.linalg.norm(vectors, axis=1)[:, None]

    def forces(self, positions):
        """Handle independent wrapping of displaced atoms at periodic faces."""
        u = (positions - self.equilibrium) @ self.inv_cell
        u[:, self.pbc] -= np.rint(u[:, self.pbc])
        d = (u[self.j] - u[self.i]) @ self.cell
        projection = (d * self.axis).sum(axis=1, keepdims=True)
        f = np.zeros_like(self.equilibrium)
        longitudinal = (4 + 3 * projection) * projection + (d * d).sum(
            axis=1, keepdims=True
        )
        np.add.at(f, self.i, (1 + 2 * projection) * d + longitudinal * self.axis)
        return f

    def compute(self, structure, **kwargs):
        """Return the force array required for finite displacements."""
        return 0.0, self.forces(structure.cartesian_coords), None


def reference(s, repeats):
    """Use a matching primitive basis and masses, with a full reciprocal grid."""
    return Phono3py(
        PhonopyAtoms(
            symbols=s.elements,
            cell=s.lattice,
            scaled_positions=s.frac_coords,
            masses=s.masses,
        ),
        repeats,
        primitive_matrix=np.eye(3),
        cutoff_frequency=0.05,
        is_mesh_symmetry=False,
    )


def calculate(name, folder):
    """Generate all three force-constant sets and save atom-aligned arrays."""
    folder.mkdir(parents=True, exist_ok=True)
    s, repeats, cutoff = cases()[name]
    cell, _, _ = StructureBuilder.make_supercell(s, np.diag(repeats))
    actual = name in ("Ar", "Si")
    h = 0.0025 if actual else 0.01
    if name == "Si":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "anharmonic_si"))
        from si import Silicon

        pot = Silicon(3)
        forces = pot.forces
    elif name == "Ar":
        pot = LennardJonesPotential(cutoff=4.5)

        def forces(xyz):
            form = Structure(
                cell.lattice, cell.elements, xyz, coords_are_cartesian=True
            )
            return pot.compute(form)[1]
    else:
        pot = Polynomial(cell.lattice, cell.cartesian_coords, s.pbc, cutoff)
    p = reference(s, repeats)
    ph = Phonopy(p.unitcell, repeats, primitive_matrix=np.eye(3))
    np.testing.assert_allclose(ph.supercell.positions, p.supercell.positions)
    delta = p.supercell.scaled_positions[:, None] - cell.frac_coords
    delta[..., s.pbc] -= np.rint(delta[..., s.pbc])
    dist = np.linalg.norm(delta @ cell.lattice, axis=-1)
    ids = dist.argmin(axis=1)
    assert len(set(ids)) == cell.num_atoms and dist.min(axis=1).max() < 1e-8
    assert np.array_equal(np.array(cell.elements)[ids], p.supercell.symbols)

    summary = {}
    arrays = dict(ids=ids)
    for mode in ["full", "reduced"]:
        engine = AnharmonicEngine(
            s,
            pot,
            auto_relax=False,
            supercell_matrix=repeats,
            pair_cutoff=cutoff,
            disp_step=h,
            ifc2_disp=h,
            asr_mode="iterative",
            asr_tol=1e-10,
            asr_iters=50,
            checkpoint_interval=99999,
            print_interval=500,
            checkpoint_file=str(folder / (mode + ".json")),
            displacement_symmetry=mode == "reduced",
            symmetry_check=mode == "reduced",
        )
        if name == "Si":
            start_count = pot.count
        start = perf_counter()
        third, pre, post = engine.extract_ifc3()
        second = engine._ensure_harmonic_fc2()
        probes = engine.ifc2_probes + engine.ifc3_probes
        total = 1 + probes + engine.ifc2_evaluations + engine.ifc3_evaluations
        if name == "Si":
            assert pot.count - start_count == total
        summary[mode] = dict(
            probes=probes,
            total_calls=total,
            seconds=perf_counter() - start,
            calls2=engine.ifc2_evaluations,
            calls3=engine.ifc3_evaluations,
            before=pre,
            after=post,
        )
        arrays[mode + "2"] = second.ifc.transpose(0, 2, 1, 3)[:, ids]
        arrays[mode + "3"] = third.transpose(0, 2, 4, 1, 3, 5)[:, ids][:, :, ids]

    if not actual:
        forces = Polynomial(
            p.supercell.cell, p.supercell.positions, s.pbc, cutoff
        ).forces
    start = perf_counter()
    p.generate_displacements(distance=h, is_plusminus=True, is_diagonal=False)
    p.forces = np.array([forces(a.positions) for a in p.supercells_with_displacements])
    p.produce_fc3(fc_calculator="traditional", is_compact_fc=True)
    p.symmetrize_fc3()
    ph.generate_displacements(distance=h, is_plusminus=True, is_diagonal=False)
    ph.forces = np.array(
        [forces(a.positions) for a in ph.supercells_with_displacements]
    )
    ph.produce_force_constants(calculate_full_force_constants=False)
    ph.symmetrize_force_constants()
    if name == "Si":
        pot.engine.close()
    summary["external"] = dict(
        seconds=perf_counter() - start, calls2=len(ph.forces), calls3=len(p.forces)
    )
    arrays["ref2"] = ph.force_constants
    arrays["ref3"] = p.fc3
    np.savez_compressed(folder / "ifcs.npz", **arrays)
    for order in "23":
        a, b, c = [arrays[k + order] for k in ["full", "reduced", "ref"]]
        summary["fc" + order] = dict(
            peaks=[abs(x).max() for x in [a, b, c]],
            absolute=abs(a - b).max(),
            relative=np.linalg.norm(a - b) / np.linalg.norm(a),
            external=np.linalg.norm(b - c) / np.linalg.norm(c),
        )
    print(name, json.dumps(summary), flush=True)
    (folder / "checks.json").write_text(json.dumps(summary, indent=2) + "\n")
    for key in ["fc2", "fc3"]:
        entry = summary[key]
        assert min(entry["absolute"], entry["relative"]) < 1e-8
        assert entry["external"] < 5e-5


if __name__ == "__main__":
    for system in sys.argv[2:] or cases():
        calculate(system, Path(sys.argv[1]).resolve() / system)
