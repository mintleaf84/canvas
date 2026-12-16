"""Diamond Si with a common Stillinger-Weber force oracle for both solvers."""

from hashlib import sha256
from pathlib import Path

import lammps
import numpy as np
from phono3py import Phono3py
from phonopy.structure.atoms import PhonopyAtoms

from canvas import Structure
from canvas.anharmonic import AnharmonicEngine
from canvas.phonon.displacement import DisplacementRunner

CELL = (1 - np.eye(3)) * (5.431 / 2)
BASIS = [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]
SI = Structure(CELL, ["Si", "Si"], BASIS)
MODEL = Path(lammps.__file__).parent / "share/lammps/potentials/Si.sw"


def reference(n):
    """Keep the input primitive basis and resolve every mesh point."""
    atoms = PhonopyAtoms(
        symbols=SI.elements, cell=CELL, scaled_positions=BASIS, masses=SI.masses
    )
    return Phono3py(
        atoms,
        [n] * 3,
        primitive_matrix=np.eye(3),
        cutoff_frequency=0.05,
        is_mesh_symmetry=False,
    )


class Silicon:
    """Rotate Cartesian positions into the restricted LAMMPS triclinic box."""

    ifc3_space_group = True

    def __init__(self, n):
        self.model_path = MODEL
        self.count = 0
        self.engine = lammps.lammps(cmdargs=["-screen", "none", "-log", "none"])
        self.lattice = n * CELL
        box = np.linalg.cholesky(self.lattice @ self.lattice.T)
        self.rotation = np.linalg.solve(self.lattice, box)
        lengths = " ".join(f"0 {v}" for v in box.diagonal())
        tilt = f"{box[1, 0]} {box[2, 0]} {box[2, 1]}"
        self.engine.commands_string(f"""units metal
atom_style atomic
atom_modify map array sort 0 0
boundary p p p
box tilt large
region cell prism {lengths} {tilt} units box
create_box 1 cell
mass 1 {SI.masses[0]}
pair_style sw
pair_coeff * * "{MODEL}" Si
""")

    def forces(self, xyz):
        """Evaluate all forces without changing the supplied structure."""
        n = len(xyz)
        if self.count:
            self.engine.command("delete_atoms group all")
        self.count += 1
        frac = (xyz @ np.linalg.inv(self.lattice) + 0.037) % 1
        points = frac @ self.lattice @ self.rotation
        if (
            self.engine.create_atoms(
                n, list(range(1, n + 1)), [1] * n, points.ravel().tolist()
            )
            != n
        ):
            raise ValueError("Lost Si atoms")
        self.engine.command("run 0 post no")
        f = np.ctypeslib.as_array(self.engine.gather_atoms("f", 1, 3)).reshape(n, 3)
        return f @ self.rotation.T

    def compute(self, struct, **kwargs):
        """Return forces and potential energy for a fixed-cell displacement."""
        np.testing.assert_allclose(struct.lattice, self.lattice, atol=1e-10)
        f = self.forces(struct.cartesian_coords)
        return self.engine.get_thermo("pe"), f, None


def extract(n, h, out):
    """Solve independently and store tensors in phono3py supercell order."""
    out.mkdir(parents=True, exist_ok=False)
    pot = Silicon(n)
    print(
        "LAMMPS", pot.engine.version(), "Si.sw", sha256(MODEL.read_bytes()).hexdigest()
    )
    engine = AnharmonicEngine(
        SI,
        pot,
        auto_relax=False,
        calculate_scattering=False,
        supercell_matrix=[n] * 3,
        pair_cutoff=2.6,
        disp_step=h,
        asr_mode="iterative",
        asr_tol=1e-10,
        asr_iters=50,
        checkpoint_interval=9999,
        print_interval=500,
        checkpoint_file=str(out / "third.json"),
    )
    third, pre, post = engine.extract_ifc3()
    second = DisplacementRunner(
        SI, pot, [n] * 3, h, checkpoint_file=str(out / "second.json")
    ).run()
    print("CANVAS evaluations", pot.count, pre, post)
    count = pot.count
    p = reference(n)
    p.generate_displacements(distance=h, is_plusminus=True, is_diagonal=False)
    p.forces = np.array(
        [pot.forces(s.positions) for s in p.supercells_with_displacements]
    )
    p.produce_fc3(fc_calculator="traditional", is_compact_fc=True)
    print("phono3py evaluations", pot.count - count)
    pot.engine.close()
    p.symmetrize_fc3()
    p.symmetrize_fc2()
    delta = p.supercell.scaled_positions[:, None] - (
        engine.supercell.cartesian_coords @ np.linalg.inv(p.supercell.cell)
    )
    dist = np.linalg.norm((delta - np.rint(delta)) @ p.supercell.cell, axis=-1)
    ids = dist.argmin(axis=1)
    if len(set(ids)) != len(ids) or dist.min(axis=1).max() > 1e-8:
        raise ValueError("Invalid cell alignment")
    np.testing.assert_allclose(
        second.supercell.cartesian_coords, engine.supercell.cartesian_coords
    )
    a = second.ifc.transpose(0, 2, 1, 3)[:, ids]
    b = third.transpose(0, 2, 4, 1, 3, 5)[:, ids][:, :, ids]
    print("fc shapes", a.shape, b.shape, p.fc2.shape, p.fc3.shape)
    for name, c, r in (("fc2", a, p.fc2), ("fc3", b, p.fc3)):
        print(
            name,
            "max",
            abs(c).max(),
            abs(r).max(),
            "error",
            abs(c - r).max(),
            "relative",
            np.linalg.norm(c - r) / np.linalg.norm(r),
        )
    np.savez_compressed(
        out / "ifcs.npz",
        c2=a,
        c3=b,
        p2=p.fc2,
        p3=p.fc3,
        pre=pre,
        post=post,
        ids=ids,
        step=h,
        n=n,
    )


if __name__ == "__main__":
    import sys

    extract(int(sys.argv[1]), float(sys.argv[2]), Path(sys.argv[3]))
