"""Independent LAMMPS minimizations and Wulff plane-triple intersection."""

from itertools import combinations, permutations, product

import numpy as np
from scipy.spatial import ConvexHull
from lammps import lammps


class Reference:
    """Use an independent metal-units LAMMPS instance with explicit PBC."""

    def __init__(self, folder):
        self.lmp = lammps(
            cmdargs=["-screen", "none", "-log", str(folder / "lammps.log")]
        )
        self.commands = ""

    def model(self, path=None):
        if path is None:
            self.commands = (
                "pair_style lj/cut 9.0\npair_coeff * * 0.001 3.2\npair_modify shift yes"
            )
            return
        style = {".alloy": "eam/alloy", ".fs": "eam/fs", ".eam": "eam"}[path.suffix]
        symbol = "" if style == "eam" else " " + path.name[:2]
        self.commands = f'pair_style {style}\npair_coeff * * "{path}"{symbol}'

    def run(self, cell, xyz, periodic=False, relax=False, fixed=()):
        l = self.lmp
        x, y, z = np.diag(cell)
        assert np.allclose(np.triu(cell, 1), 0) and np.allclose(cell[2, :2], 0)
        l.commands_string(f"""clear
units metal
atom_style atomic
atom_modify map array
boundary p p {'p' if periodic else 'f'}
region box prism 0 {x} 0 {y} 0 {z} {cell[1,0]} 0 0 units box
create_box 1 box
mass 1 1
{self.commands}
neighbor 0.4 bin
neigh_modify every 1 delay 0 check yes
thermo_style custom step pe fmax pxx pyy pxy
thermo 100
""")
        n = len(xyz)
        assert l.create_atoms(n, None, [1] * n, np.asarray(xyz).ravel().tolist()) == n
        if len(fixed):
            l.command("group bottom id " + " ".join(str(i + 1) for i in fixed))
            l.command("fix hold bottom setforce 0 0 0")
        l.command("run 0")
        initial = l.get_thermo("pe")
        if relax:
            l.commands_string("min_style cg\nminimize 0 1e-8 2000 20000")
        force = np.array(l.gather_atoms("f", 1, 3)).reshape(n, 3)
        coords = np.array(l.gather_atoms("x", 1, 3)).reshape(n, 3)
        xx, yy, xy = [l.get_thermo(k) for k in ("pxx", "pyy", "pxy")]
        return dict(
            initial=initial,
            energy=l.get_thermo("pe"),
            stress=-1e-4 * np.array([[xx, xy], [xy, yy]]),
            fmax=l.get_thermo("fmax"),
            forces=force,
            xyz=coords,
        )


def fractions(gammas):
    """Enumerate all triples of cubic supporting planes, then triangulate."""
    normals = []
    values = []
    labels = []
    for index, (hkl, gamma) in enumerate(gammas):
        for perm in sorted(set(permutations(hkl))):
            for h in sorted(
                set(tuple(np.array(perm) * s) for s in product([-1, 1], repeat=3))
            ):
                normals.append(h / np.linalg.norm(h))
                values.append(gamma)
                labels.append(index)
    normals = np.array(normals)
    values = np.array(values)
    vertices = []
    for ids in combinations(range(len(values)), 3):
        mat = normals[list(ids)]
        if abs(np.linalg.det(mat)) < 1e-9:
            continue
        v = np.linalg.solve(mat, values[list(ids)])
        if (normals @ v <= values + 1e-9).all():
            vertices.append(v)
    vertices = np.unique(np.round(vertices, 10), axis=0)
    areas = np.zeros(len(gammas))
    for face in ConvexHull(vertices).simplices:
        a, b, c = vertices[face]
        index = np.argmin(values - normals @ ((a + b + c) / 3))
        areas[labels[index]] += np.linalg.norm(np.cross(b - a, c - a)) / 2
    return areas / areas.sum()
