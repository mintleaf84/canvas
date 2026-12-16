"""Independent tabulated crystal bases for small reference calculations."""

from itertools import product

import numpy as np

from canvas.geometry.io.frames import Frame


def bulk(name, phase, a, c=None, cubic=False):
    """Construct conventional or primitive cells from explicit fractional sites."""
    cell = np.eye(3) * a
    sites = np.zeros((1, 3))
    species = [name]
    if phase == "hcp":
        cell = np.array(
            [
                [a, 0, 0],
                [-a / 2, np.sqrt(3) * a / 2, 0],
                [0, 0, c or a * np.sqrt(8 / 3)],
            ]
        )
        sites = np.array([[0, 0, 0], [1 / 3, 2 / 3, 0.5]])
        species *= 2
    elif phase in ("bcc", "cesiumchloride"):
        if cubic or phase == "cesiumchloride":
            sites = np.array([[0, 0, 0], [0.5, 0.5, 0.5]])
            species = ["Ni", "Al"] if name == "NiAl" else species * 2
        else:
            cell = (np.ones((3, 3)) / 2 - np.eye(3)) * a
    elif phase in ("fcc", "diamond", "rocksalt"):
        basis = (np.ones((3, 3)) - np.eye(3)) / 2
        if cubic:
            sites = np.vstack((sites, basis))
        else:
            cell = basis * a
        species *= len(sites)
        if phase in ("diamond", "rocksalt"):
            offset = 0.25 if phase == "diamond" else [0.5, 0, 0]
            sites = np.stack([sites, (sites + offset) % 1], axis=1).reshape(-1, 3)
            species = (["Na", "Cl"] if name == "NaCl" else [name, name]) * (
                len(sites) // 2
            )
    else:
        raise ValueError(phase)
    return Frame(species, sites @ cell, cell, True)


def make_supercell(atoms, matrix):
    """Enumerate integer translations in a half-open parallelepiped."""
    m = np.array(matrix, int)
    if m.ndim == 1:
        m = np.diag(m)
    corners = np.array(list(product((0, 1), repeat=3))) @ m
    bounds = [range(lo, hi + 1) for lo, hi in zip(corners.min(0), corners.max(0))]
    translations = np.array(list(product(*bounds))) @ np.linalg.inv(m)
    inside = np.all((translations >= -1e-10) & (translations < 1 - 1e-10), axis=1)
    translations = translations[inside]
    assert len(translations) == round(abs(np.linalg.det(m)))
    cell = m @ atoms.cell
    xyz = atoms.positions + (translations @ cell)[:, None, :]
    frac = xyz.reshape(-1, 3) @ np.linalg.inv(cell)
    frac -= np.floor(frac + 1e-10)
    return Frame(atoms.symbols * len(translations), frac @ cell, cell, True)


def center_slab(frame, vacuum):
    z = frame.positions[:, 2]
    z += vacuum - z.min()
    frame.cell[2, 2] = z.max() + vacuum
    frame.set_pbc([True, True, False])
    return frame


def surface(atoms, hkl, layers, vacuum):
    """Use a unimodular cubic cut with two vectors normal to hkl."""
    h = np.array(hkl)
    grid = np.array(list(product(range(-2, 3), repeat=3)))
    grid = grid[np.argsort(np.sum(grid**2, axis=1), kind="stable")]
    plane = grid[grid @ h == 0]
    u, v = next(
        (u, v) for u in plane for v in plane if np.array_equal(np.cross(u, v), h)
    )
    w = grid[grid @ h == 1][0]
    slab = make_supercell(atoms, [u, v, w * layers])
    basis, axes = slab.cell.standard_form()
    slab.positions[:] = slab.positions @ axes.T
    basis[2, :2] = 0
    slab.set_cell(basis)
    frac = slab.get_scaled_positions(False)
    slab.set_scaled_positions(frac - np.floor(frac + 1e-10))
    return center_slab(slab, vacuum)
