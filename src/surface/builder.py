"""Primitive integer plane bases and finite slabs in a Cartesian surface frame."""

from copy import deepcopy
from math import gcd

import numpy as np

from canvas.core.structure import Structure


def bezout(a, b):
    """Return x,y with ax+by=gcd(a,b)."""
    if b == 0:
        return (1 if a >= 0 else -1), 0
    x, y = bezout(b, a % b)
    return y, x - (a // b) * y


def plane_basis(lattice, hkl):
    """Build integer rows u,v,w with cross(u,v)=hkl and hkl.w=1."""
    if len(hkl) != 3 or not any(hkl):
        raise ValueError("Expected a nonzero Miller vector")
    h, k, l = np.asarray(hkl, int) // gcd(*hkl)
    g = gcd(h, k)
    if not g:
        u, v, w = np.diag([1, l, l])
    else:
        a, b = bezout(h, k)
        c, d = bezout(g, l)
        u = np.array([k // g, -h // g, 0])
        v = np.array([a * l, b * l, -g])
        w = np.array([a * c, b * c, d])
    while True:
        x, y = np.array([u, v]) @ lattice
        if y @ y < x @ x - 1e-12:
            u, v = v, -u
            continue
        m = int(np.rint((x @ y) / (x @ x)))
        if abs(x @ y) <= 0.5 * (x @ x) + 1e-12:
            break
        v = v - m * u
    return np.array([u, v, w])


def subset(source, indices, lattice, xyz, rotation=None):
    """Preserve atom metadata while changing frame and opening the normal."""
    indices = np.asarray(indices, int)
    mask = source.selective_mask[indices]
    if rotation is not None and not mask.all():
        raise ValueError("Remove bulk Cartesian constraints and use fixed_layers")
    frac = xyz @ np.linalg.inv(lattice)
    frac[:, :2] %= 1
    frac[:, :2][frac[:, :2] >= 1 - 1e-12] = 0
    slab = Structure._from_native(
        lattice=lattice.copy(),
        frac_coords=frac,
        elements=[source.elements[i] for i in indices],
        pbc_dimension=2,
        selective_mask=mask.copy(),
        comment=source.comment,
    )
    slab.info = deepcopy(source.info)
    for key, values in source.site_properties.items():
        if key in ("velocities", "forces", "fixed_atoms"):
            continue
        data = values[indices]
        if key == "workflow_atom_id" and len(set(indices)) != len(indices):
            data = [f"{x}@{i+1}" for i, x in enumerate(data)]
        slab.add_site_property(key, data)
    if getattr(source, "velocities", None) is not None:
        vel = source.velocities[indices]
        slab.velocities = vel if rotation is None else vel @ rotation
    return slab


def slabs(host, hkl, layers, vacuum):
    """Yield each possible start plane and the next layers-1 occupied planes."""
    if not all(host.pbc) or np.linalg.det(host.lattice) <= 0:
        raise ValueError("Use a right-handed periodic bulk crystal")
    basis = plane_basis(host.lattice, hkl)
    a, b, c = basis @ host.lattice
    x = a / np.linalg.norm(a)
    z = np.cross(a, b)
    z /= np.linalg.norm(z)
    rotation = np.column_stack([x, np.cross(z, x), z])
    cell = np.array([a, b, c]) @ rotation
    cell[np.abs(cell) < 1e-12] = 0
    frac = (host.frac_coords @ np.linalg.inv(basis)) % 1
    frac[frac[:, 2] >= 1 - 1e-9, 2] = 0
    order = np.argsort(frac[:, 2], kind="stable")
    planes = np.split(
        order, np.where(np.diff(frac[order, 2]) * cell[2, 2] > 1e-6)[0] + 1
    )
    for first in range(len(planes)):
        ids = []
        xyz = []
        for n in range(first, first + layers):
            period, index = divmod(n, len(planes))
            group = planes[index]
            ids.extend(group)
            xyz.extend(frac[group] @ cell + period * cell[2])
        xyz = np.asarray(xyz)
        xyz[:, 2] += vacuum / 2 - xyz[:, 2].min()
        lattice = cell.copy()
        lattice[2] = [0, 0, np.ptp(xyz[:, 2]) + vacuum]
        yield subset(host, ids, lattice, xyz, rotation), list(map(int, ids)), rotation
