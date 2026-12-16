"""Slab orientation, coherently strained blocks and rigid in-plane translations."""

from collections import Counter
from itertools import islice

import numpy as np

from canvas.core.builder import StructureBuilder
from canvas.core.structure import Structure
from canvas.interface.matching import match_lattices, rotation
from canvas.surface.builder import slabs


def prepare(host, side, p):
    """Cut bulk cells or retain the complete open sheet in adhesion mode."""
    if not host.selective_mask.all():
        raise ValueError("Use unconstrained inputs for the interface calculation")
    if host.site_properties or getattr(host, "velocities", None) is not None:
        raise ValueError("Use static geometry without extra per-atom fields")
    if tuple(host.pbc) == (True, True, False):
        if p["interface_type"] != "adhesion" or not np.allclose(host.lattice[:2, 2], 0):
            raise ValueError("Open sheets require adhesion and an xy plane")
        coords = host.cartesian_coords.copy()
        coords[:, 2] += p["vacuum"] / 2 - coords[:, 2].min()
        cell = host.lattice.copy()
        cell[2] = [0, 0, np.ptp(coords[:, 2]) + p["vacuum"]]
        sheet = Structure._from_native(
            lattice=cell,
            frac_coords=coords @ np.linalg.inv(cell),
            elements=list(host.elements),
            pbc_dimension=2,
        )
        return sheet, list(range(host.num_atoms)), np.eye(3)
    options = slabs(host, p[side + "_miller"], p[side + "_layers"], p["vacuum"])
    cut = next(islice(options, p[side + "_cut"] - 1, None), None)
    if cut is None:
        raise ValueError(f"Unavailable {side} start plane")
    return cut


def transform(host, linear):
    """Transform every lattice row and retain fractional coordinates."""
    return Structure._from_native(
        lattice=host.lattice @ linear,
        frac_coords=host.frac_coords.copy(),
        elements=list(host.elements),
        pbc_dimension=host.pbc_dimension,
    )


def build_blocks(lower, upper, p):
    """Return coherent sheets and bulk references transformed in the same frame."""
    cuts = [prepare(lower, "lower", p), prepare(upper, "upper", p)]
    a, b = [cut[0].lattice[:2, :2] for cut in cuts]
    limit = 0.0 if p["interface_type"] == "grain_boundary" else p["max_strain"]
    m, n, f, strain = match_lattices(
        a, b, p["twist_angle"], p["max_area_multiple"], limit
    )
    common = m @ a
    align = rotation(-np.degrees(np.arctan2(*common[0, ::-1])))
    blocks = []
    refs = []
    maps = []
    for host, cut, matrix, op in zip(
        (lower, upper), cuts, (m, n), (align, rotation(p["twist_angle"]) @ f @ align)
    ):
        slab, indices, frame = cut
        repeat = np.eye(3, dtype=int)
        repeat[:2, :2] = matrix
        expanded, origins, _ = StructureBuilder.make_supercell(slab, repeat)
        linear = np.eye(3)
        linear[:2, :2] = op
        block = transform(expanded, linear)
        blocks.append(block)
        maps.append([indices[i] + 1 for i in origins])
        if p["interface_type"] != "adhesion":
            counts = Counter(block.elements)
            if any(
                counts[k] * host.num_atoms != v * block.num_atoms
                for k, v in Counter(host.elements).items()
            ):
                raise ValueError("Periodic interfaces require stoichiometric blocks")
            refs.append(transform(host, frame @ linear))
    if not np.allclose(blocks[0].lattice[:2], blocks[1].lattice[:2], atol=1e-8, rtol=0):
        raise ValueError("Inconsistent matched lattice")
    info = dict(
        lower_matrix=m.tolist(),
        upper_matrix=n.tolist(),
        strain_tensor=(f - np.eye(2)).tolist(),
        upper_principal_strains=strain.tolist(),
        twist_deg=p["twist_angle"],
        origins=maps,
        common_vectors=blocks[0].lattice[:2].tolist(),
    )
    return blocks, refs, info


def stack(blocks, shift, gap, vacuum, periodic):
    """Create one open contact or two periodic contacts with equal initial gaps."""
    lower, upper = blocks
    cell = lower.lattice.copy()
    bottom, top = [s.cartesian_coords.copy() for s in blocks]
    bottom[:, 2] += (gap if periodic else vacuum) / 2 - bottom[:, 2].min()
    top[:, 2] += bottom[:, 2].max() + gap - top[:, 2].min()
    top += shift @ cell[:2]
    cell[2] = [0, 0, top[:, 2].max() + (gap if periodic else vacuum) / 2]
    frac = np.vstack([bottom, top]) @ np.linalg.inv(cell)
    frac[:, :2] %= 1
    return Structure._from_native(
        lattice=cell,
        frac_coords=frac,
        elements=list(lower.elements) + list(upper.elements),
        pbc_dimension=3 if periodic else 2,
    )
