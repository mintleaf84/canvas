"""Species-aware slab equivalence, including face reversal."""

import numpy as np
import spglib


def equivalent(a, b, flip=False, tolerance=1e-5):
    """Check a full planar isometry and a bijective atomic correspondence."""
    if sorted(a.elements) != sorted(b.elements) or not np.allclose(
        a.lattice, b.lattice
    ):
        return False
    cell = a.lattice
    rotations = spglib.get_symmetry((cell, [[0.0, 0.0, 0.0]], [1]))["rotations"]
    sign = -1 if flip else 1
    for rot in rotations:
        if rot[2, 2] != sign or np.any(rot[2, :2]) or np.any(rot[:2, 2]):
            continue
        points = a.frac_coords @ rot.T
        if flip:
            points[:, 2] += 1
        for j, symbol in enumerate(b.elements):
            if symbol != a.elements[0]:
                continue
            shift = b.frac_coords[j] - points[0]
            if abs(shift[2]) * cell[2, 2] > tolerance:
                continue
            shift[2] = 0
            delta = points[:, None] + shift - b.frac_coords
            delta[:, :, :2] -= np.rint(delta[:, :, :2])
            dist = np.linalg.norm(delta @ cell, axis=-1)
            match = (dist < tolerance) & (
                np.array(a.elements)[:, None] == np.array(b.elements)
            )
            if (match.sum(0) == 1).all() and (match.sum(1) == 1).all():
                return True
    return False


def terminations(cuts, allow_flip=True):
    """Keep distinct terminations and mark equivalent top and bottom faces."""
    seen = []
    for slab, ids, frame in cuts:
        if any(
            equivalent(prev, slab) or (allow_flip and equivalent(prev, slab, True))
            for prev in seen
        ):
            continue
        seen.append(slab)
        yield slab, ids, frame, equivalent(slab, slab, True)
