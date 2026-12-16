"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.crystor.geometry
Author: CANVAS Core Development Team

Crystor boundary adapters and compatibility geometry exports.

"""
from __future__ import annotations
from canvas.core.structure import Structure
# Compatibility exports; the implementation lives in the fingerprint module.
from canvas.crystor.fingerprint import (
    validate_lattice, nearest_displacement, image_shifts, neighbor_distances,
    same_structure, _canonical,
)


class _CrystorStructure(Structure):
    """Preserve Crystor's z-periodic rod convention across native copy calls."""
    @property
    def pbc(self):
        return tuple(self.info.get('_crystor_pbc', super().pbc))

    def copy(self):
        result = super().copy()
        result.__class__ = _CrystorStructure
        return result

    def wrap_positions(self):
        for axis, periodic in enumerate(self.pbc):
            if periodic:
                self.frac_coords[:, axis] %= 1.0


def with_boundary(struct, pbc):
    result = struct.copy()
    result.__class__ = _CrystorStructure
    result.pbc_dimension = int(sum(pbc))
    result.info['_crystor_pbc'] = tuple(map(bool, pbc))
    return result


