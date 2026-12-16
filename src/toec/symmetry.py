"""
CANVAS: TOEC Symmetry Forwarding Facade.
Maintains backward compatibility while pointing to canvas.core.symmetry.
"""
from canvas.core.symmetry import (
    POINT_GROUP_TO_SYSTEM,
    INDEP_SOEC_LABELS,
    INDEP_TOEC_LABELS,
    VOIGT_3D_KEYS,
    VOIGT_2D_KEYS,
    toec_vector_to_tensor_6x6x6,
    compute_bond_matrix,
    CrystalSymmetry,
    CrystalTOECSymmetry,
)

__all__ = [
    "POINT_GROUP_TO_SYSTEM",
    "INDEP_SOEC_LABELS",
    "INDEP_TOEC_LABELS",
    "VOIGT_3D_KEYS",
    "VOIGT_2D_KEYS",
    "toec_vector_to_tensor_6x6x6",
    "compute_bond_matrix",
    "CrystalSymmetry",
    "CrystalTOECSymmetry",
]