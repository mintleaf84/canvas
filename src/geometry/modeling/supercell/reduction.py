"""Scientific implementation for modeling: supercell; no HTTP or workspace state."""

from __future__ import annotations

from typing import Any, Dict, List, Union

import numpy as np

from canvas.geometry.geometry.cell_geometry import CellGeometry
from canvas.geometry.geometry.model_geometry import ModelGeometry
from canvas.geometry.structures.model import Structure


class SupercellReduction(ModelGeometry):
    """Scientific reduction responsibilities for supercell."""

    @staticmethod
    def reduce_cell(
        structure: "Structure", method: str = "niggli", eps: float = 1e-5
    ) -> "Structure":
        """Reduce the row basis without rotating or straining physical site data."""
        from canvas.geometry.geometry.lattice_reduction import reduce_cell

        return reduce_cell(structure, method=method, eps=eps)

