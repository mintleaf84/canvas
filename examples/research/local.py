"""Compare native common-neighbor analysis with OVITO on primitive cells."""

import sys
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "regression"))
from reference_cells import bulk
from ovito.data import DataCollection
from ovito.modifiers import CommonNeighborAnalysisModifier

from canvas import Structure
from canvas.local_structure import analyze_structure


def check(root):
    """Use exact conventional shell sizes for q_l and CSP."""
    for element, kind, a, n in (
        ("Al", "fcc", 4.05, 12),
        ("Fe", "bcc", 2.86, 14),
        ("Mg", "hcp", 3.21, 12),
        ("Si", "diamond", 5.43, 4),
    ):
        cell = bulk(element, kind, a=a)
        s = Structure(
            cell.cell.array, [element] * len(cell), cell.get_scaled_positions()
        )
        values = analyze_structure(
            s,
            dict(
                neighbor_cutoff=1.25 * a,
                neighbor_count=n,
                output_prefix=str(root / element),
                calculate_ptm=True,
                calculate_voronoi=True,
            ),
        )
        data = DataCollection()
        data.create_cell(np.column_stack([s.lattice.T, np.zeros(3)]), pbc=(True,) * 3)
        data.create_particles().create_property("Position", data=s.cartesian_coords)
        mod = CommonNeighborAnalysisModifier()
        data.apply(mod)
        names = {item.id: item.name for item in mod.structures}
        ref = [names[int(code)] for code in data.particles["Structure Type"]]
        row = values["sites"][0]
        print(
            element,
            row["cna"],
            ref[0],
            row["ptm"],
            row["volume_a3"],
            s.volume / len(cell),
            row["q4"],
            row["q6"],
            row["csp_a2"],
        )
        assert ref == [r["cna"] for r in values["sites"]]
        np.testing.assert_allclose(
            sum(r["volume_a3"] for r in values["sites"]), s.volume
        )
        if kind == "fcc":
            np.testing.assert_allclose(
                [row["q4"], row["q6"]], [0.19094065, 0.57452426], atol=1e-7
            )


if __name__ == "__main__":
    check(Path(sys.argv[1]))
