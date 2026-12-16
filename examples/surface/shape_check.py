"""Reconstruct cubic Wulff solids with pymatgen using only LAMMPS energies."""

from importlib.metadata import version
import json
from pathlib import Path
import sys

from pymatgen.analysis.wulff import WulffShape
from pymatgen.core import Lattice


def compare(folder):
    """Check absolute family area fractions to 1e-4."""
    data = json.loads((folder / "comparison.json").read_text())
    rows = [row for row in data["records"] if row["mode"] == "wulff"]
    indices = [tuple(row["hkl"]) for row in rows]
    energies = [row["lammps_half_excess"] for row in rows]
    solid = WulffShape(Lattice.cubic(data["a"]), indices, energies)
    fractions = solid.area_fraction_dict
    errors = [abs(fractions[h] - r["canvas_fraction"]) for h, r in zip(indices, rows)]
    report = dict(
        pymatgen=version("pymatgen"),
        hkl=indices,
        area_fractions=[float(fractions[h]) for h in indices],
        max_error=float(max(errors)),
        passed=bool(max(errors) < 1e-4),
    )
    (folder / "pymatgen.json").write_text(json.dumps(report, indent=2))
    print(folder.name, report)
    return report["passed"]


if __name__ == "__main__":
    root = Path(sys.argv[1])
    checks = [compare(root / el) for el in ("Al", "Cu", "Ni", "Au", "Fe")]
    assert all(checks)
