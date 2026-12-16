"""Compare CANVAS to independently minimized LAMMPS vacancy energies."""

import argparse
import hashlib
import json
from pathlib import Path

from canvas import EAMPotential, Structure
from canvas.defect import DefectEngine


def compare(symbol, size, models, output):
    """Check the potential digest and compare both defect energy differences."""
    root = output / symbol / f"n{size}"
    reference = json.loads((root / "lammps/reference.json").read_text())
    model = models / reference["model"]
    assert hashlib.sha256(model.read_bytes()).hexdigest() == reference["sha256"]
    path = root / "python"
    path.mkdir(exist_ok=True)
    poscar = path / "POSCAR"
    poscar.write_text(
        f"{symbol} FCC\n{reference['lattice']}\n1 0 0\n0 1 0\n0 0 1\n"
        f"{symbol}\n4\nDirect\n0 0 0\n0 .5 .5\n.5 0 .5\n.5 .5 0\n"
    )
    result = DefectEngine(
        Structure.from_poscar(poscar),
        EAMPotential(str(model)),
        defect_type="divacancy",
        supercell=[size] * 3,
        auto_plot=False,
        force_tol=1e-4,
        output_prefix=str(path / "sample"),
    ).run()
    assert len(result.candidates) == 1
    row = result.candidates[0]
    n = 4 * size**3
    assert row["multiplicity"] == 6 * n
    vacancy = row["isolated_ev"][0] - (n - 1) * result.perfect_ev / n
    errors = dict(
        vacancy=vacancy - reference["vacancy"],
        binding=row["binding_ev"] - reference["binding"],
    )
    print(symbol, size, errors, flush=True)
    (path / "errors_ev.json").write_text(json.dumps(errors, indent=2))
    assert max(map(abs, errors.values())) < 1e-5


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for element in ("Al", "Cu"):
        for repeat in (2, 3, 4):
            compare(element, repeat, args.models, args.output)
