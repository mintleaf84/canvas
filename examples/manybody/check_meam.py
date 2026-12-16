"""Compare four distorted crystals against independent LAMMPS MEAM."""

import json
import sys
from pathlib import Path

import lammps
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "regression"))
from reference_cells import bulk

from canvas import Structure
from canvas.potentials import get_potential
from compare import reference


def run(models, output):
    """Use distributed LAMMPS parameter files without editing their coefficients."""
    results = {}
    lib = lammps.lammps(cmdargs=["-log", "none", "-screen", "none"])
    for label, atoms in [
        ("Al", bulk("Al", "fcc", a=4.05, cubic=True)),
        ("Fe", bulk("Fe", "bcc", a=2.86, cubic=True)),
        ("Mg", bulk("Mg", "hcp", a=3.19, c=5.21)),
        ("NiAl", bulk("NiAl", "cesiumchloride", a=2.89)),
    ]:
        if label == "NiAl":
            library = models / "library_2nn.meam"
            model = models / "MoCoNiVFeAlCr_2nn.meam"
            elements = "Mo Co Ni V Fe Al Cr"
        else:
            library = models / "library.meam"
            model = models / "AlSiMgCuFe.meam"
            elements = "Al:AlS Si:SiS Mg:MgS Cu:CuS Fe:FeS"
        calc = get_potential(
            "meam", model_path=model, library_file=library, meam_elements=elements
        )
        mapping = dict((x.split(":")[0], x.split(":")[-1]) for x in elements.split())
        species = atoms.get_chemical_symbols()
        lattice = atoms.cell.array @ np.array(
            [[1.012, 0, 0], [0.018, 0.991, 0], [-0.011, 0.007, 1.008]]
        )
        coords = atoms.get_scaled_positions() + 0.08
        coords[0] += [0.011, -0.006, 0.009]
        cell = Structure(lattice, species, coords)
        native = calc.compute(cell)
        coeff = f'"{library}" ' + " ".join(mapping.values()) + f' "{model}"'
        coeff += " " + " ".join(mapping[e] for e in sorted(set(species)))
        ref = reference(lib, model, cell, coeff)
        errors = [
            abs(native[0] - ref[0]) / len(atoms),
            abs(native[1] - ref[1]).max(),
            abs(native[2] - ref[2]).max() * 160.21765,
        ]
        print(label, native[0], ref[0], errors)
        results[label] = dict(
            canvas=native,
            lammps=ref,
            errors=errors,
            lattice=lattice,
            fractional=coords,
            elements=species,
        )
    lib.close()
    output.write_text(json.dumps(results, indent=2, default=lambda x: x.tolist()))
    assert all(
        np.all(np.array(case["errors"]) < [1e-7, 1e-6, 1e-4])
        for case in results.values()
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
