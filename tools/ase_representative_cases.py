"""Low-cost reference labels, short range order and structure deduplication."""

import numpy as np


def labeled_structure(provider, directory):
    """Read the same static labels without invoking an interatomic model."""
    path = directory / "labels.extxyz"
    path.write_text(
        '2\nLattice="6 0 0 0.6 7 0 0.2 0.3 8" pbc="T T T" energy=-3.25 '
        'stress="0.001 0.002 0 0.002 0.003 0 0 0 0.004" '
        'Properties=species:S:1:pos:R:3:forces:R:3\n'
        'Si 0.1 0.2 0.3 0.02 -0.03 0.01\n'
        'O 1.0 1.2 1.3 -0.02 0.03 -0.01\n'
    )
    if provider == "ase":
        from ase.io import read

        atoms = read(path, format="extxyz")
        return {"cell": atoms.cell.array, "positions": atoms.positions,
                "energy": atoms.get_potential_energy(), "forces": atoms.get_forces(),
                "stress": atoms.get_stress(voigt=False)}
    from canvas.active_learning.labeling import read_reference

    frame, = read_reference(path, require_stress=True)
    return {"cell": frame.structure.lattice, "positions": frame.structure.cartesian_coords,
            "energy": frame.energy, "forces": frame.forces, "stress": frame.stress}


def sro(provider, directory):
    """Compare an ordered binary periodic chain against explicit shell counts."""
    cell = np.diag([4., 10., 10.])
    pos = [[i, 3., 4.] for i in range(4)]
    species = ["Cu", "Au", "Cu", "Au"]
    cutoffs = [1.10, 2.10]
    flags = [True, False, False]
    if provider == "ase":
        from ase import Atoms
        from ase.neighborlist import neighbor_list

        atoms = Atoms(species, positions=pos, cell=cell, pbc=flags)
        i, j, d = neighbor_list("ijd", atoms, cutoffs[-1])
        codes = np.array([0, 1, 0, 1])
        result = []
        for lo, hi in zip([0., cutoffs[0]], cutoffs):
            included = (lo < d) & (d < hi)
            counts = np.zeros((2, 2))
            np.add.at(counts, (codes[i[included]], codes[j[included]]), 1.)
            result.append(1. - counts / counts.sum(axis=1)[:, None] / .5)
        return result
    from canvas import Structure
    from canvas.mc.sro import compute_multishell_sro

    structure = Structure(cell, species, pos, True, pbc=flags)
    return compute_multishell_sro(structure, cutoffs, species=["Cu", "Au"])


def geometry_matching(provider, directory):
    """Check known equivalence after atom permutation, shift and supercell."""
    cell = np.array([[3.2, 0.0, 0.0], [.65, 4.1, 0.], [.4, .25, 5.]])
    coordinates = [[.1, .2, .3], [.35, .48, .7]]
    symbols = ["Si", "Ge"]
    if provider == "ase":
        from ase import Atoms
        from ase.build import make_supercell

        original = Atoms(symbols, scaled_positions=coordinates, cell=cell, pbc=True)
        expanded = make_supercell(original, np.diag([2, 1, 1]))
        duplicate = expanded[::-1]
        duplicate.translate([1.0, -.55, .23])
        duplicate.wrap()
        delta = duplicate.get_positions() - [1.0, -.55, .23]
        lattice_delta = delta @ np.linalg.inv(cell)
        left = lattice_delta % 1.0
        expected = np.array(coordinates)[[1, 0, 1, 0]]
        exact = np.allclose(left, expected, rtol=0, atol=1e-12)
        displaced = left.copy()
        displaced[0, 1] += .04
        different = np.max(abs((displaced-expected) @ cell)) > .01
        return {"equivalent": bool(exact), "different": bool(different)}

    from canvas import Structure
    from canvas.crystor.fingerprint import same_structure

    original = Structure(cell, symbols, coordinates)
    expanded = original.make_supercell((2, 1, 1))
    positions = expanded.cart_coords[::-1] + [1.0, -.55, .23]
    elements = expanded.atomic_species[::-1]
    duplicate = Structure(expanded.lattice, elements, positions, True, pbc=True)
    duplicate.wrap_positions()
    displaced = duplicate.copy()
    new = displaced.cart_coords.copy()
    new[0] += .04 * cell[1]
    displaced.cart_coords = new
    rules = {"tolerance": .01, "strain_tolerance": 1e-8}
    return {"equivalent": same_structure(original, duplicate, **rules),
            "different": not same_structure(original, displaced, **rules)}


CASES = [
    ("active_learning_reference_labels", "canvas.active_learning.labeling.read_reference",
     "ase.io.read(extxyz); SinglePointCalculator", "direct",
     "static reference labels and geometry", "Å, eV, eV/Å, eV/Å³", 1e-12, 0.,
     labeled_structure),
    ("mc_multishell_sro", "canvas.mc.sro.compute_multishell_sro",
     "ase.neighborlist.neighbor_list + pair probabilities", "composite",
     "Warren–Cowley coefficients in two shells", "dimensionless", 1e-12, 0., sro),
    ("crystor_dedup_geometry", "canvas.crystor.fingerprint.same_structure",
     "ase.build.make_supercell + known transforms", "composite",
     "equivalent periodic supercell and known local distortion", "boolean",
     0., 0., geometry_matching),
]
