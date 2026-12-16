"""Audit a Gamma-block acoustic projection against independent Fourier data."""

from functools import partial

import numpy as np

from ase_schema_lattice_followup_cases import HarmonicPath, _metric, tdep_harmonic


def reciprocal_asr(provider, directory, open_axis):
    """Compare Γ translation nullspace and both nonzero supercell characters."""
    lattice = np.diag([4.3, 6., 8.])
    positions = [[.06, .24, .30], [.37, .42, .51]]
    masses = [10.5, 31.5]
    supercell = [[3, int(not open_axis), 0], [0, 1, 0], [0, 0, 1]]
    axes = [True, not open_axis, not open_axis]
    wavevectors = np.array([0., 1 / 3, -1 / 3, 1.])
    optical = np.kron([[1., -1.], [-1., 1.]], np.diag([2., 2.5, 3.]))
    neighbor = np.diag([.4, .6, .8, 1., 1.2, 1.4])
    # An IFC error with nonzero translation-translation and translation-optical
    # components lives only in Γ because it is constant in translation space.
    pollution = .05 * np.outer([1., 2., 1.5, 3., .2, 1.], [1., 2., 1.5, 3., .2, 1.])
    scale = np.repeat(1 / np.sqrt(masses), 3)
    if provider == "ase":
        acoustic = np.tile(np.eye(3), (2, 1)) / np.sqrt(2.)
        projector = np.eye(6) - acoustic @ acoustic.T
        gamma_offset = projector @ pollution @ projector
        matrices = np.array([
            optical + (gamma_offset if q in (0., 1.) else
                       4 * np.sin(np.pi * q)**2 * neighbor) for q in wavevectors
        ]) * np.outer(scale, scale)
        expected = {
            "matrices": matrices, "row_sum": np.zeros((2, 3, 3)),
            "nullspace": np.zeros((6, 3)), "pbc": axes, "idempotent_residual": 0.,
        }
        return {"finite_displacement": expected, "imported": expected}

    from canvas.core.builder import StructureBuilder
    from canvas.core.structure import Structure
    from canvas.phonon.engine import PhononEngine

    primitive = Structure(lattice, ["Si", "Ge"], positions, pbc=axes)
    sc, sites, translations = StructureBuilder.make_supercell(primitive, supercell)
    ix = np.rint(translations[:, 0] / lattice[0, 0]).astype(int)
    hessian = np.empty((6, 3, 6, 3))
    for i, j in np.ndindex(6, 6):
        source, target = sites[i], sites[j]
        shift = (ix[j] - ix[i]) % 3
        block = pollution / 3 + (optical + 2 * neighbor if shift == 0 else -neighbor)
        hessian[i, :, j, :] = block.reshape(2, 3, 2, 3)[source, :, target, :]
    potential = HarmonicPath(sc.cartesian_coords, hessian)

    poscar = directory / "supercell.vasp"
    sc.to_poscar(poscar)
    path = directory / "full_fc.txt"
    with path.open("w") as stream:
        stream.write("6 6\n")
        for i, j in np.ndindex(6, 6):
            stream.write(f"{i + 1} {j + 1}\n")
            np.savetxt(stream, hessian[i, :, j, :])

    settings = {
        "asr_type": "reciprocal", "atomic_masses": masses,
        "supercell_matrix": supercell, "auto_relax": False, "auto_kpath": False,
        "calculate_dos": False, "displacement_symmetry": False,
    }
    result = {}
    try:
        for label, additional in (
            ("finite_displacement", {}),
            ("imported", {"input_fc_file": str(path), "ifc_supercell_file": str(poscar)}),
        ):
            engine = PhononEngine(primitive, potential, {**settings, **additional})
            fc = engine.extract_ifc()
            corrected = fc.ifc.copy()
            fc.apply_asr("reciprocal")
            solver = engine._make_solver(fc)
            q_cart = wavevectors[:, None] * primitive.reciprocal_lattice[0]
            evaluated = np.array([solver.dynamical_matrix(q) for q in q_cart])
            assert np.max(np.abs(evaluated.imag)) < 2e-12
            translation_modes = np.kron(np.sqrt(masses)[:, None], np.eye(3))
            result[label] = {
                "matrices": evaluated.real, "row_sum": fc.ifc.sum(axis=2),
                "nullspace": evaluated[0].real @ translation_modes,
                "pbc": fc.supercell.pbc,
                "idempotent_residual": np.max(np.abs(fc.ifc - corrected)),
            }
    finally:
        _metric(directory, potential)
    return result


def stress_free_bending(provider, directory):
    """Preserve an exact quartic bending mode and remove quadratic tension."""
    q = np.array([0., .005, .01, .16])
    if provider == "ase":
        return {"exact": 16. * np.sin(np.pi * q)**4 / 12.,
                "unstable_before": True, "quartic_after": True}

    from canvas.core.builder import StructureBuilder
    from canvas.core.structure import Structure
    from canvas.phonon.engine import PhononEngine

    primitive = Structure(np.diag([4., 10., 12.]), ["C"], [[0., 0., 0.]],
                          pbc=(True, False, False))
    sc, _, shifts = StructureBuilder.make_supercell(primitive, [5, 1, 1])
    coordinates = np.rint(shifts[:, 0] / 4).astype(int)
    poscar = directory / "bending.vasp"
    sc.to_poscar(poscar)
    path = directory / "bending_ifc.txt"

    def solve(tension, mode):
        with path.open("w") as stream:
            stream.write("5 5\n")
            for i, j in np.ndindex(5, 5):
                distance = (coordinates[j] - coordinates[i]) % 5
                weight = (6 + 2*tension if distance == 0 else
                          -4 - tension if distance in (1, 4) else 1.)
                stream.write(f"{i + 1} {j + 1}\n")
                np.savetxt(stream, np.diag([0., 0., weight]))
        engine = PhononEngine(primitive, None, {
            "input_fc_file": str(path), "ifc_supercell_file": str(poscar),
            "supercell_matrix": [5, 1, 1], "atomic_masses": [12.],
            "auto_kpath": False, "calculate_dos": False, "asr_type": mode,
        })
        solver = engine._make_solver(engine.extract_ifc())
        return [solver.dynamical_matrix(t * primitive.reciprocal_lattice[0])[2, 2].real
                for t in q]

    exact = solve(0., "stress_free")
    raw = solve(-.2, "none")
    corrected = solve(-.2, "stress_free")
    return {"exact": exact, "unstable_before": raw[1] < 0,
            "quartic_after": corrected[1] > 0.
            and abs(corrected[2] / corrected[1] - 16.) < .025}


CASES = [
    (f"schema_phonon_reciprocal_{name}",
     "canvas.phonon.engine.PhononEngine.extract_ifc StrictForceConstants.apply_asr",
     "closed Fourier matrices of a two-species spring lattice", "analytic",
     "Γ translation, commensurate matrices, periodic flags and idempotence",
     "eV/Å²; eV/(amu Å²)", 3e-11, 1e-10,
     partial(reciprocal_asr, open_axis=open_axis))
    for name, open_axis in (("skew_supercell", False), ("open_axes", True))
]
CASES.append(
    ("schema_phonon_reciprocal_tdep", "PhononEngine.extract_ifc TDEPEngine",
     "exact harmonic reference during canonical TDEP sampling", "analytic",
     "fitted IFC2, force residual and sample count", "eV/Å²; eV/Å",
     1e-10, 1e-10, partial(tdep_harmonic, sampling="canonical", asr_mode="reciprocal"))
)
CASE_OPTIONS = {
    case[0]: (("phonon", "asr_type", "reciprocal"),)
    for case in CASES
}


CASES.append(
    ("schema_phonon_stress_free_bending", "PhononEngine.extract_ifc StrictForceConstants",
     "exact flexural Fourier stencil and q^4 scaling", "analytic",
     "Gamma acoustic branch and removal of quadratic tension", "eV/(amu Å²)",
     3e-11, 1e-10, stress_free_bending)
)
CASE_OPTIONS["schema_phonon_stress_free_bending"] = (
    ("phonon", "asr_type", "stress_free"),
)
