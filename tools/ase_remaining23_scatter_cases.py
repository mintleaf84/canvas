"""Independent symmetry and shifted three-phonon quadrature checks."""

from contextlib import redirect_stdout
from fractions import Fraction
from io import StringIO
from itertools import permutations, product
import json
import re

import numpy as np


def symmetry_precision(provider, directory):
    from ase_physics_cases import _calculator, _structure

    lattice = np.diag([4., 4., 4.004])
    tolerances = (1e-5, .025)
    step = .006
    groups, operations, mixed = [], [], []
    recorded_forces = []
    calc = _calculator(provider)
    if provider == "ase":
        atoms = _structure(provider, lattice, [[0., 0., 0.]]).repeat((3, 1, 1))
        cutoff = np.linalg.norm(lattice, axis=1)
        atoms.calc = calc
        signs = tuple(product((-1, 1), repeat=3))
        for tolerance in tolerances:
            count = sum(len(signs) for p in permutations(range(3))
                        if np.max(np.abs(cutoff - cutoff[list(p)])) < tolerance)
            operations.append(count)
            groups.append({16: 123, 48: 221}[count])
            forces = []
            for sign0, sign1 in product((1, -1), repeat=2):
                displaced = atoms.copy()
                displaced.calc = calc
                displaced.positions[[0, 1], 0] += step * np.array([sign0, sign1])
                forces.append(displaced.get_forces()[1, 0])
            recorded_forces.append(forces)
            mixed.append(-np.dot([1, -1, -1, 1], forces) / (4 * step**2))
    else:
        from canvas.anharmonic.engine import AnharmonicEngine

        primitive = _structure(provider, lattice, [[0., 0., 0.]])
        for index, tolerance in enumerate(tolerances):
            log = StringIO()
            opts = {"symmetry_prec" if index == 0 else "symprec": tolerance}
            with redirect_stdout(log):
                engine = AnharmonicEngine(primitive, calc, {
                    **opts, "supercell_matrix": [3, 1, 1], "pair_cutoff": 4.1,
                    "disp_step": step, "asr_mode": "none", "auto_relax": False,
                    "calculate_scattering": False, "checkpoint_file": f"case-{index}.json",
                    "output_prefix": f"case-{index}",
                })
                ifc3, _, _ = engine.extract_ifc3()
            log_text = log.getvalue()
            (directory / f"symmetry-{index}.log").write_text(log_text)
            symmetry = re.search(r"\(No\. (\d+), (\d+) operations\)", log_text)
            groups.append(None if symmetry is None else int(symmetry[1]))
            operations.append(None if symmetry is None else int(symmetry[2]))
            neighbor = np.flatnonzero(np.linalg.norm(engine.r_shifts - lattice[0], axis=1) < 1e-8).item()
            mixed.append(ifc3[0, 0, neighbor, 0, neighbor, 0])
    (directory / "metrics.json").write_text(json.dumps(calc.audit))
    if provider == "ase":
        np.savetxt(directory / "ase-mixed-force-snapshots.txt", recorded_forces)
    return {"space_group": groups, "operations": operations, "mixed_ifc3": mixed}


MESH = (4, 3, 1)
LAT = np.diag([4., 5., 9.])
FRAC = np.array([[.15, .30, .35], [.15, .30, .47]])
MASS = 39.95
OPTICAL_SPRINGS = np.array([.33, .78, 2.08])
CHAIN_SPRINGS = np.array([[.021, .034, .049], [.018, .020, .035]])
CUBIC = .27
SIGMA = .22
FREQ_CUTOFF = .05
TEMPERATURES = (0., 160.)


def _reference_scattering(directory):
    from ase.dft.kpoints import monkhorst_pack
    from scipy.constants import Boltzmann, atomic_mass, electron_volt, h, hbar

    # Fraction denominators divide 2 * mesh. ASE supplies the primary nodes,
    # and the independent exhaustive scan checks crystal momentum modulo one.
    mp = [tuple(Fraction(q).limit_denominator(2 * n) % 1 for q, n in zip(point, MESH))
          for point in monkhorst_pack(MESH)]
    gamma = list(product(*(tuple(Fraction(i, n) for i in range(n)) for n in MESH)))
    mp.sort()
    prefactor = np.pi * hbar / 16 * electron_volt**2 / (1e-60 * atomic_mass**3)
    prefactor /= (2 * np.pi * 1e12)**5
    coupling = (CUBIC * (2 / MASS)**1.5)**2
    thz = np.sqrt(electron_volt / (1e-20 * atomic_mass)) / (2 * np.pi * 1e12)

    def frequencies(point):
        eigenvalues = 4 * np.sin(np.pi * np.array(point[:2], dtype=float))**2 @ CHAIN_SPRINGS
        return thz * np.sqrt(np.r_[eigenvalues, eigenvalues + 2 * OPTICAL_SPRINGS] / MASS)

    def occupation(omega, temperature):
        return 1 / np.expm1(1e12 * h * omega / (Boltzmann * temperature)) if temperature else 0.

    phase = np.zeros((2, len(mp), 6))
    linewidth = np.zeros((len(TEMPERATURES), len(mp), 6))
    frequency = {q: frequencies(q) for q in mp + gamma}
    weight = Fraction(1, 2 * len(mp))
    triplets = []
    for iq, q in enumerate(mp):
        for q1_set, q2_set in ((mp, gamma), (gamma, mp)):
            for q1, q2 in product(q1_set, q2_set):
                for channel, sign in enumerate((-1, 1)):
                    mismatch = [z + sign * x - y for z, x, y in zip(q, q1, q2)]
                    if any(component.denominator != 1 for component in mismatch):
                        continue
                    triplets.append({"process": ("emission", "absorption")[channel],
                                     "points": [[str(x) for x in p] for p in (q, q1, q2)],
                                     "G": [int(component) for component in mismatch],
                                     "quadrature_weight": str(weight)})
                    for s0, s1, s2 in product(range(6), repeat=3):
                        w0, w1, w2 = frequency[q][s0], frequency[q1][s1], frequency[q2][s2]
                        if min(w0, w1, w2) <= FREQ_CUTOFF:
                            continue
                        x = (w0 + sign * w1 - w2) / SIGMA
                        delta = np.exp(-.5 * x*x) / (np.sqrt(2*np.pi) * SIGMA)
                        phase[channel, iq, s0] += float(weight) * delta * (.5 if sign < 0 else 1.)
                        if {s0, s1, s2} != {3, 4, 5}:
                            continue
                        for it, temperature in enumerate(TEMPERATURES):
                            n1, n2 = occupation(w1, temperature), occupation(w2, temperature)
                            occupation_factor = n1+n2+1 if sign < 0 else 2*(n1-n2)
                            linewidth[it, iq, s0] += (float(weight) * prefactor * coupling * delta
                                                       * occupation_factor / (w0*w1*w2))
    (directory / "exact-processes.json").write_text(json.dumps(triplets, indent=2))
    assert len(triplets) == 4 * len(mp)**2
    assert np.max(phase[0]) > .01 and np.max(phase[1]) > .01
    assert np.max(linewidth[0]) > 1e-6 and np.max(linewidth[1] - linewidth[0]) > 1e-6
    return {"q_mod_1": np.asarray(mp, dtype=float), "frequency": [frequency[q] for q in mp],
            "emission": phase[0], "absorption": phase[1], "linewidth": linewidth}


def mp_triplets(provider, directory):
    if provider == "ase":
        return _reference_scattering(directory)

    from canvas.anharmonic.engine import AnharmonicEngine
    from canvas.core.builder import StructureBuilder
    from canvas.core.structure import Structure
    from canvas.phonon.force_constants import StrictForceConstants

    primitive = Structure(LAT, ["Ar", "Ar"], FRAC, backend="native")
    repeats = (3, 3, 1)
    sc, ids, shifts = StructureBuilder.make_supercell(primitive, repeats)
    shifts_frac = shifts @ np.linalg.inv(LAT)
    fc2 = np.zeros((2, 3, sc.num_atoms, 3))
    for i, basis in enumerate(ids):
        shift = np.rint(shifts_frac[i]).astype(int) % repeats
        if not np.any(shift):
            fc2[basis, :, i, :] = np.diag(OPTICAL_SPRINGS + 2 * CHAIN_SPRINGS.sum(0))
            fc2[1 - basis, :, i, :] = -np.diag(OPTICAL_SPRINGS)
        elif np.count_nonzero(shift) == 1:
            fc2[basis, :, i, :] = -np.diag(CHAIN_SPRINGS[np.flatnonzero(shift)[0]])
    harmonic = StrictForceConstants(primitive, sc, np.diag(repeats), ids, shifts, fc2)

    class CubicDimer:
        def compute(self, structure):
            u = structure.cartesian_coords - FRAC @ LAT
            delta = u[1] - u[0]
            energy = .5 * np.dot(OPTICAL_SPRINGS, delta**2) + CUBIC * np.prod(delta)
            force = OPTICAL_SPRINGS * delta + CUBIC * delta[[1, 2, 0]] * delta[[2, 0, 1]]
            return float(energy), np.array([force, -force]), np.zeros((3, 3))

    engine = AnharmonicEngine(primitive, CubicDimer(), {
        "supercell_matrix": [1, 1, 1], "auto_relax": False, "pair_cutoff": 2.,
        "calculate_scattering": True, "qpoint_mesh": MESH, "q_grid_type": "mp",
        "temperatures": TEMPERATURES, "reference_temperature": 0., "asr_mode": "none",
        "smearing_width": SIGMA, "freq_cutoff_thz": FREQ_CUTOFF, "output_prefix": "mp",
        "checkpoint_file": "mp.json",
    }, fc2_data=harmonic)
    result = engine.run()
    q_mod_1 = result.q_frac % 1
    order = np.lexsort(q_mod_1.T[::-1])
    return {"q_mod_1": q_mod_1[order], "frequency": result.frequencies_thz[order],
            "emission": result.w_minus_thz_inv[order], "absorption": result.w_plus_thz_inv[order],
            "linewidth": result.linewidths_thz[:, order]}


CASES = [
    ("remaining23_anharmonic_symmetry_precision", "canvas.anharmonic.engine.AnharmonicEngine.extract_ifc3",
     "ASE LJ mixed force differences and enumeration of orthogonal-cell symmetry operations",
     "ase-lj", "space group and operations at two tolerances plus unchanged mixed IFC3", "mixed",
     2e-7, 1e-7, symmetry_precision),
    ("remaining23_anharmonic_mp_triplets", "canvas.anharmonic.engine.AnharmonicEngine.run",
     "ASE Monkhorst-Pack nodes, exhaustive rational momentum checks and analytic cubic dimer",
     "analytic", "shifted q-points, frequencies, weighted phase spaces and finite-temperature linewidths",
     "mixed", 7e-7, 2e-6, mp_triplets),
]
CASE_OPTIONS = {
    "remaining23_anharmonic_symmetry_precision": (("anharmonic", "symmetry_prec", "parameter"),),
    "remaining23_anharmonic_mp_triplets": (("anharmonic", "q_grid_type", "mp"),),
}
CASE_PHASES = {"remaining23_anharmonic_symmetry_precision": "force"}
