"""Small force-evaluating fixtures for IFC3 and QHA schema behavior."""

from functools import partial
import json

import numpy as np

from ase_physics_cases import qha
from ase_schema_lattice_cases import THZ


N = 5
LATTICE = np.diag([1.0, 10.0, 10.0])
SPRING = np.array([.8, 1.75, 3.2])
CUBIC = np.array([.7, .08, .02])
QUARTIC = .37
MASS = 39.95


class ChainPotential:
    """Independent nearest-neighbor bond energy through fourth order."""

    checkpoint_fingerprint = "schema-chain-bond-4th-order"

    def __init__(self):
        self.displacements = []

    def compute(self, structure, **kwargs):
        positions = structure.cartesian_coords
        # The ordered periodic chain can begin at a translated cell.
        displacement = positions.copy()
        displacement[:, 0] -= np.rint(positions[:, 0])
        self.displacements.append(np.max(np.abs(displacement)))
        diff = np.roll(displacement, -1, axis=0) - displacement
        energy = np.sum(SPRING * diff**2 / 2 + CUBIC * diff**3 / 6 + QUARTIC * diff**4 / 4)
        gradient = SPRING * diff + CUBIC * diff**2 / 2 + QUARTIC * diff**3
        return float(energy), gradient - np.roll(gradient, 1, axis=0), np.zeros((3, 3))


def _chain():
    from canvas.core.structure import Structure
    return Structure(LATTICE, ["Ar"], [[0., 0., 0.]], backend="native", pbc=(True, False, False))


def _force_metrics(directory, potential):
    data = {"force_evaluations": len(potential.displacements)}
    (directory / "metrics.json").write_text(json.dumps(data))


def ifc3_chain(provider, directory, *, cutoff_case=False):
    sparse_threshold = .1
    h = .023
    cutoff = .8 if cutoff_case else 1.1
    pair_cutoff = .8 if cutoff_case else 1.1
    if provider == "ase":
        tensor = np.zeros((3, N, 3, N, 3))
        if not cutoff_case:
            for bond in range(N):
                amplitude = np.eye(N)[(bond + 1) % N] - np.eye(N)[bond]
                for axis, cubic in enumerate(CUBIC):
                    tensor[axis, :, axis, :, axis] += cubic * amplitude[0] * np.outer(amplitude, amplitude)
        return {"ifc3": tensor, "sparse_values": np.sort(tensor[np.abs(tensor) >= sparse_threshold])}

    from canvas.anharmonic.engine import AnharmonicEngine
    potential = ChainPotential()
    params = dict(
        supercell_matrix=[N, 1, 1], pair_cutoff=pair_cutoff, triplet_cutoff=cutoff,
        disp_step=h, asr_mode="none", auto_relax=False, calculate_scattering=False,
        output_prefix="probe", sparse_threshold=sparse_threshold, output_report="picked.txt",
        output_plot="picked.pdf", checkpoint_file="chosen-checkpoint.json", checkpoint_interval=1,
    )
    try:
        engine = AnharmonicEngine(_chain(), potential, params=params)
        result = engine.run()
        calls = len(potential.displacements)
        assert abs(max(potential.displacements) - h) < 1e-12
        assert len(engine.pairs) == (1 if cutoff_case else N)
        assert (directory / "picked.txt").stat().st_size > 0
        assert any(path.read_bytes().startswith(b"%PDF") for path in directory.glob("picked*.pdf"))
        assert result.q_frac.size == 0 and (directory / "chosen-checkpoint.npz").is_file()
        report = directory / "probe_force_constants_3rd.txt"
        sparse = [float(row.split()[-1]) for row in report.read_text().splitlines() if not row.startswith("#")]
        if not cutoff_case:
            resume = AnharmonicEngine(_chain(), potential, params={**params, "resume_calc": True})
            restored, _, _ = resume.extract_ifc3()
            np.testing.assert_array_equal(restored, result.ifc3)
            assert len(potential.displacements) == calls + 1
        order = np.argsort(np.rint(result.r_shifts[:, 0]).astype(int) % N)
        compact = np.take(np.take(result.ifc3[0], order, axis=1), order, axis=3)
        return {"ifc3": compact, "sparse_values": np.sort(sparse)}
    finally:
        _force_metrics(directory, potential)


def scattering_kinematics(provider, directory):
    mesh = 5
    width, cutoff, h = .24, 3.6, .031
    temp = [0., 180., 360.]
    if provider == "ase":
        indices = np.arange(mesh)
        q = ((indices + mesh // 2) % mesh - mesh // 2)[:, None] / mesh * np.array([[1, 0, 0]])
        frequencies = (2 * THZ * np.abs(np.sin(np.pi * q[:, :1]))
                       * np.sqrt((SPRING + QUARTIC * h**2) / MASS))
        plus = np.zeros_like(frequencies)
        minus = np.zeros_like(frequencies)
        constant = 1 / (width * np.sqrt(2 * np.pi) * mesh)
        for i in indices:
            for j in indices:
                k = (-i - j) % mesh
                for a, b, c in np.ndindex(3, 3, 3):
                    f0, f1, f2 = frequencies[i, a], frequencies[j, b], frequencies[k, c]
                    if min(f0, f1, f2) > cutoff:
                        plus[i, a] += constant * np.exp(-.5 * ((f0 + f1 - f2) / width)**2)
                        minus[i, a] += .5 * constant * np.exp(-.5 * ((f0 - f1 - f2) / width)**2)
        return {"q": q, "frequencies": frequencies, "plus": plus, "minus": minus,
                "temperatures": [0., 180., 200., 360.], "reference_temperature_index": 2,
                "nonzero_linewidth_count": 0}

    from canvas.anharmonic.engine import AnharmonicEngine
    potential = ChainPotential()
    try:
        result = AnharmonicEngine(_chain(), potential, params=dict(
            auto_relax=False, calculate_scattering=True, supercell_matrix=[3, 1, 1],
            ifc2_supercell=[N, 1, 1], ifc2_disp=h, disp_step=.02, pair_cutoff=1.1,
            calc_sparse_tol=1.0, qpoint_mesh=[mesh, 1, 1], q_grid_type="gamma",
            smearing_width=width, freq_cutoff_thz=cutoff, temperatures=temp,
            reference_temperature=200., asr_mode="none",
        )).run()
        assert np.any(np.isposinf(result.kappa_tensors))
        assert any(path.read_bytes().startswith(b"%PDF") for path in directory.glob("anharmonic_summary*.pdf"))
        return {"q": result.q_frac, "frequencies": result.frequencies_thz,
                "plus": result.w_plus_thz_inv, "minus": result.w_minus_thz_inv,
                "temperatures": result.temperatures, "reference_temperature_index": result.get_reference_temp_index(),
                "nonzero_linewidth_count": int(np.count_nonzero(result.linewidths_thz))}
    finally:
        _force_metrics(directory, potential)


CASES = [
    ("schema_ifc3_restarted_bond_chain", "AnharmonicEngine.run / extract_ifc3",
     "analytic third derivatives of cyclic bond energies", "analytic",
     "Signed IFC3 tensor, sparse data, configured offsets and force-free resume of displacement blocks",
     "eV/Å³", 2e-10, 2e-9, ifc3_chain),
    ("schema_ifc3_cutoff_support", "AnharmonicEngine.run",
     "analytic cutoff of exact bond tensor", "analytic",
     "Pair schedule contraction and excluded real-space triplet tensor",
     "eV/Å³", 2e-10, 2e-9, partial(ifc3_chain, cutoff_case=True)),
    ("schema_anharmonic_scattering_phase", "AnharmonicEngine.run / ThreePhononScatteringEngine",
     "analytic chain Fourier modes and three-mode phase sum", "analytic",
     "IFC2 finite displacement, momentum-closed phase space and sparse coupling threshold",
     "THz, THz^-1", 5e-6, 8e-6, scattering_kinematics),
    ("schema_qha_vinet_shifted", "QHAEngine.run", "ASE Phonons + harmonic free energy + Vinet EOS",
     "ASE components + numerical reference", "Volume-temperature free energy and Vinet inversion",
     "Å³, eV, GPa", 5e-5, 5e-4, partial(qha, eos_model="vinet")),
]

CASE_OPTIONS = {
    "schema_ifc3_restarted_bond_chain": tuple(("anharmonic", name, "parameter") for name in (
        "supercell_matrix", "disp_step", "sparse_threshold", "checkpoint_file",
        "resume_calc", "calculate_scattering", "output_prefix", "output_report", "output_plot",
    )),
    "schema_ifc3_cutoff_support": tuple(("anharmonic", name, "parameter") for name in (
        "pair_cutoff", "triplet_cutoff",
    )),
    "schema_anharmonic_scattering_phase": tuple(("anharmonic", name, "parameter") for name in (
        "ifc2_supercell", "ifc2_disp", "qpoint_mesh", "smearing_width", "freq_cutoff_thz",
        "temperatures", "reference_temperature", "calc_sparse_tol",
    )) + (("anharmonic", "q_grid_type", "gamma"),),
    "schema_qha_vinet_shifted": tuple(("qha", name, "parameter") for name in (
        "strain_range", "num_volumes", "supercell_matrix", "qpoint_mesh", "qpoint_shift",
        "temp_min", "temp_max", "temp_step",
    )) + (("qha", "eos_model", "vinet"),),
}
