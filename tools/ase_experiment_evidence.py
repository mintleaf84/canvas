"""Replay low-cost experimental anchors from archived CANVAS data."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def collect():
    """Read traceable archives and independently reduce their stored data."""
    import hashlib

    import numpy as np
    from ase.eos import EquationOfState
    from ase.units import _Nav, _e, invcm

    def archive(name):
        path = ROOT / "benchmark/tutorial_runs" / name / "run01/results.npz"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return np.load(path, allow_pickle=False), {
            "archive": str(path.relative_to(ROOT)), "archive_sha256": digest,
            "new_force_evaluations": 0,
        }

    def row(name, experiment, measured, reference, unit, temperature, source, **extra):
        return {
            "case_id": name, "experimental": experiment, "canvas": measured,
            "ase_or_composite": reference, "unit": unit, "temperature_k": temperature,
            "source": source, "canvas_minus_experiment": measured-experiment,
            "reference_minus_experiment": (
                reference-experiment if reference is not None else None
            ), **extra,
        }

    results = []
    try:
        si, origin = archive("phonon_Si")
        with si:
            lattice = si["relax/structure/lattice"]
            edge = (4 * abs(np.linalg.det(lattice))) ** (1 / 3)
            results.append(row(
                "si_lattice", 5.431019, edge, None, "Å", 295.65,
                "https://nvlpubs.nist.gov/nistpubs/jres/122/jres.122.024.pdf",
                status="archive_only", pressure_pa=101325, uncertainty=None,
                method="Archived static relaxation; no matching ASE relaxation",
                **origin,
            ))
            indices = si["phonon/fc_data/prim_indices"]
            raw_fc = si["phonon/fc_data/ifc"]
            from ase.data import atomic_masses, atomic_numbers
            masses = [atomic_masses[atomic_numbers["Si"]]] * len(lattice[:2])
            gamma = np.stack([raw_fc[:, :, indices == i, :].sum(axis=2)
                              for i in range(len(masses))], axis=2)
            m = np.repeat(np.asarray(masses) ** -0.5, 3)
            dynamic = gamma.reshape((len(m), len(m))) * np.outer(m, m)
            eig = np.linalg.eigvalsh(dynamic)
            # ASE Phonons band_structure conversion from eV/Å²/amu to eV.
            from ase.units import _amu, _hbar
            conversion = _hbar * 1e10 / np.sqrt(_e * _amu)
            modes = np.sign(eig) * np.sqrt(abs(eig)) * conversion / invcm
            results.append(row(
                "si_gamma_raman", 520.2, float(si["experiment/calculated"][0]),
                float(np.mean(modes[-3:])), "cm^-1", 300.,
                "https://doi.org/10.1103/PhysRev.155.712",
                status="shared_ifc_reduction", uncertainty=.5,
                method="Archived static IFC, independently summed at Gamma",
                **origin,
            ))
    except (OSError, KeyError, ValueError) as err:
        results.append({"case_id": "si_archive", "status": "blocked", "reason": str(err)})

    try:
        al, origin = archive("qha_Al")
        with al:
            t = al["calculation/temperatures"]
            v = al["calculation/raw_volumes"]
            grid = al["calculation/fv_surface"]
            mask = abs(t - 300) <= 30
            minima = [EquationOfState(v, f, eos="birchmurnaghan").fit()[1]
                      for f in grid[:, mask].T]
            poly = np.polynomial.Polynomial.fit(t[mask], minima, deg=4)
            for temperature, experiment in ((298.15, 24.209), (300., 24.247)):
                cp = float(np.interp(temperature, t, al["calculation/cp"]))
                reference = float(-temperature * poly.deriv(2)(temperature)*_e*_Nav)
                results.append(row(
                    f"al_cp_{temperature:g}", experiment, cp, reference,
                    "J mol^-1 K^-1", temperature,
                    "https://janaf.nist.gov/tables/Al-001.html",
                    status="shared_free_energy_reduction", pressure_pa=100000,
                    uncertainty=None,
                    method="Archived F(V,T), ASE BM3 plus local temperature derivative",
                    **origin,
                ))
    except (OSError, KeyError, ValueError, RuntimeError) as err:
        results.append({"case_id": "al_archive", "status": "blocked", "reason": str(err)})
    return results
