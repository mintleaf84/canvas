"""Harmonic optical activities and coherent one-phonon energy-loss lines."""

import numpy as np
import periodictable

from canvas.constants import BOLTZMANN_CONSTANT_EV_K, HBAR_PLANCK_EV_PER_THZ
from canvas.phonon.adp import AtomicDisplacementEngine


def _stokes(frequency, temperature):
    """Return n+1 for positive cyclic frequencies, including the T=0 limit."""
    if not temperature:
        return np.ones_like(frequency)
    x = frequency * HBAR_PLANCK_EV_PER_THZ / (temperature * BOLTZMANN_CONSTANT_EV_K)
    return -1 / np.expm1(-x)


def _optical(solver, params):
    """Compute response derivatives along mass-normalized Gamma eigenvectors."""
    freq, basis = solver.solve_eigenvalues(np.zeros(3))
    sites = solver.num_prim
    displacements = basis.T.reshape(-1, sites, 3) / np.sqrt(
        solver._masses()[None, :, None]
    )
    active = freq > 1e-4
    data = dict(gamma_thz=freq)
    if params["calculate_ir"]:
        charges = np.einsum("aij,saj->si", solver.nac.born, displacements)
        data["mode_charge"] = charges
        data["ir"] = np.where(active, np.sum(abs(charges) ** 2, axis=1), 0.0)
    if params["raman_file"]:
        rows = np.loadtxt(params["raman_file"], ndmin=2)
        if rows.shape != (3 * sites, 9) or not np.isfinite(rows).all():
            raise ValueError("raman_file requires 3N finite rows of nine derivatives.")
        derivative = rows.reshape(sites, 3, 3, 3)
        if not np.allclose(derivative, derivative.swapaxes(-2, -1), atol=1e-8, rtol=0):
            raise ValueError("Polarizability derivatives must be symmetric.")
        if not np.allclose(derivative.sum(0), 0, atol=1e-6, rtol=0):
            raise ValueError(
                "Polarizability derivatives violate translation invariance."
            )
        tensors = np.einsum("saj,ajkl->skl", displacements, derivative)
        mean = tensors.trace(axis1=1, axis2=2) / 3
        deviation = tensors - mean[:, None, None] * np.eye(3)
        activity = 45 * abs(mean) ** 2 + 10.5 * np.sum(abs(deviation) ** 2, axis=(1, 2))
        laser = 299792.458 / params["laser_wavelength_nm"]
        mask = active & (freq < laser)
        weight = np.zeros_like(freq)
        nu = freq[mask]
        weight[mask] = (
            activity[mask]
            * (1 - nu / laser) ** 4
            * _stokes(nu, params["temperature_k"])
            / nu
        )
        data.update(
            raman_tensor=tensors,
            raman_activity=np.where(active, activity, 0.0),
            raman=weight,
        )
    return data


def _scattering(solver, params, mesh):
    """Compute coherent creation weights in reduced units, including Debye-Waller."""
    primitive = solver.fc.primitive
    temp = params["temperature_k"]
    points = np.reshape(params["scattering_qpoints"], (-1, 3))
    vectors = points @ primitive.reciprocal_lattice
    atoms = [periodictable.elements.symbol(el) for el in primitive.elements]
    neutron = np.asarray([atom.neutron.b_c for atom in atoms], float)
    if not np.isfinite(neutron).all():
        raise ValueError("Missing coherent neutron lengths for the selected species.")
    xray = np.array([atom.xray.f0(np.linalg.norm(vectors, axis=1)) for atom in atoms]).T
    if not np.isfinite(xray).all():
        raise ValueError("X-ray form factor unavailable at the requested momentum.")
    adp = AtomicDisplacementEngine(solver, mesh).compute_adp_tensors([temp])["U_cart"][
        0
    ]
    dw = np.exp(-0.5 * np.einsum("qi,aij,qj->qa", vectors, adp, vectors))
    phase = np.exp(2j * np.pi * (points @ primitive.frac_coords.T))
    prefactor = dw * phase / np.sqrt(2 * solver._masses())
    shape = (len(points), solver.dim)
    freq, ins, ixs = np.empty(shape), np.zeros(shape), np.zeros(shape)
    for i, vector in enumerate(vectors):
        freq[i], basis = solver.solve_eigenvalues(vector)
        if freq[i].min() < -1e-4:
            raise ValueError("One-phonon intensities require stable modes.")
        valid = freq[i] > 1e-4
        nu = freq[i, valid]
        modes = basis[:, valid].T.reshape(len(nu), solver.num_prim, 3)
        amplitude = (modes.conj() @ vector) * prefactor[i]
        factor = _stokes(nu, temp) / nu
        ins[i, valid] = abs(amplitude @ neutron) ** 2 * factor
        ixs[i, valid] = abs(amplitude @ xray[i]) ** 2 * factor
    return dict(
        momentum=points,
        scattering_thz=freq,
        ins=ins,
        ixs=ixs,
        debye_waller=dw,
        neutron_fm=neutron,
        xray_e=xray,
    )


def analyze_response(engine, solver, prefix):
    """Export line weights before any plotting or broadening."""
    params = engine.params
    if not all(solver.fc.primitive.pbc):
        raise ValueError("Bulk optical and one-phonon responses require 3D PBC.")
    data = dict(temperature_k=params["temperature_k"])
    if params["calculate_ir"] or params["raman_file"]:
        data.update(_optical(solver, params))
    if params["scattering_qpoints"] is not None:
        data.update(_scattering(solver, params, engine.mesh))
    np.savez(prefix + "response.npz", **data)
    if "gamma_thz" in data:
        keys = [k for k in ("gamma_thz", "ir", "raman_activity", "raman") if k in data]
        np.savetxt(
            prefix + "optical.dat",
            np.column_stack([data[k] for k in keys]),
            header=" ".join(keys),
        )
    if "ins" in data:
        rows = np.column_stack(
            (
                np.repeat(data["momentum"], solver.dim, axis=0),
                data["scattering_thz"].ravel(),
                data["ins"].ravel(),
                data["ixs"].ravel(),
            )
        )
        np.savetxt(prefix + "inelastic.dat", rows, header="Q1 Q2 Q3 THz INS IXS")
    if params.get("auto_plot", True):
        from canvas.phonon.mode_plots import response_plots

        response_plots(data, prefix, engine.smearing)
    return data
