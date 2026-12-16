"""Finite monatomic crystal in the Einstein molecule convention."""

import numpy as np

from canvas.constants import AMU_TO_KG, EV_TO_JOULE, PLANCK_CONSTANT_SI


def release_anchor(params, data, kt):
    """Restore translations and the anchor momentum of an equivalent-site solid."""
    n = params["site_count"]
    volume = params["volume_a3"]
    mass = params["anchor_mass_amu"]
    if type(n) is not int or n < 2 or len(params["reference_thz"]) != 3 * (n - 1):
        raise ValueError("Need site_count >= 2 and 3(N-1) pinned frequencies.")
    if any(
        type(x) not in (float, int) or not np.isfinite(x) or x <= 0
        for x in (volume, mass)
    ):
        raise ValueError("Supply positive volume_a3 and anchor_mass_amu.")
    wavelength = (
        1e10
        * PLANCK_CONSTANT_SI
        / np.sqrt(2 * np.pi * mass * AMU_TO_KG * kt * EV_TO_JOULE)
    )
    correction = -kt * np.log(volume / (n * wavelength**3))
    total = data["pinned_free_energy_ev"] + correction
    data.update(
        site_count=n,
        volume_a3=volume,
        thermal_wavelength_a=wavelength,
        anchor_correction_ev=correction,
        absolute_free_energy_ev=total,
        free_energy_ev_atom=total / n,
    )
    if params["size_series"]:
        rows = np.asarray(params["size_series"])
        if (
            rows.ndim != 2
            or rows.shape[1] != 2
            or rows.dtype.kind not in "iuf"
            or not np.isfinite(rows).all()
        ):
            raise ValueError("Supply additional [N, absolute F/N in eV] pairs.")
        sizes, energies = np.vstack((rows, [n, total / n])).T
        if (
            len(set(sizes)) != len(sizes)
            or np.any(sizes < 2)
            or np.any(sizes != np.floor(sizes))
        ):
            raise ValueError(
                "Size extrapolation requires distinct integer site counts >= 2."
            )
        fit = np.polyfit(1 / sizes, energies, 1)
        data.update(
            infinite_size_ev_atom=fit[1],
            size_slope_ev=fit[0],
            size_residuals_ev_atom=(energies - np.polyval(fit, 1 / sizes)).tolist(),
        )
