"""Analyze fixed-cell MD trajectories on a commensurate harmonic q path."""

from pathlib import Path

import numpy as np

from canvas.core.geometry import minimum_image
from canvas.md.dynamics import _scattering_transform, compute_intermediate_scattering
from canvas.md.trajectory import _parse_extxyz_trajectory
from canvas.phonon.mode_analysis import _groups, _overlaps
from canvas.phonon.spectra import fit_peak, kinetic_spectrum, project_velocities
from canvas.phonon.tdep import TDEPEngine


def _read(params, sc):
    path = Path(params["spectrum_file"])
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            required = {
                "positions",
                "velocities",
                "temperatures",
                "timestep_fs",
                "cell",
                "elements",
            }
            if required.difference(data):
                raise ValueError(
                    f"Missing trajectory fields: {sorted(required - set(data))}"
                )
            x, v, forces = data["positions"], data["velocities"], data.get("forces")
            temps = np.asarray(data["temperatures"], float)
            dt = data["timestep_fs"].item()
            cell, elements = data["cell"], data["elements"].tolist()
            if cell.shape != (3, 3):
                raise ValueError("Expected a single fixed 3x3 supercell.")
    else:
        meta = {}
        coords, cell, elements, times = _parse_extxyz_trajectory(path, _metadata=meta)
        intervals = np.diff(np.asarray(times, float))
        if not intervals.size or not np.allclose(intervals, intervals[0]):
            raise ValueError("ExtXYZ requires evenly spaced Time values in fs.")
        if tuple(sc.pbc) != meta["pbc"] or meta["velocities"] is None:
            raise ValueError("ExtXYZ requires matching PBC and velocities.")
        x, v = np.asarray(coords)[None], meta["velocities"][None]
        forces = None if meta["forces"] is None else meta["forces"][None]
        dt, temps = intervals[0], np.array([params["temperature_k"]])
    if elements != list(sc.elements) or not np.allclose(
        cell, sc.lattice, rtol=0, atol=1e-6
    ):
        raise ValueError(
            "Trajectory cell and species order must match the IFC supercell."
        )
    if (
        temps.ndim != 1
        or not temps.size
        or not np.isfinite(temps).all()
        or np.any(temps < 0)
        or np.any(np.diff(temps) <= 0)
    ):
        raise ValueError("Expected increasing, nonnegative temperatures in K.")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Require positive sampling interval in fs.")
    if (
        x.ndim != 4
        or x.shape != (len(temps), x.shape[1], sc.num_atoms, 3)
        or x.shape[1] < 2
    ):
        raise ValueError("Expected (temperatures, frames >= 2, atoms, 3).")
    for a in (x, v, forces):
        if a is not None and (
            a.shape != x.shape or a.dtype.kind not in "fiu" or not np.isfinite(a).all()
        ):
            raise ValueError(
                "Trajectory arrays must be finite, real and equally shaped."
            )
    return x, v, forces, temps, dt


def _displacements(fc, x):
    """Check localization around assigned sites, including same-species swaps."""
    sc = fc.supercell
    delta = x - sc.cartesian_coords
    frac = delta @ np.linalg.inv(sc.lattice)
    periodic = np.asarray(sc.pbc, bool)
    frac[..., periodic] -= np.rint(frac[..., periodic])
    disp = frac @ sc.lattice
    # Bound each displacement by half the nearest distinct site separation.
    if sc.num_atoms > 1:
        for site in range(fc.primitive.num_atoms):
            ids = np.flatnonzero(fc.prim_indices == site)
            offsets = sc.cartesian_coords - sc.cartesian_coords[ids[0]]
            pairs = minimum_image(
                np.delete(offsets, ids[0], axis=0), sc.lattice, sc.pbc
            )
            limit = np.linalg.norm(pairs, axis=-1).min() / 2
            if np.max(np.linalg.norm(disp[:, :, ids], axis=-1)) >= limit:
                raise ValueError(
                    "Check site ordering, drift or diffusion in MD frames."
                )
    return disp


def _thermal(engine, fc, temperature, displacement, forces):
    params = engine.params
    fit = TDEPEngine(
        fc.primitive,
        engine.potential,
        fc.supercell_matrix,
        temperature,
        fc,
        asr_mode=params["asr_type"],
        ridge_alpha=params["tdep_ridge_alpha"],
        tdep_symmetrize=params["tdep_symmetrize"],
        symmetry_prec=params["symmetry_prec"],
    )
    step = params["tdep_stride"]
    fitted = fit.fit_force_constants(displacement[::step], forces[::step])
    diagnostics = fit.fit_diagnostics
    rank = min(item["data_rank"] for item in diagnostics["rank_by_basis"])
    solver = engine._make_solver(fitted) if rank >= 3 * fit.num_sc - 3 else None
    return solver, rank, diagnostics["force_rmse_ev_per_angstrom"]


def analyze_spectra(engine, solver, prefix):
    """Return and save temperature-resolved spectra in the harmonic basis."""
    params, fc = engine.params, solver.fc
    q = np.reshape(params["spectrum_qpoints"], (-1, 3))
    cart = q @ fc.primitive.reciprocal_lattice
    x, v, forces, temps, dt = _read(params, fc.supercell)
    if forces is not None:
        if x.shape[1] <= params["tdep_stride"]:
            raise ValueError("Reduce tdep_stride to retain at least two force frames.")
        if params["asr_type"] == "stress_free":
            raise ValueError("Force fitting does not support stress_free ASR.")
    disp = _displacements(fc, x)
    nt, n = x.shape[:2]
    shape = (nt, len(q), 3 * fc.primitive.num_atoms)
    harmonic = [solver.solve_eigenvalues(k) for k in cart]
    data = dict(
        temperatures=temps,
        q_fractional=q,
        lag_ps=np.arange(n) * dt / 1000,
        harmonic_thz=np.array([h[0] for h in harmonic]),
        tdep_rank=np.full(nt, np.nan),
        force_rmse=np.full(nt, np.nan),
        status=np.empty(shape, dtype="U20"),
        velocity=np.empty((*shape, n), complex),
        mode_sed=np.empty((*shape, n // 2 + 1)),
        intermediate=np.empty((*shape[:2], n), complex),
        dynamic=np.empty((*shape[:2], 2 * n - 1)),
    )
    keys = ("md_thz", "fwhm_thz", "lifetime_ps", "r_squared")
    for key in (*keys, "tdep_thz", "overlap"):
        data[key] = np.full(shape, np.nan)
    for t, temp in enumerate(temps):
        thermal = None
        if forces is not None:
            thermal, data["tdep_rank"][t], data["force_rmse"][t] = _thermal(
                engine, fc, temp, disp[t], forces[t]
            )
        for i, k in enumerate(cart):
            _, corr = compute_intermediate_scattering(
                x[t], np.arange(fc.supercell.num_atoms), k, coherent=True
            )
            data["scattering_thz"], dynamic = _scattering_transform(
                corr, dt, "hann", "native"
            )
            data["intermediate"][t, i] = corr[:, 0]
            data["dynamic"][t, i] = dynamic[:, 0]
            freq, basis = harmonic[i]
            groups = _groups(freq, 1e-5)
            if thermal is not None:
                renorm, right = thermal.solve_eigenvalues(k)
                order, scores = _overlaps(basis, right, groups, _groups(renorm, 1e-5))
                data["tdep_thz"][t, i] = renorm[order]
                data["overlap"][t, i] = scores
            velocity = project_velocities(solver, v[t], k, basis)
            grid, power = kinetic_spectrum(velocity, dt)
            data["velocity"][t, i] = velocity.T
            data["mode_sed"][t, i] = power.T
            data["frequency_thz"] = grid
            for ids in groups:
                ref = freq[ids].mean()
                if ref <= 1e-5:
                    data["status"][t, i, ids] = "nonpositive"
                    continue
                fit = fit_peak(
                    grid,
                    power[:, ids].mean(axis=1),
                    ref,
                    params["spectrum_half_window"],
                )
                for name, value in zip(keys, fit):
                    data[name][t, i, ids] = value
                data["status"][t, i, ids] = fit[-1]
    data["sed"] = data["mode_sed"].sum(axis=2)
    _export(data, prefix, params.get("auto_plot", True))
    return data


def _export(data, prefix, plot):
    np.savez(prefix + "spectra.npz", **data)
    keys = ("tdep_thz", "overlap", "md_thz", "fwhm_thz", "lifetime_ps", "r_squared")
    with open(prefix + "spectra.dat", "w", encoding="utf-8") as stream:
        print("# T_K iq q1 q2 q3 mode harmonic_thz", *keys, "status", file=stream)
        for t, i, j in np.ndindex(data["status"].shape):
            print(
                data["temperatures"][t],
                i + 1,
                *data["q_fractional"][i],
                j + 1,
                data["harmonic_thz"][i, j],
                *(data[k][t, i, j] for k in keys),
                data["status"][t, i, j],
                file=stream,
            )
    if plot:
        from canvas.phonon.mode_plots import spectrum_plots

        spectrum_plots(data, prefix)
