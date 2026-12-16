"""Independent checks of lag-wise pooling and replica uncertainty."""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.constants import Boltzmann, elementary_charge

from canvas.io.config import read_input
from canvas.md.analysis import export_selected_analyses
from canvas.md.result import MDResult
from canvas.md.schema import resolve_md_params
from canvas.md.transport_convergence import pool_transport


DT_PS = .004
TEMPERATURE = 300.
CELL = 20 * np.eye(3)
TAU_PS = .02
DIFFUSION_A2_PS = .18
CHARGES = {"Li": 1, "F": -1}
FIT_PS = (.12, .22)
GK_PS = (.12, .20)


def langevin_replica(frames, seed):
    """Joint exact updates of velocity and displacement for two ideal ions."""
    rng = np.random.default_rng(seed)
    a = np.exp(-DT_PS / TAU_PS)
    var_v = DIFFUSION_A2_PS / TAU_PS
    noise_v = np.sqrt(var_v * (1 - a**2))
    # Exact covariance of the integrated and endpoint velocity noises.
    shared = DIFFUSION_A2_PS * (1 - a)**2 / noise_v
    var_x = 2 * DIFFUSION_A2_PS * (
        DT_PS - 2 * TAU_PS * (1 - a) + .5 * TAU_PS * (1 - a**2)
    )
    separate = np.sqrt(var_x - shared**2)
    v = np.empty((frames, 2, 3))
    v[0] = rng.normal(scale=np.sqrt(var_v), size=(2, 3))
    x = np.zeros_like(v)
    z = rng.standard_normal((frames - 1, 2, 2, 3))
    for i, (common, independent) in enumerate(z, 1):
        x[i] = x[i-1] + TAU_PS * (1 - a) * v[i-1] + shared*common + separate*independent
        v[i] = a * v[i-1] + noise_v * common
    zeros = np.zeros(frames)
    return MDResult(
        ensemble="nvt", time_points_fs=np.arange(frames) * DT_PS * 1000,
        potential_energies=zeros, kinetic_energies=zeros, temperatures=zeros,
        pressures=zeros, volumes=np.full(frames, 20**3), conserved_quantities=zeros,
        trajectory_coords=x, trajectory_cells=np.broadcast_to(CELL, (frames, 3, 3)),
        elements=["Li", "F"], trajectory_velocities=v / 1000,
        thermodynamic_data_available=False,
    )


def direct_sums(result, lag_limit):
    """Sum unnormalized correlations by enumerating each origin within a replica."""
    coordinates = result.trajectory_coords
    v = result.trajectory_velocities
    total_velocity = (v[:, 0] - v[:, 1]) * 1000
    terms = []
    for lag in range(lag_limit + 1):
        origins = len(v) - lag
        dr = coordinates[lag:] - coordinates[:origins]
        collective = dr[:, 0] - dr[:, 1]
        terms.append((
            np.sum(dr**2),
            np.sum(collective**2),
            np.sum(total_velocity[:origins] * total_velocity[lag:]),
        ))
    return np.asarray(terms)


def direct_estimates(sums, origins, fit, window):
    """Fit and integrate from independent raw sums using explicit scalar formulas."""
    curves = sums / origins[:, None]
    dt = DT_PS
    factor = elementary_charge**2 * 1e-8 / (3 * 20**3 * 1e-30 * Boltzmann * TEMPERATURE)
    lag = np.arange(fit[0], fit[1] + 1)
    t = dt * (lag - lag.mean())
    ne, charge = (t @ curves[lag, :2]) / (t @ t) * factor / 2
    acf = curves[:, 2]
    sigma = np.r_[0., np.cumsum(acf[:-1] + acf[1:]) * dt * factor / 2]
    return np.array([ne, charge, sigma[window[0]:window[1]+1].mean(), ne / charge])


class TransportConvergenceTests(unittest.TestCase):
    def test_langevin_pool_and_delete_one_replica_errors(self):
        frames = np.array([5101, 6553, 8009, 10111, 13109, 17011, 20323, 23117])
        results = [langevin_replica(n, seed) for seed, n in enumerate(frames, 621)]
        output = pool_transport(
            results, CHARGES, TEMPERATURE, fit_window_ps=FIT_PS,
            integration_window_ps=GK_PS,
        )
        fit, gk = output["fit_lag_indices"], output["integration_lag_indices"]
        max_lag = max(fit[1], gk[1])
        origins = frames[:, None] - np.arange(max_lag + 1)
        np.testing.assert_array_equal(output["replica_origin_counts"], origins)
        np.testing.assert_array_equal(output["origin_counts"], origins.sum(axis=0))
        sums = np.stack([direct_sums(result, max_lag) for result in results])
        total = sums.sum(axis=0)
        curves = total / origins.sum(axis=0)[:, None]
        for index, key in enumerate(("self_weighted_msd_a2", "charge_msd_e2_a2",
                                     "current_acf_e2_a2_ps2")):
            np.testing.assert_allclose(output[key], curves[:, index], atol=1e-11, rtol=0)
        target = direct_estimates(total, origins.sum(axis=0), fit, gk)
        flat = lambda row: np.asarray(tuple(row.values()))
        np.testing.assert_allclose(flat(output["estimates"]), target, atol=1e-10, rtol=0)
        leave_one_out = np.array([
            direct_estimates(total - sums[i], (origins.sum(axis=0) - origins[i]), fit, gk)
            for i in range(len(results))
        ])
        np.testing.assert_allclose(
            [flat(row) for row in output["leave_one_out"]], leave_one_out, atol=1e-10,
        )
        d = leave_one_out - leave_one_out.mean(axis=0)
        se = np.sqrt((len(results) - 1) / len(results) * np.sum(d * d, axis=0))
        uncertainty = output["across_replica_uncertainty"]
        np.testing.assert_allclose([value["standard_error"] for value in uncertainty.values()],
                                   se, atol=1e-10, rtol=0)
        analytical = (2 * DIFFUSION_A2_PS * 1e-8 * elementary_charge**2
                      / (20**3 * 1e-30 * Boltzmann * TEMPERATURE))
        np.testing.assert_allclose(target[:3], analytical, rtol=.12)
        self.assertAlmostEqual(target[-1], 1., delta=.12)
        # Pooled observables are recomputed from curves, not averaged as fitted scalars.
        naive = np.mean([flat(rep["estimates"]) for rep in output["replicas"]], axis=0)
        self.assertGreater(abs(naive[2] - target[2]), 1e-4)

    def test_scan_keeps_windows_and_refuses_overlapping_replicas(self):
        result = langevin_replica(481, 9)
        opts = {"fit_window_ps": FIT_PS, "integration_window_ps": GK_PS}
        scan = result.calculate_transport_convergence(
            CHARGES, TEMPERATURE, frame_counts=[100, 240, 481], **opts,
        )
        self.assertEqual(scan["fit_lag_indices"], [30, 55])
        self.assertEqual(scan["integration_lag_indices"], [30, 50])
        self.assertIsNone(scan["prefixes"][0]["mean_sampled_temperature_k"])
        for row in scan["prefixes"]:
            self.assertEqual(row["einstein_diagnostics"]["fit"]["lag_indices"], [30, 55])
        with self.assertRaisesRegex(ValueError, "Duplicate or overlapping"):
            pool_transport([result, replace(result)], CHARGES, TEMPERATURE, **opts)
        other = langevin_replica(240, 15)
        pooled = pool_transport([result, other], CHARGES, TEMPERATURE, **opts)
        self.assertTrue(all(v["status"] == "insufficient_replicas"
                            for v in pooled["across_replica_uncertainty"].values()))
        incompatible = replace(other, trajectory_cells=other.trajectory_cells * 1.01)
        with self.assertRaisesRegex(ValueError, "fixed cell"):
            pool_transport([result, incompatible], CHARGES, TEMPERATURE, **opts)

    def test_copied_offset_windows_and_independent_restarts(self):
        source = langevin_replica(500, 41)
        kwargs = dict(fit_window_ps=FIT_PS, integration_window_ps=GK_PS)

        def segment(start):
            section = slice(start, start + 300)
            return replace(
                source, time_points_fs=source.time_points_fs[:300],
                trajectory_cells=source.trajectory_cells[section],
                trajectory_coords=source.trajectory_coords[section].copy(),
                trajectory_velocities=source.trajectory_velocities[section].copy(),
            )

        copies = [segment(i) for i in (0, 40, 80)]
        with self.assertRaisesRegex(ValueError, "replicas 1 and 2 share"):
            pool_transport(copies, CHARGES, TEMPERATURE, **kwargs)
        other = langevin_replica(300, 42)
        other.trajectory_velocities[0] = copies[0].trajectory_velocities[0]
        pool_transport([copies[0], other], CHARGES, TEMPERATURE, **kwargs)
        # Equal velocities alone do not identify a phase-space transition.
        shifted = replace(other, trajectory_velocities=copies[0].trajectory_velocities.copy())
        pool_transport([copies[0], shifted], CHARGES, TEMPERATURE, **kwargs)

    def test_file_aliases_and_separately_saved_segments(self):
        result = langevin_replica(500, 41)
        kwargs = dict(fit_window_ps=FIT_PS, integration_window_ps=GK_PS)
        with TemporaryDirectory() as directory:
            first = Path(directory) / "run.extxyz"
            result.export_extxyz(first)
            alias = first.with_name("alias.extxyz")
            alias.hardlink_to(first)
            lhs = MDResult.from_extxyz(first, end_frame=200)
            rhs = MDResult.from_extxyz(alias, skip_frames=250)
            with self.assertRaisesRegex(ValueError, "same trajectory file"):
                pool_transport([lhs, rhs], CHARGES, TEMPERATURE, **kwargs)
            continuation = MDResult.from_multiple_extxyz([alias])
            with self.assertRaisesRegex(ValueError, "same trajectory file"):
                pool_transport([rhs, continuation], CHARGES, TEMPERATURE, **kwargs)
            second = first.with_name("copy.extxyz")
            second.write_bytes(first.read_bytes())
            rhs = MDResult.from_extxyz(second, skip_frames=170)
            with self.assertRaisesRegex(ValueError, "share a transition"):
                pool_transport([lhs, rhs], CHARGES, TEMPERATURE, **kwargs)

    def test_scan_configuration_export(self):
        result = langevin_replica(240, 10)
        method = "transport_convergence"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            options = root / "options.json"
            options.write_text(json.dumps({method: {
                "charges_e": CHARGES, "temperature_k": TEMPERATURE,
                "fit_window_ps": FIT_PS, "integration_window_ps": GK_PS,
            }}))
            settings = {
                "calculate_transport_convergence": True,
                "analysis_options_file": str(options), "output_prefix": str(root / "md"),
            }
            ini, js = root / "task.in", root / "task.json"
            ini.write_text("[MD]\n" + "".join(f"{k} = {v}\n" for k, v in settings.items()))
            js.write_text(json.dumps({"system": {"task_type": "md"}, "md": settings}))
            for path in (ini, js):
                supplied = read_input(str(path), explicit_only=True)
                exports = export_selected_analyses(result, resolve_md_params(supplied))
                report = json.loads(Path(exports[method]).read_text())["result"]
                self.assertEqual(report["mode"], "nested_prefixes")
                self.assertEqual(len(report["prefixes"]), 3)


if __name__ == "__main__":
    unittest.main()
