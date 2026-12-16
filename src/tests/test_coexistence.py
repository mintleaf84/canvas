"""Analytical tests for signed velocities and the melting bracket."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.stats import t as student_t

from canvas.coexistence.analysis import (
    _crossings, fit_interface_displacement, interface_displacements,
    measure_velocity, melting_bracket,
)
from canvas.coexistence.engine import run_coexistence
from canvas.coexistence.schema import resolve_coexistence_params
from canvas.core.structure import Structure
from canvas.io.config import read_input
from canvas.io.json_config import parse_json_config
from canvas.io.template import TemplateEmitter
from canvas.md.barostat import affine_matrices, strain_basis
from canvas.potentials.lennard_jones import LennardJonesPotential


class CoexistenceTests(unittest.TestCase):
    def test_independent_lattice_motion_at_wrapped_interfaces(self):
        # Each half of the crystal strains differently. Both phase IDs and
        # the number of solid atoms are fixed, even when the right edge wraps.
        time_ps = np.arange(121.0)
        material = (np.arange(4000) + 0.5) / 4000
        cells = np.tile(np.diag([15.0, 15.0, 100.0]), (len(time_ps), 1, 1))
        coords = np.zeros((len(time_ps), len(material), 3))
        solid = np.tile((material > 0.2) & (material < 0.65), (len(time_ps), 1))
        for i, t in enumerate(time_ps):
            mapped = np.interp(
                material, [0, 0.2, 0.43, 0.65, 1],
                [0, 0.2 - 0.0008 * t, 0.43 + 0.0003 * t, 0.65 + 0.0013 * t, 1],
            )
            coords[i, :, 2] = 100 * ((mapped + 0.28 + 0.03 * t) % 1)
        with patch("canvas.coexistence.analysis.compute_crystallinity",
                   return_value={"solid_like": solid}):
            for bins in (100, 400):
                tracked = measure_velocity(
                    1000 * time_ps, coords, cells, 3.6, [0, 120], bins, 0.5,
                )
                self.assertEqual(tracked["valid_frames"], len(time_ps))
                result = fit_interface_displacement(
                    time_ps[:11], tracked["displacement_angstrom"][:11], [0, 10],
                )
                velocities = np.asarray(result["interface_velocities_m_s"])
                self.assertLess(np.max(np.abs(velocities)), 1)
                shifts = np.asarray(tracked["lattice_step_fractional"][:10])
                np.testing.assert_allclose(shifts.mean(axis=0), [.0292, .0313],
                                           atol=5e-6)
                # The 11 frames recover the raw drift, but bin crossings limit
                # precision at the default 1 m/s equivalence margin.
                self.assertEqual(result["stationarity_status"], "insufficient_data")
                self.assertEqual(result["stationarity_reason"],
                                 "uncertainty_overlaps_tolerance")
                for interval in result["interface_velocity_ci_m_s"]:
                    self.assertLessEqual(interval[0], 0)
                    self.assertGreaterEqual(interval[1], 0)
                if bins == 400:
                    self.assertEqual(tracked["stationarity_status"], "steady")
                    np.testing.assert_allclose(tracked["interface_velocities_m_s"],
                                               [0, 0], atol=1.)

    def test_local_correction_keeps_phase_conversion_on_each_face(self):
        material = (np.arange(8000) + 0.5) / 8000
        t = np.arange(21.0)[:, None]
        lattice_motion = np.interp(material, [0, .15, .42, .48, .83, 1],
                                   [0, -.001, -.001, .002, .002, 0])
        coords = np.zeros((len(t), len(material), 3))
        coords[:, :, 2] = 100 * ((material + t * (0.05 + lattice_motion)) % 1)
        solid = (material > .27 - .002 * t) & (material < .65 + .003 * t)
        with patch("canvas.coexistence.analysis.compute_crystallinity",
                   return_value={"solid_like": solid}):
            result = measure_velocity(t.ravel() * 1000, coords, np.diag([15, 15, 100]),
                                      3.6, [0, 20], 400, .5)
        short = fit_interface_displacement(t.ravel(), result["displacement_angstrom"],
                                           [0, 10])
        np.testing.assert_allclose(short["interface_velocities_m_s"], [20, 30], atol=1)
        self.assertEqual(short["stationarity_status"], "insufficient_data")
        self.assertEqual(result["stationarity_status"], "steady")
        np.testing.assert_allclose(result["interface_velocities_m_s"], [20, 30], atol=1)

    def test_missing_side_reference_cannot_use_the_other_side(self):
        grid = (np.arange(4000) + .5) / 4000
        coords = np.zeros((2, len(grid), 3))
        coords[0, :, 2] = 100 * grid
        coords[1, :, 2] = 100 * np.r_[grid[1000:2000], grid[:1000], grid[2000:]]
        solid = (coords[:, :, 2] > 25) & (coords[:, :, 2] < 75)
        with patch("canvas.coexistence.analysis.compute_crystallinity",
                   return_value={"solid_like": solid}):
            result = measure_velocity([0, 100], coords, np.diag([15, 15, 100]),
                                      3.6, [0, 1], 100, .5)
        self.assertIn("left solid lattice reference unresolved", result["stop_reason"])
        self.assertIsNone(result["velocity_m_s"])

    def test_half_window_screen_checks_each_side_and_preserves_slopes(self):
        t = np.arange(11.0)
        left = np.minimum(t, 5) - 0.5 * np.maximum(t - 5, 0)
        data = np.column_stack((left, 0.5 * t - left))
        fit = fit_interface_displacement(t, data, [0, 10])
        self.assertAlmostEqual(fit["raw_velocity_m_s"], 25.0)
        np.testing.assert_allclose(fit["half_window_velocity_m_s"], [25, 25])
        self.assertEqual(fit["stationarity_status"], "nonstationary")
        self.assertIsNone(fit["velocity_m_s"])
        self.assertEqual(fit["nonstationary_interfaces"], ["left", "right"])
        # A jump between two flat halves biases the full-window slope.
        jump = np.repeat((t > 5)[:, None], 2, axis=1).astype(float)
        stepped = fit_interface_displacement(t, jump, [0, 10])
        self.assertEqual(stepped["stationarity_status"], "nonstationary")
        np.testing.assert_allclose(stepped["half_window_velocity_m_s"], 0)
        # Different time-independent velocities at the two faces are valid.
        steady = fit_interface_displacement(t, np.column_stack((0.2 * t, 0.8 * t)),
                                            [0, 10])
        self.assertEqual(steady["stationarity_status"], "steady")
        np.testing.assert_allclose(steady["interface_velocities_m_s"], [20, 80])
        self.assertAlmostEqual(steady["velocity_m_s"], 50.0)

    def test_stationarity_resolution_and_missing_samples(self):
        t = np.arange(11.0)
        motion = 0.1 * t + 0.01 * np.maximum(t - 5, 0)
        data = np.column_stack((motion, motion))
        for threshold, expected in ((0.8, "nonstationary"), (1.2, "steady")):
            fit = fit_interface_displacement(
                t, data, [0, 10], steady_velocity_tolerance_m_s=threshold,
                steady_velocity_relative_tolerance=0,
            )
            self.assertEqual(fit["stationarity_status"], expected)
        # A single observation in the second half cannot resolve its slope.
        uneven = np.array([0, 1, 2, 3, 4, 10], dtype=float)
        fit = fit_interface_displacement(uneven, np.column_stack((uneven, uneven)),
                                         [0, 10])
        self.assertEqual(fit["stationarity_status"], "insufficient_data")
        self.assertIsNotNone(fit["raw_velocity_m_s"])
        self.assertIsNone(fit["velocity_m_s"])
        for absolute, relative in ((-1, .25), (1, np.nan), (0, 0)):
            with self.assertRaises(ValueError):
                resolve_coexistence_params({
                    "steady_velocity_tolerance_m_s": absolute,
                    "steady_velocity_relative_tolerance": relative,
                })

    def test_uncertainty_is_not_evidence_of_changing_velocity(self):
        time = np.arange(81) / 5
        rng = np.random.default_rng(3327)
        noise = np.r_[0., np.cumsum(rng.normal(0, .12, len(time) - 1))]
        constant = .1 * time
        fit = fit_interface_displacement(
            time, np.column_stack((constant, constant + noise)), [0, 16],
        )
        self.assertEqual(fit["stationarity_status"], "insufficient_data")
        self.assertEqual(fit["stationarity_by_interface"],
                         ["steady", "insufficient_data"])
        self.assertIsNotNone(fit["raw_velocity_m_s"])
        self.assertIsNone(fit["velocity_m_s"])
        # Conclusive drift at one face survives uncertainty at the other.
        reversal = np.minimum(time, 8.) - np.maximum(time - 8., 0.)
        fit = fit_interface_displacement(
            time, np.column_stack((reversal, constant + noise)), [0, 16],
        )
        self.assertEqual(fit["stationarity_status"], "nonstationary")
        self.assertEqual(fit["nonstationary_interfaces"], ["left"])

    def test_internal_gap_does_not_certify_a_velocity(self):
        time = np.array([0., .5, 1., 1.5, 8.5, 9., 9.5, 10.])
        fit = fit_interface_displacement(time, np.column_stack((time, time)), [0, 10])
        self.assertEqual(fit["stationarity_status"], "insufficient_data")
        self.assertEqual(fit["stationarity_reason"], "gap_in_fit_window")
        self.assertAlmostEqual(fit["raw_velocity_m_s"], 100.)

    def test_regular_joint_intervals_reproduce_and_exchange_faces(self):
        rng = np.random.default_rng(60231)
        time = np.arange(161) / 5
        motion = np.cumsum(rng.normal(size=(len(time), 2)), axis=0)
        motion[:, 1] += .6 * motion[:, 0]

        def fit(t, x):
            return fit_interface_displacement(t, x, t[[0, -1]])

        def widths(result):
            intervals = [result["interface_velocity_ci_m_s"],
                         *result["stationarity_contrast_ci_m_s"].values()]
            return np.diff(intervals, axis=-1)[..., 0] / 2

        result = fit(time, motion)
        self.assertEqual(result, fit(time, motion))
        half = widths(result)
        np.testing.assert_allclose(widths(fit(time, motion[:, ::-1])), half[:, ::-1])
        np.testing.assert_allclose(widths(fit(2 * time, motion)), half / 2)
        # The same paired noise scale multiplies all four OLS weight norms.
        slopes = []
        cumulative = np.tri(len(time), len(time) - 1, k=-1)
        for mask in (time >= 0, time <= 16, time > 16):
            design = np.column_stack((time[mask], np.ones(mask.sum())))
            slopes.append(np.linalg.lstsq(design, cumulative[mask], rcond=None)[0][0])
        full, first, last = slopes
        norms = np.linalg.norm([full, last - first, first - full, last - full],
                               axis=1)
        np.testing.assert_allclose(half, norms[:, None] / norms[0] * half[0])

    def test_regular_intervals_respect_increment_persistence(self):
        rng = np.random.default_rng(200731)
        time = np.arange(241) / 5
        innovations = rng.standard_normal(240)
        persistent = innovations.copy()
        for i in range(1, len(persistent)):
            persistent[i] += .85 * persistent[i - 1]
        # Equal variance, opposite lag-one correlation and identical faces.
        widths = []
        for steps in (persistent, persistent * (-1.)**np.arange(len(persistent))):
            x = np.r_[0., np.cumsum(steps / steps.std())]
            fit = fit_interface_displacement(time, np.column_stack((x, x)), [0, 48])
            contrasts = fit["stationarity_contrast_ci_m_s"]
            intervals = np.array(contrasts["late_minus_early"])
            np.testing.assert_allclose(intervals[0], intervals[1])
            widths.append(np.ptp(intervals[0]))
        self.assertGreater(widths[1], 0.)
        self.assertGreater(widths[0], 3 * widths[1])

    def test_regular_clean_ramp_and_midpoint_step(self):
        time = np.arange(161) / 5
        cases = (
            (.1 * time, "steady"),
            (-.2 * time + .3 * time**2 / time[-1], "nonstationary"),
            ((time > 16).astype(float), "nonstationary"),
        )
        for signal, expected in cases:
            data = np.column_stack((signal, np.zeros_like(time)))
            fit = fit_interface_displacement(time, data, [0, 32])
            self.assertEqual(fit["stationarity_by_interface"], [expected, "steady"])
            self.assertEqual(fit["stationarity_status"], expected)
            self.assertEqual(fit["velocity_m_s"] is None, expected != "steady")

    def test_regular_screen_keeps_absolute_and_relative_margins(self):
        time = np.arange(161) / 5
        for speed, tolerance in ((0., 1.), (20., 5.)):
            for factor, status in ((.99, "steady"), (1.01, "nonstationary")):
                # Equal and opposite deviations leave the full slope unchanged.
                change = factor * tolerance
                x = (speed * time + .5 * change * abs(time - 16)) / 100
                data = np.column_stack((x, x))
                fit = fit_interface_displacement(time, data, [0, 32])
                np.testing.assert_allclose(fit["stationarity_tolerance_m_s"], tolerance)
                self.assertEqual(fit["stationarity_status"], status)

    def test_velocity_intervals_match_dense_covariance_on_irregular_times(self):
        rng = np.random.default_rng(817)
        time = np.r_[0., np.cumsum(rng.uniform(.8, 1.1, 60))]
        distance = np.cumsum(rng.normal(size=(len(time), 2)), axis=0)
        fit = fit_interface_displacement(time, distance, time[[0, -1]])
        first = time <= time[-1] / 2
        cumulative = np.tri(len(time), len(time) - 1, k=-1)
        weights = []
        residual = np.empty_like(distance)
        for mask in (np.ones(len(time), dtype=bool), first, ~first):
            design = np.column_stack((time[mask], np.ones(mask.sum())))
            weights.append(100 * np.linalg.lstsq(design, cumulative[mask],
                                                 rcond=None)[0][0])
            coefficients = np.linalg.lstsq(design, distance[mask], rcond=None)[0]
            residual[mask] = distance[mask] - design @ coefficients
        full, early, late = weights
        centers = (time[1:] + time[:-1]) / 2
        kernel = np.maximum(0, 1 - abs(centers[:, None] - centers)
                            / fit["stationarity_bandwidth_ps"])
        m = min(first.sum(), (~first).sum()) - 1
        factor = student_t.ppf(1 - .05 / 16, fit["stationarity_df"])
        intervals = [fit["interface_velocity_ci_m_s"],
                     *fit["stationarity_contrast_ci_m_s"].values()]
        for w, interval in zip((full, late - early, early - full, late - full),
                               intervals):
            score = w[:, None] * np.diff(residual, axis=0)
            variance = np.maximum((score**2).sum(axis=0),
                                  np.diag(score.T @ kernel @ score))
            expected = factor * np.sqrt(variance * m / (m - 1))
            np.testing.assert_allclose(np.diff(interval, axis=1).ravel() / 2,
                                       expected, rtol=1e-12)

    def test_large_periodic_drift_and_bin_roundoff(self):
        for drift, end in ((.49, [.67, .11]), (-.49, [.69, .13])):
            displacement = interface_displacements(
                np.array([[.2, .6], end]), np.array([100., 100.]), np.array([drift]),
            )
            np.testing.assert_allclose(displacement[-1], [2., 2.], atol=1e-11)
        grid = (np.arange(1000) + .5) / 1000
        labels = np.r_[(grid < .25) | (grid > .8), True]
        expected_edges, expected_profile = _crossings(np.r_[grid, 0.], labels, 32, .5)
        for boundary in (-1e-18, 0., 1.):
            edges, profile = _crossings(np.r_[grid, boundary] % 1, labels, 32, .5)
            np.testing.assert_array_equal(edges, expected_edges)
            np.testing.assert_array_equal(profile, expected_profile)

    def test_fit_conditions_and_prepared_replica_identity(self):
        fractions = np.indices((2, 2, 4)).reshape(3, -1).T / [2, 2, 4] + .037
        slab = Structure(np.diag([12., 12., 26.]), ["Ar"] * len(fractions),
                         fractions, backend="native")
        slab.velocities = np.zeros_like(fractions)
        potential = LennardJonesPotential()
        config = dict(
            temperature_grid_k=[70., 80.], fit_window_ps=[.004, .014],
            production_steps=9, trajectory_interval=1, settle_steps=0,
            replicas=3, auto_plot=False,
        )

        def production(temperature, pressure):
            # Entire-run averages differ from the fit-window averages.
            temperatures = np.full(10, 300.)
            temperatures[2:8] = temperature
            stress = np.zeros((10, 3, 3))
            stress[2:8, 2, 2] = pressure
            return SimpleNamespace(
                time_points_fs=np.arange(10) * 2.,
                trajectory_times_fs=np.arange(10) * 2.,
                temperatures=temperatures, pressure_tensors_gpa=stress,
                trajectory_coords=None, trajectory_cells=None,
            )

        cases = ("temperature", "pressure", "nonstationary", "uncertain", "accepted")
        for case in cases:
            expected_status = {
                "temperature": "fit_window_temperature_outside_tolerance",
                "pressure": "fit_window_normal_pressure_outside_tolerance",
                "nonstationary": "accepted",
                "uncertain": "accepted",
                "accepted": "accepted",
            }[case]
            with self.subTest(case=case), tempfile.TemporaryDirectory() as folder:
                options = dict(config, output_directory=folder)
                sequence = [70.] * 3 + [80.] * 3
                with patch("canvas.coexistence.engine.prepare_slab",
                           return_value=(slab, {})), patch(
                    "canvas.coexistence.engine.MDEngine"
                ) as md, patch("canvas.coexistence.engine.measure_velocity") as velocity:
                    md.return_value.run.side_effect = [
                        production(300. if case == "temperature" else temp,
                                   .2 if case == "pressure" else 0.)
                        for temp in sequence
                    ]
                    t = np.arange(10) * .002
                    motion = (np.minimum(t, .010) if case == "nonstationary"
                              else t.copy())
                    if case == "uncertain":
                        motion[4] += .002
                    velocity.side_effect = [
                        dict(fit_interface_displacement(
                            t, np.column_stack((motion, motion)) * v / 100,
                            config["fit_window_ps"],
                        ), valid_frames=10, stop_reason=None)
                        for v in (9., 10., 11., -9., -10., -11.)
                    ]
                    result = run_coexistence(slab, potential, options)
                    self.assertTrue(all(
                        row["thermodynamic_status"] == expected_status
                        for row in result["replicas"]
                    ))
                    self.assertEqual(
                        result["bracket_k"], [70., 80.] if case == "accepted" else None,
                    )
                    for row in result["replicas"]:
                        self.assertEqual(row["used_for_melting"], case == "accepted")
                        self.assertIsNotNone(row["raw_velocity_m_s"])
                        if case == "uncertain":
                            self.assertEqual(row["stationarity_status"],
                                             "insufficient_data")
                            self.assertEqual(row["stationarity_reason"],
                                             "uncertainty_overlaps_tolerance")
                    if case == "nonstationary":
                        self.assertTrue(all(
                            row["stationarity_status"] == "nonstationary"
                            for row in result["replicas"]
                        ))
                    output = Path(folder)
                    details = json.loads(
                        (output / "t000_r000.interfaces.json").read_text()
                    )
                    self.assertIn("half_window_interface_velocities_m_s", details)
                    self.assertEqual(details["used_for_melting"], case == "accepted")
                    original = output / "t000_r000.prepared.json"
                    different = output / "t001_r002.prepared.json"
                    original.write_bytes(different.read_bytes())
                    with self.assertRaisesRegex(ValueError, "Checkpoint identity"):
                        run_coexistence(slab, potential, dict(options, resume_calc=True))

    def test_rotated_oblique_plane_is_fixed(self):
        rotation = np.array([[.6, 0., -.8], [0., 1., 0.], [.8, 0., .6]])
        cell = np.array([[5., 0., 0.], [1., 4., 0.], [0., 0., 30.]]) @ rotation
        (generator,) = strain_basis(cell, "normal")
        mapped = cell @ affine_matrices(generator, .1)[0]
        np.testing.assert_allclose(mapped[:2], cell[:2], atol=1e-13)
        np.testing.assert_allclose(mapped[2], cell[2] * np.exp(.1))
        cell[2] += cell[0]
        with self.assertRaisesRegex(ValueError, "perpendicular"):
            strain_basis(cell, "normal")

    def test_periodic_drift_and_dilation(self):
        heights = np.array([50., 52., 54., 56.])
        drift = np.array([0., .04, .08, .12])
        growth = np.array([0., .01, .02, .03])
        edges = np.column_stack((.78 + drift - growth, .95 + drift + growth))
        result = interface_displacements(edges % 1, heights, np.diff(drift))
        expected = np.r_[0., np.cumsum(.01 * (heights[1:] + heights[:-1]) / 2)]
        np.testing.assert_allclose(result, np.column_stack((expected, expected)))
        result = interface_displacements(
            (edges - np.column_stack((-growth, growth))) % 1,
            heights,
            np.diff(drift),
        )
        np.testing.assert_allclose(result, 0., atol=1e-13)

    def test_bracket_requires_resolved_replicates(self):
        estimates = {50.: [2., 2.1, 1.9], 60.: [-1., 1., 0.], 70.: [-2., -2.1, -1.9]}
        result = melting_bracket(estimates)
        self.assertEqual(result["bracket_k"], [50., 70.])
        self.assertAlmostEqual(result["melting_temperature_k"], 60.)
        self.assertIsNone(melting_bracket({50.: [2.], 70.: [-2.]})["bracket_k"])
        screened = {temp: [None, *samples, None] for temp, samples in estimates.items()}
        self.assertEqual(melting_bracket(screened), result)


    def test_single_phase_has_no_interfaces(self):
        fractional = (np.arange(1000) + .5) / 1000
        solid = (fractional > .2) & (fractional < .7)
        edges, _ = _crossings(fractional, solid, 40, .5)
        np.testing.assert_allclose(edges, [.2, .7], atol=.001)
        self.assertIsNone(_crossings(fractional, np.ones_like(solid), 40, .5)[0])

    def test_new_task_templates_share_options(self):
        emitter = TemplateEmitter("coexistence")
        manifest = parse_json_config(
            {"system": {"task_type": "coexistence"}, "coexistence": {}},
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "task.in"
            emitter.write(path)
            ini = read_input(path)
        self.assertEqual(
            {k: v for k, v in resolve_coexistence_params(ini).items()
             if k != "output_directory"},
            {k: v for k, v in resolve_coexistence_params(manifest).items()
             if k != "output_directory"},
        )
        overrides = {"steady_velocity_tolerance_m_s": 2.5,
                     "steady_velocity_relative_tolerance": 0.1}
        from_json = parse_json_config({
            "system": {"task_type": "coexistence"}, "coexistence": overrides,
        })
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "task.in"
            path.write_text("[system]\ntask_type = coexistence\n[coexistence]\n"
                            + "\n".join(f"{k} = {v}" for k, v in overrides.items()))
            from_ini = read_input(path)
        for source in (from_ini, from_json):
            params = resolve_coexistence_params(source)
            self.assertEqual({k: params[k] for k in overrides}, overrides)

    def test_prepared_slab_restarts_with_exact_geometry(self):
        # Exercise the real production/checkpoint layers with known initial data.
        fractions = np.indices((2, 2, 4)).reshape(3, -1).T / [2, 2, 4] + .037
        slab = Structure(np.diag([12., 12., 26.]), ["Ar"] * len(fractions),
                         fractions, backend="native")
        slab.velocities = np.zeros_like(fractions)
        potential = LennardJonesPotential()
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(
            io.StringIO()
        ), patch("canvas.coexistence.engine.prepare_slab",
                 return_value=(slab, {})) as prepare:
            config = dict(
                output_directory=directory, temperature_grid_k=[80.],
                fit_window_ps=[0., .010], production_steps=5, trajectory_interval=1,
                settle_steps=0, replicas=1,
            )
            continuous = run_coexistence(slab, potential, config)
            restored = run_coexistence(slab, potential, {**config, "resume_calc": True})
            self.assertEqual(continuous, restored)
            changed_screen = run_coexistence(slab, potential, {
                **config, "resume_calc": True, "steady_velocity_tolerance_m_s": 2.0,
            })
            self.assertEqual(changed_screen["steady_velocity_tolerance_m_s"], 2.0)
            prepare.assert_called_once()
