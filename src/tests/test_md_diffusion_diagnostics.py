"""Independent checks for Einstein-window detection and block statistics."""

import json
import unittest
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from canvas.io.config import read_input
from canvas.md.analysis import TrajectoryAnalyzer, export_selected_analyses
from canvas.md.plotter import MDPlotter
from canvas.md.result import MDResult
from canvas.md.schema import resolve_md_params


def brownian(frames=1601, atoms=64, dt_ps=.01, diffusion_a2_ps=.3):
    """Sample independent Brownian increments with known Einstein slope."""
    rng = np.random.default_rng(39624)
    scale = np.sqrt(2 * diffusion_a2_ps * dt_ps)
    increments = rng.normal(scale=scale, size=(frames - 1, atoms, 3))
    return np.concatenate((np.zeros((1, atoms, 3)), np.cumsum(increments, axis=0)))


def langevin(frames=2001, atoms=96, dt_ps=.01, diffusion_a2_ps=.3, tau_ps=.05):
    """Integrate stationary Langevin motion with exact Gaussian increments."""
    rng = np.random.default_rng(257)
    relaxation = np.exp(-dt_ps / tau_ps)
    velocity_noise = np.sqrt(diffusion_a2_ps / tau_ps * (1 - relaxation**2))
    covariance = diffusion_a2_ps * (1 - relaxation)**2
    step_variance = 2 * diffusion_a2_ps * (
        dt_ps - 2 * tau_ps * (1 - relaxation) + tau_ps * (1 - relaxation**2) / 2
    )
    shared_noise = covariance / velocity_noise
    position_noise = np.sqrt(step_variance - shared_noise**2)
    velocity = rng.normal(scale=np.sqrt(diffusion_a2_ps / tau_ps), size=(atoms, 3))
    coords = np.zeros((frames, atoms, 3))
    for index in range(1, frames):
        common, independent = rng.standard_normal((2, atoms, 3))
        coords[index] = (
            coords[index - 1] + tau_ps * (1 - relaxation) * velocity
            + shared_noise * common + position_noise * independent
        )
        velocity = relaxation * velocity + velocity_noise * common
    return coords


def analyzer(coords, dt_ps=.01, cells=None):
    return TrajectoryAnalyzer(
        coords, ["Ar"] * coords.shape[1], np.eye(3) * 40,
        timestep_fs=dt_ps * 1000, trajectory_cells=cells,
    )


def independent_slope(coords, first, last, dt_ps, axes=(0, 1, 2)):
    """Direct Einstein fit with explicitly enumerated time origins."""
    data = coords[:, :, axes]
    lags = np.arange(first, last + 1)
    msd = np.array([
        np.mean(np.sum((data[lag:] - data[:-lag])**2, axis=2)) for lag in lags
    ])
    times = lags * dt_ps
    centered = times - times.mean()
    return float((centered @ msd) / (centered @ centered) * 1e-4 / (2 * len(axes)))


class DiffusionDiagnosticsTests(unittest.TestCase):
    def test_brownian_coefficient_block_spread_and_window_sensitivity(self):
        coords = brownian()
        report = analyzer(coords).calculate_diffusion_diagnostics()
        self.assertEqual(report["status"], "identified")
        expected = 3e-5
        self.assertLess(abs(report["D_cm2_s"] - expected) / expected, .09)
        start, end = report["fit"]["lag_indices"]
        np.testing.assert_allclose(report["fit"]["time_window_ps"], [.01*start, .01*end])
        direct = independent_slope(coords, start, end, .01)
        self.assertAlmostEqual(report["D_cm2_s"], direct, delta=1e-15)

        uncertainty = report["block_uncertainty"]
        self.assertEqual(uncertainty["status"], "ok")
        frames = uncertainty["block_frames"]
        windows = [coords[i:i + frames] for i in range(0, len(coords)-frames+1, frames)]
        estimates = [independent_slope(block, start, end, .01) for block in windows]
        np.testing.assert_allclose(
            uncertainty["estimates_cm2_s"], estimates, atol=1e-15, rtol=0,
        )
        sd = np.std(estimates, ddof=1)
        self.assertAlmostEqual(uncertainty["sample_sd_cm2_s"], sd, delta=1e-15)
        self.assertAlmostEqual(
            uncertainty["standard_error_cm2_s"], sd / np.sqrt(len(estimates)), delta=1e-15,
        )

        sensitivity = report["window_sensitivity"]
        self.assertGreaterEqual(len(sensitivity["windows"]), 3)
        differences = []
        for window in sensitivity["windows"]:
            trial = independent_slope(coords, *window["lag_indices"], .01)
            self.assertAlmostEqual(window["D_cm2_s"], trial, delta=1e-15)
            differences.append(abs(trial - direct))
        self.assertAlmostEqual(
            sensitivity["max_relative_shift"], max(differences) / abs(direct), delta=1e-10,
        )

    def test_ballistic_and_localized_trajectories_are_not_certified(self):
        frames = 401
        times = np.arange(frames) * .01
        initial = np.array([1.2, -.4, .6])
        ballistic = times[:, None, None] * initial[None, None, :]
        explicit = analyzer(ballistic).calculate_diffusion_diagnostics(
            fit_range=(.2, .6),
        )
        self.assertGreater(explicit["fit"]["R_squared"], .98)
        self.assertAlmostEqual(explicit["log_msd_exponent"], 2.)
        self.assertEqual(explicit["status"], "not_identified")
        self.assertIsNone(explicit["D_cm2_s"])
        self.assertGreater(explicit["apparent_D_cm2_s"], 0)
        self.assertEqual(
            analyzer(ballistic).calculate_diffusion_diagnostics()["status"],
            "not_identified",
        )

        # Stationary harmonic motion has bounded displacement, even at long lags.
        phases = np.arange(64) * (2 * np.pi / 64)
        localized = np.sin(20 * times[:, None] + phases)[:, :, None] * initial
        report = analyzer(localized).calculate_diffusion_diagnostics(
            fit_range=(.2, .8),
        )
        self.assertEqual(report["status"], "not_identified")
        self.assertIsNone(report["D_cm2_s"])

    def test_legacy_api_and_block_validity(self):
        a = analyzer(brownian(frames=601, atoms=40))
        result = a.calculate_diffusion_coefficient("all", dim=2, axes=(1, 2))
        diagnostics = a.calculate_diffusion_diagnostics(
            "all", fit_range=(.2, .8), dim=2, axes=(1, 2),
        )
        self.assertEqual(len(result), 2)
        self.assertEqual(result, (diagnostics["apparent_D_cm2_s"],
                                  diagnostics["fit"]["R_squared"]))
        self.assertEqual(diagnostics["block_uncertainty"]["status"], "insufficient_blocks")
        self.assertIsNone(diagnostics["block_uncertainty"]["standard_error_cm2_s"])
        short = a.calculate_diffusion_diagnostics(
            fit_range=(.2, .8), block_frames=120,
        )
        self.assertEqual(short["block_uncertainty"]["status"], "lag_window_too_long")
        with self.assertRaisesRegex(ValueError, "block_frames"):
            a.calculate_diffusion_diagnostics(block_frames=0)

    def test_langevin_short_lags_are_rejected_and_long_lags_match_einstein(self):
        a = analyzer(langevin())
        early = a.calculate_diffusion_diagnostics(fit_range=(0, .006))
        self.assertEqual(early["status"], "insufficient_data")
        crossover = a.calculate_diffusion_diagnostics(fit_range=(0, .007))
        self.assertEqual(crossover["status"], "not_identified")
        self.assertGreater(crossover["log_msd_exponent"], 1.2)
        report = a.calculate_diffusion_diagnostics()
        self.assertEqual(report["status"], "identified")
        self.assertLess(abs(report["D_cm2_s"] / 3e-5 - 1), .08)
        self.assertEqual(report["block_uncertainty"]["status"], "ok")

    def test_short_and_variable_cell_status(self):
        coords = brownian(frames=16, atoms=4)
        short = analyzer(coords[:8]).calculate_diffusion_diagnostics()
        self.assertEqual(short["status"], "insufficient_data")
        cells = np.repeat(np.eye(3)[None] * 40, len(coords), axis=0)
        cells[1:] *= 1.01
        variable = analyzer(coords, cells=cells).calculate_diffusion_diagnostics()
        self.assertEqual(variable["status"], "variable_cell")
        self.assertIsNone(variable["D_cm2_s"])

    def test_post_run_export_and_plot_manifest_keep_legacy_result(self):
        coords = brownian(frames=321, atoms=12)
        frames = len(coords)
        zeros = np.zeros(frames)
        data = MDResult(
            ensemble="nve", time_points_fs=np.arange(frames) * 10,
            potential_energies=zeros, kinetic_energies=zeros, temperatures=zeros,
            pressures=zeros, volumes=np.full(frames, 40.**3), conserved_quantities=zeros,
            trajectory_coords=coords, elements=["Ar"] * coords.shape[1],
            trajectory_cells=np.repeat((np.eye(3) * 40)[None], frames, axis=0),
        )
        with TemporaryDirectory() as root, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            path = Path(root)
            options = path / "options.json"
            options.write_text(json.dumps({
                "diffusion_coefficient": {"selection": "Ar"},
                "diffusion_diagnostics": {"selection": "Ar", "fit_range": [.05, .2]},
            }))
            settings = {
                "output_prefix": str(path / "md"),
                "calculate_diffusion_diagnostics": True,
                "calculate_diffusion_coefficient": True,
                "analysis_options_file": str(options),
            }
            ini, json_deck = path / "task.in", path / "task.json"
            ini.write_text("[MD]\n" + "".join(
                f"{key} = {value}\n" for key, value in settings.items()
            ))
            json_deck.write_text(json.dumps({"system": {"task_type": "md"}, "md": settings}))
            for deck in (ini, json_deck):
                with self.subTest(deck=deck.name):
                    params = resolve_md_params(read_input(str(deck), explicit_only=True))
                    exports = export_selected_analyses(data, params)
                    legacy = json.loads(Path(exports["diffusion_coefficient"]).read_text())
                    self.assertIsInstance(legacy["result"], list)
                    self.assertEqual(len(legacy["result"]), 2)
                    report = json.loads(Path(exports["diffusion_diagnostics"]).read_text())
                    self.assertEqual(report["result"]["fit_mode"], "fraction")
                    self.assertEqual(report["result"]["fit"]["lag_indices"], [16, 63])
            manifest = MDPlotter(data).plot_all(path / "md", properties=["diffusion"])
            for fit in manifest["diffusion_fits"]:
                self.assertIn("status", fit)
                self.assertIn("block_uncertainty", fit["diagnostics"])
                self.assertIn("D_cm2_s", fit)


if __name__ == "__main__":
    unittest.main()
