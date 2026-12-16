"""Independent tests for charge-current correlations and Green–Kubo integration."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.constants import Boltzmann, elementary_charge
from scipy.signal import lfilter

from canvas.io.config import read_input
from canvas.md.analysis import TrajectoryAnalyzer, export_selected_analyses
from canvas.md.result import MDResult
from canvas.md.schema import resolve_md_params


_CELL = np.eye(3) * 20
_DT_PS = .002
_TEMPERATURE = 300.
_ACF = "current_acf_e2_a2_ps2"
_SIGMA = "cumulative_sigma_s_m"


def _analyzer(velocity, cells=None):
    n = 120 if velocity is None else len(velocity)
    return TrajectoryAnalyzer(
        np.zeros((n, 2, 3)), ["Li", "F"], _CELL, velocities=velocity,
        timestep_fs=_DT_PS * 1000, trajectory_cells=cells,
        coordinates_unwrapped=False,
    )


def _ou_velocities(tau_ps=.02, n=120000, std_a_ps=3.):
    """Generate stationary independent Gaussian Langevin velocities."""
    rng = np.random.default_rng(51)
    a = np.exp(-_DT_PS / tau_ps)
    u = rng.normal(size=(n, 2, 3))
    u[1:] *= np.sqrt(1 - a * a)
    return lfilter([std_a_ps], [1., -a], u, axis=0) / 1000


def _direct(current, lag, dim, volume_a3):
    """Enumerate time origins without FFT and integrate explicit trapezoids."""
    n = len(current)
    corr = np.asarray([
        np.mean(np.sum(current[:n - k] * current[k:], axis=1)) for k in range(lag + 1)
    ])
    scale = elementary_charge**2 * 1e-8 / (dim * volume_a3 * 1e-30
                                          * Boltzmann * _TEMPERATURE)
    return corr, np.r_[0., np.cumsum(corr[:-1] + corr[1:]) * (_DT_PS * scale / 2)]


class GreenKuboTests(unittest.TestCase):
    def test_langevin_analytic_integral_and_direct_blocks(self):
        velocities = _ou_velocities()
        window = (.11, .19)
        result = _analyzer(velocities).calculate_green_kubo_conductivity(
            {"Li": 1, "F": -1}, _TEMPERATURE, max_lag=100,
            integration_window_ps=window,
        )
        self.assertEqual(result["status"], "identified", result["reasons"])
        volume = 20**3
        # Integral of C(t) = 3 * 2 * v_variance * exp(-t/tau), converted to SI.
        expected = (2 * 3.**2 * .02 * 1e-8 * elementary_charge**2
                    / (volume * 1e-30 * Boltzmann * _TEMPERATURE))
        self.assertLess(abs(result["sigma_charge_s_m"] / expected - 1), .12)
        current = (velocities[:, 0] - velocities[:, 1]) * 1000
        corr, integral = _direct(current, 100, 3, volume)
        np.testing.assert_allclose(result["current_acf_e2_a2_ps2"], corr, atol=1e-10)
        np.testing.assert_allclose(result["cumulative_sigma_s_m"], integral, atol=1e-10)
        first, last = result["integration_window"]["cutoff_lag_indices"]
        self.assertEqual([first, last], [55, 95])
        blocks = result["block_uncertainty"]
        self.assertEqual(blocks["n_blocks"], 4)
        frames = blocks["block_frames"]
        reference = [
            _direct(current[i:i + frames], last, 3, volume)[1][first:last + 1].mean()
            for i in range(0, len(current), frames)
        ]
        np.testing.assert_allclose(blocks["estimates_s_m"], reference, atol=1e-10)
        stderr = np.std(reference, ddof=1) / 2
        self.assertAlmostEqual(blocks["standard_error_s_m"], stderr)

    def test_opposite_charges_cancel_and_drift_is_not_a_plateau(self):
        one = _ou_velocities(n=256)[:, :1, :]
        result = _analyzer(np.repeat(one, 2, axis=1)).calculate_green_kubo_conductivity(
            [1, -1], _TEMPERATURE,
        )
        self.assertEqual(result["status"], "zero_current")
        self.assertIsNone(result["sigma_charge_s_m"])
        np.testing.assert_array_equal(result["current_acf_e2_a2_ps2"], 0.)
        np.testing.assert_array_equal(result["cumulative_sigma_s_m"], 0.)
        velocities = np.zeros((256, 2, 3))
        velocities[:, 0, 0] = .01
        result = _analyzer(velocities).calculate_green_kubo_conductivity(
            [1, -1], _TEMPERATURE,
        )
        self.assertEqual(result["status"], "not_identified")
        self.assertIn("large_mean_current", result["reasons"])
        self.assertIn("current_autocorrelation_has_not_decayed", result["reasons"])

    def test_directional_projection_volume_and_validation(self):
        v = _ou_velocities(n=256)
        result = _analyzer(v).calculate_green_kubo_conductivity(
            [1, -1], _TEMPERATURE, max_lag=40, dim=1, axes=[2], volume_a3=6000,
            integration_window_ps=(.04, .08), block_frames=30,
        )
        current = (v[:, 0, 2:3] - v[:, 1, 2:3]) * 1000
        _, expected = _direct(current, 40, 1, 6000)
        np.testing.assert_allclose(result["cumulative_sigma_s_m"], expected, atol=1e-12)
        self.assertEqual(result["block_uncertainty"]["status"], "lag_window_too_long")
        with self.assertRaisesRegex(ValueError, "saved velocities"):
            _analyzer(None).calculate_green_kubo_conductivity([1, -1], _TEMPERATURE)
        cells = np.repeat(_CELL[None], len(v), axis=0)
        cells[-1] *= 1.001
        with self.assertRaisesRegex(ValueError, "fixed simulation cell"):
            _analyzer(v, cells).calculate_green_kubo_conductivity([1, -1], _TEMPERATURE)
        with self.assertRaisesRegex(ValueError, "positive lag grid"):
            _analyzer(v).calculate_green_kubo_conductivity(
                [1, -1], _TEMPERATURE, max_lag=40, integration_window_ps=(.1, .2),
            )

    def test_task_ini_json_and_export(self):
        velocity = _ou_velocities(n=256)
        n = len(velocity)
        zeros = np.zeros(n)
        result = MDResult(
            ensemble="nve", time_points_fs=np.arange(n) * (_DT_PS * 1000),
            potential_energies=zeros, kinetic_energies=zeros, temperatures=zeros,
            pressures=zeros, volumes=np.full(n, 20**3), conserved_quantities=zeros,
            trajectory_coords=np.zeros_like(velocity), elements=["Li", "F"],
            trajectory_cells=np.broadcast_to(_CELL, (n, 3, 3)),
            trajectory_velocities=velocity,
        )
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            options = directory / "options.json"
            inputs = {
                "charges_e": {"Li": 1, "F": -1}, "temperature_k": _TEMPERATURE,
            }
            options.write_text(json.dumps({
                "green_kubo_conductivity": inputs, "green_kubo_species": inputs,
            }))
            params = {
                "calculate_green_kubo_conductivity": True,
                "calculate_green_kubo_species": True,
                "analysis_options_file": str(options),
                "output_prefix": str(directory / "md"),
            }
            ini, js = directory / "task.in", directory / "task.json"
            ini.write_text("[MD]\n" + "".join(f"{k} = {v}\n" for k, v in params.items()))
            js.write_text(json.dumps({"system": {"task_type": "md"}, "md": params}))
            for deck in (ini, js):
                with self.subTest(deck=deck):
                    explicit = read_input(str(deck), explicit_only=True)
                    resolved = resolve_md_params(explicit)
                    exported = export_selected_analyses(result, resolved)
                    output = Path(exported["green_kubo_conductivity"])
                    data = json.loads(output.read_text())["result"]
                    self.assertIn("current_acf_e2_a2_ps2", data)
                    species_file = Path(exported["green_kubo_species"])
                    species = json.loads(species_file.read_text())
                    pairs = species["result"]["species_decomposition"]["pairs"]
                    self.assertEqual([pair["species"] for pair in pairs],
                                     [["F", "F"], ["F", "Li"], ["Li", "Li"]])

    def test_species_terms_match_direct_pairs_and_lag_directions(self):
        rng = np.random.default_rng(891)
        v = rng.normal(scale=.002, size=(41, 5, 3))
        # The lagged copy makes the two finite-sample cross directions unequal.
        v[2:, 3, 2] = v[:-2, 0, 2]
        elements = ["Li", "Cl", "Li", "Cl", "Ar"]
        charges = np.array([1., -2., .5, -1., 0.])
        dims = [0, 2]
        analyzer = TrajectoryAnalyzer(
            np.zeros_like(v), elements, _CELL, velocities=v,
            timestep_fs=_DT_PS * 1000,
        )
        total = analyzer.calculate_green_kubo_conductivity(
            charges, _TEMPERATURE, max_lag=13, dim=2, axes=dims, volume_a3=800.,
        )
        result = analyzer.calculate_green_kubo_species(
            charges, _TEMPERATURE, max_lag=13, dim=2, axes=dims, volume_a3=800.,
        )
        for key in (_ACF, _SIGMA):
            np.testing.assert_array_equal(total[key], result[key])
        pairs = result["species_decomposition"]["pairs"]
        self.assertEqual(len(pairs), 6)
        names = np.asarray(elements)
        current = v[:, :, dims] * (1000 * charges[None, :, None])
        scale = elementary_charge**2 * 1e-8 / (2 * 800e-30 * Boltzmann * _TEMPERATURE)
        for pair in pairs:
            left, right = pair["species"]
            left_indices = np.flatnonzero(names == left)
            right_indices = np.flatnonzero(names == right)
            ordered = [(a, b) for a in left_indices for b in right_indices]
            if left != right:
                ordered += [(b, a) for a in left_indices for b in right_indices]

            def check(curves, indices):
                corr = []
                for lag in range(14):
                    origins = len(v) - lag
                    corr.append(sum(
                        np.sum(current[:origins, a] * current[lag:, b]) / origins
                        for a, b in indices
                    ))
                corr = np.asarray(corr)
                area = np.cumsum(corr[:-1] + corr[1:]) * (_DT_PS * scale / 2)
                sigma = np.r_[0., area]
                np.testing.assert_allclose(curves[_ACF], corr, atol=2e-13, rtol=0)
                np.testing.assert_allclose(curves[_SIGMA], sigma, atol=1e-12, rtol=0)

            check(pair, ordered)
            if left == right:
                check(pair["self"], [(i, j) for i, j in ordered if i == j])
                check(pair["distinct"], [(i, j) for i, j in ordered if i != j])
        for key in (_ACF, _SIGMA):
            reconstructed = result["species_decomposition"]["reconstructed_total"][key]
            np.testing.assert_allclose(reconstructed, total[key], atol=1e-12, rtol=0)

    def test_species_sign_and_ordered_pair_factors(self):
        unit = _ou_velocities(n=1024)[:, :1]
        velocity = np.repeat(unit, 4, axis=1)
        analyzer = TrajectoryAnalyzer(
            np.zeros_like(velocity), ["Li", "Li", "F", "F"], _CELL,
            velocities=velocity, timestep_fs=_DT_PS * 1000,
        )
        result = analyzer.calculate_green_kubo_species([1., 2., -2., -1.], _TEMPERATURE)
        pair_rows = result["species_decomposition"]["pairs"]
        pairs = {tuple(row["species"]): row for row in pair_rows}
        corr, sigma = _direct(unit[:, 0] * 1000, len(result["time_ps"]) - 1, 3, 20**3)
        for key, expected in ((_ACF, corr), (_SIGMA, sigma)):
            for element in ("Li", "F"):
                pair = pairs[(element, element)]
                np.testing.assert_allclose(pair[key], 9 * expected, atol=1e-12)
                np.testing.assert_allclose(pair["self"][key], 5 * expected, atol=1e-12)
                distinct = pair["distinct"][key]
                np.testing.assert_allclose(distinct, 4 * expected, atol=1e-12)
            cross = pairs[("F", "Li")][key]
            np.testing.assert_allclose(cross, -18 * expected, atol=1e-12)
            np.testing.assert_allclose(result[key], 0., atol=1e-12, rtol=0)

    def test_independent_langevin_ions_have_small_cross_contributions(self):
        v = _ou_velocities(n=60000)
        result = _analyzer(v).calculate_green_kubo_species(
            {"Li": 1, "F": -1}, _TEMPERATURE, max_lag=80,
        )
        group = result["species_decomposition"]
        terms = {tuple(pair["species"]): pair for pair in group["pairs"]}
        for key in (_ACF, _SIGMA):
            ref = np.max(np.abs(result[key]))
            self.assertLess(np.max(np.abs(terms[("F", "Li")][key])), .08 * ref)
            for name in ("F", "Li"):
                np.testing.assert_allclose(terms[(name, name)]["distinct"][key], 0.,
                                           atol=1e-12, rtol=0)


if __name__ == "__main__":
    unittest.main()
