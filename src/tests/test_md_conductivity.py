"""Reference checks for the paired Einstein conductivity diagnostics."""

import unittest

import numpy as np
from scipy.constants import Boltzmann, elementary_charge

from canvas.md.analysis import TrajectoryAnalyzer


NE = "sigma_ne_s_m"
CHARGE = "sigma_charge_s_m"
HAVEN = "haven_ratio_ne_over_charge"
CHARGES = np.tile([1., -1.], 6)
DT_FS = 10.
TEMPERATURE = 300.
CELL = np.eye(3) * 30
DIFFUSION_A2_PS = .3


def brownian(seed=17):
    """Generate independent, identically diffusing ideal ions."""
    rng = np.random.default_rng(seed)
    step = np.sqrt(2 * DIFFUSION_A2_PS * DT_FS / 1000)
    return np.cumsum(rng.normal(scale=step, size=(801, 12, 3)), axis=0)


def ionic_analyzer(coords):
    return TrajectoryAnalyzer(
        coords, ["Li", "F"] * 6, CELL, timestep_fs=DT_FS,
    )


def direct_fit(coords, lag_indices, axes=(0, 1, 2), volume_a3=30**3):
    """Independently enumerate time origins and regress in SI units."""
    first, last = lag_indices
    time = np.arange(first, last + 1) * DT_FS * 1e-15
    self_msd, collective_msd = [], []
    for lag in range(first, last + 1):
        dr = (coords[lag:, :, axes] - coords[:-lag, :, axes]) * 1e-10
        charged_dr = dr * CHARGES[None, :, None] * elementary_charge
        self_msd.append(np.sum(charged_dr**2, axis=(1, 2)).mean())
        collective_msd.append(np.sum(charged_dr.sum(axis=1)**2, axis=1).mean())
    center = time - time.mean()
    factor = 1 / (len(axes) * 2 * volume_a3 * 1e-30 * Boltzmann * TEMPERATURE)
    ne, charge = center @ np.column_stack((self_msd, collective_msd))
    ne, charge = (ne * factor / (center @ center), charge * factor / (center @ center))
    return {NE: ne, CHARGE: charge, HAVEN: ne / charge if charge > 0 else None}


class ConductivityTests(unittest.TestCase):
    def test_independent_ions_against_einstein_limit_and_direct_blocks(self):
        expected = (len(CHARGES) * DIFFUSION_A2_PS * 1e-8 * elementary_charge**2
                    / (30**3 * 1e-30 * Boltzmann * TEMPERATURE))
        for seed in (9, 17, 23, 76):
            with self.subTest(seed=seed):
                coords = brownian(seed)
                result = ionic_analyzer(coords).calculate_ionic_conductivity(
                    {"Li": 1, "F": -1}, TEMPERATURE, max_lag=40,
                )
                report = result["diagnostics"]
                self.assertEqual(report["status"], "identified")
                self.assertEqual(report["fit_mode"], "automatic_shared")
                self.assertEqual(report["haven_ratio_definition"], "sigma_NE / sigma_charge")
                actual = report["estimates"]
                for key in (NE, CHARGE):
                    self.assertLess(abs(actual[key] / expected - 1), .25)
                self.assertLess(abs(actual[HAVEN] - 1), .25)
                lag = report["fit"]["lag_indices"]
                direct = direct_fit(coords, lag)
                np.testing.assert_allclose(list(actual.values()), list(direct.values()),
                                           atol=1e-10, rtol=0)
                block_data = report["block_uncertainty"]
                self.assertEqual(block_data["n_blocks"], 4)
                size = block_data["block_frames"]
                blocks = [direct_fit(coords[i*size:(i+1)*size], lag) for i in range(4)]
                for key, stats in block_data["statistics"].items():
                    values = [block[key] for block in blocks]
                    estimates = [row[key] for row in block_data["paired_estimates"]]
                    np.testing.assert_allclose(values, estimates, atol=1e-10, rtol=0)
                    self.assertEqual(stats["status"], "ok")
                    self.assertAlmostEqual(stats["sample_sd"], np.std(values, ddof=1))
                    self.assertAlmostEqual(stats["standard_error"], np.std(values, ddof=1)/2)
                sensitivity = report["window_sensitivity"]
                for key in (NE, CHARGE, HAVEN):
                    trials = [direct_fit(coords, row["lag_indices"])[key]
                              for row in sensitivity["windows"]]
                    shift = max(abs(other / direct[key] - 1) for other in trials)
                    self.assertAlmostEqual(sensitivity["max_relative_shift"][key], shift)

    def test_opposite_charges_cancel_and_nearly_cancel(self):
        x = brownian()
        coords = np.repeat(x[:, :6], 2, axis=1)
        for delta in (0., 1e-8):
            with self.subTest(perturbation=delta):
                coords[:, 1::2] += delta * x[:, 6:]
                result = ionic_analyzer(coords).calculate_haven_ratio(
                    CHARGES, TEMPERATURE, max_lag=40,
                )
                report = result["diagnostics"]
                self.assertEqual(report["status"], "not_identified")
                self.assertGreater(report["estimates"][NE], 0.)
                self.assertIsNone(report["estimates"][HAVEN])
                self.assertIn("charge_slope_not_resolved", report["reasons"][CHARGE])
                self.assertEqual(report["block_uncertainty"]["statistics"][HAVEN]["status"],
                                 "undefined_in_some_blocks")
                if delta == 0.:
                    np.testing.assert_array_equal(result["charge_msd_e2_a2"], 0.)
                    self.assertEqual(result[CHARGE], 0.)
                    self.assertTrue(np.isnan(result[HAVEN]))
                else:
                    self.assertGreater(report["apparent_estimates"][CHARGE], 0.)

    def test_explicit_directional_fit_preserves_legacy_result(self):
        coords = brownian()
        result = ionic_analyzer(coords).calculate_ionic_conductivity(
            CHARGES, TEMPERATURE, dim=2, axes=[0, 2], volume_a3=16000.,
            fit_lags=[50, 300], max_lag=320,
        )
        report = result["diagnostics"]
        self.assertEqual(result["fit_lag_frames"], (50, 301))
        self.assertEqual(report["fit"]["lag_indices"], [50, 300])
        self.assertEqual(report["fit_mode"], "requested")
        direct = direct_fit(coords, (50, 300), (0, 2), 16000.)
        for key in (NE, CHARGE, HAVEN):
            self.assertAlmostEqual(result[key], direct[key], delta=1e-10)
            self.assertAlmostEqual(report["apparent_estimates"][key], result[key],
                                   delta=1e-10)
        self.assertEqual(report["block_uncertainty"]["statistics"][NE]["status"],
                         "insufficient_blocks")

    def test_ballistic_motion_is_not_certified_by_high_r_squared(self):
        times = np.arange(61)[:, None, None]
        velocities = np.random.default_rng(81).normal(size=(12, 3))
        report = ionic_analyzer(times * velocities).calculate_ionic_conductivity(
            CHARGES, TEMPERATURE, fit_lags=(15, 30),
        )["diagnostics"]
        self.assertGreater(report["r_squared"][CHARGE], .98)
        self.assertAlmostEqual(report["log_msd_exponent"][CHARGE], 2.)
        self.assertEqual(report["status"], "not_identified")
        self.assertIsNone(report["estimates"][HAVEN])


if __name__ == "__main__":
    unittest.main()
