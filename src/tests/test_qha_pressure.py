"""Validate pressure-dependent QHA against a closed-form free-energy surface."""

import contextlib
import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.constants import elementary_charge

from canvas.core.structure import Structure
from canvas.qha.engine import QHAEngine
from canvas.qha.result import QHAResult
from canvas.qha.schema import resolve_qha_params


GPA_ANG3_TO_EV = 1e-21 / elementary_charge
VOLUME = 16.
BULK = 72.
BULK_PRIME = 4.


def analytic_isotherm(volume, temperatures):
    """Integrate the analytic Murnaghan pressure, with a shifting minimum."""
    equilibrium = VOLUME * (1 + 3e-7 * temperatures**2)
    ratio = volume / equilibrium
    energy = (
        BULK * equilibrium * GPA_ANG3_TO_EV / BULK_PRIME
        * (ratio - 1 + (ratio ** (1 - BULK_PRIME) - 1) / (BULK_PRIME - 1))
    )
    return energy - 1e-7 * temperatures**2


class ConstantEnergy:
    def compute(self, structure):
        return -4., None, None


class AnalyticPhonons:
    runs = 0

    def __init__(self, struct, potential, params):
        self.fc_data = SimpleNamespace(primitive=struct)
        self.is_dynamically_stable = True

    def run(self):
        type(self).runs += 1
        return self

    _run_thermodynamics = run

    def compute_thermal_properties(self, temperatures):
        volume = self.fc_data.primitive.volume
        return {
            "F_vib_ev": analytic_isotherm(volume, temperatures),
            "Cv": 0.01 * temperatures * (volume / VOLUME),
        }


class QHAPressureTests(unittest.TestCase):
    def test_pressure_surface_reuse_and_zero_compatibility(self):
        a = (4 * VOLUME) ** (1 / 3)
        atoms = Structure(
            a * (np.ones((3, 3)) - np.eye(3)) / 2,
            ["Al"], [[0., 0., 0.]], backend="native",
        )
        params = {
            "eos_model": "murnaghan", "num_volumes": 7, "strain_range": .10,
            "temp_max": 200, "temp_step": 100,
        }
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            path = Path(tmp)
            with patch("canvas.qha.engine.PhononEngine", AnalyticPhonons), patch.object(
                QHAResult, "plot_summary",
            ):
                AnalyticPhonons.runs = 0
                old = QHAEngine(
                    atoms, ConstantEnergy(), params, output_prefix=str(path / "zero"),
                ).run()
                multi = QHAEngine(
                    atoms, ConstantEnergy(), params, output_prefix=str(path / "multi"),
                    pressures_gpa=[0, 4, -3, 10.5, 100, -100],
                ).run()
                self.assertEqual(AnalyticPhonons.runs, 2 * params["num_volumes"])

            for suffix in (
                "thermal_expansion.dat", "thermo_properties.dat", "fv_curves.dat",
            ):
                self.assertEqual(
                    (path / f"zero_qha_{suffix}").read_bytes(),
                    (path / f"multi_qha_{suffix}").read_bytes(),
                )
            self.assertFalse((path / "zero_qha_pressure_temperature.csv").exists())
            for field, values in multi.pressure_series[0.].items():
                if field not in ("status", "detail"):
                    np.testing.assert_array_equal(values, getattr(old, field))

            t = multi.temperatures
            for pressure in (4, -3):
                branch = multi.pressure_series[pressure]
                volume = VOLUME * (1 + 3e-7 * t**2)
                volume /= (1 + BULK_PRIME * pressure / BULK) ** (1 / BULK_PRIME)
                cv = .01 * t * volume / VOLUME
                bulk = BULK + BULK_PRIME * pressure
                alpha = (6e-7 * t) / (1 + 3e-7 * t**2)
                np.testing.assert_array_equal(branch["status"], ["ok"] * 3)
                np.testing.assert_allclose(branch["v0_t"], volume, atol=2e-6, rtol=0)
                np.testing.assert_allclose(branch["b_t"], bulk, atol=3e-5, rtol=0)
                np.testing.assert_allclose(branch["alpha_v"], alpha, atol=2e-9, rtol=0)
                np.testing.assert_allclose(branch["cv"], cv, atol=2e-7, rtol=0)
                np.testing.assert_allclose(
                    branch["helmholtz_f"], -4 + analytic_isotherm(volume, t), atol=2e-8,
                )
                np.testing.assert_allclose(
                    branch["gibbs_g"], branch["helmholtz_f"] + pressure * volume
                    * GPA_ANG3_TO_EV, atol=2e-8,
                )
                cp = cv + volume * t * alpha**2 * bulk * 602.214076
                np.testing.assert_allclose(branch["cp"], cp, atol=2e-5, rtol=0)
                adiabatic = bulk * np.divide(cp, cv, out=np.ones_like(cv), where=cv > 0)
                np.testing.assert_allclose(branch["b_s"], adiabatic, atol=3e-4, rtol=0)
            limited = multi.pressure_series[10.5]
            np.testing.assert_array_equal(limited["status"], [
                "no_stable_sampled_root", "no_stable_sampled_root",
                "derivatives_unavailable",
            ])
            self.assertTrue(np.isfinite(limited["v0_t"][-1]))
            self.assertTrue(np.isnan(limited["alpha_v"]).all())
            for pressure in (100, -100):
                self.assertTrue(np.isnan(multi.pressure_series[pressure]["v0_t"]).all())
            with (path / "multi_qha_pressure_temperature.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 18)
            self.assertEqual(rows[-1]["status"], "no_stable_sampled_root")

    def test_pressure_input_validation(self):
        self.assertEqual(resolve_qha_params()["pressures_gpa"], [])
        self.assertEqual(resolve_qha_params({"pressures_gpa": "[2, -3, 2]"})[
            "pressures_gpa"
        ], [2., -3.])
        for value in ([True], ["nan"], [[1]], None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                resolve_qha_params({"pressures_gpa": value})


if __name__ == "__main__":
    unittest.main()
