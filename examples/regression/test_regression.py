"""Exercise regression outcomes with an intentionally short Al relaxation."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import lammps

from canvas import DefectEngine, EAMPotential, Structure

import run


class RegressionTest(unittest.TestCase):
    """Check reporting independently of a successful calculation."""

    def test_status(self):
        self.assertEqual(run.status(1, 1, 0), "PASS")
        self.assertEqual(run.status(1, 2, 0.01), "OUT_OF_TOLERANCE")
        self.assertEqual(run.status(1, None, 0), "SKIPPED")
        self.assertEqual(run.status(float("nan"), 0, 1), "ERROR")
        self.assertEqual(run.status(1, 1, 0, False), "NOT_CONVERGED")
        self.assertTrue(set(map(str, run.plan(False))) <= set(map(str, run.plan(True))))

    def test_failed_relaxation(self):
        models = Path(lammps.__file__).parent / "share/lammps/potentials"

        def short_run(folder, model, check):
            host = Structure.from_poscar(run.HERE.parent / "defect/POSCAR")
            DefectEngine(
                host, EAMPotential(str(model)), supercell=[2] * 3,
                relax_atoms=True, max_iters=1, force_tol=1e-10,
                auto_plot=False, output_prefix=str(folder / "short"),
            ).run()

        tasks = [("short", run.AL, {}), ("missing", "absent.eam", {})]
        with TemporaryDirectory() as temp, patch.object(
            run, "plan", return_value=tasks
        ), patch("aluminum.excess", short_run):
            folder = Path(temp) / "negative"
            self.assertFalse(run.run(folder, models))
            with (folder / "report.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["status"] for r in rows], ["NOT_CONVERGED", "SKIPPED"])
            self.assertIn("defect relaxation did not converge", rows[0]["observable"])
            self.assertTrue(all((folder / r["raw"]).exists() for r in rows))


if __name__ == "__main__":
    unittest.main()
