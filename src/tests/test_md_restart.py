"""Test full-state MD checkpoint replay with deterministic and stochastic ensembles."""

import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from canvas.core.structure import Structure
from canvas.md.engine import MDEngine


class QuadraticPotential:
    """Analytic force and symmetric stress for fast checkpoint regression."""

    def compute(self, structure):
        positions = structure.cartesian_coords
        return float(.005 * (positions**2).sum()), -.01 * positions, np.eye(3) * .001


class RestartTests(unittest.TestCase):
    dynamics = (
        ("nve", "isotropic"), ("nvt_bussi", "isotropic"),
        ("nvt_langevin", "isotropic"), ("nvt_andersen", "isotropic"),
        ("nvt_nhc", "isotropic"), ("nvt_berendsen", "isotropic"),
        ("npt_berendsen", "isotropic"),
        ("npt_mtk", "isotropic"), ("npt_mtk", "anisotropic"), ("npt_mtk", "flexible"),
        ("nph_pr", "isotropic"), ("nph_pr", "anisotropic"), ("nph_pr", "flexible"),
        ("npt_mtk", "normal"), ("nph_pr", "normal"),
    )
    observed = (
        "time_points_fs", "potential_energies", "kinetic_energies", "temperatures",
        "pressures", "volumes", "conserved_quantities", "pressure_tensors_gpa",
        "trajectory_coords", "trajectory_cells", "trajectory_forces",
        "trajectory_velocities", "trajectory_times_fs",
    )

    @staticmethod
    def structure():
        return Structure(
            np.diag([5.2, 5.5, 5.7]), ["Si", "Si"], [[.02, .02, .02], [.25, .23, .26]],
            backend="native",
        )

    @staticmethod
    def config(directory, name, ensemble, mode):
        return dict(
            output_prefix=str(directory / name),
            checkpoint_file=str(directory / f"{name}.json"),
            checkpoint_interval=2, ensemble=ensemble, cell_mode=mode,
            steps=8, equil_steps=2, timestep_fs=.5, trajectory_interval=3,
            temperature_k=300, target_pressure=.5, taut_fs=15, taup_fs=30,
            seed=413, auto_plot=False,
        )

    def assert_replay(self, potential, ensemble, mode, interrupt_at):
        capture = contextlib.redirect_stdout(io.StringIO())
        with tempfile.TemporaryDirectory() as root, capture:
            directory = Path(root)
            reference = self.config(directory, "continuous", ensemble, mode)
            segment = self.config(directory, "split", ensemble, mode)
            continuous_engine = MDEngine(self.structure(), potential, reference)
            continuous = continuous_engine.run()

            interrupted = MDEngine(self.structure(), potential, segment)
            step = interrupted.integrator.step

            def partial_step():
                step()
                if interrupted.integrator.step_count + 1 == interrupt_at:
                    raise InterruptedError("interrupted before completing the step")

            interrupted.integrator.step = partial_step
            with self.assertRaises(InterruptedError):
                interrupted.run()
            path = Path(segment["checkpoint_file"])
            checkpoint = json.loads(path.read_text())
            committed = checkpoint["integrator"]["step_count"]
            self.assertEqual(committed, interrupt_at - 1)
            journal = path.with_name(path.name + ".md-history")
            with journal.open("ab") as stream:
                stream.write(b"uncommitted tail")

            restored_engine = MDEngine(
                self.structure(), potential, {**segment, "resume_calc": True},
            )
            restored = restored_engine.run()
            for field in self.observed:
                np.testing.assert_array_equal(
                    getattr(restored, field), getattr(continuous, field), err_msg=field,
                )
            for field in ("cartesian_coords", "lattice", "velocities"):
                np.testing.assert_array_equal(
                    getattr(restored.final_structure, field),
                    getattr(continuous.final_structure, field), err_msg=field,
                )
            for suffix in ("summary.txt", "trajectory.extxyz"):
                self.assertEqual(
                    (directory / f"split_{suffix}").read_bytes(),
                    (directory / f"continuous_{suffix}").read_bytes(),
                )
            final = json.loads(path.read_text())
            expected = json.loads(Path(reference["checkpoint_file"]).read_text())
            self.assertEqual(final["integrator"], expected["integrator"])
            self.assertEqual(final["history_sha256"], expected["history_sha256"])
            self.assertEqual(final["history_bytes"], journal.stat().st_size)

            # A completed checkpoint also rebuilds its full result without another step.
            restored_engine.integrator.step = lambda: self.fail("extra step")
            np.testing.assert_array_equal(
                restored_engine.run().trajectory_coords, continuous.trajectory_coords,
            )

    def test_normal_pressure_only_moves_third_axis(self):
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()):
            for ensemble in ("npt_mtk", "nph_pr"):
                structure = self.structure()
                config = self.config(Path(root), ensemble, ensemble, "normal")
                engine = MDEngine(structure, QuadraticPotential(), config)
                initial_cell = engine.integrator.cell.copy()
                engine.run()
                final_cell = engine.integrator.cell
                np.testing.assert_allclose(final_cell[:2], initial_cell[:2], atol=1e-13)
                self.assertLess(final_cell[2, 2], initial_cell[2, 2])

    def test_all_native_integrators(self):
        for ensemble, mode in self.dynamics:
            with self.subTest(ensemble=ensemble, cell_mode=mode):
                self.assert_replay(QuadraticPotential(), ensemble, mode, 5)

    def test_interruption_during_equilibration(self):
        self.assert_replay(QuadraticPotential(), "nvt_bussi", "isotropic", 1)

    def test_incompatible_input_is_rejected(self):
        capture = contextlib.redirect_stdout(io.StringIO())
        with tempfile.TemporaryDirectory() as root, capture:
            directory = Path(root)
            config = self.config(directory, "split", "nve", "isotropic")
            MDEngine(self.structure(), QuadraticPotential(), config).run()
            resume = {**config, "resume_calc": True}
            for change in ({"timestep_fs": 1.}, {"trajectory_interval": 2}):
                with self.assertRaisesRegex(ValueError, "identity"):
                    MDEngine(
                        self.structure(), QuadraticPotential(), {**resume, **change},
                    ).run()
            with self.assertRaisesRegex(ValueError, "below the committed"):
                MDEngine(
                    self.structure(), QuadraticPotential(), {**resume, "steps": 7},
                ).run()

    def test_extend_completed_run_and_detect_history_corruption(self):
        capture = contextlib.redirect_stdout(io.StringIO())
        with tempfile.TemporaryDirectory() as root, capture:
            directory = Path(root)
            continuous = self.config(directory, "continuous", "nvt_bussi", "isotropic")
            split = self.config(directory, "split", "nvt_bussi", "isotropic")
            potential = QuadraticPotential()
            reference = MDEngine(self.structure(), potential, continuous).run()
            MDEngine(self.structure(), potential, {**split, "steps": 3}).run()
            resume = {**split, "resume_calc": True}
            result = MDEngine(self.structure(), potential, resume).run()
            for field in self.observed:
                np.testing.assert_array_equal(
                    getattr(result, field), getattr(reference, field), err_msg=field,
                )

            path = Path(split["checkpoint_file"])
            journal = path.with_name(path.name + ".md-history")
            journal.write_bytes(journal.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "history is incomplete"):
                MDEngine(self.structure(), potential, resume).run()


@unittest.skipUnless(os.environ.get("CANVAS_MD_MACE_MODEL"), "Set CANVAS_MD_MACE_MODEL")
class MACERestartTests(unittest.TestCase):
    def test_existing_mace_model(self):
        from canvas.potentials.mace import MACEPotential

        checks = RestartTests()
        potential = MACEPotential(os.environ["CANVAS_MD_MACE_MODEL"], dtype="float64")
        for ensemble, mode in checks.dynamics:
            with self.subTest(ensemble=ensemble, cell_mode=mode):
                checks.assert_replay(potential, ensemble, mode, 5)


if __name__ == "__main__":
    unittest.main()
