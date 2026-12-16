"""Exercise campaign resume and stopping using a small analytic reference pool."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from canvas.active_learning.campaign import run_campaign
from canvas.active_learning.labeling import _geometry_key
from canvas.core.structure import ExtXYZWriter, Structure, write_extxyz
from canvas.workflow.artifacts import digest_file


class Model:
    def compute(self, structure, **kwargs):
        return 0.0, np.zeros((structure.num_atoms, 3)), None


class Trainer:
    def __init__(self, params):
        self.params = params

    def run(self):
        output = self.params["output_dir"]
        output.mkdir()
        path = output / "model.model"
        path.write_text(str(output) + str(self.params["random_seed"]))
        return SimpleNamespace(deployed_model_path=path)


class CampaignTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dataset = self.root / "initial"
        self.dataset.mkdir()
        method = {"source": "analytic"}
        units = {"energy": "eV", "forces": "eV/Angstrom"}
        files = {}
        for name, distance in zip(("train", "validation", "test"), (2.0, 2.1, 2.2)):
            path = self.dataset / f"{name}.extxyz"
            write_extxyz(path, [self.structure(distance)], energies=[0.0], forces=[np.zeros((2, 3))])
            files[name] = digest_file(path)
        manifest = self.dataset / "dataset.json"
        manifest.write_text(json.dumps({"schema_version": 1, "reference_method": method,
                                        "require_stress": False, "units": units, "files": files}))
        models = []
        for seed in (11, 12):
            path = self.root / f"seed_{seed}.model"
            path.write_text(str(seed))
            models.append({"seed": seed, "model_path": str(path), "sha256": digest_file(path)})
        (self.root / "accepted_models.json").write_text(json.dumps({
            "schema_version": 1, "accepted": True, "dataset_type": "default",
            "models": models, "dataset_manifest": str(manifest),
        }))
        frames = [self.structure(d) for d in (1.3, 1.4, 3.1, 4.0)]
        write_extxyz(self.root / "pool.extxyz", frames)
        archive = self.root / "archive.extxyz"
        write_extxyz(archive, frames, energies=[0.0] * len(frames),
                     forces=[np.zeros((2, 3))] * len(frames))
        (self.root / "archive.json").write_text(json.dumps({
            "reference_method": method, "units": units, "labels_sha256": digest_file(archive),
            "calculations": {_geometry_key(frame): {"electronic_converged": True, "evidence": "analytic"}
                             for frame in frames},
        }))
        self.config = {
            "initial_committee": "accepted_models.json", "max_rounds": 4,
            "label_budget": 2, "force_error_threshold": 0.1, "use_feedback": True,
            "selection": {"trajectories": ["pool.extxyz"], "lower_threshold": 0.05,
                          "upper_threshold": 1.0, "budget": 1, "audit_fraction": 1.0,
                          "random_audit_fraction": 1.0, "feedback_radius": 0.5},
            "training": {"seeds": [11, 12], "training": {"reference_energies": "average"},
                         "limits": {"energy_rmse": 0.1, "force_rmse": 0.1},
                         "max_regression_fraction": 0.05},
        }
        self.config_path = self.root / "configuration.json"
        self.output = self.root / "campaign"
        model = patch("canvas.potentials.mace.MACEPotential", return_value=Model())
        train = patch("canvas.train.engine.TrainEngine", Trainer)
        self.addCleanup(model.stop)
        self.addCleanup(train.stop)
        model.start()
        train.start()

    @staticmethod
    def structure(distance):
        return Structure(np.eye(3) * 12, [[0, 0, 0], [distance, 0, 0]],
                         ["Si", "Si"], coords_are_cartesian=True)

    def run_config(self):
        self.config_path.write_text(json.dumps(self.config))
        return run_campaign(self.config_path, self.output)

    def test_archive_runs_two_rounds_and_verifies_artifacts_on_resume(self):
        self.config["archive"] = {"labels": "archive.extxyz", "provenance": "archive.json"}
        state = self.run_config()
        self.assertEqual(state["status"], "budget_exhausted")
        self.assertEqual(state["labels_used"], 2)
        self.assertTrue(all(item["accepted"] for item in state["rounds"]))
        self.assertTrue((self.output / "round_002/refreshed/feedback.json").is_file())
        with patch("canvas.active_learning.campaign.train_committee") as train:
            self.assertEqual(run_campaign(self.config_path, self.output), state)
            train.assert_not_called()
        report = self.output / state["rounds"][0]["feedback"]
        report.write_text("{}")
        with self.assertRaisesRegex(ValueError, "artifact checksum"):
            run_campaign(self.config_path, self.output)

    def test_external_labels_wait_and_resume_same_selection(self):
        self.config["max_rounds"] = 1
        state = self.run_config()
        self.assertEqual(state["status"], "waiting_for_labels")
        self.assertEqual(state["labels_used"], 0)
        batch = Path(state["pending_labels"])
        candidates = batch.parent / "selection/candidates.extxyz"
        checksum = digest_file(candidates)
        from canvas.io.extxyz import read_frames
        from canvas.active_learning.labeling import structure_from_frame

        frame = next(read_frames(candidates))
        key = frame["info"]["candidate_id"]
        structure = structure_from_frame(frame)
        structure.add_site_property("REF_forces", np.zeros((2, 3)))
        batch.mkdir()
        with ExtXYZWriter(batch / "labels.extxyz") as writer:
            writer.write_frame(structure, candidate_id=key, REF_energy="0")
        (batch / "provenance.json").write_text(json.dumps({
            "reference_method": {"source": "analytic"},
            "units": {"energy": "eV", "forces": "eV/Angstrom"},
            "calculations": {key: {"electronic_converged": True, "evidence": "analytic"}},
        }))
        final = run_campaign(self.config_path, self.output)
        self.assertEqual(final["status"], "max_rounds_reached")
        self.assertEqual(final["labels_used"], 1)
        self.assertEqual(digest_file(candidates), checksum)

    def test_interrupted_training_reuses_labeled_stage(self):
        self.config["archive"] = {"labels": "archive.extxyz", "provenance": "archive.json"}
        self.config["label_budget"] = 1
        with patch("canvas.active_learning.campaign.train_committee",
                   side_effect=RuntimeError("interrupted")):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.run_config()
        saved = self.output / "round_001/feedback.json"
        checksum = digest_file(saved)
        with patch("canvas.active_learning.campaign.measure_feedback") as measure:
            state = run_campaign(self.config_path, self.output)
            measure.assert_not_called()
        self.assertEqual(digest_file(saved), checksum)
        self.assertEqual((state["status"], state["labels_used"]), ("budget_exhausted", 1))

    def test_convergence_and_rejection_are_distinct(self):
        self.config["archive"] = {"labels": "archive.extxyz", "provenance": "archive.json"}
        self.config["convergence"] = {"rounds": 1, "min_random_audits": 1, "max_hit_rate": 0.0}
        self.assertEqual(self.run_config()["status"], "converged_within_scope")
        self.output = self.root / "rejection"
        self.config["max_rejections"] = 1

        def reject(dataset, directory, config):
            directory.mkdir()
            report = {"accepted": False}
            (directory / "validation.json").write_text(json.dumps(report))
            return report

        with patch("canvas.active_learning.campaign.train_committee", side_effect=reject):
            final = self.run_config()
        self.assertEqual(final["status"], "no_progress")
        self.assertEqual(final["committee"], str((self.root / "accepted_models.json").resolve()))
        self.assertEqual(final["labels_used"], 1)


if __name__ == "__main__":
    unittest.main()
