"""Offline selection records and native candidate serialization."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Optional, Tuple

from canvas.core.structure import ExtXYZWriter, Structure
from canvas.io.checkpoint import atomic_dump_json, sanitize_for_json
from canvas.workflow.artifacts import digest_file


@dataclass(frozen=True)
class FrameAssessment:
    """Provenance and force disagreement for one evaluated frame."""

    candidate_id: str
    trajectory: str
    frame_index: int
    step: Optional[int]
    geometry_sha256: str
    classification: str
    u_max_ev_per_angstrom: Optional[float] = None
    u_rms_ev_per_angstrom: Optional[float] = None
    max_atom_index: Optional[int] = None
    u_atom_ev_per_angstrom: Tuple[float, ...] = ()
    selection_status: str = "not_selected"
    detail: Optional[str] = None
    training_descriptor_distance: Optional[float] = None
    feedback_descriptor_distance: Optional[float] = None
    audit_strategy: Optional[str] = None
    feedback_strength: Optional[float] = None


@dataclass(frozen=True)
class ActiveLearningResult:
    """One offline selection result with frame assessments and selected geometry."""

    params: dict
    model_sha256: Tuple[str, ...]
    trajectory_sha256: Tuple[str, ...]
    frames: Tuple[FrameAssessment, ...]
    selected: Tuple[FrameAssessment, ...]
    structures: Tuple[Structure, ...]
    training_reference_sha256: Optional[str] = None
    error_feedback_sha256: Optional[str] = None

    def save(self, output_dir=None) -> Path:
        """Write a new output directory and commit its report after the ExtXYZ."""
        directory = Path(output_dir if output_dir is not None else self.params["output_dir"])
        directory.mkdir(parents=True, exist_ok=False)
        candidates = directory / "candidates.extxyz"
        with ExtXYZWriter(candidates) as writer:
            for record, structure in zip(self.selected, self.structures):
                snapshot = structure.copy()
                snapshot.info.update(
                    candidate_id=record.candidate_id,
                    source_trajectory=record.trajectory,
                    source_frame_index=record.frame_index,
                )
                writer.write_frame(snapshot, step=record.step)
        report = directory / "selection.json"

        def frame_record(frame):
            row = asdict(frame)
            for key in ("training_descriptor_distance", "feedback_descriptor_distance",
                        "audit_strategy", "feedback_strength"):
                if row[key] is None:
                    del row[key]
            return row

        payload = {
            "schema_version": 1,
            "uncertainty": "sqrt(mean_m(sum_xyz((F_m - mean_m(F_m))^2)))",
            "force_unit": "eV/Angstrom",
            "index_base": 0,
            "parameters": self.params,
            "model_sha256": dict(zip(self.params["model_paths"], self.model_sha256)),
            "trajectory_sha256": dict(zip(self.params["trajectories"], self.trajectory_sha256)),
            "frames": [frame_record(frame) for frame in self.frames],
            "selected": [frame_record(frame) for frame in self.selected],
            "candidates_sha256": digest_file(candidates),
        }
        if self.training_reference_sha256 is not None:
            payload["training_reference_sha256"] = self.training_reference_sha256
        if self.error_feedback_sha256 is not None:
            payload["error_feedback_sha256"] = self.error_feedback_sha256
        # Reject nonfinite diagnostics before committing a report. JSON has no
        # NaN/Infinity numbers; replacing them by null would lose their meaning.
        json.dumps(payload, default=sanitize_for_json, allow_nan=False)
        atomic_dump_json(payload, report)
        return report.resolve()
