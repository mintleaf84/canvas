"""Load checksum-verified MACE committee artifacts."""

from pathlib import Path

from canvas.workflow.artifacts import digest_file
from canvas.workflow.schema import read_json


def verify_model_records(records):
    """Check the deployed files and any trainable or calibration source files."""
    for record in records:
        if digest_file(record["model_path"]) != record["sha256"]:
            raise ValueError(f"Model checksum mismatch: {record['model_path']}")
        if "trainable_model_path" in record and (
            digest_file(record["trainable_model_path"]) != record["trainable_sha256"]
        ):
            raise ValueError(f"Trainable model checksum mismatch: {record['trainable_model_path']}")
        calibration = record.get("energy_calibration")
        if calibration and digest_file(calibration["source_model_path"]) != calibration["source_sha256"]:
            raise ValueError(f"Source model checksum mismatch: {calibration['source_model_path']}")


def read_accepted_committee(path):
    """Read a published acceptance manifest and verify the deployed members."""
    path = Path(path).resolve()
    report = read_json(path)
    if (report.get("schema_version") != 1
            or report.get("accepted", path.name == "accepted_models.json") is not True):
        raise ValueError(f"Expected an accepted committee manifest: {path}")
    if not isinstance(report.get("dataset_type"), str) or not report["dataset_type"].strip():
        raise ValueError("Accepted committee requires a valid prediction head")
    records = report["models"]
    if (len(records) < 2 or len({row["sha256"] for row in records}) != len(records)
            or len({row["seed"] for row in records}) != len(records)):
        raise ValueError("An accepted committee requires distinct models and seeds")
    verify_model_records(records)
    return report
