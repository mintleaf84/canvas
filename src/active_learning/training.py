"""Train and validate a committee against a fixed dataset version."""

import math
from pathlib import Path

import numpy as np

from canvas.io.checkpoint import atomic_dump_json
from canvas.workflow.artifacts import digest, digest_file
from canvas.workflow.schema import read_json

from .committee import read_accepted_committee, verify_model_records
from .engine import _load_model
from .labeling import _geometry_key, read_reference, verify_dataset


def _evaluate(models, references):
    metrics = []
    for model in models:
        energy_squared, force_squared = [], []
        for reference in references:
            energy, forces, _ = model.compute(reference.structure.copy(),
                                                   compute_forces=True,
                                                   compute_stress=False)
            if not math.isfinite(energy):
                raise ValueError("Validation model returned nonfinite energy")
            forces = np.asarray(forces, float)
            if forces.shape != reference.forces.shape or not np.isfinite(forces).all():
                raise ValueError("Validation model returned invalid forces")
            energy_squared.append(((energy - reference.energy) / reference.structure.num_atoms) ** 2)
            force_squared.append(np.square(forces - reference.forces).ravel())
        row = {"energy_rmse": float(np.sqrt(np.mean(energy_squared))),
               "force_rmse": float(np.sqrt(np.mean(np.concatenate(force_squared))))}
        if any(not math.isfinite(value) for value in row.values()):
            raise ValueError("Nonfinite validation metric")
        metrics.append(row)
    return metrics


def _finetune_parent(path, manifest, dataset, seeds, head):
    """Verify lineage and match each seed to its accepted trainable checkpoint."""
    parent = read_accepted_committee(path)
    if parent["dataset_type"] != head and not (
        parent["dataset_type"].lower() == head.lower() == "default"
    ):
        raise ValueError("Parent committee head must match dataset_type")
    parent_path = Path(parent["dataset_manifest"]).resolve()
    if parent_path.name != "dataset.json":
        raise ValueError("Parent committee must reference a dataset.json manifest")
    parent_dataset = verify_dataset(parent_path.parent)
    if "dataset_sha256" in parent and parent["dataset_sha256"] != digest_file(parent_path):
        raise ValueError("Parent dataset manifest checksum mismatch")
    if (parent_dataset["reference_method"] != manifest["reference_method"]
            or parent_dataset["require_stress"] != manifest["require_stress"]
            or any(parent_dataset["files"][name] != manifest["files"][name]
                   for name in ("validation", "test"))):
        raise ValueError("Fine-tuning requires the same reference method and held-out splits")
    models = {row["seed"]: row for row in parent["models"]}
    if set(models) != set(seeds):
        raise ValueError("Fine-tuning seeds must match the accepted parent committee")
    if any("trainable_model_path" not in row for row in models.values()):
        raise ValueError("Parent committee has no trainable checkpoint for every member")
    if len({row["trainable_sha256"] for row in models.values()}) != len(models):
        raise ValueError("Parent members require distinct trainable checkpoints")

    old = read_reference(parent_path.parent / "train.extxyz")
    new = read_reference(dataset / "train.extxyz")
    added = {_geometry_key(row.structure): row for row in new}
    if len(added) != len(new) or len(new) <= len(old):
        raise ValueError("Fine-tuning requires a larger, unique cumulative training set")
    for row in old:
        match = added.get(_geometry_key(row.structure))
        if (match is None or match.energy != row.energy or
                not np.array_equal(match.forces, row.forces)):
            raise ValueError("Cumulative dataset is missing or has changed a parent training label")
    return parent, models


def train_committee(dataset_dir, output_dir, config, *, validate_only=False):
    """Train independent MACE members and commit validation-based acceptance.

    A completed member can be reused with matching inputs and a verified
    model file. An interrupted member restarts in a fresh attempt directory.
    Validation gates apply to every member. The final test split stays locked.
    """
    from canvas.train.schema import TRAIN_ALIASES, TRAIN_SPECS

    dataset, output = Path(dataset_dir).resolve(), Path(output_dir).resolve()
    manifest = verify_dataset(dataset)
    if manifest["require_stress"]:
        raise ValueError("Committee training currently requires an energy/force dataset. "
                         "Stress-loss training needs explicit TrainEngine backend support.")
    if not isinstance(config, dict):
        raise ValueError("Training configuration must be an object")
    allowed = {"seeds", "training", "limits", "dataset_type", "baseline_selection",
               "max_regression_fraction", "calibrate_energy", "parent_committee"}
    if config.keys() - allowed:
        raise ValueError(f"Unknown training options: {sorted(config.keys() - allowed)}")
    calibrate = config.get("calibrate_energy", False)
    if type(calibrate) is not bool:
        raise ValueError("calibrate_energy must be a boolean")
    seeds = config.get("seeds")
    if (not isinstance(seeds, list) or len(seeds) < 2
            or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Supply at least two distinct nonnegative integer seeds")
    head = config.get("dataset_type", "default")
    if not isinstance(head, str) or not head.strip():
        raise ValueError("dataset_type must name a common MACE head")
    limits = config.get("limits")
    metric_names = {"energy_rmse", "force_rmse"}
    if (not isinstance(limits, dict) or limits.keys() != metric_names
            or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
                   for v in limits.values())):
        raise ValueError(f"Supply finite nonnegative acceptance limits for {sorted(metric_names)}")
    regression = config.get("max_regression_fraction")
    baseline_path = config.get("baseline_selection")
    parent_path = config.get("parent_committee")
    if parent_path is not None and (
        not isinstance(parent_path, str) or not parent_path.strip() or baseline_path is not None
    ):
        raise ValueError("parent_committee requires a manifest path and excludes baseline_selection")
    has_baseline = baseline_path is not None or parent_path is not None
    if (regression is not None) != has_baseline:
        raise ValueError("Provide max_regression_fraction with baseline_selection or parent_committee")
    if regression is not None and (type(regression) not in (int, float)
                                   or not math.isfinite(regression) or regression < 0):
        raise ValueError("max_regression_fraction must be finite and nonnegative")
    raw_training = config.get("training", {})
    if not isinstance(raw_training, dict):
        raise ValueError("training must be an object of TrainEngine parameters")
    training = {}
    available = {spec.name for spec in TRAIN_SPECS} | {"compute_device", "tensor_dtype"}
    controlled = {"train_file", "input_structure", "valid_file", "auto_split", "output_dir",
                  "output_prefix", "random_seed", "resume_calc", "potential_path",
                  "potential_type", "energy_key", "forces_key", "compute_stress"}
    for key, value in raw_training.items():
        canonical = TRAIN_ALIASES.get(key.lower(), key)
        if canonical not in available or canonical in controlled or canonical in training:
            raise ValueError(f"Unsupported or campaign-controlled training option: {key}")
        training[canonical] = value
    if parent_path is None and training.get("reference_energies") is None:
        raise ValueError("Supply training.reference_energies for independent scratch training")
    baseline, initial_models = [], {}
    parent_info = {}
    if parent_path is not None:
        if training.get("foundation_head") is not None:
            raise ValueError("Parent committee determines the source head")
        parent, initial_models = _finetune_parent(parent_path, manifest, dataset, seeds, head)
        baseline = parent["models"]
        parent_info = {"parent_committee": str(Path(parent_path).resolve()),
                       "parent_committee_sha256": digest_file(parent_path)}
    elif baseline_path is not None:
        selection = read_json(baseline_path)
        params = selection["parameters"]
        if params["dataset_type"] != head and not (
            params["dataset_type"].lower() == head.lower() == "default"
        ):
            raise ValueError("Baseline head must match the candidate committee head")
        baseline = [{"model_path": path, "sha256": value} for path, value in
                    selection["model_sha256"].items()]
        if len({row["sha256"] for row in baseline}) < 2:
            raise ValueError("Baseline requires at least two models")
        verify_model_records(baseline)
    identity = digest({"dataset": digest_file(dataset / "dataset.json"), "config": config,
                       "baseline": baseline, "version": 1, **parent_info})
    if validate_only:
        return None
    from canvas.train.engine import TrainEngine

    output.mkdir(parents=True, exist_ok=True)
    state_path = output / "training_state.json"
    if state_path.exists():
        state = read_json(state_path)
        if state["identity"] != identity:
            raise ValueError("Training output belongs to a different dataset or configuration")
    else:
        if any(output.iterdir()):
            raise ValueError("A new training directory must be empty")
        state = {"identity": identity, "members": []}
        atomic_dump_json(state, state_path)
    records = state["members"]
    # A saved member occupies one requested seed in order. File checksums alone
    # cannot authenticate a missing/swapped seed or an extra completed member.
    if (not isinstance(records, list) or len(records) > len(seeds)
            or any(not isinstance(row, dict) or type(row.get("seed")) is not int
                   or row["seed"] != seeds[index]
                   for index, row in enumerate(records))):
        raise ValueError(
            "Training state members do not match the requested seed prefix"
        )
    verify_model_records(records)
    completed = output / "validation.json"
    if completed.exists():
        if len(records) != len(seeds):
            raise ValueError(
                "Completed validation requires every requested committee member"
            )
        report = read_json(completed)
        if report["identity"] != identity or report["models"] != records:
            raise ValueError("Validation report and training state do not match")
        _commit_acceptance(output, report)
        return report
    references = read_reference(dataset / "validation.extxyz")
    options = {"dataset_type": head, "device": training.get("compute_device", "cpu"),
               "dtype": training.get("tensor_dtype", "float32")}
    if calibrate:
        from .energy_calibration import calibrate_member, calibration_element

        train_references = read_reference(dataset / "train.extxyz")
        element = calibration_element(train_references, references)
    for index, seed in enumerate(seeds[len(records):], start=len(records)):
        member = output / f"member_{index:02d}"
        member.mkdir(exist_ok=True)
        attempt_index = 0
        while (member / f"attempt_{attempt_index:02d}").exists():
            attempt_index += 1
        attempt = member / f"attempt_{attempt_index:02d}"
        params = dict(training, potential_type="mace", train_file=dataset / "train.extxyz",
                      valid_file=dataset / "validation.extxyz", auto_split=False,
                      output_dir=attempt, output_prefix="member", random_seed=seed,
                      resume_calc=False, compute_stress=False,
                      energy_key="REF_energy", forces_key="REF_forces")
        source = initial_models.get(seed)
        if source is not None:
            verify_model_records([source])
            params["potential_path"] = Path(source["trainable_model_path"])
        result = TrainEngine(params=params).run()
        model_path = Path(result.deployed_model_path).resolve()
        if attempt.resolve() not in model_path.parents:
            raise ValueError("TrainEngine returned a model outside its attempt directory")
        record = {"seed": seed, "model_path": str(model_path), "sha256": digest_file(model_path)}
        trainable = getattr(result, "metadata", {}).get("trainable_model_path")
        if trainable is not None:
            trainable = Path(trainable).resolve()
            if attempt.resolve() not in trainable.parents:
                raise ValueError("TrainEngine returned a trainable model outside its attempt directory")
            record.update(trainable_model_path=str(trainable), trainable_sha256=digest_file(trainable))
        elif source is not None:
            raise ValueError("Fine-tuning did not publish a trainable model")
        if source is not None:
            record["initialized_from"] = {"path": source["trainable_model_path"],
                                          "sha256": source["trainable_sha256"]}
        if any(record["sha256"] == previous.get("energy_calibration", {}).get(
                "source_sha256", previous["sha256"]) for previous in records):
            raise ValueError("Training produced duplicate committee model contents")
        if calibrate:
            record = calibrate_member(record, train_references, references, element, options)
            record["energy_calibration"]["train_sha256"] = manifest["files"]["train"]
            if any(record["sha256"] == previous["sha256"] for previous in records):
                raise ValueError("Calibration produced duplicate committee model contents")
        records.append(record)
        atomic_dump_json(state, state_path)
    candidate_metrics = _evaluate([_load_model(row["model_path"], **options)
                                   for row in records], references)
    baseline_metrics = _evaluate([_load_model(row["model_path"], **options)
                                  for row in baseline], references) if baseline else []
    gates = dict(limits)
    if baseline_metrics:
        for key in gates:
            baseline_worst = max(row[key] for row in baseline_metrics)
            gates[key] = min(gates[key], baseline_worst * (1 + regression))
    violations = [{"member": i, "metric": name, "value": row[name], "limit": gates[name]}
                  for i, row in enumerate(candidate_metrics) for name in sorted(gates)
                  if row[name] > gates[name]]
    report = {"schema_version": 1, "identity": identity, "accepted": not violations,
              "dataset_manifest": str(dataset / "dataset.json"), "dataset_type": head,
              "models": records, "metrics": candidate_metrics, "baseline_metrics": baseline_metrics,
              "limits": gates, "violations": violations,
              "units": {"energy_rmse": "eV/atom", "force_rmse": "eV/Angstrom"}}
    report["dataset_sha256"] = digest_file(dataset / "dataset.json")
    if parent_info:
        report.update(parent_info)
    atomic_dump_json(report, completed)
    _commit_acceptance(output, report)
    return report


def _commit_acceptance(output, report):
    if report["accepted"]:
        fields = ("schema_version", "identity", "accepted", "models", "dataset_type",
                  "dataset_manifest", "dataset_sha256")
        atomic_dump_json({key: report[key] for key in fields if key in report},
                         output / "accepted_models.json")
