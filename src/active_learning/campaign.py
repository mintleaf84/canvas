"""Resume an offline active-learning campaign through verified round artifacts."""

from contextlib import contextmanager
import fcntl
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from canvas.io.checkpoint import atomic_dump_json
from canvas.io.extxyz import read_frames
from canvas.workflow.artifacts import digest, digest_file
from canvas.workflow.schema import read_json

from .committee import read_accepted_committee
from .engine import ActiveLearningEngine
from .feedback import _check_thresholds, measure_feedback, refresh_feedback
from .labeling import (ReferenceFrame, _geometry_key, _same_geometry, _write_reference, import_labels,
                       read_reference, structure_from_frame, verify_dataset)
from .training import train_committee


@contextmanager
def _campaign_lock(directory):
    """Release the advisory lock when the process exits, including interruptions."""
    with (directory / ".campaign.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("The campaign already has an active writer") from error
        yield


def _replay_labels(selection, archive, evidence, manifest, output):
    """Materialize only the selected labels from an existing reference archive."""
    candidates = list(read_frames(selection / "candidates.extxyz"))
    rows, calculations = [], {}
    for frame in candidates:
        key = frame["info"]["candidate_id"]
        structure = structure_from_frame(frame)
        geometry = _geometry_key(structure)
        ref = archive.get(geometry)
        if ref is None or not _same_geometry(ref.structure, structure):
            raise ValueError(f"No matching archived label for {key}")
        snapshot = structure.copy()
        snapshot.info["candidate_id"] = key
        rows.append(ReferenceFrame(snapshot, ref.energy, ref.forces, ref.stress))
        calculations[key] = dict(evidence[geometry])
    output.mkdir()
    labels = output / "labels.extxyz"
    _write_reference(labels, rows)
    provenance = dict(reference_method=manifest["reference_method"],
                      units=manifest["units"], require_stress=manifest["require_stress"],
                      labels_sha256=digest_file(labels), calculations=calculations)
    if "stress" in manifest["units"]:
        provenance["stress_convention"] = "tensile_positive_cauchy"
    atomic_dump_json(provenance, output / "provenance.json")


def _read_archive(label_path, provenance_path, manifest, geometries):
    provenance = read_json(provenance_path)
    if (provenance["labels_sha256"] != digest_file(label_path)
            or provenance["reference_method"] != manifest["reference_method"]
            or provenance["units"] != manifest["units"]):
        raise ValueError("Replay archive checksum or reference method does not match")
    if "stress" in manifest["units"] and (
        provenance.get("stress_convention") != "tensile_positive_cauchy"
    ):
        raise ValueError("Replay archive must use tensile-positive Cauchy stress")
    rows = read_reference(label_path, require_stress=manifest["require_stress"])
    archive = {_geometry_key(row.structure): row for row in rows}
    if len(archive) != len(rows) or not geometries <= archive.keys():
        raise ValueError("Replay archive must contain distinct labels covering the candidate pool")
    calculations = provenance["calculations"]
    if set(calculations) != set(archive) or any(
        entry.get("electronic_converged") is not True
        or not isinstance(entry.get("evidence"), str) or not entry["evidence"].strip()
        for entry in calculations.values()
    ):
        raise ValueError("Replay archive requires convergence evidence for each geometry")
    return archive, calculations


def _select_round(settings, accepted, dataset, output, *, random):
    engine = ActiveLearningEngine(dict(settings, accepted_committee=str(accepted),
                                       training_reference=str(dataset / "train.extxyz"),
                                       output_dir=str(output)))
    with TemporaryDirectory(prefix=".select-", dir=output.parent) as staged:
        temporary = Path(staged) / "materialized"
        engine.run(random=random).save(temporary)
        temporary.rename(output)


def run_campaign(configuration, output_dir, *, base_dir=None, validate_only=False):
    """Run or resume a bounded offline campaign. Return its state report."""
    if isinstance(configuration, dict):
        config_path = None
        config = configuration
        base = Path.cwd() if base_dir is None else Path(base_dir).resolve()
    else:
        config_path = Path(configuration).resolve()
        config = read_json(config_path)
        base = config_path.parent
    output = Path(output_dir).resolve()
    required = {"initial_committee", "selection", "training", "max_rounds", "label_budget",
                "force_error_threshold"}
    optional = {"archive", "strategy", "use_feedback", "max_rejections", "convergence"}
    if not isinstance(config, dict) or not required <= config.keys() or config.keys() - required - optional:
        raise ValueError("Invalid campaign configuration fields")
    if not all(isinstance(config[key], dict) for key in ("selection", "training")):
        raise ValueError("Campaign selection and training must be JSON objects")
    selection = dict(config["selection"])
    training = dict(config["training"])
    if selection.keys() & {"model_paths", "accepted_committee", "training_reference",
                           "output_dir", "error_feedback"}:
        raise ValueError("The campaign manages model, training-reference and feedback paths")
    if training.keys() & {"baseline_selection", "parent_committee"}:
        raise ValueError("The campaign manages baseline and parent committee paths")
    regression = training.get("max_regression_fraction")
    if type(regression) not in (int, float) or not math.isfinite(regression) or regression < 0:
        raise ValueError("Provide a finite nonnegative training.max_regression_fraction")
    method = training.pop("mode", "scratch")
    strategy = config.get("strategy", "active")
    use_feedback = config.get("use_feedback", False)
    if method not in ("scratch", "finetune") or strategy not in ("active", "random"):
        raise ValueError("Invalid campaign training mode or selection strategy")
    if type(use_feedback) is not bool or (use_feedback and strategy == "random"):
        raise ValueError("Feedback requires active selection")
    radius = selection.pop("feedback_radius", None)
    if use_feedback and (
        type(radius) not in (int, float) or not math.isfinite(radius) or radius <= 0
        or not selection.get("audit_fraction", 0)
    ):
        raise ValueError("Campaign feedback requires a positive radius and audit fraction")
    if not use_feedback and radius is not None:
        raise ValueError("feedback_radius requires use_feedback")
    max_rounds, budget = config["max_rounds"], config["label_budget"]
    max_rejections = config.get("max_rejections", 2)
    for value in (max_rounds, budget, max_rejections, selection["budget"]):
        if type(value) is not int or value < 1:
            raise ValueError("Campaign budgets and limits must be positive integers")
    threshold = config["force_error_threshold"]
    _check_thresholds(selection["lower_threshold"], threshold)
    convergence = config.get("convergence")
    if convergence is not None and (
        not isinstance(convergence, dict) or set(convergence) != {"rounds", "min_random_audits", "max_hit_rate"}
        or any(type(convergence[key]) is not int or convergence[key] < 1
               for key in ("rounds", "min_random_audits"))
        or type(convergence["max_hit_rate"]) not in (int, float)
        or not 0 <= convergence["max_hit_rate"] <= 1
        or strategy != "active" or not selection.get("random_audit_fraction", 0)
    ):
        raise ValueError("Convergence requires consecutive rounds and a random-audit criterion")

    def path(value):
        return (base / Path(value).expanduser()).resolve()

    initial = path(config["initial_committee"])
    initial_committee = read_accepted_committee(initial)
    training.setdefault("dataset_type", initial_committee["dataset_type"])
    if method == "finetune":
        seeds = training.get("seeds")
        if not isinstance(seeds, list) or sorted(seeds) != sorted(row["seed"] for row in initial_committee["models"]):
            raise ValueError("Fine-tuning seeds must match the initial committee")
        if any("trainable_model_path" not in row for row in initial_committee["models"]):
            raise ValueError("Initial committee needs trainable checkpoints for fine-tuning")
    data_path = Path(initial_committee["dataset_manifest"]).resolve()
    if data_path.name != "dataset.json":
        raise ValueError("Initial committee must reference a dataset.json manifest")
    initial_data = data_path.parent
    manifest = verify_dataset(initial_data)
    if "dataset_sha256" in initial_committee and initial_committee["dataset_sha256"] != digest_file(data_path):
        raise ValueError("Initial committee dataset checksum mismatch")
    trajectories = selection["trajectories"]
    if (not isinstance(trajectories, list) or not trajectories
            or any(not isinstance(entry, str) or not entry.strip() for entry in trajectories)):
        raise ValueError("Campaign trajectories must be a nonempty list of paths")
    selection["trajectories"] = [str(path(entry)) for entry in trajectories]
    # Fail early on invalid selection fields before committing a new run.
    ActiveLearningEngine(dict(selection, accepted_committee=str(initial),
                              training_reference=str(initial_data / "train.extxyz")))
    sources = [initial, data_path, *map(Path, selection["trajectories"])]
    if config_path is not None:
        sources.append(config_path)
    # Held-out structures must never enter a replay or an external labeling request.
    held_out = {_geometry_key(ref.structure) for name in ("validation", "test")
                for ref in read_reference(initial_data / f"{name}.extxyz")}
    pool = {_geometry_key(structure_from_frame(frame)) for trajectory in selection["trajectories"]
            for frame in read_frames(trajectory)}
    if held_out & pool:
        raise ValueError("Candidate trajectories overlap held-out data")
    archive = evidence = None
    if "archive" in config:
        replay = config["archive"]
        if not isinstance(replay, dict) or set(replay) != {"labels", "provenance"}:
            raise ValueError("Campaign archive requires labels and provenance paths")
        labels, provenance = path(replay["labels"]), path(replay["provenance"])
        sources.extend((labels, provenance))
        archive, evidence = _read_archive(labels, provenance, manifest, pool)

    if validate_only:
        return None
    fingerprints = {str(source): digest_file(source) for source in sources}
    if config_path is None:
        fingerprints["inline_configuration"] = digest(config)
    identity = digest(fingerprints)
    output.mkdir(parents=True, exist_ok=True)
    state_file = output / "campaign.json"
    with _campaign_lock(output):
        if state_file.exists():
            state = read_json(state_file)
            if state["identity"] != identity:
                raise ValueError("Campaign inputs changed since initialization")
            for artifact, checksum in state["artifacts"].items():
                if digest_file(output / artifact) != checksum:
                    raise ValueError(f"Campaign artifact checksum mismatch: {artifact}")
            read_accepted_committee(state["committee"])
            verify_dataset(state["dataset"])
            for row in state["rounds"]:
                if row["accepted"]:
                    read_accepted_committee((output / row["validation"]).with_name("accepted_models.json"))
            if state["status"] not in ("running", "waiting_for_labels"):
                return state
        else:
            if any(entry.name != ".campaign.lock" for entry in output.iterdir()):
                raise ValueError("A new campaign output directory must be empty")
            state = {"schema_version": 1, "identity": identity, "status": "running",
                     "labels_used": 0, "committee": str(initial), "dataset": str(initial_data),
                     "rounds": [], "artifacts": {}, "rejections": 0, "qualifying_rounds": 0}
            atomic_dump_json(state, state_file)

        def commit(artifacts, **updates):
            for artifact in artifacts:
                state["artifacts"][str(artifact.relative_to(output))] = digest_file(artifact)
            state.update(updates)
            atomic_dump_json(state, state_file)

        def finish(status):
            commit((), status=status, pending_labels=None)
            return state

        while len(state["rounds"]) < max_rounds and state["labels_used"] < budget:
            round_index = len(state["rounds"])
            work = output / f"round_{round_index + 1:03d}"
            work.mkdir(exist_ok=True)
            current = Path(state["committee"])
            dataset = Path(state["dataset"])
            selection_dir = work / "selection"
            selection_file = selection_dir / "selection.json"
            settings = dict(selection, seed=selection.get("seed", 42) + round_index,
                            budget=min(selection["budget"], budget - state["labels_used"]))
            histories = [output / row["feedback"] for row in state["rounds"]]
            if (use_feedback and histories
                    and round(settings["budget"] * settings["audit_fraction"]) > 0):
                refreshed = work / "refreshed"
                if not refreshed.exists():
                    refresh_feedback(histories, dataset, current, refreshed,
                                     lower_threshold=settings["lower_threshold"],
                                     force_error_threshold=threshold,
                                     device=settings.get("device", "cpu"),
                                     dtype=settings.get("dtype", "float64"))
                commit((refreshed / "feedback.json", refreshed / "candidates.extxyz"))
                settings.update(error_feedback=str(refreshed / "feedback.json"), feedback_radius=radius)
            if not selection_dir.exists():
                _select_round(settings, current, dataset, selection_dir, random=strategy == "random")
            report = read_json(selection_file)
            candidates = selection_dir / "candidates.extxyz"
            if digest_file(candidates) != report["candidates_sha256"]:
                raise ValueError("Campaign candidate checksum mismatch")
            commit((selection_file, candidates), status="running", pending_labels=None)
            count = len(report["selected"])
            if count > settings["budget"]:
                raise ValueError("Campaign selection exceeds its remaining label budget")
            if not count:
                return finish("no_progress")

            batch = work / "labels"
            if archive is not None and not batch.exists():
                with TemporaryDirectory(prefix=".archive-", dir=work) as temporary:
                    staged = Path(temporary) / "labels"
                    _replay_labels(selection_dir, archive, evidence, manifest, staged)
                    staged.rename(batch)
            labels, provenance = batch / "labels.extxyz", batch / "provenance.json"
            if not labels.is_file() or not provenance.is_file():
                commit((), status="waiting_for_labels", pending_labels=str(batch))
                return state
            next_data = work / "dataset"
            data_result = import_labels(selection_dir, labels, provenance, dataset / "train.extxyz",
                                        dataset / "validation.extxyz", dataset / "test.extxyz", next_data)
            # import_labels checks the saved inputs when reusing an existing snapshot.
            feedback_file = work / "feedback.json"
            if not feedback_file.exists():
                measure_feedback(selection_dir, next_data, feedback_file, force_error_threshold=threshold)
            feedback = read_json(feedback_file)
            if (feedback["selection_sha256"] != digest_file(selection_file)
                    or feedback["source_train_sha256"] != verify_dataset(next_data)["files"]["train"]
                    or feedback["force_error_threshold_ev_per_angstrom"] != threshold):
                raise ValueError("Campaign feedback does not match its inputs")
            commit((labels, provenance, data_result, feedback_file,
                    *(next_data / f"{name}.extxyz" for name in ("train", "validation", "test"))))
            next_committee = work / "committee"
            config_key = "parent_committee" if method == "finetune" else "baseline_selection"
            validation = train_committee(next_data, next_committee, dict(
                training, **{config_key: str(current if method == "finetune" else selection_file)},
            ))
            accepted = validation["accepted"]
            artifacts = [next_committee / "validation.json"]
            if accepted:
                published = next_committee / "accepted_models.json"
                read_accepted_committee(published)
                artifacts.append(published)
                state["committee"] = str(published)
            audits = feedback["audit_by_strategy"].get("random", {"count": 0, "hits": 0})
            # Evaluate the incoming committee from these pre-training observations.
            # A rejected proposal cannot be called converged.
            quarantined = sum(row["classification"] in ("invalid_geometry", "high_uncertainty")
                              for row in report["frames"])
            remaining_candidates = sum(
                row["classification"] == "candidate" and row["selection_status"] == "not_selected"
                for row in report["frames"]
            )
            if (convergence and accepted and not quarantined and not remaining_candidates
                    and audits["count"] >= convergence["min_random_audits"]
                    and audits["hits"] / audits["count"] <= convergence["max_hit_rate"]):
                state["qualifying_rounds"] += 1
            else:
                state["qualifying_rounds"] = 0
            state["rejections"] = 0 if accepted else state["rejections"] + 1
            state["rounds"].append({"count": count, "accepted": accepted,
                                    "feedback": str(feedback_file.relative_to(output)),
                                    "validation": str(artifacts[0].relative_to(output)),
                                    "quarantined": quarantined,
                                    "remaining_candidates": remaining_candidates,
                                    "audit_by_strategy": feedback["audit_by_strategy"]})
            terminal = "running"
            if convergence and state["qualifying_rounds"] >= convergence["rounds"]:
                terminal = "converged_within_scope"
            elif state["rejections"] >= max_rejections:
                terminal = "no_progress"
            commit(artifacts, labels_used=state["labels_used"] + count, dataset=str(next_data),
                   status=terminal)
            if terminal != "running":
                return state
        return finish("budget_exhausted" if state["labels_used"] == budget else "max_rounds_reached")
