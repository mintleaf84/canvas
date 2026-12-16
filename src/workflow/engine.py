"""Process-isolated DAG execution, nested workflows and verified recovery."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import json
import multiprocessing
import os
from pathlib import Path
import signal
import time
import traceback
import uuid

import numpy as np

from canvas.core.structure import Structure
from canvas.workflow.artifacts import (
    atomic_write,
    clone_structure,
    decode,
    digest,
    digest_file,
    encode,
    load_artifact,
    save_artifact,
)
from canvas.workflow.checkpoint import run_lock, save_state, source_digest
from canvas.workflow.result import WorkflowResult
from canvas.workflow.schema import normalize, read_json, reference, value_type


def _velocity_state(value, policy):
    """Apply inheritance policy to single structures and map collections."""
    if isinstance(value, Structure):
        if policy != "preserve" and hasattr(value, "velocities"):
            del value.velocities
    elif isinstance(value, list):
        for item in value:
            _velocity_state(item, policy)


def _worker(node, encoded_inputs, base, directory, resume):
    """Run in a spawned process; only this worker changes its cwd or thread state."""
    directory = Path(directory)
    if hasattr(os, "setsid") and "_CANVAS_WORKFLOW_GROUP" not in os.environ:
        os.setsid()
        os.environ["_CANVAS_WORKFLOW_GROUP"] = str(os.getpgrp())
    cores = node["resources"]["cpu_cores"]
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = str(cores)
    with (directory / "run.log").open("a", encoding="utf-8", buffering=1) as stream:
        with redirect_stdout(stream), redirect_stderr(stream):
            try:
                os.chdir(directory)
                inputs = decode(encoded_inputs)
                kind = node["node_type"]
                if kind == "calculation":
                    from canvas.core.execution import execution_context

                    limits = execution_context({"cpu_threads": cores})
                else:
                    from threadpoolctl import threadpool_limits

                    limits = threadpool_limits(limits=cores)
                with limits:
                    if kind == "calculation":
                        from canvas.workflow.adapters import calculate

                        outputs = calculate(node, inputs, base, directory, resume)
                    elif kind == "transform":
                        from canvas.workflow.transforms import transform

                        outputs = transform(
                            node["operation_type"], inputs, node["parameters"]
                        )
                    else:
                        outputs = _composite(node, inputs, directory, resume)
                if isinstance(outputs.get("records"), dict):
                    from canvas.workflow.reporting import write_candidate_report

                    write_candidate_report(directory, outputs["records"])
                save_artifact(directory / "outputs.json", outputs)
            except BaseException as exc:
                traceback.print_exc()
                atomic_write(
                    directory / "error.json",
                    {"error": str(exc), "exception": type(exc).__name__},
                )
                raise SystemExit(1)


def _candidate_evidence(definition, state_file, output):
    """Read a named candidate port as diagnostic evidence after child failure."""
    ref = reference(definition["outputs"][output])
    if not ref or ref[0] == "inputs":
        return None
    state_file = Path(state_file)
    if not state_file.is_file():
        return None
    state = read_json(state_file)
    record = state.get("nodes", {}).get(ref[0], {})
    if record.get("status") == "succeeded":
        return load_artifact(record["artifact_file"], record["artifact_sha256"]).get(
            ref[1]
        )
    directory = record.get("work_directory")
    if not directory:
        return None
    child = next(n for n in definition["nodes"] if n["id"] == ref[0])
    if child["node_type"] == "workflow":
        return _candidate_evidence(
            child["workflow"],
            Path(directory) / "workflow" / "workflow_state.json",
            ref[1],
        )
    diagnostic = Path(directory) / "failed_candidate.json"
    if diagnostic.is_file() and ref[1] == "candidate":
        return load_artifact(diagnostic)["candidate"]
    return None


def _composite(node, inputs, directory, resume):
    """Run child schedulers inside the parent's reserved CPU/GPU allocation."""
    child = node["workflow"]
    if node["node_type"] == "workflow":
        result = WorkflowEngine._normalized(child, inputs, directory / "workflow").run(
            resume=resume
        )
        if not result.success:
            raise RuntimeError(f"Subworkflow failed: {result.state_file}")
        return result.outputs
    from collections import Counter
    from canvas.workflow.candidates import geometry_digest, records_envelope
    from canvas.workflow.reporting import write_candidate_report

    items = inputs.pop("items")
    if not isinstance(items, list) or not all(
        isinstance(item, Structure) for item in items
    ):
        raise TypeError("map requires a structure collection")
    wrapper = {
        "workflow_version": "1.0",
        "max_workers": child["max_workers"],
        "cpu_budget": node["resources"]["cpu_cores"],
        "base_directory": child["base_directory"],
        "inputs": {},
        "input_types": {},
        "nodes": [],
        "outputs": {},
        "output_types": {},
        "failure_policy": "continue_independent",
        "output_directory": str(directory / "map"),
    }
    identities = set()
    occurrences = Counter()
    item_rows = []
    for index, source in enumerate(items):
        item = clone_structure(source)
        geometry_hash = geometry_digest(item)
        occurrences[geometry_hash] += 1
        identity = str(
            item.info.get("workflow_candidate_id")
            or f"candidate_{geometry_hash[:16]}_{occurrences[geometry_hash]}"
        )
        if identity in identities:
            raise ValueError(f"Duplicate candidate ID in map input: {identity}")
        identities.add(identity)
        item.info["workflow_candidate_id"] = identity
        name = "item_" + digest(identity)[:20]
        bindings = {**inputs, node["item_input"]: item}
        instance = deepcopy(child)
        required_cores = max(n["resources"]["cpu_cores"] for n in instance["nodes"])
        instance["cpu_budget"] = required_cores
        instance["max_workers"] = 1
        wrapper["nodes"].append(
            {
                "id": name,
                "node_type": "workflow",
                "workflow": instance,
                "inputs": bindings,
                "input_types": child["input_types"],
                "output_types": child["output_types"],
                "depends_on": [],
                "resources": {"cpu_cores": required_cores},
                "velocity_policy": "preserve",
            }
        )
        item_rows.append(
            {
                "candidate_id": identity,
                "input_index": index,
                "input_structure_sha256": geometry_hash,
                "node_id": name,
            }
        )
    collected = {key: [] for key in child["outputs"]}
    records = []
    if items:
        result = WorkflowEngine._normalized(wrapper, {}, directory / "map").run(
            resume=resume
        )
        for row in item_rows:
            record = result.nodes[row["node_id"]]
            status = record["status"]
            evidence = {
                **row,
                "status": status,
                "candidate": None,
                "state_file": str(
                    Path(record.get("work_directory", directory))
                    / "workflow"
                    / "workflow_state.json"
                ),
                "error": record.get("error"),
            }
            if status == "succeeded":
                values = load_artifact(
                    record["artifact_file"], record["artifact_sha256"]
                )
                for key in collected:
                    collected[key].append(values[key])
                if node.get("candidate_output"):
                    evidence["candidate"] = values[node["candidate_output"]]
                evidence["outputs"] = values
                evidence["reused"] = record.get("reused", False)
            elif node.get("candidate_output"):
                evidence["candidate"] = _candidate_evidence(
                    child, evidence["state_file"], node["candidate_output"]
                )
            records.append(evidence)
    statistics = dict(Counter(row["status"] for row in records))
    statistics["total"] = len(records)
    statistics.setdefault("succeeded", 0)
    statistics.setdefault("failed", 0)
    envelope = records_envelope(records, statistics=statistics)
    write_candidate_report(directory, envelope)
    failures = sum(row["status"] not in ("succeeded", "skipped") for row in records)
    if failures and node.get("on_item_failure", "stop") == "stop":
        raise RuntimeError(
            f"Mapped workflow failed for {failures} candidates; "
            "see candidate_report.json"
        )
    if statistics["succeeded"] < node.get("min_successful_items", 0):
        raise RuntimeError(
            f"Only {statistics['succeeded']} candidates succeeded; "
            f"min_successful_items={node['min_successful_items']}"
        )
    return {**collected, "records": envelope, "statistics": statistics}


class WorkflowEngine:
    """Execute a validated JSON workflow while preserving all native engine APIs.

    Inputs can be files, immutable exported artifacts or explicitly declared
    Python Structure values. Every consumer receives an independent snapshot.
    Outputs are portable data; arbitrary Python objects are never unpickled.
    """

    def __init__(
        self, configuration, *, base_dir=None, inputs=None, output_directory=None
    ):
        if isinstance(configuration, (str, Path)):
            path = Path(configuration).expanduser().resolve()
            definition = normalize(
                read_json(path), path.parent, seen_files=(str(path),)
            )
        else:
            definition = normalize(configuration, base_dir)
        self._initialize(definition, inputs or {}, output_directory)

    @classmethod
    def _normalized(cls, definition, inputs, output_directory):
        instance = cls.__new__(cls)
        instance._initialize(definition, inputs, output_directory)
        return instance

    def _initialize(self, definition, inputs, output_directory):
        self.definition = deepcopy(definition)
        self.base = Path(definition["base_directory"])
        self.directory = Path(
            output_directory or definition["output_directory"]
        ).resolve()
        if set(inputs) - set(definition["input_types"]):
            raise ValueError("Unknown workflow input binding")
        bound = dict(inputs)
        for name, value in bound.items():
            kind = definition["input_types"][name]
            if kind == "structure" and not isinstance(value, dict):
                bound[name] = Structure.coerce(value)
            elif kind == "structures" and isinstance(value, list):
                bound[name] = [Structure.coerce(item) for item in value]
        self.inputs = {**deepcopy(definition["inputs"]), **bound}
        self._source_digest = None

    def _check_receipt_path(self, output, manifest):
        from canvas.io.config_paths import check_output_path

        def file_paths(value, base):
            if isinstance(value, dict):
                base = Path(value.get("base_directory", base))
                for item in value.values():
                    yield from file_paths(item, base)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    yield from file_paths(item, base)
            elif isinstance(value, str) and not value.startswith("@"):
                candidate = base / Path(value).expanduser()
                if candidate.is_file():
                    yield candidate

        protected = [manifest]
        protected.extend(self.directory / name for name in (
            "workflow_state.json", "summary.json", "outputs.json",
        ))
        jobs = self.directory / "jobs"
        if jobs in output.resolve().parents:
            raise ValueError("Workflow result JSON cannot be placed inside the jobs directory.")
        protected.extend(file_paths(self.inputs, self.base))
        protected.extend(file_paths(self.definition, self.base))
        if jobs.is_dir():
            protected.extend(path for path in jobs.rglob("*") if path.is_file())
        check_output_path(output, protected)

    def check(self):
        """Validate concrete top-level inputs and display the dependency plan."""
        for key, value in self.inputs.items():
            if isinstance(value, dict) and set(value) == {"type"}:
                raise ValueError(f"Unbound workflow input: {key}")
            concrete = self._resolve(value, {})
            if value_type(concrete) != self.definition["input_types"][key]:
                raise TypeError(f"Incompatible workflow input: {key}")
        return [
            {
                "id": node["id"],
                "node_type": node["node_type"],
                "depends_on": list(node["depends_on"]),
                "cpu_cores": node["resources"]["cpu_cores"],
            }
            for node in self.definition["nodes"]
        ]

    def _resolve(self, value, records):
        ref = reference(value)
        if ref:
            source, port = ref
            if source == "inputs":
                return self._resolve(self.inputs[port], records)
            record = records[source]
            outputs = load_artifact(record["artifact_file"], record["artifact_sha256"])
            if port not in outputs:
                raise ValueError(
                    f"Node {source} did not produce required output {port}"
                )
            return outputs[port]
        if isinstance(value, dict) and "file" in value:
            structure = Structure.from_file(value["file"], backend=None)
            if "pbc_dimension" in value:
                structure.pbc_dimension = value["pbc_dimension"]
            return clone_structure(structure)
        if isinstance(value, dict) and "artifact_file" in value:
            outputs = load_artifact(value["artifact_file"], value["sha256"])
            return outputs[value["output"]]
        if isinstance(value, Structure):
            return clone_structure(value)
        if isinstance(value, dict) and set(value) == {"type"}:
            raise ValueError("Unbound workflow input")
        return deepcopy(value)

    def _fingerprint(self, node, inputs, records):
        file_hashes = {}

        def collect(value, base):
            if isinstance(value, dict):
                if "base_directory" in value:
                    base = Path(value["base_directory"])
                for item in value.values():
                    collect(item, base)
            elif isinstance(value, list):
                for item in value:
                    collect(item, base)
            elif isinstance(value, str) and not value.startswith("@"):
                path = Path(value).expanduser()
                if not path.is_absolute():
                    path = base / path
                if path.is_file():
                    file_hashes[str(path.resolve())] = digest_file(path)

        collect(node, self.base)
        if node["node_type"] == "calculation":
            from canvas.workflow.adapters import prepare_parameters
            from canvas.io.plot_config import load_plot_config

            parameters = prepare_parameters(node, self.base)
            collect(parameters, self.base)
            for path in load_plot_config(parameters, launch_dir=self.base).files:
                file_hashes[str(path)] = digest_file(path)
        return digest(
            {
                "node": node,
                "inputs": inputs,
                "source": self._source_digest,
                "files": file_hashes,
                "upstream": {
                    key: records[key]["fingerprint"] for key in node["depends_on"]
                },
            }
        )

    @staticmethod
    def _devices(node):
        if node["node_type"] in ("workflow", "map"):
            result = set()
            for child in node["workflow"]["nodes"]:
                result.update(WorkflowEngine._devices(child))
            return result
        device = node.get("potential", {}).get("compute_device", "cpu")
        return {device} if device != "cpu" else set()

    def run(self, *, resume=False):
        """Schedule ready nodes, block failed dependents and verify cached outputs."""
        self.check()
        self.directory.mkdir(parents=True, exist_ok=True)
        self._source_digest = source_digest()
        with run_lock(self.directory):
            return self._run_locked(resume)

    def _run_locked(self, resume):
        state_path = self.directory / "workflow_state.json"
        previous = read_json(state_path) if resume and state_path.is_file() else {}
        if previous and previous.get("workflow_state_version") != "1.0":
            raise ValueError("Unsupported workflow checkpoint version")
        state = {
            "workflow_state_version": "1.0",
            "nodes": {
                node["id"]: {"status": "pending"} for node in self.definition["nodes"]
            },
            "success": False,
        }
        records = state["nodes"]
        nodes = self.definition["nodes"]
        pending = {node["id"]: node for node in nodes}
        active = {}
        context = multiprocessing.get_context("spawn")
        stopped = False
        try:
            while pending or active:
                for name, (process, node) in list(active.items()):
                    if process.is_alive():
                        continue
                    process.join()
                    record = records[name]
                    directory = Path(record["work_directory"])
                    artifact = directory / "outputs.json"
                    if process.exitcode == 0 and artifact.is_file():
                        if node["node_type"] == "map":
                            statistics = load_artifact(artifact).get("statistics", {})
                            record["map_statistics"] = statistics
                            record["partial_failures"] = (
                                statistics.get("total", 0)
                                - statistics.get("succeeded", 0)
                                - statistics.get("skipped", 0)
                            )
                        record.update(
                            status="succeeded",
                            artifact_file=str(artifact),
                            artifact_sha256=digest_file(artifact),
                            finished_at=time.time(),
                        )
                    else:
                        error_path = directory / "error.json"
                        error = (
                            read_json(error_path).get("error")
                            if error_path.is_file()
                            else f"Worker exited with code {process.exitcode}"
                        )
                        record.update(
                            status="failed", error=error, finished_at=time.time()
                        )
                        candidate_report = directory / "candidate_report.json"
                        if node["node_type"] == "map" and candidate_report.is_file():
                            report = read_json(candidate_report)
                            record["map_statistics"] = {
                                **report["statistics"],
                                "total": len(report["rows"]),
                            }
                        stopped |= self.definition["failure_policy"] == "stop"
                    del active[name]
                    save_state(state_path, state)
                used_cores = sum(
                    node["resources"]["cpu_cores"] for _, node in active.values()
                )
                devices = (
                    set().union(*(self._devices(node) for _, node in active.values()))
                    if active
                    else set()
                )
                for name, node in list(pending.items()):
                    dependencies = node["depends_on"]
                    if any(
                        records.get(key, {}).get("status")
                        in ("failed", "blocked", "interrupted")
                        for key in dependencies
                    ):
                        records[name] = {
                            "status": "blocked",
                            "error": "A required dependency failed",
                        }
                        del pending[name]
                        continue
                    if any(
                        records.get(key, {}).get("status") == "skipped"
                        for key in dependencies
                    ):
                        records[name] = {
                            "status": "skipped",
                            "skip_reason": "skipped_dependency",
                        }
                        del pending[name]
                        continue
                    if stopped:
                        records[name] = {
                            "status": "skipped",
                            "error": "Workflow stop policy",
                        }
                        del pending[name]
                        continue
                    if not all(
                        records.get(key, {}).get("status") == "succeeded"
                        for key in dependencies
                    ):
                        continue
                    records[name]["status"] = "ready"
                    cores = node["resources"]["cpu_cores"]
                    required_devices = self._devices(node)
                    if (
                        len(active) >= self.definition["max_workers"]
                        or used_cores + cores > self.definition["cpu_budget"]
                        or required_devices & devices
                    ):
                        continue
                    try:
                        inputs = {
                            key: self._resolve(value, records)
                            for key, value in node["inputs"].items()
                        }
                        for key, value in inputs.items():
                            if value_type(value) != node["input_types"][key]:
                                raise TypeError(
                                    f"{name}.{key}: wrong runtime input type"
                                )
                            _velocity_state(value, node["velocity_policy"])
                        from canvas.workflow.predicates import evaluate_condition

                        evidence = None
                        if "when" in node:
                            accepted, actual = evaluate_condition(
                                node["when"],
                                self._resolve(node["when"]["ref"], records),
                            )
                            evidence = {
                                "accepted": accepted,
                                "actual": actual,
                                "predicate": node["when"],
                            }
                            if not accepted:
                                records[name] = {
                                    "status": "skipped",
                                    "skip_reason": "condition_false",
                                    "condition": evidence,
                                }
                                del pending[name]
                                continue
                        fingerprint = self._fingerprint(
                            node, {**inputs, "__condition__": evidence}, records
                        )
                        cached = previous.get("nodes", {}).get(name, {})
                        if (
                            cached.get("fingerprint") == fingerprint
                            and cached.get("status") == "succeeded"
                            and not cached.get("partial_failures", 0)
                        ):
                            try:
                                load_artifact(
                                    cached["artifact_file"], cached["artifact_sha256"]
                                )
                            except (OSError, ValueError, KeyError):
                                pass
                            else:
                                records[name] = {**cached, "reused": True}
                                del pending[name]
                                continue
                        continue_attempt = bool(
                            resume
                            and Path(
                                cached.get("work_directory", "__absent__")
                            ).is_dir()
                            and (
                                node["node_type"] == "map"
                                or (
                                    cached.get("fingerprint") == fingerprint
                                    and cached.get("status")
                                    in ("failed", "interrupted", "running")
                                )
                            )
                        )

                        directory = (
                            Path(cached["work_directory"])
                            if continue_attempt
                            else self.directory / "jobs" / name / uuid.uuid4().hex[:12]
                        )
                        directory.mkdir(parents=True, exist_ok=True)
                        # Attempt-local evidence must not survive a failed retry.
                        # Keep nested states and native checkpoints for recovery.
                        for filename in (
                            "outputs.json",
                            "error.json",
                            "failed_candidate.json",
                            "candidate_records.json",
                            "candidate_report.json",
                            "candidate_report.csv",
                        ):
                            (directory / filename).unlink(missing_ok=True)
                        records[name] = {
                            "status": "running",
                            "fingerprint": fingerprint,
                            "work_directory": str(directory),
                            "started_at": time.time(),
                            "reused": False,
                            "condition": evidence,
                        }
                        atomic_write(directory / "resolved_node.json", encode(node))
                        save_artifact(directory / "inputs.json", inputs)
                        save_state(state_path, state)
                        process = context.Process(
                            target=_worker,
                            args=(
                                node,
                                encode(inputs),
                                str(self.base),
                                str(directory),
                                continue_attempt,
                            ),
                        )
                        process.start()
                        active[name] = process, node
                        used_cores += cores
                        devices.update(required_devices)
                    except Exception as exc:
                        records[name] = {"status": "failed", "error": str(exc)}
                        stopped |= self.definition["failure_policy"] == "stop"
                    del pending[name]
                save_state(state_path, state)
                if active:
                    next(iter(active.values()))[0].join(timeout=0.05)
                elif pending and not any(
                    all(key in records for key in n["depends_on"])
                    for n in pending.values()
                ):
                    raise RuntimeError("Workflow scheduler cannot make progress")
            success = all(
                record["status"] == "succeeded"
                or (
                    record["status"] == "skipped"
                    and record.get("skip_reason")
                    in ("condition_false", "skipped_dependency")
                )
                for record in records.values()
            )
            outputs = {}
            if success:
                outputs = {
                    key: self._resolve(value, records)
                    for key, value in self.definition["outputs"].items()
                }
                state["artifact_sha256"] = save_artifact(
                    self.directory / "outputs.json", outputs
                )
                state["artifact_file"] = str(self.directory / "outputs.json")
            state["success"] = success
            from canvas.workflow.reporting import write_summary

            state["summary_files"] = write_summary(self.directory, state)
            save_state(state_path, state)
            return WorkflowResult(success, outputs, records, state_path)
        except BaseException as exc:
            state["error"] = str(exc)
            for name, (process, _) in active.items():
                if process.is_alive():
                    if (
                        hasattr(os, "getpgid")
                        and os.getpgid(process.pid) == process.pid
                    ):
                        os.killpg(process.pid, signal.SIGTERM)
                    else:
                        process.terminate()
                process.join(timeout=5)
                records[name]["status"] = "interrupted"
            from canvas.workflow.reporting import write_summary

            state["summary_files"] = write_summary(self.directory, state)
            save_state(state_path, state)
            raise
