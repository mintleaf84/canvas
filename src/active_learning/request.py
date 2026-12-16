"""Single-document active-learning requests and execution adapters."""

import math
from pathlib import Path

from canvas.io.config_paths import check_output_path
from canvas.workflow.schema import read_json

from .schema import SELECTION_PARAMETERS, resolve_active_learning_params


_DESCRIPTIONS = {
    "select": "Evaluate an existing trajectory pool.",
    "explore": "Run monitored fixed-cell MD.",
    "label-vasp": "Label selected candidates with static VASP.",
    "import-labels": "Import and verify a labeled reference dataset.",
    "measure-feedback": "Measure the original committee's force errors.",
    "refresh-feedback": "Reevaluate historical errors with an accepted committee.",
    "calibrate-disagreement": "Calibrate disagreement on independent labels.",
    "train": "Train and validate a new committee.",
    "campaign": "Run or resume a bounded offline campaign.",
}

_SELECTION = {
    spec.name: spec.default for spec in SELECTION_PARAMETERS
    if spec.name != "model_paths"
}
_SELECTION.update(trajectories=["pool.extxyz"],
                  accepted_committee="committee/accepted_models.json",
                  lower_threshold=0.05, upper_threshold=0.25, budget=20)
_THRESHOLD = 0.3
_TRAIN = {
    "seeds": [11, 23], "training": {"reference_energies": {}},
    "limits": {"energy_rmse": 0.02, "force_rmse": 0.2},
}
_DEFAULTS = {
    "select": _SELECTION,
    "explore": {
        "initial": "initial.extxyz",
        "selection": {k: v for k, v in _SELECTION.items() if k != "trajectories"},
        "md": {"ensemble_type": "nve", "timestep_fs": 0.5}, "steps": 20,
    },
    "label-vasp": {
        "selection": "selection", "output": "vasp_labels", "resume": False,
        "settings": {"executable": "vasp_std", "incar": "INCAR", "kpoints": "KPOINTS",
                     "potcar": "POTCAR", "timeout_seconds": 120},
    },
    "import-labels": {
        "selection": "selection", "labels": "labels.extxyz",
        "provenance": "provenance.json", "train": "train.extxyz",
        "validation": "validation.extxyz", "test": "test.extxyz", "output": "dataset",
    },
    "measure-feedback": {
        "selection": "selection", "dataset": "dataset", "output": "feedback.json",
        "force_error_threshold": _THRESHOLD,
    },
    "refresh-feedback": {
        "reports": ["feedback.json"], "dataset": "dataset",
        "committee": "committee/accepted_models.json", "output": "refreshed_feedback",
        "lower_threshold": 0.05, "force_error_threshold": _THRESHOLD,
        "device": "cpu", "dtype": "float64",
    },
    "calibrate-disagreement": {
        "committee": "committee/accepted_models.json", "reference": "reference.extxyz",
        "output": "calibration.json", "bin_edges": [0.05, 0.25, 1.0],
        "force_error_threshold": _THRESHOLD, "min_count": 20, "device": "cpu",
        "dtype": "float64", "max_low_disagreement_risk": None,
    },
    "train": {"dataset": "dataset", "output": "committee", "settings": _TRAIN},
    "campaign": {
        "output": "campaign",
        "settings": {
            "initial_committee": "committee/accepted_models.json",
            "selection": {"trajectories": ["pool.extxyz"], "budget": 20,
                          "lower_threshold": 0.05, "upper_threshold": 0.25},
            "training": {**_TRAIN, "max_regression_fraction": 0.2},
            "max_rounds": 2, "label_budget": 40, "force_error_threshold": _THRESHOLD,
        },
    },
}
_OPTIONAL = {"resume", "device", "dtype", "max_low_disagreement_risk"}
_PATHS = {
    "initial", "selection", "output", "dataset", "labels", "provenance", "train",
    "validation", "test", "reports", "committee", "reference",
}
_DIRECTORY_OUTPUTS = {
    "label-vasp", "import-labels", "refresh-feedback", "train", "campaign",
}


def commands():
    """Return canonical command descriptions."""
    return _DESCRIPTIONS.copy()


def template(command):
    """Return one JSON document including all operation settings."""
    from copy import deepcopy

    return {"active_learning_version": 2, "command": command,
            "parameters": deepcopy(_DEFAULTS[command])}


def describe(command):
    """Return parameter metadata for help and JSON Schema generation."""
    if command == "select":
        from canvas.cli.discovery import parameter

        return {
            spec.name: {
                **parameter(spec, spec.default),
                "required": spec.name in {"trajectories", "lower_threshold",
                                          "upper_threshold", "budget"},
            }
            for spec in SELECTION_PARAMETERS
        }
    fields = {
        name: {
            "type": type(default).__name__ if default is not None else "float",
            "default": default if name in _OPTIONAL else None,
            "required": name not in _OPTIONAL,
            "choices": ["float32", "float64"] if name == "dtype" else None,
            "path": name in _PATHS and not (command == "explore" and name == "selection"),
            "description": "Force RMSE in eV/Å." if name == "force_error_threshold" else None,
        }
        for name, default in _DEFAULTS[command].items()
    }
    if "settings" in fields:
        schema = _settings_schema(command)
        fields["settings"]["schema"] = schema
        fields["settings"]["description"] = (
            "Inline settings. Required keys: " + ", ".join(schema["required"]) + "."
        )
    if command == "explore":
        fields["md"]["description"] = "MD settings; ensemble_type is nve or nvt_langevin."
        fields["selection"]["description"] = (
            "Selection settings. The exploration produces its own trajectory."
        )
        fields["steps"]["description"] = "Positive number of MD integration steps."
    return fields


def _settings_schema(command):
    common_training = {
        "seeds": {"type": "array", "minItems": 2, "uniqueItems": True,
                  "items": {"type": "integer", "minimum": 0}},
        "training": {"type": "object"},
        "limits": {"type": "object", "required": ["energy_rmse", "force_rmse"],
                   "properties": {label: {"type": "number", "minimum": 0}
                                  for label in ("energy_rmse", "force_rmse")},
                   "additionalProperties": False},
        "dataset_type": {"type": "string"},
        "baseline_selection": {"type": "string", "x-path": True},
        "parent_committee": {"type": "string", "x-path": True},
        "calibrate_energy": {"type": "boolean"},
        "max_regression_fraction": {"type": "number", "minimum": 0},
    }
    if command == "label-vasp":
        required = ["executable", "incar", "kpoints", "potcar"]
        properties = {key: {"type": "string", "minLength": 1, "x-path": True}
                      for key in required}
        properties["timeout_seconds"] = {"type": "integer", "minimum": 1}
    elif command == "train":
        required = ["seeds", "limits"]
        properties = common_training
    else:
        required = ["initial_committee", "selection", "training", "max_rounds",
                    "label_budget", "force_error_threshold"]
        properties = {
            "initial_committee": {"type": "string", "x-path": True},
            "selection": {"type": "object"},
            "training": {"type": "object"},
            "max_rounds": {"type": "integer", "minimum": 1},
            "label_budget": {"type": "integer", "minimum": 1},
            "force_error_threshold": {"type": "number", "exclusiveMinimum": 0},
            "archive": {"type": "object"},
            "strategy": {"enum": ["active", "random"]},
            "use_feedback": {"type": "boolean"},
            "max_rejections": {"type": "integer", "minimum": 1},
            "convergence": {"type": ["object", "null"]},
        }
    return {"type": "object", "properties": properties, "required": required,
            "additionalProperties": False}


def _normalize(document, base):
    if not isinstance(document, dict) or set(document) != {
        "active_learning_version", "command", "parameters"
    } or type(document["active_learning_version"]) is not int or (
        document["active_learning_version"] != 2
    ):
        raise ValueError("Active learning requires a single version 2 request.")
    command = document["command"]
    supplied = document["parameters"]
    if not isinstance(command, str) or command not in _DEFAULTS:
        raise ValueError(f"Unknown active-learning command: {command!r}")
    if not isinstance(supplied, dict) or "configuration" in supplied:
        raise ValueError("Write active-learning settings directly in parameters.")
    if command == "select":
        return command, resolve_active_learning_params(supplied, base_dir=base)
    fields = describe(command)
    if supplied.keys() - fields.keys():
        raise ValueError(f"Unexpected {command} parameters: {sorted(supplied.keys() - fields.keys())}")
    values = {}
    for key, field in fields.items():
        value = supplied.get(key, field["default"])
        if value is None:
            if field["required"]:
                raise ValueError(f"parameters.{key} is required.")
        else:
            kind = type(_DEFAULTS[command][key])
            valid = (type(value) in (int, float) and math.isfinite(value)
                     if kind is float or kind is type(None) else type(value) is kind)
            if not valid or field["choices"] and value not in field["choices"]:
                raise ValueError(f"Invalid parameters.{key}.")
            if field["path"]:
                if key == "reports":
                    if not value:
                        raise ValueError("reports must contain at least one file.")
                    value = [_path(base, item) for item in value]
                else:
                    value = _path(base, value)
        values[key] = value
    return command, values


def _path(base, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Active learning requires nonempty file paths.")
    return (base / Path(value).expanduser()).resolve()


def _inputs(command, values, base, protected):
    inputs = []
    for key, value in values.items():
        if key == "output" or not isinstance(value, (Path, list)):
            continue
        for path in value if isinstance(value, list) else [value]:
            if not isinstance(path, Path):
                continue
            if key in {"selection", "dataset"}:
                path /= f"{key}.json"
            if not path.is_file():
                raise FileNotFoundError(f"Missing active-learning input: {path}")
            inputs.append(path)
    if command in {"select", "explore"}:
        cfg = values if command == "select" else values["selection"]
        inputs.extend(_path(base, str(path)) for key in ("trajectories", "model_paths")
                      for path in cfg.get(key) or ())
        inputs.extend(_path(base, str(cfg[key])) for key in (
            "accepted_committee", "training_reference", "error_feedback",
        ) if cfg.get(key))
        output = _path(base, str(cfg.get("output_dir", "active_learning_selection")))
    else:
        output = values["output"]
    if command == "label-vasp":
        for key in ("executable", "incar", "kpoints", "potcar"):
            inputs.append(_path(base, values["settings"].get(key)))
    if command == "train":
        for key in ("parent_committee", "baseline_selection"):
            if values["settings"].get(key):
                path = _path(base, values["settings"][key])
                inputs.append(path)
                values["settings"] = {**values["settings"], key: str(path)}
    if command == "campaign":
        config = values["settings"]
        if config.get("initial_committee"):
            inputs.append(_path(base, config["initial_committee"]))
        inputs.extend(_path(base, path)
                      for path in config.get("selection", {}).get("trajectories", ()))
        inputs.extend(_path(base, path) for path in config.get("archive", {}).values())
    if command in _DIRECTORY_OUTPUTS or command in {"select", "explore"}:
        for path in [*inputs, *(Path(p) for p in protected if p is not None)]:
            if path == output or output in path.parents:
                raise ValueError(f"Output directory {output} would contain an input or receipt.")
        if output.exists() and not output.is_dir():
            raise ValueError(f"Expected an output directory: {output}")
    else:
        check_output_path(output, [*inputs, *protected])
    if len(protected) > 1 and protected[1] is not None:
        check_output_path(protected[1], inputs)
    return output


def run(document, base, *, check=False, protected=()):
    """Run the normalized active-learning command, or only check its inputs."""
    command, params = _normalize(document, base)
    output = _inputs(command, params, base, protected)
    for key in ("force_error_threshold", "min_count"):
        if key in params and params[key] <= 0:
            raise ValueError(f"{key} must be positive.")
    if command == "select":
        from .engine import ActiveLearningEngine

        if output.exists():
            raise FileExistsError(output)
        if check:
            return {}, []
        result = ActiveLearningEngine(params, base_dir=base).run()
        path = result.save()
        return {"selected": len(result.selected), "evaluated": len(result.frames)}, [path]
    if command == "explore":
        from .exploration import explore

        path = explore(params["initial"], params["selection"], params["md"],
                       params["steps"], base_dir=base, validate_only=check)
    elif command == "label-vasp":
        from .vasp import label_selected

        path = label_selected(params["selection"], params["settings"], output,
                              resume=params["resume"], base_dir=base, validate_only=check)
    elif command == "train":
        from .training import train_committee

        result = train_committee(params["dataset"], output, params["settings"],
                                 validate_only=check)
        if check:
            return {}, []
        return {"accepted": result["accepted"],
                "request_status": "succeeded" if result["accepted"] else "rejected"}, [
                    output / "validation.json",
                ]
    elif command == "campaign":
        from .campaign import run_campaign

        state = run_campaign(params["settings"], output, base_dir=base, validate_only=check)
        if check:
            return {}, []
        return {"campaign_status": state["status"],
                "pending_labels": state.get("pending_labels")}, [output / "campaign.json"]
    elif check:
        for key in ("selection", "dataset"):
            if key in params:
                read_json(params[key] / f"{key}.json")
        for key in ("committee", "provenance"):
            if key in params:
                read_json(params[key])
        for path in params.get("reports", ()):
            read_json(path)
        return {}, []
    elif command == "import-labels":
        from .labeling import import_labels

        path = import_labels(params["selection"], params["labels"], params["provenance"],
                             params["train"], params["validation"], params["test"], output)
    elif command == "measure-feedback":
        from .feedback import measure_feedback

        path = measure_feedback(params["selection"], params["dataset"], output,
                                force_error_threshold=params["force_error_threshold"])
    elif command == "refresh-feedback":
        from .feedback import refresh_feedback

        path = refresh_feedback(params["reports"], params["dataset"], params["committee"],
                                output, lower_threshold=params["lower_threshold"],
                                force_error_threshold=params["force_error_threshold"],
                                device=params["device"], dtype=params["dtype"])
    else:
        from .calibration import calibrate_disagreement

        path = calibrate_disagreement(
            params["committee"], params["reference"], output, bin_edges=params["bin_edges"],
            min_count=params["min_count"], force_error_threshold=params["force_error_threshold"],
            device=params["device"], dtype=params["dtype"],
            max_low_disagreement_risk=params["max_low_disagreement_risk"],
        )
    return ({}, []) if check else ({}, [path])
