"""Local stdio MCP endpoint for the canonical CANVAS request interface."""

import json
import os
from pathlib import Path
import sys
from uuid import uuid4

from canvas.cli.discovery import describe_operation, operations, request_schema
from canvas.cli.requests import identify
from canvas.settings import __version__
from canvas.workflow.artifacts import atomic_write, digest, digest_file
from canvas.workflow.schema import read_json

from .sandbox import run_worker, supported


_REQUEST = {
    "request": {"type": "object"},
    "workdir": {"type": "string"},
}
_EXECUTE = {**_REQUEST, "request_id": {"type": "string", "minLength": 1}}
_OPERATION = {"type": "string"}
_TOOL_SPECS = {
    "list_operations": ("List canonical operations and available execution modes.",
                        {"family": {"type": "string"}}, ()),
    "describe_operation": ("Describe parameters and optionally the JSON Schema.",
                           {"operation": _OPERATION, "include_schema": {"type": "boolean"}},
                           ("operation",)),
    "generate_call_template": (
        "Build a native JSON request or a complete MCP call.",
        {"operation": _OPERATION, "format": {"enum": ["json", "mcp"]}},
        ("operation",),
    ),
    "validate_request": ("Preflight a request without running its engine.",
                         _REQUEST, ("request",)),
    "execute_request": ("Execute one validated scientific request.",
                        _EXECUTE, ("request",)),
    "workflow_status": ("Inspect node status.", {"run": {"type": "string"}}, ("run",)),
    "workflow_summary": ("Read the workflow summary.", {"run": {"type": "string"}}, ("run",)),
    "resume_workflow": ("Resume a workflow using its original request.",
                        _EXECUTE, ("request",)),
    "read_result": ("Read a result receipt by its run ID.",
                    {"run_id": {"type": "string"}, "result_data": {"enum": ["summary"]}},
                    ("run_id",)),
}


def _example(arguments, name):
    return {"name": name, "arguments": arguments}


def _call_examples():
    document = {
        "schema_version": "1.0",
        "system": {"task_type": "single_point", "input_structure": "POSCAR"},
        "potential": {"potential_type": "lj"},
        "single_point": {},
    }
    return {
        "list_operations": {"family": "calculation"},
        "describe_operation": {"operation": "single_point", "include_schema": True},
        "generate_call_template": {"operation": "single_point", "format": "mcp"},
        "validate_request": {"request": document},
        "execute_request": {"request": document},
        "workflow_status": {"run": "workflow_output"},
        "workflow_summary": {"run": "workflow_output"},
        "resume_workflow": {"request": describe_operation("workflow")["template"]},
        "read_result": {"run_id": "RUN_ID"},
    }


def _tools():
    examples = _call_examples()
    return [
        {
            "name": name, "description": description,
            "inputSchema": {
                "type": "object", "properties": properties,
                "required": list(required), "additionalProperties": False,
                "examples": [examples[name]],
            },
            "_meta": {"canvas/callExample": _example(examples[name], name)},
            "annotations": {"readOnlyHint": name not in {"execute_request", "resume_workflow"}},
        }
        for name, (description, properties, required) in _TOOL_SPECS.items()
    ]


def _check_arguments(name, arguments):
    _, properties, required = _TOOL_SPECS[name]
    if not isinstance(arguments, dict) or set(required) - arguments.keys() or (
        arguments.keys() - properties.keys()
    ):
        raise ValueError(f"Unexpected or missing arguments for {name}.")
    types = {"string": str, "object": dict, "boolean": bool}
    for key, value in arguments.items():
        spec = properties[key]
        if ("enum" in spec and value not in spec["enum"]) or (
            "type" in spec and type(value) is not types[spec["type"]]
        ) or (isinstance(value, str) and not value.strip()):
            raise ValueError(f"Invalid argument {key!r} for {name}.")


class _Server:
    def __init__(self, root, *, allow_execute, allowed, vasp_executable):
        if root is None:
            raise ValueError("--mcp requires --root DIR.")
        self.root = Path(root).expanduser().resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("--root must be a directory.")
        self.catalog = operations()
        self.allow_execute = allow_execute
        if allowed and not allow_execute:
            raise ValueError("--allow-operation requires --allow-execute.")
        if allowed and set(allowed) - (self.catalog.keys() | {"calculation.sequence"}):
            raise ValueError("Unknown --allow-operation value.")
        self.allowed = set(allowed or ())
        self.vasp = self.path(vasp_executable) if vasp_executable is not None else None
        if self.vasp is not None and (
            not self.vasp.is_file() or not os.access(self.vasp, os.X_OK)
            or "active_learning.label-vasp" not in self.allowed
        ):
            raise ValueError("VASP requires an approved executable and operation.")
        self.vasp_sha256 = digest_file(self.vasp) if self.vasp is not None else None
        self.results = self.root / ".canvas-mcp"

    def path(self, value, base=None):
        target = ((base or self.root) / Path(value).expanduser()).resolve()
        if target != self.root and self.root not in target.parents:
            raise ValueError("Path is outside the authorized workspace.")
        return target

    def enabled(self, operation):
        if not supported() or not self.allow_execute:
            return False
        if operation == "active_learning.label-vasp":
            return self.vasp is not None
        restricted = (
            operation.startswith("active_learning.") or operation in {
                "train", "workflow", "calculation.sequence",
            }
        )
        return operation in self.allowed if self.allowed or restricted else True

    def _result_location(self, run_id):
        if len(run_id) != 32 or any(char not in "0123456789abcdef" for char in run_id):
            raise ValueError("Invalid run ID.")
        location = self.results / run_id / "result.json"
        if self.path(location) != location:
            raise ValueError("Result location may not be a symlink.")
        return location

    def _run(self, request, workdir=".", request_id=None, *, check=False, resume=False):
        family, operation = identify(request)
        if resume and family != "workflow":
            raise ValueError("resume_workflow requires a workflow JSON request.")
        if not check and not self.enabled(operation):
            raise ValueError(f"Execution is disabled for {operation}.")
        base = self.path(workdir)
        if not base.is_dir() or self.results == base or self.results in base.parents:
            raise ValueError("workdir must be an existing workspace directory.")
        executable = None
        if operation == "active_learning.label-vasp":
            executable = self.path(request["parameters"]["settings"]["executable"], base)
            if not check and (
                executable != self.vasp or digest_file(executable) != self.vasp_sha256
            ):
                raise ValueError("The VASP executable does not match the startup approval.")
        self._check_paths(request, base)
        arguments = {
            "document": request, "base": str(base), "check": check, "resume": resume,
            "allow_nested_train": "train" in self.allowed,
        }
        if check:
            return run_worker(arguments, self.root, base)

        identity = digest({"request": request, "workdir": str(base), "resume": resume})
        run_id = digest(request_id)[:32] if request_id is not None else uuid4().hex
        receipt = self._result_location(run_id)
        record_path = receipt.with_name("request.json")
        if receipt.exists():
            if read_json(record_path)["identity"] != identity:
                raise ValueError("request_id already belongs to a different request.")
            return {**read_json(receipt), "run_id": run_id}
        if record_path.exists():
            raise ValueError("An interrupted execution owns this request ID; inspect its artifacts.")
        preflight = run_worker({**arguments, "check": True}, self.root, base)
        if preflight["status"] != "validated":
            return preflight
        if self.path(self.results) != self.results:
            raise ValueError("MCP state directory may not be a symlink.")
        receipt.parent.mkdir(parents=True, exist_ok=False)
        with record_path.open("x", encoding="utf-8") as stream:
            json.dump({"identity": identity}, stream)
        result = run_worker({**arguments, "receipt": str(receipt)}, self.root,
                            base, write=True, executable=executable)
        if not receipt.exists():
            atomic_write(receipt, result)
        return {**result, "run_id": run_id}

    def _check_paths(self, value, base):
        # Explicit path values receive a useful diagnostic. The worker sandbox
        # also checks paths read from external artifact manifests.
        if isinstance(value, dict):
            for key, item in value.items():
                self._check_paths(key, base)
                self._check_paths(item, base)
        elif isinstance(value, list):
            for item in value:
                self._check_paths(item, base)
        elif isinstance(value, str) and not value.startswith("@") and (
            value.startswith(("/", ".", "~")) or "/" in value
            or ((base or self.root) / value).is_symlink()
        ):
            if "\n" in value or "\r" in value:
                return
            leading = value.split("/", 1)[0]
            if leading.endswith(":"):
                return
            path = self.path(value, base)
            if path == self.results or self.results in path.parents:
                raise ValueError("Request references the reserved MCP state directory.")

    def call(self, name, args):
        _check_arguments(name, args)
        if name == "list_operations":
            return {"operations": [
                dict(entry, execute_allowed=entry["standalone"] and self.enabled(operation),
                     filesystem_sandbox=supported())
                for operation, entry in self.catalog.items()
                if args.get("family", entry["family"]) == entry["family"]
            ]}
        if name == "describe_operation":
            entry = describe_operation(args["operation"])
            if args.get("include_schema"):
                entry["schema"] = request_schema(args["operation"])
            return entry
        if name == "generate_call_template":
            entry = describe_operation(args["operation"])
            document = entry["template"]
            result = {"operation": entry["operation"], "request": document,
                      "standalone": entry["standalone"]}
            if args.get("format") == "mcp" and entry["standalone"]:
                result["call"] = _example({"request": document}, "execute_request")
            return result
        if name == "read_result":
            return {**read_json(self._result_location(args["run_id"])),
                    "run_id": args["run_id"]}
        if name in {"workflow_status", "workflow_summary"}:
            document = {"workflow_inspection_version": 1,
                        "operation": name.split("_", 1)[1], "run": args["run"]}
            result = self._run(document, check=True)
            if result["status"] == "validated":
                result["status"] = "succeeded"
            return result
        return self._run(**{"request": args["request"],
                            "workdir": args.get("workdir", "."),
                            "request_id": args.get("request_id")},
                         check=name == "validate_request", resume=name == "resume_workflow")


def _error(code, message):
    return {"error": {"code": code, "message": message}}


def _tool_call(server, params):
    if not isinstance(params, dict) or not isinstance(params.get("name"), str):
        return _error(-32602, "Invalid tool call parameters.")
    name = params["name"]
    if name not in _TOOL_SPECS:
        return _error(-32602, f"Unknown tool {name!r}.")
    try:
        result = server.call(name, params.get("arguments", {}))
        failed = result.get("status") == "failed"
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        result = {"status": "failed", "error": str(error)}
        failed = True
    return {"result": {
        "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
        "structuredContent": result,
        "isError": failed,
    }}


def _dispatch(server, request, initialized):
    method = request["method"]
    params = request.get("params", {})
    if method == "initialize":
        if not isinstance(params, dict) or not isinstance(params.get("protocolVersion"), str):
            return _error(-32602, "protocolVersion is required.")
        versions = {"2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"}
        version = params["protocolVersion"]
        return {"result": {
            "protocolVersion": version if version in versions else "2025-11-25",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "CANVAS", "version": __version__},
        }}
    if method == "ping":
        return {"result": {}}
    if not initialized:
        return _error(-32002, "MCP initialization is required.")
    if method == "tools/list":
        return {"result": {"tools": _tools()}}
    if method == "tools/call":
        return _tool_call(server, params)
    return _error(-32601, "Unknown method.")


def serve(root, *, allow_execute=False, allowed=None, vasp_executable=None):
    """Serve line-delimited JSON-RPC and keep protocol stdout clean."""
    from canvas.workflow.schema import strict_json_loads

    server = _Server(root, allow_execute=allow_execute, allowed=allowed,
                     vasp_executable=vasp_executable)
    initialized = False
    negotiated = False
    for line in sys.stdin:
        response_id = None
        try:
            request = strict_json_loads(line)
        except ValueError:
            response = _error(-32700, "Malformed JSON.")
        else:
            if not isinstance(request, dict) or request.get("jsonrpc") != "2.0" or (
                not isinstance(request.get("method"), str)
                or ("id" in request and type(request["id"]) not in {str, int})
            ):
                response = _error(-32600, "Invalid JSON-RPC request.")
            elif "id" not in request:
                if request["method"] == "notifications/initialized" and negotiated:
                    initialized = True
                continue
            else:
                response_id = request["id"]
                response = _dispatch(server, request, initialized)
                if request["method"] == "initialize" and "result" in response:
                    negotiated = True
        print(json.dumps({"jsonrpc": "2.0", "id": response_id, **response},
                         ensure_ascii=False, allow_nan=False), flush=True)
    return 0
