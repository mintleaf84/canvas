# CANVAS MCP

Use an installed MCP client with stdio transport and the CANVAS executable
from the intended Python environment. Start in an existing calculation
workspace with `canvas --mcp --root .`. Execution is disabled by default.
For authorized Ar single-point calculations, start with
`canvas --mcp --root . --allow-execute --allow-operation single_point`.
The current filesystem sandbox requires macOS sandbox-exec. Check the
server's reported capability; use local CLI/JSON when unavailable.

1. Initialize the session, send the initialized notification and call
   `tools/list`. Use the returned tool schemas.
2. Call `list_operations` and inspect `standalone`, `execute_allowed` and
   `filesystem_sandbox`. A workflow transform is an embedded node.
3. Call `describe_operation` with `operation` and `include_schema: true`.
   Generate a template with `generate_call_template` and `format: "mcp"`.
   Fill the request using the registered JSON fields and user settings.
4. Call `validate_request` with the request and relative `workdir`. The directory
   must exist inside the approved root; input and output paths remain within
   the workspace. Avoid the reserved `.canvas-mcp` state directory.
5. After successful preflight and authorization, call `execute_request`.
   Save its `run_id` and a stable request ID. Reuse the ID only for the exact
   same request and working directory; inspect interrupted executions before
   retrying. Read the persisted receipt with `read_result`.
6. Inspect JSON-RPC errors, tool `isError`, structured status, result values,
   units and artifact paths. Workflows expose `workflow_status`,
   `workflow_summary` and `resume_workflow`.

Example arguments for `execute_request`, with a 15 Å cubic Ar pair separated
by 3.75 Å saved as `initial.POSCAR` in the workspace:

```json
{
  "request": {
    "schema_version": "1.0",
    "system": {"task_type": "single_point", "input_structure": "initial.POSCAR"},
    "potential": {
      "potential_type": "lj", "lj_epsilon": 0.01032,
      "lj_sigma": 3.405, "lj_cutoff": 5.5
    },
    "execution": {"cpu_threads": 1},
    "single_point": {}
  },
  "workdir": ".",
  "request_id": "argon-single-point"
}
```

For preflight omit request_id. Expected energy is approximately
−0.00797598931031 eV. Use the returned summary and array artifacts, not
invented values. Training, compound requests and external VASP labeling
have additional execution permissions and input requirements. Check
availability and user authorization for each scientific operation.
