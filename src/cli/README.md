# CANVAS command line and Python requests

Start in a clean directory containing a periodic Ar structure named POSCAR.
Use a cell wider than twice the cutoff. This short example exercises the
interface. Choose and validate a potential for the actual material separately.

```sh
canvas --list-tasks
canvas --task single_point --help
canvas --task single_point --input-structure POSCAR --potential-type lj \
  --lj-cutoff 5.5 --validate-only
canvas --task single_point --input-structure POSCAR --potential-type lj \
  --lj-cutoff 5.5 --result-file result.json
```

## Five ways to submit one task

1. For INI, save the following as `task.in` and run `canvas --run task.in`.

   ```ini
   [system]
   task_type = single_point
   input_structure = POSCAR
   [potential]
   potential_type = lj
   lj_cutoff = 5.5
   ```

2. For direct CLI use the command above. Place `--task NAME` first. Use
   `--section.parameter` when names collide, for example
   `--system.output-prefix case01`. Hyphens and underscores are interchangeable
   in flag names. Use true or false for switches and shell-quoted JSON for
   lists and objects, for example `--supercell-matrix '[2,2,2]'` for phonons.
   Use `--task single_point,md` for an ordered calculation sequence with
   task-specific flags such as `--md.total-steps 20`. Training runs separately.
   For phonon and anharmonic tasks, both `--asr-mode` and `--asr-type` are
   accepted. In a sequence qualify the task, e.g. `--phonon.asr-mode none`
   and `--anharmonic.asr-mode iterative`. Use one spelling per parameter.
   `--anharmonic.s3-symmetrize false` disables IFC3 permutation averaging.
   See [the five transport examples](../../examples/anharmonic_transport/README.md).

3. For JSON, save the following as `task.json` and run
   `canvas --run task.json`.

   ```json
   {
     "schema_version": "1.0",
     "system": {"task_type": "single_point", "input_structure": "POSCAR"},
     "potential": {"potential_type": "lj", "lj_cutoff": 5.5}
   }
   ```

4. For MCP, start `canvas --mcp --root . --allow-execute --allow-operation single_point`
   through a stdio client. Pass the JSON object above as the `request` argument
   of `validate_request`, then `execute_request` with `workdir` set to `.`.
   The server enforces workspace, executable and operation permissions.
   Allow `calculation.sequence` explicitly for multi-task requests.
5. For Python, pass native values grouped by section.

   ```python
   from canvas.cli import run_task

   result = run_task(
       "single_point",
       system={"input_structure": "POSCAR"},
       potential={"potential_type": "lj", "lj_cutoff": 5.5},
   )
   print(result["data"]["tasks"][0]["scalars"]["energy"])
   ```

File requests resolve inputs relative to the request directory. Direct CLI
uses the working directory. Python accepts `base_dir`, `validate_only`,
`resume`, `result_data` and `result_file`. Validation and resume are mutually
exclusive. Use separate output directories for independent runs. Summary
receipts can reference NPZ data. Small calculation arrays can be requested
with `--result-data full` or `result_data="full"`.

## Offline analyses, workflow and active learning

Generate a starting deck with `canvas --template md.msd --format ini`.
An equivalent direct request is
`canvas --task md.msd --trajectories '["run.extxyz"]' --selection Na`.
Supply the correct frame spacing in fs for the trajectory.

```ini
[request]
name = md.msd
trajectories = ["run.extxyz"]
[analysis_params]
selection = "Na"
```

Start these decks with [request]. Use JSON for nested objects and arrays.
Use `canvas --template NAME` for the matching JSON form. The operation
selects the request version and discriminator automatically for direct CLI,
Python and [request] decks. Workflow transforms belong inside the nodes list.
Pass their input references and parameters through the enclosing workflow.

## Implementation and checks

![Request handling — Entry point, Task request, Input checks, Task status](figures/cli.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    accDescr: The five task interfaces resolve requests before validation or execution.
    A["Native INI deck"] --> B["Read calculation settings and paths"]
    C["Request INI or JSON"] --> D["Identify the operation"]
    E["Direct CLI flags or Python run_task"] --> D
    F["MCP tool request"] --> G["Check workspace and operation permissions"]
    G --> D
    B --> H["Check the task inputs"]
    D --> H
    H --> I{"Validation successful?"}
    I -->|No| X["Return the diagnostic"]
    I -->|Yes| J{"Validation only?"}
    J -->|Yes| K["Return validation status"]
    J -->|No| L["Run the selected operation and report its status"]
```

</details>

Calculation flags use the task schema through `task_specs` and the shared
system, potential, execution and plotting specifications. Other operations
use their registered descriptions and templates. Only explicit parameters
are forwarded. Schema resolvers and scientific engines own the defaults,
units, equations and convergence criteria. This adapter adds no physical
formula. The execution path is request parsing → operation identification →
preflight → engine → result receipt. Native calculation INI files keep their
existing reader. Check the installed package with the unittest modules
`test_schema_routes` and `test_cli_contract` in src/tests.

### Virtual environments on macOS

Start MCP with the installed environment's `canvas` command. Its worker
retains the interpreter launcher path so Python finds the same virtual
environment. The sandbox checks the resolved executable and keeps the
workspace and operation restrictions in effect. Check the selected package
with `python -I -c 'import canvas; print(canvas.__file__)'` before a run.
