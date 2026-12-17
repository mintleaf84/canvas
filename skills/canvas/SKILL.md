---
name: canvas
description: Use the CANVAS atomistic materials simulation package through MCP, JSON, CLI, Python or INI. Discover scientific operations and parameters, prepare and validate inputs, execute authorized calculations, resume supported jobs, replay plots and interpret result receipts.
---

# CANVAS

Use the installed CANVAS package for atomistic materials simulation and
scientific analysis. Preserve the user's material, potential, structure,
periodic boundaries and physical settings. Use the current shared operation
registry for parameters, defaults, aliases and available tasks.

## Select the interface

Read only the reference applicable to the user's requested route. MCP and
JSON are preferred for agent automation where supported. Use the CLI for
terminal execution, Python for programmatic access to scientific objects
and INI for researcher-edited decks.

| Interface | Read when |
| --- | --- |
| [MCP](references/mcp.md) | Discover tools or run authorized operations through an MCP client |
| [JSON](references/json.md) | Generate a machine-readable request or workflow |
| [CLI](references/cli.md) | Run direct flags, saved requests, or plot replay from a terminal |
| [Python](references/python.md) | Invoke tasks programmatically or consume scientific objects and arrays |
| [INI](references/ini.md) | Create or edit a human-readable calculation deck |

## Shared execution workflow

1. Check the installed version with `canvas --version` and discover operations
   with `canvas --list-tasks --json`. Read `canvas --describe NAME --json` and
   `canvas --schema NAME` to confirm the fields, defaults and types. If using
   MCP without terminal access, use its discovery and description tools.
2. Workflow transform operations belong inside a parent workflow. Select the
   actual standalone operation or workflow for the requested calculation.
3. Prepare a fresh working directory with the required structures,
   trajectories, potential files and other inputs. Use portable paths and
   explicit physical settings. For a local interface smoke test, create the
   validated two-atom argon fixture using
   [scripts/prepare_argon.py](scripts/prepare_argon.py).
4. Use the route-specific preflight before execution. Check model availability,
   requested properties, resources and file paths. For unsupported operations
   or missing dependencies, report the actual limitation. Preserve the
   user's model and physical settings when resolving errors.
5. Inspect execution status, result fields, units and artifact paths, including
   referenced NPZ arrays. Distinguish request success from physical convergence
   or sampling sufficiency. Resume supported jobs using their original
   inputs and compatible checkpoints.

The five interfaces use one scientific execution engine. Discover parameters
at runtime so new tasks and fields are available without duplicating schema
definitions in this skill. For a fixed numerical example, explicitly
supply equivalent settings across routes because native INI retains
historical compatibility defaults.
