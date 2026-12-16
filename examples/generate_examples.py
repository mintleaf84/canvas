"""Regenerate example decks from the explicit scientific catalog.

This command writes source templates and deterministic input structures only.
It does not run calculations or modify existing result files, original files
named POSCAR, checkpoints, model weights, or datasets. Managed generated
structure inputs are overwritten on regeneration.
"""

from __future__ import annotations

import json
import pprint

from _catalog import build_catalog
from _common import EXAMPLES_ROOT
from canvas.core.structure import write_poscar


def render_ini(config):
    """Emit safe typed values in native sections or explicit workflow sections."""
    lines = [
        "# CANVAS example: equivalent Python / task.in / JSON parameters.",
        "# Run from this directory; see README.md for workflow dependencies.",
        "",
    ]

    def section(name, values):
        lines.append(f"[{name}]")
        for key, value in values.items():
            if isinstance(value, str):
                value = repr(value)
            elif value is None:
                value = "none"
            elif isinstance(value, bool):
                value = "true" if value else "false"
            else:
                value = repr(value)
            lines.append(f"{key} = {value}")
        lines.append("")

    if "jobs" in config:
        section(
            "workflow", {key: value for key, value in config.items() if key != "jobs"}
        )
        for job in config["jobs"]:
            name = job["id"]
            metadata = {
                key: value for key, value in job.items() if key not in ("id", "config")
            }
            section(f"job.{name}.meta", metadata)
            for key, value in job["config"].items():
                if isinstance(value, dict):
                    section(f"job.{name}.{key}", value)
    else:
        for key, value in config.items():
            if isinstance(value, dict):
                section(key, value)
    return "\n".join(lines)


def render_python(case):
    """Emit an independently readable, typed Python configuration template."""
    parameters = pprint.pformat(case["config"], sort_dicts=False, width=84)
    return f'''"""{case['folder']}: {case['name']} calculation example.

The CONFIG dictionary is the Python API parameter template. It is equivalent
to the accompanying task.in and JSON deck. Use --check before launching;
use --compare to execute all three formats in isolated directories.
"""

from __future__ import annotations

from pathlib import Path
import sys

EXAMPLES_ROOT = next(
    parent for parent in Path(__file__).resolve().parents
    if (parent / '_common.py').is_file()
)
if str(EXAMPLES_ROOT) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_ROOT))

from _common import main


CONFIG = {parameters}


if __name__ == '__main__':
    raise SystemExit(main(
        CONFIG, EXAMPLES_ROOT / {case['folder']!r} / 'run.py',
        stem={case['name']!r},
    ))
'''


def main():
    """Generate the maintained task examples and input registry."""
    cases = build_catalog()
    folders = {}
    for case in cases:
        root = EXAMPLES_ROOT / case["folder"]
        root.mkdir(parents=True, exist_ok=True)
        name = case["name"]
        ini = root / ("task.in" if name == "input" else f"task_{name}.in")
        script = root / ("run.py" if name == "input" else f"run_{name}.py")
        ini.write_text(render_ini(case["config"]))
        (root / ("task.json" if name == "input" else f"{name}.json")).write_text(
            json.dumps(case["config"], indent=2) + "\n"
        )
        python = render_python(case)
        script.write_text(python)
        (root / "reference.json").write_text(
            json.dumps(case["reference"], indent=2) + "\n"
        )
        (root / "plot.in").write_text(
            "plot_preset = 'paper'\nseparate_figures = true\n"
            "figure_format = 'pdf'\nmarker_scale = 1.0\nmarker_sizes = [16.0]\n"
        )
        for filename, structure in case["structures"].items():
            write_poscar(structure, root / filename)
        folders.setdefault(case["folder"], []).append(case)
    for folder, group in folders.items():
        readme = EXAMPLES_ROOT / folder / "README.md"
        if readme.is_file():
            continue
        lines = [
            f"# {folder}",
            "",
            "Representative CANVAS calculation example with three equivalent input formats.",
            "",
            "Run from this directory:",
            "",
            "```sh",
            "python run.py --check",
            "python run.py",
            "python run.py --format input",
            "python run.py --format json",
            f"python run.py --compare --output-dir ../../benchmark/example_comparison/{folder}",
            "```",
            "",
            "Python declares the parameters in `CONFIG`; input and JSON read their",
            "respective decks. The same native task schemas and engines are used.",
            "The example adapter explicitly handles multi-stage dependencies.",
            "",
            "Available cases:",
            "",
        ]
        for case in group:
            name = case["name"]
            script = "run.py" if name == "input" else f"run_{name}.py"
            ini = "task.in" if name == "input" else f"task_{name}.in"
            lines.append(
                f'- `{script}` / `{ini}` / `{"task.json" if name == "input" else name + ".json"}`: {case["notes"]}'
            )
        lines += [
            "",
            "## Reference and validation",
            "",
            case["reference"]["description"],
            "",
            case["reference"]["comparison_conditions"],
            "",
            "Experimental data or explicitly labelled validation guidance: `reference.json`.",
            "Python execution prints experimental comparisons where provided; other cases print validation guidance.",
            "Experimental differences are model diagnostics, not algorithm pass/fail criteria.",
            "Default generated outputs are stored under `benchmark/example_outputs/`.",
            "Execution defaults preserve serial evaluation and existing CPU threading.",
            "Set cpu_threads in the execution section to limit numerical CPU threads.",
            "num_workers/inference_batch above one support only FD phonon, QHA and unfolding.",
            "TDEP and all other branches require both values to remain one.",
            "GPU runs require num_workers=1; MACE force batching uses inference_batch.",
        ]
        for citation in case["reference"].get("sources", []):
            lines.append(f"- [{citation['title']}]({citation['url']})")
        lines += [
            "",
            "Use `--model /absolute/path/to/model.model` and `--device cpu` for",
            "explicit runtime overrides. Missing model files stop execution.",
            "No checkpoint is downloaded, and no model is replaced by a toy potential.",
            "",
            "Single-task native decks can be launched through `canvas task.in` or",
            "`canvas task.json` after an editable installation. Workflow decks contain",
            "`[workflow]` / `[job.*]` sections and require this example adapter; they",
            "are not standard single-task CANVAS input files.",
            "",
            "All extensive quantities retain the declared reference cell. Matching",
            "invocation formats is not a convergence test or experimental validation.",
            "",
        ]
        readme.write_text("\n".join(lines))
    inventory = [
        {
            key: value
            for key, value in case.items()
            if key not in ("structures", "config", "reference")
        }
        for case in cases
    ]
    (EXAMPLES_ROOT / "catalog.json").write_text(json.dumps(inventory, indent=2) + "\n")
    print(f"Generated {len(cases)} three-format cases in {len(folders)} directories.")


if __name__ == "__main__":
    main()
