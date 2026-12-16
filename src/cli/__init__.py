"""Command-line interface for CANVAS scientific operations."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

from canvas.settings import __date__, __url__, __version__


def print_welcome_banner() -> None:
    """
    Renders the retro-futuristic ASCII art banner featuring the peering cat
    and observer with colored acronyms. Strictly aligns border columns to a
    uniform width of 80 characters across all terminal environments.

    Coloring Scheme:
    - Borders & Mascot: Default terminal color
    - 'CAN': Sky Blue (#51A2E3 / ANSI RGB)
    - 'VAS': Royal Cobalt Blue (#286EB8 / ANSI RGB)
    - Metadata & Labels: Terminal Green
    """
    if sys.stdout.isatty():
        SKY = "\033[38;2;81;162;227m"    # Sky Blue #51A2E3
        NAVY = "\033[38;2;40;110;184m"   # Royal Cobalt Blue #286EB8
        GREEN = "\033[32m"
        WHITE = "\033[37m"
        BOLD = "\033[1m"
        RESET = "\033[0m"
    else:
        SKY = NAVY = GREEN = WHITE = BOLD = RESET = ""

    ver_tag = f"Version {__version__}"
    date_tag = f"Release: {__date__}"
    url_tag = f"{__url__}"
    lead_tag = "Lead Developer: Vei WANG"

    # 'CAN' glyph block: strictly 25 columns wide (Sky Blue)
    can_rows = [
        " ▄████▄   ▄██▄   ██▄   ██",
        "██▀  ▀▀  ▄█▀▀█▄  ███▄  ██",
        "██      ▄█▀  ▀█▄ ██▀█▄ ██",
        "██▄  ▄▄ ██    ██ ██ ▀████",
        " ▀████▀ ▀▀    ▀▀ ██   ███",
    ]

    # 'VAS' glyph block: strictly 25 columns wide (Royal Cobalt Blue)
    vas_rows = [
        "  ██    ██  ▄██▄   ▄████▄",
        "  ██    ██ ▄█▀▀█▄  ██▄   ",
        "   ██  ██ ▄█▀  ▀█▄  ▀███▄",
        "    ████  ██    ██ ▄▄  ██",
        "     ▀▀   ▀▀    ▀▀ ▀████▀",
    ]

    # Metadata column: strictly 28 columns wide (3 leading spaces + 25-char field)
    # Total inner width: 25 (CAN) + 25 (VAS) + 28 (Meta) = 78 columns
    meta_rows = [
        f"   {ver_tag:<25}",
        f"   {date_tag:<25}",
        f"   {url_tag:<25}",
        f"   {lead_tag:<25}",
        "                            ",
    ]

    # Highlighted title: exactly 70 visible characters
    # 4 leading spaces + 70 title characters + 4 trailing spaces = 78 inner columns
    highlighted_title = (
        f"{SKY}{BOLD}C{RESET}{WHITE}{BOLD}omputational "
        f"{SKY}{BOLD}A{RESET}{WHITE}{BOLD}tomistic "
        f"{SKY}{BOLD}N{RESET}{WHITE}{BOLD}eural-network "
        f"{NAVY}{BOLD}V{RESET}{WHITE}{BOLD}ersatile "
        f"{NAVY}{BOLD}A{RESET}{WHITE}{BOLD}nalysis "
        f"{NAVY}{BOLD}S{RESET}{WHITE}{BOLD}uite{RESET}"
    )

    art_lines = [
        # Mascot top decoration lines: exactly 80 characters wide
        r"           \\\///                                               /\_/\          ",
        r"          / _  _ \                                             ( o.o )         ",
        r"        (| (o)(o) |)                                            > ^ <          ",
        # Top border: 'o' + 78 dashes/characters + 'o' = exactly 80 characters
        r"o--------.OOOo--()--oOOO.---------------------------------------m---m----------o",
    ]

    # Main content lines:
    # 1 (Left '|') + 25 (CAN) + 25 (VAS) + 28 (Meta) + 1 (Right '|') = exactly 80 characters
    for i in range(5):
        art_lines.append(
            f"|{SKY}{BOLD}{can_rows[i]}{RESET}"
            f"{NAVY}{BOLD}{vas_rows[i]}{RESET}"
            f"{GREEN}{meta_rows[i]}{RESET}|"
        )

    # Empty row, subtitle row, bottom border and footprint mascot (all strictly 80 characters wide)
    art_lines.extend([
        # 1 + 78 spaces + 1 = 80 characters
        "|                                                                              |",
        # 1 + 4 spaces + 70 title chars + 4 spaces + 1 = 80 characters
        f"|        {highlighted_title}       |",
        # Bottom border: 'o' + 78 dashes/characters + 'o' = exactly 80 characters
        "o------.oooO-------------------------------------------------------------------o",
        r"       (   )   Oooo.                                                            ",
        r"        \ (    (   )                                                            ",
        r"         \_)    ) /                                                             ",
        r"               (_/                                                              ",
    ])

    sys.stdout.write("\n".join(art_lines) + "\n")
    sys.stdout.flush()


def _parser():
    parser = argparse.ArgumentParser(
        prog="canvas", allow_abbrev=False, add_help=False,
        description="Computational Atomistic Neural-network Versatile Analysis Suite",
        epilog="Examples: canvas task.in | canvas --template md.rdf | "
               "canvas --describe active_learning.select --json",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--help", action="help", help="Show this help and exit.")
    action.add_argument("--version", action="store_true", help="Show release metadata.")
    action.add_argument("--task", metavar="NAME",
                        help="Direct flags: --task NAME --help")
    action.add_argument("--run", metavar="FILE", help="Read a versioned JSON or INI deck.")
    action.add_argument("--list-tasks", action="store_true", help="List all operations.")
    action.add_argument("--describe", metavar="OPERATION", help="Explain parameters and results.")
    action.add_argument("--schema", metavar="OPERATION", help="Print the JSON Schema.")
    action.add_argument("--template", metavar="OPERATION", help="Generate a request template.")
    action.add_argument("--workflow-status", metavar="RUN", help="Read workflow state.")
    action.add_argument("--workflow-summary", metavar="RUN", help="Read the workflow summary.")
    action.add_argument("--plot-only", action="store_true", help="Render saved data.")
    action.add_argument("--mcp", action="store_true", help="Start the local MCP stdio server.")
    parser.add_argument("task_file", nargs="?", metavar="task.in", help="Shorthand for --run.")
    parser.add_argument("--format", choices=("json", "ini"), help="Template format (default JSON).")
    parser.add_argument("--output", metavar="FILE", help="Template or figure destination.")
    parser.add_argument("--json", action="store_true", help="JSON for list, description or status.")
    parser.add_argument("--validate-only", action="store_true", help="Preflight without computation.")
    parser.add_argument("--resume", action="store_true", help="Continue a supported checkpoint.")
    parser.add_argument("--plot-data", metavar="FILE", help="Data archive for --plot-only.")
    parser.add_argument("--plot-config-file", metavar="FILE", help="Figure preset for --plot-only.")
    parser.add_argument("--analysis", metavar="NAME", help="Property of unlabeled saved MD data.")
    parser.add_argument("--result-format", choices=("text", "json"), help="Terminal result format.")
    parser.add_argument("--result-file", metavar="FILE", help="Write a versioned result receipt.")
    parser.add_argument("--result-data", choices=("summary", "full"), help="Result detail level.")
    parser.add_argument("--root", metavar="DIR", help="Authorized MCP workspace.")
    parser.add_argument("--allow-execute", action="store_true", help="Enable MCP execution.")
    parser.add_argument("--allow-operation", action="append", metavar="OPERATION",
                        help="Authorize a specific operation in the MCP server (repeatable).")
    parser.add_argument("--vasp-executable", metavar="FILE",
                        help="Workspace VASP executable approved for MCP labeling.")
    return parser


def _print_json(value):
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def _action(args):
    fields = ("version", "task", "run", "list_tasks", "describe", "schema", "template",
              "workflow_status", "workflow_summary", "plot_only", "mcp")
    selected = next((name for name in fields if getattr(args, name)), None)
    if args.task_file is not None:
        if selected is not None or Path(args.task_file).name != "task.in":
            raise ValueError("Use --run FILE; only task.in has a positional shorthand.")
        return "run"
    if selected is None:
        raise ValueError("Choose an action from canvas --help.")
    return selected


def _validate_options(action, args):
    flags = {
        "run": {"validate_only", "resume", "result_format", "result_file", "result_data"},
        "list_tasks": {"json"}, "describe": {"json"},
        "template": {"format", "output"},
        "workflow_status": {"json"}, "workflow_summary": {"json"},
        "plot_only": {"plot_data", "plot_config_file", "analysis", "output",
                      "validate_only", "result_format", "result_file", "result_data"},
        "mcp": {"root", "allow_execute", "allow_operation", "vasp_executable"},
    }
    used = {name for name, value in vars(args).items() if value not in (None, False)}
    conflicts = used - flags.get(action, set()) - {action, "task_file"}
    if conflicts:
        options = ", ".join("--" + field.replace("_", "-") for field in sorted(conflicts))
        raise ValueError(f"Options do not apply to --{action.replace('_', '-')}: {options}.")
    if args.validate_only and args.resume:
        raise ValueError("Choose either --validate-only or --resume.")


def _input(args, action):
    if action == "task":
        raise ValueError("Place --task NAME first for direct flags.")
    if action == "run":
        from canvas.workflow.schema import read_json

        path = Path(args.run or args.task_file).expanduser().resolve()
        if path.suffix.lower() == ".json":
            return read_json(path), path.parent, path
        if path.suffix.lower() != ".in" or not path.is_file():
            raise ValueError(f"Expected an existing .in or .json request: {path}")
        from canvas.cli.direct import read_operation

        return read_operation(path), path.parent, path
    if action == "plot_only":
        return {
            "plot_request_version": 1, "plot_data": args.plot_data,
            "plot_config_file": args.plot_config_file, "plot_output": args.output,
            "analysis": args.analysis,
        }, Path.cwd(), None
    operation = action.split("_", 1)[1]
    return {
        "workflow_inspection_version": 1, "operation": operation,
        "run": getattr(args, action),
    }, Path.cwd(), None


def main(argv=None, *, config_overrides=None):
    """Dispatch all public commands through the operation catalog."""
    from canvas.cli.discovery import (
        describe_operation, operations, render_description, render_template,
        request_schema,
    )

    parser = _parser()
    tokens = list(sys.argv[1:] if argv is None else argv)
    if not tokens:
        parser.print_help()
        return 0
    try:
        seen = set()
        for token in tokens:
            flag = token.partition("=")[0]
            if flag.startswith("--") and flag != "--allow-operation":
                if flag in seen:
                    raise ValueError(f"Option specified twice: {flag}")
                seen.add(flag)
        if tokens[0].partition("=")[0] == "--task":
            from canvas.cli.direct import parse_direct

            args, document = parse_direct(tokens)
            action = "direct"
        else:
            args = parser.parse_args(tokens)
            action = _action(args)
            _validate_options(action, args)
        if action == "version":
            print(f"CANVAS version {__version__} (Release: {__date__})")
        elif action == "list_tasks":
            entries = list(operations().values())
            if args.json:
                _print_json(entries)
            else:
                for entry in entries:
                    print(f"{entry['operation']:38} {entry['description']}")
        elif action == "describe":
            entry = describe_operation(args.describe)
            if args.json:
                _print_json(entry)
            else:
                print(render_description(entry))
        elif action == "schema":
            _print_json(request_schema(args.schema))
        elif action == "template":
            format_name = args.format or "json"
            rendered = render_template(args.template, format_name).rstrip() + "\n"
            if args.output is not None:
                path = Path(args.output).expanduser()
                extension = ".in" if format_name == "ini" else ".json"
                if path.suffix.lower() != extension:
                    raise ValueError(f"The {format_name} template requires {extension}.")
                with path.open("x", encoding="utf-8") as file:
                    file.write(rendered)
            else:
                sys.stdout.write(rendered)
        elif action == "mcp":
            from canvas.mcp import serve

            return serve(args.root, allow_execute=args.allow_execute,
                         allowed=args.allow_operation, vasp_executable=args.vasp_executable)
        else:
            from canvas.cli.requests import execute

            if action == "direct":
                base, source = Path.cwd(), None
            else:
                document, base, source = _input(args, action)
            as_json = args.json or args.result_format == "json"
            if as_json:
                with redirect_stdout(sys.stderr):
                    result = execute(document, base, source=source,
                                     check=args.validate_only, resume=args.resume,
                                     receipt=args.result_file, overrides=config_overrides,
                                     result_data=args.result_data or "summary")
                _print_json(result)
            else:
                result = execute(document, base, source=source,
                                 check=args.validate_only, resume=args.resume,
                                 receipt=args.result_file, overrides=config_overrides,
                                     result_data=args.result_data or "summary")
                print(f"{result['operation']}: {result['status']}")
                if action in {"workflow_status", "workflow_summary"} or (
                    args.validate_only and "nodes" in result["data"]
                ):
                    _print_json(result["data"])
                for artifact in result["artifacts"]:
                    print(f"  {artifact['path']}")
            return {"failed": 1, "rejected": 3}.get(result["status"], 0)
        return 0
    except SystemExit as exc:
        return exc.code
    except KeyboardInterrupt:
        print("CANVAS interrupted.", file=sys.stderr)
        return 130
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, ImportError) as exc:
        print(f"CANVAS: {exc}", file=sys.stderr)
        if "args" in locals() and args.result_format == "json":
            _print_json({"result_version": 2, "status": "failed", "error": str(exc)})
        return 2


def run_task(operation, *, base_dir=None, validate_only=False,
             result_file=None, result_data="summary", resume=False, **parameters):
    """Run a registered operation using native Python values and section mappings."""
    from canvas.cli.direct import _layout
    from canvas.cli.requests import execute

    document, fields = _layout(operation)
    sections = {section for section, _ in fields if section}
    if "schema_version" in document:
        sections.update(task.strip() for task in operation.split(","))
    for name, value in parameters.items():
        if ("", name) in fields:
            document[name] = value
        elif isinstance(value, dict) and name in sections:
            if name == "system" and "task_type" in value:
                raise ValueError("Specify the operation only once")
            document.setdefault(name, {}).update(value)
        else:
            raise ValueError(f"Unexpected request field: {name}")
    if validate_only and resume:
        raise ValueError("Choose either validation or resume.")
    base = Path(base_dir or Path.cwd()).expanduser().resolve()
    receipt = base / Path(result_file).expanduser() if result_file else None
    return execute(document, base, check=validate_only, receipt=receipt,
                   result_data=result_data, resume=resume)
