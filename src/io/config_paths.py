"""Discover task manifests while retaining historical default filenames."""

from pathlib import Path

TASK_FILENAMES = ("task.in", "task.json", "INPUT.in", "input.json")


def discover_task_file(directory=None):
    """Return the highest-priority existing default, or the new INI default.

    Explicit user paths must bypass this function. Selection is deterministic;
    parsing errors in the chosen file never trigger a fallback to another deck.
    """
    base = Path.cwd() if directory is None else Path(directory)
    for name in TASK_FILENAMES:
        path = base / name
        if path.is_file():
            return path
    return base / TASK_FILENAMES[0]


def check_output_path(output, inputs):
    """Reject paths that alias an input, including hard links."""
    output = Path(output).expanduser()
    if output.is_dir():
        raise ValueError(f"Expected a file output path: {output}")
    resolved = output.resolve()
    for name in inputs:
        if name is None:
            continue
        source = Path(name).expanduser()
        if resolved == source.resolve() or (
            output.exists() and source.exists() and output.samefile(source)
        ):
            raise ValueError(f"Output path would replace an input: {output}")
    return output
