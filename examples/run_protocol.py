"""Run a tutorial's native CANVAS deck from a fresh benchmark directory."""

import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
import re
from shutil import copy2
from tempfile import TemporaryDirectory

from _common import EXAMPLES_ROOT, PROJECT_ROOT

from canvas.cli import main as canvas_main
from canvas.io.config import read_input


INPUT_PATH_KEYS = ("input_structure", "final_structure", "potential_file", "train_file")


def stage_protocol(deck, destination):
    """Copy the authored deck and bind its input paths for native INI execution."""
    params = read_input(str(deck), explicit_only=True)
    source = deck.read_text(encoding="utf-8")
    for key in INPUT_PATH_KEYS:
        if not params.get(key):
            continue
        path = (deck.parent / Path(params[key]).expanduser()).resolve(strict=True)
        if not path.is_file():
            raise ValueError(f"{key} must point to a file: {path}")
        source, count = re.subn(
            rf"(?m)^([ \t]*{key}[ \t]*=[ \t]*).*$",
            lambda match: match[1] + repr(str(path)),
            source,
        )
        if count != 1:
            raise ValueError(f"Expected one {key} assignment in {deck}")
    plot = deck.parent / "plot.in"
    if plot.is_file():
        copy2(plot, destination / "plot.in")
    staged = destination / "task.in"
    staged.write_text(source, encoding="utf-8")
    return staged


def main():
    """Validate or execute a bundled native protocol in isolation."""
    parser = argparse.ArgumentParser(description=__doc__)
    cases = sorted(path.parent.parent.name for path in EXAMPLES_ROOT.glob("*/protocol/task.in"))
    parser.add_argument("case", choices=cases)
    parser.add_argument("run_id", nargs="?", default="run01")
    parser.add_argument("--input", type=Path, help="Alternate deck in this case's protocol folder")
    parser.add_argument("--check", action="store_true", help="Validate without calculation")
    args = parser.parse_args()
    protocol = EXAMPLES_ROOT / args.case / "protocol"
    deck = args.input.resolve() if args.input else protocol / "task.in"
    if deck.parent != protocol or not deck.is_file():
        parser.error(f"Expected an input deck in {protocol}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_id):
        parser.error("run_id must be a directory name beginning with a letter or digit")

    if args.check:
        with TemporaryDirectory(prefix="canvas_protocol_check_") as temporary:
            directory = Path(temporary)
            staged = stage_protocol(deck, directory)
            with chdir(directory):
                return canvas_main(["--run", str(staged), "--validate-only"])

    directory = PROJECT_ROOT / "benchmark" / "tutorial_runs" / args.case / "protocol" / args.run_id
    if directory.exists():
        parser.error(f"Run already exists. Choose a new run_id: {directory}")
    directory.mkdir(parents=True)
    staged = stage_protocol(deck, directory)
    log_file = directory / "run.log"
    print(f"CANVAS output: {directory}\nConsole log: {log_file}", flush=True)
    with log_file.open("x", encoding="utf-8", buffering=1) as log:
        with chdir(directory), redirect_stdout(log), redirect_stderr(log):
            return canvas_main(["--run", str(staged)])


if __name__ == "__main__":
    raise SystemExit(main())
