"""Rigid and relaxed cleavage, interface separation and solute embrittlement."""

import argparse

from canvas.cli.module import add_json_cli_options, handle_module_cli


def main():
    """Use the shared manifest dispatcher for fracture calculations."""
    status = handle_module_cli("fracture")
    if status is not None:
        return status
    parser = argparse.ArgumentParser(prog="python -m canvas.fracture")
    add_json_cli_options(parser, "fracture")
    parser.parse_args()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
