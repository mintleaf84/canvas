"""Standalone surface calculation and template commands."""

import argparse

from canvas.cli.module import add_json_cli_options, handle_module_cli


def main():
    """Use the shared manifest dispatcher for surface calculations."""
    status = handle_module_cli("surface")
    if status is not None:
        return status
    parser = argparse.ArgumentParser(prog="python -m canvas.surface")
    add_json_cli_options(parser, "surface")
    parser.parse_args()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
