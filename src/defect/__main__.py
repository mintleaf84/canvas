"""Standalone point-defect calculation and template commands."""

import argparse

from canvas.cli.module import add_json_cli_options, handle_module_cli


def main():
    """Use the shared manifest dispatcher for point-defect calculations."""
    status = handle_module_cli("defect")
    if status is not None:
        return status
    parser = argparse.ArgumentParser(prog="python -m canvas.defect")
    add_json_cli_options(parser, "defect")
    parser.parse_args()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
