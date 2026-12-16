"""Standalone segregation calculation and template commands."""

import argparse

from canvas.cli.module import add_json_cli_options, handle_module_cli


def main():
    """Use the shared manifest dispatcher for segregation calculations."""
    status = handle_module_cli("segregation")
    if status is not None:
        return status
    parser = argparse.ArgumentParser(prog="python -m canvas.segregation")
    add_json_cli_options(parser, "segregation")
    parser.parse_args()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
