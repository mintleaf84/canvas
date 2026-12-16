"""Standalone interface calculation and template commands."""

import argparse

from canvas.cli.module import add_json_cli_options, handle_module_cli


def main():
    """Use the shared manifest dispatcher for interface calculations."""
    status = handle_module_cli("interface")
    if status is not None:
        return status
    parser = argparse.ArgumentParser(prog="python -m canvas.interface")
    add_json_cli_options(parser, "interface")
    parser.parse_args()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
