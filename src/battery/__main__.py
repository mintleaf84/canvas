"""Standalone entry point for battery manifests."""

import argparse

from canvas.cli.module import add_json_cli_options, handle_module_cli


def main():
    status = handle_module_cli("battery")
    if status is not None:
        return status
    parser = argparse.ArgumentParser(prog="python -m canvas.battery")
    add_json_cli_options(parser, "battery")
    parser.parse_args()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
