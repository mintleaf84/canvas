"""Standalone entry point for free_energy manifests."""

import argparse

from canvas.cli.module import add_json_cli_options, handle_module_cli


def main():
    status = handle_module_cli("free_energy")
    if status is not None:
        return status
    parser = argparse.ArgumentParser(prog="python -m canvas.free_energy")
    add_json_cli_options(parser, "free_energy")
    parser.parse_args()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
