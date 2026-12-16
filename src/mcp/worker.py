"""Isolated process entry point for one CANVAS MCP request."""

from contextlib import redirect_stdout
import json
import sys

from canvas.cli.requests import execute


def main():
    """Keep stdout reserved for the worker result."""
    arguments = json.load(sys.stdin)
    try:
        with redirect_stdout(sys.stderr):
            result = execute(**arguments)
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, ImportError) as error:
        result = {"result_version": 2, "status": "failed", "error": str(error)}
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
