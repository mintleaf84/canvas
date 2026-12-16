"""Constrain scientific MCP requests and their child processes to a workspace."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def _subpath(path):
    return f"(subpath {json.dumps(str(path))})"


def _literal(path):
    return f"(literal {json.dumps(str(path))})"


def supported():
    """Report whether a filesystem sandbox is available on this host."""
    return sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").is_file()


def run_worker(arguments, root, workdir, *, write=False, executable=None):
    """Run the same request executor under the host filesystem sandbox."""
    if not supported():
        raise RuntimeError("MCP filesystem sandbox is unavailable on this host.")
    # Preserve the venv launcher so Python discovers its own pyvenv.cfg.
    python = Path(sys.executable).absolute()
    package = Path(__file__).resolve().parents[1]
    runtime = {Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve(), package}

    with TemporaryDirectory(prefix="canvas-mcp-") as scratch_name:
        scratch = Path(scratch_name).resolve()
        config = [
            "(version 1)",
            "(deny default)",
            "(allow process-fork sysctl-read)",
            "(allow mach-lookup)",
            # LLVM OpenMP registers its runtime using the process ID.
            '(allow ipc-posix-shm (ipc-posix-name-regex #"^/__KMP_REGISTERED_LIB_[0-9]+$"))',
            # Multiprocessing uses named semaphores for its worker queues.
            '(allow ipc-posix-sem (ipc-posix-name-regex #"^/mp-[a-z0-9_]+$"))',
            f"(allow process-exec {_literal(python.resolve())})",
            "(allow file-read-metadata)",
            "(allow file-read* file-map-executable "
            + " ".join([
                *(_subpath(path) for path in sorted(runtime)),
                *(_subpath(path) for path in (
                    root, scratch, "/System", "/usr/lib", "/usr/share",
                    "/Library/Fonts", "/private/var/db/dyld",
                    "/private/var/db/timezone", "/dev/fd",
                )),
                *(_literal(path) for path in (
                    "/", "/dev/null", "/dev/urandom", "/dev/random",
                    "/private/etc/localtime", "/private/etc/passwd", "/private/etc/group",
                )),
            ]) + ")",
            f"(allow file-write* {_subpath(scratch)} {_literal('/dev/null')})",
        ]
        if write:
            config.append(f"(allow file-write* {_subpath(root)})")
        if executable is not None:
            config.append(f"(allow process-exec {_literal(executable)})")
        environment = {
            "PATH": os.defpath,
            "HOME": str(scratch),
            "MPLCONFIGDIR": str(scratch),
            "MPLBACKEND": "Agg",
            "TMPDIR": str(scratch),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
        completed = subprocess.run(
            ["/usr/bin/sandbox-exec", "-p", "\n".join(config), str(python),
             "-m", "canvas.mcp.worker"],
            input=json.dumps(arguments, allow_nan=False), text=True,
            stdout=subprocess.PIPE, stderr=sys.stderr, env=environment, cwd=workdir,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(f"CANVAS worker exited with code {completed.returncode}.")
        return json.loads(completed.stdout)
