"""Atomic workflow state, source identities and single-coordinator locking."""

from contextlib import contextmanager
import hashlib
from pathlib import Path

from canvas.workflow.artifacts import atomic_write


def source_digest():
    """Invalidate cached results when the installed CANVAS source changes."""
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        if "tests" in path.relative_to(root).parts:
            continue
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


@contextmanager
def run_lock(directory):
    """Prevent two coordinators from publishing into one run directory."""
    import fcntl

    path = Path(directory) / ".workflow.lock"
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                f"Workflow directory is already in use: {directory}"
            ) from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def save_state(path, state):
    """Keep workflow recovery records distinct from native engine checkpoints."""
    atomic_write(path, state)
