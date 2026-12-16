"""Opt-in stage reuse with content checks and model-specific identities."""

import json

from canvas.convergence.plan import code_digest
from canvas.io.checkpoint import calculation_identity
from canvas.potentials.capabilities import model_precisions
from canvas.workflow.artifacts import (
    atomic_write,
    digest_file,
    load_artifact,
    save_artifact,
)


class Reuse:
    """Store only completed native stages. Recompute missing or damaged entries."""

    def __init__(self, folder):
        self.folder = folder / ".validation_cache"
        self.version = code_digest()
        self.events = []

    def get(self, stage, cell, model, settings, compute):
        if type(model).__module__.split(".")[:2] != ["canvas", "potentials"] or (
            type(model).__name__ in {"ZBLPotential", "EnsemblePotential"}
        ):
            raise ValueError("reuse_results requires an individual native potential")
        signature = calculation_identity(
            cell,
            model,
            dict(
                settings=settings,
                source=self.version,
                masses=cell.masses,
                velocities=getattr(cell, "velocities", None),
                precision=model_precisions(model),
                tables=getattr(model, "_model_identities", {}),
            ),
            stage,
        )
        directory = self.folder / stage
        path = directory / (signature + ".json")
        receipt = directory / (signature + ".sha256")
        event = dict(stage=stage, signature=signature, reused=False)
        self.events.append(event)
        if receipt.is_file() and path.is_file():
            try:
                expected = json.loads(receipt.read_text())
                if (
                    isinstance(expected, str)
                    and len(expected) == 64
                    and digest_file(path) == expected
                ):
                    payload = load_artifact(path)
                    if payload["signature"] == signature:
                        value = payload["value"]
                        event["reused"] = True
                        return value
            except (OSError, ValueError, KeyError, TypeError):
                pass
        value = compute()
        checksum = save_artifact(path, dict(signature=signature, value=value))
        atomic_write(receipt, checksum)
        return value


def stage(p, name, cell, model, settings, compute):
    """Bypass all hashing and serialization unless explicitly requested."""
    cache = p.get("_cache")
    if cache is None:
        return compute()
    return cache.get(name, cell, model, settings, compute)
