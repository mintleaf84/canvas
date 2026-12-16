"""Public workflow execution result without coupling to native result classes."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict


@dataclass
class WorkflowResult:
    """Contain published outputs, per-node statuses and the durable run record."""

    success: bool
    outputs: Dict[str, Any]
    nodes: Dict[str, Dict[str, Any]]
    state_file: Path
