"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.io
Author: CANVAS Core Development Team

File Capabilities & Architecture Overview:
==========================================
Universal I/O serialization adapters, atomic checkpoint persistence,
and parameter manifest parsing gateways.
"""

from canvas.core.structure import (
    ExtXYZWriter,
    read_extxyz,
    read_poscar,
    write_extxyz,
    write_poscar,
)
from canvas.io.checkpoint import atomic_dump_json, load_checkpoint
from canvas.io.config import (
    from_config,
    parse_qpath_segments,
    parse_task_types,
    read_input,
)
from canvas.io.logger import OutputManager
from canvas.io.json_config import (
    ConfigParameters,
    parse_json_config,
    read_json_config,
)
from canvas.io.plot_config import PlotConfig, PLOT_SPECS, load_plot_config

__all__ = [
    "ConfigParameters",
    "parse_json_config",
    "read_json_config",
    "PlotConfig",
    "PLOT_SPECS",
    "load_plot_config",
    "read_input",
    "from_config",
    "parse_task_types",
    "parse_qpath_segments",
    "read_poscar",
    "write_poscar",
    "read_extxyz",
    "write_extxyz",
    "ExtXYZWriter",
    "OutputManager",
    "atomic_dump_json",
    "load_checkpoint",
]
