"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.crystor.__main__
Author: CANVAS Core Development Team

Standalone Command Line Interface (CLI) runner for Crystor CSP engine.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from canvas.cli.module import add_json_cli_options, handle_module_cli
from canvas.crystor.engine import CrystorEngine
from canvas.crystor.schema import resolve_crystor_params
from canvas.io.config import read_input


def main() -> None:
    """Primary execution entry point for standalone Crystor CLI invocations."""
    handled = handle_module_cli('crystor', None)
    if handled is not None:
        raise SystemExit(handled)

    parser = argparse.ArgumentParser(
        prog="python -m canvas.crystor",
        description="CANVAS Multi-Dimensional (0D-3D) Symmetry-Constrained Structure Predictor CLI",
    )
    parser.add_argument(
        "-i", "--input",
        type=str,
        default="task.in",
        help="Path to calculation input manifest (default: task.in)",
    )
    parser.add_argument(
        "-f", "--formula",
        type=str,
        default=None,
        help="Chemical formula override (e.g., 'TiO2', 'MoS2', 'C20')",
    )
    parser.add_argument(
        "-d", "--lattice-dim",
        type=str,
        default=None,
        choices=["0D", "1D", "2D", "3D", "0d", "1d", "2d", "3d"],
        help="Lattice periodicity dimension ('3D', '2D', '1D', '0D')",
    )
    parser.add_argument(
        "-z", "--formula-units",
        type=str,
        default=None,
        help="Formula unit multiplicity Z (e.g., '1', '2', '1 2')",
    )
    parser.add_argument(
        "-s", "--space-groups",
        type=str,
        default=None,
        help="Target symmetry group selection (e.g., '136 141', '69 78', '1-80')",
    )
    parser.add_argument(
        "-n", "--target-phases",
        type=int,
        default=None,
        help="Target number of unique polymorphs to collect",
    )
    parser.add_argument(
        "-m", "--max-trials",
        type=int,
        default=None,
        help="Maximum local quenching trials allowed",
    )
    parser.add_argument(
        "-p", "--pressure",
        type=float,
        default=None,
        help="External hydrostatic pressure in GPa",
    )
    parser.add_argument(
        "-o", "--output-dir",
        type=str,
        default=None,
        help="Output destination directory path",
    )
    add_json_cli_options(parser, 'crystor')
    args = parser.parse_args()

    input_file = Path(args.input)
    raw_params = read_input(str(input_file)) if input_file.is_file() else {}

    # Command-line parameter overrides
    if args.formula is not None:
        raw_params["target_formula"] = args.formula
    if args.lattice_dim is not None:
        raw_params["lattice_dimension"] = args.lattice_dim
    if args.formula_units is not None:
        raw_params["num_formula_units"] = args.formula_units
    if args.space_groups is not None:
        raw_params["space_groups"] = args.space_groups
    if args.target_phases is not None:
        raw_params["target_phases"] = args.target_phases
    if args.max_trials is not None:
        raw_params["max_trials"] = args.max_trials
    if args.pressure is not None:
        raw_params["target_pressure"] = args.pressure
    if args.output_dir is not None:
        raw_params["output_directory"] = args.output_dir

    if not raw_params.get("target_formula") and not raw_params.get("composition"):
        sys.stderr.write(
            "\n[Error] Missing chemical formula. Specify it in task.in or via '-f/--formula'.\n"
            "Example: python -m canvas.crystor -f MoS2 -d 2D -s '69 72 78'\n\n"
        )
        sys.exit(1)

    crystor_params = resolve_crystor_params(raw_params)
    engine = CrystorEngine(params=crystor_params)
    res = engine.run()

    if res.num_generated == 0:
        sys.stderr.write("\n[Warning] No valid phases generated under current constraints.\n")
        sys.exit(1)


if __name__ == "__main__":
    main()