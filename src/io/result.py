"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.crystor.result
Author: CANVAS Core Development Team

Container wrapping CSP-generated structures, thermodynamic rankings, and phase distributions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import sys
from typing import Any, Dict, List
import numpy as np

from canvas.core.structure import Structure


@dataclass(frozen=True)
class CrystorResult:
    """
    Immutable container wrapping CSP results, polymorph rankings, and demographic reports.
    """

    structures: List[Structure]
    dimension: str
    target_count: int
    elapsed_time: float
    statistics: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def num_generated(self) -> int:
        return len(self.structures)

    def save_poscars(self, output_dir: Path, prefix: str = "POSCAR_crystor") -> List[Path]:
        """
        Exports structures formatted as energy-ranked VASP POSCAR files (e.g. POSCAR_rank_01.vasp).
        """
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        saved_paths: List[Path] = []
        is_direct = self.dimension in ("1D", "2D", "3D")

        for idx, struct in enumerate(self.structures, start=1):
            rank = struct.info.get("csp_rank", idx)
            out_file = output_dir / f"{prefix}_rank_{rank:02d}.vasp"
            struct.to_poscar_file(out_file, direct=is_direct)
            saved_paths.append(out_file)

        sys.stdout.write(
            f">>> [CrystorResult] Exported {len(saved_paths)} ranked POSCAR files to: '{output_dir}'\n"
        )
        sys.stdout.flush()
        return saved_paths

    def save_extxyz(self, filename: Path) -> Path:
        out_path = Path(filename).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)

        with open(out_path, "w", encoding="utf-8") as f:
            for struct in self.structures:
                f.write(struct.to_extxyz_string())

        sys.stdout.write(f">>> [CrystorResult] Trajectory saved to: '{out_path}'\n")
        sys.stdout.flush()
        return out_path

    def save_summary_txt(self, filename: Path) -> Path:
        out_path = Path(filename).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)

        w = 90
        sep_double = "=" * w
        sep_single = "-" * w

        raw_count = self.statistics.get("raw_generated", self.num_generated)
        quenched = self.statistics.get("quenched", False)

        lines = [
            sep_double,
            f"{'CANVAS CRYSTAL STRUCTURE PREDICTION (AIRSS) REPORT':^{w}}",
            sep_double,
            f"  Spatial Dimension    : {self.dimension}",
            f"  Stoichiometric Target: {self.metadata.get('composition')} (Z = {self.metadata.get('num_fu', 1)})",
            f"  Raw Quenched Confs   : {raw_count}",
            f"  Unique Polymorphs    : {self.num_generated} distinct phases",
            f"  PES Quenching Status : {'ENABLED (MACE/MLIP Local Minimization)' if quenched else 'GEOMETRIC ONLY'}",
            f"  Total Wall-Clock Time: {self.elapsed_time:.2f} s",
            sep_single,
            f"  {'Rank':<5} | {'E (eV/atom)':<12} | {'dE (meV/atom)':<14} | {'Hits':<6} | {'Space Group':<16} | {'Volume (A^3/atom)':<16}",
            sep_single,
        ]

        for struct in self.structures:
            rank = struct.info.get("csp_rank", 1)
            epa = struct.info.get("energy_per_atom", 0.0)
            rel_e = struct.info.get("relative_energy_mev", 0.0)
            hits = struct.info.get("hit_count", 1)
            comment = struct.comment or ""
            grp_name = comment.replace("Crystor_", "").split("_")[-1] if "_" in comment else "N/A"
            vol_per_atom = struct.volume / max(1, struct.num_atoms)

            lines.append(
                f"  #{rank:<4d} | {epa:<12.5f} | {rel_e:<14.2f} | {hits:<6d} | {grp_name:<16} | {vol_per_atom:<16.2f}"
            )

        lines.append(sep_double)
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        sys.stdout.write(f">>> [CrystorResult] Thermodynamic summary saved to: '{out_path}'\n")
        sys.stdout.flush()
        return out_path


__all__ = ["CrystorResult"]