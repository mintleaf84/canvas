"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.sscha.result
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. Structured Data Container for SSCHA Outputs:
   Stores 0 K vs. finite-temperature renormalized force constants (FC2 & FC3),
   self-consistent iteration history, and optional BTE thermal transport results.
2. Serialization & Diagnostic Text Reporting:
   Safely handles attribute resolution for FC2 arrays, dumps NPZ archives,
   and outputs comprehensive text audits.
3. Decoupled Plotting Delegation:
   Delegates visualization rendering to `canvas.sscha.plotter.SSCHAPlotter`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Union
import numpy as np

from canvas.core.structure import Structure
from canvas.io.plot_runtime import configured_plot
from canvas.phonon.force_constants import StrictForceConstants


@dataclass
class SSCHAResult:
    """
    Encapsulates all outputs from a self-consistent harmonic approximation run.
    """

    primitive: Structure
    supercell: Structure
    supercell_matrix: np.ndarray
    temperature_k: float
    converged: bool
    iterations_completed: int

    # Force constant tensors
    fc2_0k_data: StrictForceConstants
    fc2_sscha_data: StrictForceConstants
    fc2_full_sscha: np.ndarray
    ifc3_compact: Optional[np.ndarray] = None

    # Supercell frequency spectra (THz)
    freqs_0k_thz: np.ndarray = field(default_factory=lambda: np.zeros(0))
    freqs_sscha_thz: np.ndarray = field(default_factory=lambda: np.zeros(0))

    # Iteration history tracking
    history_iter: List[int] = field(default_factory=list)
    history_min_freq: List[float] = field(default_factory=list)
    history_max_freq: List[float] = field(default_factory=list)
    history_rms_dfreq: List[float] = field(default_factory=list)
    history_max_mean_force: List[float] = field(default_factory=list)
    history_rms_disp: List[float] = field(default_factory=list)

    # Optional downstream 3-phonon BTE result
    anharmonic_result: Optional[Any] = None

    @staticmethod
    def _extract_fc2_compact(fc_obj: Any) -> Optional[np.ndarray]:
        """Safely extracts compact FC2 array regardless of attribute name."""
        if isinstance(fc_obj, np.ndarray):
            return fc_obj
        for attr in ("ifc", "force_constants", "fc2", "fc", "fc_matrix", "fc2_compact"):
            if hasattr(fc_obj, attr):
                val = getattr(fc_obj, attr)
                if val is not None:
                    return np.asarray(val, dtype=np.float64)
        return None

    def save_fc2_npz(self, filename: Union[str, Path]) -> Path:
        """Saves renormalized compact and full FC2 tensors to compressed NPZ."""
        out = Path(filename)
        fc2_compact = self._extract_fc2_compact(self.fc2_sscha_data)
        fc2_0k_compact = self._extract_fc2_compact(self.fc2_0k_data)

        np.savez_compressed(
            out,
            fc2_compact=fc2_compact,
            fc2_full=self.fc2_full_sscha,
            fc2_0k_compact=fc2_0k_compact,
            temperature_k=self.temperature_k,
            supercell_matrix=self.supercell_matrix,
            freqs_0k_thz=self.freqs_0k_thz,
            freqs_sscha_thz=self.freqs_sscha_thz,
        )
        return out

    def save_ifc3_npz(self, filename: Union[str, Path]) -> Optional[Path]:
        """Saves stochastic finite-temperature compact IFC3 tensor if extracted."""
        if self.ifc3_compact is None:
            return None
        out = Path(filename)
        np.savez_compressed(
            out,
            ifc3=self.ifc3_compact,
            temperature_k=self.temperature_k,
            supercell_matrix=self.supercell_matrix,
        )
        return out

    def save_report(self, filename: Union[str, Path]) -> Path:
        """Generates a formatted diagnostic audit report of the SSCHA calculation."""
        out = Path(filename)
        min_0k = float(np.min(self.freqs_0k_thz)) if len(self.freqs_0k_thz) else 0.0
        min_sc = float(np.min(self.freqs_sscha_thz)) if len(self.freqs_sscha_thz) else 0.0
        max_sc = float(np.max(self.freqs_sscha_thz)) if len(self.freqs_sscha_thz) else 0.0
        n_imag_0k = int(np.sum(self.freqs_0k_thz < -0.05))
        n_imag_sc = int(np.sum(self.freqs_sscha_thz < -0.05))

        lines: List[str] = [
            "=" * 80,
            "             CANVAS SSCHA QUANTUM RENORMALIZATION DIAGNOSTIC REPORT             ",
            "=" * 80,
            f"  System Formula / Comment    : {getattr(self.primitive, 'comment', 'Crystal')}",
            f"  Primitive Cell Atoms        : {self.primitive.num_atoms}",
            f"  Supercell Multiplicity      : {self.supercell.num_atoms} atoms "
            f"({self.supercell_matrix[0]}x{self.supercell_matrix[1]}x{self.supercell_matrix[2]})",
            f"  Target Temperature          : {self.temperature_k:.2f} K",
            f"  Convergence Status          : {'CONVERGED' if self.converged else 'MAX_ITERS_REACHED'} "
            f"({self.iterations_completed} iterations)",
            "-" * 80,
            "                    HARMONIC (0 K) VS. SSCHA (FINITE-T) AUDIT                   ",
            "-" * 80,
            f"  0 K Trial Min Frequency     : {min_0k:12.4f} THz  (Imaginary modes: {n_imag_0k})",
            f"  SSCHA Final Min Frequency   : {min_sc:12.4f} THz  (Imaginary modes: {n_imag_sc})",
            f"  SSCHA Final Max Frequency   : {max_sc:12.4f} THz",
        ]

        if self.ifc3_compact is not None:
            max_phi3 = float(np.max(np.abs(self.ifc3_compact)))
            lines.append(f"  Stochastic Max |Phi_ijk|    : {max_phi3:12.6f} eV/Å³")

        lines.extend(
            [
                "-" * 80,
                "                        SELF-CONSISTENT ITERATION HISTORY                       ",
                "-" * 80,
                "  Iter |  Min Freq (THz) |  Max Freq (THz) |  RMS dFreq (THz) |  RMS Disp (Å)  | Max |<F>| (eV/Å)",
                "-" * 80,
            ]
        )

        for idx in range(len(self.history_iter)):
            lines.append(
                f"  {self.history_iter[idx]:4d} | "
                f"{self.history_min_freq[idx]:15.4f} | "
                f"{self.history_max_freq[idx]:15.4f} | "
                f"{self.history_rms_dfreq[idx]:16.5f} | "
                f"{self.history_rms_disp[idx]:14.5f} | "
                f"{self.history_max_mean_force[idx]:16.4e}"
            )

        transport = self.anharmonic_result
        if transport is not None and len(transport.kappa_tensors):
            lines.extend(
                [
                    "-" * 80,
                    "             SSCHA-RENORMALIZED RTA LATTICE THERMAL CONDUCTIVITY (BTE)          ",
                    "-" * 80,
                    "    Temp (K)   |    kappa_xx    |    kappa_yy    |    kappa_zz    |  kappa_iso (W/mK) ",
                    "-" * 80,
                ]
            )
            for t_val, k_mat in zip(transport.temperatures, transport.kappa_tensors, strict=True):
                k_xx, k_yy, k_zz = float(k_mat[0, 0]), float(k_mat[1, 1]), float(k_mat[2, 2])
                k_iso = (k_xx + k_yy + k_zz) / 3.0
                lines.append(
                    f"  {float(t_val):12.1f} | {k_xx:14.4f} | {k_yy:14.4f} | {k_zz:14.4f} | {k_iso:17.4f}"
                )

        lines.append("=" * 80)
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out

    @configured_plot
    def plot(self, filename: Union[str, Path], dpi: int = 150) -> Path:
        """Delegates 4-panel dashboard rendering to SSCHAPlotter."""
        from canvas.sscha.plotter import SSCHAPlotter

        return SSCHAPlotter.plot(self, filename=filename, dpi=dpi)


__all__ = ["SSCHAResult"]
