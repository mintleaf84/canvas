"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.tensile.result
Author: CANVAS Core Development Team

ARCHITECTURAL SPECIFICATIONS & CONSTITUTIVE ANALYZER:
=====================================================
1. Multi-Dimensional Stress & Stiffness Normalization:
   - 3D Bulk Continuum   : Stress in GPa, Modulus in GPa, Toughness in MJ/m^3.
   - 2D Sheet/Monolayer  : sigma_2D = sigma_3D * c_vac * 0.1 (N/m), Toughness in J/m^2.
   - 1D Nanowire/Nanotube: F_1D = sigma_3D * A_cross * 0.01 (nN), Toughness in nN.

2. Dual Tensile & Simple Shear Constitutive Diagnostics:
   - Automatically distinguishes normal elongation ('uniaxial', 'biaxial', 'triaxial')
     from simple shear ('shear'), reporting Young's Modulus (E) / Ultimate Tensile
     Strength (UTS) or Shear Modulus (G) / Ideal Shear Strength (tau_max).

3. Cross-Version NumPy Integration Compatibility:
   - Dynamically resolves np.trapezoid (NumPy >= 2.0) and np.trapz (NumPy 1.x)
     for numerical quadrature of the mechanical toughness modulus.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Tuple, Union

import numpy as np

from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA
from canvas.core.structure import ExtXYZWriter, Structure

# Cross-version NumPy trapezoidal integration fallback (NumPy 1.x vs 2.x)
_trapz_func = getattr(np, "trapezoid", getattr(np, "trapz", None))


@dataclass
class TensileResult:
    """
    Container for quasi-static tensile and shear trajectories, mechanical stress-strain
    responses, energetics, and constitutive elastic-plastic metrics.
    """

    engineering_strains: np.ndarray
    true_strains: np.ndarray
    tensile_stresses: np.ndarray
    energies: np.ndarray
    volumes: np.ndarray
    transverse_strains: np.ndarray
    structures: List[Structure] = field(default_factory=list)
    tensile_axis: str = "x"
    tensile_mode: str = "uniaxial"
    relax_transverse: bool = True
    is_2d: bool = False
    c_length: float = 0.0
    unwrap_positions: bool = False
    dimension: int = 3
    cross_section_area: float = 0.0

    def __post_init__(self) -> None:
        """Synchronizes legacy is_2d flag with explicit continuum dimension."""
        if self.is_2d and self.dimension == 3:
            self.dimension = 2
        elif self.dimension == 2 and not self.is_2d:
            self.is_2d = True

    @property
    def is_shear(self) -> bool:
        """Returns True if the deformation mode represents simple shear."""
        return self.tensile_mode.lower() == "shear" or "shear" in self.tensile_axis.lower()

    @property
    def stress_unit(self) -> str:
        """Returns the canonical physical stress unit for the material dimensionality."""
        if self.dimension == 2:
            return "N/m"
        if self.dimension == 1:
            return "nN"
        return "GPa"

    @property
    def tensile_stresses_2d(self) -> np.ndarray:
        """
        Evaluates equivalent 2D in-plane stress:
            sigma_2D = sigma_3D * c * 0.1  (in N/m)
        Preserved for full backward compatibility.
        """
        if not self.is_2d or self.c_length <= 0.0:
            return self.tensile_stresses
        return self.tensile_stresses * self.c_length * 0.1

    @property
    def tensile_stresses_1d(self) -> np.ndarray:
        """
        Evaluates equivalent 1D axial force:
            F_1D = sigma_3D * A_cross * 0.01  (in nN, where A_cross is in Angstrom^2)
        """
        if self.dimension != 1 or self.cross_section_area <= 0.0:
            return self.tensile_stresses
        return self.tensile_stresses * self.cross_section_area * 0.01

    @property
    def dimensional_stresses(self) -> np.ndarray:
        """
        Returns stress array converted to the natural unit of the system dimension:
        - 3D: GPa
        - 2D: N/m
        - 1D: nN
        """
        if self.dimension == 2:
            return self.tensile_stresses_2d
        if self.dimension == 1:
            return self.tensile_stresses_1d
        return self.tensile_stresses

    @property
    def ultimate_tensile_strength(self) -> Tuple[float, float]:
        """
        Identifies peak 3D Cauchy stress (UTS or Ideal Shear Strength in GPa)
        and the corresponding critical strain.
        """
        if len(self.tensile_stresses) == 0:
            return 0.0, 0.0
        max_idx = int(np.argmax(self.tensile_stresses))
        return float(self.tensile_stresses[max_idx]), float(self.engineering_strains[max_idx])

    @property
    def ultimate_dimensional_strength(self) -> Tuple[float, float]:
        """
        Identifies peak stress in the natural dimensional unit (GPa, N/m, or nN)
        and the corresponding critical strain.
        """
        stresses = self.dimensional_stresses
        if len(stresses) == 0:
            return 0.0, 0.0
        max_idx = int(np.argmax(stresses))
        return float(stresses[max_idx]), float(self.engineering_strains[max_idx])

    @property
    def youngs_modulus(self) -> float:
        """
        Calculates 3D elastic modulus (Young's modulus E or Shear modulus G in GPa)
        via linear regression within the small-strain elastic regime (strain <= 0.015).
        """
        if len(self.engineering_strains) < 2:
            return 0.0

        mask = self.engineering_strains <= 0.015
        if np.sum(mask) < 2:
            mask = np.zeros(len(self.engineering_strains), dtype=bool)
            mask[: min(4, len(self.engineering_strains))] = True

        x = self.engineering_strains[mask]
        y = self.tensile_stresses[mask]

        if len(x) < 2 or np.allclose(x, x[0]):
            return 0.0

        slope, _ = np.polyfit(x, y, deg=1)
        return float(max(0.0, slope))

    @property
    def shear_modulus(self) -> float:
        """Alias for youngs_modulus when operating in simple shear mode (in GPa)."""
        return self.youngs_modulus

    @property
    def inplane_stiffness_2d(self) -> float:
        """Calculates 2D in-plane stiffness: C_2D = E_3D * c * 0.1 (N/m)."""
        if not self.is_2d or self.c_length <= 0.0:
            return 0.0
        return self.youngs_modulus * self.c_length * 0.1

    @property
    def axial_stiffness_1d(self) -> float:
        """Calculates 1D axial stiffness: K_1D = E_3D * A_cross * 0.01 (nN)."""
        if self.dimension != 1 or self.cross_section_area <= 0.0:
            return 0.0
        return self.youngs_modulus * self.cross_section_area * 0.01

    @property
    def dimensional_modulus(self) -> float:
        """Returns elastic modulus in the natural unit of the system (GPa, N/m, or nN)."""
        if self.dimension == 2:
            return self.inplane_stiffness_2d
        if self.dimension == 1:
            return self.axial_stiffness_1d
        return self.youngs_modulus

    @property
    def poisson_ratio(self) -> float:
        """Extracts initial small-strain Poisson's ratio from transverse contraction."""
        if self.is_shear or len(self.engineering_strains) < 3 or len(self.transverse_strains) < 3:
            return 0.0

        eps_axial = self.engineering_strains[1:5]
        trans_data = (
            self.transverse_strains[1:5, 0]
            if self.transverse_strains.ndim > 1
            else self.transverse_strains[1:5]
        )

        if len(eps_axial) < 2 or np.allclose(eps_axial, eps_axial[0]):
            return 0.0

        slope, _ = np.polyfit(eps_axial, trans_data, deg=1)
        return float(-slope)

    @property
    def toughness(self) -> float:
        """
        Evaluates mechanical toughness modulus via trapezoidal quadrature:
        - 2D: J/m^2
        - 1D: nN
        - 3D: MJ/m^3 (1 GPa = 1000 MJ/m^3)
        """
        if len(self.engineering_strains) < 2 or _trapz_func is None:
            return 0.0

        if self.dimension == 2:
            return float(_trapz_func(self.tensile_stresses_2d, self.engineering_strains))
        if self.dimension == 1:
            return float(_trapz_func(self.tensile_stresses_1d, self.engineering_strains))

        area_gpa = float(_trapz_func(self.tensile_stresses, self.engineering_strains))
        return area_gpa * 1000.0

    def save_data(self, filename: Union[str, Path] = "tensile_data.dat") -> None:
        """Exports discrete deformation pathway and dimensional stress responses into an ASCII file."""
        filepath = Path(filename).expanduser().resolve()
        if self.dimension == 2:
            stress_col = "Stress_2D(N/m)"
        elif self.dimension == 1:
            stress_col = "Force_1D(nN)"
        else:
            stress_col = "Stress_3D(GPa)"

        stresses_to_print = self.dimensional_stresses

        header = (
            f"# {'Engineering_Strain':<18} {'True_Strain':<16} {stress_col:<18} "
            f"{'Energy(eV)':<18} {'Volume(A^3)':<16} {'Transverse_Strain':<16}"
        )
        lines = [header]

        for i in range(len(self.engineering_strains)):
            trans_1 = (
                self.transverse_strains[i, 0]
                if self.transverse_strains.ndim > 1 and self.transverse_strains.shape[1] > 0
                else (self.transverse_strains[i] if len(self.transverse_strains) > i else 0.0)
            )
            row = (
                f"{self.engineering_strains[i]:18.8e} "
                f"{self.true_strains[i]:16.8e} "
                f"{stresses_to_print[i]:18.8e} "
                f"{self.energies[i]:18.8e} "
                f"{self.volumes[i]:16.8e} "
                f"{float(trans_1):16.8e}"
            )
            lines.append(row)

        filepath.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f">>> [TensileResult] Tabular data saved to: '{filepath}'")

    # Standard six-pack alias conforming to uniform convention
    save_dat = save_data

    def save_report(self, filename: Union[str, Path] = "tensile_report.txt") -> None:
        """Writes an 80-column diagnostic summary report of mechanical properties."""
        filepath = Path(filename).expanduser().resolve()
        uts_val_3d, uts_strain = self.ultimate_tensile_strength
        uts_val_dim, _ = self.ultimate_dimensional_strength
        e_mod_3d = self.youngs_modulus
        nu_val = self.poisson_ratio
        tough = self.toughness

        w = 80
        sep = "=" * w
        sub_sep = "-" * w

        dim_desc = {
            1: "1D Nanowire/Nanotube",
            2: "2D Monolayer/Slab",
            3: "3D Bulk Continuum",
        }.get(self.dimension, "3D Bulk Continuum")

        header_title = (
            "CANVAS QUASI-STATIC SIMPLE SHEAR MECHANICAL REPORT"
            if self.is_shear
            else "CANVAS QUASI-STATIC TENSILE MECHANICAL REPORT"
        )
        mod_label = "Shear Modulus (G_3D)" if self.is_shear else "Young's Modulus (E_3D)"
        strength_label_3d = "Ideal Shear Strength (3D)" if self.is_shear else "Ultimate Strength (UTS_3D)"

        lines = [
            sep,
            f"{header_title:^{w}}",
            sep,
            f"  * Loading Mode / Axis        : {self.tensile_axis.upper()} ({self.tensile_mode.capitalize()})",
            f"  * Material Class             : {dim_desc}",
            f"  * Transverse Relaxation      : {'Active (Poisson Contracted)' if self.relax_transverse else 'Clamped (Locked)'}",
            f"  * Total Evaluated Stages     : {len(self.engineering_strains)}",
            sub_sep,
            f"{'CALCULATED CONSTITUTIVE MECHANICAL PARAMETERS':^{w}}",
            sub_sep,
            f"  * {mod_label:<26} : {e_mod_3d:14.4f} GPa",
            f"  * Poisson's Ratio (nu)       : {nu_val:14.4f}",
        ]

        if self.dimension == 2:
            c2d = self.inplane_stiffness_2d
            stiff_lbl = "2D Shear Stiffness (G_2D)" if self.is_shear else "2D In-plane Stiffness (C)"
            str_lbl = "2D Shear Strength (tau_2D)" if self.is_shear else "Ultimate Strength (UTS_2D)"
            lines.extend([
                f"  * {stiff_lbl:<26} : {c2d:14.4f} N/m",
                f"  * {str_lbl:<26} : {uts_val_dim:14.4f} N/m",
                f"  * {strength_label_3d:<26} : {uts_val_3d:14.4f} GPa",
                f"  * Critical Failure Strain    : {uts_strain * 100.0:14.2f} %",
                f"  * 2D Modulus of Toughness    : {tough:14.4f} J/m²",
            ])
        elif self.dimension == 1:
            k1d = self.axial_stiffness_1d
            lines.extend([
                f"  * 1D Axial Stiffness (K_1D)  : {k1d:14.4f} nN",
                f"  * 1D Breaking Force (F_max)  : {uts_val_dim:14.4f} nN",
                f"  * {strength_label_3d:<26} : {uts_val_3d:14.4f} GPa",
                f"  * Critical Failure Strain    : {uts_strain * 100.0:14.2f} %",
                f"  * 1D Work of Fracture        : {tough:14.4f} nN",
            ])
        else:
            lines.extend([
                f"  * {strength_label_3d:<26} : {uts_val_3d:14.4f} GPa",
                f"  * Critical Failure Strain    : {uts_strain * 100.0:14.2f} %",
                f"  * Modulus of Toughness       : {tough:14.4f} MJ/m³",
            ])

        init_vol = float(self.volumes[0]) if len(self.volumes) > 0 else 0.0
        final_strain = float(self.engineering_strains[-1]) * 100.0 if len(self.engineering_strains) > 0 else 0.0

        lines.extend([
            sub_sep,
            f"  * Initial Cell Volume        : {init_vol:14.4f} Å³",
            f"  * Maximum Applied Strain     : {final_strain:14.2f} %",
            sep,
        ])
        filepath.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f">>> [TensileResult] Summary report saved to: '{filepath}'")

    def save_trajectory(self, filename: Union[str, Path] = "tensile_trajectory.extxyz") -> None:
        """
        Exports the deformation sequence into an Extended XYZ trajectory file
        using the unified CANVAS ExtXYZ serialization backend.
        """
        if not self.structures:
            return

        out_path = Path(filename).expanduser().resolve()
        with ExtXYZWriter(out_path, unwrap_positions=self.unwrap_positions) as writer:
            for index, structure in enumerate(self.structures):
                # A loading-direction stress in GPa is not a full Cauchy tensor
                # in eV/A^3. Preserve it as a named scalar, never as virial.
                writer.write_frame(
                    structure,
                    energy=self.energies[index],
                    extra_properties={
                        "strain": self.engineering_strains[index],
                        "tensile_stress_gpa": self.tensile_stresses[index],
                    },
                )
        print(f">>> [TensileResult] Trajectory saved to: '{out_path}'")

    def plot(self, filename: Union[str, Path] = "tensile_curve.pdf", **kwargs: Any) -> None:
        """Standard uniform visualization entry point delegating to TensilePlotter."""
        from canvas.tensile.plotter import plot_tensile
        plot_tensile(self, filename=filename, **kwargs)


__all__ = ["TensileResult"]
