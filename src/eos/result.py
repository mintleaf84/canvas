"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.eos.result
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. Data Container for Equation of State (EOS) Benchmarking:
   - Stores raw volumetric strain datasets (V, E) alongside statistical regression metrics.
   - Encapsulates optimal analytical parameters (V0, E0, B0, B_prime, B_double_prime).
2. Robust Continuous Functional Evaluation:
   - Implements .energy(v) and .pressure(v) methods interfacing directly with
     the analytical model registry for arbitrary continuous evaluation grids.
3. Pixel-Perfect 80-Column Universal Text Serialization:
   - Implements mathematically verified, character-aligned ASCII tabular reporting.
4. Model-Consistent High-Pressure Analytic Predictor:
   - Inverts P_model(V) = P_target via root-finding on its connected stable branch to evaluate volumetric compression ratios V(P)/V0, tangent bulk moduli
     B(P) = -V * dP/dV, and enthalpy H(P) = E(V(P)) + P * V(P).
5. Publication-Ready Visualizations:
   - Delegates directly to EOSPlotter for high-resolution dual-panel E(V) & P(V) figures.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from scipy.optimize import brentq


MODEL_DISPLAY_ALIASES: Dict[str, str] = {
    "poirier_tarantola": "p-tarantola",
    "anton_schmidt": "anton-schmidt",
    "murnaghan": "murnaghan",
    "parabolic": "parabolic",
    "vinet": "vinet",
    "bm3": "bm3",
    "bm4": "bm4",
    "sj": "sj",
}


class EOSResult:
    """
    Encapsulates the fitted analytical parameters, regression metrics, raw data arrays,
    and formatted serialization routines for Equation of State evaluations.
    """

    def __init__(
        self,
        model_name: str,
        e0_ev: float,
        v0_ang3: float,
        b0_gpa: float,
        bp: float,
        raw_volumes: np.ndarray,
        raw_energies: np.ndarray,
        rmse_ev: float,
        r_squared: float,
        fitted_params: Dict[str, float],
        all_models_summary: Dict[str, Dict[str, Any]],
        bpp_gpa_inv: Optional[float] = None,
        pressure_eval_gpa: Optional[Sequence[float]] = None,
    ) -> None:
        self.model_name: str = str(model_name).lower()
        self.e0_ev: float = float(e0_ev)
        self.v0_ang3: float = float(v0_ang3)
        self.b0_gpa: float = float(b0_gpa)
        self.bp: float = float(bp)
        self.bpp_gpa_inv: Optional[float] = float(bpp_gpa_inv) if bpp_gpa_inv is not None else None

        self.raw_volumes: np.ndarray = np.asarray(raw_volumes, dtype=np.float64)
        self.raw_energies: np.ndarray = np.asarray(raw_energies, dtype=np.float64)
        self.rmse_ev: float = float(rmse_ev)
        self.r_squared: float = float(r_squared)
        self.fitted_params: Dict[str, float] = dict(fitted_params)
        self.all_models_summary: Dict[str, Dict[str, Any]] = dict(all_models_summary)

        if pressure_eval_gpa is not None and len(pressure_eval_gpa) > 0:
            self.pressure_eval_gpa: List[float] = [float(p) for p in pressure_eval_gpa]
        else:
            self.pressure_eval_gpa = [0.0, 5.0, 10.0, 20.0, 50.0, 100.0]

        active_meta = self.all_models_summary.get(self.model_name, {})
        self._popt = active_meta.get("popt", None)

    def _model_parameters(self) -> List[float]:
        """Recover parameters without substituting a different EOS model."""
        from canvas.eos.models import EOS_REGISTRY
        if self.model_name not in EOS_REGISTRY:
            raise ValueError(f"Unknown EOS model: {self.model_name}")
        names = EOS_REGISTRY[self.model_name]["param_names"]
        if self._popt is not None:
            if len(self._popt) != len(names):
                raise ValueError(f"Invalid parameter count for {self.model_name}")
            return [float(value) for value in self._popt]
        values = {"E0": self.e0_ev, "B0": self.b0_gpa,
                  "B_prime": self.bp, "V0": self.v0_ang3}
        if self.bpp_gpa_inv is not None:
            values["B_double_prime"] = self.bpp_gpa_inv
        values.update(self.fitted_params)
        missing = [name for name in names if name not in values]
        if missing:
            raise ValueError(f"Missing {self.model_name} parameters: {missing}")
        return [float(values[name]) for name in names]

    @staticmethod
    def _volumes(volumes: Union[float, np.ndarray]) -> np.ndarray:
        array = np.asarray(volumes, dtype=float)
        if not np.all(np.isfinite(array)) or np.any(array <= 0):
            raise ValueError("EOS volumes must be positive and finite")
        return array

    def energy(self, volumes: Union[float, np.ndarray]) -> np.ndarray:
        """Evaluate the selected EOS in eV, using its own fitted parameters."""
        from canvas.eos.models import EOS_REGISTRY
        parameters = self._model_parameters()
        return EOS_REGISTRY[self.model_name]["energy"](self._volumes(volumes), *parameters)

    def pressure(self, volumes: Union[float, np.ndarray]) -> np.ndarray:
        """Evaluate -dE/dV in GPa for the selected EOS."""
        from canvas.eos.models import EOS_REGISTRY
        parameters = self._model_parameters()
        # SJEOS includes c0 in both signatures; other pressures omit E0.
        if self.model_name != "sj":
            parameters = parameters[1:]
        return EOS_REGISTRY[self.model_name]["pressure"](self._volumes(volumes), *parameters)

    def _bulk_modulus(self, volume: float) -> float:
        delta = volume * 1e-5
        derivative = (float(self.pressure(volume+delta)) -
                      float(self.pressure(volume-delta))) / (2*delta)
        return -volume * derivative

    def _invert_pressure_state(
        self, p_target_gpa: float, *, volume_bounds: Optional[Tuple[float, float]] = None,
    ) -> Tuple[float, float, float]:
        """Invert the selected EOS on the stable branch connected to V0.

        Brackets expand in log volume. A spinodal (B=0) terminates the branch;
        unsupported target pressures raise ValueError, never change the model.
        Optional bounds restrict the search to the sampled volume interval.
        """
        from canvas.eos.models import GPA_TO_EV_PER_ANG3
        target = float(p_target_gpa)
        v0 = self.v0_ang3
        if not np.isfinite(target) or not np.isfinite(v0) or v0 <= 0:
            raise ValueError("Pressure and equilibrium volume must be finite (V0 > 0)")
        if volume_bounds is not None:
            lo, hi = volume_bounds
            if not np.isfinite([lo, hi]).all() or not 0 < lo < v0 < hi:
                raise ValueError("Sampled volume bounds must bracket V0")
        initial_bulk = self._bulk_modulus(v0)
        if not np.isfinite(initial_bulk) or initial_bulk <= 0:
            raise ValueError("EOS has no stable branch at V0")
        if target == 0.0 or (volume_bounds is None and abs(target) < 1e-9):
            return v0, initial_bulk, float(self.energy(v0))

        previous_v = v0
        previous_f = float(self.pressure(v0)) - target
        direction = -1.0 if target > 0 else 1.0
        for step in range(1, 561):
            candidate_v = v0 * np.exp(direction * .025 * step)
            at_boundary = False
            if volume_bounds is not None:
                bound = lo if direction < 0 else hi
                at_boundary = direction * (candidate_v - bound) >= 0
                if at_boundary:
                    candidate_v = bound
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                candidate_p = float(self.pressure(candidate_v))
                candidate_bulk = self._bulk_modulus(candidate_v)
            if not np.isfinite(candidate_p) or not np.isfinite(candidate_bulk):
                raise ValueError("EOS evaluation left its finite numerical domain")
            at_spinodal = candidate_bulk <= 0
            if at_spinodal:
                candidate_v = float(brentq(self._bulk_modulus,
                                           min(previous_v, candidate_v), max(previous_v, candidate_v),
                                           xtol=max(v0*1e-12, 1e-14)))
                candidate_p = float(self.pressure(candidate_v))
            candidate_f = candidate_p - target
            if candidate_f == 0 or np.signbit(previous_f) != np.signbit(candidate_f):
                volume = float(brentq(lambda v: float(self.pressure(v))-target,
                                      min(previous_v, candidate_v), max(previous_v, candidate_v),
                                      xtol=max(v0*1e-12, 1e-14), rtol=1e-12))
                bulk = self._bulk_modulus(volume)
                if not np.isfinite(bulk) or bulk <= 0 or (at_spinodal and candidate_f == 0):
                    raise ValueError("Target pressure reaches the mechanical stability limit")
                enthalpy = float(self.energy(volume)) + target*volume*GPA_TO_EV_PER_ANG3
                if not np.isfinite(enthalpy):
                    raise ValueError("EOS enthalpy is non-finite")
                return volume, bulk, enthalpy
            if at_spinodal:
                raise ValueError("Target pressure lies beyond the connected stable branch")
            if at_boundary:
                raise ValueError("Target pressure lies outside sampled volume range")
            previous_v, previous_f = candidate_v, candidate_f
        raise ValueError("No stable pressure root found within V/V0 = exp(+/-14)")

    def summary(self) -> str:
        """
        Constructs a strictly aligned, exact 80-character-wide terminal report.
        """
        total_width = 80
        sep_double = "=" * total_width
        output_lines: List[str] = []

        # =====================================================================
        # Section 1: All-Model Benchmark Leaderboard
        # =====================================================================
        output_lines.append(sep_double)
        output_lines.append(f"{'ALL-MODEL GOODNESS-OF-FIT BENCHMARK LEADERBOARD':^{total_width}}")
        output_lines.append(sep_double)

        lb_widths = [19, 10, 9, 8, 9, 10]
        lb_headers = ["Model", "V0 (Ang^3)", "B0 (GPa)", "B_prime", "R2", "RMSE (eV)"]

        lb_header_str = " | ".join(f"{h:^{w}}" for h, w in zip(lb_headers, lb_widths))
        lb_sep_str = "-+-".join("-" * w for w in lb_widths)

        output_lines.append(lb_header_str)
        output_lines.append(lb_sep_str)

        sorted_model_names = sorted(
            self.all_models_summary.keys(),
            key=lambda key: self.all_models_summary[key]["rmse"],
        )

        for name in sorted_model_names:
            meta = self.all_models_summary[name]
            display_name = MODEL_DISPLAY_ALIASES.get(name, name)
            model_tag = f"*{display_name}" if name == self.model_name else f" {display_name}"

            c_model = f"{model_tag:<{lb_widths[0]}}"
            c_v0 = f"{meta['v0']:^{lb_widths[1]}.3f}"
            c_b0 = f"{meta['b0']:^{lb_widths[2]}.2f}"

            bp_val = meta.get("bp")
            if bp_val is not None:
                c_bp = f"{bp_val:^{lb_widths[3]}.2f}"
            else:
                c_bp = f"{'N/A':^{lb_widths[3]}}"

            c_r2 = f"{meta['r2']:^{lb_widths[4]}.6f}"
            c_rmse = f"{meta['rmse']:^{lb_widths[5]}.4e}"

            row_str = " | ".join([c_model, c_v0, c_b0, c_bp, c_r2, c_rmse])
            output_lines.append(row_str)

        # =====================================================================
        # Section 2: High-Pressure Response Predictions (T = 0 K)
        # =====================================================================
        output_lines.append(sep_double)
        output_lines.append(f"{'HIGH-PRESSURE RESPONSE PREDICTIONS (T = 0 K)':^{total_width}}")
        output_lines.append(sep_double)

        hp_widths = [11, 15, 12, 15, 15]
        hp_headers = ["P (GPa)", "V(P) (Ang^3)", "V / V0", "B(P) (GPa)", "H(P) (eV)"]

        hp_header_str = " | ".join(f"{h:^{w}}" for h, w in zip(hp_headers, hp_widths))
        hp_sep_str = "-+-".join("-" * w for w in hp_widths)

        output_lines.append(hp_header_str)
        output_lines.append(hp_sep_str)

        v0 = self.v0_ang3
        for p_val in self.pressure_eval_gpa:
            try:
                v_p, b_p, h_p = self._invert_pressure_state(p_val)
            except (ValueError, ArithmeticError) as error:
                output_lines.append(f"  P={p_val:g} GPa: N/A ({error})")
                continue
            compression_ratio = v_p / max(v0, 1e-8)

            c_p = f"{p_val:>{hp_widths[0]-2}.1f}  "
            c_vp = f"{v_p:>{hp_widths[1]-2}.4f}  "
            c_ratio = f"{compression_ratio:>{hp_widths[2]-2}.4f}  "
            c_bp = f"{b_p:>{hp_widths[3]-2}.2f}  "
            c_hp = f"{h_p:>{hp_widths[4]-2}.4f}  "

            row_hp_str = " | ".join([c_p, c_vp, c_ratio, c_bp, c_hp])
            output_lines.append(row_hp_str)

        output_lines.append(sep_double)
        return "\n".join(output_lines)

    def save_report(self, filepath: Union[str, Path]) -> None:
        """Writes the formatted 80-column summary string to an ASCII text file."""
        target_path = Path(filepath).expanduser().resolve()
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(self.summary() + "\n", encoding="utf-8")

    def save_dat(self, filepath: Union[str, Path]) -> None:
        """
        Exports raw volumes, raw energies, fitted energies, and cold pressures.
        """
        target_path = Path(filepath).expanduser().resolve()
        target_path.parent.mkdir(parents=True, exist_ok=True)

        e_fit = self.energy(self.raw_volumes)
        p_fit = self.pressure(self.raw_volumes)
        header = (
            f"# Model: {self.model_name.upper()} | V0 = {self.v0_ang3:.4f} A^3 | "
            f"B0 = {self.b0_gpa:.2f} GPa | B' = {self.bp:.2f}\n"
            f"# {'Volume(Ang^3)':>14}  {'Raw_Energy(eV)':>16}  {'Fit_Energy(eV)':>16}  {'Pressure(GPa)':>14}\n"
        )
        data_matrix = np.column_stack([self.raw_volumes, self.raw_energies, e_fit, p_fit])
        with open(target_path, "w", encoding="utf-8") as f:
            f.write(header)
            np.savetxt(f, data_matrix, fmt="  %14.6f  %16.8f  %16.8f  %14.4f")

    def to_dict(self) -> Dict[str, Any]:
        """Serializes the result state into a JSON-compatible native dictionary."""
        return {
            "model_name": self.model_name,
            "e0_ev": self.e0_ev,
            "v0_ang3": self.v0_ang3,
            "b0_gpa": self.b0_gpa,
            "bp": self.bp,
            "bpp_gpa_inv": self.bpp_gpa_inv,
            "rmse_ev": self.rmse_ev,
            "r_squared": self.r_squared,
            "fitted_params": self.fitted_params,
            "all_models_summary": self.all_models_summary,
            "raw_volumes": self.raw_volumes.tolist(),
            "raw_energies": self.raw_energies.tolist(),
        }

    def save_json(self, filepath: Union[str, Path]) -> None:
        """Serializes metadata and parameters to a structured JSON file."""
        target_path = Path(filepath).expanduser().resolve()
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    def plot(self, filepath: Union[str, Path] = "eos_curve.pdf", **kwargs: Any) -> None:
        """
        Delegates diagnostic visualization directly to the dedicated EOSPlotter.
        """
        from canvas.eos.plotter import plot_eos
        plot_eos(self, output_filename=filepath, **kwargs)


__all__ = ["EOSResult", "MODEL_DISPLAY_ALIASES"]