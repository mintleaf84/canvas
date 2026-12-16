"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.md.thermo
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. Isochoric Heat Capacity (C_V):
   - Computes molar isochoric heat capacity from total energy fluctuations (NVT/NVE ensembles).
2. Isobaric Heat Capacity (C_P):
   - Evaluates molar isobaric heat capacity from thermodynamic enthalpy fluctuations (NPT ensemble).
3. Isothermal Compressibility (kappa_T) & Bulk Modulus (K_T):
   - Evaluates mechanical volume fluctuations to extract compressibility and bulk stiffness.
4. Volumetric Thermal Expansion Coefficient (alpha_P):
   - Evaluates the cross-covariance between cell volume and enthalpy under isobaric conditions.
5. Unified Thermodynamic Telemetry:
   - Single-pass batch evaluation across all ensemble response quantities.

Mathematical & Theoretical Foundations:
========================================
1. Isochoric Molar Heat Capacity (NVT):
       C_V = [ <E_tot^2> - <E_tot>^2 ] / (k_B * T^2 * N_mol)
       Unit: J / (mol * K)

2. Isobaric Molar Heat Capacity (NPT):
       H = E_tot + P * V
       C_P = [ <H^2> - <H>^2 ] / (k_B * T^2 * N_mol)
       Unit: J / (mol * K)

3. Isothermal Compressibility & Bulk Modulus (NPT):
       kappa_T = [ <V^2> - <V>^2 ] / (k_B * T * <V>)
       K_T = 1 / kappa_T
       Unit: GPa^(-1) and GPa

4. Volumetric Thermal Expansion Coefficient (NPT):
       alpha_P = [ <V * H> - <V> * <H> ] / (k_B * T^2 * <V>)
       Unit: 10^-5 K^(-1)

Physical Constants (CODATA 2018):
       k_B = 1.380649 * 10^-23 J/K = 8.617333 * 10^-5 eV/K
       1 eV = 1.602176634 * 10^-19 J
       1 GPa * Angstrom^3 = 10^9 Pa * 10^-30 m^3 = 10^-21 J = 0.006241509 eV
       N_A = 6.02214076 * 10^23 mol^-1
"""

from __future__ import annotations

from typing import Dict, Union
import numpy as np
import warnings

# Physical Constants (CODATA 2018)
KB_EV_PER_K = 8.617333262e-5             # eV / K
KB_J_PER_K = 1.380649e-23                # J / K
EV_TO_JOULE = 1.602176634e-19            # J / eV
ANGSTROM3_TO_M3 = 1.0e-30                # m^3 / Å^3
AVOGADRO = 6.02214076e23                 # mol^-1


def _history(values, name):
    result = np.asarray(values, dtype=float)
    if result.ndim != 1 or not len(result) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite nonempty one-dimensional history.")
    return result


def _positive_temperature(temperature):
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Fluctuation estimators require positive finite temperature.")


def compute_heat_capacity_cv(
    total_energies_ev: np.ndarray,
    temperature_k: float,
    num_atoms: int,
) -> float:
    """Computes isochoric molar heat capacity C_V in J/(mol·K) from energy fluctuations."""
    _positive_temperature(temperature_k)
    if int(num_atoms) != num_atoms or num_atoms < 1:
        raise ValueError("Atom count must be a positive integer.")
    total_energies_ev = _history(total_energies_ev, "Total energy")
    var_e_ev2 = float(np.var(total_energies_ev))
    cv_per_atom_ev_k = var_e_ev2 / (KB_EV_PER_K * (temperature_k**2))
    cv_molar = (cv_per_atom_ev_k / num_atoms) * EV_TO_JOULE * AVOGADRO
    return float(cv_molar)


def compute_heat_capacity_cp(
    enthalpy_ev: np.ndarray,
    temperature_k: float,
    num_atoms: int,
) -> float:
    """Computes isobaric molar heat capacity C_P in J/(mol·K) from enthalpy fluctuations."""
    _positive_temperature(temperature_k)
    if int(num_atoms) != num_atoms or num_atoms < 1:
        raise ValueError("Atom count must be a positive integer.")
    enthalpy_ev = _history(enthalpy_ev, "Enthalpy")
    var_h_ev2 = float(np.var(enthalpy_ev))
    cp_per_atom_ev_k = var_h_ev2 / (KB_EV_PER_K * (temperature_k**2))
    cp_molar = (cp_per_atom_ev_k / num_atoms) * EV_TO_JOULE * AVOGADRO
    return float(cp_molar)


def compute_isothermal_compressibility(
    volumes_angstrom3: np.ndarray,
    temperature_k: float,
) -> float:
    """Computes isothermal compressibility kappa_T in GPa^-1 from volume fluctuations."""
    _positive_temperature(temperature_k)
    volumes_angstrom3 = _history(volumes_angstrom3, "Volume")
    if np.any(volumes_angstrom3 <= 0):
        raise ValueError("Volumes must be positive.")
    var_v = float(np.var(volumes_angstrom3))
    mean_v = float(np.mean(volumes_angstrom3))

    var_v_m6 = var_v * (ANGSTROM3_TO_M3**2)
    mean_v_m3 = mean_v * ANGSTROM3_TO_M3

    kappa_pa_inv = var_v_m6 / (KB_J_PER_K * temperature_k * mean_v_m3)
    kappa_gpa_inv = kappa_pa_inv * 1.0e9
    return float(kappa_gpa_inv)


def compute_thermal_expansion_coefficient(
    volumes_angstrom3: np.ndarray,
    enthalpy_ev: np.ndarray,
    temperature_k: float,
) -> float:
    """Computes volumetric thermal expansion coefficient alpha_P in 10^-5 K^-1."""
    _positive_temperature(temperature_k)
    volumes_angstrom3 = _history(volumes_angstrom3, "Volume")
    enthalpy_ev = _history(enthalpy_ev, "Enthalpy")
    if len(volumes_angstrom3) != len(enthalpy_ev) or np.any(volumes_angstrom3 <= 0):
        raise ValueError("Positive volumes and matching enthalpy samples are required.")
    v_m3 = volumes_angstrom3 * ANGSTROM3_TO_M3
    h_j = enthalpy_ev * EV_TO_JOULE
    cov_vh = float(np.mean((v_m3 - np.mean(v_m3)) * (h_j - np.mean(h_j))))

    mean_v_m3 = float(np.mean(v_m3))
    alpha_p = cov_vh / (KB_J_PER_K * (temperature_k**2) * mean_v_m3)
    return float(alpha_p * 1.0e5)


def extract_thermodynamic_properties(
    temperatures_k: np.ndarray,
    total_energies_ev: np.ndarray,
    volumes_angstrom3: np.ndarray,
    pressures_gpa: np.ndarray,
    num_atoms: int,
    ensemble: str = "npt",
    target_pressure_gpa: float | None = None,
    target_temperature_k: float | None = None,
) -> Dict[str, float]:
    """Extracts all second-order thermodynamic response coefficients in a single pass."""
    from canvas.md.schema import ENSEMBLE_ALIASES
    ens = ENSEMBLE_ALIASES.get(ensemble.lower(), ensemble.lower())
    arrays = [np.asarray(x, dtype=float) for x in
              (temperatures_k, total_energies_ev, volumes_angstrom3)]
    if any(x.ndim != 1 or not len(x) or not np.all(np.isfinite(x)) for x in arrays) or len({len(x) for x in arrays}) != 1:
        raise ValueError("Thermodynamic histories must be finite nonempty 1D arrays of equal length.")
    if num_atoms <= 0 or np.any(arrays[2] <= 0):
        raise ValueError("Positive atom count and volumes are required.")
    mean_t = float(np.mean(arrays[0]))
    results = {"mean_temperature_k": mean_t, "mean_volume_ang3": float(np.mean(arrays[2]))}
    if ens in ("nve", "nph_pr"):
        return results  # Canonical fluctuation estimators do not apply here.
    if "berendsen" in ens:
        warnings.warn("Berendsen dynamics does not sample canonical fluctuations; response coefficients omitted.", UserWarning)
        return results
    temp = mean_t if target_temperature_k is None else float(target_temperature_k)
    if not np.isfinite(temp) or temp <= 0:
        raise ValueError("Positive sampling temperature is required for fluctuation properties.")
    if ens.startswith("nvt"):
        results["cv_molar_j_mol_k"] = compute_heat_capacity_cv(arrays[1], temp, num_atoms)
    elif ens == "npt_mtk":
        if target_pressure_gpa is None or not np.isfinite(target_pressure_gpa):
            raise ValueError("NPT enthalpy fluctuations require the constant target_pressure_gpa.")
        pressure_volume_to_ev = 1e9 * ANGSTROM3_TO_M3 / EV_TO_JOULE
        enthalpy_ev = arrays[1] + float(target_pressure_gpa) * arrays[2] * pressure_volume_to_ev
        results.update({
            "cp_molar_j_mol_k": compute_heat_capacity_cp(enthalpy_ev, temp, num_atoms),
            "isothermal_compressibility_gpa_inv": compute_isothermal_compressibility(arrays[2], temp),
            "thermal_expansion_alpha_p_1e-5_k_inv": compute_thermal_expansion_coefficient(arrays[2], enthalpy_ev, temp),
        })
    else:
        raise ValueError(f"Unknown fluctuation ensemble: {ensemble}")
    return results
