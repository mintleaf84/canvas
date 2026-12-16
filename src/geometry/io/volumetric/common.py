"""Shared finite token parsing and explicit field unit conversion."""

import numpy as np

BOHR = 0.529177210903


def numbers(text):
    """Function: Parse all finite real tokens, including Fortran exponents.
    Args: text: Numeric records. Returns: Float64 array. Usage: numbers('1D0').
    """
    try:
        values = np.array(
            [float(t.replace("D", "E").replace("d", "e")) for t in text.split()]
        )
    except ValueError as exc:
        raise ValueError("Invalid numeric field record.") from exc
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite field record.")
    return values


def canonical(values, quantity, unit):
    """Function: Convert explicitly declared values independently of lengths.
    Args: values, quantity, unit: Source scalar description.
    Returns: Values and canonical unit. Usage: canonical(a,'elf','dimensionless').
    """
    density_units = {
        "electron/bohr^3": "electron/angstrom^3",
        "e/bohr^3": "e/angstrom^3",
        "mu_B/bohr^3": "mu_B/angstrom^3",
    }
    if unit in density_units:
        if quantity not in (
            "electron_density",
            "charge_density",
            "density_difference",
            "magnetization_density",
            "scalar_unknown",  # Known dimensions do not determine component semantics.
        ):
            raise ValueError("Density units require a density quantity.")
        return values / BOHR**3, density_units[unit]
    if quantity == "potential_energy" and unit in ("hartree", "Ry"):
        return (
            values * (27.211386245988 if unit == "hartree" else 13.605693122994),
            "eV",
        )
    return values, unit


def format_values(values):
    """Function: Serialize real scalars at float64 precision.
    Args: values: Flat array. Returns: Text. Usage: format_values(a.ravel()).
    """
    return "\n".join(
        " ".join(f"{v:.17E}" for v in values[i : i + 6])
        for i in range(0, len(values), 6)
    )
