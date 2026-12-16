"""Read unit-labelled scalar references and incomplete phonon observations."""

import csv
import json
import shlex
from pathlib import Path

import numpy as np

from canvas.constants import (
    EV_PER_ANGSTROM_CUBED_TO_GPA,
    HBAR_PLANCK_EV_PER_THZ,
    THZ_TO_CM_MINUS_ONE,
)


def frequency_factor(unit):
    """Convert the supplied frequency or quantum energy to THz."""
    factors = {
        "thz": 1.0,
        "ghz": 0.001,
        "cm-1": 1 / THZ_TO_CM_MINUS_ONE,
        "mev": 0.001 / HBAR_PLANCK_EV_PER_THZ,
    }
    key = unit.lower().replace("^", "").replace("⁻¹", "-1")
    if key not in factors:
        raise ValueError("Use THz, GHz, cm^-1 or meV for frequency_unit")
    return factors[key]


def records(path):
    """Load structured data or a header table with quoted text fields."""
    file = Path(path)
    text = file.read_text(encoding="utf-8-sig")
    ext = file.suffix.lower()
    if ext in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:
            raise ImportError("Install PyYAML to read YAML references") from exc
        return yaml.safe_load(text)
    if ext == ".json" or text.lstrip().startswith(("{", "[")):
        return json.loads(text)
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            if rows or not line.lstrip("# ").startswith(("key", "qx")):
                continue
            line = line.lstrip("# ")
        fields = (
            next(csv.reader([line], skipinitialspace=True))
            if ext == ".csv"
            else shlex.split(line, comments=True)
        )
        rows.append([field.strip() for field in fields])
    if len(rows) < 2 or len(set(rows[0])) != len(rows[0]):
        raise ValueError("Supply a unique header and at least one reference row")
    if any(len(row) != len(rows[0]) for row in rows[1:]):
        raise ValueError("Reference column count differs from header")
    return [{k: v for k, v in zip(rows[0], row) if v} for row in rows[1:]]


def property_data(path):
    """Convert reference, tolerance and optional observed value together."""
    data = records(path)
    if isinstance(data, list):
        data = {"properties": data}
    if not isinstance(data, dict) or not isinstance(data.get("properties", []), list):
        raise ValueError("Expected a properties object or list")
    for row in data.get("properties", []):
        if not isinstance(row, dict):
            raise ValueError("Expected property objects")
        unit = row.pop("unit", None)
        factor = 1.0
        key = str(row.get("key", ""))
        if unit:
            unit = (
                str(unit)
                .lower()
                .replace("å", "a")
                .replace("³", "3")
                .replace("²", "2")
                .replace("^", "")
            )
            if key.endswith("_THz"):
                factor = frequency_factor(unit)
            else:
                conversions = {
                    "_GPa": {
                        "gpa": 1,
                        "mpa": 0.001,
                        "kbar": 0.1,
                        "bar": 1e-4,
                        "ev/a3": EV_PER_ANGSTROM_CUBED_TO_GPA,
                    },
                    "_meV_atom": {"ev/atom": 1000, "mev/atom": 1},
                    "_eV_atom": {"ev/atom": 1, "mev/atom": 0.001},
                    "_eV": {"ev": 1, "mev": 0.001},
                    "_mJ_m2": {"mj/m2": 1, "j/m2": 1000},
                    "_J_m2": {"j/m2": 1, "mj/m2": 0.001},
                    "_A2": {"a2": 1, "nm2": 100},
                    "_A": {"a": 1, "nm": 10, "pm": 0.01},
                    "_A3_atom": {"a3/atom": 1, "nm3/atom": 1000},
                    "_K_inv": {"1/k": 1, "k-1": 1, "micro/k": 1e-6},
                    "_cm2_s": {"cm2/s": 1, "m2/s": 1e4},
                    "_J_mol_atom_K": {"j/mol-atom/k": 1},
                    "_g_cm3": {"g/cm3": 1, "kg/m3": 0.001},
                }
                choices = next(
                    (v for k, v in conversions.items() if key.endswith(k)), {}
                )
                if unit not in choices:
                    raise ValueError(f"Incompatible unit {unit} for {key}")
                factor = choices[unit]
        for field in ("reference", "tolerance", "observed", "coordinate"):
            if field in row:
                if type(row[field]) not in (str, float, int):
                    raise ValueError(f"Invalid {field}")
                row[field] = float(row[field]) * (
                    1 if field == "coordinate" else factor
                )
    return data


def sparse_points(path, unit):
    """Build a path and retain all observations at each consecutive q."""
    values = records(path)
    if isinstance(values, dict):
        values = values.get("points")
    if not isinstance(values, list) or not values:
        raise ValueError("Provide a nonempty list of sparse spectrum points")
    points, groups = [], []
    for row in values:
        required = {"qx", "qy", "qz", "frequency"}
        if (
            not isinstance(row, dict)
            or not required <= row.keys()
            or row.keys() - required - {"branch", "sigma", "unit"}
        ):
            raise ValueError("Expected qx qy qz frequency [branch sigma unit]")
        q = [float(row[k]) for k in ("qx", "qy", "qz")]
        factor = frequency_factor(row.get("unit", unit))
        freq = float(row["frequency"]) * factor
        sigma = float(row.get("sigma", 0)) * factor
        if not np.isfinite([*q, freq, sigma]).all() or sigma < 0:
            raise ValueError("Nonfinite spectrum or negative uncertainty")
        if not points or q != points[-1]:
            points.append(q)
            groups.append([])
        groups[-1].append(
            dict(value=freq, sigma=sigma, branch=str(row.get("branch", "")))
        )
    return np.asarray(points), groups, []
