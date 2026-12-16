"""Composition and energy inputs for phase stability."""

import math

from canvas.io.schema import ParamSpec

TASK_NAME = "phase"
TASK_DESCRIPTION = "Formation enthalpies, competing phases and decomposition"
TASK_ALIASES = ()
PHASE_SPECS = [
    ParamSpec(
        "solution_ev_atom",
        [],
        list,
        section="PHASE",
        description="Binary solution interaction [L0] or [L0, L1] in eV/atom.",
    ),
    ParamSpec(
        "solute_fractions",
        [],
        list,
        section="PHASE",
        description="Overall solute fractions between zero and one.",
    ),
    ParamSpec(
        "thermal_phases",
        [],
        list,
        section="PHASE",
        description="Per-phase F(T,V) matrices in eV per cell.",
    ),
    ParamSpec(
        "temperatures_k",
        [],
        list,
        section="PHASE",
        description="Common increasing temperatures for thermal_phases.",
    ),
    ParamSpec(
        "target_composition",
        [],
        list,
        section="PHASE",
        description="Optional list with one overall composition mapping.",
    ),
    ParamSpec(
        "pressure_grid_gpa",
        [],
        list,
        section="PHASE",
        description="Additional fixed-volume enthalpy comparisons in GPa.",
    ),
    ParamSpec(
        "metastable_limit_ev_atom",
        0.05,
        float,
        section="PHASE",
        description="Upper hull distance for the metastable shortlist.",
    ),
    ParamSpec(
        "phases",
        [],
        list,
        section="PHASE",
        description="Entries with name, composition, energy_ev and optional volume_a3.",
    ),
    ParamSpec(
        "pressure_gpa",
        0.0,
        float,
        section="PHASE",
        description="Common pressure in GPa for H=E+PV.",
    ),
    ParamSpec(
        "output_prefix",
        "canvas",
        str,
        section="PHASE",
        is_path=True,
        description="Path stem of phase results.",
    ),
]


def resolve_phase_params(params=None):
    """Require a consistent set of explicitly normalized formula entries."""
    p = {s.name: (params or {}).get(s.name, s.default) for s in PHASE_SPECS}
    if isinstance(p["pressure_gpa"], bool) or not math.isfinite(p["pressure_gpa"]):
        raise ValueError("pressure_gpa must be finite.")
    grid = p["pressure_grid_gpa"]
    limit = p["metastable_limit_ev_atom"]
    if (
        not isinstance(grid, list)
        or any(type(x) not in (int, float) or not math.isfinite(x) for x in grid)
        or len(set(grid)) != len(grid)
    ):
        raise ValueError("Provide finite, distinct pressure_grid_gpa values.")
    if type(limit) not in (float, int) or not math.isfinite(limit) or limit < 0:
        raise ValueError("Expected nonnegative metastable_limit_ev_atom.")
    if p["solution_ev_atom"] or p["solute_fractions"]:
        if (
            p["phases"]
            or p["thermal_phases"]
            or grid
            or p["target_composition"]
            or p["pressure_gpa"]
        ):
            raise ValueError("Use solution parameters separately from phase tables.")
        from canvas.phase.solution import solution_inputs

        solution_inputs(p)
        return p
    if p["thermal_phases"] or p["temperatures_k"] or p["target_composition"]:
        from canvas.phase.equilibrium import prepare

        prepare(p)
        return p
    if not isinstance(p["phases"], list) or not p["phases"]:
        raise ValueError("Supply phases with elemental references and energies.")
    names = set()
    for entry in p["phases"]:
        if not isinstance(entry, dict) or set(entry) - {
            "name",
            "composition",
            "energy_ev",
            "volume_a3",
        }:
            raise ValueError("Invalid phase keys.")
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("Phase names must be unique nonempty strings.")
        names.add(name)
        comp = entry.get("composition")
        if (
            not isinstance(comp, dict)
            or not comp
            or any(
                not isinstance(k, str) or not k.strip() or type(v) is not int or v <= 0
                for k, v in comp.items()
            )
        ):
            raise ValueError(f"{name} requires positive integer composition counts.")
        for key in ("energy_ev", "volume_a3"):
            if (
                key == "volume_a3"
                and not (p["pressure_gpa"] or any(grid))
                and key not in entry
            ):
                continue
            value = entry.get(key)
            if (
                not isinstance(value, (float, int))
                or isinstance(value, bool)
                or not math.isfinite(value)
            ):
                raise ValueError(f"{name} requires finite {key}.")
            if key == "volume_a3" and value <= 0:
                raise ValueError("Volume must be positive.")
    missing = set().union(*(r["composition"] for r in p["phases"])) - {
        next(iter(r["composition"])) for r in p["phases"] if len(r["composition"]) == 1
    }
    if missing:
        raise ValueError(f"Missing elemental references: {sorted(missing)}")
    return p
