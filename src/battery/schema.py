"""Data-only Li/Na insertion and ionic transport settings."""

from math import isfinite

from canvas.io.schema import ParamSpec

TASK_NAME = "battery"
TASK_DESCRIPTION = "Metal-referenced insertion profiles and ionic transport"
TASK_ALIASES = ()
BATTERY_SPECS = [
    ParamSpec(
        key,
        default,
        kind,
        section="BATTERY",
        description=help_text,
        is_path=key == "output_prefix",
    )
    for key, default, kind, help_text in [
        ("working_ion", "", str, "Explicit Li or Na metal reference species."),
        ("metal_energy_ev", None, float, "Bulk metal energy per atom in eV."),
        ("electrons_per_ion", 1, int, "Number of electrons transferred per ion."),
        ("host_mass_g_mol", None, float, "Empty host molar mass per common unit."),
        ("mass_basis", "loaded", str, "Capacity denominator: loaded or host."),
        (
            "insertion_states",
            [],
            list,
            "Common-host states with x, energy_ev and optional volume_a3.",
        ),
        (
            "transport_points",
            [],
            list,
            "Temperature, tracer diffusivity, carrier density and optional collective conductivity.",
        ),
        ("output_prefix", "canvas", str, "Output stem for battery results."),
    ]
]


def finite(value):
    """Exclude flags and non-finite numerical input."""
    return type(value) in (float, int) and isfinite(value)


def resolve_battery_params(params=None):
    """Validate before writing any thermodynamic or transport outputs."""
    p = {s.name: (params or {}).get(s.name, s.default) for s in BATTERY_SPECS}
    states = p["insertion_states"]
    points = p["transport_points"]
    if (
        not isinstance(states, list)
        or not isinstance(points, list)
        or not (points or states)
    ):
        raise ValueError(
            "Supply insertion_states or transport_points as nonempty lists."
        )
    if p["working_ion"] not in ("Li", "Na"):
        raise ValueError("Set working_ion to Li or Na.")
    z = p["electrons_per_ion"]
    if type(z) is not int or z < 1:
        raise ValueError("Use a positive integer electrons_per_ion.")
    if states:
        if not finite(p["metal_energy_ev"]):
            raise ValueError("Supply metal_energy_ev in eV per bulk metal atom.")
        if not finite(p["host_mass_g_mol"]) or p["host_mass_g_mol"] <= 0:
            raise ValueError("Supply a positive host_mass_g_mol per common host unit.")
        if p["mass_basis"] not in ("loaded", "host"):
            raise ValueError("Choose mass_basis = loaded or host.")
        for r in states:
            if (
                not isinstance(r, dict)
                or set(r) - {"x", "energy_ev", "volume_a3"}
                or not finite(r.get("x"))
                or r["x"] < 0
                or not finite(r.get("energy_ev"))
                or (
                    "volume_a3" in r
                    and (not finite(r["volume_a3"]) or r["volume_a3"] <= 0)
                )
            ):
                raise ValueError(
                    "Each state needs x >= 0, energy_ev and optional positive volume_a3."
                )
        if len({"volume_a3" in r for r in states}) != 1:
            raise ValueError("Provide volume_a3 for every state or omit all volumes.")
        xs = {r["x"] for r in states}
        if 0 not in xs or len(xs) < 2:
            raise ValueError(
                "Include the empty host (x=0) and at least one loaded state."
            )
    if points:
        keys = {"temperature_k", "diffusion_cm2_s", "density_a3_inv"}
        for r in points:
            if (
                not isinstance(r, dict)
                or not keys <= set(r)
                or set(r) - keys - {"sigma_charge_s_m"}
                or any(not finite(val) or val <= 0 for val in r.values())
            ):
                raise ValueError(
                    "Use positive temperature_k, diffusion_cm2_s, density_a3_inv and optional sigma_charge_s_m."
                )
        if len({r["temperature_k"] for r in points}) != len(points):
            raise ValueError("Average replicas first. Use distinct temperatures.")
    return p
