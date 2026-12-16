"""Manifest settings for a single mode-I cut."""

from math import isfinite

from canvas.io.schema import ParamSpec

TASK_NAME = "fracture"
TASK_DESCRIPTION = "Cleavage, tensile traction, UBER and Rice-Wang potency"
TASK_ALIASES = ()
MODES = ["cleavage", "interface", "grain_boundary"]


def _field(name, default, description, **kwargs):
    return ParamSpec(
        name,
        default,
        type=type(default),
        section="FRACTURE",
        category="Fracture",
        description=description,
        **kwargs,
    )


FRACTURE_SPECS = [
    _field(
        "fracture_type",
        "cleavage",
        "Bulk cut or prepared planar system.",
        choices=MODES,
    ),
    _field("miller_index", [0, 0, 1], "Plane in the bulk crystal basis."),
    _field("layers", 12, "Bulk cut plane count."),
    _field("termination", 1, "One-based starting plane of a bulk cut."),
    _field("split_after", 0, "Lower plane count. Zero uses the middle gap."),
    _field("layer_gap", 0.3, "Adjacent z spacing threshold in Angstrom."),
    _field("vacuum", 16.0, "Total outer padding in Angstrom."),
    _field("separation_range", [-0.4, 8.0], "Signed shift bounds in Angstrom."),
    _field("separation_step", 0.05, "Maximum spacing in Angstrom."),
    _field("convergence_tol", 0.001, "Tail energy tolerance in J/m²."),
    _field(
        "relax_atoms", False, "Relax internal coordinates at each grip displacement."
    ),
    _field("adaptive_step", False, "Refine unstable relaxed opening increments."),
    _field("fixed_layers", 1, "Number of clamped outer planes on each side."),
    _field("force_tol", 0.001, "Maximum mobile force in eV/Angstrom."),
    _field("max_iters", 500, "Maximum iterations per minimization attempt."),
    _field("dopant", "", "Substitution species for the Rice-Wang comparison."),
    _field(
        "solute_sites", [], "One-based sites in the prepared slab, replaced together."
    ),
    _field("output_prefix", "canvas", "Result file stem.", is_path=True),
]


def resolve_fracture_params(params=None):
    """Normalize shared scan options and check the solute inventory."""
    p = dict(params or {})
    for spec in FRACTURE_SPECS:
        k = spec.name
        raw = p.get(k, spec.default)
        if spec.type is bool:
            if str(raw).strip().lower() not in (
                "true",
                "false",
                ".true.",
                ".false.",
                "yes",
                "no",
                "1",
                "0",
                "t",
                "f",
                "on",
                "off",
            ):
                raise ValueError(f"Invalid {k}")
            p[k] = spec.cast(raw)
            continue
        if raw is None or isinstance(raw, bool):
            raise ValueError(f"Invalid {k}")
        if spec.type is list:
            values = spec.cast(raw)
            if any(isinstance(x, bool) or not isfinite(float(x)) for x in values):
                raise ValueError(f"Invalid {k}")
            value = list(map(float, values))
            if k != "separation_range":
                if not all(x.is_integer() for x in value):
                    raise ValueError(f"Expected integers for {k}")
                value = list(map(int, value))
        elif spec.type in (float, int):
            value = float(raw)
            if not isfinite(value) or value < 0 or (not value and k != "split_after"):
                raise ValueError(f"Invalid {k}")
            if spec.type is int:
                if not value.is_integer():
                    raise ValueError(f"Expected integer {k}")
                value = int(value)
        else:
            value = spec.cast(raw)
        p[k] = value
    if p["fracture_type"] not in MODES:
        raise ValueError(f"Choose fracture_type from {MODES}")
    if p["adaptive_step"] and not p["relax_atoms"]:
        raise ValueError("adaptive_step requires relax_atoms")
    hkl = p["miller_index"]
    if len(hkl) != 3 or not any(hkl):
        raise ValueError("Provide a nonzero Miller vector")
    bounds = p["separation_range"]
    if len(bounds) != 2 or not bounds[0] <= 0 < bounds[1]:
        raise ValueError("The separation range must include zero and tension")
    sites = p["solute_sites"]
    if (
        bool(sites) != bool(p["dopant"])
        or len(set(sites)) != len(sites)
        or any(i < 1 for i in sites)
    ):
        raise ValueError("Provide dopant and distinct positive solute_sites together")
    return p


def generate_template(output_filename="task.in"):
    """Generate a request using the central template writer."""
    from canvas.io.template import generate_template as generate

    return generate(TASK_NAME, output_filename, custom_specs=FRACTURE_SPECS)
