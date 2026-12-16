"""Settings for site-resolved neutral segregation and vacancy binding."""

from math import isfinite

from canvas.io.schema import ParamSpec

TASK_NAME = "segregation"
TASK_DESCRIPTION = "Site and layer segregation energies and solute-vacancy binding"
TASK_ALIASES = ()


def _field(name, default, description, **options):
    return ParamSpec(
        name,
        default,
        type=type(default),
        section="SEGREGATION",
        category="Segregation",
        description=description,
        **options,
    )


SEGREGATION_SPECS = [
    _field("reference_site", 1, "One-based host site defining zero energy."),
    _field("dopant", "", "Substitution element. Empty selects vacancy segregation."),
    _field("defect_sites", [], "One-based target sites. Empty scans matching hosts."),
    _field("vacancy_site", 0, "Optional fixed vacancy for binding. Zero disables."),
    _field("layer_tol", 0.1, "Maximum plane width in Angstrom."),
    _field("relax_atoms", False, "Relax each configuration at fixed cell."),
    _field("force_tol", 0.001, "Maximum force in eV/Angstrom."),
    _field("max_iters", 300, "Maximum relaxation steps."),
    _field("output_prefix", "canvas", "Result path stem.", is_path=True),
]


def _index(value, minimum=1):
    if isinstance(value, bool) or not str(value).isdigit() or int(value) < minimum:
        raise ValueError(f"Expected an integer >= {minimum}, got {value!r}")
    return int(value)


def resolve_segregation_params(params=None):
    """Reject invalid references and ambiguous pair definitions."""
    p = dict(params or {})
    for spec in SEGREGATION_SPECS:
        key = spec.name
        raw = p.get(key, spec.default)
        if raw is None:
            raise ValueError(f"Missing {key}")
        if spec.type is int:
            value = _index(raw, 0 if key == "vacancy_site" else 1)
        elif spec.type is float:
            value = float(raw)
            if isinstance(raw, bool) or not isfinite(value) or value <= 0:
                raise ValueError(f"Invalid {key}")
        elif spec.type is list:
            value = [_index(i) for i in spec.cast(raw)]
            if len(set(value)) != len(value):
                raise ValueError("Duplicate defect_sites")
        else:
            if spec.type is bool and str(raw).lower() not in (
                "true",
                "false",
                ".true.",
                ".false.",
                "yes",
                "no",
                "t",
                "f",
                "1",
                "0",
                "on",
                "off",
            ):
                raise ValueError(f"Invalid {key}")
            value = spec.cast(raw)
        p[key] = value
    vacancy = p["vacancy_site"]
    if vacancy and (
        not p["dopant"]
        or vacancy in p["defect_sites"]
        or vacancy == p["reference_site"]
    ):
        raise ValueError("Binding needs a dopant and distinct target and vacancy sites")
    return p


def generate_template(output_filename="task.in"):
    """Generate the shared INI template."""
    from canvas.io.template import generate_template as generate

    return generate(TASK_NAME, output_filename, custom_specs=SEGREGATION_SPECS)
