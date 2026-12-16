"""Physical settings for coherent planar interfaces and grain boundaries."""

from math import isfinite

from canvas.io.schema import ParamSpec

TASK_NAME = "interface"
TASK_DESCRIPTION = "Coherent lattice matching, adhesion and periodic interface energies"
TASK_ALIASES = ()
MODES = ["adhesion", "formation", "grain_boundary"]


def _field(name, default, description, **kwargs):
    return ParamSpec(
        name,
        default,
        type=type(default),
        section="INTERFACE",
        category="Interface",
        description=description,
        **kwargs,
    )


INTERFACE_SPECS = [
    _field(
        "interface_type",
        "adhesion",
        "Energy convention and boundary conditions.",
        choices=MODES,
    ),
    _field("upper_structure", "", "Upper bulk or sheet file.", is_path=True),
    _field("lower_miller", [0, 0, 1], "Lower bulk Miller plane."),
    _field("upper_miller", [0, 0, 1], "Upper bulk Miller plane."),
    _field("lower_layers", 8, "Occupied lower atomic planes."),
    _field("upper_layers", 8, "Occupied upper atomic planes."),
    _field("lower_cut", 1, "One-based lower start plane."),
    _field("upper_cut", 1, "One-based upper start plane."),
    _field("twist_angle", 0.0, "Upper rotation about +z in degrees."),
    _field("max_area_multiple", 25, "Maximum area factor on each side."),
    _field("max_strain", 0.04, "Upper principal strain bound as a fraction."),
    _field("gap", 2.0, "Outer-plane gap in Angstrom at each contact."),
    _field("vacuum", 15.0, "Total vacuum in Angstrom for free surfaces."),
    _field("translation", [0.0, 0.0], "Initial fractional shift in the common cell."),
    _field("translation_grid", [1, 1], "Uniform periodic registry grid."),
    _field("relax_atoms", False, "Relax normal coordinates at fixed registry."),
    _field("force_tol", 0.001, "Normal force threshold in eV/Angstrom."),
    _field("max_iters", 300, "Ionic optimization step cap."),
    _field("output_prefix", "canvas", "Result path stem.", is_path=True),
]


def resolve_interface_params(params=None) -> dict:
    """Check integer bounds, registry axes and the declared energy convention."""
    p = dict(params or {})
    for spec in INTERFACE_SPECS:
        key = spec.name
        raw = p.get(key, spec.default)
        if spec.type is bool and str(raw).lower() not in (
            "true",
            "false",
            "t",
            "f",
            ".true.",
            ".false.",
            "on",
            "off",
            "yes",
            "no",
            "0",
            "1",
        ):
            raise ValueError(f"Invalid boolean for {key}")
        if spec.type is int and (isinstance(raw, bool) or not float(raw).is_integer()):
            raise ValueError(f"Expected integer {key}")
        value = spec.cast(raw)
        if spec.type in (float, int):
            if not isfinite(value) or (
                key not in ("twist_angle", "max_strain") and value <= 0
            ):
                raise ValueError(f"Invalid {key}")
        if spec.type is list:
            if len(value) != (3 if key.endswith("miller") else 2) or any(
                isinstance(x, bool) or not isfinite(float(x)) for x in value
            ):
                raise ValueError(f"Invalid components for {key}")
            value = list(map(float, value))
            if key != "translation":
                if not all(x.is_integer() for x in value) or not any(value):
                    raise ValueError(f"Expected nonzero integer vector for {key}")
                value = list(map(int, value))
                if key == "translation_grid" and min(value) < 1:
                    raise ValueError("Use positive grid dimensions")
        p[key] = value
    if not 0 <= p["max_strain"] < 1:
        raise ValueError("max_strain must be a fraction in [0,1)")
    if p["interface_type"] not in MODES:
        raise ValueError(f"Choose interface_type from {MODES}")
    if p["interface_type"] == "grain_boundary":
        if p["upper_structure"]:
            raise ValueError("Both grains use the same input crystal")
    elif not p["upper_structure"] and p.get("upper") is None:
        raise ValueError("Provide upper_structure or a Python upper structure")
    return p


def generate_template(output_filename="task.in"):
    """Write an INI template with the shared parameter registry."""
    from canvas.io.template import generate_template as generate

    return generate(TASK_NAME, output_filename, custom_specs=INTERFACE_SPECS)
