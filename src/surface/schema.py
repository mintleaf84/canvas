"""Parameters shared by the surface engine and the manifest interfaces."""

from math import isfinite

from canvas.defect.schema import reservoirs
from canvas.io.schema import ParamSpec

TASK_NAME = "surface"
TASK_DESCRIPTION = "Slab energies, rigid layer separation and Wulff morphology"
TASK_ALIASES = ()
MODES = [
    "energy",
    "stress",
    "cleavage",
    "exfoliation",
    "binding",
    "wulff",
    "convergence",
]


def _field(name, value, description, **kwargs):
    return ParamSpec(
        name,
        value,
        type=type(value),
        section="SURFACE",
        category="Surface",
        description=description,
        **kwargs,
    )


SURFACE_SPECS = [
    _field("surface_type", "energy", "Surface calculation.", choices=MODES),
    _field("miller_index", [0, 0, 1], "Plane in the supplied bulk basis."),
    _field("layers", 12, "Number of atomic planes in a cut slab."),
    _field("vacuum", 15.0, "Total vacuum width in Angstrom."),
    _field("termination", 0, "Zero selects all unique cuts, otherwise one-based ID."),
    _field("symmetric_only", False, "Require equivalent faces."),
    _field("fixed_layers", 0, "Number of bottom planes held fixed."),
    _field("relax_atoms", True, "Relax cut slabs at fixed lattice."),
    _field("force_tol", 0.001, "Force tolerance in eV/Angstrom."),
    _field("max_iters", 300, "Maximum relaxation iterations."),
    _field("chemical_potentials", "", "Reservoirs in eV/atom, e.g. Na=-1,Cl=-2."),
    _field("layer_gap", 2.5, "Minimum gap between sheets in Angstrom."),
    _field("split_after", 0, "Lower block sheet count, zero for midpoint."),
    _field("separation_range", [-0.3, 10.0], "Rigid shift limits in Angstrom."),
    _field("separation_step", 0.1, "Nominal shift step in Angstrom."),
    _field("max_miller_index", 1, "Maximum absolute Wulff index."),
    _field("layer_counts", [8, 12, 16], "Thickness scan in planes."),
    _field("vacuum_widths", [10.0, 15.0, 20.0], "Periodic vacuum scan in Angstrom."),
    _field("convergence_tol", 0.005, "Last-step energy tolerance in J/m^2."),
    _field("output_prefix", "canvas", "Result path stem.", is_path=True),
]


def resolve_surface_params(params=None) -> dict:
    """Normalize numerical arrays, rejecting ambiguous cuts and invalid scans."""
    p = dict(params or {})
    for spec in SURFACE_SPECS:
        key = spec.name
        raw = p.get(key, spec.default)
        if key == "chemical_potentials":
            p[key] = reservoirs(raw)
            continue
        if spec.type is bool and str(raw).lower() not in (
            "true",
            "false",
            ".true.",
            ".false.",
            "1",
            "0",
            "t",
            "f",
            "yes",
            "no",
            "on",
            "off",
        ):
            raise ValueError(f"Invalid boolean for {key}")
        if spec.type is int and (isinstance(raw, bool) or float(raw) != int(raw)):
            raise ValueError(f"Expected integer {key}")
        value = spec.cast(raw)
        if spec.type in (int, float):
            if (
                not isfinite(value)
                or value < 0
                or (
                    value == 0
                    and key not in ("termination", "fixed_layers", "split_after")
                )
            ):
                raise ValueError(f"Invalid {key}")
        if spec.type is list:
            if any(isinstance(x, bool) or not isfinite(float(x)) for x in value):
                raise ValueError(f"Invalid {key}")
            value = list(map(float, value))
            if key in ("miller_index", "layer_counts"):
                if any(not x.is_integer() for x in value):
                    raise ValueError(f"Expected integers in {key}")
                value = list(map(int, value))
        p[key] = value
    if p["surface_type"] not in MODES:
        raise ValueError(f"Choose surface_type from {MODES}")
    if len(p["miller_index"]) != 3 or not any(p["miller_index"]):
        raise ValueError("Use three nonzero-as-a-set Miller indices")
    for key in ("layer_counts", "vacuum_widths", "separation_range"):
        seq = p[key]
        if len(seq) < 2 or any(x >= y for x, y in zip(seq, seq[1:])):
            raise ValueError(f"Expected increasing {key}")
        if key != "separation_range" and seq[0] <= 0:
            raise ValueError(f"Expected positive {key}")
    if len(p["separation_range"]) != 2:
        raise ValueError("Use two separation limits")
    if not p["separation_range"][0] <= 0 < p["separation_range"][1]:
        raise ValueError("The separation scan must cover zero and positive shifts")
    if p["fixed_layers"] >= p["layers"]:
        raise ValueError("Leave at least one plane mobile")
    if p["fixed_layers"] and p["symmetric_only"]:
        raise ValueError("One-sided constraints break face equivalence")
    if p["surface_type"] == "wulff" and (p["fixed_layers"] or p["termination"]):
        raise ValueError("Wulff requires all cuts and equivalent boundary conditions")
    return p


def generate_template(output_filename="task.in"):
    """Create a schema-driven template."""
    from canvas.io.template import generate_template as generate

    return generate(TASK_NAME, output_filename, custom_specs=SURFACE_SPECS)
