"""Parameters for neutral, fixed-cell point-defect calculations."""

from math import isfinite

from canvas.io.schema import ParamSpec

TASK_NAME = "defect"
TASK_ALIASES = ("defects",)
TASK_DESCRIPTION = "Neutral point defects, formation energies and cluster binding"
KINDS = [
    "vacancy",
    "interstitial",
    "substitution",
    "antisite",
    "divacancy",
    "cluster",
    "frenkel",
    "schottky",
    "dumbbell",
    "migration",
]


def _field(name, default, kind, description, **kwargs):
    return ParamSpec(
        name,
        default,
        type=kind,
        section="DEFECT",
        category="Defects",
        description=description,
        **kwargs,
    )


DEFECT_SPECS = [
    _field("defect_type", "vacancy", str, "Neutral defect family.", choices=KINDS),
    _field("supercell", [1, 1, 1], list, "Positive repeats along a, b and c."),
    _field("element", "", str, "Host species to remove, replace or insert."),
    _field("dopant", "", str, "Incoming species for substitution or antisite."),
    _field("select_atoms", "", str, "One-based supercell site expression."),
    _field("defect_sites", [], list, "Explicit one-based cluster or pair sites."),
    _field(
        "interstitial_site", [], list, "Fractional insertion site in the input cell."
    ),
    _field("dumbbell_axis", [1, 1, 0], list, "Cartesian split direction."),
    _field("split_distance", 1.5, float, "Initial dumbbell separation in Angstrom."),
    _field("pair_cutoff", 0.0, float, "Pair radius in Angstrom. Zero selects nearest."),
    _field("chemical_potentials", "", str, "Reservoirs in eV/atom, e.g. Al=-3.36."),
    _field("symmetry_prec", 1e-5, float, "Site tolerance in Angstrom."),
    _field("relax_atoms", True, bool, "Relax host and defects at fixed lattice."),
    _field("force_tol", 0.001, float, "Maximum force in eV/Angstrom."),
    _field("max_iters", 300, int, "Maximum steps per relaxation or NEB run."),
    _field("image_count", 5, int, "Intermediate images for vacancy migration."),
    _field("neb_force_tol", 0.03, float, "NEB force threshold in eV/Angstrom."),
    _field("stiffness_file", "", str, "Bulk SOEC matrix in GPa.", is_path=True),
    _field("kmc_steps", 0, int, "Single-vacancy KMC jumps per component, zero disables."),
    _field("kmc_seed", 0, int, "Nonnegative random seed for vacancy KMC."),
    _field(
        "attempt_frequency_thz", 0.0, float,
        "Per-hop prefactor in THz. Zero disables rates.",
    ),
    _field("temperature_k", 0.0, float, "Positive temperature for dilute estimates."),
    _field("output_prefix", "canvas", str, "Output prefix.", is_path=True),
]


def reservoirs(value) -> dict:
    """Read a mapping or comma-separated elemental chemical potentials."""
    if isinstance(value, dict):
        return reservoirs(",".join(f"{k}={v}" for k, v in value.items()))
    result = {}
    for item in str(value or "").split(","):
        if not item.strip():
            continue
        key, sep, number = item.partition("=")
        key = key.strip().capitalize()
        if not sep or not key or key in result or not isfinite(float(number)):
            raise ValueError("Use distinct finite chemical_potentials, e.g. Al=-3.36")
        result[key] = float(number)
    return result


def resolve_defect_params(params=None) -> dict:
    """Validate before invoking any potential or optimizer."""
    raw = dict(params or {})
    p = raw.copy()
    for spec in DEFECT_SPECS:
        key = spec.name
        val = raw.get(key, spec.default)
        if key == "chemical_potentials":
            p[key] = reservoirs(val)
            continue
        if val is None:
            val = spec.default
        if spec.type is int and (isinstance(val, bool) or float(val) != int(val)):
            raise ValueError(f"{key} must be an integer")
        if spec.type is bool and str(val).lower() not in (
            "true",
            "false",
            ".true.",
            ".false.",
            "1",
            "0",
            "yes",
            "no",
            "on",
            "off",
            "t",
            "f",
        ):
            raise ValueError(f"Invalid boolean for {key}")
        p[key] = spec.cast(val)
        if spec.type in (int, float):
            allow_zero = key in (
                "temperature_k", "pair_cutoff", "attempt_frequency_thz",
                "kmc_steps", "kmc_seed",
            )
            if not isfinite(p[key]) or p[key] < 0 or (not allow_zero and not p[key]):
                raise ValueError(f"Invalid {key}")
    for key in ("supercell", "defect_sites", "interstitial_site", "dumbbell_axis"):
        if any(isinstance(x, bool) for x in p[key]):
            raise ValueError(f"Boolean components are invalid in {key}")
        numbers = [float(x) for x in p[key]]
        if not all(map(isfinite, numbers)):
            raise ValueError(f"Non-finite {key}")
        if key in ("supercell", "defect_sites"):
            if any(not x.is_integer() or x < 1 for x in numbers):
                raise ValueError(f"{key} requires positive integers")
            numbers = list(map(int, numbers))
        if key != "defect_sites" and len(numbers) != 3:
            if key != "interstitial_site" or numbers:
                raise ValueError(f"{key} requires three components")
        p[key] = numbers
    kind = p["defect_type"] = p["defect_type"].strip().lower()
    if kind not in KINDS:
        raise ValueError(f"Choose defect_type from {KINDS}")
    for key in ("element", "dopant"):
        p[key] = p[key].strip().capitalize()
    if kind in ("substitution", "antisite") and not p["dopant"]:
        raise ValueError(f"{kind} requires dopant")
    if kind == "dumbbell" and not any(p["dumbbell_axis"]):
        raise ValueError("dumbbell_axis cannot be zero")
    sites = p["defect_sites"]
    if len(set(sites)) != len(sites):
        raise ValueError("Repeated defect_sites")
    if kind == "cluster" and len(sites) < 2:
        raise ValueError("A vacancy cluster requires at least two defect_sites")
    if (
        sites
        and kind != "cluster"
        and (kind not in ("migration", "schottky", "divacancy") or len(sites) != 2)
    ):
        raise ValueError("Use defect_sites only for pairs, jumps or a vacancy cluster")
    if p["attempt_frequency_thz"] and (kind != "migration" or not p["temperature_k"]):
        raise ValueError("Hop rates require migration and positive temperature_k.")
    if p["kmc_steps"] and (not p["attempt_frequency_thz"] or sites):
        raise ValueError("KMC needs attempt_frequency_thz and automatic hop enumeration.")
    if kind == "migration" and not p["relax_atoms"]:
        raise ValueError("Migration requires relaxed endpoints")
    if sites and (p["element"] or p["select_atoms"]):
        raise ValueError("Use explicit defect_sites alone, without site filters")
    if p["interstitial_site"] and kind not in ("interstitial", "frenkel"):
        raise ValueError("interstitial_site requires interstitial or frenkel")
    if kind == "interstitial" and p["select_atoms"]:
        raise ValueError("Use interstitial_site to select an insertion position")
    if raw.get("charge", 0) or raw.get("defect_charge", 0):
        raise ValueError("Only neutral defects are supported")
    return p


def generate_template(output_filename="task.in"):
    """Write a template using the shared CANVAS registry."""
    from canvas.io.template import generate_template as generate

    return generate(TASK_NAME, output_filename, custom_specs=DEFECT_SPECS)
