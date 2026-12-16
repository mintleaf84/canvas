"""Structure and potential driven equilibrium calculations."""

from math import isfinite

from canvas.io.schema import ParamSpec

TASK_NAME = "atomistic"
TASK_DESCRIPTION = (
    "TI, enhanced sampling, multistate NVT and relaxed pressure crossings"
)
TASK_ALIASES = ()
ATOMISTIC_SPECS = [
    ParamSpec(
        key,
        default,
        type(default),
        section="ATOMISTIC",
        description=help_text,
        is_path=key == "output_prefix",
    )
    for key, default, help_text in [
        (
            "method",
            "",
            "ti, bias, umbrella, metadynamics, well_tempered, abf, "
            "fep, bar, mbar or pressure.",
        ),
        ("collective_variables", [], "One or two coordinate definitions."),
        ("hill_widths", [], "Gaussian widths in the units of each coordinate."),
        ("hill_height_ev", 0.0, "Positive initial hill height in eV."),
        ("bias_interval", 100, "Production steps between deposits."),
        ("bias_factor", 10.0, "Well-tempered gamma greater than one."),
        ("full_samples", 200, "Count at full ABF compensation per bin."),
        ("state_scales", [], "Positive physical energy factors per state."),
        ("block_size", 1, "Samples per circular bootstrap block."),
        ("bootstrap_replicates", 0, "Multistate resampling count, zero disables."),
        ("temperature_k", 0.0, "Positive bath temperature in K."),
        ("timestep_fs", 1.0, "Langevin step in fs."),
        ("friction_per_fs", 0.01, "Langevin damping rate in inverse fs."),
        ("sampling_seed", 0, "Nonnegative random seed."),
        ("equilibration_steps", 1000, "Discarded steps per state."),
        ("sampling_steps", 5000, "Production steps per state."),
        ("lambda_grid", [], "Increasing coupling values from zero to one."),
        ("spring_ev_a2", 0.0, "Einstein spring in eV per square angstrom."),
        (
            "cv_atoms",
            [],
            "One-based distance pair or angle triplet with central atom second.",
        ),
        ("windows", [], "Rows [center, stiffness] in angstrom or radian units and eV."),
        ("bin_edges", [], "Increasing histogram edges spanning all samples."),
        ("pressure_grid_gpa", [], "Increasing hydrostatic pressures in GPa."),
        (
            "second_phase",
            [],
            "One mapping of lattice, elements and fractional coordinates.",
        ),
        ("force_tol", 1e-5, "Maximum residual force in eV/angstrom."),
        ("stress_tol", 1e-4, "Maximum residual stress in GPa."),
        ("relax_steps", 500, "Maximum relaxation steps per point."),
        ("output_prefix", "canvas", "Path stem for results."),
    ]
]


def resolve_atomistic_params(params=None):
    """Validate numerical controls before loading the trajectory."""
    p = {s.name: (params or {}).get(s.name, s.default) for s in ATOMISTIC_SPECS}
    method = p["method"]
    adaptive = ("metadynamics", "well_tempered", "abf")
    multistate = ("fep", "bar", "mbar")
    if method not in ("ti", "bias", "umbrella", "pressure", *adaptive, *multistate):
        raise ValueError("Unknown atomistic method. See canvas --describe atomistic.")

    def positive(key):
        x = p[key]
        if type(x) not in (int, float) or not isfinite(x) or x <= 0:
            raise ValueError(f"Supply positive finite {key}.")

    def integer(key, minimum):
        if type(p[key]) is not int or p[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}.")

    if method not in ("bias", "pressure"):
        for key in ("temperature_k", "timestep_fs", "friction_per_fs"):
            positive(key)
        integer("sampling_seed", 0)
        integer("equilibration_steps", 0)
        integer("sampling_steps", 1)
    if method == "pressure":
        positive("force_tol")
        positive("stress_tol")
        integer("relax_steps", 1)
        if (
            len(p["second_phase"]) != 1
            or not isinstance(p["second_phase"][0], dict)
            or set(p["second_phase"][0]) != {"lattice", "elements", "frac_coords"}
        ):
            raise ValueError(
                "Supply second_phase = [{lattice, elements, frac_coords}]."
            )
    if method == "ti":
        positive("spring_ev_a2")
    specs = p["collective_variables"]
    if specs and (p["cv_atoms"] or method in ("pressure", "ti")):
        raise ValueError(
            "Use collective_variables separately from cv_atoms and TI or pressure."
        )
    if not specs and p["cv_atoms"] and method in (*adaptive, *multistate):
        n = len(p["cv_atoms"])
        if n not in (2, 3, 4):
            raise ValueError("Supply two, three or four CV atoms.")
        specs = [
            dict(
                kind={2: "distance", 3: "angle", 4: "dihedral"}[n], atoms=p["cv_atoms"]
            )
        ]
        p["collective_variables"] = specs
    if len(specs) > 2 or any(not isinstance(x, dict) or "kind" not in x for x in specs):
        raise ValueError("Provide up to two collective_variables with kind.")

    def positive_numbers(xs):
        return isinstance(xs, list) and all(
            type(x) in (int, float) and isfinite(x) and x > 0 for x in xs
        )

    if p["bootstrap_replicates"] and method not in multistate:
        raise ValueError("Use atomistic bootstrap with fep, bar or mbar.")
    if method in adaptive:
        if p["windows"]:
            raise ValueError("Adaptive biases cannot be combined with fixed windows.")
        if not specs:
            raise ValueError(
                "Adaptive sampling requires collective_variables or cv_atoms."
            )
        if method == "abf":
            if len(specs) != 1 or specs[0]["kind"] != "distance":
                raise ValueError("ABF supports one distance with a radial Jacobian.")
            integer("full_samples", 1)
        else:
            positive("hill_height_ev")
            integer("bias_interval", 1)
            if p["sampling_steps"] < p["bias_interval"]:
                raise ValueError("Run at least one hill deposition interval.")
            widths = p["hill_widths"]
            if not positive_numbers(widths) or len(widths) != len(specs):
                raise ValueError("Use one positive hill_widths value per CV.")
            if method == "well_tempered":
                positive("bias_factor")
                if p["bias_factor"] <= 1:
                    raise ValueError("Well-tempered bias_factor must exceed one.")
        return p
    if method in multistate:
        from canvas.free_energy.uncertainty import validate_blocks

        validate_blocks(p)
        if p["bootstrap_replicates"] and p["sampling_steps"] < 2 * p["block_size"]:
            raise ValueError("Increase sampling_steps to cover at least two blocks.")
        scales = p["state_scales"]
        if (
            not positive_numbers(scales)
            or len(scales) < 2
            or (method != "mbar" and len(scales) != 2)
        ):
            raise ValueError("Use two positive state_scales, or at least two for MBAR.")
        if (specs and len(p["windows"]) != len(scales)) or (not specs and p["windows"]):
            raise ValueError("Supply one restraint per state when using CVs.")
        if not specs:
            return p
    if specs:
        rows = p["windows"]
        if (method == "bias" and len(rows) != 1) or (
            method == "umbrella" and len(rows) < 2
        ):
            raise ValueError("Supply one bias or two or more umbrella windows.")
        for row in rows:
            if (
                not isinstance(row, list)
                or len(row) != 2 * len(specs)
                or any(type(x) not in (int, float) or not isfinite(x) for x in row)
                or not positive_numbers(row[1::2])
            ):
                raise ValueError(
                    "Use alternating finite centers and positive stiffnesses."
                )
        return p
    if method in ("bias", "umbrella"):
        indices = p["cv_atoms"]
        if (
            len(indices) not in (2, 3)
            or any(type(i) is not int or i < 1 for i in indices)
            or len(set(indices)) != len(indices)
        ):
            raise ValueError("Supply two or three distinct one-based cv_atoms.")
        windows = p["windows"]
        if (len(windows) != 1 if method == "bias" else len(windows) < 2) or any(
            not isinstance(row, list)
            or len(row) != 2
            or any(type(x) not in (int, float) or not isfinite(x) for x in row)
            or row[1] <= 0
            for row in windows
        ):
            raise ValueError(
                "Use [center, k>0] rows, one for bias or at least two for umbrella."
            )
    if method != "bias":
        key = {
            "pressure": "pressure_grid_gpa",
            "umbrella": "bin_edges",
            "ti": "lambda_grid",
        }[method]
        grid = p[key]
        if (
            len(grid) < 2
            or any(type(x) not in (float, int) or not isfinite(x) for x in grid)
            or any(b <= a for a, b in zip(grid, grid[1:]))
        ):
            raise ValueError(f"Supply at least two finite increasing values in {key}.")
        if method == "ti" and (grid[0] != 0 or grid[-1] != 1):
            raise ValueError("lambda_grid must span 0 to 1.")
    return p
