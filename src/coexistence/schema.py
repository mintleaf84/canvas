"""Configuration shared by the Python, INI and JSON coexistence entry points."""

import math
import operator

from canvas.io.schema import ParamSpec

TASK_NAME = "coexistence"
TASK_ALIASES = ()
TASK_DESCRIPTION = "Direct single-component solid-liquid coexistence"
DEFAULT_STEADY_VELOCITY_TOLERANCE_M_S = 1.0
DEFAULT_STEADY_VELOCITY_RELATIVE_TOLERANCE = 0.25
COEXISTENCE_SPECS = [
    ParamSpec(name=name, default=default, type=kind, section="COEXISTENCE",
              description=description)
    for name, default, kind, description in (
        ("temperature_grid_k", [70., 85., 100.], list, "Production temperatures in K."),
        ("melting_prepare_temperature_k", 160., float, "Half-box melt bath in K."),
        ("target_pressure", 0., float, "Target normal pressure in GPa."),
        ("timestep_fs", 2., float, "Integration timestep in fs."),
        ("taut_fs", 500., float, "Thermostat timescale in fs."),
        ("taup_fs", 1000., float, "Normal barostat timescale in fs."),
        ("solid_equil_steps", 1000, int, "Isotropic pure-solid equilibration steps."),
        ("preparation_retries", 0, int, "Extra independent attempts after a failed phase preparation."),
        ("melt_steps", 1500, int, "Steps heating the mobile half."),
        ("cool_steps", 1000, int, "Steps cooling the unpinned half to the target."),
        ("settle_steps", 500, int, "Normal NPT steps before production."),
        ("production_steps", 5000, int, "Production steps per independent replica."),
        ("trajectory_interval", 25, int, "Sampling stride in steps."),
        ("nph_branches", [], list, "Optional NPH plateau summaries."),
        ("nph_span_mev_atom", 1., float, "Maximum enthalpy span in meV/atom."),
        ("refinement_rounds", 0, int, "Additional adaptive temperature rounds."),
        ("target_width_k", 2., float, "Stop refining at this bracket width."),
        ("replicas", 3, int, "Independent preparations per temperature."),
        ("random_seed", 617, int, "Seed for independent replica streams."),
        ("site_cutoff", 4.5, float, "Nearest-neighbor classifier cutoff in Angstrom."),
        ("profile_bins", 32, int, "Number of periodic bins along the normal."),
        ("profile_level", .5, float, "Solid fraction at the interface crossing."),
        ("auto_plot", True, bool, "Export separate figures for valid results."),
        ("fit_window_ps", [2., 9.], list, "Fixed production fit time window in ps."),
        ("fit_temperature_relative_tolerance", .05, float,
         "Maximum relative deviation of mean temperature in the fit window."),
        ("fit_pressure_tolerance_gpa", .1, float,
         "Maximum deviation of mean normal pressure in the fit window, in GPa."),
        ("steady_velocity_tolerance_m_s", DEFAULT_STEADY_VELOCITY_TOLERANCE_M_S,
         float, "Absolute equivalence margin for per-face slope differences (m/s)."),
        ("steady_velocity_relative_tolerance",
         DEFAULT_STEADY_VELOCITY_RELATIVE_TOLERANCE, float,
         "Relative tolerance based on the absolute full-window speed per face."),
    )
]
COEXISTENCE_SPECS.append(ParamSpec(
    name="output_directory", default="coexistence_output", type=str, is_path=True,
    section="COEXISTENCE", description="Replica checkpoints, trajectories and reports.",
))


def validate_steady_velocity_tolerances(absolute, relative):
    """Validate the absolute and relative per-interface velocity tolerances."""
    if not all(math.isfinite(v) and v >= 0 for v in (absolute, relative)):
        raise ValueError("Steady velocity tolerances must be finite and nonnegative.")
    if absolute == relative == 0:
        raise ValueError("At least one steady velocity tolerance must be positive.")


def resolve_coexistence_params(params=None):
    """Resolve production controls and reject an unobservable fitting window."""
    supplied = params or {}
    values = {}
    for spec in COEXISTENCE_SPECS:
        raw = supplied.get(spec.name, spec.default)
        if isinstance(raw, bool) and spec.type is not bool:
            raise ValueError(f"{spec.name} requires {spec.type.__name__}.")
        if spec.type is int:
            value = int(raw) if isinstance(raw, str) else operator.index(raw)
            values[spec.name] = value
        elif spec.type is float:
            values[spec.name] = float(raw)
        else:
            values[spec.name] = spec.cast(raw)

    for name in ("temperature_grid_k", "fit_window_ps"):
        values[name] = [float(v) for v in values[name]]
    for name in ("timestep_fs", "taut_fs", "taup_fs", "site_cutoff"):
        if not math.isfinite(values[name]) or values[name] <= 0:
            raise ValueError(f"{name} must be finite and positive.")
    for name in ("preparation_retries", "solid_equil_steps", "cool_steps", "settle_steps", "random_seed"):
        if values[name] < 0:
            raise ValueError(f"{name} must be nonnegative.")
    for name in ("melt_steps", "production_steps", "trajectory_interval", "replicas"):
        if values[name] < 1:
            raise ValueError(f"{name} must be positive.")
    if not 0 < values["nph_span_mev_atom"] < math.inf:
        raise ValueError("Require a positive finite NPH enthalpy bound.")
    width = values["target_width_k"]
    if values["refinement_rounds"] < 0 or not math.isfinite(width) or width <= 0:
        raise ValueError("Require nonnegative rounds and positive target_width_k.")
    if values["refinement_rounds"] and values["replicas"] < 3:
        raise ValueError("Adaptive melting needs at least three replicas.")
    temperatures = values["temperature_grid_k"]
    melt_temperature = values["melting_prepare_temperature_k"]
    if (not temperatures or len(set(temperatures)) != len(temperatures)
            or not math.isfinite(melt_temperature)
            or any(not 0 < temp < melt_temperature for temp in temperatures)):
        raise ValueError("Choose distinct production temperatures below preparation.")
    if not math.isfinite(values["target_pressure"]):
        raise ValueError("target_pressure must be finite.")
    for name in ("fit_temperature_relative_tolerance", "fit_pressure_tolerance_gpa"):
        if not math.isfinite(values[name]) or values[name] <= 0:
            raise ValueError(f"{name} must be finite and positive.")
    if not values["fit_temperature_relative_tolerance"] < 1:
        raise ValueError("fit_temperature_relative_tolerance must be less than 1.")
    validate_steady_velocity_tolerances(
        values["steady_velocity_tolerance_m_s"],
        values["steady_velocity_relative_tolerance"],
    )
    if values["profile_bins"] < 12 or not 0 < values["profile_level"] < 1:
        raise ValueError("Use at least 12 bins and a threshold in (0, 1).")
    start, end = values["fit_window_ps"]
    step_ps = values["timestep_fs"] / 1000
    stride = values["trajectory_interval"] * step_ps
    duration = values["production_steps"] * step_ps
    if (not 0 <= start < end <= duration + 1e-10
            or math.floor((end + 1e-10) / stride)
            - math.ceil((start - 1e-10) / stride) < 5):
        raise ValueError("The fit window must contain at least six production samples.")
    return values


def generate_template(output_filename="task.in"):
    """Generate the shared INI or JSON configuration template."""
    from canvas.io.template import generate_template as generate

    return generate(TASK_NAME, output_filename)
