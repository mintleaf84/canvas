"""Shared configuration for potential validation."""

import json
import math
from pathlib import Path

from canvas.io.schema import ParamSpec

TASK_NAME = "validation"
TASK_DESCRIPTION = "Validate interatomic models against labels and physical identities."
TASK_ALIASES = ()
VALIDATION_SPECS = [
    ParamSpec(
        key,
        default,
        type(default),
        section="VALIDATION",
        description=description,
        is_path=key
        in ("output_dir", "reference_file", "property_file", "spectrum_file"),
    )
    for key, default, description in (
        ("output_dir", "validation_results", "Validation output directory."),
        ("reference_file", "none", "Labeled ExtXYZ dataset, optional."),
        ("property_file", "none", "Material references in JSON, YAML, CSV or DAT."),
        ("compare_files", [], "Independent single-file models for property checks."),
        ("compare_types", [], "Potential type for each independent model."),
        ("properties", [], "Static, phonon, scenario and performance checks."),
        ("application", "general", "Select the target property family for ranking."),
        ("frequency_unit", "THz", "Spectrum input unit: THz, GHz, cm^-1 or meV."),
        ("sparse_spectrum", False, "Accept incomplete frequency observations."),
        ("track_branches", False, "Connect modes using eigenvector subspaces."),
        ("task_options", {}, "Scenario settings keyed by native task name."),
        ("replot_only", False, "Regenerate comparison figures from the saved summary."),
        ("reuse_results", False, "Reuse verified completed native stages."),
        ("check_convergence", False, "Run an explicit convergence scan per model."),
        ("convergence_options", {}, "Shared CANVAS convergence scan settings."),
        ("relax_each_model", False, "Relax a fresh copy for each potential."),
        ("compare_heads", [], "Optional dataset heads aligned to compare_files."),
        ("finite_disp", 0.01, "Phonon central displacement in angstrom."),
        ("dos_mesh", [8, 8, 8], "Regular phonon DOS mesh."),
        ("spectrum_file", "none", "Reference fractional q and THz or Phonopy YAML."),
        ("check_accuracy", True, "Compare available labels when a file is provided."),
        ("check_forces", True, "Check Cartesian energy derivatives."),
        ("check_stress", False, "Check six homogeneous strain derivatives."),
        ("check_precision", True, "Enable automatic float32 or custom probes."),
        ("compare_precision", False, "Compare FP32 and FP64 on the same cell."),
        ("force_tol", 0.001, "Target atomic force norm in eV/angstrom."),
        ("energy_tolerance", 1e-5, "Precision budget in eV per atom."),
        ("stress_tolerance", 1e-5, "Stress budget in eV per cubic angstrom."),
        ("frequency_tolerance", 0.05, "Gamma frequency budget in THz."),
        ("stiffness_tolerance", 0.5, "Elastic component budget in GPa."),
        ("force_steps", [], "Additional force probe displacements in angstrom."),
        ("stress_steps", [], "Additional dimensionless stress probe strains."),
        ("check_symmetry", True, "Check translations, rotations and permutations."),
        ("check_elastic", False, "Clamped-ion stiffness by small strains in 3D."),
        ("check_phonon", False, "Gamma frequencies by finite displacement in 3D."),
        ("phonon_supercell", [1, 1, 1], "Positive repeats for Gamma IFCs."),
        ("check_nve", False, "Compare NVE drift at two time steps."),
        ("temperature", 300.0, "Initial kinetic temperature in K."),
        ("time_step", 1.0, "Coarser Verlet time step in fs."),
        ("md_steps", 100, "Number of coarse time steps."),
        ("displacement", 1e-4, "Central difference displacement in angstrom."),
        ("strain_step", 1e-5, "Dimensionless strain increment."),
        ("volume_scales", [], "Optional volume ratios for static EOS checks."),
        ("element_metrics", True, "Resolve force errors by species."),
        ("group_metrics", True, "Resolve errors by config_type."),
        ("committee_files", [], "Additional checkpoints with a common reference."),
        ("committee_types", [], "Optional potential types for added members."),
    )
]


def resolve_validation_params(params=None):
    """Validate finite increments and reference inputs before evaluating."""
    raw = params or {}
    p = {s.name: raw.get(s.name, s.default) for s in VALIDATION_SPECS}
    for spec in VALIDATION_SPECS:
        if spec.type is bool and type(p[spec.name]) is not bool:
            raise ValueError(f"{spec.name} must be true or false")
    if p["replot_only"]:
        return p
    for key in ("properties", "compare_heads"):
        if not isinstance(p[key], (list, tuple)) or not all(
            isinstance(v, str) and v.strip() for v in p[key]
        ):
            raise ValueError(f"{key} requires a list of nonempty strings")
    from .scenarios import TASKS
    from .sources import frequency_factor

    choices = {"eos", "elastic", "phonon", "dos", "performance", *TASKS}
    if p["application"] not in {
        "general",
        "relax",
        "crystor",
        "eos",
        "elastic",
        "phonon",
        *TASKS,
    }:
        raise ValueError("Unknown validation application")
    frequency_factor(p["frequency_unit"])
    for key in ("task_options", "convergence_options"):
        if isinstance(p[key], str):
            p[key] = json.loads(p[key])
        if not isinstance(p[key], dict):
            raise ValueError(f"{key} requires a JSON object")
    from canvas.io.json_config import task_specs

    for task, settings in p["task_options"].items():
        if (
            task not in TASKS
            or task not in p["properties"]
            or not isinstance(settings, dict)
        ):
            raise ValueError(
                f"Select {task} in properties and provide a settings object"
            )
        valid = {
            s.name
            for s in task_specs(task)
            if not s.is_path
            and not s.name.startswith(("output", "checkpoint", "resume", "restart"))
        }
        if task == "md":
            valid.update(("analysis_selection", "rdf_radius_A"))
            valid.discard("analysis_options_file")
            radius = settings.get("rdf_radius_A")
            if radius is not None and (
                type(radius) not in (int, float)
                or not math.isfinite(radius)
                or radius <= 0
            ):
                raise ValueError("rdf_radius_A must be positive and finite")
        if set(settings) - valid:
            raise ValueError(
                f"Unsupported {task} settings: {sorted(set(settings)-valid)}"
            )
    if "md" in p["properties"] and "total_steps" not in p["task_options"].get("md", {}):
        raise ValueError("Provide task_options.md.total_steps explicitly")
    if "gsfe" in p["properties"] and not p["task_options"].get("gsfe", {}).get(
        "path_segments"
    ):
        raise ValueError("Provide task_options.gsfe.path_segments")
    if p["check_convergence"]:
        from canvas.convergence.schema import (
            CONVERGENCE_SPECS,
            resolve_convergence_params,
        )

        scan = p["convergence_options"]
        if (
            not {"scan_task", "scan_parameter", "scan_values", "observable"}
            <= scan.keys()
        ):
            raise ValueError(
                "Specify scan_task, scan_parameter, scan_values and observable"
            )
        if set(scan) - {spec.name for spec in CONVERGENCE_SPECS} or scan.get(
            "compare_precision"
        ):
            raise ValueError("Use canonical single-precision-setting scan options")
        resolve_convergence_params(scan)
    elif p["convergence_options"]:
        raise ValueError("Enable check_convergence to use convergence_options")
    if set(p["properties"]) - choices:
        raise ValueError(f"Choose validation properties from {sorted(choices)}")
    if str(p["spectrum_file"]).lower() in ("none", "", "null"):
        p["spectrum_file"] = None
    elif "phonon" not in p["properties"]:
        raise ValueError("spectrum_file requires phonon in properties")
    elif not Path(p["spectrum_file"]).is_file():
        raise FileNotFoundError(p["spectrum_file"])
    if p["sparse_spectrum"] and not p["spectrum_file"]:
        raise ValueError("sparse_spectrum requires spectrum_file")
    if p["track_branches"] and "phonon" not in p["properties"]:
        raise ValueError("track_branches requires phonon")
    if (
        not isinstance(p["dos_mesh"], (tuple, list))
        or len(p["dos_mesh"]) != 3
        or any(type(n) is not int or n < 2 for n in p["dos_mesh"])
    ):
        raise ValueError("dos_mesh needs three integers >= 2")
    if "elastic" in p["properties"]:
        p["check_elastic"] = True
    if {"phonon", "dos"}.intersection(p["properties"]):
        p["check_phonon"] = True
    if p["compare_precision"]:
        for key in (
            "force_tol",
            "energy_tolerance",
            "stress_tolerance",
            "frequency_tolerance",
            "stiffness_tolerance",
        ):
            value = p[key]
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{key} must be positive and finite")
    for key in ("temperature", "time_step", "md_steps", "displacement", "strain_step"):
        if not math.isfinite(p[key]) or p[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")
    if p["strain_step"] >= 1 or type(p["md_steps"]) is not int:
        raise ValueError("Require strain_step < 1 and integer md_steps")
    for key in (
        "compare_files",
        "compare_types",
        "committee_files",
        "committee_types",
        "volume_scales",
        "force_steps",
        "stress_steps",
        "phonon_supercell",
    ):
        if not isinstance(p[key], (tuple, list)):
            raise ValueError(f"{key} requires a list")
    for key, flag in (
        ("force_steps", "check_forces"),
        ("stress_steps", "check_stress"),
    ):
        steps = p[key]
        if not steps:
            continue
        if not p["check_precision"] or not p[flag]:
            raise ValueError(f"{key} requires check_precision and {flag}")
        if any(
            type(h) not in (int, float) or not math.isfinite(h) or h <= 0 for h in steps
        ):
            raise ValueError(f"{key} requires positive finite steps")
        if key == "stress_steps" and max(steps) >= 1:
            raise ValueError("stress_steps must be below 1")
    if any(
        type(x) not in (float, int) or not math.isfinite(x) or x <= 0
        for x in p["volume_scales"]
    ):
        raise ValueError("volume_scales must be positive finite ratios")
    if any(
        not isinstance(entry, str) or not entry.strip()
        for key in (
            "committee_files",
            "committee_types",
            "compare_files",
            "compare_types",
        )
        for entry in p[key]
    ):
        raise ValueError("Model settings require lists of nonempty strings")
    if p["committee_types"] and len(p["committee_types"]) != len(p["committee_files"]):
        raise ValueError("Provide one committee type per additional file")
    if len(p["compare_types"]) != len(p["compare_files"]):
        raise ValueError("Match compare_types to compare_files one-to-one")
    if p["compare_heads"] and len(p["compare_heads"]) != len(p["compare_files"]):
        raise ValueError("Match compare_heads to compare_files one-to-one")
    if "eos" in p["properties"] and not p["volume_scales"]:
        p["volume_scales"] = [0.94, 0.96, 0.98, 1.0, 1.02, 1.04, 1.06]
    if "eos" in p["properties"] and len(set(p["volume_scales"])) < 5:
        raise ValueError("EOS comparison needs at least five distinct volume scales")
    if p["compare_files"] and p["committee_files"]:
        raise ValueError("Run independent comparisons separately from committees")
    if str(p["property_file"]).lower() in ("none", "", "null"):
        p["property_file"] = None
    elif not Path(p["property_file"]).is_file():
        raise FileNotFoundError(p["property_file"])
    if str(p["reference_file"]).lower() in ("none", "", "null"):
        p["reference_file"] = None
    elif not Path(p["reference_file"]).is_file():
        raise FileNotFoundError(p["reference_file"])
    if len(p["phonon_supercell"]) != 3 or any(
        type(n) is not int or n < 1 for n in p["phonon_supercell"]
    ):
        raise ValueError("phonon_supercell needs three positive integers")
    if {"phonon", "dos"}.intersection(p["properties"]) and min(
        p["phonon_supercell"]
    ) < 2:
        raise ValueError("Dispersion and DOS need phonon_supercell >= 2 on all axes")
    for key in ["finite_disp"] + (["force_tol"] if p["relax_each_model"] else []):
        if type(p[key]) not in (float, int) or not math.isfinite(p[key]) or p[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    from canvas.core.execution import validate_execution_support

    p["inference_batch"] = validate_execution_support(raw, "validation")[
        "inference_batch"
    ]
    if p["inference_batch"] > 1 and not (p["check_accuracy"] and p["reference_file"]):
        raise ValueError(
            "Batched validation requires check_accuracy and reference_file"
        )
    p["auto_plot"] = raw.get("auto_plot", True)
    return p
