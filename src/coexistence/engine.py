"""Prepare independent two-phase slabs and run normal-pressure production MD."""

from pathlib import Path

import numpy as np

from canvas.coexistence.analysis import measure_velocity, melting_bracket
from canvas.coexistence.schema import resolve_coexistence_params
from canvas.io.checkpoint import (
    atomic_dump_json,
    calculation_identity,
    load_checkpoint,
    validate_checkpoint_identity,
)
from canvas.md.barostat import strain_basis
from canvas.md.base import copy_md_structure
from canvas.md.engine import MDEngine
from canvas.md.initialization import thermalize_velocities
from canvas.md.npt import IsotropicMTKNPT
from canvas.md.nvt import LangevinNVT
from canvas.md.ordering import compute_crystallinity


class PhasePreparationError(ValueError):
    """The sampled configuration did not contain the requested phase cores."""


class _PinnedLangevin(LangevinNVT):
    """Langevin preparation with the crystal half held during the force substep."""

    def __init__(self, structure, potential, dt, temperature, pinned, seed):
        self.pinned = pinned
        self.anchors = structure.cartesian_coords[pinned].copy()
        super().__init__(structure, potential, dt, temperature, .01, False, seed)
        self.velocities[pinned] = 0.

    def compute_forces(self):
        self.positions[self.pinned] = self.anchors
        self.velocities[self.pinned] = 0.
        state = super().compute_forces()
        self.forces[self.pinned] = 0.
        return state


def _configuration(integrator):
    structure = copy_md_structure(integrator.structure)
    structure.lattice = integrator.cell.copy()
    structure.cartesian_coords = integrator.positions.copy()
    structure.velocities = integrator.velocities.copy()
    return structure


def prepare_slab(structure, potential, params, temperature, seed):
    """Return a prepared slab and the phase-purity diagnostic before release."""
    slab = copy_md_structure(structure)
    dt, taut, taup = (params[key] for key in ("timestep_fs", "taut_fs", "taup_fs"))
    pressure = params["target_pressure"]
    start_seed, melt_seed, cool_seed, release_seed = seed.spawn(4)
    thermalize_velocities(slab, temperature, seed=start_seed)
    if params["solid_equil_steps"]:
        solid = IsotropicMTKNPT(slab, potential, dt, temperature, pressure, taut, taup)
        solid.run(params["solid_equil_steps"])
        slab = _configuration(solid)

    fractional = slab.frac_coords[:, 2] % 1
    pinned = fractional < .5
    if not pinned.any() or pinned.all():
        raise ValueError("The crystal must fill both halves of the slab.")

    def purity(candidate):
        coords = candidate.cartesian_coords[None]
        labels = compute_crystallinity(
            coords, candidate.lattice[None], params["site_cutoff"],
        )["solid_like"][0]
        z = candidate.frac_coords[:, 2] % 1
        cores = ((z > .125) & (z < .375), (z > .625) & (z < .875))
        return [float(labels[core].mean()) if core.any() else None for core in cores]

    initial_purity = purity(slab)
    cut = params["profile_level"]
    if any(value is None or value <= cut for value in initial_purity):
        raise PhasePreparationError(
            f"The starting solid is unstable or unclassified: {initial_purity}",
        )
    hot_purity = None
    for bath, steps, stage_seed in (
        (params["melting_prepare_temperature_k"], params["melt_steps"], melt_seed),
        (temperature, params["cool_steps"], cool_seed),
    ):
        if steps:
            integrator = _PinnedLangevin(slab, potential, dt, bath, pinned, stage_seed)
            integrator.run(steps)
            slab = _configuration(integrator)
            if stage_seed is melt_seed:
                hot_purity = purity(slab)
    prepared_purity = purity(slab)
    if any(
        None in phases or not phases[0] > cut > phases[1]
        for phases in (hot_purity, prepared_purity)
    ):
        raise PhasePreparationError(
            f"No two phase cores after preparation: hot={hot_purity}, "
            f"cooled={prepared_purity}",
        )
    thermalize_velocities(slab, temperature, seed=release_seed)
    return slab, {"original_solid": initial_purity, "heated_slab": hot_purity,
                  "prepared_slab": prepared_purity}


def _fit_thermodynamics(md, origin_fs, normal, temperature, options):
    """Check measured production conditions on the velocity fitting interval."""
    times = (np.asarray(md.time_points_fs) - origin_fs) / 1000
    start, end = options["fit_window_ps"]
    mask = (times >= start - 1e-10) & (times <= end + 1e-10)
    pressure = np.asarray(md.pressure_tensors_gpa)
    sampled_temperature = np.asarray(md.temperatures)
    if (times.ndim != 1 or mask.sum() < 2 or times[0] > start + 1e-10
            or times[-1] < end - 1e-10 or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)
            or pressure.shape != (len(times), 3, 3)
            or sampled_temperature.shape != times.shape
            or not np.isfinite(pressure[mask]).all()
            or not np.isfinite(sampled_temperature[mask]).all()):
        return {"thermodynamic_status": "missing_fit_window_thermodynamics"}
    tensor = pressure[mask].mean(axis=0)
    mean_temperature = float(sampled_temperature[mask].mean())
    normal_pressure = float(normal @ tensor @ normal)
    status = "accepted"
    if abs(mean_temperature / temperature - 1) > options["fit_temperature_relative_tolerance"]:
        status = "fit_window_temperature_outside_tolerance"
    elif abs(normal_pressure - options["target_pressure"]) > options["fit_pressure_tolerance_gpa"]:
        status = "fit_window_normal_pressure_outside_tolerance"
    return {
        "thermodynamic_status": status, "fit_thermodynamic_samples": int(mask.sum()),
        "measured_temperature_k": mean_temperature,
        "mean_pressure_tensor_gpa": tensor.tolist(),
        "mean_normal_pressure_gpa": normal_pressure,
    }


def analyze_replica(md, origin_fs, normal, temperature, options):
    """Analyze one live or stored trajectory with resolved coexistence options.

    Times are in fs, positions and row-wise cell vectors in Å. The fit window
    in ps is relative to the start of production. Only a steady, measurable
    velocity at the requested thermodynamic conditions enters the bracket.
    """
    times = np.asarray(md.trajectory_times_fs) - origin_fs
    measured = measure_velocity(
        times, md.trajectory_coords, md.trajectory_cells,
        options["site_cutoff"], options["fit_window_ps"],
        options["profile_bins"], options["profile_level"],
        steady_velocity_tolerance_m_s=options["steady_velocity_tolerance_m_s"],
        steady_velocity_relative_tolerance=options[
            "steady_velocity_relative_tolerance"
        ],
    )
    measured.update(_fit_thermodynamics(md, origin_fs, normal, temperature, options))
    measured["used_for_melting"] = (
        measured["stationarity_status"] == "steady"
        and measured["thermodynamic_status"] == "accepted"
        and measured["velocity_m_s"] is not None
    )
    return measured


def run_coexistence(structure, potential, params=None):
    """Return replica velocities, resolved signs and a melting bracket if available."""
    options = resolve_coexistence_params(params)
    if options["nph_branches"]:
        from canvas.coexistence.analysis import screen_plateaus

        report = screen_plateaus(
            options["nph_branches"], width_k=options["target_width_k"],
            pressure_tolerance_gpa=options["fit_pressure_tolerance_gpa"],
            span_mev_atom=options["nph_span_mev_atom"],
            target_pressure_gpa=options["target_pressure"],
        )
    supplied = params or {}
    if (not all(structure.pbc) or len(set(structure.elements)) != 1
            or structure.num_atoms < 8 or "Vac" in structure.elements):
        raise ValueError("Use a fully periodic one-element crystal slab.")
    if structure.selective_mask is not None and not np.all(structure.selective_mask):
        raise ValueError("Production coexistence requires all atoms to be mobile.")
    strain_basis(structure.lattice, "normal")
    heights = 1 / np.linalg.norm(np.linalg.inv(structure.lattice), axis=0)
    if 2 * options["site_cutoff"] >= min(heights):
        raise ValueError(
            "Each cell repeat height must exceed twice site_cutoff "
            "for unique periodic neighbors in the solid classifier."
        )
    resume = supplied.get("resume_calc", False)
    directory = Path(options["output_directory"]).expanduser()
    if not directory.is_absolute():
        directory = Path(supplied.get("__config_directory__", ".")) / directory
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    analysis_tolerances = {
        key: options[key] for key in (
            "fit_temperature_relative_tolerance", "fit_pressure_tolerance_gpa",
            "steady_velocity_tolerance_m_s", "steady_velocity_relative_tolerance",
        )
    }
    identity = calculation_identity(
        [structure, structure.masses], potential,
        {key: value for key, value in options.items()
         if key not in ("output_directory", "auto_plot")
         and key not in ("refinement_rounds", "target_width_k",
                         "nph_branches", "nph_span_mev_atom")
         and key not in analysis_tolerances},
        "coexistence",
    )
    temperatures = sorted(options["temperature_grid_k"])
    estimates = {temperature: [] for temperature in temperatures}
    results = []
    preparation_log = []
    seeds = iter(np.random.SeedSequence(options["random_seed"]).spawn(
        len(temperatures) * options["replicas"],
    ))
    index = -1
    pending = list(temperatures)
    rounds = 0
    while pending:
        temperature = pending.pop(0)
        index += 1
        for replica in range(options["replicas"]):
            seed = next(seeds)
            tag = f"t{index:03d}_r{replica:03d}"
            replica_identity = dict(
                run=identity, temperature_k=temperature, replica=replica,
                seed_entropy=seed.entropy, spawn_key=list(seed.spawn_key),
            )
            prefix = directory / tag
            prep_path = prefix.with_suffix(".prepared.json")
            path = prefix.with_suffix(".checkpoint.json")
            if resume and prep_path.exists():
                saved = load_checkpoint(prep_path)
                validate_checkpoint_identity(saved, replica_identity)
                slab = copy_md_structure(structure)
                slab.lattice = np.asarray(saved["lattice"])
                slab.frac_coords = np.asarray(saved["fractional_positions"])
                slab.velocities = np.asarray(saved["velocities"])
                purity = saved["purity"]
                preparation_log.extend(saved.get("failed_attempts", []))
            else:
                failure_reason = None
                for attempt in range(options["preparation_retries"] + 1):
                    trial_seed = seed if attempt == 0 else np.random.SeedSequence(
                        seed.entropy, spawn_key=(*seed.spawn_key, 4, attempt)
                    )
                    try:
                        slab, purity = prepare_slab(
                            structure, potential, options, temperature, trial_seed,
                        )
                        break
                    except PhasePreparationError as error:
                        failure_reason = str(error)
                        preparation_log.append(dict(
                            tag=tag, attempt=attempt + 1, reason=failure_reason,
                            spawn_key=list(trial_seed.spawn_key),
                        ))
                else:
                    failure = dict(
                        temperature_k=temperature, replica=replica, velocity_m_s=None,
                        raw_velocity_m_s=None, stationarity_status="insufficient_data",
                        stationarity_reason="phase_preparation_failed",
                        thermodynamic_status="not_measured", used_for_melting=False,
                        stop_reason=failure_reason, valid_frames=0,
                    )
                    atomic_dump_json(failure, prefix.with_suffix(".interfaces.json"))
                    results.append(failure)
                    print(f">>> [Coexistence] {tag}: {failure_reason}", flush=True)
                    continue
                atomic_dump_json({
                    "calculation_identity": replica_identity, "lattice": slab.lattice,
                    "positions": slab.cartesian_coords, "velocities": slab.velocities,
                    "fractional_positions": slab.frac_coords,
                    "purity": purity,
                    "failed_attempts": [r for r in preparation_log if r["tag"] == tag],
                }, prep_path)
            md = MDEngine(slab, potential, dict(
                ensemble_type="npt_mtk", cell_mode="normal", temperature_k=temperature,
                target_pressure=options["target_pressure"],
                timestep_fs=options["timestep_fs"],
                taut_fs=options["taut_fs"], taup_fs=options["taup_fs"],
                equil_steps=options["settle_steps"],
                total_steps=options["production_steps"],
                trajectory_interval=options["trajectory_interval"],
                print_interval=max(1, options["production_steps"] // 5),
                output_prefix=str(prefix), checkpoint_file=str(path),
                checkpoint_interval=options["trajectory_interval"] * 10,
                resume_calc=resume and path.exists(), auto_plot=False,
            )).run()
            origin_fs = options["settle_steps"] * options["timestep_fs"]
            normal = slab.lattice[2] / np.linalg.norm(slab.lattice[2])
            measurement = analyze_replica(md, origin_fs, normal, temperature, options)
            measurement.update(
                temperature_k=temperature, replica=replica, purity=purity,
            )
            atomic_dump_json(measurement, prefix.with_suffix(".interfaces.json"))
            if measurement["used_for_melting"]:
                estimates[temperature].append(measurement["velocity_m_s"])
            results.append({key: measurement[key] for key in (
                "temperature_k", "replica", "velocity_m_s", "raw_velocity_m_s",
                "stop_reason", "valid_frames", "thermodynamic_status",
                "stationarity_status", "stationarity_reason", "used_for_melting",
            )})
        summary = melting_bracket(estimates)
        if not pending and rounds < options["refinement_rounds"]:
            from canvas.coexistence.analysis import next_temperature

            trial = next_temperature(summary, options["target_width_k"],
                                     options["melting_prepare_temperature_k"])
            if trial is not None:
                pending.append(trial)
                estimates[trial] = []
                rounds += 1
                seeds = iter(np.random.SeedSequence(
                    options["random_seed"], spawn_key=(len(temperatures)
                    * options["replicas"] + rounds,)
                ).spawn(options["replicas"]))
    if options["refinement_rounds"]:
        bounds = summary["bracket_k"]
        summary.update(refinement_rounds=rounds, target_width_k=options["target_width_k"],
                       target_reached=bool(bounds and bounds[1]-bounds[0]
                                           <= options["target_width_k"]))
    if options["nph_branches"]:
        bounds = summary["bracket_k"]
        value = report["plateau_k"]
        report["inside_velocity_bracket"] = (
            None if not bounds or value is None else bounds[0] <= value <= bounds[1]
        )
        summary["nph"] = report
    summary["accepted_replicas"] = sum(
        bool(r["used_for_melting"]) for r in results
    )
    summary["rejected_replicas"] = len(results) - summary["accepted_replicas"]
    if summary["bracket_k"]:
        low, high = summary["bracket_k"]
        summary["bracket_width_k"] = high - low
    summary.update(
        preparation_failures=preparation_log,
        replicas=results, target_pressure_gpa=options["target_pressure"],
        **analysis_tolerances,
    )
    atomic_dump_json(summary, directory / "coexistence.json")
    if options["auto_plot"]:
        from canvas.coexistence.plotter import plot_coexistence

        plot_coexistence(summary, directory, supplied)
    return summary
