"""Representative CANVAS input, workflow and restart checks with ASE LJ."""

from __future__ import annotations

import json

from ase_potential_cases import begin, metric


def _single_point(structure):
    """Evaluate the ASE branch with the registered physical stress convention."""
    return {
        "energy": structure.get_potential_energy(),
        "forces": structure.get_forces(),
        "stress": structure.get_stress(voigt=False) if any(structure.pbc) else None,
    }


def controller_open(provider, directory):
    """Check the energy/force-only result for an open molecule."""
    structure, calculator = begin(provider, directory, "open-zero")
    try:
        if provider == "ase":
            return _single_point(structure)
        from canvas import CalculateController

        return CalculateController(structure, calculator).run("single_point")
    finally:
        metric(directory, calculator)


def input_formats(provider, directory):
    """Use the identical LJ job through Python, task.in and task.json."""
    structure, calculator = begin(provider, directory, "large-cell")
    names = ("python", "task.in", "task.json")
    if provider == "ase":
        result = _single_point(structure)
        metric(directory, calculator)
        return {name: result for name in names}

    from canvas import CalculateController, write_poscar
    from canvas.io.config import from_config

    write_poscar(structure, directory / "POSCAR")
    settings = {
        "potential_type": "lj", "lj_epsilon": calculator.epsilon,
        "lj_sigma": calculator.sigma, "lj_cutoff": calculator.cutoff,
    }
    system = {"task_type": "relax", "input_structure": "POSCAR"}
    (directory / "task.in").write_text(
        "\n".join(f"{key} = {value}" for key, value in {**system, **settings}.items())
        + "\n"
    )
    (directory / "task.json").write_text(json.dumps({
        "schema_version": "1.0", "system": system, "potential": settings,
    }))
    result = {"python": CalculateController(structure, calculator).run("single_point")}
    for name in names[1:]:
        configured = from_config(str(directory / name))
        result[name] = configured.calculate.run("single_point")
    return result


def workflow_resume(provider, directory):
    """Check persisted workflow reuse plus an independent stationary dynamics oracle."""
    structure, calculator = begin(
        provider, directory, "large-cell", symbols=["Ar"],
        positions=[[0.13, 0.31, 0.43]], masses_amu=[39.95],
        velocity_ang_fs=[[0., 0., 0.]], steps=2,
    )
    if provider == "ase":
        from ase import units
        from ase.md.verlet import VelocityVerlet

        VelocityVerlet(structure, .25 * units.fs).run(2)
        metric(directory, calculator)
        return {"positions": structure.get_positions(), "count": 1, "reused": True}

    from canvas import write_poscar
    from canvas.cli import main
    from canvas.workflow.artifacts import load_artifact
    from canvas.workflow.template import template

    write_poscar(structure, directory / "POSCAR")
    config = template()
    config.update(max_workers=1, cpu_budget=1)
    config["nodes"] = config["nodes"][:2]
    config["outputs"] = {"final_structure": "@nve.final_structure"}
    config["nodes"][1]["parameters"].update(
        total_steps=2, temperature_k=0.0, timestep_fs=.25, fix_com=False,
        zero_angular_momentum=False,
    )
    path = directory / "workflow.json"
    path.write_text(json.dumps(config))
    for flags in (["--validate-only"], [], ["--resume"]):
        if main(["--run", str(path), *flags]) != 0:
            raise RuntimeError(f"CANVAS workflow failed with {flags}")
    state = json.loads((directory / "workflow_output/workflow_state.json").read_text())
    out = load_artifact(directory / "workflow_output/outputs.json")["final_structure"]
    return {"positions": out.cartesian_coords, "count": out.num_atoms,
            "reused": bool(state["nodes"]) and all(
                node["reused"] for node in state["nodes"].values()
            )}


def serial_workers(provider, directory):
    """Compare ordered four-structure LJ forces with both execution paths."""
    geoms = [[1.48, 0.51, .3], [1.60, .52, .3], [1.68, .54, .3], [1.8, .55, .3]]
    base, calculator = begin(provider, directory, "large-cell", displacements=geoms)
    if provider == "ase":
        values = []
        for point in geoms:
            atoms = base.copy()
            atoms.positions[1] = point
            atoms.calc = calculator
            values.append(atoms.get_forces())
        metric(directory, calculator)
        return {"serial": values, "parallel": values}

    from canvas.core.execution import force_evaluator
    from canvas.potentials.lennard_jones import LennardJonesPotential

    structures = []
    for point in geoms:
        structure = base.copy()
        positions = structure.cartesian_coords.copy()
        positions[1] = point
        structure.cartesian_coords = positions
        structures.append(structure)
    model = LennardJonesPotential(epsilon=calculator.epsilon, sigma=calculator.sigma,
                                 cutoff=calculator.cutoff)
    results = {}
    for mode, workers in (("serial", 1), ("parallel", 2)):
        with force_evaluator(model, {"num_workers": workers, "cpu_threads": 1}) as run:
            results[mode] = list(run(structures))
    (directory / "metrics.json").write_text(json.dumps({"force_evaluations": 8}))
    return results


CASES = [
    ("controller_open_single_point", "CalculateController.run(single_point)",
     "ase.LennardJones", "controller-adapter", "energy, forces, absent stress",
     "eV, eV/Å", 1e-10, 1e-8, controller_open),
    ("input_python_ini_json", "from_config; CalculateController.run(single_point)",
     "ase.LennardJones", "input-adapter", "energy, forces, stress across three inputs",
     "eV, eV/Å, eV/Å³", 1e-10, 1e-8, input_formats),
    ("workflow_cli_resume", "canvas.cli.main; WorkflowEngine.run",
     "ase.md.verlet.VelocityVerlet", "ASE physics plus internal resume check",
     "stationary coordinate and committed node reuse", "Å", 1e-12, 1e-10, workflow_resume),
    ("lj_serial_workers", "canvas.core.execution.force_evaluator",
     "ase.LennardJones", "execution-adapter", "ordered forces for serial and 2 workers",
     "eV/Å", 1e-9, 1e-8, serial_workers),
]
