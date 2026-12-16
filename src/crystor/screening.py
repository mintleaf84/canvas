"""Retain independent composition results and phase-table inputs."""

from collections import Counter

from canvas.io.checkpoint import atomic_dump_json


def screen(engine, primary):
    """Run additional compositions and archive each completed search."""
    report = dict(pressure_gpa=engine.target_pressure, searches=[], phases=[])
    path = engine.output_directory / f"{engine.output_prefix}_screening.json"
    for index, formula in enumerate(
        [engine.target_formula, *engine.params["additional_formulas"]]
    ):
        directory = engine.output_directory
        result = primary
        if index:
            directory = directory / f"composition_{index:03d}"
            child = type(engine)(
                engine._input_settings,
                potential=engine.potential,
                target_formula=formula,
                additional_formulas=[],
                output_directory=str(directory),
                random_seed=engine.random_seed + index,
            )
            result = child.run()
        report["searches"].append(
            dict(
                formula=formula,
                folder=directory.name,
                retained=result.num_generated,
                failed=result.statistics["failed"],
                seed=result.metadata["random_seed"],
            )
        )
        if result.statistics["quenched"] and result.dimension == "3D":
            for rank, s in enumerate(result.structures, 1):
                report["phases"].append(
                    dict(
                        name=f"{formula}_{rank}",
                        composition=dict(Counter(s.elements)),
                        energy_ev=s.info["energy_per_atom"] * s.num_atoms,
                        volume_a3=s.volume,
                    )
                )
        atomic_dump_json(report, path)
    phases = report["phases"]
    if phases:
        from canvas.phase import phase_diagram

        elements = set().union(*(row["composition"] for row in phases))
        pure = {next(iter(row["composition"])) for row in phases
                if len(row["composition"]) == 1}
        report["missing_references"] = sorted(elements - pure)
        if pure == elements:
            report["hull"] = phase_diagram(phases, engine.target_pressure)
        atomic_dump_json(report, path)
    return report
