"""Run stability checks in order on relaxed bulk candidates."""

import json

import numpy as np

from canvas.workflow.artifacts import atomic_write, digest


def evaluate(task, cell, potential, folder, settings):
    """Use the relaxed geometry consistently for the screened properties."""
    from canvas.controller import CalculateController

    folder.mkdir(parents=True, exist_ok=True)
    params = dict(
        output_prefix=str(folder / task),
        auto_plot=False,
        checkpoint_file=str(folder / "checkpoint.json"),
    )
    if task == "soec":
        params.update(auto_relax=False, relax_atoms=False, directional_analysis=False)
    else:
        params.update(
            supercell_matrix=settings["screen_supercell"],
            qpoint_mesh=settings["screen_mesh"],
        )
        if task == "qha":
            params.update(
                _screening_directory=str(folder),
                temp_max=settings["screen_temp_max"],
                temp_step=min(10.0, settings["screen_temp_max"] / 10),
                strain_range=settings["screen_volume_range"],
            )
        if task == "phonon":
            params.update(
                auto_relax=False,
                calculate_dos=False,
                calculate_velocity=False,
                output_fc_file=str(folder / "force_constants.txt"),
                output_phonon_file=str(folder / "phonon_report.txt"),
            )
    result = CalculateController(cell.copy(), potential, params).run(task)
    if task == "soec":
        eigen = np.linalg.eigvalsh(result.stiffness_matrix)
        return dict(
            passed=bool(result.is_stable and min(eigen) > 0),
            minimum_stiffness_gpa=float(min(eigen)),
        )
    if task == "phonon":
        values = np.asarray(result.bands)
        keep = ~np.isnan(result.q_coords_frac).all(axis=1)
        if not keep.any() or not np.isfinite(values[keep]).all():
            raise ValueError("Invalid phonon spectrum.")
        minimum = float(values[keep].min())
        return dict(passed=minimum >= -0.05, minimum_frequency_thz=minimum)
    ok = np.all(
        np.isfinite(result.b_t)
        & (result.b_t > 0)
        & np.isfinite(result.v0_t)
        & (result.v0_t > 0)
    )
    return dict(
        passed=bool(ok),
        temperature_k=result.temperatures.tolist(),
        volume_a3=result.v0_t.tolist(),
        bulk_gpa=result.b_t.tolist(),
    )


def screen_properties(engine, report, structures):
    """Stop a candidate at its first failed check and retain independent results."""
    p = engine.params
    if "hull" not in report or report["status"] != "completed":
        report["status"] = "incomplete_search"
        return
    selected = 0
    rows = {r["name"]: r for r in report["candidates"]}
    root = engine.output_directory / "properties"
    phases = sorted(
        report["hull"]["phases"],
        key=lambda r: (
            0.0 if r["on_hull"] else r["above_hull_ev_atom"],
            r["formation_ev_atom"],
            r["name"],
        ),
    )
    for phase in phases:
        name = phase["name"]
        row = rows[name]
        if (
            not phase["on_hull"]
            and phase["above_hull_ev_atom"] > p["hull_limit_ev_atom"]
        ):
            row["status"] = "above_window"
            continue
        if selected >= p["screen_limit"]:
            row["status"] = "deferred"
            continue
        selected += 1
        checks = row["checks"] = {}
        cell = structures[name]
        row["status"] = "passed"
        for task in p["screen_tasks"]:
            folder = root / name / task
            key = digest(
                [
                    report["model"],
                    report["files"],
                    report["source_hash"],
                    task,
                    cell,
                    p["screen_supercell"],
                    p["screen_mesh"],
                    [p["screen_temp_max"], p["screen_volume_range"]]
                    if task == "qha"
                    else None,
                ]
            )
            path = folder / "check.json"
            try:
                old = (
                    json.loads(path.read_text())
                    if p["resume_search"] and path.is_file()
                    else {}
                )
                if old.get("identity") == key and old.get("digest") == digest(
                    old.get("result")
                ):
                    value = old["result"]
                else:
                    value = evaluate(task, cell, engine.potential, folder, p)
                    atomic_write(
                        path, dict(identity=key, result=value, digest=digest(value))
                    )
                checks[task] = value
                if not value["passed"]:
                    row["status"] = "rejected"
                    break
            except (
                ArithmeticError,
                RuntimeError,
                ValueError,
                OSError,
                ImportError,
            ) as exc:
                checks[task] = dict(error=str(exc))
                row["status"] = "failed"
                report["status"] = "partial"
                break


def write_report(report, path):
    """Write all candidate dispositions to a paginated PDF."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    rows = report["candidates"]
    with PdfPages(path) as pdf:
        for start in range(0, max(len(rows), 1), 22):
            fig = plt.figure(figsize=(9, 10))
            fig.text(
                0.07, 0.93, "CANVAS   /   Bulk screening", size=20, color="#124766"
            )
            fig.text(
                0.07,
                0.89,
                f"{report['status']}   |   {len(rows)} candidates   |   {report['pressure_gpa']} GPa",
            )
            lines = [
                "Candidate                 E (eV/atom)   Hull (meV/atom)    Status"
            ]
            for row in rows[start : start + 22]:
                gap = row.get("above_hull_ev_atom")
                energy = row.get("energy_ev_atom")
                lines.append(
                    f"{row['name'][:23]:24} {energy:12.6f}   "
                    + (f"{1000 * gap:12.3f}" if gap is not None else "           -")
                    + f"       {row['status']}"
                )
            fig.text(
                0.07,
                0.83,
                "\n".join(lines),
                va="top",
                family="monospace",
                linespacing=1.9,
            )
            fig.text(
                0.07,
                0.06,
                "Sampled compositions and requested checks only. See the screening JSON for details.",
            )
            pdf.savefig(fig)
            plt.close(fig)
