"""Compose selected CANVAS tasks and retain their physical coordinates."""

import numpy as np

TASKS = ("defect", "surface", "fracture", "gsfe", "qha", "md")


def run_scenario(task, cell, model, settings, folder):
    """Run a single independent task under the model's output directory."""
    from canvas.controller import CalculateController

    folder.mkdir(exist_ok=True, parents=True)
    options = dict(settings)
    selection = options.pop("analysis_selection", "all")
    radius = options.pop("rdf_radius_A", None)
    options.update(
        output_prefix=str(folder / "task"),
        auto_plot=False,
        checkpoint_file=str(folder / "checkpoint.json"),
        resume_calc=False,
    )
    if task == "md":
        options["analysis_output_dir"] = str(folder / "analysis")
    result = CalculateController(cell.copy(), model, options).run(task)
    curves = {}

    def add(key, axis, x, y):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if (
            not x.size
            or x.ndim != 1
            or x.shape != y.shape
            or not np.isfinite([x, y]).all()
        ):
            raise ValueError(f"Invalid or incomplete {key} series")
        curves[key] = dict(axis=axis, x=x.tolist(), y=y.tolist())

    if task == "defect":
        for key, field in (
            ("formation_eV", "formation_ev"),
            ("binding_eV", "binding_ev"),
        ):
            rows = [
                (i, row[field])
                for i, row in enumerate(result.candidates, 1)
                if row.get(field) is not None
            ]
            if rows:
                add(key, "candidate", *zip(*rows))
    elif task == "surface":
        for key, field in (
            ("surface_J_m2", "gamma_j_m2"),
            ("surface_sum_J_m2", "excess_sum_j_m2"),
        ):
            rows = [
                (i, row[field])
                for i, row in enumerate(result.rows, 1)
                if row.get(field) is not None
            ]
            if rows:
                add(key, "termination", *zip(*rows))
    elif task == "fracture":
        for label, row in result.curves.items():
            add(
                label + "_cleavage_J_m2",
                "opening_A",
                row["shift_a"],
                row["change_j_m2"],
            )
    elif task == "gsfe":
        if result.calc_mode != "path":
            raise ValueError("GSFE comparison requires path_segments")
        xyz = result.disp_cartesian
        distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]
        add("gsfe_mJ_m2", "slip_A", distance, result.gamma_mj_per_m2)
    elif task == "qha":
        for key, values in (
            ("alpha_L_K_inv", result.alpha_l),
            ("alpha_V_K_inv", result.alpha_v),
            ("Cp_J_mol_atom_K", result.cp / result.num_prim),
            ("Cv_J_mol_atom_K", result.cv / result.num_prim),
            ("B_T_GPa", result.b_t),
        ):
            add(key, "temperature_K", result.temperatures, values)
    elif task == "md":
        analyzer = result.analyzer
        add("msd_A2", "time_ps", *analyzer.calculate_msd(selection))
        add("vdos", "frequency_THz", *analyzer.calculate_vdos(selection))
        diffusion, fit = analyzer.calculate_diffusion_coefficient(selection)
        add("diffusion_cm2_s", "fit_R2", [fit], [diffusion])
        if radius is not None:
            add(
                "rdf",
                "radius_A",
                *analyzer.calculate_rdf(selection, selection, r_max=radius),
            )
    if not curves:
        raise ValueError(f"No comparable {task} observations")
    return curves


def evaluate(cell, model, p, folder):
    """Keep thermal trajectories and convergence scans strictly opt-in."""
    from .reuse import stage

    output = {}
    for task in TASKS:
        if task not in p["properties"]:
            continue
        settings = p["task_options"].get(task, {})

        def calculate():
            return run_scenario(task, cell, model, settings, folder / task)

        curves = (
            calculate()
            if task == "md"
            else stage(p, task, cell, model, settings, calculate)
        )
        output.update(curves)
    result = {"curves": output} if output else {}
    if p["check_convergence"]:
        from canvas.convergence.engine import run_convergence

        options = dict(
            p["convergence_options"],
            output_prefix=str(folder / "scan"),
            auto_plot=False,
        )
        scan = run_convergence(cell.copy(), model, options)
        result["convergence"] = {
            k: scan.get(k)
            for k in (
                "task",
                "parameter",
                "observable",
                "unit",
                "status",
                "recommended",
            )
        }
    return result


def export_curves(folder, series, auto_plot, *, protected=(), tables=True):
    """Show each property on its native abscissa and retain all samples."""
    from contextlib import nullcontext

    from canvas.io.config_paths import check_output_path

    keys = sorted({k for item in series.values() for k in item.get("curves", {})})
    for key in keys:
        if not key.isidentifier():
            raise ValueError("Invalid comparison property name")
        stem = folder / (key + "_comparison")
        if auto_plot:
            check_output_path(stem.with_suffix(".pdf"), protected)
        data = (
            check_output_path(stem.with_suffix(".dat"), protected) if tables else None
        )
        if auto_plot:
            import matplotlib.pyplot as plt

            from canvas.io.plot_runtime import save_plot

            fig, ax = plt.subplots(layout="constrained")
        with data.open("w") if tables else nullcontext() as stream:
            for name, item in series.items():
                curve = item.get("curves", {}).get(key)
                if not curve:
                    continue
                x, y = curve["x"], curve["y"]
                if tables:
                    print("# model", curve["axis"], key, file=stream)
                    for a, b in zip(x, y):
                        print(name, a, b, file=stream)
                if auto_plot:
                    line = (
                        "o"
                        if curve["axis"] in ("candidate", "termination", "fit_R2")
                        else "-"
                    )
                    ax.plot(x, y, line, label=f"{name} · {item['label']}")
                    ax.set(xlabel=curve["axis"], ylabel=key)
        if auto_plot:
            ax.legend()
            save_plot(fig, stem.with_suffix(".pdf"))
            plt.close(fig)
