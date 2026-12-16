"""Run requested material comparisons independently on equivalent inputs."""

from time import perf_counter

import numpy as np

from .properties import domain


def prepare(cell, model, p, folder):
    """Relax an independent input copy and reject unconverged geometries."""
    if not p["relax_each_model"]:
        return cell
    from canvas.relax.engine import RelaxEngine

    from .reuse import stage

    def optimize():
        result = RelaxEngine(
            cell.copy(),
            model,
            relax_mode="both" if all(cell.pbc) else "positions",
            output_prefix=str(folder / "opt"),
            force_tol=p["force_tol"],
            auto_plot=False,
        ).run()
        if not result.converged:
            raise RuntimeError(f"Independent relaxation failed in {folder}")
        return result.final_structure

    final = stage(p, "relax", cell, model, p["force_tol"], optimize)
    final.to_poscar(str(folder / "relaxed.vasp"))
    return final


def performance(model, cell):
    """Measure median warm energy and force latency on the common input."""
    samples = []
    for _ in range(4):
        start = perf_counter()
        model.compute(cell, compute_forces=True, compute_stress=False)
        samples.append(perf_counter() - start)
    seconds = float(np.median(samples[1:]))
    try:
        import psutil

        rss = psutil.Process().memory_info().rss / 2**20
    except ImportError:
        rss = None
    return dict(
        milliseconds=seconds * 1000, atoms_s=len(cell) / seconds, process_rss_MiB=rss
    )


def spectra(engine, solver, p):
    """Share one IFC extraction between Gamma, dispersion and element DOS."""
    result = {}
    cell = engine.primitive
    if "phonon" in p["properties"]:
        reference = p.get("_spectrum")
        if reference is not None:
            q, target, breaks = reference
            if not p["sparse_spectrum"] and target.shape[1] != 3 * len(cell):
                raise ValueError("Reference mode count differs from the phonon cell")
            cart = q @ cell.reciprocal_lattice
            steps = np.linalg.norm(np.diff(cart, axis=0), axis=1)
            for split in breaks:
                steps[split - 1] = 0
            dist = np.r_[0, np.cumsum(steps)]
            ticks, labels = [], []
        else:
            if not engine._standardized_qpath:
                raise ValueError("No symmetry path available. Supply spectrum_file.")
            segments = [(*seg[:4], 31) for seg in engine.qpath_segments]
            dist, q, cart, ticks, labels = engine._build_q_path(segments)
        valid = np.isfinite(cart).all(axis=1)
        if reference is None:
            breaks = (1 + np.flatnonzero(np.diff(np.flatnonzero(valid)) > 1)).tolist()
        if p["track_branches"]:
            from .branches import connect

            modes, overlaps = connect(solver, cart[valid], breaks)
        else:
            modes = np.array([solver.solve_eigenvalues(k)[0] for k in cart[valid]])
        if not np.isfinite(modes).all():
            raise ValueError("Nonfinite phonon branches")
        result["bands"] = dict(
            q=q[valid].tolist(),
            distance=dist[valid].tolist(),
            breaks=breaks,
            labels=labels,
            ticks=list(map(float, ticks)),
            modes=modes.tolist(),
            minimum_THz=float(modes.min()),
            negative_modes=int(np.sum(modes < -p["frequency_tolerance"])),
            lattice_A=cell.lattice.tolist(),
        )
        if p["track_branches"]:
            result["bands"]["overlaps"] = overlaps
        if p["sparse_spectrum"]:
            from .branches import match

            result["bands"]["matches"] = match(target, modes, p["frequency_tolerance"])
    if "dos" in p["properties"]:
        grid, total, partial, _, stable = engine.solve_physical_dos(solver)
        elements = np.asarray(cell.elements)
        result["dos"] = dict(
            atom_count=len(cell),
            frequency=grid.tolist(),
            total=total.tolist(),
            stable=bool(stable),
            peak_THz=float(grid[np.argmax(total)]),
            projected={
                s: partial[:, elements == s].sum(axis=1).tolist()
                for s in sorted(set(elements))
            },
        )
    return result


def summarize(reports, cells, data, p, result, labels, folder):
    """Preserve raw curves and produce aligned, unit-bearing comparison tables."""
    from .ranking import rank

    series = {}
    for name, report in reports.items():
        cell = cells[name]
        item = series[name] = {
            key: report[key]
            for key in (
                "bands",
                "dos",
                "performance",
                "curves",
                "convergence",
                "clamped_stiffness_GPa",
                "eos_A3_eV_atom",
                "sj",
                "universal_anisotropy",
            )
            if key in report
        }
        item.update(
            label=labels[name],
            domain=domain(cell, data),
            elements=list(cell.elements),
            frac_coords=cell.frac_coords.tolist(),
            lattice_A=cell.lattice.tolist(),
        )
        if "bands" in item:
            first = series["primary"]["bands"]
            current = item["bands"]
            if (
                current["labels"] != first["labels"]
                or current["breaks"] != first["breaks"]
                or np.shape(current["modes"]) != np.shape(first["modes"])
                or not np.allclose(current["q"], first["q"], atol=1e-7, rtol=0)
            ):
                raise ValueError(
                    "Incompatible fractional phonon paths. Supply spectrum_file."
                )
        if "dos" in item:
            total = np.asarray(item["dos"]["total"])
            projected = np.asarray(list(item["dos"]["projected"].values()))
            if not np.allclose(total, projected.sum(axis=0), rtol=1e-5, atol=1e-7):
                raise ValueError("Projected phonon DOS does not sum to the total")
            if item["dos"]["atom_count"] != series["primary"]["dos"]["atom_count"]:
                raise ValueError("Phonon DOS cells have different mode counts")
    result["series"] = series
    result["settings"].update(
        {
            key: p[key]
            for key in (
                "properties",
                "finite_disp",
                "phonon_supercell",
                "dos_mesh",
                "frequency_tolerance",
                "compare_heads",
                "application",
                "track_branches",
                "check_convergence",
                "sparse_spectrum",
                "frequency_unit",
                "task_options",
                "convergence_options",
                "volume_scales",
            )
        }
    )
    result["relaxed_independently"] = p["relax_each_model"]
    if p.get("_spectrum") is not None:
        if p["sparse_spectrum"]:
            result["sparse_points"] = p["_spectrum"][1]
            with (folder / "spectrum_matches.dat").open("w") as stream:
                print(
                    "# model point mode reference_THz calculated_THz sigma_THz ambiguous",
                    file=stream,
                )
                for name, item in series.items():
                    for row in item["bands"]["matches"]:
                        print(
                            name,
                            row["point"] + 1,
                            row["mode"],
                            row["value"],
                            row["predicted"],
                            row["sigma"],
                            row["ambiguous"],
                            file=stream,
                        )
        else:
            result["reference_THz"] = p["_spectrum"][1].tolist()
        result["spectrum_source"] = str(p["spectrum_file"])
    from .scenarios import export_curves

    export_curves(folder, series, p["auto_plot"], protected=p["_protected"])
    rank(result, p, folder)
    tables = {
        "eos_comparison": ("eos_A3_eV_atom", "volume_A3_atom energy_eV_atom"),
        "elastic_comparison": ("clamped_stiffness_GPa", "Voigt_row C1_to_C6_GPa"),
        "phonon_comparison": ("bands", "distance_invA q_fractional_xyz modes_THz"),
        "phonon_dos_comparison": ("dos", "frequency_THz total_per_THz"),
        "performance": ("performance", "milliseconds atoms_s process_rss_MiB"),
    }
    for filename, (key, header) in tables.items():
        if key not in series["primary"]:
            continue
        if key == "dos":
            header += " " + " ".join(series["primary"][key]["projected"])
        with (folder / (filename + ".dat")).open("w") as stream:
            stream.write("# model " + header + "\n")
            for name, item in series.items():
                values = item[key]
                if key == "performance":
                    rows = [list(values.values())]
                elif key == "bands":
                    rows = np.column_stack(
                        (values["distance"], values["q"], values["modes"])
                    )
                elif key == "dos":
                    rows = np.column_stack(
                        (
                            values["frequency"],
                            values["total"],
                            *values["projected"].values(),
                        )
                    )
                elif key == "clamped_stiffness_GPa":
                    rows = np.column_stack((np.arange(1, 7), values))
                else:
                    rows = values
                for row in rows:
                    print(name, *row, file=stream)
