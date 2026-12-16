"""Central differences, rigid transformations and fixed-cell Hamiltonian drift."""

import numpy as np

from canvas.potentials.capabilities import model_precisions


def transformed(cell, matrix, shift=0):
    """Map Cartesian row vectors and the lattice by the same linear map."""
    changed = cell.copy()
    changed.lattice = cell.lattice @ matrix
    changed.cartesian_coords = cell.cartesian_coords @ matrix + shift
    return changed


def _derivative(cell, model, index, step, stress):
    """Evaluate a Cartesian force or a tensile stress component."""
    delta = np.zeros((3, 3) if stress else (len(cell), 3))
    delta[index] = step
    if stress:
        strain = (delta + delta.T) / 2
        ep, em = [
            model.get_energy(transformed(cell, np.eye(3) + sign * strain))
            for sign in (1, -1)
        ]
        return (ep - em) / (2 * step * cell.volume)
    plus = transformed(cell, np.eye(3), delta)
    minus = transformed(cell, np.eye(3), -delta)
    return (model.get_energy(minus) - model.get_energy(plus)) / (2 * step)


def _probe(cell, model, actual, numerical, step, stress, custom):
    """Hold the worst original component fixed across the requested steps."""
    error = np.abs(actual - numerical)
    index = np.unravel_index(np.argmax(error), error.shape)
    cap = 0.005 if stress else 0.01
    factors = (4, 16) if 16 * step <= cap else (0.5, 0.25)
    extra = custom or [step * factor for factor in factors]
    steps = list(dict.fromkeys([step, *extra]))
    values = [float(numerical[index])]
    values.extend(float(_derivative(cell, model, index, h, stress)) for h in steps[1:])
    if not np.isfinite(values).all():
        raise ValueError("Non-finite energy derivative in precision probe")
    target = float(actual[index])
    errors = [abs(target - value) for value in values]
    return dict(
        component_zero_based=[int(i) for i in index],
        steps=steps,
        predicted=target,
        derivatives=values,
        absolute_errors=errors,
        derivative_spread=float(np.ptp(values)),
        smallest_sampled_error_step=steps[int(np.argmin(errors))],
    )


def consistency(cell, model, p):
    """Return dimensional residuals without declaring a universal threshold."""
    stress = p["check_stress"]
    precision = model_precisions(model)
    probe = p.get("check_precision", True)
    auto = "float32" in precision or p.get("compare_precision", False)
    probes = []
    energy, force, sigma = model.compute(
        cell,
        compute_forces=p["check_forces"] or p["check_symmetry"],
        compute_stress=stress,
    )
    out = {"energy_eV_atom": float(energy / len(cell)), "model_precisions": precision}
    if p["check_forces"] or p["check_symmetry"]:
        if np.shape(force) != (len(cell), 3) or not np.isfinite(force).all():
            raise ValueError("Expected finite Cartesian forces (N, 3)")
        out["net_force_eV_A"] = float(np.linalg.norm(force.sum(0)))
    if p["check_forces"]:
        step = p["displacement"]
        numerical = np.empty_like(force, dtype=float)
        for index in np.ndindex(force.shape):
            numerical[index] = _derivative(cell, model, index, step, False)
        if probe and (auto or p.get("force_steps")):
            probes.append(
                ("force_eV_A", force, numerical, step, False, p.get("force_steps"))
            )
        out["force_max_error_eV_A"] = float(np.max(np.abs(force - numerical)))
    if stress:
        if (
            not any(cell.pbc)
            or np.shape(sigma) != (3, 3)
            or not np.isfinite(sigma).all()
        ):
            raise ValueError(
                "check_stress requires periodicity and finite full-cell stress"
            )
        step = p["strain_step"]
        numerical = np.zeros((3, 3))
        for i, j in zip(*np.triu_indices(3)):
            numerical[i, j] = numerical[j, i] = _derivative(
                cell, model, (i, j), step, True
            )
        if probe and (auto or p.get("stress_steps")):
            probes.append(
                ("stress_eV_A3", sigma, numerical, step, True, p.get("stress_steps"))
            )
        out["stress_max_error_eV_A3"] = float(np.max(np.abs(numerical - sigma)))
        out["virial_max_error_eV"] = cell.volume * out["stress_max_error_eV_A3"]
    if p["check_symmetry"]:
        rotation = np.array([[2, -2, 1], [1, 2, 2], [-2, -1, 2]], float) / 3
        ids = np.arange(len(cell))
        # Reverse site order together with species and site properties.
        from canvas.core.structure import Structure

        perm = Structure._from_native(
            cell.lattice,
            elements=list(reversed(cell.elements)),
            coords=cell.cartesian_coords[::-1],
            coords_are_cartesian=True,
            pbc=cell.pbc,
            info=dict(cell.info),
        )
        for key, values in cell.site_properties.items():
            perm.add_site_property(key, np.asarray(values)[::-1])
        for name, sample, matrix, order in (
            (
                "translation",
                transformed(cell, np.eye(3), [0.23, -0.17, 0.51]),
                np.eye(3),
                ids,
            ),
            ("rotation", transformed(cell, rotation), rotation, ids),
            ("permutation", perm, np.eye(3), ids[::-1]),
        ):
            e, f, s = model.compute(sample, compute_stress=stress)
            errors = {
                "energy_eV_atom": abs(float(e - energy)) / len(cell),
                "force_eV_A": float(np.max(np.abs(f - force[order] @ matrix))),
            }
            if stress:
                errors["stress_eV_A3"] = float(
                    np.max(np.abs(s - matrix.T @ sigma @ matrix))
                )
            out[name] = errors
    # Preserve the original evaluation order before any additional probes.
    if probes:
        out["step_sensitivity"] = {
            key: _probe(cell, model, *args) for key, *args in probes
        }
    return out


def nve(cell, model, p):
    """Compare two Verlet steps over equal physical times and identical velocities."""
    from canvas.md.initialization import thermalize_velocities
    from canvas.md.nve import VelocityVerlet

    initial = cell.copy()
    velocities = thermalize_velocities(
        initial, p["temperature"], exact_temperature=True, seed=42
    )
    traces = []
    for factor in (1, 2):
        dt = p["time_step"] / factor
        sample = initial.copy()
        sample.velocities = velocities.copy()
        solver = VelocityVerlet(sample, model, timestep_fs=dt, fix_com=False)
        solver.compute_forces()
        origin = solver.get_conserved_quantity()
        drift = [0.0]
        for _ in range(factor * p["md_steps"]):
            solver.step()
            drift.append((solver.get_conserved_quantity() - origin) / len(cell))
        time = np.arange(len(drift)) * dt / 1000
        traces.append(
            dict(
                step_fs=dt,
                max_abs_eV_atom=float(np.max(np.abs(drift))),
                slope_eV_atom_ps=float(np.polyfit(time, drift, 1)[0]),
                time_ps=time.tolist(),
                delta_eV_atom=list(map(float, drift)),
            )
        )
    return traces


def material_properties(cell, model, p, folder):
    """Run optional clamped-ion stiffness and Gamma checks on the input cell."""
    from .reuse import stage

    result = {}
    if p["check_elastic"] or p["check_phonon"]:
        if not all(cell.pbc):
            raise ValueError("Material checks require a periodic 3D reference cell")
        from canvas.potentials import check_potential

        check_potential(model, cell, forces=True, stress=p["check_elastic"])
        result["initial_max_force_eV_A"] = stage(
            p,
            "residual",
            cell,
            model,
            {},
            lambda: float(np.linalg.norm(model.get_forces(cell), axis=1).max()),
        )
    if p["check_elastic"]:
        from canvas.soec import SOECEngine

        options = dict(
            soec_method="stress",
            auto_relax=False,
            relax_atoms=False,
            directional_analysis=False,
            num_points=4,
            strain_range=0.001,
            checkpoint_file=str(folder / "elastic_checkpoint.json"),
            output_prefix=str(folder / "elastic"),
            auto_plot=p["auto_plot"] and "elastic" not in p["properties"],
        )

        def solve_elastic():
            elastic = SOECEngine(cell.copy(), model, options).run()
            return dict(
                matrix=np.asarray(elastic.stiffness_matrix).tolist(),
                anisotropy=float(elastic.universal_anisotropy),
            )

        elastic = stage(p, "elastic", cell, model, {}, solve_elastic)
        if "elastic" in p["properties"] and np.isfinite(elastic["anisotropy"]):
            result["universal_anisotropy"] = elastic["anisotropy"]
        result["clamped_stiffness_GPa"] = elastic["matrix"]
    if p["check_phonon"]:
        from canvas.phonon.engine import PhononEngine

        engine = PhononEngine(
            cell.copy(),
            model,
            auto_relax=False,
            auto_kpath="phonon" in p["properties"] and not p["spectrum_file"],
            finite_disp=p["finite_disp"],
            qpoint_mesh=p["dos_mesh"],
            smearing_method="gaussian",
            supercell_matrix=p["phonon_supercell"],
            output_prefix=str(folder / "phonon"),
            checkpoint_file=str(folder / "phonon_checkpoint.json"),
        )
        ifc_settings = dict(
            supercell=p["phonon_supercell"],
            displacement=p["finite_disp"],
            symmetry=engine.params["displacement_symmetry"],
            asr=engine.asr_type,
        )
        force_constants = stage(
            p, "ifc", engine.primitive, model, ifc_settings, engine.extract_ifc
        )
        solver = engine._make_solver(force_constants)
        frequencies, _ = solver.solve_eigenvalues(np.zeros(3))
        result["gamma_THz"] = frequencies.tolist()
        if "phonon" in p["properties"] or "dos" in p["properties"]:
            from .comparison import spectra

            for quantity in ("phonon", "dos"):
                if quantity not in p["properties"]:
                    continue
                settings = dict(ifc_settings)
                if quantity == "dos":
                    settings.update(mesh=p["dos_mesh"])
                else:
                    settings.update(
                        target=p.get("_spectrum"),
                        track=p["track_branches"],
                        tolerance=p["frequency_tolerance"],
                        path=engine.qpath_segments,
                    )
                result.update(
                    stage(
                        p,
                        quantity,
                        engine.primitive,
                        model,
                        settings,
                        lambda: spectra(engine, solver, dict(p, properties=[quantity])),
                    )
                )
    return result
