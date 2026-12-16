"""Compare constrained CANVAS loading with independent LAMMPS CG paths."""

import argparse
import ctypes
import hashlib
from itertools import chain
import json
from pathlib import Path

from canvas.io.extxyz import read_frames
from lammps import lammps
import numpy as np
from scipy.optimize import linear_sum_assignment

from canvas import EAMPotential, FractureEngine
from compare import CONVERSION, cases
from paired_results import paired_values

FORCE_TOL = 1e-4


def reference(
    lmp,
    model,
    xyz,
    types,
    upper,
    fixed,
    length,
    shifts,
    *,
    resets=None,
    save_pos=False,
    retry=None,
    snapshots=None,
):
    """Follow the loading history and extract raw forces after removing fixes."""
    n = len(types)
    lmp.commands_string(f"""clear
units metal
atom_style atomic
atom_modify map array sort 0 0
boundary p p f
region cell block 0 {length} 0 {length} 0 {xyz[:,2].max()+15} units box
create_box 2 cell
mass * 1
pair_style eam/alloy
pair_coeff * * "{model}" Cu Ni
thermo_style custom step pe fmax
thermo 100
min_style cg
""")
    pos = xyz.copy()
    pos[:, :2] %= length
    created = lmp.create_atoms(
        n, list(range(1, n + 1)), types.tolist(), pos.ravel().tolist()
    )
    if created != n:
        raise RuntimeError("Wrong atom count")
    for name, mask in [("grips", fixed), ("top", upper)]:
        if mask.any():
            lmp.command(
                f"group {name} id " + " ".join(map(str, np.flatnonzero(mask) + 1))
            )

    def gather(key):
        return (
            np.ctypeslib.as_array(lmp.gather_atoms(key, 1, 3), shape=(3 * n,))
            .reshape(n, 3)
            .copy()
        )

    def minimize(coords):
        coords = coords.copy(order="C")
        coords[:, :2] %= length
        lmp.scatter_atoms(
            "x", 1, 3, coords.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        )
        lmp.commands_string("""fix hold grips setforce 0 0 0
minimize 0 1e-7 2000 20000
unfix hold
run 0 post no""")
        forces = gather("f")
        residual = np.linalg.norm(forces[~fixed], axis=1).max(initial=0.0)
        return float(residual), lmp.get_thermo("pe"), gather("x"), forces

    if snapshots is not None:
        data = []
        for frame in snapshots:
            coords = frame["positions"].copy()
            coords[:, :2] %= length
            lmp.scatter_atoms(
                "x", 1, 3, coords.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            )
            lmp.command("run 0 post no")
            raw = gather("f")
            data.append(
                dict(
                    energy_ev=lmp.get_thermo("pe"),
                    force_error_ev_a=(
                        float(np.max(abs(raw - frame["properties"]["forces"])))
                    ),
                    fmax_ev_a=float(np.linalg.norm(raw[~fixed], axis=1).max()),
                )
            )
        return data

    data = []
    previous = 0.0
    for s in shifts:
        start = pos.copy()
        start[upper, 2] += s - previous
        retried = False
        if resets is not None and s in resets:
            start = resets[s].copy()
            start[upper, 2] += s
        best = minimize(start)
        if retry is not None and s > 0:
            jump = (
                s not in resets
                and abs(best[2][~fixed, 2] - start[~fixed, 2]).max() > 0.5
            )
            if jump or best[0] > FORCE_TOL:
                lmp.command("min_style fire")
                lmp.command("timestep 0.0001")
                candidate = minimize(start)
                lmp.command("min_style cg")
                if candidate[0] <= FORCE_TOL and (
                    best[0] > FORCE_TOL or candidate[1] < best[1] - 1e-8
                ):
                    best = candidate
                    retried = True
            if best[0] > FORCE_TOL:
                for fraction in (0.5, 0.75, 0.25):
                    trial = pos.copy()
                    trial[upper, 2] += (s - previous) * fraction
                    middle = minimize(trial)
                    trial = middle[2].copy()
                    trial[upper, 2] += (s - previous) * (1 - fraction)
                    candidate = minimize(trial)
                    if candidate[0] <= FORCE_TOL:
                        best = candidate
                        retried = True
                        break
            if best[0] > FORCE_TOL:
                lmp.command("min_modify dmax 0.01")
                candidate = minimize(start)
                lmp.command("min_modify dmax 0.1")
                if candidate[0] <= FORCE_TOL:
                    best = candidate
                    retried = True
            if best[0] > FORCE_TOL:
                seed = retry.copy()
                seed[upper, 2] += s
                candidate = minimize(seed)
                if candidate[0] <= FORCE_TOL:
                    best = candidate
                    retried = True
            if len(set(types)) > 1 and (~fixed).sum() <= 4:
                for delta in (-0.04, 0.04):
                    seed = start.copy()
                    seed[~fixed, 2] += delta
                    candidate = minimize(seed)
                    if candidate[0] <= FORCE_TOL and (
                        best[0] > FORCE_TOL or candidate[1] < best[1] - 1e-8
                    ):
                        best = candidate
                        retried = True
            # Probe the LAMMPS minimum independently of CANVAS coordinates.
            if s in resets and best[0] <= FORCE_TOL:
                center = best[2]
                for offset in (-0.01, 0.01):
                    seed = center.copy()
                    seed[~fixed, 2] += offset
                    candidate = minimize(seed)
                    if candidate[0] <= FORCE_TOL and candidate[1] < best[1] - 1e-8:
                        best = candidate
                        retried = True
        residual, energy, pos, forces = best
        previous = s
        z = pos[:, 2]
        row = dict(
            retried=retried,
            energy_ev=energy,
            fmax_ev_a=float(residual),
            traction_gpa=float(
                forces[fixed & ~upper, 2].sum() * 10 * CONVERSION / length**2
            ),
        )
        if upper.any() and not upper.all():
            low = max(z[fixed & ~upper])
            high = min(z[fixed & upper])
            ordered = np.sort(z[(z >= low) & (z <= high)])
            row["largest_gap_a"] = float(max(np.diff(ordered)))
            row["gap_a"] = float(z[upper].min() - z[~upper].max())
        if save_pos:
            row["xyz"] = pos
        data.append(row)
    return data


def compare(lmp, model, out, case, step, mobile, offset, adaptive=False):
    """Test both conserved fragments and the joined system at each shift."""
    name, host, params, length, xyz, types = case
    xyz[:, 2] += 8
    levels, labels = np.unique(xyz[:, 2].round(6), return_inverse=True)
    half = len(levels) // 2
    width = half - mobile
    shifts = np.linspace(0.0, 8.0, int(np.ceil(8.0 / step)) + 1)
    upper = labels >= half
    if offset:
        if name not in ("Sigma5", "NiSigma5"):
            raise ValueError("Initial gap adjustment applies to bicrystals only")
        xyz[upper, 2] += offset
        pos = host.cartesian_coords
        pos[pos[:, 2] > host.lattice[2, 2] / 2, 2] += offset
        cell = host.lattice.copy()
        cell[2, 2] += offset
        host = type(host)._from_native(
            lattice=cell,
            frac_coords=pos @ np.linalg.inv(cell),
            elements=list(host.elements),
            pbc_dimension=3,
        )
    fixed = (labels < width) | (labels >= len(levels) - width)
    prefix = out / name
    settings = dict(
        relax_atoms=True,
        fixed_layers=width,
        force_tol=FORCE_TOL,
        max_iters=1000,
        separation_range=[0.0, 8.0],
        separation_step=step,
    )
    if adaptive:
        settings["adaptive_step"] = True
    result = FractureEngine(
        host, EAMPotential(str(model)), output_prefix=str(prefix), **settings, **params
    ).run()
    curves = {}
    works = []
    for label, row in result.curves.items():
        atoms = np.array(types)
        if label == "solute":
            delta = host.cartesian_coords[:, None, :] - xyz
            delta[:, :, 2] += 8 - host.cartesian_coords[:, 2].min()
            delta[:, :, :2] -= length * np.rint(delta[:, :, :2] / length)
            costs = np.linalg.norm(delta, axis=2)
            ids, mapping = linear_sum_assignment(costs)
            np.testing.assert_allclose(costs[ids, mapping], 0, atol=1e-8)
            atoms[mapping[70]] = 1 if params["dopant"] == "Cu" else 2
        halves = [
            reference(
                lmp,
                model,
                xyz[m],
                atoms[m],
                upper[m],
                fixed[m],
                length,
                [0],
                save_pos=adaptive,
            )[0]
            for m in (~upper, upper)
        ]
        resets = {}
        if adaptive:
            shifts = np.array(row["shift_a"])
            intervals = np.diff(shifts)
            if (
                shifts[0] != 0
                or shifts[-1] != 8
                or min(intervals) <= 0
                or max(intervals) > step + 1e-10
            ):
                raise RuntimeError("Invalid adaptive loading grid")
            seed = xyz.copy()
            for mask, part in zip((~upper, upper), halves):
                seed[mask] = part.pop("xyz")
            resets = {
                s: seed for s, kind in zip(shifts, row["seeds"]) if kind == "surfaces"
            }
        steps = reference(
            lmp,
            model,
            xyz,
            atoms,
            upper,
            fixed,
            length,
            shifts,
            resets=resets,
            save_pos=adaptive,
            retry=seed if adaptive else None,
        )
        np.testing.assert_allclose(row["shift_a"], shifts)
        works.append(sum(h["energy_ev"] for h in halves) - steps[0]["energy_ev"])
        errors = {
            k: float(max(abs(np.array([s[k] for s in steps]) - row[k])))
            for k in ("energy_ev", "traction_gpa", "gap_a")
        }
        static = []
        fragments = []
        if adaptive:
            frames = read_frames(f"{prefix}_{label}_path.extxyz")
            first = next(frames)
            canonical = np.array(
                [1 if a == "Cu" else 2 for a in first["elements"]]
            )
            fixed_ids = ~first["properties"]["selective_mask"][:, 2].astype(bool)
            static = reference(
                lmp,
                model,
                first["positions"],
                canonical,
                np.array(row["group_ids"], bool),
                fixed_ids,
                length,
                [],
                snapshots=chain([first], frames),
            )
            assert len(static) == len(steps)
            errors["single_point_ev"] = max(
                abs(a["energy_ev"] - v) for a, v in zip(static, row["energy_ev"])
            )
            errors["force_ev_a"] = max(a["force_error_ev_a"] for a in static)
            errors["plane_gap_a"] = max(
                abs(s["largest_gap_a"] - t["gap_a"])
                for s, t in zip(steps, row["plane_trace"])
            )
            end = steps[-1]["xyz"]
            for s in steps:
                s.pop("xyz")
            z = end[:, 2]
            order = z.argsort()
            cut = np.argmax(np.diff(z[order])) + 1
            actual = z >= z[order[cut]]
            if not np.array_equal(actual, upper):
                energies = []
                for mask in (~actual, actual):
                    part = reference(
                        lmp,
                        model,
                        end[mask],
                        atoms[mask],
                        actual[mask],
                        fixed[mask],
                        length,
                        [0],
                    )[0]
                    fragments.append(part)
                    energies.append(part["energy_ev"])
                errors["actual_ev"] = max(
                    abs(np.array(energies) - row["actual_isolated_ev"])
                )
            if bool(not np.array_equal(actual, upper)) != row["plane_migrated"]:
                raise RuntimeError("Different migration status")
            if cut != row["plane_trace"][-1]["lower_count"]:
                raise RuntimeError("Different terminal fragment sizes")
        errors["isolated_ev"] = max(
            abs(s["energy_ev"] - v) for s, v in zip(halves, row["isolated_ev"])
        )
        errors["work_j_m2"] = abs(works[-1] * CONVERSION / length**2 - row["work_j_m2"])
        peak = max(range(len(steps)), key=lambda i: steps[i]["traction_gpa"])
        errors["peak_gpa"] = abs(row["sampled_peak_gpa"] - steps[peak]["traction_gpa"])
        errors["peak_a"] = abs(
            float(shifts[np.argmax(row["traction_gpa"])] - shifts[peak])
        )
        worst = max(s["fmax_ev_a"] for s in halves + steps + fragments + static)
        curves[label] = dict(
            halves=halves,
            steps=steps,
            single_points=static,
            migrated_fragments=fragments,
            errors=errors,
            lammps_fmax=worst,
            status=row["status"],
        )
        print(name, label, row["status"], flush=True)
        print("Quantity                     CANVAS           LAMMPS       |difference|")
        for key, (a, b) in paired_values(row, curves[label]).items():
            print(f"{key:20s} {a:16.9f} {b:16.9f} {abs(a-b):14.5e}")
        print("Maximum errors", errors, flush=True)
    if len(works) == 2:
        curves["solute"]["errors"]["potency_ev"] = abs(
            works[0] - works[1] - result.rice_wang["potency_ev"]
        )
        a, b = result.rice_wang["potency_ev"], works[0] - works[1]
        print(f"{'potency_ev':20s} {a:16.9f} {b:16.9f} {abs(a-b):14.5e}")
    limits = dict(
        single_point_ev=1e-7,
        force_ev_a=1e-7,
        plane_gap_a=0.001,
        actual_ev=1e-5,
        energy_ev=1e-5,
        isolated_ev=1e-5,
        traction_gpa=0.01,
        gap_a=0.001,
        work_j_m2=1e-5,
        peak_gpa=0.01,
        peak_a=1e-9,
        potency_ev=1e-5,
    )
    numerical_match = all(
        c["lammps_fmax"] <= FORCE_TOL
        and all(v < limits[k] for k, v in c["errors"].items())
        for c in curves.values()
    )
    passed = numerical_match and all(
        (
            (r["actual_separation_converged"] and r["peak_interior"])
            if adaptive
            else r["status"] == "OK"
        )
        for r in result.curves.values()
    )
    record = dict(
        case=name,
        initial_offset_a=offset,
        model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        lammps=lmp.version(),
        settings=settings,
        limits=limits,
        curves=curves,
        numerical_match=numerical_match,
        passed=passed,
    )
    Path(f"{prefix}_comparison.json").write_text(
        json.dumps(record, indent=2, allow_nan=False)
    )
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--step", type=float, default=1.0)
    parser.add_argument("--mobile", type=int, default=1)
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--offset", type=float, default=0.0)
    args = parser.parse_args()
    model, out = args.model, args.out
    out.mkdir(exist_ok=True, parents=True)
    lmp = lammps(cmdargs=["-screen", "none", "-log", "none"])
    results = []
    for case in cases():
        if args.names and case[0] not in args.names:
            continue
        try:
            results.append(
                compare(
                    lmp,
                    model,
                    out,
                    case,
                    args.step,
                    args.mobile,
                    args.offset,
                    args.adaptive,
                )
            )
        except RuntimeError as exc:
            print(case[0], exc, flush=True)
            results.append(False)
    if not results or not all(results):
        raise RuntimeError("Unverified relaxed fracture path")
