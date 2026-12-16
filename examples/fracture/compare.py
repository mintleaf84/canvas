"""Independent ASE geometries and LAMMPS rigid separation benchmarks."""

import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "regression"))
from reference_cells import bulk, make_supercell
from lammps import lammps
import numpy as np
from scipy.optimize import bisect, golden, linear_sum_assignment, minimize_scalar

from canvas import EAMPotential, FractureEngine, Structure
from canvas.core.structure import write_extxyz
from canvas.interface.builder import build_blocks, stack
from canvas.interface.schema import resolve_interface_params

HERE = Path(__file__).parent
CU = 3.615
NI = 3.52
CONVERSION = 16.02176634


def cases():
    """Pair native input structures with independent coordinates in Å."""
    cu = Structure.from_poscar(HERE / "../interface/Cu.vasp")
    ni = Structure.from_poscar(HERE / "../interface/Ni.vasp")
    for host, element, a in [(cu, "Cu", CU), (ni, "Ni", NI)]:
        xyz = make_supercell(bulk(element, "fcc", a=a, cubic=True), (1, 1, 6)).positions
        yield element + "001", host, {}, a, xyz, [1 if element == "Cu" else 2] * len(
            xyz
        )
    for gb, reverse in [(False, False), (True, False), (True, True)]:
        base = ni if reverse else cu
        lattice = NI if reverse else CU
        mode = "grain_boundary" if gb else "interface"
        options = resolve_interface_params(
            dict(
                interface_type="grain_boundary" if gb else "adhesion",
                upper=None if gb else ni,
                twist_angle=np.degrees(np.arctan2(3, 4)) if gb else 0,
            )
        )
        blocks = build_blocks(base, base if gb else ni, options)[0]
        gap = lattice / 2 if gb else 1.95
        host = stack(blocks, np.zeros(2), gap, 16, gb)
        length = lattice * np.sqrt(5) if gb else CU
        parts = []
        types = []
        for i, (a, b) in enumerate([(1, 2), (2, 1)]):
            period = lattice if gb or i == 0 else NI
            atoms = bulk("Cu", "fcc", a=period, cubic=True)
            if gb:
                atoms = make_supercell(atoms, [[a, b, 0], [-b, a, 0], [0, 0, 4]])
            else:
                atoms = make_supercell(atoms, (1, 1, 4))
            pos = atoms.get_scaled_positions() * [length, length, 4 * period]
            if i:
                pos[:, 2] += 3.5 * lattice + gap
            parts.append(pos)
            types.extend([2 if reverse or (not gb and i) else 1] * len(pos))
        params = dict(fracture_type=mode, split_after=8)
        if gb:
            params.update(dopant="Cu" if reverse else "Ni", solute_sites=[71])
        yield (
            "NiSigma5" if reverse else "Sigma5" if gb else "CuNi"
        ), host, params, length, np.vstack(parts), types


def compare(lmp, model, out, name, host, params, length, xyz, types):
    """Build separate half crystals and evaluate the full traction curve."""
    prefix = out / name
    write_extxyz(str(prefix) + "_input.extxyz", [host])
    result = FractureEngine(
        host, EAMPotential(str(model)), output_prefix=str(prefix), **params
    ).run()
    area = length**2
    upper = xyz[:, 2] > np.ptp(xyz[:, 2]) / 2
    xyz[:, 2] += 8
    height = xyz[:, 2].max() + 16
    report = {}
    works = []
    equilibrium_works = []
    for label, row in result.curves.items():
        atoms = np.array(types)
        if label == "solute":
            delta = host.cartesian_coords[:, None, :] - xyz
            delta[:, :, 2] += xyz[:, 2].min() - host.cartesian_coords[:, 2].min()
            delta[:, :, :2] -= length * np.rint(delta[:, :, :2] / length)
            costs = np.linalg.norm(delta, axis=2)
            ids, mapping = linear_sum_assignment(costs)
            assert costs[ids, mapping].max() < 1e-8
            atoms[mapping[70]] = 1 if params["dopant"] == "Cu" else 2
            assert not upper[mapping[70]]

        def calculate(shift, keep):
            coords = xyz.copy()
            coords[upper, 2] += shift
            coords[:, :2] %= length
            coords = coords[keep]
            lmp.commands_string(f"""clear
units metal
atom_style atomic
atom_modify map array sort 0 0
boundary p p f
region cell block 0 {length} 0 {length} 0 {height} units box
create_box 2 cell
mass * 1
pair_style eam/alloy
pair_coeff * * "{model}" Cu Ni
thermo_style custom step pe
""")
            n = len(coords)
            created = lmp.create_atoms(
                n, list(range(1, n + 1)), atoms[keep].tolist(), coords.ravel().tolist()
            )
            if created != n:
                raise RuntimeError("LAMMPS atom count mismatch")
            lmp.command("run 0 post no")
            forces = np.ctypeslib.as_array(
                lmp.gather_atoms("f", 1, 3), shape=(3 * n,)
            ).reshape(n, 3)
            return lmp.get_thermo("pe"), float(
                forces[~upper[keep], 2].sum() * 10 * CONVERSION / area
            )

        def joined(s):
            return calculate(s, np.ones(len(xyz), dtype=bool))

        halves = [calculate(0, mask)[0] for mask in (~upper, upper)]
        shifts = np.linspace(-0.4, 8, 169)
        np.testing.assert_allclose(row["shift_a"], shifts, atol=1e-12)
        energies, tractions = np.array([joined(s) for s in shifts]).T
        base = energies[8]
        works.append(sum(halves) - base)
        i = int(energies.argmin())
        eq = bisect(lambda x: joined(x)[1], shifts[i - 1], shifts[i + 1], xtol=1e-10)
        e0 = joined(eq)[0]
        j = int(tractions.argmax())
        peak = golden(lambda x: -joined(x)[1], brack=shifts[j - 1 : j + 2], tol=1e-8)
        strength = joined(peak)[1]
        h = 1e-5
        derivative = (
            (joined(peak + h)[0] - joined(peak - h)[0])
            / (2 * h)
            * 10
            * CONVERSION
            / area
        )
        equilibrium_works.append(sum(halves) - e0)
        work = (sum(halves) - e0) * CONVERSION / area
        x = shifts[shifts > eq] - eq
        rise = (energies[shifts > eq] - e0) * CONVERSION / area

        def loss(scale):
            model_rise = work * (1 - (1 + x / scale) * np.exp(-x / scale))
            return np.mean((model_rise - rise) ** 2)

        scale = minimize_scalar(
            loss, method="bounded", bounds=(0.01, 5), options={"xatol": 1e-11}
        ).x
        values = dict(
            work_j_m2=works[-1] * CONVERSION / area,
            equilibrium_shift_a=eq,
            equilibrium_work_j_m2=work,
            strength_gpa=strength,
            critical_opening_a=peak - eq,
        )
        fit = dict(
            length_a=scale,
            strength_gpa=10 * work / scale / np.e,
            rmse_j_m2=np.sqrt(loss(scale)),
        )
        assert row["status"] == "OK", row["status"]
        errors = {k: abs(row[k] - v) for k, v in values.items()}
        errors.update({"uber_" + k: abs(row["uber"][k] - v) for k, v in fit.items()})
        errors.update(
            energy_ev=max(abs(energies - row["energy_ev"])),
            isolated_ev=max(abs(np.array(halves) - row["isolated_ev"])),
            traction_gpa=max(abs(tractions - row["traction_gpa"])),
            finite_difference_gpa=abs(derivative - strength),
            change_j_m2=max(
                abs((energies - base) * CONVERSION / area - row["change_j_m2"])
            ),
        )
        report[label] = dict(
            lammps=values,
            uber=fit,
            errors=errors,
            isolated_ev=halves,
            energy_ev=energies.tolist(),
            traction_gpa=tractions.tolist(),
            shift_a=shifts.tolist(),
        )
    if params.get("dopant"):
        potency = works[0] - works[1]
        rice = result.rice_wang
        eq_loss = equilibrium_works[0] - equilibrium_works[1]
        report["solute"]["equilibrium_potency_ev"] = eq_loss
        report["solute"]["errors"].update(
            equilibrium_potency_ev=abs(eq_loss - rice["equilibrium_potency_ev"]),
            equilibrium_loss_j_m2=abs(
                eq_loss * CONVERSION / area - rice["equilibrium_loss_j_m2"]
            ),
            potency_ev=abs(potency - rice["potency_ev"]),
            loss_j_m2=abs(potency * CONVERSION / area - rice["loss_j_m2"]),
        )
        report["solute"]["potency_ev"] = potency
    limits = {"_ev": 1e-8, "_j_m2": 1e-6, "_a": 1e-5, "_gpa": 1e-4}
    ok = all(
        value < limits[next(u for u in limits if key.endswith(u))]
        for data in report.values()
        for key, value in data["errors"].items()
    )
    record = dict(
        case=name,
        lammps=lmp.version(),
        model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        curves=report,
        limits=limits,
        passed=ok,
    )
    Path(str(prefix) + "_comparison.json").write_text(
        json.dumps(record, indent=2, allow_nan=False)
    )
    for label, reference in report.items():
        print(name, label, "Quantity | CANVAS | LAMMPS")
        for key, value in reference["lammps"].items():
            print(key, result.curves[label][key], value)
        for key, value in reference["uber"].items():
            print("uber_" + key, result.curves[label]["uber"][key], value)
        for key in ("potency_ev", "equilibrium_potency_ev"):
            if key in reference:
                print(key, result.rice_wang[key], reference[key])
    print("COMPARE", name, ok, [v["errors"] for v in report.values()], flush=True)
    return ok


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O for numerical checks")
    model, out = map(Path, sys.argv[1:3])
    out.mkdir(parents=True, exist_ok=True)
    lmp = lammps(cmdargs=["-log", "none", "-screen", "none"])
    checks = [compare(lmp, model, out, *case) for case in cases()]
    if not all(checks):
        raise RuntimeError("Comparison failed")
