"""Check all metallic slabs with independently relaxed LAMMPS cells."""

import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "regression"))
from reference_cells import bulk, surface
import numpy as np

from canvas import EAMPotential, Structure, SurfaceEngine
from canvas.surface.builder import slabs
from canvas.surface.termination import terminations
from reference import Reference, fractions

MODELS = {
    "Al": ("Al_zhou.eam.alloy", 4.08165490),
    "Cu": ("Cu_zhou.eam.alloy", 3.615),
    "Ni": ("Ni_u3.eam", 3.52),
    "Au": ("Au_u3.eam", 4.08),
    "Fe": ("Fe_mm.eam.fs", 2.855324),
}
LIMITS = dict(
    gamma=2e-5,
    static=1e-8,
    stress=0.002,
    spacing=0.0005,
    fmax=2e-5,
    area_fraction=0.0001,
    reference_cut=1e-7,
)


def compare(symbol, models, out, ref):
    file, a = MODELS[symbol]
    model = models / file
    ref.model(model)
    pot = EAMPotential(str(model))
    atoms = bulk(symbol, "bcc" if symbol == "Fe" else "fcc", a=a, cubic=True)
    host = Structure._from_native(
        lattice=atoms.cell.array,
        elements=atoms.get_chemical_symbols(),
        frac_coords=atoms.get_scaled_positions(),
    )
    base = ref.run(host.lattice, host.cartesian_coords, True)
    records = []
    configs = [dict(surface_type="wulff")]
    if symbol == "Al":
        configs.extend(
            [
                dict(
                    surface_type="convergence",
                    miller_index=[1, 1, 1],
                    vacuum_widths=[5.0, 10.0, 15.0],
                ),
                dict(surface_type="stress", miller_index=[1, 1, 1]),
                dict(surface_type="energy", miller_index=[1, 0, 0], fixed_layers=2),
            ]
        )
    for config in configs:
        mode = config["surface_type"]
        folder = out / symbol / ("python" if mode == "wulff" else mode)
        result = SurfaceEngine(
            host, pot, **config, force_tol=1e-5, output_prefix=str(folder / "sample")
        ).run()
        gammas = []
        batch = []
        for row in result.rows:
            hkl = row["hkl"]
            count = row["layers"]
            cut = next(terminations(slabs(host, hkl, count, row["vacuum_a"])))
            slab, _, rot, _ = cut
            xyz = slab.cartesian_coords
            frozen = (
                np.where(xyz[:, 2] < np.unique(xyz[:, 2].round(6))[1] + 1e-5)[0]
                if mode == "energy"
                else []
            )
            data = ref.run(slab.lattice, xyz, row["scan"] == "vacuum", True, frozen)
            area = np.linalg.det(slab.lattice[:2, :2])
            ratio = slab.num_atoms / len(atoms)
            factor = 16.02176634 / (2 * area)
            gamma = (data["energy"] - ratio * base["energy"]) * factor
            static = (data["initial"] - ratio * base["energy"]) * factor
            virial = data["stress"] * slab.volume
            stress = (
                virial - np.eye(2) * base["stress"][0, 0] * host.volume * ratio
            ) / (20 * area)
            z = data["xyz"][:, 2]
            dz = np.diff(
                [
                    np.mean(v)
                    for v in np.split(z, np.flatnonzero(np.diff(xyz[:, 2]) > 1e-6) + 1)
                ]
            )
            errors = dict(
                gamma=abs(gamma - row["excess_sum_j_m2"] / 2),
                static=abs(static - (row["initial_ev"] - row["reference_ev"]) * factor),
                stress=np.max(abs(stress - np.array(row["stress_sum_n_m"]) / 2)),
                spacing=np.max(abs(dz - row["spacing_final_a"])),
                fmax=data["fmax"],
            )
            rec = dict(
                mode=mode,
                hkl=hkl,
                layers=count,
                vacuum=row["vacuum_a"],
                scan=row["scan"],
                canvas_half_excess=row["excess_sum_j_m2"] / 2,
                lammps_half_excess=gamma,
                lammps_static=static,
                lammps_half_stress=stress.tolist(),
                lammps_spacing=dz.tolist(),
                errors=errors,
            )
            if mode == "wulff":
                gammas.append((hkl, gamma))
                other = surface(atoms, hkl, 1, vacuum=7.5)
                k = len(np.unique(other.positions[:, 2].round(6)))
                other = surface(atoms, hkl, count // k, vacuum=7.5)
                alt = ref.run(other.cell.array, other.positions)
                other_area = np.linalg.norm(np.cross(*other.cell.array[:2]))
                other_gamma = (
                    (alt["initial"] - len(other) / len(atoms) * base["energy"])
                    * 16.02176634
                    / (2 * other_area)
                )
                errors["reference_cut"] = abs(other_gamma - static)
                rec["reference_lammps_static"] = other_gamma
            batch.append(rec)
        if gammas:
            for rec, row, value in zip(batch, result.rows, fractions(gammas)):
                rec.update(lammps_fraction=value, canvas_fraction=row["area_fraction"])
                rec["errors"]["area_fraction"] = abs(value - row["area_fraction"])
        records.extend(batch)
    checks = {key: max(r["errors"].get(key, 0) for r in records) for key in LIMITS}
    report = dict(
        model=file,
        sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        a=a,
        lammps=ref.lmp.version(),
        records=records,
        limits=LIMITS,
        max_errors=checks,
        passed=all(checks[k] < v for k, v in LIMITS.items()),
    )
    (out / symbol / "comparison.json").write_text(json.dumps(report, indent=2))
    print("COMPARE", symbol, checks, report["passed"], flush=True)
    return report["passed"]


if __name__ == "__main__":
    models, out = map(Path, sys.argv[1:3])
    out.mkdir(parents=True, exist_ok=True)
    reference = Reference(out)
    results = [compare(el, models, out, reference) for el in sys.argv[3:] or MODELS]
    assert all(results)
