"""Compare native LJ and EAM currents with LAMMPS on identical NVE frames."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

from lammps import lammps
import numpy as np
from scipy.constants import Boltzmann, elementary_charge

from canvas import EAMPotential, LennardJonesPotential, MDEngine, Structure
from canvas.core.builder import StructureBuilder

HERE = Path(__file__).resolve().parent


def compare(symbol, model, out):
    """Use native LAMMPS per-atom computes and direct lag sums as references."""
    folder = out / symbol
    folder.mkdir(parents=True, exist_ok=False)
    if symbol == "Ar":
        cell = Structure.from_poscar(HERE.parent / "md_Ar/initial.POSCAR")
        pot = LennardJonesPotential(0.01032, 3.405, 5.5)
        pair = (
            "pair_style lj/cut 5.5\npair_coeff * * 0.01032 3.405\npair_modify shift yes"
        )
    else:
        unit = Structure.from_poscar(HERE.parent / "interface/Cu.vasp")
        cell = StructureBuilder.make_supercell(unit, [2, 2, 2])[0]
        pot = EAMPotential(model)
        pair = f'pair_style eam/alloy\npair_coeff * * "{model}" Cu'
    settings = dict(
        ensemble_type="nve",
        total_steps=64,
        equil_steps=16,
        timestep_fs=1.0,
        traj_interval=2,
        random_seed=7,
        temperature_k=30.0 if symbol == "Ar" else 300.0,
        calculate_thermal_conductivity=True,
        heat_max_lag=12,
        auto_plot=False,
        output_prefix=str(folder / "md"),
        checkpoint_file=str(folder / "restart.json"),
    )
    (folder / "settings.json").write_text(json.dumps(settings, indent=2))
    result = MDEngine(cell, pot, settings).run()
    data = result.thermal_conductivity
    n = cell.num_atoms
    length = cell.lattice[0, 0]
    mass = cell.masses[0]
    lmp = lammps(cmdargs=["-screen", "none", "-log", str(folder / "lammps.log")])
    print("LAMMPS", lmp.version(), symbol, mass)
    lmp.commands_string(f"""units metal
atom_style atomic
atom_modify map array sort 0 0
boundary p p p
region box block 0 {length} 0 {length} 0 {length} units box
create_box 1 box
mass 1 {mass}
{pair}
compute ke all ke/atom
compute peatom all pe/atom
compute s all stress/atom NULL virial
compute j all heat/flux ke peatom s
thermo_style custom step pe temp c_j[1] c_j[2] c_j[3]
""")
    records = []
    reference = []
    temps = []
    for k, (xyz, velocity) in enumerate(
        zip(result.trajectory_coords, result.velocities_m_s)
    ):
        cell.cartesian_coords = xyz
        pe, virial = pot.atomic_energy_virial(cell)
        energy, _, stress = pot.compute(cell)
        np.testing.assert_allclose(pe.sum(), energy, atol=1e-10, rtol=0)
        np.testing.assert_allclose(
            virial.sum(axis=0), -stress * cell.volume, atol=1e-9, rtol=0
        )
        v = (velocity - velocity.mean(axis=0)) * 0.01
        if k:
            lmp.command("delete_atoms group all")
        assert (
            lmp.create_atoms(
                n,
                list(range(1, n + 1)),
                [1] * n,
                (xyz % length).ravel().tolist(),
                v.ravel().tolist(),
            )
            == n
        )
        lmp.command("run 0 post no")
        ids = np.argsort(lmp.numpy.extract_atom("id")[:n])
        other_pe = lmp.numpy.extract_compute("peatom", 1, 1)[:n][ids]
        other_vir = -lmp.numpy.extract_compute("s", 1, 2)[:n][ids] / 1602176.5
        current = lmp.numpy.extract_compute("j", 0, 1)[:3].copy()
        reference.append(current)
        temps.append(lmp.get_thermo("temp"))
        for name, x, y, atol in (
            ("site_energy_eV", pe, other_pe, 1e-9),
            (
                "site_virial_eV",
                virial[:, [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]],
                other_vir,
                1e-8,
            ),
            ("current_eV_A_ps", data["heat_current_ev_a_ps"][k], current, 1e-7),
        ):
            record(records, k, name, x, y, atol)
    lmp.close()
    j = np.array(reference)
    acf = np.array([j[: len(j) - i].T @ j[i:] / (len(j) - i) for i in range(13)])
    temperature = np.mean(temps)
    # LAMMPS metal units use older mass and Boltzmann constants.
    record(records, 0, "mean_temperature_K", data["temperature_k"], temperature, 5e-4)
    factor = (elementary_charge * 100) ** 2 / (
        Boltzmann * temperature**2 * length**3 * 1e-30
    )
    tensor = np.zeros_like(acf)
    tensor[1:] = np.cumsum((acf[1:] + acf[:-1]) * 1e-15 * factor, axis=0)
    for k in range(13):
        record(records, k, "hcacf", data["hcacf_ev2_a2_ps2"][k], acf[k], 2e-6)
        record(
            records,
            k,
            "kappa_W_m_K",
            data["cumulative_kappa_w_m_k"][k],
            tensor[k],
            2e-6,
        )
        record(
            records,
            k,
            "trace_over_3_W_m_K",
            data["isotropic_w_m_k"][k],
            np.trace(tensor[k]) / 3,
            2e-6,
        )
    with (folder / "paired.csv").open("w", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=list(records[0]))
        table.writeheader()
        table.writerows(records)
    for name in sorted({r["property"] for r in records}):
        selected = [r for r in records if r["property"] == name]
        print(symbol, name, max(selected, key=lambda r: r["difference"]))
    print(symbol, "last", records[-1], flush=True)
    return all(r["passed"] for r in records)


def record(rows, step, name, x, y, atol):
    """Compare every component and preserve the full numerical evidence."""
    x, y = np.asarray(x), np.asarray(y)
    assert x.shape == y.shape
    for index in np.ndindex(x.shape):
        a, b = float(x[index]), float(y[index])
        diff = abs(a - b)
        rows.append(
            dict(
                property=name,
                frame_or_lag=step,
                index=str(index),
                canvas=a,
                lammps=b,
                difference=diff,
                limit=atol,
                passed=diff <= atol,
            )
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    model, out = (Path(s).resolve() for s in sys.argv[1:3])
    print("CuNi.eam.alloy SHA256", sha256(model.read_bytes()).hexdigest())
    checks = [compare(symbol, model, out) for symbol in ("Ar", "Cu")]
    assert all(checks), checks
