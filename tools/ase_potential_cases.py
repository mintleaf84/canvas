"""Small independent LJ and molecular dynamics cases."""

from __future__ import annotations

import json

import numpy as np

LJ_PARAMETERS = {"epsilon": 0.2, "sigma": 1.4, "rc": 3.0}
VELOCITY = [[0.0011, -0.0003, 0.0002], [-0.0011, 0.0003, -0.0002]]


def fixture(kind):
    """Return neutral coordinates, cell, masses and periodic flags."""
    cell = np.array([[8.0, 0, 0], [0.7, 7.4, 0], [0.4, 0.6, 7.0]])
    coordinates = [[0.13, 0.31, 0.43], [1.74, 0.56, 0.27]]
    flags = [True, True, True]
    if kind == "small-cell":
        cell *= 0.40
        coordinates[1] = [1.49, 1.21, 0.87]
    elif kind == "open":
        flags = [False] * 3
    elif kind == "open-zero":
        flags = [False] * 3
        cell *= 0
    elif kind == "partial":
        flags = [True, False, True]
        coordinates[1] = [7.47, 0.56, 0.27]
    return {"cell": cell.tolist(), "positions": coordinates,
            "symbols": ["Ar", "Ar"], "pbc": flags, "velocity_ang_fs": VELOCITY,
            "masses_amu": [39.95, 39.95], "parameters": LJ_PARAMETERS}


def calculator_objects(provider, inputs):
    """Construct each provider from exactly the same neutral state."""
    if provider == "ase":
        from ase import Atoms, units
        from ase.calculators.lj import LennardJones

        class Counted(LennardJones):
            calls = 0

            def calculate(self, *args, **kwargs):
                self.calls += 1
                return super().calculate(*args, **kwargs)

        structure = Atoms(
            inputs["symbols"], positions=inputs["positions"], cell=inputs["cell"],
            pbc=inputs["pbc"], masses=inputs["masses_amu"],
        )
        structure.set_velocities(np.array(inputs["velocity_ang_fs"]) / units.fs)
        calculator = Counted(**inputs["parameters"], smooth=False)
        structure.calc = calculator
    else:
        from canvas import Structure
        from canvas.potentials.lennard_jones import LennardJonesPotential

        class Counted(LennardJonesPotential):
            calls = 0

            def compute(self, *args, **kwargs):
                self.calls += 1
                return super().compute(*args, **kwargs)

        structure = Structure(
            inputs["cell"], inputs["symbols"], inputs["positions"], True,
            velocities=inputs["velocity_ang_fs"], pbc=inputs["pbc"],
        )
        np.testing.assert_allclose(structure.masses, inputs["masses_amu"], rtol=0,
                                   atol=1e-12)
        params = inputs["parameters"]
        calculator = Counted(epsilon=params["epsilon"], sigma=params["sigma"],
                             cutoff=params["rc"])
    return structure, calculator


def begin(provider, directory, kind, **options):
    """Record an input before invoking the backend."""
    inputs = {**fixture(kind), **options}
    (directory / "input.json").write_text(json.dumps(inputs, indent=2))
    return calculator_objects(provider, inputs)


def metric(directory, calculator):
    """Record actual force calculations, including cached ASE semantics."""
    (directory / "metrics.json").write_text(
        json.dumps({"force_evaluations": calculator.calls})
    )


def evaluate_lj(kind):
    """Compare the shifted 12–6 potential, naturally excluding open-cell stress."""
    def run(provider, directory):
        structure, calculator = begin(provider, directory, kind)
        use_stress = any(fixture(kind)["pbc"])
        try:
            if provider == "ase":
                energy = structure.get_potential_energy()
                forces = structure.get_forces()
                stress = structure.get_stress(voigt=False) if use_stress else None
            else:
                energy, forces, stress = calculator.compute(
                    structure, compute_stress=use_stress
                )
            return {"total_energy": energy, "force": forces, "stress": stress}
        finally:
            metric(directory, calculator)
    return run


def integrate(mode, steps, *, schema_controls=False):
    """Compare Verlet and weak coupling with explicitly matched update order."""
    def run(provider, directory):
        dt, target, tau_t, tau_p, beta, pressure = 0.5, 55.0, 25., 100., 0.05, 1.5
        chain, loops, probability = 3, 1, 0.
        if schema_controls:
            tau_t, tau_p, pressure, beta = 17., 77., 2.2, .005
            chain, loops, probability = 4, 2, .45
        if mode in ("mtk", "mtk-matched"):
            tau_p = tau_t
        structure, calculator = begin(
            provider, directory, "large-cell", steps=steps, timestep_fs=dt,
            mode=mode, seed=1981, target_k=target, taut_fs=tau_t, taup_fs=tau_p,
            compressibility_gpa_inv=beta, pressure_gpa=pressure,
            **({"chain": chain, "loops": loops, "collision_probability": probability}
               if schema_controls else {}),
        )
        output = []
        try:
            if provider == "ase":
                from ase import units
                from ase.md.nvtberendsen import NVTBerendsen
                from ase.md.verlet import VelocityVerlet

                if mode == "langevin":
                    from ase.md.langevinbaoab import LangevinBAOAB

                    dynamics = LangevinBAOAB(
                        structure, dt * units.fs, temperature_K=target,
                        T_tau=tau_t * units.fs, rng=1981,
                    )
                elif mode == "andersen-off":
                    if not schema_controls:
                        from ase.md.andersen import Andersen

                        dynamics = Andersen(
                            structure, dt * units.fs, temperature_K=target,
                            andersen_prob=0., fixcm=False, rng=np.random.default_rng(1981),
                        )
                    else:
                        dynamics = VelocityVerlet(structure, dt * units.fs)
                        collisions = np.random.default_rng(1981)
                elif mode in ("mtk", "mtk-matched"):
                    from ase.md.nose_hoover_chain import IsotropicMTKNPT

                    thermal_target = target
                    if mode == "mtk-matched":
                        # CANVAS uses kB in the post-2019 SI definition.
                        thermal_target *= 8.617333262e-5 / units.kB
                    dynamics = IsotropicMTKNPT(
                        structure, dt * units.fs, temperature_K=thermal_target,
                        pressure_au=pressure * units.GPa, tdamp=tau_t * units.fs,
                        pdamp=tau_p * units.fs,
                    )
                    if mode == "mtk-matched":
                        # Explicitly align the first barostat thermostat mass.
                        # ASE 3.29.0 defaults to 9 kBT pdamp² for this scalar chain.
                        dynamics._barostat._R[0] /= 9
                elif mode == "bussi":
                    from ase.md.bussi import Bussi

                    dynamics = Bussi(
                        structure, dt * units.fs, temperature_K=target,
                        taut=tau_t * units.fs, rng=np.random.default_rng(1981),
                    )
                elif mode == "nhc":
                    from ase.md.nose_hoover_chain import NoseHooverChainNVT

                    dynamics = NoseHooverChainNVT(
                        structure, dt * units.fs, temperature_K=target,
                        tdamp=tau_t * units.fs, tchain=chain, tloop=loops,
                    )
                elif mode == "nvt":
                    dynamics = NVTBerendsen(
                        structure, dt * units.fs, temperature_K=target,
                        taut=tau_t * units.fs, fixcm=False,
                    )
                else:
                    dynamics = VelocityVerlet(structure, dt * units.fs)
                for _ in range(steps):
                    if mode == "npt":
                        # Compare the CANVAS (volume update) formulation using
                        # ASE forces, stresses, and Verlet, not ASE's linear
                        # lattice-scale approximation to the volume update.
                        temp = structure.get_temperature()
                        scale = np.clip(np.sqrt(1 + dt / tau_t * (target/temp-1)),
                                        0.8, 1.2)
                        structure.set_momenta(scale * structure.get_momenta())
                        current = -np.trace(structure.get_stress(
                            voigt=False, include_ideal_gas=True
                        )) / (3 * units.GPa)
                        mu = np.clip(np.cbrt(1 + dt/tau_p * beta * (current-pressure)),
                                     0.95, 1.05)
                        structure.set_cell(structure.cell.array * mu, scale_atoms=True)
                    dynamics.run(1)
                    if mode == "andersen-off" and schema_controls:
                        mask = collisions.random(len(structure)) < probability
                        velocities = structure.get_velocities()
                        spread = np.sqrt(8.617333262e-5 * target / structure.get_masses())
                        velocities[mask] = (collisions.normal(size=(mask.sum(), 3))
                                            * spread[mask, None])
                        structure.set_velocities(velocities)
                    output.append({
                        "positions": structure.get_positions(),
                        "velocity": structure.get_velocities() * units.fs,
                        "cell": structure.cell.array.copy(),
                        "kinetic_energy": structure.get_kinetic_energy(),
                        "potential_energy": structure.get_potential_energy(),
                    })
            else:
                from canvas.core.structure import Structure
                from canvas.md.npt import BerendsenNPT, IsotropicMTKNPT
                from canvas.md.nve import VelocityVerlet
                from canvas.md.nvt import (
                    AndersenNVT, BerendsenNVT, BussiNVT, LangevinNVT, NoseHooverChainNVT,
                )

                structure = Structure.coerce(structure)
                params = {"timestep_fs": dt, "fix_com": False}
                cls = VelocityVerlet
                if mode != "nve":
                    cls = {"nvt": BerendsenNVT, "npt": BerendsenNPT,
                           "bussi": BussiNVT, "nhc": NoseHooverChainNVT,
                           "langevin": LangevinNVT, "andersen-off": AndersenNVT,
                           "mtk": IsotropicMTKNPT, "mtk-matched": IsotropicMTKNPT}[mode]
                    params.update(temperature_k=target)
                if mode in ("nvt", "npt", "bussi", "nhc", "mtk", "mtk-matched"):
                    params["taut_fs"] = tau_t
                if mode in ("bussi", "langevin", "andersen-off"):
                    params["seed"] = 1981
                if mode == "andersen-off":
                    params["collision_prob"] = 0.
                if mode == "langevin":
                    params["friction_per_fs"] = 1./tau_t
                if mode in ("mtk", "mtk-matched"):
                    params.update(pressure_gpa=pressure, taup_fs=tau_p)
                if mode == "npt":
                    params.update(pressure_gpa=pressure, taup_fs=tau_p,
                                  compressibility_gpa_inv=beta)
                if schema_controls:
                    from canvas.md.engine import MDEngine

                    ensemble = {"npt": "npt_berendsen", "nhc": "nvt_nhc",
                                "langevin": "nvt_langevin", "andersen-off": "nvt_andersen"}
                    engine = MDEngine(structure, calculator, {
                        "ensemble_type": ensemble[mode], "timestep_fs": dt,
                        "temperature_k": target, "fix_com": False, "random_seed": 1981,
                        "taut_fs": tau_t, "taup_fs": tau_p, "target_pressure": pressure,
                        "nhc_length": chain, "num_subcycles": loops,
                        "friction_per_fs": 1. / tau_t, "collision_prob": probability,
                    })
                    dynamics = engine.integrator
                else:
                    dynamics = cls(structure, calculator, **params)
                for _ in dynamics.irun(steps):
                    output.append({
                        "positions": dynamics.positions.copy(),
                        "velocity": dynamics.velocities.copy(),
                        "cell": dynamics.cell.copy(),
                        "kinetic_energy": dynamics.get_kinetic_energy(),
                        "potential_energy": dynamics.potential_energy,
                    })
            return output
        finally:
            metric(directory, calculator)
    return run


CASES = [
    (f"lj_{kind.replace('-', '_')}", "canvas.potentials.LennardJonesPotential.compute",
     "ase.calculators.lj.LennardJones", "direct",
     "total energy, force, configurational stress", "eV, eV/Å, eV/Å³",
     1e-10, 1e-8, evaluate_lj(kind))
    for kind in ("open", "open-zero", "large-cell", "small-cell", "partial")
] + [
    ("md_nve_short", "canvas.md.nve.VelocityVerlet", "ase.md.verlet.VelocityVerlet",
     "direct", "positions, velocities, energy and cell over 10 steps",
     "Å, Å/fs, eV", 1e-9, 1e-7, integrate("nve", 10)),
    ("md_nvt_berendsen", "canvas.md.nvt.BerendsenNVT",
     "ase.md.nvtberendsen.NVTBerendsen", "direct",
     "positions, velocities and energies over 10 steps", "Å, Å/fs, eV",
     1e-9, 1e-7, integrate("nvt", 10)),
    ("md_npt_berendsen_volume_step", "canvas.md.npt.BerendsenNPT",
     "ase.Atoms and ase.md.verlet.VelocityVerlet", "composite",
     "pressure-driven volume, positions and energy after 1 step", "Å, Å/fs, eV",
     1e-9, 1e-7, integrate("npt", 1)),
    ("md_nvt_bussi", "canvas.md.nvt.BussiNVT", "ase.md.bussi.Bussi", "direct",
     "matched seeded stochastic rescaling and Verlet over two steps",
     "Å, Å/fs, eV", 1e-9, 1e-7, integrate("bussi", 2)),
    ("md_nvt_nhc", "canvas.md.nvt.NoseHooverChainNVT",
     "ase.md.nose_hoover_chain.NoseHooverChainNVT", "direct",
     "Nose–Hoover chain and Verlet over two steps",
     "Å, Å/fs, eV", 1e-9, 1e-7, integrate("nhc", 2)),
    ("md_nvt_baoab", "canvas.md.nvt.LangevinNVT",
     "ase.md.langevinbaoab.LangevinBAOAB", "direct",
     "matched seeded Langevin noise and BAOAB over two steps",
     "Å, Å/fs, eV", 1e-9, 1e-7, integrate("langevin", 2)),
    ("md_andersen_verlet_limit", "canvas.md.nvt.AndersenNVT",
     "ase.md.andersen.Andersen", "ASE limiting case",
     "zero collision probability over two steps",
     "Å, Å/fs, eV", 1e-9, 1e-7, integrate("andersen-off", 2)),
    ("md_npt_isotropic_mtk", "canvas.md.npt.IsotropicMTKNPT",
     "ase.md.nose_hoover_chain.IsotropicMTKNPT", "direct",
     "isotropic MTK at equal thermostat and barostat damping times",
     "Å, Å/fs, eV", 1e-9, 1e-7, integrate("mtk", 2)),
    ("md_npt_isotropic_mtk_mass_matched", "canvas.md.npt.IsotropicMTKNPT",
     "ase.md.nose_hoover_chain.IsotropicMTKNPT", "matched chain parameters",
     "isotropic MTK at matched scalar barostat chain mass",
     "Å, Å/fs, eV", 1e-9, 1e-7, integrate("mtk-matched", 2)),
]
