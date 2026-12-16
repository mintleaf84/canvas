"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.md.engine
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. MDEngine:
   - Master execution orchestrator conforming to CANVAS engine specifications:
     `engine = MDEngine(struct, potential, params)`.
   - Dispatches sanitized parameters to specialized ensemble integrators
     (VelocityVerlet, Bussi, NoseHoover, Langevin, Andersen, MTK, Parrinello-Rahman).
   - Manages state recorders, console printing, and final trajectory serialization.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np

from canvas.core.structure import Structure
from canvas.md.base import BaseIntegrator, copy_md_structure
from canvas.potentials.capabilities import check_applicability
from canvas.md.checkpoint import MDCheckpoint, THERMO_FIELDS, TRAJECTORY_FIELDS
from canvas.md.initialization import thermalize_velocities
from canvas.md.nph import ParrinelloRahmanNPH
from canvas.md.npt import BerendsenNPT, IsotropicMTKNPT
from canvas.md.nve import VelocityVerlet
from canvas.md.nvt import AndersenNVT, BerendsenNVT, BussiNVT, LangevinNVT, NoseHooverChainNVT
from canvas.md.result import MDResult
from canvas.md.schema import sanitize_md_params


class MDEngine:
    """
    Master molecular dynamics workflow controller.
    """

    def __init__(
        self,
        struct: Structure,
        potential: Any,
        params: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.structure = copy_md_structure(struct)
        self.potential = potential
        from canvas.io.plot_config import load_plot_config
        self.plot_config = load_plot_config(
            params or {}, launch_dir=(params or {}).get('__config_directory__'),
        )
        for path in self.plot_config.files:
            print(f">>> [PlotConfig] Loaded: {path}")
        self.params = sanitize_md_params(params or {})
        self.params.update(dict(self.plot_config.values))
        from canvas.potentials import check_potential

        self.potential_info = check_potential(
            potential, self.structure, forces=True,
            stress=self.params["ensemble_type"].startswith(("npt", "nph")),
            heat=self.params["calculate_thermal_conductivity"],
        )
        notice = check_applicability(potential, "md")
        if notice and self.potential_info is not None:
            self.potential_info["applicability_warning"] = notice
        self._initial_structure = copy_md_structure(self.structure)
        self.integrator = self._build_integrator()

        # Recording history buffers
        self.time_history: List[float] = []
        self.epot_history: List[float] = []
        self.ekin_history: List[float] = []
        self.temp_history: List[float] = []
        self.press_history: List[float] = []
        self.pressure_tensor_history: List[np.ndarray] = []
        self.vol_history: List[float] = []
        self.conserved_history: List[float] = []
        self.traj_coords: List[np.ndarray] = []
        self.traj_cells: List[np.ndarray] = []
        self.traj_forces: List[np.ndarray] = []
        self.traj_velocities: List[np.ndarray] = []
        self.traj_times: List[float] = []
        self._equilibrated = False

    def _build_integrator(self) -> BaseIntegrator:
        """Instantiates the specific ensemble propagator based on the sanitized parameter configuration."""
        p = self.params
        ens = p["ensemble_type"]

        # Initialize velocities if temperature is requested
        if p["temperature_k"] > 0 and getattr(self.structure, "velocities", None) is None:
            thermalize_velocities(
                structure=self.structure,
                temperature_k=p["temperature_k"],
                zero_linear_momentum=p["fix_com"],
                zero_angular_momentum=p["zero_angular_momentum"],
                exact_temperature=p["exact_initial_temperature"],
                seed=p["random_seed"],
            )

        if ens == "nve":
            return VelocityVerlet(self.structure, self.potential, p["timestep_fs"], p["fix_com"])
        elif ens == "nvt_bussi":
            return BussiNVT(self.structure, self.potential, p["timestep_fs"], p["temperature_k"], p["taut_fs"], p["fix_com"], p["seed"])
        elif ens == "nvt_nhc":
            return NoseHooverChainNVT(self.structure, self.potential, p["timestep_fs"], p["temperature_k"], p["taut_fs"], p["chain_length"], p["num_subcycles"], p["fix_com"])
        elif ens == "nvt_langevin":
            return LangevinNVT(self.structure, self.potential, p["timestep_fs"], p["temperature_k"], p["friction_per_fs"], p["fix_com"], p["seed"])
        elif ens == "nvt_berendsen":
            return BerendsenNVT(self.structure, self.potential, p["timestep_fs"], p["temperature_k"], p["taut_fs"], p["fix_com"])
        elif ens == "nvt_andersen":
            return AndersenNVT(self.structure, self.potential, p["timestep_fs"], p["temperature_k"], p["collision_prob"], p["fix_com"], p["seed"])
        elif ens == "npt_mtk":
            return IsotropicMTKNPT(self.structure, self.potential, p["timestep_fs"], p["temperature_k"], p["pressure_gpa"], p["taut_fs"], p["taup_fs"], p["chain_length"], p["fix_com"], num_subcycles=p["num_subcycles"], cell_mode=p["cell_mode"])
        elif ens == "npt_berendsen":
            return BerendsenNPT(self.structure, self.potential, p["timestep_fs"], p["temperature_k"], p["pressure_gpa"], p["taut_fs"], p["taup_fs"], fix_com=p["fix_com"])
        elif ens == "nph_pr":
            return ParrinelloRahmanNPH(self.structure, self.potential, p["timestep_fs"], p["pressure_gpa"], p["taup_fs"], p["temperature_k"], p["fix_com"], cell_mode=p["cell_mode"])
        else:
            raise ValueError(f"Ensemble '{ens}' not implemented in factory.")

    def run(self) -> MDResult:
        """
        Executes the molecular dynamics trajectory loop with active state observers
        and returns the compiled MDResult container[cite: 12].

        The standard terminal logging is formatted as a fixed-width table strictly
        aligned to 80 characters for automated logging pipelines and terminal displays.
        """
        p = self.params
        log_interval = p["log_interval"]
        traj_interval = p["trajectory_interval"]

        for name in (*THERMO_FIELDS, *TRAJECTORY_FIELDS):
            getattr(self, name).clear()
        checkpoint = MDCheckpoint(self, self._initial_structure)
        resume = p.get("resume_calc", False)
        if resume:
            origin = checkpoint.restore()
            if type(origin) is not int or origin < 0:
                raise ValueError("Invalid production origin in MD checkpoint.")
        else:
            origin = self.integrator.step_count
            if not self._equilibrated:
                origin += p["equil_steps"]

        final_step = origin + p["steps"]
        if self.integrator.step_count > final_step:
            raise ValueError("MD total_steps is below the committed production step.")
        interval = p["checkpoint_interval"]
        self.integrator.run(0)
        if not resume:
            # Publish an empty observation boundary before reusing the journal.
            checkpoint.save(origin)
        if self.integrator.step_count < origin:
            for _ in self.integrator.irun(origin - self.integrator.step_count):
                if self.integrator.step_count % interval == 0:
                    checkpoint.save(origin)
        self._equilibrated = True

        # Define 80-character fixed-width table formatting borders and column headers
        table_sep = "+" + "-" * 8 + "+" + "-" * 11 + "+" + "-" * 10 + "+" + "-" * 15 + "+" + "-" * 14 + "+" + "-" * 15 + "+"
        table_hdr = f"| {'Step':^6} | {'Time (fs)':^9} | {'Temp (K)':^8} | {'E_pot (eV)':^13} | {'Press (GPa)':^12} | {'H_cons (eV)':^13} |"

        def record_observer(integ: BaseIntegrator) -> None:
            state = integ.get_state()
            self.time_history.append(state.time_fs)
            self.epot_history.append(state.potential_energy)
            self.ekin_history.append(state.kinetic_energy)
            self.temp_history.append(state.temperature_k)
            self.press_history.append(state.pressure_gpa)
            self.pressure_tensor_history.append(state.pressure_tensor_gpa.copy())
            self.vol_history.append(integ.get_volume())
            self.conserved_history.append(state.conserved_energy)

            # Record trajectory positions, cells, and forces at specified sampling intervals[cite: 12]
            if (integ.step_count - origin) % traj_interval == 0:
                self.traj_coords.append(state.positions.copy())
                self.traj_cells.append(state.cell.copy())
                self.traj_forces.append(state.forces.copy())
                self.traj_velocities.append(state.velocities.copy())
                self.traj_times.append(state.time_fs)

            # Output telemetry record formatted to exactly 80 columns
            if integ.step_count % log_interval == 0:
                print(
                    f"| {integ.step_count:6d} | {state.time_fs:9.1f} | {state.temperature_k:8.1f} | "
                    f"{state.potential_energy:13.4f} | {state.pressure_gpa:12.3f} | {state.conserved_energy:13.4f} |"
                )

        if not self.time_history:
            record_observer(self.integrator)

        print("=" * 80)
        print(f"{'CANVAS MOLECULAR DYNAMICS ENGINE EXECUTION':^80}")
        print(f"  Ensemble: {p['ensemble'].upper()} | Steps: {p['steps']} | dt: {p['timestep_fs']} fs")
        print("=" * 80)
        print(table_sep)
        print(table_hdr)
        print(table_sep)

        self.integrator.attach(record_observer, interval=1)
        try:
            checkpoint.save(origin)
            for _ in self.integrator.irun(final_step - self.integrator.step_count):
                if self.integrator.step_count % interval == 0:
                    checkpoint.save(origin)
            checkpoint.save(origin)
        finally:
            self.integrator._observers = [
                (cb, n) for cb, n in self.integrator._observers if cb is not record_observer
            ]
        print(table_sep)

        # Synchronize final trajectory state to Structure object[cite: 12]
        final_struct = self.structure.copy()
        final_struct.lattice = self.integrator.cell.copy()
        final_struct.cartesian_coords = self.integrator.positions
        final_struct.velocities = self.integrator.velocities.copy()

        # Compile and package simulation observables into MDResult container[cite: 12]
        result = MDResult(
            ensemble=p["ensemble"],
            time_points_fs=np.array(self.time_history, dtype=np.float64),
            potential_energies=np.array(self.epot_history, dtype=np.float64),
            kinetic_energies=np.array(self.ekin_history, dtype=np.float64),
            temperatures=np.array(self.temp_history, dtype=np.float64),
            pressures=np.array(self.press_history, dtype=np.float64),
            volumes=np.array(self.vol_history, dtype=np.float64),
            conserved_quantities=np.array(self.conserved_history, dtype=np.float64),
            trajectory_coords=np.array(self.traj_coords, dtype=np.float64),
            trajectory_cells=np.array(self.traj_cells, dtype=np.float64),
            trajectory_forces=np.array(self.traj_forces, dtype=np.float64),
            trajectory_velocities=(
                np.array(self.traj_velocities, dtype=np.float64) * 1e5
            ),
            velocity_unit="m/s",
            trajectory_times_fs=np.array(self.traj_times, dtype=np.float64),
            target_pressure_gpa=p["target_pressure"],
            target_temperature_k=p["temperature_k"],
            pbc=tuple(self.structure.pbc),
            cell_mode=p["cell_mode"],
            pressure_tensors_gpa=np.array(self.pressure_tensor_history),
            elements=list(self.structure.elements),
            final_structure=final_struct,
        )

        prefix = p["output_prefix"]
        result.save_ascii_summary(f"{prefix}_summary.txt")
        result.export_extxyz(f"{prefix}_trajectory.extxyz")

        # Selected analysis outputs share the native result and plotting settings.
        from canvas.md.analysis import export_selected_analyses
        plotter = None
        if p["auto_plot"]:
            from canvas.md.plotter import MDPlotter
            plotter = MDPlotter(result,plot_config=self.plot_config)
        if p["calculate_thermal_conductivity"]:
            from canvas.md.thermal import export_thermal

            export_thermal(result, self.potential, self.potential_info, p, plotter)
        exported_analyses = export_selected_analyses(result,p,plotter=plotter)
        if exported_analyses:
            print(f"  Selected MD analyses: {len(exported_analyses)} JSON files")

        if plotter is not None:
            plot_params={key:value for key,value in p.items() if key not in self.plot_config.values}
            plotter.plot_all(prefix,plot_params)

        print("\n" + "=" * 80)
        print(f"  Simulation completed successfully.")
        print(f"  Summary Report   : {prefix}_summary.txt")
        print(f"  Trajectory ExtXYZ: {prefix}_trajectory.extxyz")
        print("=" * 80 + "\n")

        return result
