"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Master workflow controller and task execution dispatcher. Coordinates
first-principles calculations, machine learning potentials, quasi-Newton
relaxations, lattice dynamics, spectral band unfolding, mechanical testing,
third-order non-linear elasticity, interfacial slip, Monte Carlo annealing,
quasi-harmonic thermodynamics (QHA), neural network potential training, and
symmetry-constrained crystal structure prediction (Crystor).

Theoretical & Algorithmic Foundations:
    1. Multi-Task Pipeline Execution Flow:
       Supports sequential task pipelining (e.g., 'opt -> phonon', 'crystor -> relax')
       where structural configurations are dynamically updated between steps.
    2. Transparent Parameter Delegation:
       The controller acts as an open-closed dispatch gateway.
    3. High-Precision Step Benchmarking:
       Measures wall-clock execution time per sub-task and logs cumulative pipeline runtime.
    4. Result Container Protocol:
       Standardizes execution outputs across all calculation modalities.
"""

from __future__ import annotations

from copy import deepcopy
import sys
import time
from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Union

from canvas.core.structure import Structure
from canvas.core.execution import execution_context, validate_execution_support
from canvas.potentials.base import BasePotential


_UNFOLDING_TASKS = ("unfold", "unfolding", "phonon_unfold", "phonon_unfolding", "ebs")


def _requires_no_potential(task, params):
    """Identify data-only calculations before any calculator is initialized."""
    return task in ("phase", "database", "battery", "free_energy", "local_structure") or _uses_imported_force_constants(
        task, params
    )


def _uses_imported_force_constants(task, params):
    """Return whether the task can run with externally supplied tensors alone."""
    if task in ("phonon", "phonons", "vibrational", *_UNFOLDING_TASKS):
        return bool(params.get("input_fc_file"))
    if not params.get("input_fc3_file"):
        return False

    from canvas.anharmonic.schema import TASK_ALIASES, _has_all_force_constants

    return task in ("anharmonic", *TASK_ALIASES) and _has_all_force_constants(params)


class CalculateController:
    """
    Unified calculation controller orchestrating task routing, intuitive
    constraint mapping, and engine execution across all CANVAS modalities.

    Supports deferred potential initialization via the `.setup()` method
    to allow seamless lazy-property binding on Structure instances.
    """

    def __init__(
        self,
        struct: Structure,
        potential: Optional[BasePotential] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.struct: Structure = Structure.coerce(struct)
        self.potential: Optional[BasePotential] = potential
        self.params: Dict[str, Any] = params or {}
        self.last_result: Optional[Any] = None

    def setup(
        self,
        potential: Optional[BasePotential] = None,
        **params: Any,
    ) -> CalculateController:
        """
        Configures or updates the underlying potential model and runtime parameters.
        """
        if potential is not None:
            self.potential = potential
        self.params.update(params)
        return self

    def run(
        self,
        task_type: Optional[Union[str, List[str]]] = None,
        **runtime_kwargs: Any,
    ) -> Any:
        """Dispatch the task sequence and optionally export its JSON receipt."""
        from canvas.io.plot_data import result_receipt

        receipt = runtime_kwargs.get('result_json_file', self.params.get('result_json_file'))
        with result_receipt(receipt):
            return self._run(task_type, **runtime_kwargs)

    def _run(self, task_type, **runtime_kwargs):
        """
        Dispatches and executes the requested simulation workflows with runtime tracking.
        Seamlessly propagates optimized coordinates across multi-task execution chains.
        """
        combined_params: Dict[str, Any] = {**self.params, **runtime_kwargs}
        config_sources = combined_params.pop("__config_sources__", getattr(self.params, "sources", {}))
        raw_tasks = task_type or combined_params.get("task_type", "single_point")

        # Parse task sequence supporting commas, arrows (->), and lists
        if isinstance(raw_tasks, str):
            clean_str = raw_tasks.replace("->", " ").replace(",", " ")
            task_list = [t.strip().lower() for t in clean_str.split() if t.strip()]
        else:
            task_list = [str(t).strip().lower() for t in raw_tasks if str(t).strip()]

        # Tasks that can run without a pre-configured potential or manage their own potential
        no_pot_tasks = (
            "train",
            "training",
            "finetune",
            "fine_tune",
            "crystor",
            "crystal_predictor",
            "csp",
        )
        is_pot_exempt = False
        scopes = combined_params.get("__task_parameters__", {})
        if task_list:
            is_pot_exempt = all(
                task in no_pot_tasks or _requires_no_potential(
                    task, {**combined_params, **scopes.get(task, {})}
                )
                for task in task_list
            )

        if (self.potential is None and not is_pot_exempt and task_list
                and all(task in _UNFOLDING_TASKS for task in task_list)):
            from canvas.unfolding.workflow import unfolding_disabled

            is_pot_exempt = all(
                unfolding_disabled(task, {**combined_params, **scopes.get(task, {})})
                for task in task_list
            )
        if self.potential is None and not is_pot_exempt:
            raise RuntimeError(
                "Cannot execute calculation: No potential model configured. "
                "Call struct.calculate.setup(potential=...) prior to run()."
            )

        current_struct = self.struct
        last_result = None
        total_tasks = len(task_list)
        pipeline_start_time = time.time()

        for idx, task in enumerate(task_list, start=1):
            sys.stdout.write(
                f"\n>>> [CalculateController] Task [{idx}/{total_tasks}]: "
                f"Launching '{task.upper()}' ...\n"
            )
            sys.stdout.flush()

            task_start_time = time.time()
            scoped = combined_params.get("__task_parameters__", {}).get(task, {})
            task_params = {**combined_params, **scoped}
            if config_sources and "unfold_supercell" not in runtime_kwargs and task in _UNFOLDING_TASKS:
                task_params["__config_sources__"] = config_sources
            plot_context = nullcontext()
            if "__config_directory__" in task_params:
                from canvas.io.plot_config import DEFAULTS, load_plot_config
                from canvas.io.plot_runtime import plot_config_context

                plot_overrides = {
                    key: value
                    for key, value in task_params.items()
                    if key in DEFAULTS or key == "plot_config_file"
                }
                config = load_plot_config(
                    plot_overrides,
                    launch_dir=task_params["__config_directory__"],
                )
                plot_context = plot_config_context(config)
            resources = validate_execution_support(task_params, task)
            if resources["inference_batch"] > 1:
                validator = getattr(self.potential, "validate_batch_forces", None)
                if not callable(validator):
                    raise ValueError(
                        "The selected potential does not support inference_batch"
                    )
                validator()
            if (
                resources["cpu_threads"] is not None
                or resources["num_workers"] > 1
                or resources["inference_batch"] > 1
            ):
                print(
                    f">>> [Execution] cpu_threads={resources['cpu_threads']}, "
                    f"num_workers={resources['num_workers']}, "
                    f"inference_batch={resources['inference_batch']}"
                )
            from canvas.io.plot_data import _record_potential, record_task, task_files

            self._potential_info = None

            before = task_files(task_params)
            with execution_context(task_params), plot_context:
                last_result = self._dispatch_task(task, current_struct, task_params)
            after = task_files(task_params)
            record_task(task, last_result,
                        (path for path, state in after.items() if before.get(path) != state))
            _record_potential(self._potential_info)
            task_elapsed = time.time() - task_start_time

            sys.stdout.write(
                f">>> [CalculateController] Task '{task.upper()}' finished in {task_elapsed:.2f} s.\n"
            )
            sys.stdout.flush()

            # State propagation: Extract updated geometry if produced by the task
            if hasattr(last_result, "structure") and isinstance(
                last_result.structure, Structure
            ):
                current_struct = last_result.structure
            elif hasattr(last_result, "lowest_energy_structure") and isinstance(
                last_result.lowest_energy_structure, Structure
            ):
                current_struct = last_result.lowest_energy_structure
            elif hasattr(last_result, "transition_state") and isinstance(
                last_result.transition_state, Structure
            ):
                current_struct = last_result.transition_state
            elif hasattr(last_result, "final_structure") and isinstance(
                last_result.final_structure, Structure
            ):
                current_struct = last_result.final_structure
            elif hasattr(last_result, "structures") and last_result.structures:
                # Crystor result propagation: forward the ground-state/first configuration downstream
                current_struct = last_result.structures[0]
            elif isinstance(last_result, Structure):
                current_struct = last_result

            # Synchronize controller's parent structure in-place
            self.struct.lattice = current_struct.lattice.copy()
            self.struct.cartesian_coords = current_struct.cartesian_coords.copy()
            self.struct.elements = list(current_struct.elements)
            if (
                hasattr(current_struct, "selective_mask")
                and current_struct.selective_mask is not None
            ):
                self.struct.selective_mask = current_struct.selective_mask.copy()
            self.struct.pbc_dimension = current_struct.pbc_dimension
            self.struct._pbc = tuple(current_struct.pbc)
            self.struct._site_properties = {
                key: value.copy()
                for key, value in current_struct._site_properties.items()
            }
            self.struct.info = deepcopy(current_struct.info)
            self.struct.atom_counts = deepcopy(current_struct.atom_counts)
            self.struct.comment = current_struct.comment

        pipeline_elapsed = time.time() - pipeline_start_time
        if total_tasks > 1:
            sys.stdout.write(
                f"\n>>> [CalculateController] All {total_tasks} pipeline tasks completed "
                f"in {pipeline_elapsed:.2f} s.\n\n"
            )
            sys.stdout.flush()

        self.last_result = last_result
        return last_result

    def _dispatch_task(
        self,
        task: str,
        current_struct: Structure,
        params: Dict[str, Any],
    ) -> Any:
        """
        Routes execution to specialized task engines.
        """
        # ----------------------------------------------------------------------
        if task == "free_energy":
            from canvas.free_energy import run_free_energy

            return run_free_energy(params)
        if task == "battery":
            from canvas.battery import run_battery

            return run_battery(params)
        if task == "database":
            from canvas.database import run_database

            return run_database(params)
        if task == "phase":
            from canvas.phase import run_phase

            return run_phase(params)
        if task == "local_structure":
            from canvas.local_structure import analyze_structure

            return analyze_structure(current_struct, params)
        if task == "atomistic":
            from canvas.atomistic import run_atomistic

            return run_atomistic(current_struct, self.potential, params)
        if task == "validation":
            from canvas.validation import run_validation

            return run_validation(current_struct, self.potential, params)
        if task == "convergence":
            from canvas.convergence import run_convergence

            return run_convergence(current_struct, self.potential, params)
        # MD performs the same check after resolving its ensemble and selectors.
        # MC removes vacancy placeholders before evaluating physical atoms.
        if (
            self.potential is not None
            and current_struct is not None
            and task not in (
                "md", "molecular_dynamics", "train", "training", "finetune",
                "fine_tune", "crystor", "crystal_predictor", "csp",
            )
            and not (
                task in ("mc", "monte_carlo", "anneal", "annealing", "lmc")
                and "Vac" in current_struct.elements
            )
            and not _uses_imported_force_constants(task, params)
        ):
            from canvas.io.json_config import canonical_task
            from canvas.potentials import check_potential

            kind = canonical_task(task)

            needs_stress = kind in ("soec", "toec", "tensile")
            if kind == "relax" and any(current_struct.pbc):
                from canvas.relax.schema import resolve_relax_params

                needs_stress = resolve_relax_params(params)["relax_cell"]
            self._potential_info = check_potential(
                self.potential, current_struct,
                forces=task in ("forces", "single_point", "sp") or kind in (
                    "relax", "phonon", "neb", "qha", "sscha", "anharmonic",
                    "unfolding", "coexistence",
                ),
                stress=needs_stress,
            )

        # 1. Structural Relaxation / Geometry Optimization
        # ----------------------------------------------------------------------
        if task in ("opt", "relax", "relaxation", "geometry_optimization"):
            from canvas.relax.engine import RelaxEngine

            relax_engine = RelaxEngine(
                struct=current_struct,
                potential=self.potential,
                params=params,
            )
            result = relax_engine.run()

            if params.get("return_structure", False):
                return result.structure
            return result

        # ----------------------------------------------------------------------
        # 2. Single Point Energy, Force & Stress Evaluation
        # ----------------------------------------------------------------------
        elif task in ("single_point", "sp", "energy", "forces"):
            energy, forces, stress = self.potential.compute(current_struct)
            return {
                "energy": float(energy),
                "forces": forces.copy(),
                "stress": None if stress is None else stress.copy(),
                "virial": None if stress is None or not any(current_struct.pbc)
                else -current_struct.volume * stress,
            }

        elif task == "fracture":
            from canvas.fracture.engine import FractureEngine

            return FractureEngine(current_struct, self.potential, params).run()
        elif task == "segregation":
            from canvas.segregation.engine import SegregationEngine

            return SegregationEngine(current_struct, self.potential, params).run()
        elif task == "interface":
            from canvas.interface.engine import InterfaceEngine

            return InterfaceEngine(current_struct, self.potential, params).run()

        elif task == "surface":
            from canvas.surface.engine import SurfaceEngine

            return SurfaceEngine(current_struct, self.potential, params).run()

        elif task in ("defect", "defects"):
            from canvas.defect.engine import DefectEngine

            return DefectEngine(current_struct, self.potential, params).run()

        # ----------------------------------------------------------------------
        # 3. Multi-Ensemble Molecular Dynamics Simulation
        # ----------------------------------------------------------------------
        elif task == "coexistence":
            from canvas.coexistence.engine import run_coexistence

            return run_coexistence(current_struct, self.potential, params)

        elif task in ("md", "molecular_dynamics"):
            from canvas.md.engine import MDEngine

            md_engine = MDEngine(
                struct=current_struct,
                potential=self.potential,
                params=params,
            )
            self._potential_info = md_engine.potential_info
            return md_engine.run()

        # ----------------------------------------------------------------------
        # 4. Lattice Monte Carlo & Simulated Annealing
        # ----------------------------------------------------------------------
        elif task in ("mc", "monte_carlo", "anneal", "annealing", "lmc"):
            from canvas.mc.engine import run_mc_workflow

            result = run_mc_workflow(current_struct, self.potential, params)

            if params.get("return_structure", False):
                return getattr(
                    result, "lowest_energy_structure", result.final_structure
                )
            return result

        # ----------------------------------------------------------------------
        # 5. Harmonic Lattice Dynamics (Phonon Dispersion Engine)
        # ----------------------------------------------------------------------
        elif task in ("phonon", "phonons", "vibrational"):
            from canvas.phonon.engine import PhononEngine

            phonon_engine = PhononEngine(
                struct=current_struct,
                potential=self.potential,
                params=params,
            )
            path_def = params.get("qpath_segments", None)
            return phonon_engine.run(path_definition=path_def)

        # ----------------------------------------------------------------------
        # 5.b Anharmonic Lattice Dynamics & Third-Order IFC3 Engine
        # ----------------------------------------------------------------------
        elif task in (
            "anharmonic",
            "anharmonicity",
            "ifc3",
            "third_order",
            "three_phonon",
        ):
            from canvas.anharmonic.engine import AnharmonicEngine

            anharmonic_engine = AnharmonicEngine(
                struct=current_struct,
                potential=self.potential,
                params=params,
            )
            return anharmonic_engine.run()

        # ----------------------------------------------------------------------
        # 5.c Self-Consistent Harmonic Approximation (SSCHA Quantum Engine)
        # ----------------------------------------------------------------------
        elif task in ("sscha", "scha", "qsca", "quantum_phonon"):
            from canvas.sscha.engine import SSCHAEngine

            sscha_engine = SSCHAEngine(
                struct=current_struct,
                potential=self.potential,
                params=params,
            )
            return sscha_engine.run()

        # ----------------------------------------------------------------------
        # 6. Elastic Constants & Second-Order Mechanical Moduli (SOEC)
        # ----------------------------------------------------------------------
        elif task in ("elastic", "elasticity", "c_ij", "soec"):
            from canvas.soec.engine import SOECEngine

            elastic_engine = SOECEngine(
                struct=current_struct,
                potential=self.potential,
                params=params,
            )
            return elastic_engine.run()

        # ----------------------------------------------------------------------
        # 7. Third-Order Elastic Constants & Non-Linear Elasticity (TOEC)
        # ----------------------------------------------------------------------
        elif task in ("toec", "third_order_elastic", "c_ijk", "nonlinear_elastic"):
            from canvas.toec.engine import TOECEngine

            toec_engine = TOECEngine(
                struct=current_struct,
                potential=self.potential,
                params=params,
            )
            return toec_engine.run()

        # ----------------------------------------------------------------------
        # 8. Equation of State (EOS) Fitting
        # ----------------------------------------------------------------------
        elif task in ("eos", "equation_of_state"):
            from canvas.eos.engine import EOSEngine

            eos_engine = EOSEngine(
                struct=current_struct,
                potential=self.potential,
                params=params,
            )
            return eos_engine.run()

        # ----------------------------------------------------------------------
        # 9. Uniaxial / Biaxial Tensile & In-Plane Shear Deformation
        # ----------------------------------------------------------------------
        elif task in ("tensile", "shear", "stress_strain", "deformation"):
            from canvas.tensile.engine import TensileEngine

            tensile_engine = TensileEngine(
                struct=current_struct,
                potential=self.potential,
                params=params,
            )
            return tensile_engine.run()

        # ----------------------------------------------------------------------
        # 10. Generalized Stacking Fault Energy (GSFE / gamma-Surface)
        # ----------------------------------------------------------------------
        elif task in ("gsfe", "sfe", "stacking_fault", "gamma"):
            from canvas.gsfe.engine import GSFEngine

            gsfe_engine = GSFEngine(
                struct=current_struct,
                potential=self.potential,
                params=params,
            )
            return gsfe_engine.run()

        # ----------------------------------------------------------------------
        # 11. Phonon Band Unfolding & Effective Band Structure (EBS)
        # ----------------------------------------------------------------------
        elif task in _UNFOLDING_TASKS:
            from canvas.unfolding.workflow import run_unfolding

            return run_unfolding(current_struct, self.potential, params)

        # ----------------------------------------------------------------------
        # 12. Nudged Elastic Band (NEB / CI-NEB Transition State Search)
        # ----------------------------------------------------------------------
        elif task in ("neb", "ci_neb", "climbing_image", "transition_state"):
            from canvas.neb.engine import NEBEngine

            neb_engine = NEBEngine(
                struct=current_struct,
                potential=self.potential,
                params=params,
            )
            return neb_engine.run()

        # ----------------------------------------------------------------------
        # 13. Quasi-Harmonic Approximation (QHA Thermodynamics)
        # ----------------------------------------------------------------------
        elif task in ("qha", "quasiharmonic", "quasi_harmonic", "thermal_expansion"):
            from canvas.qha.engine import QHAEngine

            qha_engine = QHAEngine(
                struct=current_struct,
                potential=self.potential,
                params=params,
            )
            return qha_engine.run()

        # ----------------------------------------------------------------------
        # 14. Neural Network Potential Training & Fine-Tuning
        # ----------------------------------------------------------------------
        elif task in ("train", "training", "finetune", "fine_tune"):
            from canvas.train.engine import TrainEngine

            train_engine = TrainEngine(params=params)
            return train_engine.run()

        # ----------------------------------------------------------------------
        # 15. Crystal Structure Prediction & Generation (Crystor / AIRSS)
        # ----------------------------------------------------------------------
        elif task in ("crystor", "crystal_predictor", "csp"):
            from canvas.crystor.engine import CrystorEngine

            crystor_engine = CrystorEngine(
                params=params,
                potential=self.potential,
            )
            return crystor_engine.run()

        # ----------------------------------------------------------------------
        # Fallback for Unknown Task
        # ----------------------------------------------------------------------
        else:
            raise ValueError(f"Unknown or unsupported calculation task: '{task}'")
