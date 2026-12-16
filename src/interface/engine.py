"""Coherent work of adhesion and periodic interface excess energy."""

from pathlib import Path

import numpy as np

from canvas.core.structure import Structure, write_extxyz
from canvas.interface.builder import build_blocks, stack
from canvas.interface.cutoff import refine_cutoff
from canvas.interface.result import InterfaceResult
from canvas.interface.schema import resolve_interface_params
from canvas.io.plot_config import load_plot_config
from canvas.relax.optimizer import StructureOptimizer
from canvas.surface.energy import evaluate
from canvas.surface.stress import J_M2


class InterfaceEngine:
    """Match an upper lattice onto a fixed substrate and scan registry shifts."""

    def __init__(self, struct, potential, params=None, *, upper=None, **kwargs):
        p = resolve_interface_params({**(params or {}), **kwargs, "upper": upper})
        self.lower = Structure.coerce(struct).copy()
        if p["interface_type"] == "grain_boundary":
            if upper is not None:
                raise ValueError("Grain boundaries use a single crystal input")
            self.upper = self.lower.copy()
        elif upper is not None:
            if p["upper_structure"]:
                raise ValueError("Choose either upper or upper_structure")
            self.upper = Structure.coerce(upper).copy()
        else:
            self.upper = Structure.from_file(p["upper_structure"], backend="native")
        self.params = p
        self.potential = potential

    def _evaluate(self, struct, relax):
        """Optionally minimize normal forces while preserving lateral registry."""
        p = self.params
        status = None
        if relax:
            struct = struct.copy()
            struct.selective_mask[:, :2] = False
            opt = StructureOptimizer(
                struct,
                self.potential,
                relax_mode="positions",
                relax_cell=False,
                relax_atoms=True,
                optimizer_type="lbfgs",
                relax_method="fire_lbfgs",
                force_tol=p["force_tol"],
                max_iters=p["max_iters"],
                print_interval=0,
                output_structure=False,
                traj_interval=0,
                verbose=False,
            )
            struct = opt.run()
            if not opt.result or not opt.result.converged:
                used = opt.result.total_steps if opt.result else 0
                recovered = None
                if p["interface_type"] == "adhesion" and opt.result:
                    recovered = refine_cutoff(
                        struct,
                        self.potential,
                        p["force_tol"],
                        p["max_iters"] - used,
                        validate=opt._validate_geometry,
                    )
                if recovered is None:
                    raise RuntimeError(
                        "Normal relaxation did not converge. "
                        f"Fmax={opt.curr_f} eV/A, steps={used} "
                        f"{opt.termination_reason}"
                    )
                struct, status = recovered
                status["total_steps"] = used + status["refinement_steps"]
        energy, forces, _ = evaluate(self.potential, struct)
        return struct, energy, float(abs(forces[:, 2]).max()), status

    def run(self) -> InterfaceResult:
        """Evaluate each matched reference once and rank all tested translations."""
        p = self.params
        mode = p["interface_type"]
        periodic = mode != "adhesion"
        contacts = 2 if periodic else 1
        prefix = p["output_prefix"]
        folder = Path(f"{prefix}_interface")
        blocks, bulk, match = build_blocks(self.lower, self.upper, p)
        area = float(np.linalg.det(blocks[0].lattice[:2, :2]))
        folder.mkdir(parents=True, exist_ok=True)
        references = []
        for i, ref in enumerate(bulk if periodic else blocks):
            target, energy, _, status = self._evaluate(
                ref, p["relax_atoms"] and not periodic
            )
            ratio = blocks[i].num_atoms / ref.num_atoms
            references.append(
                dict(energy_ev=energy, multiplier=ratio, atoms=ref.num_atoms)
            )
            if status:
                references[-1]["relaxation"] = status
            write_extxyz(folder / f"reference_{i+1}.extxyz", [target], [energy])
        reference = sum(r["energy_ev"] * r["multiplier"] for r in references)
        grid = p["translation_grid"]
        rows = []
        for i, j in np.ndindex(*grid):
            shift = (np.array(p["translation"]) + np.array([i, j]) / grid) % 1
            initial = stack(blocks, shift, p["gap"], p["vacuum"], periodic)
            try:
                final, energy, force, status = self._evaluate(initial, p["relax_atoms"])
            except RuntimeError as error:
                raise RuntimeError(
                    f"Registry {shift.tolist()} failed. {error}"
                ) from error
            value = (energy - reference) * J_M2 / (contacts * area)
            number = len(rows) + 1
            write_extxyz(folder / f"{number:04d}_initial.extxyz", [initial])
            write_extxyz(folder / f"{number:04d}_final.extxyz", [final], [energy])
            rows.append(
                dict(
                    id=number,
                    shift=shift.tolist(),
                    energy_ev=energy,
                    value_j_m2=value if periodic else -value,
                    normal_force_ev_a=force,
                )
            )
            if status:
                rows[-1]["relaxation"] = status
        best = min(rows, key=lambda r: r["energy_ev"])
        for row in rows:
            row["relative_mj_m2"] = (
                1000 * (row["energy_ev"] - best["energy_ev"]) * J_M2 / (contacts * area)
            )
        match.update(
            grid=grid,
            gap_a=p["gap"],
            relaxed=p["relax_atoms"],
            lower_miller=p["lower_miller"] if all(self.lower.pbc) else None,
            upper_miller=p["upper_miller"] if all(self.upper.pbc) else None,
            lower_cut=p["lower_cut"],
            upper_cut=p["upper_cut"],
            force_tol=p["force_tol"] if p["relax_atoms"] else None,
        )
        result = InterfaceResult(
            mode, match, area, contacts, references, rows, best["id"]
        )
        result.save(prefix)
        config = load_plot_config(p, launch_dir=p.get("__config_directory__"))
        if config["auto_plot"]:
            from canvas.interface.plotter import InterfacePlotter

            InterfacePlotter(result, plot_config=config).plot(prefix)
        return result
