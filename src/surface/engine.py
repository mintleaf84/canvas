"""Orchestrate slab, separation, convergence and morphology calculations."""

from pathlib import Path

from canvas.core.structure import Structure, write_extxyz
from canvas.io.plot_config import load_plot_config
from canvas.surface.builder import slabs
from canvas.surface.cleavage import separate
from canvas.surface.convergence import check_series, scans
from canvas.surface.energy import evaluate, measure
from canvas.surface.result import SurfaceResult
from canvas.surface.schema import resolve_surface_params
from canvas.surface.termination import terminations
from canvas.surface.wulff import families, morphology


class SurfaceEngine:
    """Evaluate a copied native input using one potential and fixed in-plane strain."""

    def __init__(self, struct, potential, params=None, **kwargs):
        self.host = Structure.coerce(struct).copy()
        self.potential = potential
        self.params = resolve_surface_params({**(params or {}), **kwargs})

    def run(self) -> SurfaceResult:
        """Run the requested calculation and save the associated data."""
        p = self.params
        mode = p["surface_type"]
        prefix = p["output_prefix"]
        folder = Path(f"{prefix}_surface")
        folder.mkdir(parents=True, exist_ok=True)
        config = load_plot_config(p, launch_dir=p.get("__config_directory__"))
        if mode in ("cleavage", "exfoliation", "binding"):
            stack, row = separate(self.host, self.potential, p)
            write_extxyz(folder / "stack.extxyz", [stack], [row["initial_ev"]])
            result = SurfaceResult(mode, [row])
        else:
            result = self._surfaces(folder)
        result.save(prefix)
        if config["auto_plot"]:
            from canvas.surface.plotter import SurfacePlotter

            SurfacePlotter(result, plot_config=config).plot(prefix)
        return result

    def _surfaces(self, folder):
        p = self.params
        mode = p["surface_type"]
        host = self.host
        bulk = evaluate(self.potential, host)
        mu = p["chemical_potentials"]
        if mu:
            if not set(host.elements) <= mu.keys():
                raise ValueError("Provide all bulk chemical potentials")
            if abs(sum(mu[e] for e in host.elements) - bulk[0]) > 1e-5 * host.num_atoms:
                raise ValueError(
                    "Reservoirs must reproduce the bulk energy within 1e-5 eV/atom"
                )
        planes = (
            families(host, p["max_miller_index"])
            if mode == "wulff"
            else [(p["miller_index"], [])]
        )
        result = SurfaceResult(mode, [], bulk[0])
        index = 0
        for hkl, orbit in planes:
            for scan, count, width in scans(p):
                cuts = terminations(
                    slabs(host, hkl, count, width), not p["fixed_layers"]
                )
                options = []
                for number, cut in enumerate(cuts, 1):
                    slab, _, _, sym = cut
                    if p["termination"] and p["termination"] != number:
                        continue
                    if (p["symmetric_only"] or mode == "wulff") and not sym:
                        continue
                    if scan == "vacuum":
                        slab.pbc = (True, True, True)
                    final, row = measure(host, self.potential, p, cut, bulk)
                    if (mode == "wulff" or p["symmetric_only"]) and not row[
                        "symmetric"
                    ]:
                        raise ValueError("Relaxed faces are inequivalent")
                    index += 1
                    stem = f"{index:04d}"
                    write_extxyz(
                        folder / f"{stem}_initial.extxyz", [slab], [row["initial_ev"]]
                    )
                    write_extxyz(
                        folder / f"{stem}_final.extxyz", [final], [row["final_ev"]]
                    )
                    row.update(
                        chemical_potentials=mu,
                        fixed_layers=p["fixed_layers"],
                        relax_atoms=p["relax_atoms"],
                        hkl=list(hkl),
                        termination=number,
                        layers=count,
                        vacuum_a=width,
                        scan=scan,
                        structure_id=stem,
                    )
                    options.append(row)
                if not options:
                    raise ValueError(
                        f"No eligible cut for {hkl}. Check layers or termination."
                    )
                if mode == "wulff":
                    chosen = min(options, key=lambda r: r["gamma_j_m2"])
                    chosen["orbit"] = orbit
                    options = [chosen]
                if mode == "convergence" and (
                    len(options) != 1 or not options[0]["symmetric"]
                ):
                    raise ValueError(
                        "Convergence needs one equivalent-face termination"
                    )
                result.rows.extend(options)
        if mode == "wulff":
            result.shape = morphology(host.lattice, result.rows)
        if mode == "convergence":
            result.checks = check_series(result.rows, p["convergence_tol"])
        return result
