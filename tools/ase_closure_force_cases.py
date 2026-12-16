"""Force-backed verification cases using small Lennard–Jones geometries."""

from ase_closure_cases import vacancy_events


CASES = [
    ("closure.mc-vacancy-events", "canvas.mc.kmc.KMCEvent, canvas.mc.kmc.KMCEngine",
     "ASE LJ plus explicit fixed-site occupation",
     "independent-ase",
     "vacancy-token routing, event directions, LJ energy changes, and exact MSD",
     "eV; Å; Å²", 1e-10, 1e-9, vacancy_events),
]
CASE_OPTIONS = {"closure.mc-vacancy-events": (("mc", "vacancy_element", "parameter"),)}

from ase_closure_cases import gsfe_plot_styles

CASES.append(
    ("closure.gsfe-plot-presets", "canvas.gsfe.engine.GSFEngine.run",
     "explicit Matplotlib style, full tile widths, and internal contour count",
     "artifact-contract", "real grid run applies plot options to PDF artists",
     "dimensionless; Å", 1e-9, 1e-9, gsfe_plot_styles)
)
CASE_OPTIONS["closure.gsfe-plot-presets"] = tuple(
    ("gsfe", name, "parameter")
    for name in ("color_map", "contour_levels", "show_contour", "plot_tile")
)
EXISTING_CASE_ROWS = {
    "schema_gsfe_path_relax_z": (
        ("task:gsfe.force_tol", "parameter", ""),
        ("task:gsfe.max_iters", "parameter", ""),
    ),
}
EXISTING_CASE_ROWS["schema_mc_wang_landau"] = (
    ("canvas.WangLandauMC", "public export", "canvas.mc.wang_landau"),
)


def crystor_quench_stagnation(provider, directory):
    """Drive staged Crystor quench callbacks from a weakly strained LJ bond."""
    import numpy as np

    if provider == "ase":
        return {
            "improved": {"visits": [3], "stalled": False},
            "short_window": {"visits": [2], "stalled": True},
            "long_window": {"visits": [3], "stalled": True},
            "retry": {"visits": [2, 2], "stalled": True},
        }
    from types import SimpleNamespace
    from unittest.mock import patch

    from ase_geometry_cases import structure
    from canvas.crystor.engine import CrystorEngine
    from canvas.potentials.lennard_jones import LennardJonesPotential

    cell = np.eye(3)*10.
    pair = structure(provider, cell, (False, False, False),
                     [[.2, .2, .2], [.313, .2, .2]], ["Ar", "Ar"])
    result = {}
    for key, window, relative, restarts in (
        ("improved", 2, 0., 0),
        ("short_window", 2, .2, 0),
        ("long_window", 3, .2, 0),
        ("retry", 2, .2, 1),
    ):
        engine = CrystorEngine({
            "target_formula": "Ar2", "lattice_dim": "0D", "relax_cell": False,
            "force_tol": 1e-10, "relax_steps": 20, "relax_method": "fire_lbfgs",
            "fire_steps": 1, "fire_fmax": 100., "relax_restarts": restarts,
            "stall_window": window, "stall_relative_improvement": relative,
            "output_directory": str(directory / key),
        }, LennardJonesPotential(epsilon=.1, sigma=1., cutoff=3.))
        visits = []

        def yield_nearby(objective, x0, callback, **kwargs):
            visits.append(0)
            latest = x0.copy()
            direction = -np.sign(latest[3] - latest[0] - 2**(1/6))
            for _ in range(3):
                latest[3] += direction*1e-7
                visits[-1] += 1
                callback(latest)
            return SimpleNamespace(x=latest, message="fixture budget", success=False)

        with patch("canvas.relax.optimizer.minimize", side_effect=yield_nearby):
            try:
                engine._quench_structure(pair)
            except RuntimeError as exc:
                if "quench did not converge" not in str(exc):
                    raise
                result[key] = {"visits": visits, "stalled": "stalled" in str(exc)}
    return result


CASES.append(
    ("closure.crystor-quench-stagnation", "canvas.crystor.engine.CrystorEngine",
     "explicit accepted-step history with a weakly strained Lennard–Jones pair",
     "analytic", "stall-window thresholds, bounded restarts and rejected quench",
     "accepted callbacks", 0., 0., crystor_quench_stagnation)
)
CASE_OPTIONS["closure.crystor-quench-stagnation"] = tuple(
    ("crystor", name, "parameter")
    for name in ("relax_restarts", "stall_window", "stall_relative_improvement")
)
