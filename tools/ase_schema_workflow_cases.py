"""Exercise EOS and NEB options on neutral small workflows."""

from functools import partial

import numpy as np


def eos_model(provider, directory, model):
    """Recover the minimum of a neutral, independently defined E(V) sample."""
    from ase import eos, units

    v0, e0, b0, bp = 50., -3., .4, 3.7
    conversion = 1e24 / units.kJ
    canonical = "parabolic" if model in ("auto", "taylor") else model

    def trial(volume):
        if canonical == "parabolic":
            return e0 + .5 * b0 / v0 * (volume - v0)**2
        if canonical == "sj":
            x = (v0 / volume)**(1 / 3) - 1
            return e0 + 4.5 * b0 * v0 * x*x * (1 + .35*x)
        if canonical == "bm4":
            f = .5 * ((v0 / volume)**(2 / 3) - 1)
            return e0 + 4.5 * b0 * v0 * f*f * (1 + (bp - 4)*f + 12*f*f)
        name = {"bm3": "birchmurnaghan",
                "poirier_tarantola": "pouriertarantola"}.get(canonical, canonical)
        return getattr(eos, name)(volume, e0, b0, bp, v0)

    volumes = 51 * np.linspace(.86, 1.14, 11)
    names = ["custom-report.txt", "custom-plot_energy_volume.svg",
             "custom-plot_pressure_volume.svg", "fit_eos_data.dat"]
    if provider == "ase":
        return {"model": canonical, "minimum": [v0, e0, b0 * conversion],
                "volumes": volumes, "predicted": trial(volumes),
                "residual": 0., "outputs": names}

    from canvas import Structure
    from canvas.eos.engine import EOSEngine

    class SampledEnergy:
        config = {"formula": canonical, "parameters": [v0, e0, b0, bp]}

        def __init__(self):
            self.volumes = []

        def compute(self, structure, **kwargs):
            self.volumes.append(structure.volume)
            return trial(structure.volume), np.zeros((1, 3)), np.zeros((3, 3))

    (directory / "plot.json").write_text('{"separate_figures": true, "figure_dpi": 60}')
    structure = Structure(np.eye(3) * np.cbrt(51.), ["Ar"], [[0., 0., 0.]])
    potential = SampledEnergy()
    settings = {
        "eos_model": model, "relax_atoms": False, "num_points": len(volumes),
        "strain_range": .14, "compare_all": False,
        "pressure_eval_gpa": [], "output_prefix": "fit",
        "output_report": names[0], "output_plot": "custom-plot.svg",
    }
    result = EOSEngine(structure, potential, settings).run()
    if model == "auto":
        cached = EOSEngine(structure, potential, {**settings, "resume_calc": True})
        before = len(potential.volumes)
        restored = cached.run()
        assert len(potential.volumes) - before == 1, potential.volumes[before:]
        np.testing.assert_array_equal(result.raw_energies, restored.raw_energies)
        np.testing.assert_array_equal(result.raw_volumes, restored.raw_volumes)
    assert result.rmse_ev <= 1e-7
    return {
        "model": result.model_name,
        "minimum": [result.v0_ang3, result.e0_ev, result.b0_gpa],
        "volumes": result.raw_volumes,
        "predicted": result.raw_energies,
        "residual": result.rmse_ev,
        "outputs": [p for p in names if (directory / p).stat().st_size > 0],
    }


def neb_linear(provider, directory):
    """Compare selector-filtered oblique-cell interpolation to ASE MIC."""
    cell = np.array([[6., 0., 0.], [2., 7., 0.], [0., 0., 8.]])
    fractions = np.array([[.1, .2, .2], [.8, .5, .5], [.84, .54, .65], [.3, .4, .4]])
    start = fractions @ cell
    end = start + [[5.8, .1, 0.], [5.8, .2, .05], [5.7, .3, 0.], [5.6, .4, 0.]]
    symbols = ["Ar", "Ar", "Ne", "Ar"]
    filters = {
        "indices": ({"select_atoms": "2-4"}, [1, 2, 3]),
        "species": ({"select_species": "Ar"}, [0, 1, 3]),
        "x": ({"select_x_range": [5.6, 6.4]}, [1, 2]),
        "y": ({"select_y_range": [3.45, 3.9]}, [1, 2]),
        "z": ({"select_z_range": [3.8, 4.5]}, [1]),
    }
    combined = {key: value for options, _ in filters.values()
                for key, value in options.items()}
    tests = [(name, options, mobile, True)
             for name, (options, mobile) in filters.items()]
    tests += [(f"combined-{mic}", combined, [1], mic) for mic in (True, False)]
    frames = {}
    if provider == "ase":
        from ase.geometry import find_mic

        for name, _, mobile, mic in tests:
            delta = end - start
            delta = find_mic(delta, cell, pbc=(True, True, True))[0] if mic else delta
            delta[np.setdiff1d(np.arange(len(start)), mobile)] = 0
            frames[name] = np.linspace(start, start + delta, 5)
        return frames

    from canvas import Structure
    from canvas.neb.engine import NEBEngine

    class GeometryProbe:
        config = {}

        def compute(self, structure, **kwargs):
            return 0., np.zeros((len(symbols), 3)), np.zeros((3, 3))

    initial = Structure(cell, symbols, start, coords_are_cartesian=True)
    final = Structure(cell, symbols, end, coords_are_cartesian=True)
    final.to_file(directory / "end.extxyz", format="extxyz")
    for name, options, _, mic in tests:
        engine = NEBEngine(initial, GeometryProbe(), {
            "final_structure": str(directory / "end.extxyz"),
            "image_count": 3, "use_mic": mic, "interp_method": "linear", **options,
        })
        engine._initialize_path()
        frames[name] = [image.cart_coords for image in engine.all_structures]
    return frames


MODELS = (
    "auto", "parabolic", "taylor", "bm3", "bm4", "murnaghan", "sj",
    "poirier_tarantola", "anton_schmidt",
)
CASES = [
    (f"schema_eos_curve_{name}", "canvas.eos.engine.EOSEngine.run",
     "Analytic minimum, matched ASE EOS formula where available", "analytic model",
     "Volume, energies, equilibrium modulus and serialized artifacts",
     "Å³, eV, GPa", 1e-7, 2e-6, partial(eos_model, model=name))
    for name in MODELS
]
CASES.append(
    ("schema_neb_linear_selection",
     "canvas.neb.engine.NEBEngine._initialize_path NEBEndpointLoader NEBInterpolator",
     "ase.geometry.find_mic and explicit fractional linear weights", "ASE geometry",
     "Ordered constrained path coordinates (MIC and no-MIC)", "Å",
     1e-8, 1e-9, neb_linear)
)
CASE_OPTIONS = {
    f"schema_eos_curve_{name}": (("eos", "eos_model", name),)
    for name in MODELS
}
CASE_OPTIONS["schema_eos_curve_auto"] += tuple(
    ("eos", key, "parameter") for key in (
        "resume_calc", "output_prefix", "output_report", "output_plot",
    )
)
CASE_OPTIONS["schema_neb_linear_selection"] = (
    ("neb", "interp_method", "linear"),
) + tuple(
    ("neb", key, "parameter") for key in (
        "image_count", "final_structure", "use_mic", "select_atoms", "select_species",
        "select_x_range", "select_y_range", "select_z_range",
    )
)
