"""Check MD output switches with reusable geometry and time-series oracles."""

import numpy as np

from ase_additional_analysis_cases import (
    _arrhenius, _bond_order, _hydrogen_bond, _ionic, _non_affine,
    _pair_survival, _van_hove_series,
)
from ase_schema_md_cases import _selected_analyses
from ase_zero_analysis_cases import _structure_frames


def geometry_exports(provider, directory):
    """Check separate lag, contact, and trajectory exports on tiny trajectories."""
    xyz, cell, species = _structure_frames()
    if provider == "ase":
        from ase.geometry import find_mic

        edges = np.linspace(0., 3.5, 15)
        _, distances = find_mic((xyz[1:, 0:1] - xyz[:-1, 1:3]).reshape(-1, 3),
                                cell, pbc=True)
        g = np.histogram(distances, edges)[0] / (6 * 4 * np.pi / 3 * np.diff(edges**3))
        coordinates = xyz[[0, 2], 1:3]
        survival = _pair_survival(np.array([True, False, True, True]), 2)
        return {
            "distinct": [(edges[1:] + edges[:-1]) / 2, g],
            "series": _van_hove_series(provider, directory),
            "residence": survival,
            "frames": [1, 3], "atom_ids": [2, 3],
            "position": coordinates,
            "symbols": [["Cl", "Cl"]] * 2,
        }

    from ase.io import read

    out = _selected_analyses(directory, xyz, species, cell, {
        "distinct_van_hove": {"center_selection": "Cl", "neighbor_selection": "Na",
                             "lag_frame": 1, "r_max": 3.5, "n_bins": 14},
        "van_hove_series": {"selection": "Cl", "neighbor_selection": "Na",
                            "part": "both", "max_lag": 2, "r_max": 3.5, "n_bins": 14},
        "residence": {"contact_presence": [[True, False, True, True]], "max_lag": 2},
        "trajectory_export": {"output": str(directory / "selected.extxyz"),
                              "selection": "Cl", "frame_start": 1, "frame_end": 4,
                              "frame_stride": 2},
    }, 2.)
    data = out["trajectory_export"]
    configurations = read(directory / "selected.extxyz", index=":")
    for sample in configurations:
        np.testing.assert_allclose(sample.cell.array, cell)
        assert sample.pbc.all()
    return {
        "distinct": out["distinct_van_hove"], "series": out["van_hove_series"],
        "residence": out["residence"], "frames": data["frame_ids"],
        "atom_ids": data["atom_ids"], "position": [a.positions for a in configurations],
        "symbols": [a.get_chemical_symbols() for a in configurations],
    }


def hydrogen_exports(provider, directory):
    """Check intermittent O-H···F and O···F survival with periodic boundaries."""
    if provider == "ase":
        out = _hydrogen_bond(provider, directory)
        return {"hydrogen_bonds": out["hydrogen"], "paired_residence": out["paired"]}
    cell = np.diag([8., 9., 11.])
    donor, hydrogen = [7.5, 1., 1.], [.46, 1., 1.]
    acceptors = [[1.4, 1.2, 1.], [1.4, 2.5, 1.], [1.7, 1.1, 1.],
                 [2.2, 1.3, 1.], [4.9, 1., 1.]]
    frames = np.array([[donor, hydrogen, acceptor] for acceptor in acceptors])
    return _selected_analyses(directory, frames, ["O", "H", "F"], cell, {
        "hydrogen_bonds": {"donors": "O", "hydrogens": "H", "acceptors": "F",
                           "distance_cutoff": 3.1, "angle_min_deg": 155., "max_lag": 3},
        "paired_residence": {"center_selection": "O", "neighbor_selection": "F",
                             "cutoff": 3.1, "max_lag": 3},
    }, 2.)


def ionic_exports(provider, directory):
    """Check charge and self diffusion weighting plus weighted Arrhenius fits."""
    from scipy.constants import Boltzmann, elementary_charge

    keys = ("time_ps", "self_weighted_msd_a2", "charge_msd_e2_a2", "sigma_ne_s_m",
            "sigma_charge_s_m", "haven_ratio_ne_over_charge")
    if provider == "ase":
        ref = _ionic(provider, directory)
        arr = _arrhenius(provider, directory)
        return {"ionic": {k: ref[k] for k in keys}, "haven": ref["haven_alias"],
                "arrhenius": arr}
    signal = np.cumsum([0., .11, .14, -.09, .08, .17, -.04, .14, .05])
    coords = np.zeros((len(signal), 2, 3))
    coords[:, 0, 0] = signal
    coords[:, 1, 0] = -2 * signal
    coords[:, 1, 2] = 2.5
    temperatures = np.array([350., 510., 700., 850., 1150.])
    diffusion = .035 * np.exp(-.32 * elementary_charge / (Boltzmann * temperatures))
    settings = {"charges_e": {"Li": 1., "F": -1.}, "temperature_k": 330.,
                "max_lag": 4, "dim": 1, "axes": [0], "fit_lags": [1, 4]}
    out = _selected_analyses(directory, coords, ["Li", "F"], np.diag([8., 9., 10.]), {
        "ionic_conductivity": settings, "haven_ratio": settings,
        "arrhenius": {"temperatures_k": temperatures.tolist(),
                      "diffusion_cm2_s": diffusion.tolist(), "weights": [1, 3, 7, 2, 8]},
    }, 20.)
    return {"ionic": {k: out["ionic_conductivity"][k] for k in keys},
            "haven": out["haven_ratio"]["haven_ratio_ne_over_charge"],
            "arrhenius": out["arrhenius"]}


def bond_order_exports(provider, directory):
    """Check one-neighbor rotational invariants for both bonds and both frames."""
    if provider == "ase":
        values = _bond_order(provider, directory)
        series = values["series"]
        return {"steinhardt_series": series, "crystallinity": values["crystalline"],
                "single": {name: {l: rows[-1] for l, rows in series[name].items()}
                           for name in ("local_q", "local_w")}}
    xyz = np.array([[1., 2., 3.], [1.8, 2.3, 3.4]])
    out = _selected_analyses(directory, np.array([xyz, xyz[:, [2, 0, 1]]]),
                             ["Ar", "Ar"], 12 * np.eye(3), {
        "steinhardt_series": {"cutoff": 2.},
        "steinhardt": {"cutoff": 2.},
        "crystallinity": {"cutoff": 2., "min_solid_bonds": 1},
    }, 2.)
    single = out.pop("steinhardt")
    return {**out, "single": {name: single[name] for name in ("local_q", "local_w")}}


def non_affine_export(provider, directory):
    """An arbitrary affine shear has zero non-affine residual."""
    if provider == "ase":
        return _non_affine(provider, directory)
    xyz = np.array([[1., 1., 1.], [2.4, 1., 1.], [1.2, 2.5, 1.], [1., 1.4, 2.3]])
    transform = np.array([[.97, .21, .12], [.11, 1.06, -.07], [.04, .16, .91]])
    frames = np.array([xyz, xyz @ transform + [.76, -.8, 1.5]])
    out = _selected_analyses(directory, frames, ["Ar"] * 4, np.diag([9., 10., 11.]),
                             {"non_affine": {"cutoff": 3.5}}, 2.)
    return out["non_affine"]


OBSERVABLES = {
    "geometry": (geometry_exports, ("distinct_van_hove", "van_hove_series", "residence",
                                    "trajectory_export")),
    "hydrogen": (hydrogen_exports, ("hydrogen_bonds", "paired_residence")),
    "ionic": (ionic_exports, ("ionic_conductivity", "haven_ratio", "arrhenius")),
    "bond_order": (bond_order_exports, ("steinhardt", "steinhardt_series", "crystallinity")),
    "non_affine": (non_affine_export, ("non_affine",)),
}
CASES = [
    (f"schema_md_export_{key}", f"export_selected_analyses {function.__name__}",
     "ASE geometries and explicit time-series oracle", "ASE+analytic",
     "actual task-selected JSON result and representative observable",
     "case-specific", 2e-8, 5e-9, function)
    for key, (function, _) in OBSERVABLES.items()
]
CASE_OPTIONS = {
    f"schema_md_export_{key}": tuple(("md", f"calculate_{name}", "parameter")
                                     for name in fields)
    for key, (_, fields) in OBSERVABLES.items()
}


def plotted_selection(provider, directory):
    """Inspect sampled RDF and angle histograms and the plotted lag/frequency grids."""
    from itertools import combinations

    cell = 12. * np.eye(3)
    first = np.array([[1., 1., 1.], [1.7, 1., 1.], [1.7, 2.6, 1.],
                      [1.9, 1.4, 1.], [3.8, 1.2, 1.], [1.7, 4.2, 1.],
                      [1.7, 1.2, 4.], [1.9, 1.8, 1.]])
    elements = ["Ar", "Ar", "Ar", "Ne", "Ar", "Ar", "Ar", "Ar"]
    times = np.arange(8) * 100.
    coords = np.stack([first + [.213 * i, 0., 0.] for i in range(len(times))])
    coords[1::2, 7, 0] += .105
    velocities = np.zeros_like(coords)
    velocities[..., 0] = np.sin(2 * np.pi * np.arange(8) / 8)[:, None]
    mobile = [1, 2, 7]
    radius, angle_cutoff, stride, lag = 2.2, 1.18, 2, 2
    if provider == "ase":
        from ase import Atoms

        rdf_edges = np.linspace(0., radius, 111)
        angle_edges = np.arange(181)
        rdf, angles = [], []
        for frame in coords[::stride]:
            selected = Atoms(["Ar"] * 3, frame[mobile], cell=cell, pbc=True)
            rdf.extend(selected.get_all_distances(mic=True)[~np.eye(3, dtype=bool)])
            for center in range(3):
                neighbors = [j for j in range(3) if j != center
                             and selected.get_distance(j, center, mic=True) < angle_cutoff]
                angles += [selected.get_angle(i, center, j, mic=True)
                           for i, j in combinations(neighbors, 2)]
        angle_counts = np.histogram(angles, angle_edges)[0]
        rdf_shells = 4 * np.pi / 3 * np.diff(rdf_edges**3)
        rdf_values = np.histogram(rdf, rdf_edges)[0] * 12.**3 / (4 * 9 * rdf_shells)
        radii = np.linspace(0., radius, 151)
        diff = coords[lag:, mobile] - coords[:-lag, mobile]
        norms = np.linalg.norm(diff, axis=-1)
        van_hove = np.histogram(norms, radii)[0] / (
            norms.size * 4 * np.pi / 3 * np.diff(radii**3)
        )
        return {
            "selected": mobile, "rdf": rdf_values,
            "angles": angle_counts / angle_counts.sum(),
            "vdos_frequencies": [0., 1.25, 2.5], "van_hove": van_hove,
        }

    from canvas.io.plot_config import load_plot_config
    from canvas.md.plotter import MDPlotter
    from canvas.md.result import MDResult
    from ase_schema_plot_cases import observe_saved_figures

    zeros = np.zeros(len(times))
    cells = np.repeat(cell[None], len(times), axis=0)
    result = MDResult("nve", times, zeros, zeros, zeros, zeros,
                      np.full(len(times), 12.**3), zeros, coords, cells, elements,
                      trajectory_velocities=velocities, trajectory_times_fs=times)
    config = load_plot_config({"figure_dpi": 65}, launch_dir=directory, home=directory)
    plotter = MDPlotter(result, config)
    options = {
        "select_species": "Ar", "select_atoms": "2-8",
        "select_x_range": "0.5,2.8", "select_y_range": "0.5,2.9",
        "select_z_range": "0.5,2.9", "analysis_stride": stride, "rdf_cutoff": radius,
        "angle_cutoff": angle_cutoff, "van_hove_lag": lag, "vdos_max_thz": 2.6,
    }
    keys = ("rdf", "angles", "vdos", "van_hove")
    seen = []
    with observe_saved_figures(
        lambda figure: (figure.axes[0].lines[0].get_xdata(),
                        figure.axes[0].lines[0].get_ydata()), seen
    ):
        manifest = plotter.plot_all(directory / "selected", options, properties=keys)
    assert tuple(manifest["saved"]) == keys
    assert len(seen) == len(keys)
    return {
        "selected": manifest["groups"][0]["indices_zero_based"],
        "rdf": seen[0][1], "angles": seen[1][1],
        "vdos_frequencies": seen[2][0], "van_hove": seen[3][1],
    }


CASES.append(
    ("schema_md_plot_selection", "canvas.md.plotter.MDPlotter.plot_all",
     "ASE MIC distances, angles, exact histogram normalization and frequency grid",
     "ASE+analytic", "atom selection, sampled histograms and plotted lag/frequency cutoff",
     "Å; degree; THz", 2e-8, 1e-9, plotted_selection)
)
CASE_OPTIONS["schema_md_plot_selection"] = tuple(
    ("md", field, "parameter") for field in (
        "select_species", "select_atoms", "select_x_range", "select_y_range", "select_z_range",
        "analysis_stride", "rdf_cutoff", "angle_cutoff", "van_hove_lag", "vdos_max_thz",
    )
)
