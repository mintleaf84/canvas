"""Crystor search, ranking and VASP review fixtures compared with ASE."""

from functools import partial
from pathlib import Path

import numpy as np

from ase_geometry_cases import package_fixture, structure


def search_exports(provider, directory, export_format):
    from ase import Atoms
    from ase.io import read

    stop = export_format != "extxyz"
    stratified = export_format != "poscar"
    trials = 1 if stop else 3
    requested_formats = {
        "both": ["extxyz", "poscar"], "extxyz": ["extxyz"], "poscar": ["poscar"]
    }[export_format]
    if provider == "ase":
        atoms = Atoms("Ar", scaled_positions=[[0.5, 0.5, 0.5]], cell=[4., 4., 4.], pbc=True)
        return {"trial_count": trials, "final_count": 1,
                "trial_formulas": [atoms.get_chemical_formula()] * trials,
                "periodic": [list(atoms.pbc)] * trials, "morphology": True,
                "termination": "target_phases_reached" if stop else "trial_budget_exhausted",
                "formats": requested_formats, "geometry_preserved": True,
                "group_sampling": "stratified" if stratified else "random",
                "last_status": "Generated", "all_airss": True}

    from canvas import CrystorEngine

    out = directory / "generated"
    engine = CrystorEngine({
        "target_formula": "Ar", "symmetry_groups": "221", "formula_units": "1",
        "target_phases": 1, "max_trials": 3, "phase_deduplication": stop,
        "stop_on_target_phases": stop, "relax_atoms": False, "search_strategy": "airss",
        "group_sampling": "stratified" if stratified else "random",
        "output_directory": str(out), "output_prefix": "geometry",
        "export_format": export_format, "random_seed": 84,
    })
    result = engine.run()
    trajectory = read(out / "geometry_all_quenched_trials.extxyz", index=":")
    files = {"extxyz": out / "geometry_ranked_phases.extxyz",
             "poscar": out / "geometry_rank_01.vasp"}
    present = [name for name, file in files.items() if file.is_file()]
    metrics = result.statistics
    final = result.structures[0]
    geometry_preserved = True
    for name in present:
        atoms = read(files[name], format="vasp" if name == "poscar" else name)
        geometry_preserved &= bool(np.allclose(atoms.positions, final.cart_coords, atol=1e-8)
                                   and np.allclose(atoms.cell.array, final.lattice, atol=1e-8)
                                   and all(atoms.pbc))
    morphology = all(
        np.allclose(frame.cell.lengths(), frame.cell.lengths()[0])
        and np.allclose(frame.cell.angles(), 90.)
        for frame in trajectory
    )
    assert (out / "geometry_csp_summary.txt").is_file()
    return {"trial_count": len(trajectory), "final_count": result.num_generated,
            "trial_formulas": [frame.get_chemical_formula() for frame in trajectory],
            "periodic": [list(frame.pbc) for frame in trajectory], "morphology": morphology,
            "termination": metrics["termination_reason"], "formats": present,
            "geometry_preserved": geometry_preserved,
            "group_sampling": metrics["group_sampling"],
            "last_status": trajectory[-1].info["crystor_status"],
            "all_airss": metrics["trial_origins"] == {"airss": trials}}


def sampling_controls(provider, directory):
    from ase.cell import Cell

    seed = 57
    fluctuation = .17
    scale = 1.28
    exponent = 1.35
    base_cell = Cell.new([4., 4., 4.])
    if provider == "ase":
        perturbation = np.random.default_rng(seed).uniform(1 - fluctuation, 1 + fluctuation)
        new_cell = Cell(base_cell.array * (scale * perturbation) ** (1 / 3))
        weights = np.power([1., 2., 3.], -exponent)
        return {"volume_ratio": new_cell.volume / base_cell.volume, "same_seed": True,
                "cubic": new_cell.get_bravais_lattice().name == "CUB",
                "probabilities": weights / weights.sum()}

    from canvas import CrystorEngine

    params = {
        "target_formula": "Ar", "symmetry_groups": "221", "formula_units": "1-3",
        "relax_atoms": False, "random_seed": seed, "z_bias_power": exponent,
        "output_directory": str(directory / "output"),
    }
    unperturbed = CrystorEngine({**params, "volume_fluctuation": 0.0, "volume_factor": 1.0})
    jitter_params = {**params, "volume_fluctuation": fluctuation, "volume_factor": scale}
    perturbed = CrystorEngine(jitter_params)
    repeated = CrystorEngine(jitter_params)
    start = unperturbed._generate_single_structure(221, 1)
    target = perturbed._generate_single_structure(221, 1)
    repeat = repeated._generate_single_structure(221, 1)
    volume = Cell(target.lattice).volume
    return {"volume_ratio": volume / Cell(start.lattice).volume,
            "same_seed": np.array_equal(target.frac_coords, repeat.frac_coords),
            "cubic": Cell(target.lattice).get_bravais_lattice().name == "CUB",
            "probabilities": perturbed._group_pair_probabilities([(221, z) for z in (1, 2, 3)])}


def mapping_budget(provider, directory):
    cell = np.eye(3) * 12.0
    axes = (False, False, False)
    positions = [[1., .5, 1.], [2.1, 1., 1.7], [1.5, 2.8, 1.]]
    second = np.asarray(positions) + [.3, 1.2, .9]
    symbols = ["Si", "O", "O"]
    original = structure(provider, cell, axes, positions, symbols, cartesian=True)
    transformed = structure(provider, cell, axes, second, symbols, cartesian=True)
    if provider == "ase":
        return {"equivalent": np.allclose(original.get_all_distances(), transformed.get_all_distances()),
                "tiny_budget_resolves": False}

    from canvas.crystor.fingerprint import MappingSearchLimitError, same_structure

    try:
        same_structure(original, transformed, max_search=1)
    except MappingSearchLimitError:
        tiny_resolves = False
    else:
        tiny_resolves = True
    return {"equivalent": same_structure(original, transformed, max_search=250),
            "tiny_budget_resolves": tiny_resolves}


def review_audit(provider, directory):
    from ase.data import covalent_radii, atomic_numbers

    distances = [0.96, 1.78, 1.85, 1.82, 1.92]
    scales = [4., 5.1, 5.2, 5.3, 5.4]
    scores = [-3.5, -1.9, -1.83, -1.75, -1.68]
    frames = [
        structure(provider, np.eye(3) * length, coordinates=[[0, 0., 0.], [x, 0., 0.]],
                  symbols=["Si", "Si"], cartesian=True,
                  info={"enthalpy_per_atom": score, "trial_id": index + 1})
        for index, (x, length, score) in enumerate(zip(distances, scales, scores))
    ]
    if provider == "ase":
        volumes = np.array([frame.get_volume() / len(frame) for frame in frames])
        distances = [frame.get_distance(0, 1, mic=True) for frame in frames]
        flags = [["low_model_score", "short_contact", "unusual_volume"], [], [], [], []]
        return {"metric": "enthalpy_per_atom", "med_volume": np.median(volumes),
                "volumes": volumes, "contact_length": distances[0],
                "contact_ratio": distances[0] / (2 * covalent_radii[atomic_numbers["Si"]]),
                "flags": flags, "priority": [1, 2, 3, 4, 5]}

    from canvas.crystor.review import audit_ranked_candidates

    audit = audit_ranked_candidates(frames, pressure=3.0)
    rows = audit["candidates"]
    return {"metric": audit["ranking_metric"], "med_volume": audit["median_volume_A3_per_atom"],
            "volumes": [row["volume_A3_per_atom"] for row in rows],
            "contact_length": rows[0]["short_contact"]["distance_A"],
            "contact_ratio": rows[0]["short_contact"]["radius_sum_ratio"],
            "flags": [row["review_flags"] for row in rows],
            "priority": [row["review_priority"] for row in rows]}


def review_prepare(provider, directory):
    import json
    from contextlib import redirect_stdout
    from io import StringIO
    import sys

    from ase import Atoms
    from ase.io import read, write

    cell = [[4.0, 0, 0], [0.9, 4.7, 0], [-0.4, .8, 5.3]]
    frac = [[.1, .2, .3], [.4, .5, .6]]
    symbols = ["Si", "C"]
    atoms = Atoms(symbols, scaled_positions=frac, cell=cell, pbc=True)
    input_path = directory / "input.vasp"
    write(input_path, atoms, format="vasp", direct=True)
    geometry = atoms[np.argsort(atoms.get_chemical_symbols())]
    if provider == "ase":
        geometry = {"symbols": geometry.get_chemical_symbols(), "cell": geometry.cell.array,
                    "positions": geometry.positions}
        return {"api": geometry, "cli": geometry, "reused": True,
                "encut": 420., "kspacing": .29, "pressure": 1.5,
                "minimum_distance": atoms.get_distance(0, 1, mic=True), "pending": True}

    from canvas.core.structure import Structure
    from canvas.crystor.review import collect_vasp_review, main, prepare_vasp_review

    wrapped = Structure.from_file(input_path)
    api = prepare_vasp_review([wrapped], directory / "api", pressure=1.5,
                              encut=420., kspacing=.29)
    reuse = prepare_vasp_review([wrapped], directory / "api", pressure=1.5,
                                encut=420., kspacing=.29)
    cli_out = StringIO()
    original = sys.argv
    try:
        sys.argv = ["canvas.crystor.review", "prepare", str(input_path), "--output",
                    str(directory / "cli"), "--encut", "420", "--kspacing", "0.29",
                    "--pressure", "1.5"]
        with redirect_stdout(cli_out):
            main()
    finally:
        sys.argv = original
    cli = Path(cli_out.getvalue().strip())

    def geometry_from(root):
        parsed = read(root / "candidate_001" / "POSCAR", format="vasp")
        return {"symbols": parsed.get_chemical_symbols(), "cell": parsed.cell.array,
                "positions": parsed.positions}

    manifest = json.loads((api / "manifest.json").read_text())
    states = collect_vasp_review(api)
    return {"api": geometry_from(api), "cli": geometry_from(cli), "reused": reuse == api,
            "encut": manifest["encut_eV"], "kspacing": manifest["kspacing_inverse_A"],
            "pressure": manifest["pressure_GPa"],
            "minimum_distance": manifest["candidates"][0]["minimum_distance_A"],
            "pending": (not states["complete"] and states["candidates"][0]["status"] == "pending_or_invalid")}


def review_collect(provider, directory):
    import xml.etree.ElementTree as ET

    from ase import units
    from ase.io import read

    payload = package_fixture("testdata/vasp/vasprun_pstress.xml")
    fixture = directory / "base.xml"
    fixture.write_bytes(payload)
    reference = read(fixture, format="vasp-xml")
    pressure = 2.2
    energy_per_atom = reference.get_potential_energy() / len(reference)
    pressure_work = pressure * units.GPa * reference.get_volume() / len(reference)
    if provider == "ase":
        return {"complete": True, "rank": 1, "energy": energy_per_atom,
                "enthalpy": energy_per_atom + pressure_work,
                "max_force": np.max(np.linalg.norm(reference.get_forces(), axis=1))}

    from canvas.core.structure import Structure
    from canvas.crystor.review import collect_vasp_review, prepare_vasp_review

    frame = Structure(reference.cell.array, reference.get_chemical_symbols(),
                      reference.positions, coords_are_cartesian=True, pbc=True)
    root = prepare_vasp_review([frame], directory / "review", pressure=pressure)
    folder = root / "candidate_001"
    tree = ET.parse(fixture)
    expected_atoms = read(folder / "POSCAR", format="vasp")
    assert expected_atoms.get_chemical_symbols() == reference.get_chemical_symbols()
    incar = tree.getroot().find("incar")
    if incar is None:
        incar = ET.SubElement(tree.getroot(), "incar")
    incar.clear()
    for line in (folder / "INCAR").read_text().splitlines():
        key, value = map(str.strip, line.split("=", 1))
        item = ET.SubElement(incar, "i", name=key)
        item.text = value
    tree.write(folder / "vasprun.xml", encoding="utf-8")
    (folder / "OUTCAR").write_text("EDIFF is reached\nGeneral timing and accounting\n")
    (folder / "POTCAR").write_text("".join(
        f"   TITEL = PAW_PBE {symbol} synthetic fixture\n"
        for symbol in sorted(set(reference.get_chemical_symbols()))
    ))
    result = collect_vasp_review(root)
    row = result["candidates"][0]
    assert row["status"] == "complete", row
    return {"complete": result["complete"], "rank": row["dft_single_point_rank"],
            "energy": row["dft_energy_eV_per_atom"], "enthalpy": row["dft_enthalpy_eV_per_atom"],
            "max_force": row["dft_fmax_eV_A"]}


def case(name, entry, ase_entry, description, run, *, units="Å", kind="ASE suboperation", atol=1e-8):
    return (f"crystor-more.{name}", entry, ase_entry, kind, description, units, atol, 1e-9, run)


CASES = [
    case("volume-and-seed", "CrystorEngine._generate_single_structure/_group_pair_probabilities",
         "ase.cell.Cell volume and ASE Bravais class; explicit multiplicity weights",
         "seed-reproducible cubic generation, scale/jitter and formula-unit sampling weights",
         sampling_controls, units="dimensionless"),
    case("mapping-budget", "canvas.crystor.fingerprint.same_structure/MappingSearchLimitError",
         "ase.Atoms.get_all_distances", "equivalent translated cluster with a deliberately exhausted mapping budget",
         mapping_budget, units="boolean", atol=0),
    case("review-audit", "canvas.crystor.review.audit_ranked_candidates", "ase.Atoms distances and volumes",
         "short-contact geometry, volume medians and review order on five labelled candidates",
         review_audit, units="Å, Å³, dimensionless"),
    case("review-prepare", "canvas.crystor.review.prepare_vasp_review/main/collect_vasp_review",
         "ase.io.read (vasp) plus minimum-image distances",
         "public API and CLI input export, repeat identity and incomplete review state",
         review_prepare, units="Å, eV, Å⁻¹, GPa"),
    case("review-collect", "canvas.crystor.review.collect_vasp_review",
         "ase.io.read (vasp-xml) and ase.units.GPa", "archived VASP geometry/energy with controlled fixture settings, collection and P V",
         review_collect, units="eV/atom, eV/Å", atol=3e-7),
]
for export, methods in (
    ("poscar", "save_poscars"),
    ("extxyz", "save_extxyz"),
    ("both", "save_poscars/save_extxyz"),
):
    CASES.append(case(
        f"search-{export}", f"CrystorEngine.run, CrystorResult.{methods}",
        "ase.io.read (vasp/extxyz), ase.Atoms and ase.cell.Cell",
        "geometric search budget, phase quota, generated cells and file roundtrip",
        partial(search_exports, export_format=export),
    ))

CASE_OPTIONS = {
    "crystor-more.volume-and-seed": tuple(
        ("crystor", parameter, "parameter")
        for parameter in ("volume_factor", "volume_fluctuation", "random_seed", "z_bias_power")
    ),
    **{
        f"crystor-more.search-{export}": (
            ("crystor", "export_format", export), ("crystor", "search_strategy", "airss"),
            ("crystor", "group_sampling", "random" if export == "poscar" else "stratified"),
            *tuple(("crystor", p, "parameter") for p in
                   ("output_prefix", "output_directory", "target_phases", "max_trials",
                    "stop_on_target_phases", "phase_deduplication")),
        )
        for export in ("poscar", "extxyz", "both")
    },
}
