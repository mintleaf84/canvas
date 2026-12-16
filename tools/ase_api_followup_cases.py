"""Independent ASE checks for geometry entry points and Crystor suboperations."""

from functools import partial

import numpy as np

from ase_geometry_cases import CELLS, FRACTIONS, SYMBOLS, structure


def native_builder(provider, directory):
    atoms = structure(provider, CELLS["triclinic"], (True, True, False))
    matrix = np.array([[2, 1, 0], [0, 2, 0], [0, 0, 1]])
    if provider == "ase":
        from ase.build import make_supercell

        atoms.set_array("primitive_index", np.arange(len(atoms)))
        result = make_supercell(atoms, matrix)
        primitive = result.arrays["primitive_index"]
        cell, pbc = result.cell.array, result.pbc
        fractional = result.get_scaled_positions(wrap=True)
        consistent = True
    else:
        from canvas import StructureBuilder
        from canvas.core.builder import StructureBuilder as NativeBuilder

        assert StructureBuilder is NativeBuilder
        result, primitive, translation = StructureBuilder.make_supercell(atoms, matrix)
        cell, pbc = result.lattice, result.pbc
        fractional = result.frac_coords
        reconstruction = (atoms.cart_coords[primitive] + translation - result.cart_coords) @ np.linalg.inv(cell)
        consistent = np.allclose(reconstruction[:, pbc], np.rint(reconstruction[:, pbc]))
        consistent = bool(consistent and np.allclose(reconstruction[:, ~np.asarray(pbc)], 0))
    points = sorted((int(i), *np.round(point, 10)) for i, point in zip(primitive, fractional))
    return {"cell": cell, "pbc": list(pbc), "sites": points, "bravais_image_invariant": consistent}


def core_geometry(provider, directory):
    cell = np.array([[3.12, 0, 0], [1.67, 3.53, 0], [0.11, 0.19, 5.27]])
    flags = (True, True, False)
    fractional = np.array([[.13, .19, .68], [.67, .61, .59], [.71, .29, .4]])
    symbols = ["Si", "O", "C"]
    atoms = structure(provider, cell, flags, fractional, symbols)
    offsets = np.array([[.49, .49, .17], [2.11, -2.78, .31]]) @ cell
    cutoff = 3.43
    if provider == "ase":
        from ase.geometry import find_mic
        from ase.neighborlist import neighbor_list

        first, second, image = neighbor_list("ijS", atoms, cutoff)
        images = [tuple(row) for row in image[(first == 0) & (second == 1)]]
        mic = find_mic(offsets, atoms.cell, pbc=atoms.pbc)[0]
        wire = structure(provider, np.diag([11., 3., 12.]), (False, True, False),
                         fractional, symbols)
        return {"shortest": mic, "physical_shifts": sorted(images), "pbc": list(atoms.pbc),
                "axis": int(np.flatnonzero(wire.pbc)[0])}

    from canvas.core.geometry import axial_periodic_direction, cell_with_pbc, image_translations, minimum_image

    periodic_cell = cell_with_pbc(cell, flags)
    delta = (fractional[1] - fractional[0]) @ cell
    shifts = image_translations(periodic_cell, flags, cutoff)
    images = [tuple(row) for row in shifts if np.linalg.norm(delta + row @ cell) < cutoff]
    return {"shortest": minimum_image(offsets, periodic_cell, periodic_cell.pbc),
            "physical_shifts": sorted(images), "pbc": list(periodic_cell.pbc),
            "axis": axial_periodic_direction(np.diag([11., 3., 12.]), (False, True, False))}


def public_kpath(provider, directory, dimension):
    path_types = {3: (4.0, 4.0, 4.0), 2: (4.0, 4.0, 24.0), 1: (24.0, 24.0, 4.0)}
    flags = {3: (True, True, True), 2: (True, True, False), 1: (False, False, True)}
    atoms = structure(provider, np.diag(path_types[dimension]), flags[dimension],
                      [[0.0, 0.0, 0.0]], ["Si"])
    if provider == "ase":
        path = atoms.cell.bandpath(pbc=atoms.pbc)
        coords = np.array(list(path.special_points.values())) @ (2 * np.pi * path.icell.array)
        detected = int(atoms.pbc.sum())
    else:
        from canvas.core.kpath import KPath, KPath_1D, KPath_2D, detect_structure_dimension

        analyzer = {3: KPath, 2: KPath_2D, 1: KPath_1D}[dimension](atoms)
        primitive = analyzer.primitive_structure
        coords = np.array(list(analyzer.points.values())) @ (2 * np.pi * np.linalg.inv(primitive.lattice_vectors).T)
        detected = detect_structure_dimension(atoms)
    radii = np.unique(np.round(np.linalg.norm(coords, axis=1), 9))
    return {"dimension": detected, "radii": radii}


def native_extxyz_frames(provider, directory):
    from ase import Atoms
    from ase.io import read, write

    source = directory / "rows.extxyz"
    frames = [Atoms(SYMBOLS, scaled_positions=FRACTIONS, cell=CELLS["triclinic"], pbc=[True, False, True])
              for _ in range(2)]
    frames[1].positions[1] += [0.09, -0.3, 0.12]
    for i, frame in enumerate(frames):
        frame.new_array("site_id", np.arange(len(frame)) + 10 * (i + 1))
        frame.new_array("tagged", np.arange(len(frame)) < i + 1)
    write(source, frames)
    if provider == "ase":
        return [{"positions": a.positions, "symbols": a.get_chemical_symbols(),
                 "cell": a.cell.array, "pbc": list(a.pbc),
                 "id": a.get_array("site_id"), "tagged": a.get_array("tagged")}
                for a in read(source, index=":")]

    from canvas.io.extxyz import read_frames

    return [{"positions": x["positions"], "symbols": x["elements"], "cell": x["lattice"],
             "pbc": list(x["pbc"]), "id": x["properties"]["site_id"],
             "tagged": x["properties"]["tagged"]} for x in read_frames(source)]


def geometry_case(name, entries, reference, observe, function, *, unit="Å", atol=1e-9,
                  kind="independent-ase"):
    return (f"api-followup.{name}", entries, reference, kind, observe, unit, atol, 1e-9, function)


CASES = [
    geometry_case("native-builder", "canvas.StructureBuilder, canvas.core.builder.StructureBuilder.make_supercell",
                  "ase.build.make_supercell", "mixed-PBC shear, atom mapping and primitive-image reconstruction",
                  native_builder),
    geometry_case("core-periodic", "canvas.core.geometry.minimum_image/image_translations/cell_with_pbc/axial_periodic_direction",
                  "ase.geometry.find_mic, ase.neighborlist.neighbor_list and ase.Atoms.pbc",
                  "exact triclinic minimum images, mixed-PBC translations and axial index", core_geometry),
    geometry_case("typed-extxyz", "canvas.io.extxyz.read_frames", "ase.io.read/write (extxyz)",
                  "ordered two-frame geometry, flags, integer and logical atom columns",
                  native_extxyz_frames, atol=1e-8),
]
for dims, suffix in ((3, ""), (2, "_2D"), (1, "_1D")):
    CASES.append(geometry_case(
        f"kpath-{dims}d", f"canvas.core.kpath.KPath{suffix}, canvas.core.kpath.detect_structure_dimension",
        "ase.cell.Cell.bandpath", f"automatic dimensionality and canonical reciprocal landmark radii in {dims}D",
        partial(public_kpath, dimension=dims), unit="Å⁻¹"))

CASE_OPTIONS = {}


def crystor_estimators(provider, directory):
    species = {"Si": 4, "O": 8}
    factor = 1.32
    if provider == "ase":
        from ase.cell import Cell

        base = Cell.new([3.0, 4.0, 5.2])
        scaled = Cell(base.array * (2 * factor) ** (1 / 3))
        slab = Cell(base.array[:2].tolist() + [[0.0, 0.0, 0.0]])
        expanded = Cell(slab.array * np.sqrt(factor))
        repeat = Cell(base.array.copy())
        repeat[2] *= factor
        return {"volume_factor": scaled.volume / base.volume,
                "area_factor": expanded.area(2) / slab.area(2),
                "axial_factor": repeat.lengths()[2] / base.lengths()[2]}
    from canvas.crystor.lattice import estimate_axial_length, estimate_basal_area, estimate_volume

    return {
        "volume_factor": estimate_volume(species, 2, factor) / estimate_volume(species),
        "area_factor": estimate_basal_area(species, area_factor=factor) / estimate_basal_area(species),
        "axial_factor": estimate_axial_length(species, length_factor=factor) / estimate_axial_length(species),
    }


def crystor_wyckoff(provider, directory):
    sample = np.random.default_rng(81).random(3)
    if provider == "ase":
        from ase.spacegroup import Spacegroup

        group = Spacegroup(2)
        positions, _ = group.equivalent_sites(sample[None, :])
        inversion, shift = next((R, t) for R, t in group.get_symop() if np.linalg.det(R) < 0)
        result = {"id": group.no, "symbol": group.symbol.replace(" ", ""),
                  "affine": inversion @ sample + shift, "seed": sample,
                  "orbit": sorted(tuple(x) for x in np.round(positions, 10)),
                  "general_count": len(positions), "free_coordinates": list("xyz")}
    else:
        from canvas.crystor.symmetry import SymmetryOp, SymmetryRepository
        from canvas.crystor.wyckoff import ASUSampler, WyckoffCombinator

        group = SymmetryRepository().get_group("3D", 2)
        partition = WyckoffCombinator(group, prefer_general=True).solve_partition(2, max_solutions=1)
        site = partition[0][0]
        assert group.get_site(site.tag) is site
        seed = ASUSampler(group, "3D", random_seed=81).sample_seed(site)
        positions = site.scatter(seed) % 1.0
        result = {"id": group.number, "symbol": group.hermann_mauguin.replace(" ", ""),
                  "affine": SymmetryOp("-x,-y,-z").apply(seed), "seed": seed,
                  "orbit": sorted(tuple(x) for x in np.round(positions, 10)),
                  "general_count": site.multiplicity, "free_coordinates": sorted(site.get_free_variables())}
    return result


def crystor_dedup(provider, directory):
    cases = [(1.44, [1., 0., 0.], -0.184), (1.44, [1., 3., 2.], -0.185),
             (2.67, [1., 2., 3.], -0.06)]
    flags = (False, False, False)
    structures = []
    for step, (distance, shift, energy) in enumerate(cases):
        points = np.array([[0, 0, 0], [distance, 0, 0]]) + shift
        option = {"info": {"id": step, "energy_per_atom": energy}}
        structures.append(structure(provider, np.eye(3) * 12., flags, points, ["Ar", "Ar"],
                                    cartesian=True, **option))

    if provider == "ase":
        a, b, c = structures
        assert abs(a.get_distance(0, 1) - b.get_distance(0, 1)) < 1e-12
        assert abs(a.get_distance(0, 1) - c.get_distance(0, 1)) > 0.5
        center = a.positions.mean(axis=0)
        radius = np.sqrt(np.mean(np.sum((a.positions - center) ** 2, axis=1)))
        return {"radius": radius, "matches": [True, False], "winner": b.info["id"],
                "counts": [1, 2],
                "retained": [b.info["id"], c.info["id"]]}

    from canvas.crystor.dedup import PolymorphCluster, PolymorphDeduplicator

    a, b, c = structures
    cluster = PolymorphCluster(a, dimension="0D")
    matched = [cluster.matches(candidate, cluster.fingerprint) for candidate in (b, c)]
    radius = cluster.morph_metric
    counts = [cluster.hit_count]
    cluster.add_member(b)
    counts.append(cluster.hit_count)
    best = PolymorphDeduplicator(dimension="0D").deduplicate(structures)
    return {"radius": radius, "matches": matched, "winner": cluster.exemplar.info["id"],
            "counts": counts, "retained": [candidate.info["id"] for candidate in best]}


def crystor_basin(provider, directory):
    params = {
        "target_formula": "Ar2", "lattice_dim": "0D", "cluster_radius": 2.8,
        "basin_hopping_fraction": 0.95, "basin_hopping_step": 0.22,
        "basin_hopping_temperature": 40.0,
    }
    parent = structure(provider, np.eye(3) * 14., (False, False, False),
                       [[5., 6., 7.], [8., 6., 7.]], ["Ar", "Ar"], cartesian=True,
                       info={"trial_id": 16, "enthalpy_per_atom": -0.3})
    if provider == "ase":
        from ase import units

        proposal = parent.copy()
        proposal.positions[:, 0] += [0.22, -0.22]
        displacements = proposal.positions - parent.positions
        thermal_reject = np.exp(-2 * 1.7 / (units.kB * 40.0)) < 1e-10
        return {"group": 1, "formula_units": 1, "parent": 16,
                "displacement": np.max(np.linalg.norm(displacements, axis=1)),
                "center_drift": proposal.get_center_of_mass() - parent.get_center_of_mass(),
                "reject": bool(thermal_reject)}
    from canvas.crystor.basin import BasinHopper
    from canvas.crystor.distance import DistanceChecker
    from canvas.crystor.schema import resolve_crystor_params

    hopper = BasinHopper(resolve_crystor_params(params), DistanceChecker(data_dir=directory),
                         np.random.default_rng(73))
    hopper.observe(parent, 1, 1, None)
    proposal, group, z, iteration = hopper.propose()
    displacement = proposal.cartesian_coords - parent.cartesian_coords
    high = proposal.copy()
    high.info["enthalpy_per_atom"] = 1.4
    hopper.observe(high, 1, 1, iteration)
    return {"group": group, "formula_units": z, "parent": iteration,
            "displacement": np.max(np.linalg.norm(displacement, axis=1)),
            "center_drift": displacement.mean(axis=0), "reject": hopper.states[1][1] is parent}


def crystor_generated_dimensions(provider, directory):
    from ase import Atoms

    # These element/size choices sample geometry before invoking any potential.
    configuration = {0: ("cluster_radius", 2.8), 1: ("wire_radius", 1.7), 2: ("layer_thickness", 1.6)}
    vacancy = 18.7
    rows = []
    for dim, (option, bound) in configuration.items():
        flags = tuple(axis in {0: set(), 1: {2}, 2: {0, 1}}[dim] for axis in range(3))
        if provider == "ase":
            canonical = Atoms("Ar2", cell=[12., 12., 12.], pbc=flags)
            rows.append({"dimension": int(canonical.pbc.sum()), "symbols": canonical.get_chemical_symbols(),
                         "pbc": list(canonical.pbc), "confinement": True,
                         "vacuum": vacancy if dim > 0 else None})
            continue
        from canvas import CrystorEngine
        from canvas.crystor.engine import CrystorEngine as Engine

        assert CrystorEngine is Engine
        engine = CrystorEngine({
            "target_formula": "Ar2", "lattice_dim": f"{dim}d", "symmetry_groups": "1",
            "relax_atoms": False, "output_directory": str(directory / f"{dim}d"),
            "random_seed": 87, "vacuum_buffer": vacancy, option: bound,
        })
        assert engine.potential is None
        candidate = engine._generate_single_structure(1, 2)
        atoms = Atoms(candidate.elements, positions=candidate.cart_coords,
                      cell=candidate.lattice, pbc=candidate.pbc)
        if dim == 0:
            radial = np.linalg.norm(atoms.positions - atoms.cell.lengths() / 2, axis=1)
            confinement = radial.max() <= bound + 1e-9
            measured_vacancy = None
        elif dim == 1:
            radial = np.linalg.norm(atoms.positions[:, :2] - atoms.cell.lengths()[:2] / 2, axis=1)
            confinement = radial.max() <= bound + 1e-9
            measured_vacancy = atoms.cell.lengths()[0] - 2 * bound
        else:
            confinement = np.ptp(atoms.positions[:, 2]) <= bound + 1e-9
            measured_vacancy = atoms.cell.lengths()[2] - bound
        rows.append({"dimension": int(engine.lattice_dimension[0]), "symbols": atoms.get_chemical_symbols(),
                     "pbc": list(atoms.pbc), "confinement": bool(confinement),
                     "vacuum": measured_vacancy})
    return rows


CASES.extend([
    geometry_case("crystor-estimator-scaling",
                  "canvas.crystor.lattice.estimate_volume/estimate_basal_area/estimate_axial_length",
                  "ase.cell.Cell volume/area/length metrics", "relative packing factors within unclipped ranges",
                  crystor_estimators, unit="dimensionless", kind="ASE geometry invariant"),
    geometry_case("crystor-wyckoff",
                  "canvas.crystor.symmetry.SymmetryRepository/SymmetryGroup/WyckoffSite/SymmetryOp, canvas.crystor.wyckoff.WyckoffCombinator/ASUSampler",
                  "ase.spacegroup.Spacegroup", "identity and inversion orbit from a seeded ASU point",
                  crystor_wyckoff, unit="fractional"),
    geometry_case("crystor-dedup", "canvas.crystor.dedup.PolymorphCluster/PolymorphDeduplicator",
                  "ase.Atoms rigid-translation and internal-distance invariants",
                  "two distinct dimer distances and lower-label cluster exemplar", crystor_dedup),
    geometry_case("crystor-basin", "canvas.crystor.basin.BasinHopper",
                  "ase.Atoms coordinate invariants and ase.units.kB",
                  "COM-preserving perturbation scale and deterministic rejection of thermal uphill move",
                  crystor_basin, unit="Å, boolean", kind="ASE geometry invariant"),
    geometry_case("crystor-confinement", "canvas.CrystorEngine, canvas.crystor.engine.CrystorEngine._generate_single_structure",
                  "ase.Atoms positions, cell and PBC", "configured cluster radius, rod radius, slab thickness and vacuum padding",
                  crystor_generated_dimensions, kind="ASE geometry invariant"),
])

CASE_OPTIONS.update({
    "api-followup.crystor-confinement": tuple(
        ("crystor", parameter, "parameter") for parameter in
        ("cluster_radius", "wire_radius", "layer_thickness", "vacuum_buffer", "relax_atoms")
    ) + tuple(("crystor", "lattice_dim", f"{dimension}{letter}")
              for dimension in (0, 1, 2) for letter in ("d", "D")),
    "api-followup.crystor-basin": tuple(
        ("crystor", parameter, "parameter") for parameter in
        ("basin_hopping_fraction", "basin_hopping_step", "basin_hopping_temperature")
    ),
})
