"""Independent ASE checks for public structure, selectors and geometry helpers."""

from functools import partial

import numpy as np

from ase_geometry_cases import CELLS, FRACTIONS, SYMBOLS, fixed_mask, io_geometry, structure


def basic_properties(provider, directory):
    atoms = structure(provider, CELLS["triclinic"])
    if provider == "ase":
        return {
            **io_geometry(provider, atoms, False),
            "atomic_coordinates": atoms.get_scaled_positions(wrap=False),
            "fractional": atoms.get_scaled_positions(wrap=False),
            "numbers": atoms.get_atomic_numbers(), "count": len(atoms),
            "formula": atoms.get_chemical_formula(mode="hill"),
            "unique": list(dict.fromkeys(atoms.get_chemical_symbols())),
            "lengths": atoms.cell.lengths(), "angles": atoms.cell.angles(),
            "masses": atoms.get_masses(),
            "reciprocal_lattice": 2 * np.pi * atoms.cell.reciprocal().array,
            "reciprocal_vectors": 2 * np.pi * atoms.cell.reciprocal().array,
        }
    return {
        **io_geometry(provider, atoms, False),
        "positions": atoms.cartesian_coords, "cell": atoms.lattice_vectors,
        "atomic_coordinates": atoms.atomic_coords, "fractional": atoms.frac_coords,
        "numbers": atoms.atomic_numbers, "count": atoms.num_atoms,
        "formula": atoms.formula, "unique": atoms.species,
        "lengths": atoms.lattice_lengths, "angles": atoms.lattice_angles,
        "masses": atoms.masses,
        "reciprocal_lattice": atoms.reciprocal_lattice,
        "reciprocal_vectors": atoms.reciprocal_vectors,
    }


def site_arrays(provider, directory):
    moments = np.array([0.31, -0.42, -0.06, 0.75])
    velocities = np.arange(12).reshape(4, 3) * 0.001
    constraint = np.array([[1, 0, 0], [0, 0, 0], [0, 1, 1], [1, 1, 1]], dtype=bool)
    ids = np.array([20, 40, 60, 80])
    if provider == "ase":
        from ase import units
        from ase.constraints import FixCartesian

        atoms = structure(provider, CELLS["triclinic"])
        atoms.set_initial_magnetic_moments(moments)
        atoms.set_velocities(velocities / units.fs)
        atoms.set_constraint([FixCartesian(i, row) for i, row in enumerate(constraint) if row.any()])
        atoms.set_array("site_id", ids)
        saved = atoms.get_array("site_id")
        atoms.set_array("site_id", None)
        return {"ids": saved, "removed": "site_id" not in atoms.arrays,
                "moments": atoms.get_initial_magnetic_moments(), "velocities": atoms.get_velocities() * units.fs,
                "fixed": fixed_mask(provider, atoms), "movable": ~fixed_mask(provider, atoms)}
    atoms = structure(provider, CELLS["triclinic"])
    atoms.mag_moments = moments
    atoms.velocities = velocities
    atoms.fixed_atoms = constraint
    atoms.add_site_property("site_id", ids)
    saved = atoms.get_site_property("site_id")
    assert np.array_equal(saved, atoms.site_properties["site_id"])
    atoms.remove_site_property("site_id")
    return {"ids": saved, "removed": "site_id" not in atoms.site_properties,
            "moments": atoms.mag_moments, "velocities": atoms.velocities,
            "fixed": atoms.fixed_atoms, "movable": atoms.selective_mask}


def dictionary_roundtrip(provider, directory):
    atoms = structure(provider, CELLS["triclinic"], (True, False, True))
    values = np.array([0.17, -0.19, 0.27, 0.44])
    if provider == "ase":
        from ase import Atoms

        atoms.set_array("site_id", values)
        atoms = Atoms.fromdict(atoms.todict())
        saved = atoms.get_array("site_id")
    else:
        from canvas.core.structure import Structure

        atoms.add_site_property("site_id", values)
        atoms = Structure.from_dict(atoms.to_dict())
        saved = atoms.get_site_property("site_id")
    return {**io_geometry(provider, atoms, False), "rows": saved}


def dimensions(provider, directory):
    records = [
        (np.diag([4.2, 4.4, 5.7]), (True, True, True)),
        (np.diag([4.2, 4.4, 22.5]), (True, True, False)),
        (np.diag([4.2, 22.5, 24.1]), (True, False, False)),
        (np.zeros((3, 3)), (False, False, False)),
    ]
    results = []
    positions = [[0.12, 0.23, 0.34], [1.1, 1.2, 1.3], [2.2, 2.3, 2.4], [0.6, 0.7, 1.8]]
    for cell, pbc in records:
        atoms = structure(provider, cell, pbc, positions, cartesian=True)
        if provider == "ase":
            results.append([int(atoms.pbc.sum()), (~atoms.pbc).tolist(), atoms.cell.rank == 3])
        else:
            results.append([atoms.dimension, list(atoms.vacuum_axes), atoms.is_crystal])
    return results


def atoms_selector(provider, directory):
    cell = CELLS["orthorhombic"]
    atoms = structure(provider, cell)
    params = {"select_species": "O,C; O,Si",
              "select_atoms": "2-4; 1, O", "select_x_range": "0, 1.5", "select_y_range": "0.15,1.7"}
    if provider == "ase":
        symbols = np.asarray(atoms.get_chemical_symbols())
        positions = atoms.positions
        spatial = ((positions[:, 0] <= 1.5) & (positions[:, 1] >= 0.15) & (positions[:, 1] <= 1.7))
        index = np.arange(len(atoms))
        first = np.isin(symbols, ["O", "C"]) & (index >= 1) & spatial
        second = np.isin(symbols, ["O", "Si"]) & spatial
        masks = [first, second]
        entries = [{"positions": atoms[mask].positions, "mask": mask,
                    "indices": np.flatnonzero(mask), "count": len(atoms[mask])} for mask in masks]
        return {"groups": entries, "primary": np.flatnonzero(first),
                "one_based_and_symbol": np.flatnonzero(np.isin(index, [0, 3]) | (symbols == "O")),
                "range": sorted([3.8, -1.3]), "intersection": np.flatnonzero(first)}

    from canvas import AtomGroup, AtomSelector
    from canvas.core.selector import AtomGroup as Group, AtomSelector as Selector

    assert Group is AtomGroup and Selector is AtomSelector
    groups = AtomSelector.resolve_groups(atoms, params)
    assert all(isinstance(group, AtomGroup) for group in groups)
    entries = [{"positions": atoms.cart_coords[group.indices], "mask": group.mask,
                "indices": group.indices, "count": len(group)} for group in groups]
    return {
        "groups": entries, "primary": AtomSelector.from_params(atoms, params),
        "one_based_and_symbol": AtomSelector.parse_index_expression("1, 4, o", len(atoms), SYMBOLS),
        "range": AtomSelector.parse_range("3.8,-1.3"),
        "intersection": AtomSelector(atoms).select(["O", "C"], "2-4", x_range=[0, 1.5], y_range=[.15, 1.7]),
    }


def add_atom(provider, directory):
    atoms = structure(provider, CELLS["triclinic"])
    point = np.asarray([0.91, 0.17, 0.62])
    site_ids = np.arange(len(atoms)) + 10
    if provider == "ase":
        from ase import Atom

        atoms.set_array("site_id", site_ids)
        atoms.append(Atom("H", position=point @ atoms.cell.array))
        saved = atoms.get_array("site_id")
    else:
        atoms.add_site_property("site_id", site_ids)
        atoms.add_atom("H", point)
        saved = atoms.get_site_property("site_id")
    return {**io_geometry(provider, atoms, False), "site_ids": saved}


def selection_edit(provider, directory):
    atoms = structure(provider, CELLS["triclinic"])
    chosen = np.array([1, 2])
    site_ids = np.arange(len(atoms)) + 10
    if provider == "ase":
        atoms.set_array("site_id", site_ids)
        atoms.extend(atoms[chosen])
        selected = np.arange(len(atoms)) >= len(site_ids)
        symbols = atoms.symbols
        symbols[selected] = "S"
        cloned = io_geometry(provider, atoms, False)
        labels = atoms.get_array("site_id")
        del atoms[np.flatnonzero(selected)]
        remaining = atoms.get_array("site_id")
    else:
        atoms.add_site_property("site_id", site_ids)
        atoms.selected_atoms = np.isin(np.arange(len(atoms)), chosen)
        atoms.duplicate_selected_atoms()
        selected = atoms.selected_atoms
        atoms.substitute_selected_atoms("S")
        cloned = io_geometry(provider, atoms, False)
        labels = atoms.get_site_property("site_id")
        atoms.delete_selected_atoms()
        remaining = atoms.get_site_property("site_id")
    return {"duplicated": cloned, "selection": selected, "labels": labels,
            "remaining": io_geometry(provider, atoms, False), "remaining_labels": remaining}


def sorting(provider, directory):
    symbols = ["O", "Si", "O", "C"]
    points = np.array(FRACTIONS)[[2, 0, 1, 3]]
    ids = np.array([10, 20, 30, 40])
    atoms = structure(provider, CELLS["orthorhombic"], coordinates=points, symbols=symbols)
    if provider == "ase":
        atoms.set_array("site_id", ids)
        keys = zip(atoms.get_chemical_symbols(), atoms.get_scaled_positions()[:, 0])
        order = [i for i, _ in sorted(enumerate(keys), key=lambda item: item[1])]
        alphabetical = atoms[order]
        sorted_ids = alphabetical.get_array("site_id")
        custom = atoms[[1, 3, 0, 2]]
        custom_ids = custom.get_array("site_id")
    else:
        atoms.add_site_property("site_id", ids)
        alphabetical = atoms.sort_atoms(by=["element", "x"])
        sorted_ids = alphabetical.get_site_property("site_id")
        atoms.sort_by_species(["Si", "C", "O"])
        custom = atoms
        custom_ids = custom.get_site_property("site_id")
    return {"sorted": io_geometry(provider, alphabetical, False), "sorted_ids": sorted_ids,
            "custom": io_geometry(provider, custom, False), "custom_ids": custom_ids}


def translation_and_center(provider, directory):
    atoms = structure(provider, CELLS["orthorhombic"])
    shift = np.array([0.92, -0.11, 0.18])
    if provider == "ase":
        atoms.positions[[0, 3]] += shift @ atoms.cell.array
        atoms.wrap(eps=0)
        moved = atoms.positions.copy()
        atoms.center(axis=(2,))
    else:
        atoms.translate_atoms(shift, indices=[0, 3])
        moved = atoms.cart_coords.copy()
        atoms.center_atoms(axis=(False, False, True))
    return {"translated": moved, "centered": io_geometry(provider, atoms, False)}


def orientation(provider, directory, method):
    atoms = structure(provider, CELLS["triclinic"], (False, True, True))
    order = [2, 0, 1]
    if method == "swap_axes":
        order = [2, 1, 0]
    if provider == "ase":
        if method == "orthogonalize":
            # Start with a rotated cell to exercise the rigid canonicalization.
            atoms.rotate(39.0, [1, 1, 1], rotate_cell=True)
            canonical, transform = atoms.cell.standard_form()
            atoms.positions[:] = atoms.positions @ transform.T
            atoms.cell = canonical
            atoms = atoms[np.argsort(atoms.get_chemical_symbols(), kind="stable")]
        else:
            atoms.cell = atoms.cell.array[order]
            atoms.pbc = atoms.pbc[order]
    elif method == "permute_axes":
        atoms.permute_axes(order)
    elif method == "swap_axes":
        atoms.swap_axes("a", "c")
    else:
        atoms = atoms.rotate_lattice([1, 1, 1], 39.0).orthogonalize()
    return io_geometry(provider, atoms, False)


def lattice_edit(provider, directory, mode):
    atoms = structure(provider, CELLS["triclinic"])
    if provider == "ase":
        from ase.cell import Cell

        if mode == "rotate":
            atoms.rotate(27.0, [0, 0, 1], rotate_cell=True)
        else:
            params = atoms.cell.cellpar()
            params[0], params[4] = 5.7, 87.2
            atoms.set_cell(Cell.fromcellpar(params), scale_atoms=mode == "fractional")
    elif mode == "rotate":
        atoms = atoms.rotate_lattice([0, 0, 1], 27.0)
    else:
        atoms.modify_lattice(a=5.7, beta=87.2, fix_atoms_in=mode)
    return io_geometry(provider, atoms, False)


def reflect(provider, directory, selected):
    atoms = structure(provider, CELLS["orthorhombic"], (False, False, False))
    if provider == "ase":
        pivot = 1.15
        if selected:
            copied = atoms[[0, 2]]
            copied.positions[:, 0] = 2 * pivot - copied.positions[:, 0]
            atoms.extend(copied)
        else:
            transformed = atoms.cell.array.copy()
            transformed[:, 0] *= -1
            atoms.cell = transformed
            atoms.positions[:, 0] = 2 * pivot - atoms.positions[:, 0]
    elif selected:
        atoms.selected_atoms = [1, 3]
        atoms.mirror_selected_atoms([1, 0, 0], [1.15, 0, 0])
    else:
        atoms = atoms.mirror_lattice([1, 0, 0], [1.15, 0, 0])
    return io_geometry(provider, atoms, False)


def rotate_selection(provider, directory):
    atoms = structure(provider, CELLS["triclinic"], (False, False, False))
    pivot = [0.20, 0.30, 0.45]
    chosen = [0, 3]
    if provider == "ase":
        subset = atoms[chosen]
        subset.rotate(29.0, [1, 1, 1], center=pivot)
        atoms.positions[chosen] = subset.positions
    else:
        atoms.selected_atoms = np.isin(np.arange(len(atoms)), chosen)
        atoms.rotate_selected_atoms([1, 1, 1], 29.0, center=pivot)
    return io_geometry(provider, atoms, False)


def connected_merge(provider, directory):
    symbols = ["Si", "Si", "O", "C"]
    fractions = [[0.992, 0.3, 0.4], [0.012, 0.3, 0.4],
                 [0.15, 0.3, 0.4], [0.42, 0.75, 0.69]]
    atoms = structure(provider, CELLS["orthorhombic"], coordinates=fractions, symbols=symbols)
    if provider == "ase":
        from ase.neighborlist import neighbor_list
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components

        i, j = neighbor_list("ij", atoms, 0.62)
        _, labels = connected_components(csr_matrix((np.ones(len(i)), (i, j)), shape=(len(atoms), len(atoms))))
        connected = np.flatnonzero(labels == labels[0])
        atoms.positions[0] += 0.5 * atoms.get_distance(0, 1, mic=True, vector=True)
        del atoms[1]
        atoms.wrap(eps=0)
    else:
        atoms.select_connected_atoms(0, cutoff=0.62)
        connected = np.flatnonzero(atoms.selected_atoms)
        atoms.merge_overlapping_atoms(tolerance=0.11)
    return {"connected": connected, "merged": io_geometry(provider, atoms, False)}


def case(name, entries, reference, observable, func, *, atol=1e-9, unit="Å", kind="independent-ase"):
    return (f"structure.{name}", entries, reference, kind, observable, unit, atol, 1e-9, func)


CASES = [
    case("properties",
         "Structure.atomic_coords/atomic_numbers/atomic_species/cartesian_coords/frac_coords/formula/lattice_angles/lattice_lengths/lattice_vectors/masses/num_atoms/pbc/reciprocal_lattice/reciprocal_vectors/species",
         "ase.Atoms and ase.cell.Cell",
         "array coordinates, species, formula, cell metric, masses and 2π reciprocal basis",
         basic_properties, atol=0.001, unit="Å, degrees, u, Å⁻¹"),
    case("site-arrays", "Structure.add_site_property/get_site_property/remove_site_property/site_properties/fixed_atoms/selective_mask/velocities/mag_moments",
         "ase.Atoms arrays, FixCartesian and ase.units.fs",
         "indexed array ownership, removed property, masks, magnetic moments and velocity units",
         site_arrays, unit="Å/fs, μB, masks"),
    case("dictionary", "Structure.to_dict/from_dict", "ase.Atoms.todict/fromdict",
         "geometry and indexed data after round-tripping through each native dictionary", dictionary_roundtrip),
    case("dimensions", "Structure.dimension/vacuum_axes/is_crystal",
         "ase.Atoms.pbc and ase.cell.Cell.rank",
         "unambiguous 0D–3D structures with and without boxed vacuum", dimensions, atol=0, unit="integer, boolean flags"),
    case("selectors",
         "canvas.AtomGroup, canvas.AtomSelector, canvas.core.selector.AtomGroup, canvas.core.selector.AtomSelector",
         "ase.Atoms chemical/Cartesian masks and indexed slices",
         "one-based syntax, union/intersection, broadcast groups and ordered subset membership",
         atoms_selector),
    case("add", "Structure.add_atom", "ase.Atom + Atoms.append",
         "fractional append with zero default for appended property", add_atom),
    case("selection-edits", "Structure.selected_atoms/duplicate_selected_atoms/substitute_selected_atoms/delete_selected_atoms",
         "ase.Atoms slice/extend/symbols/del", "clone, relabel and delete with indexed properties", selection_edit),
    case("sort", "Structure.sort_atoms/sort_by_species", "ase.Atoms indexed slice",
         "stable geometric ordering within element blocks and custom element order", sorting),
    case("translate-center", "Structure.translate_atoms/center_atoms", "ase.Atoms.wrap/center",
         "selected fractional translation and periodic-axis bounding-box center", translation_and_center),
    case("rotate-selection", "Structure.rotate_selected_atoms", "ase.Atoms sliced rotate",
         "rigid rotation of selected sites around a Cartesian pivot", rotate_selection),
    case("connect-merge", "Structure.select_connected_atoms/merge_overlapping_atoms",
         "ase.neighborlist.neighbor_list + ase.Atoms.get_distance",
         "periodic connection graph and closest-image midpoint of overlapping same-species sites",
         connected_merge),
]
for method in ("permute_axes", "swap_axes", "orthogonalize"):
    CASES.append(case(method, f"Structure.{method}", "ase.Atoms cell and ase.cell.Cell.standard_form",
                      "cell basis and physical sites after the requested transform",
                      partial(orientation, method=method)))
for mode in ("fractional", "cartesian", "rotate"):
    CASES.append(case(f"lattice-{mode}", "Structure.rotate_lattice" if mode == "rotate" else "Structure.modify_lattice",
                      "ase.cell.Cell.fromcellpar and ase.Atoms.set_cell/rotate",
                      "cell and positions using the requested fixed-coordinate convention",
                      partial(lattice_edit, mode=mode)))
for selected in (False, True):
    method = "mirror_selected_atoms" if selected else "mirror_lattice"
    CASES.append(case(method, f"Structure.{method}", "ase.Atoms Cartesian reflection and slicing",
                      "reflected positions and cells or appended sites", partial(reflect, selected=selected)))


CASE_OPTIONS = {}


def slab_build(provider, directory):
    atoms = structure(provider, CELLS["cubic"], coordinates=[[0, 0, 0]], symbols=["Cu"])
    if provider == "ase":
        from ase.build import surface

        atoms = surface(atoms, (0, 0, 1), layers=3, vacuum=4.4, periodic=True)
        atoms.positions[:, 2] -= atoms.positions[:, 2].min()
    else:
        atoms = atoms.make_slab([0, 0, 1], 3, 8.8, from_conventional=False)
    return io_geometry(provider, atoms, False)


def vacuum(provider, directory):
    atoms = structure(provider, CELLS["orthorhombic"], (True, True, False))
    if provider == "ase":
        atoms.center(vacuum=5.2, axis=2)
        atoms.positions[:, 2] -= atoms.positions[:, 2].min()
    else:
        atoms = atoms.add_vacuum(2, 10.4)
    return io_geometry(provider, atoms, False)


def adsorbate(provider, directory):
    atoms = structure(provider, np.diag([4.0, 5.0, 15.0]), (True, True, False),
                      [[0.0, 0.0, 2.0], [2.0, 2.5, 2.0]], ["Cu", "Cu"], cartesian=True)
    guest = structure(provider, np.eye(3) * 8.0, (False, False, False),
                      [[0, 0, 0]], ["H"], cartesian=True)
    if provider == "ase":
        from ase.build import add_adsorbate

        add_adsorbate(atoms, guest, 1.87, position=(1.0, 1.25))
    else:
        atoms = atoms.add_adsorbate(guest, 1.87, [0.25, 0.25])
    return io_geometry(provider, atoms, False)


def primitive_and_symmetry(provider, directory):
    side = 5.13
    fractions = [[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]]
    atoms = structure(provider, np.eye(3) * side, coordinates=fractions, symbols=["Cu"] * 4)
    if provider == "ase":
        from ase.build import bulk
        from ase.spacegroup import Spacegroup

        primitive = bulk("Cu", "fcc", a=side, cubic=False)
        conventional = bulk("Cu", "fcc", a=side, cubic=True)
        symmetry = Spacegroup(225)
        items = {
            "primitive_volume": primitive.get_volume(), "primitive_count": len(primitive),
            "conventional_volume": conventional.get_volume(), "conventional_count": len(conventional),
            "lattice_input": atoms.cell.array, "fractional_input": atoms.get_scaled_positions(),
            "atomic_input": atoms.get_atomic_numbers(), "space_group": symmetry.no,
            "n_symmetries": len(symmetry.get_symop()),
        }
    else:
        primitive = atoms.primitive_cell()
        conventional = primitive.conventional_cell()
        lattice, fractional, numbers = atoms.get_spglib_cell()
        dataset = atoms.symmetry_dataset()
        items = {
            "primitive_volume": primitive.volume, "primitive_count": primitive.num_atoms,
            "conventional_volume": conventional.volume, "conventional_count": conventional.num_atoms,
            "lattice_input": lattice, "fractional_input": fractional,
            "atomic_input": numbers, "space_group": atoms.symmetry.spacegroup_number,
            "n_symmetries": len(dataset["rotations"]),
        }
    return items


def kpath_and_wigner(provider, directory):
    atoms = structure(provider, np.eye(3) * 4.0, coordinates=[[0., 0., 0.]], symbols=["Si"])
    labels = ("X", "M", "R")
    if provider == "ase":
        from ase.dft.bz import bz_vertices

        points = atoms.cell.bandpath().special_points
        basis = 2 * np.pi * atoms.cell.reciprocal().array
        vertices = [vertex for face, _ in bz_vertices(atoms.cell.array) for vertex in face]
        volume = atoms.get_volume()
    else:
        points = atoms.kpath.points
        basis = atoms.reciprocal_vectors
        analysis = atoms.wigner_seitz
        vertices = analysis.cell_vertices
        volume = analysis.volume
    return {"special_point_norms": [np.linalg.norm(np.asarray(points[name]) @ basis) for name in labels],
            "vertices": np.unique(np.round(vertices, 10), axis=0), "volume": volume}


def perturbation(provider, directory):
    atoms = structure(provider, CELLS["triclinic"], (False, False, False))
    chosen = np.array([1, 2])
    directions = [True, False, True]
    amplitude = 0.037
    if provider == "ase":
        before = atoms.positions.copy()
        noise = np.random.RandomState(413).uniform(-1.0, 1.0, size=(len(chosen), 3))
        noise *= directions
        changes = amplitude * noise / np.linalg.norm(noise, axis=1, keepdims=True)
        atoms.positions[chosen] += changes
        # Both selected sites are oxygen, so weighted and geometric means agree.
        atoms.positions[chosen] += before[chosen].mean(axis=0) - atoms[chosen].get_center_of_mass()
    else:
        atoms.selected_atoms = [2, 3]
        np.random.seed(413)
        atoms.perturb_selected_atoms(amplitude, directions=directions,
                                     mass_weighted=True, preserve_com=True)
    return io_geometry(provider, atoms, False)


def native_poscar(provider, directory):
    from ase.io import read, write

    source = directory / "source.vasp"
    atoms = structure("ase", CELLS["triclinic"])
    write(source, atoms, direct=False)
    if provider == "ase":
        return io_geometry(provider, read(source, format="vasp"), False)
    from canvas.core.structure import read_poscar, write_poscar

    imported = read_poscar(source)
    target = directory / "POSCAR"
    write_poscar(imported, target, direct=False)
    return io_geometry("ase", read(target, format="vasp"), False)


def native_extxyz(provider, directory):
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import read, write

    template = structure("ase", CELLS["triclinic"], pbc=(True, False, True))
    frames = [template.copy(), template.copy()]
    frames[1].positions[0] += [0.1, -0.03, 0.05]
    e = [-1.7, -1.5]
    forces = [np.full((len(frame), 3), 0.2 * (step + 1)) for step, frame in enumerate(frames)]
    expected = directory / "ase.extxyz"
    for frame, energy, force in zip(frames, e, forces):
        frame.calc = SinglePointCalculator(frame, energy=energy, forces=force)
    write(expected, frames, format="extxyz")

    def observe(images):
        return [{"geometry": io_geometry("ase", frame, False),
                 "energy": frame.get_potential_energy(), "forces": frame.get_forces()} for frame in images]

    if provider == "ase":
        values = observe(read(expected, index=":", format="extxyz"))
        return {"file": values, "stream": values, "single": values[1]}
    from canvas.core.structure import ExtXYZWriter, read_extxyz, write_extxyz

    loaded = [read_extxyz(expected, frame_idx=i) for i in range(2)]
    target = directory / "canvas.extxyz"
    stream_path = directory / "stream.extxyz"
    single = directory / "single.extxyz"
    write_extxyz(target, loaded, energies=e, forces=forces)
    with ExtXYZWriter(stream_path) as stream:
        for frame, energy, force in zip(loaded, e, forces):
            stream.write_frame(frame, energy=energy, forces=force)
    loaded[1].to_extxyz(single, energy=e[1], forces=forces[1])
    return {"file": observe(read(target, index=":", format="extxyz")),
            "stream": observe(read(stream_path, index=":", format="extxyz")),
            "single": observe([read(single, format="extxyz")])[0]}


CASES.extend([
    case("slab", "Structure.make_slab", "ase.build.surface + ase.Atoms translation",
         "three Cu(001) layers and a specified total vacuum gap", slab_build),
    case("vacuum", "Structure.add_vacuum", "ase.Atoms.center(vacuum=..., axis=2)",
         "normal gap, retained in-plane cell and re-anchored Cartesian block", vacuum),
    case("adsorbate", "Structure.add_adsorbate", "ase.build.add_adsorbate",
         "fractional-to-Cartesian site alignment and retention of slab boundary flags", adsorbate),
    case("fcc-symmetry", "Structure.primitive_cell/conventional_cell/get_spglib_cell/symmetry/symmetry_dataset",
         "ase.build.bulk and ase.spacegroup.Spacegroup(225)",
         "FCC cell multiplicities, volumes, geometry payload and space-group operation count",
         primitive_and_symmetry, unit="Å, Å³, integer"),
    case("reciprocal-path-wigner", "Structure.kpath/wigner_seitz",
         "ase.cell.Cell.bandpath and ase.dft.bz.bz_vertices",
         "simple-cubic reciprocal landmark norms and real-space Wigner–Seitz vertices",
         kpath_and_wigner, unit="Å, Å⁻¹, Å³"),
    case("perturb", "Structure.perturb_selected_atoms", "ase.Atoms indexed positions and center of mass",
         "seeded anisotropic fixed-amplitude perturbation with equal-mass COM preservation",
         perturbation),
    case("native-poscar", "canvas.core.structure.read_poscar, canvas.core.structure.write_poscar",
         "ase.io.read/write (vasp)", "native read and Cartesian write cross-checked in ASE", native_poscar),
    case("native-extxyz",
         "Structure.to_extxyz, canvas.core.structure.read_extxyz, canvas.core.structure.write_extxyz, canvas.core.structure.ExtXYZWriter",
         "ase.io.read/write (extxyz)", "native per-frame read, two export routes, streaming and label readback",
         native_extxyz, atol=1e-7, unit="Å, eV, eV/Å"),
])


def crystor_composition(provider, directory):
    formula = "Si4O8"
    if provider == "ase":
        from ase import Atoms
        from ase.formula import Formula
        from ase.spacegroup import Spacegroup

        empirical, multiplier = Formula(formula).reduce()
        per_unit = len(Atoms(str(empirical)))
        groups = [Spacegroup(number).no for number in (1, 221, 222)]
        return {"raw": Formula(formula).count(), "reduced": empirical.count(),
                "gcd": multiplier, "multiplicities": [z for z in range(1, 6) if 6 <= z * per_unit <= 12],
                "groups": groups, "raw_groups": groups, "dimension": "3D"}
    from canvas.crystor.schema import parse_composition, parse_group_selection, resolve_crystor_params

    selection = "222-221, 1, 222"
    resolved = resolve_crystor_params({
        "composition": formula, "dimension": "3d", "num_formula_units": "1-5",
        "min_atoms": 6, "max_atoms": 12, "groups": selection,
    })
    return {"raw": parse_composition(formula), "reduced": resolved["parsed_composition"],
            "gcd": resolved["gcd_multiplier"], "multiplicities": resolved["allowable_z_pool"],
            "groups": resolved["parsed_groups"], "raw_groups": parse_group_selection(selection),
            "dimension": resolved["lattice_dim"]}


def crystor_lattice(provider, directory):
    from ase.cell import Cell

    parameters = [3.79, 4.81, 6.23, 91.4, 87.2, 73.1]
    if provider == "ase":
        cell = Cell.fromcellpar(parameters)
        bulk = Cell.new([2.6, 2.6, 2.6])
        square = Cell.new([2.7, 2.7, 0.0])
        volume_scaled = bulk.copy()
        volume_scaled *= 1.37 ** (1 / 3)
        return {"cell": cell.array, "parameters": cell.cellpar(), "bulk_is_cubic": bulk.get_bravais_lattice().name == "CUB",
                "scaled_volume": volume_scaled.volume / bulk.volume,
                "layer_is_square": square.get_bravais_lattice().name == "SQR",
                "vacuum": 22.5, "boundaries": [True, True, False],
                "canonical_dimension": "2D"}

    from canvas.crystor.lattice import (
        LatticeGenerator, get_2d_planar_system, get_3d_crystal_system,
        lattice_parameters_to_matrix, matrix_to_lattice_parameters, normalize_dimension,
        validate_symmetry_group,
    )

    cell = lattice_parameters_to_matrix(*parameters)
    generator = LatticeGenerator(random_seed=75)
    validate_symmetry_group("3D", 221)
    validate_symmetry_group("2D", 61)
    primitive, _, _, _ = generator.generate("3D", 221, {"Si": 1})
    scaled, _, _, _ = generator.generate("3D", 221, {"Si": 1}, volume_factor=1.37)
    layer, _, pbc, _ = generator.generate("2D", 61, {"Si": 1}, vacuum_override=22.5)
    return {
        "cell": cell, "parameters": matrix_to_lattice_parameters(cell),
        "bulk_is_cubic": get_3d_crystal_system(221) == "cubic" and Cell(primitive).get_bravais_lattice().name == "CUB",
        "scaled_volume": Cell(scaled).volume / Cell(primitive).volume,
        "layer_is_square": get_2d_planar_system(61) == "square" and Cell(layer).get_bravais_lattice(pbc=pbc).name == "SQR",
        "vacuum": np.linalg.norm(layer[2]), "boundaries": list(pbc), "canonical_dimension": normalize_dimension(" 2 "),
    }


def crystor_periodic(provider, directory):
    flags = (False, True, True)
    cell = np.asarray(CELLS["triclinic"])
    delta = np.asarray([0., 0.51, 0.49])
    cutoff = 4.37
    atoms = structure(provider, cell, flags)
    if provider == "ase":
        from ase.geometry import find_mic
        from ase.neighborlist import neighbor_list

        shortest, _ = find_mic(delta @ cell, atoms.cell, pbc=atoms.pbc)
        i, j, distances = neighbor_list("ijd", atoms, cutoff)
        rows = sorted(zip(i, j, distances))
        pair = atoms.get_all_distances(mic=True)
        aux = structure(provider, cell, flags, coordinates=[[0., 0., 0.], delta], symbols=["Si", "O"])
        i, j, shifts = neighbor_list("ijS", aux, cutoff)
        images = [tuple(shift) for shift in shifts[(i == 0) & (j == 1)]]
        return {"cell": aux.cell.array, "pbc": list(aux.pbc), "minimum_image": shortest,
                "pairwise": pair, "physical_images": sorted(images), "neighbors": rows}

    from canvas.crystor.distance import DistanceChecker
    from canvas.crystor.fingerprint import image_shifts, nearest_displacement, neighbor_distances, validate_lattice
    from canvas.crystor.geometry import with_boundary

    original = structure(provider, cell)
    updated = with_boundary(original, flags)
    assert tuple(updated.pbc) == flags
    assert all(original.pbc)
    rows = sorted(neighbor_distances(atoms, cutoff))
    pair = DistanceChecker(data_dir=directory).compute_distance_matrix(atoms.frac_coords, atoms.frac_coords,
                                                                        cell, pbc=flags)
    images = [shift for shift in image_shifts(cell, flags, cutoff, delta)
              if np.linalg.norm((delta + shift) @ cell) < cutoff]
    return {"cell": validate_lattice(cell), "pbc": list(updated.pbc),
            "minimum_image": nearest_displacement(delta, cell, flags),
            "pairwise": pair, "physical_images": sorted(images), "neighbors": rows}


def crystor_descriptors(provider, directory):
    atoms = structure(provider, CELLS["triclinic"], (False, True, True))
    bins = 80
    r_max = 8.0
    if provider == "ase":
        from itertools import combinations_with_replacement

        from ase.neighborlist import neighbor_list
        from scipy.ndimage import gaussian_filter1d
        from scipy.spatial.distance import cosine

        types = atoms.get_chemical_symbols()
        pairs = list(combinations_with_replacement(sorted(set(types)), 2))
        i, j, distances = neighbor_list("ijd", atoms, r_max)
        channels = np.array([np.histogram(
            distances[[tuple(sorted((types[first], types[second]))) == pair for first, second in zip(i, j)]],
            bins=bins, range=(0, r_max),
        )[0] for pair in pairs], dtype=float)
        smooth = lambda rows: gaussian_filter1d(rows, sigma=1.0, mode="constant", truncate=5)
        signal = np.arange(9, dtype=float)
        raw = smooth(channels.sum(axis=0))
        chemical = smooth(channels).ravel()
        rdf = raw / np.linalg.norm(raw)
        chemical /= np.linalg.norm(chemical)
        return {"rdffp": rdf, "chemicalfp": chemical, "pairs": pairs,
                "smooth": smooth(signal), "similarity": 1 - cosine(rdf, rdf[::-1])}

    from canvas.crystor.fingerprint import (
        compute_chemical_fingerprint, compute_rdf_fingerprint, cosine_similarity, gaussian_smooth_1d,
    )

    rdf = compute_rdf_fingerprint(atoms, r_max=r_max, num_bins=bins, sigma=0.1)
    pairs, chemical = compute_chemical_fingerprint(atoms)
    return {"rdffp": rdf, "chemicalfp": chemical, "pairs": pairs,
            "smooth": gaussian_smooth_1d(np.arange(9, dtype=float), sigma_bins=1.0),
            "similarity": cosine_similarity(rdf, rdf[::-1])}


CASES.extend([
    case("crystor-composition",
         "canvas.crystor.schema.parse_composition/parse_group_selection/resolve_stoichiometry_and_multiplicity/resolve_crystor_params",
         "ase.Formula, ase.Atoms and ase.spacegroup.Spacegroup",
         "empirical composition, multiplicities from atom bounds, accepted dimension and selected groups",
         crystor_composition, atol=0, unit="counts, symbols"),
    case("crystor-lattice",
         "canvas.crystor.lattice.LatticeGenerator/lattice_parameters_to_matrix/matrix_to_lattice_parameters/normalize_dimension/validate_symmetry_group/get_3d_crystal_system/get_2d_planar_system",
         "ase.cell.Cell and ASE Bravais lattices", "oblique cell conversion, cubic volume scaling, square 2D symmetry and open-axis extent",
         crystor_lattice, unit="Å, degrees, dimensionless"),
    case("crystor-periodic",
         "canvas.crystor.geometry.with_boundary, canvas.crystor.distance.DistanceChecker, canvas.crystor.fingerprint.validate_lattice/nearest_displacement/image_shifts/neighbor_distances",
         "ase.geometry.find_mic, ase.Atoms.get_all_distances and ase.neighborlist.neighbor_list",
         "boundary override, shortest triclinic images, physical image translations and directed pairs",
         crystor_periodic),
    case("crystor-descriptors",
         "canvas.crystor.fingerprint.compute_rdf_fingerprint/compute_chemical_fingerprint/gaussian_smooth_1d/cosine_similarity",
         "ase.neighborlist.neighbor_list plus SciPy Gaussian convolution",
         "normalized directed-pair RDF and element-channel fingerprints in mixed PBC",
         crystor_descriptors, unit="dimensionless"),
])
CASE_OPTIONS.update({
    "structure.crystor-composition": tuple(
        ("crystor", parameter, "parameter") for parameter in
        ("target_formula", "formula_units", "min_atoms", "max_atoms", "symmetry_groups")
    ) + (("crystor", "lattice_dim", "3d"), ("crystor", "lattice_dim", "3D")),
})
