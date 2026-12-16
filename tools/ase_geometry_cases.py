"""Zero-force structure and interchange comparisons against ASE."""

from functools import partial

import numpy as np


ROOT3 = np.sqrt(3.0)
CELLS = {
    "cubic": [[5, 0, 0], [0, 5, 0], [0, 0, 5]],
    "tetragonal": [[5, 0, 0], [0, 5, 0], [0, 0, 8]],
    "orthorhombic": [[4, 0, 0], [0, 5, 0], [0, 0, 7]],
    "hexagonal": [[5, 0, 0], [-2.5, 2.5 * ROOT3, 0], [0, 0, 8]],
    "trigonal": [[4, 0, 0], [1, np.sqrt(15), 0],
                 [1, 3 / np.sqrt(15), np.sqrt(14.4)]],
    "monoclinic": [[5, 0, 0], [0, 6, 0], [-2.4, 0, 6.4]],
    "triclinic": [[5, 0, 0], [1.2, 4.5, 0], [-0.6, 1.7, 6.4]],
}
SYMBOLS = ["Si", "O", "O", "C"]
FRACTIONS = [[0.08, 0.11, 0.22], [0.32, 0.24, 0.17],
             [0.41, 0.37, 0.44], [0.23, 0.15, 0.48]]
PERIODIC = (True, True, True)


def structure(provider, cell, pbc=PERIODIC, coordinates=FRACTIONS,
              symbols=SYMBOLS, cartesian=False, **properties):
    if provider == "ase":
        from ase import Atoms

        mode = "positions" if cartesian else "scaled_positions"
        return Atoms(symbols, cell=cell, pbc=pbc, **{mode: coordinates}, **properties)

    from canvas.core.structure import Structure

    return Structure(cell, symbols, coordinates, pbc=pbc,
                     coords_are_cartesian=cartesian, **properties)


def geometry(provider, directory, system):
    atoms = structure(provider, CELLS[system])
    keys = ("a", "b", "c", "alpha", "beta", "gamma")
    if provider == "ase":
        return {
            "cell_parameters": atoms.cell.cellpar(),
            "volume": atoms.get_volume(),
            "positions": atoms.get_positions(),
            "fractions": atoms.get_scaled_positions(wrap=False),
            "raw_distance": atoms.get_distance(0, 2, mic=False),
            "angle": atoms.get_angle(0, 1, 2, mic=False),
            "torsion": atoms.get_dihedral(0, 1, 2, 3, mic=False),
        }
    parameters = atoms.lattice_parameters()
    return {
        "cell_parameters": [parameters[key] for key in keys],
        "volume": atoms.volume,
        "positions": atoms.cart_coords,
        "fractions": atoms.frac_coords,
        "raw_distance": atoms.get_distance(0, 2, mic=False),
        "angle": atoms.get_angle(0, 1, 2, mic=False),
        "torsion": atoms.get_dihedral(0, 1, 2, 3, mic=False) % 360.0,
    }


def reciprocal(provider, directory, system):
    atoms = structure(provider, CELLS[system])
    coefficients = np.array([[0, 0, 0], [0.24, -0.36, 0.81], [0.5, 0.25, -0.25]])
    if provider == "ase":
        from ase.cell import Cell

        basis = Cell(2 * np.pi * atoms.cell.reciprocal())
        points = basis.cartesian_positions(coefficients)
        return {
            "basis": np.asarray(basis), "volume": basis.volume,
            "points": points, "fractions": basis.scaled_positions(points),
        }
    lattice = atoms.reciprocal
    points = lattice.frac_to_cart(coefficients)
    return {
        "basis": lattice.vectors, "volume": lattice.volume,
        "points": points, "fractions": lattice.cart_to_frac(points),
    }


def periodic_geometry(provider, directory, pbc, singular=False):
    cell = np.array([[5., 0., 0.], [2.4, 4.2, 0.], [0.7, 0.3, 6.]])
    fractional = [[0.1, 0.1, 0.12], [0.59, 0.59, 0.23],
                  [-0.21, 0.29, 0.61], [0.35, -0.17, 0.74]]
    cartesian = np.array(fractional) @ cell
    if singular:
        cell[~np.array(pbc)] = 0.0
    atoms = structure(provider, cell, pbc, cartesian, cartesian=True)
    values = {
        "pbc": list(atoms.pbc),
        "distance": atoms.get_distance(0, 1, mic=True),
        "angle": atoms.get_angle(0, 1, 2, mic=True),
        "torsion": atoms.get_dihedral(0, 1, 2, 3, mic=True) % 360.0,
    }
    if provider == "ase":
        atoms.wrap(eps=0.0)
        values["wrapped"] = atoms.positions
    else:
        atoms.wrap_positions()
        values["wrapped"] = atoms.cart_coords
    return values


def neighbors(provider, directory, pbc, shifted=False, singular=False):
    cell = [[3.2, 0, 0], [1.4, 3.7, 0], [0.2, 0.3, 4.5]]
    fractions = np.array([[0.11, 0.22, 0.25], [0.31, 0.38, 0.27],
                          [0.71, 0.84, 0.88], [0.41, 0.67, 0.39]])
    if shifted:
        fractions[1] += [4, -5, 3]
    if singular:
        cell = np.asarray(cell, dtype=float)
        positions = fractions @ cell
        cell[~np.asarray(pbc)] = 0.0
        atoms = structure(provider, cell, pbc, positions, cartesian=True)
    else:
        atoms = structure(provider, cell, pbc, fractions)
    cutoff = 4.81
    if provider == "ase":
        from ase.neighborlist import neighbor_list

        i, j, shifts, distances = neighbor_list("ijSd", atoms, cutoff)
        rows = [[int(site), *map(int, shift), float(distance)]
                for site, shift, distance in zip(j[i == 0], shifts[i == 0], distances[i == 0])]
    else:
        rows = [[int(index), *map(int, image), float(distance)]
                for index, distance, image in atoms.get_neighbors(0, cutoff)]
    return sorted(rows)


def supercell(provider, directory):
    transform = [[2, 1, 0], [0, 2, 0], [0, 0, 1]]
    atoms = structure(provider, CELLS["triclinic"])
    if provider == "ase":
        from ase.build import make_supercell

        changed = make_supercell(atoms, transform)
        cell = changed.cell.array
        rows = zip(changed.get_chemical_symbols(), changed.get_scaled_positions())
    else:
        changed = atoms.apply_transformation(transform)
        cell = changed.lattice
        rows = zip(changed.elements, np.mod(changed.frac_coords, 1.0))
    sites = sorted((symbol, *np.round(point, 10)) for symbol, point in rows)
    return {"cell": cell, "sites": sites}


def cell_scaling(provider, directory):
    old_cell = np.array(CELLS["triclinic"])
    strain = np.diag([1.04, 0.97, 1.08])
    atoms = structure(provider, old_cell)
    if provider == "ase":
        atoms.set_cell(old_cell @ strain, scale_atoms=True)
        return {"cell": atoms.cell.array, "positions": atoms.positions}
    changed = atoms.apply_strain([0.04, -0.03, 0.08])
    return {"cell": changed.lattice, "positions": changed.cart_coords}


def selection(provider, directory):
    atoms = structure(provider, CELLS["orthorhombic"])
    translation = np.array([0.88, -0.26, 0.41])
    if provider == "ase":
        mask = np.isin(atoms.get_chemical_symbols(), ["O"])
        mask[0] = True
        selected = atoms[mask]
        selected.set_scaled_positions(selected.get_scaled_positions(wrap=False) + translation)
        selected.wrap(eps=0)
        atoms.positions[mask] = selected.positions
        return {"mask": mask, "positions": atoms.positions}
    atoms.select_atoms(target_species=["O"], target_indices=[0])
    atoms.move_selected_atoms(translation, wrap=True)
    return {"mask": atoms.selected_atoms, "positions": atoms.cart_coords}


def constraints(provider, directory):
    atoms = structure(provider, CELLS["orthorhombic"])
    if provider == "ase":
        from ase.constraints import FixAtoms, FixCartesian

        oxygen = np.flatnonzero(np.isin(atoms.get_chemical_symbols(), ["O"]))
        carbon = np.flatnonzero(np.isin(atoms.get_chemical_symbols(), ["C"]))
        atoms.set_constraint([FixCartesian(oxygen, mask=[True, False, False]),
                              FixAtoms(carbon)])
        origin = atoms.positions.copy()
        atoms.set_positions(origin + 1.0)
        return np.isclose(atoms.positions, origin)
    atoms.select_atoms(target_species=["O"])
    atoms.fix_selected_atoms(["x", "z"])
    atoms.free_selected_atoms(["z"])
    atoms.select_atoms(target_species=["C"])
    atoms.fix_selected_atoms()
    return atoms.fixed_atoms


def fixed_mask(provider, atoms):
    if provider == "ase":
        from ase.constraints import FixAtoms

        result = np.zeros((len(atoms), 3), dtype=bool)
        for constraint in atoms.constraints:
            result[constraint.get_indices()] |= (
                True if isinstance(constraint, FixAtoms) else constraint.mask
            )
        return result
    if atoms.fixed_atoms is None:
        return np.zeros((len(atoms), 3), dtype=bool)
    result = np.asarray(atoms.fixed_atoms, dtype=bool)
    return np.repeat(result[:, None], 3, axis=1) if result.ndim == 1 else result


CASES = [
    (f"geometry.{system}", "Structure.lattice_parameters/volume/cart_coords/get_distance/get_angle/get_dihedral",
     "ase.Atoms + ase.cell.Cell.cellpar", "independent-ase",
     "lattice, Cartesian/fractional coordinates, distance, angle and torsion",
     "Å, Å³, degrees, fractional", 1e-9, 1e-10, partial(geometry, system=system))
    for system in CELLS
] + [
    (f"reciprocal.{system}", "Structure.reciprocal", "ase.cell.Cell.reciprocal",
     "independent-ase", "2π-scaled basis, volume and coordinate roundtrip",
     "Å⁻¹, Å⁻³, fractional", 1e-9, 1e-10, partial(reciprocal, system=system))
    for system in CELLS
] + [
    (f"geometry.boundaries.{name}", "Structure.get_distance/get_angle/get_dihedral/wrap_positions",
     "ase.Atoms.get_distance/get_angle/get_dihedral/wrap", "independent-ase",
     "explicit PBC, MIC distance, MIC angles and wrapped positions",
     "Å, degrees", 1e-9, 1e-10, partial(periodic_geometry, pbc=flags, singular=singular))
    for name, flags, singular in (
        ("bulk-skew", PERIODIC, False), ("sheet-xz", (True, False, True), False),
        ("wire-y", (False, True, False), False), ("molecule", (False, False, False), False),
        ("molecule-no-cell", (False, False, False), True),
        ("sheet-no-vacuum-row", (True, True, False), True),
        ("wire-no-vacuum-rows", (True, False, False), True),
    )
] + [
    (f"neighbors.{name}", "Structure.get_neighbors", "ase.neighborlist.neighbor_list",
     "independent-ase", "site indices, periodic image shifts and distances from site 0",
     "Å, lattice shifts", 1e-9, 1e-10,
     partial(neighbors, pbc=flags, shifted=shifted, singular=singular))
    for name, flags, shifted, singular in (
        ("bulk", PERIODIC, False, False), ("bulk-unwrapped", PERIODIC, True, False),
        ("sheet-xz", (True, False, True), False, False),
        ("wire-y", (False, True, False), False, False),
        ("molecule", (False, False, False), False, False),
        ("sheet-no-vacuum-row", (True, True, False), False, True),
    )
] + [
    ("geometry.supercell.sheared", "Structure.apply_transformation", "ase.build.make_supercell",
     "independent-ase", "cell and species-resolved canonical fractional sites",
     "Å, fractional", 1e-9, 1e-10, supercell),
    ("geometry.strain", "Structure.apply_strain", "ase.Atoms.set_cell(scale_atoms=True)",
     "independent-ase", "strained cell and positions", "Å", 1e-9, 1e-10, cell_scaling),
    ("geometry.selection", "Structure.select_atoms/move_selected_atoms", "ase.Atoms indexed slice/wrap",
     "independent-ase", "species/ID union and selected-only fractional move/wrap",
     "Å, boolean mask", 1e-9, 1e-10, selection),
    ("geometry.constraints", "Structure.select_atoms/fix_selected_atoms/free_selected_atoms",
     "ase.constraints.FixAtoms/FixCartesian", "independent-ase",
     "whole-atom, component-specific and released DOF", "boolean mask", 0, 0, constraints),
]


# Registry names differ from ASE; precision includes the text format's resolution.
# These pairs have an ASE fixture writer and a CANVAS reader.
IO_FORMATS = (
    ("vasp", "vasp", "POSCAR", 1e-8),
    ("xyz", "extxyz", "sample.extxyz", 1e-8),
    ("cif", "cif", "sample.cif", 1e-5),
    ("pdb", "proteindatabank", "sample.pdb", 8e-4),
    ("qe", "espresso-in", "sample.pwi", 1e-8),
    ("gaussian", "gaussian-in", "sample.gjf", 1e-8),
    ("xsf", "xsf", "sample.xsf", 1e-8),
    ("lammps", "lammps-data", "sample.data", 1e-8),
    ("xdatcar", "vasp-xdatcar", "XDATCAR", 1e-7),
    ("castep", "castep-cell", "sample.cell", 1e-7),
    ("fhi-aims", "aims", "geometry.in", 1e-8),
    ("dftbplus", "gen", "sample.gen", 1e-7),
    ("xsd", "xsd", "sample.xsd", 1e-7),
    ("car", "dmol-car", "sample.car", 1e-5),
    ("arc", "dmol-arc", "sample.arc", 1e-5),
    ("traj", "traj", "sample.traj", 1e-9),
    ("mol", "mol", "sample.mol", 1e-4),
    ("sdf", "sdf", "sample.sdf", 1e-4),
    ("gro", "gromacs", "sample.gro", 1e-2),
    ("res", "res", "sample.res", 1e-6),
    ("cfg", "cfg", "sample.cfg", 1e-8),
    ("abinit", "abinit-in", "sample.abi", 3e-8),
    ("ase-json", "json", "sample.json", 1e-9),
    ("crystal-fort34", "crystal", "fort.34", 1e-8),
    ("dmol-incoor", "dmol-incoor", "sample.incoor", 1e-6),
    ("nwchem", "nwchem-in", "sample.nwi", 1e-8),
    ("wien2k", "struct", "sample.struct", 1e-5),
    ("elk", "elk", "elk.in", 1e-8),
)
MOLECULAR_FORMATS = {"gaussian", "mol", "sdf"}
SHARED_READERS = {
    "arc", "ase-json", "car", "castep", "cfg", "dftbplus", "dmol-incoor",
    "fhi-aims", "gro", "lammps", "res", "traj", "wien2k", "xdatcar", "xsd", "xsf",
}
# ASE has a reader for these formats and CANVAS exposes a compatible writer.
INTEROP_WRITERS = {
    "vasp", "xyz", "cif", "pdb", "qe", "gaussian", "xsf", "lammps", "xdatcar",
    "castep", "fhi-aims", "dftbplus", "xsd", "car", "arc", "traj", "mol", "sdf",
    "gro", "res", "cfg", "abinit", "nwchem", "wien2k", "elk",
}


def ase_io_options(format_name):
    read_options = {}
    write_options = {}
    if format_name == "lammps":
        write_options = {"masses": True, "specorder": ["Si", "O", "C"]}
        read_options = {"Z_of_type": {1: 14, 2: 8, 3: 6}, "atom_style": "atomic"}
    elif format_name == "qe":
        write_options = {"pseudopotentials": {s: f"{s}.UPF" for s in set(SYMBOLS)}}
    elif format_name == "abinit":
        write_options = {"pseudos": [f"{s}.psp8" for s in dict.fromkeys(SYMBOLS)]}
    return read_options, write_options


def canvas_io_options(format_name):
    read_options = {}
    write_options = {}
    if format_name == "lammps":
        read_options = {"specorder": ["Si", "O", "C"], "atom_style": "atomic"}
        write_options = {"specorder": ["Si", "O", "C"], "atom_style": "atomic"}
    elif format_name == "qe":
        write_options = {"pseudopotentials": {s: f"{s}.UPF" for s in set(SYMBOLS)}}
    return read_options, write_options


def io_geometry(provider, atoms, molecule):
    if provider == "ase":
        symbols = atoms.get_chemical_symbols()
        positions = atoms.positions
        cell = atoms.cell.array
    else:
        symbols = atoms.elements
        positions = atoms.cart_coords
        cell = atoms.lattice
    # Preserve atom order so a change in row/metadata alignment is visible.
    result = {"symbols": symbols, "positions": positions, "pbc": list(atoms.pbc)}
    if not molecule:
        result["cell"] = cell
    return result


def io_format(provider, directory, format_name, ase_format, name, writer=False):
    from ase.io import read, write

    path = directory / name
    molecule = format_name in MOLECULAR_FORMATS
    cell = CELLS["orthorhombic"] if format_name in {"car", "arc", "wien2k"} else CELLS["triclinic"]
    pbc = (False, False, False) if molecule else PERIODIC
    ase_read, ase_write = ase_io_options(format_name)
    canvas_read, canvas_write = canvas_io_options(format_name)
    if writer and provider == "canvas":
        topology = {"io_metadata": {"bonds": [[0, 1, 1], [0, 2, 1], [0, 3, 1]]}} if format_name in {"mol", "sdf"} else {}
        original = structure("canvas", cell, pbc, **topology)
        original.to_file(path, format=format_name, **canvas_write)
        result = io_geometry("ase", read(path, format=ase_format, **ase_read), molecule)
        return relative_origin(result) if format_name == "gaussian" else result

    original = structure("ase", cell, pbc)
    write(path, original, format="elk-in" if ase_format == "elk" else ase_format, **ase_write)
    if provider == "ase":
        value = read(path, format=ase_format, **ase_read)
    else:
        from canvas.core.structure import Structure

        value = Structure.from_file(path, format=format_name, **canvas_read)
    result = io_geometry(provider, value, molecule)
    return relative_origin(result) if format_name == "gaussian" else result


def relative_origin(result):
    """Use a common molecular origin when an importer deliberately adds vacuum."""
    result["positions"] = result["positions"] - result["positions"][0]
    return result


def xyz_metadata(provider, directory):
    path = directory / "properties.extxyz"
    path.write_text(
        '2\n'
        'Lattice="5 0 0 1 6 0 0 0 7" '
        'Properties=species:S:1:pos:R:3:site_id:I:1:charges:R:1:forces:R:3 '
        'pbc="T F T" energy=-3.25 temperature=420 label="neutral frame"\n'
        'Si 0.5 0.1 0.8 12 0.375 0.2 0.3 0.4\n'
        'O 1.2 2.1 2.2 27 -0.375 -0.2 -0.3 -0.4\n'
        '2\n'
        'Lattice="5 0 0 1 6 0 0 0 7" '
        'Properties=species:S:1:pos:R:3:site_id:I:1:charges:R:1:forces:R:3 '
        'pbc="T F T" energy=-3.0 temperature=430 label="second frame"\n'
        'Si 0.6 0.1 0.8 12 0.4 0.1 0.3 0.4\n'
        'O 1.3 2.1 2.2 27 -0.4 -0.1 -0.3 -0.4\n',
        encoding="utf-8",
    )
    if provider == "ase":
        from ase.io import read

        frames = read(path, index=":", format="extxyz")
        last = read(path, index=-1, format="extxyz")
    else:
        from canvas.core.structure import Structure

        frames = Structure.from_file(path, index=None)
        last = Structure.from_file(path, index=-1)

    def observe(atoms):
        values = io_geometry(provider, atoms, False)
        if provider == "ase":
            values.update(site_id=atoms.arrays["site_id"], charges=atoms.get_charges(),
                          energy=atoms.get_potential_energy(), forces=atoms.get_forces(),
                          temperature=atoms.info["temperature"], label=atoms.info["label"])
        else:
            header = atoms.io_metadata["extxyz_header"]
            values.update(site_id=atoms.get_site_property("site_id"),
                          charges=atoms.get_site_property("charges"),
                          energy=atoms.io_metadata["energy"],
                          forces=atoms.get_site_property("forces"),
                          temperature=float(header["temperature"]),
                          label=header["label"])
        return values

    return {"series": [observe(frame) for frame in frames], "last": observe(last)}


def vasp_selective(provider, directory, native):
    path = directory / "POSCAR"
    path.write_text(
        'anisotropic scaling and direct constraints\n'
        '2.0 3.0 4.0\n'
        '3 0 0\n0.5 2 0\n0.2 0.4 2\n'
        'Si O\n1 2\nSelective dynamics\nDirect\n'
        '0.11 0.2 0.3 T F T\n0.4 0.5 0.6 F F F\n0.7 0.8 0.9 T T T\n',
        encoding="utf-8",
    )
    if provider == "ase":
        from ase.io import read

        atoms = read(path, format="vasp")
    else:
        from canvas.core.structure import Structure

        atoms = Structure.from_poscar(path) if native else Structure.from_file(path)
    return {**io_geometry(provider, atoms, False), "fixed": fixed_mask(provider, atoms)}


CASES.extend(
    (f"io.read.{canvas_format}", "Structure.from_file",
     "ase.io.write (elk-in) and read (elk)" if ase_format == "elk"
     else f"ase.io.read/write ({ase_format})",
     "shared-ase-adapter" if canvas_format in SHARED_READERS else "independent-ase",
     "ASE-authored fixture element order, positions, cell and PBC", "Å, boolean PBC",
     tolerance, 1e-9, partial(io_format, format_name=canvas_format, ase_format=ase_format, name=name))
    for canvas_format, ase_format, name, tolerance in IO_FORMATS
)
CASES.extend(
    (f"io.write.{canvas_format}", "Structure.to_file",
     "ase.io.read (elk) and write (elk-in)" if ase_format == "elk"
     else f"ase.io.read/write ({ase_format})",
     "ase-interoperability", "ASE readback of element order, positions, cell and PBC",
     "Å, boolean PBC", tolerance, 1e-9,
     partial(io_format, format_name=canvas_format, ase_format=ase_format, name=name, writer=True))
    for canvas_format, ase_format, name, tolerance in IO_FORMATS if canvas_format in INTEROP_WRITERS
)
CASES.extend([
    ("io.xyz.metadata-frames", "Structure.from_file(index=None/-1)", "ase.io.read (extxyz)",
     "independent-ase", "all and last frame, mixed PBC, typed properties and global labels",
     "Å, eV, eV/Å, e, K", 1e-9, 1e-10, xyz_metadata),
    ("io.vasp.selective", "Structure.from_file", "ase.io.read (vasp)", "independent-ase",
     "anisotropic scale, direct coordinates and fixed-component masks",
     "Å, boolean mask", 1e-9, 1e-10, partial(vasp_selective, native=False)),
    ("io.vasp.native-selective", "Structure.from_poscar", "ase.io.read (vasp)", "independent-ase",
     "anisotropic scale, direct coordinates and fixed-component masks",
     "Å, boolean mask", 1e-9, 1e-10, partial(vasp_selective, native=True)),
])


def torsion_edit(provider, directory):
    atoms = structure(provider, CELLS["orthorhombic"], pbc=(False, False, False))
    atoms.set_dihedral(0, 1, 2, 3, 75.0)
    return atoms.get_dihedral(0, 1, 2, 3, mic=False) % 360.0


def zone(provider, directory, system):
    atoms = structure(provider, CELLS[system])
    if provider == "ase":
        from ase.dft.bz import bz_vertices

        polygons = [points for points, _ in bz_vertices(2 * np.pi * atoms.cell.reciprocal())]
    else:
        vertices, faces = atoms.reciprocal.get_brillouin_zone_vertices_and_faces()
        polygons = [vertices[face] for face in faces]
    return sorted(sorted(tuple(row) for row in np.round(polygon, 9)) for polygon in polygons)


def symmetry(provider, directory, system, spacegroup):
    if provider == "ase":
        from ase.spacegroup import Spacegroup

        return Spacegroup(spacegroup).no
    atoms = structure(provider, CELLS[system], coordinates=[[0, 0, 0]], symbols=["Si"])
    return atoms.get_spacegroup_info()["international_number"]


CASES.append(
    ("geometry.torsion-edit", "Structure.set_dihedral/get_dihedral", "ase.Atoms.set_dihedral/get_dihedral",
     "independent-ase", "angle read back after a positive rotation to 75 degrees",
     "degrees", 1e-9, 1e-10, torsion_edit)
)
CASES.extend(
    (f"reciprocal.zone.{system}", "Structure.reciprocal.get_brillouin_zone_vertices_and_faces",
     "ase.dft.bz.bz_vertices", "independent-ase", "unordered first-zone faces and Cartesian vertices",
     "Å⁻¹", 1e-8, 1e-10, partial(zone, system=system))
    for system in CELLS
)
CASES.extend(
    (f"symmetry.{system}", "Structure.get_spacegroup_info", "ase.spacegroup.Spacegroup database",
     "ase-database-reference", "space-group number of one atom at the origin of a known Bravais lattice",
     "integer", 0, 0, partial(symmetry, system=system, spacegroup=number))
    for system, number in zip(CELLS, (221, 123, 47, 191, 166, 10, 2))
)


def package_fixture(relative_path, field=None):
    """Access ASE's installed test data without importing or executing its test modules."""
    import ast
    from pathlib import Path

    import ase

    source = Path(ase.__file__).parent / "test" / relative_path
    if field is None:
        return source.read_bytes()
    tree = ast.parse(source.read_text(encoding="utf-8"))
    if "." in field:
        function, field = field.split(".", 1)
        tree = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == function)
    for statement in ast.walk(tree):
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == field for target in statement.targets
        ):
            return ast.literal_eval(statement.value).encode()
    raise ValueError(f"No literal {field!r} in ASE fixture {relative_path!r}.")


def read_fixture(provider, directory, format_name, ase_format, name, source, field=None):
    path = directory / name
    path.write_bytes(package_fixture(source, field))
    if provider == "ase":
        from ase.io import read

        atoms = read(path, index=-1, format=ase_format)
    else:
        from canvas.core.structure import Structure

        atoms = Structure.from_file(path, index=-1, format=format_name)
    molecule = not any(atoms.pbc)
    result = io_geometry(provider, atoms, molecule)
    return relative_origin(result) if ase_format == "gaussian-out" else result


CASES.extend(
    (f"io.fixture.{name}", "Structure.from_file(index=-1)", f"ase.io.read ({ase_format})",
     kind, f"last-frame geometry from installed ASE fixture {source}",
     "Å, boolean PBC", 3e-8, 1e-9,
     partial(read_fixture, format_name=fmt, ase_format=ase_format, name=filename, source=source, field=field))
    for name, fmt, ase_format, filename, source, field, kind in (
        ("vasp-out", "vasp-out", "vasp-out", "OUTCAR", "testdata/vasp/OUTCAR_example_1",
         None, "shared-ase-adapter"),
        ("vasp-xml", "vasp-xml", "vasp-xml", "vasprun.xml", "testdata/vasp/vasprun_pstress.xml",
         None, "shared-ase-adapter"),
        ("qe-out", "qe-out", "espresso-out", "pw.pwo", "fio/test_espresso.py",
         "pw_output_text", "shared-ase-adapter"),
        ("castep-out", "castep-out", "castep-castep", "md.castep", "testdata/castep/md.castep",
         None, "shared-ase-adapter"),
        ("gaussian-out", "gaussian", "gaussian-out", "sample.log", "fio/test_gaussian_out.py",
         "BUF_H2O", "independent-ase"),
        ("siesta-xv", "siesta-xv", "siesta-xv", "sample.XV", "fio/test_siesta.py",
         "xv_file", "independent-ase"),
    )
)


def dump_frames(provider, directory, writer, select=False):
    path = directory / "unwrapped.lammpstrj"
    text = """ITEM: TIMESTEP
15
ITEM: NUMBER OF ATOMS
2
ITEM: BOX BOUNDS xy xz yz pp ff pp
0 5.6 0.4
0 5.4 0.2
0 6 0.4
ITEM: ATOMS id type xu yu zu
1 1 0.8 0.1 5.2
2 2 2.4 4.9 6.5
ITEM: TIMESTEP
35
ITEM: NUMBER OF ATOMS
2
ITEM: BOX BOUNDS xy xz yz pp ff pp
0 5.6 0.4
0 5.4 0.2
0 6 0.4
ITEM: ATOMS id type xu yu zu
1 1 0.9 0.1 5.4
2 2 2.5 5.0 6.7
"""
    path.write_text(text, encoding="utf-8")
    if provider == "ase" or writer:
        from ase.io import read

    species = ["Si", "O"]
    if provider == "canvas":
        from canvas.core.structure import Structure

        def read_frame(index):
            return Structure.from_file(path, format="lammps-dump", index=index, specorder=species)

        if writer:
            frames = read_frame(None)
            export = directory / "export.lammpstrj"
            frames[0].to_file(export, format="lammps-dump", frames=frames, specorder=species)
            path = export
    if provider == "ase" or writer:
        provider = "ase"

        def read_frame(index):
            return read(path, index=":" if index is None else index,
                        format="lammps-dump-text", specorder=species)

    if select:
        return selectable_series(read_frame, provider, False)
    return [io_geometry(provider, frame, False) for frame in read_frame(None)]


CASES.extend([
    ("io.read.lammps-dump", "Structure.from_file(index=None)", "ase.io.read (lammps-dump-text)",
     "shared-ase-adapter", "tilted, mixed-PBC, unwrapped two-frame geometry",
     "Å, boolean PBC", 1e-8, 1e-9, partial(dump_frames, writer=False)),
    ("io.write.lammps-dump", "Structure.to_file(frames=...)", "ase.io.read (lammps-dump-text)",
     "ase-interoperability", "tilted, mixed-PBC, unwrapped two-frame geometry",
     "Å, boolean PBC", 1e-8, 1e-9, partial(dump_frames, writer=True)),
])


def native_poscar_blank_comment(provider, directory):
    from ase.io import read

    path = directory / "POSCAR"
    if provider == "ase":
        from ase.io import write

        atoms = structure("ase", CELLS["triclinic"])
        write(path, atoms, format="vasp")
        path.write_text("\n" + path.read_text().split("\n", 1)[1], encoding="utf-8")
        return io_geometry("ase", read(path, format="vasp"), False)

    from canvas.core.structure import Structure

    atoms = structure("canvas", CELLS["triclinic"])
    atoms.to_poscar(path, direct=False)
    if path.read_text().splitlines()[0]:
        raise ValueError("Expected an empty comment in the native POSCAR fixture.")
    return io_geometry("canvas", Structure.from_poscar(path), False)


CASES.append(
    ("io.vasp.native-blank-comment", "Structure.to_poscar/from_poscar",
     "ase.io.write/read (vasp)", "independent-ase",
     "Cartesian positions with an empty title line", "Å, boolean PBC", 1e-9, 1e-10,
     native_poscar_blank_comment)
)


def plain_xyz(provider, directory, native, explicit_cell):
    path = directory / "water.xyz"
    if explicit_cell:
        header = 'Lattice="7 0 0 0 6 0 0 0 5"'
    else:
        header = "molecular water"
    path.write_text(
        f"3\n{header}\nO 0.05 0.05 0.05\nH 0.95 0.05 0.05\nH -0.27 0.91 0.05\n",
        encoding="utf-8",
    )

    if provider == "ase":
        from ase.io import read

        atoms = read(path, format="extxyz")
    else:
        from canvas.core.structure import Structure

        atoms = (Structure.from_extxyz(path) if native
                 else Structure.from_file(path, comment="ignored file title for PBC"))
    result = io_geometry(provider, atoms, molecule=not explicit_cell)
    return relative_origin(result) if not explicit_cell else result


CASES.extend(
    (f"io.xyz.{name}", "Structure.from_extxyz/from_file", "ase.io.read (extxyz)",
     "independent-ase", "relative molecular positions and PBC defaults from the file header",
     "Å, boolean PBC", 1e-9, 1e-10,
     partial(plain_xyz, native=native, explicit_cell=explicit_cell))
    for name, native, explicit_cell in (
        ("plain-molecule", False, False), ("native-plain-molecule", True, False),
        ("lattice-default-pbc", False, True),
    )
)


def editor_lengths_angles(provider, directory):
    directions = (False, False, False)
    atoms = structure(provider, CELLS["orthorhombic"], pbc=directions)
    if provider == "ase":
        atoms.set_distance(0, 1, 1.7, fix=0.0)
        atoms.set_angle(0, 1, 2, 101.0)
        positions = atoms.positions
    else:
        atoms.set_distance(0, 1, 1.7)
        atoms.set_angle(0, 1, 2, 101.0)
        positions = atoms.cart_coords
    return {
        "positions": positions,
        "distance": atoms.get_distance(0, 1, mic=False),
        "angle": atoms.get_angle(0, 1, 2, mic=False),
    }


def coordinate_ownership(provider, directory):
    atoms = structure(provider, CELLS["triclinic"])
    if provider == "ase":
        coordinates = atoms.get_scaled_positions(wrap=False)
        modified = atoms.copy()
        new_positions = atoms.get_positions()
        new_positions[0] += [0.23, 0.47, -0.16]
        modified.set_positions(new_positions)
        coordinates[0] = [2, 2, 2]
        return {"source": atoms.positions, "cartesian": modified.positions,
                "fractional": modified.get_scaled_positions(wrap=False)}
    coordinates = atoms.frac_coords
    modified = atoms.copy()
    modified.to_cartesian()
    new_positions = modified.atomic_coords
    new_positions[0] += [0.23, 0.47, -0.16]
    modified.atomic_coords = new_positions
    cartesian = modified.cart_coords
    modified.to_direct()
    coordinates[0] = [2, 2, 2]
    return {"source": atoms.cart_coords, "cartesian": cartesian,
            "fractional": modified.frac_coords}


def repeat_cell(provider, directory):
    atoms = structure(provider, CELLS["orthorhombic"])
    factors = (2, 2, 1)
    if provider == "ase":
        atoms = atoms.repeat(factors)
    else:
        atoms = atoms.make_supercell(factors)
    result = io_geometry(provider, atoms, False)
    result["sites"] = sorted(
        (symbol, *np.round(point, 10))
        for symbol, point in zip(result.pop("symbols"), result.pop("positions"))
    )
    return result


CASES.extend([
    ("geometry.length-angle-edits", "Structure.set_distance/set_angle/get_distance/get_angle",
     "ase.Atoms.set_distance/set_angle/get_distance/get_angle", "independent-ase",
     "edited Cartesian coordinates and read-back bond length/angle",
     "Å, degrees", 1e-9, 1e-10, editor_lengths_angles),
    ("geometry.coordinate-ownership", "Structure.to_cartesian/to_direct/copy",
     "ase.Atoms.get_scaled_positions/get_positions/copy", "independent-ase",
     "Cartesian and fractional coordinates after editing an independent copy",
     "Å, fractional", 1e-9, 1e-10, coordinate_ownership),
    ("geometry.supercell.orthogonal", "Structure.make_supercell", "ase.Atoms.repeat",
     "independent-ase", "orthogonal repeat cell and species-resolved Cartesian sites",
     "Å, boolean PBC", 1e-9, 1e-10, repeat_cell),
])


MULTIFRAME_IO = (
    # CANVAS tag, ASE tag, filename, precision, CANVAS series write, shared reader.
    ("xyz", "extxyz", "series.extxyz", 1e-8, True, False),
    ("xsf", "xsf", "series.axsf", 1e-8, False, True),
    ("pdb", "proteindatabank", "series.pdb", 8e-4, False, False),
    ("ase-json", "json", "series.json", 1e-9, False, True),
    ("xdatcar", "vasp-xdatcar", "XDATCAR", 1e-7, True, True),
    ("arc", "dmol-arc", "series.arc", 1e-5, True, True),
    ("traj", "traj", "series.traj", 1e-9, True, True),
    ("sdf", "sdf", "series.sdf", 1e-4, True, False),
    ("xtd", "xtd", "series.xtd", 1e-6, False, True),
    ("cif", "cif", "series.cif", 1e-5, False, False),
    ("castep-geom", "castep-geom", "series.geom", 1e-8, False, True),
    ("castep-md", "castep-md", "series.md", 1e-8, False, True),
)


def ase_series_reader(path, ase_format):
    from ase.io import read

    if ase_format == "proteindatabank":
        images = read(path, format=ase_format, index=":")
        # ASE clears CRYST1 at each ENDMDL. Retain the single global cell.
        for frame in images[1:]:
            frame.cell = images[0].cell.copy()
            frame.pbc = images[0].pbc.copy()
        return lambda index: images if index is None else images[index]
    if ase_format != "sdf":
        return lambda index: read(path, format=ase_format, index=":" if index is None else index)

    # ASE's SDF reader consumes one record. Keep record framing in the fixture
    # harness and let ASE parse each molecular geometry.
    from io import StringIO

    records = path.read_text(encoding="utf-8").split("\n$$$$\n")
    images = [read(StringIO(record), format="sdf") for record in records if record.strip()]
    return lambda index: images if index is None else images[index]


def selectable_series(read_frame, provider, molecule):
    frames = read_frame(None)
    if len(frames) < 2:
        raise ValueError(f"The fixture only produced {len(frames)} geometry records.")
    return {
        "frames": [io_geometry(provider, frame, molecule) for frame in frames],
        "first": io_geometry(provider, read_frame(0), molecule),
        "second": io_geometry(provider, read_frame(1), molecule),
        "last": io_geometry(provider, read_frame(-1), molecule),
    }


def generated_series(provider, directory, format_name, ase_format, name, write_test=False):
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write

    path = directory / name
    molecule = format_name == "sdf"
    flags = (False, False, False) if molecule else PERIODIC
    frames = []
    for step in range(3):
        fractions = np.asarray(FRACTIONS).copy()
        fractions[0] += step * np.array([0.014, 0.041, -0.017])
        metadata = {}
        if molecule and write_test and provider == "canvas":
            metadata["io_metadata"] = {"bonds": [[0, 1, 1], [0, 2, 1], [0, 3, 1]]}
        frame_provider = "canvas" if write_test and provider == "canvas" else "ase"
        atoms = structure(frame_provider, CELLS["orthorhombic"], flags, fractions, **metadata)
        if format_name in {"castep-geom", "castep-md"}:
            energy = -3.1 + 0.1 * step
            atoms.calc = SinglePointCalculator(
                atoms, energy=energy, free_energy=energy, forces=np.zeros((len(atoms), 3))
            )
        frames.append(atoms)

    if write_test and provider == "canvas":
        frames[0].to_file(path, format=format_name, frames=frames)
    elif molecule:
        from io import StringIO

        records = []
        for frame in frames:
            single = StringIO()
            write(single, frame, format="sdf")
            records.append(single.getvalue().split("$$$$", 1)[0].rstrip("\n"))
        path.write_text("\n$$$$\n".join(records) + "\n$$$$\n", encoding="utf-8")
    else:
        write(path, frames, format=ase_format)
        if format_name == "pdb":
            # PDB has one global CRYST1. ASE writes it once per model.
            lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
            path.write_text(lines[0] + "".join(
                line for line in lines[1:] if not line.startswith("CRYST1")
            ), encoding="utf-8")

    if provider == "ase" or write_test:
        return selectable_series(ase_series_reader(path, ase_format), "ase", molecule)

    from canvas.core.structure import Structure

    return selectable_series(
        lambda index: Structure.from_file(path, format=format_name, index=index),
        "canvas", molecule,
    )


CASES.extend(
    (f"io.read.{fmt}.multiple", "Structure.from_file(index=None/0/1/-1)",
     f"ASE writer and reader ({ase_format})",
     "shared-ase-adapter" if shared else "independent-ase",
     "ASE-authored three-frame series, ordered atom geometry and explicit frame selection",
     "Å, boolean PBC", atol, 1e-9,
     partial(generated_series, format_name=fmt, ase_format=ase_format, name=name))
    for fmt, ase_format, name, atol, _, shared in MULTIFRAME_IO
)
CASES.extend(
    (f"io.write.{fmt}.multiple", "Structure.to_file(frames=...)",
     f"ASE reader ({ase_format})", "ase-interoperability",
     "ASE readback of a three-frame series exported through public Structure.to_file",
     "Å, boolean PBC", atol, 1e-9,
     partial(generated_series, format_name=fmt, ase_format=ase_format, name=name, write_test=True))
    for fmt, ase_format, name, atol, writer, _ in MULTIFRAME_IO if writer
)


def output_series_source(fmt):
    if fmt == "qe-out":
        return package_fixture("fio/test_espresso.py", "pw_output_text")
    if fmt == "castep-out":
        return package_fixture("testdata/castep/md.castep")
    if fmt == "orca-out":
        first = package_fixture("fio/test_orca.py", "test_read_orca_output_file.sample_outputfile")
        initial = first.replace(b"ORCA TERMINATED NORMALLY", b"ORCA GEOMETRY RELAXATION STEP")
        final = first.replace(b"1.8897261", b"1.7897261")
        return initial + final
    if fmt == "nwchem-out":
        def calculation(x):
            return f"""
                                 NWChem DFT Module

                             Geometry "geometry" -> ""
                             -------------------------

 Output coordinates in angstroms (scale by  1.889725989 to convert to a.u.)

  No.       Tag          Charge          X              Y              Z
 ---- ---------------- ---------- -------------- -------------- --------------
    1 O                    8.0000     0.00000000     0.00000000     0.00000000
    2 H                    1.0000     {x:.8f}     0.00000000     0.00000000
    3 H                    1.0000     0.00000000     0.85000000     0.00000000

         Total DFT energy =     -76.2345
"""
        return (calculation(0.9) + calculation(0.91) + calculation(0.93)).encode()
    if fmt == "vasp-xml":
        from copy import deepcopy
        import xml.etree.ElementTree as ET

        source = ET.fromstring(package_fixture("testdata/vasp/vasprun_pstress.xml"))
        for offset in (0.015, 0.031):
            frame = deepcopy(source.find("calculation"))
            position = frame.find('structure/varray[@name="positions"]/v')
            coordinates = [float(component) for component in position.text.split()]
            coordinates[0] += offset
            position.text = " ".join(map(str, coordinates))
            source.append(frame)
        return ET.tostring(source, encoding="utf-8")

    # Make a selectable OUTCAR fixture by retaining an installed header and
    # repeating its complete ionic step with independently perturbed positions.
    source = package_fixture("testdata/vasp/OUTCAR_example_1").decode().splitlines(keepends=True)
    start = next(i for i, line in enumerate(source) if "Iteration" in line) + 1
    stop = next(i for i, line in enumerate(source) if "FREE ENERGIE OF THE ION-ELECTRON SYSTEM" in line) + 5
    step = source[start:stop]
    atom = next(i for i, line in enumerate(step) if "TOTAL-FORCE" in line) + 2
    frames = [step]
    for offset in (0.014, 0.033):
        changed = step.copy()
        fields = step[atom].split()
        fields[0] = f"{float(fields[0]) + offset:.5f}"
        changed[atom] = " ".join(fields) + "\n"
        frames.append(changed)
    return "".join(source[:start] + sum(frames, [])).encode()


def output_series(provider, directory, format_name, ase_format, name):
    path = directory / name
    path.write_bytes(output_series_source(format_name))
    molecule = format_name in {"orca-out", "nwchem-out"}
    if provider == "ase":
        return selectable_series(ase_series_reader(path, ase_format), provider, molecule)

    from canvas.core.structure import Structure

    return selectable_series(
        lambda index: Structure.from_file(path, format=format_name, index=index),
        provider, molecule,
    )


CASES.extend(
    (f"io.read.{fmt}.multiple", "Structure.from_file(index=None/0/1/-1)",
     f"ase.io.read ({ase_format})", kind, description,
     "Å, boolean PBC", 1e-8, 1e-9,
     partial(output_series, format_name=fmt, ase_format=ase_format, name=name))
    for fmt, ase_format, name, kind, description in (
        ("vasp-out", "vasp-out", "OUTCAR", "shared-ase-adapter",
         "three complete ionic steps adapted from ASE's OUTCAR fixture"),
        ("vasp-xml", "vasp-xml", "vasprun.xml", "shared-ase-adapter",
         "three complete calculation nodes adapted from ASE's vasprun fixture"),
        ("qe-out", "espresso-out", "trajectory.pwo", "shared-ase-adapter",
         "all relaxation steps in ASE's Quantum ESPRESSO output fixture"),
        ("castep-out", "castep-castep", "md.castep", "shared-ase-adapter",
         "all frames in ASE's installed CASTEP MD output fixture"),
        ("orca-out", "orca-output", "molecule.out", "independent-ase",
         "two stages adapted from ASE's ORCA fixture with atom counts after coordinates"),
        ("nwchem-out", "nwchem-out", "molecules.nwo", "shared-ase-adapter",
         "three independent geometry and energy blocks using the NWChem output syntax"),
    )
)


CASES.extend([
    ("io.read.lammps-dump.multiple", "Structure.from_file(index=None/0/1/-1)",
     "ase.io.read (lammps-dump-text)", "shared-ase-adapter",
     "ordered tilted unwrapped frames and selection from a neutral dump fixture",
     "Å, boolean PBC", 1e-8, 1e-9, partial(dump_frames, writer=False, select=True)),
    ("io.write.lammps-dump.multiple", "Structure.to_file(frames=...)",
     "ase.io.read (lammps-dump-text)", "ase-interoperability",
     "ASE readback of tilted unwrapped frames, using an independent prepared dump",
     "Å, boolean PBC", 1e-8, 1e-9, partial(dump_frames, writer=True, select=True)),
])


def magnetic_cif_series(provider, directory):
    path = directory / "moments.mcif"
    path.write_text("".join(
        f"""data_phase_{step}
_cell_length_a 4.0
_cell_length_b 5.0
_cell_length_c 7.0
_cell_angle_alpha 90.0
_cell_angle_beta 90.0
_cell_angle_gamma 90.0
_space_group_IT_number 1
loop_
_space_group_symop_magn_operation.xyz
'x,y,z,+1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Fe1 Fe {0.12 + 0.005 * step:.4f} 0.23 0.34
O1 O 0.42 0.53 0.64
loop_
_atom_site_moment.label
_atom_site_moment.crystalaxis_x
_atom_site_moment.crystalaxis_y
_atom_site_moment.crystalaxis_z
O1 0.0 0.0 {-0.4 - 0.1 * step:.4f}
Fe1 0.14 0.24 {2.1 + 0.1 * step:.4f}

"""
        for step in range(3)
    ), encoding="utf-8")
    if provider == "ase":
        from ase.io import read

        def read_frame(index):
            return read(path, format="cif", index=":" if index is None else index,
                        store_tags=True)

        def moments(frame):
            fields = frame.info
            labels = fields["_atom_site_moment.label"]
            vectors = np.column_stack([
                fields[f"_atom_site_moment.crystalaxis_{axis}"] for axis in "xyz"
            ])
            return [vectors[labels.index(label)] for label in fields["_atom_site_label"]]
    else:
        from canvas.core.structure import Structure

        def read_frame(index):
            return Structure.from_file(path, format="mcif", index=index)

        def moments(frame):
            return frame.get_site_property("magnetic_moment_crystal")

    result = selectable_series(read_frame, provider, False)
    result["moment_rows"] = [moments(frame) for frame in read_frame(None)]
    return result


CASES.append(
    ("io.read.mcif.multiple", "Structure.from_file(index=None/0/1/-1)",
     "ase.io.read (cif, store_tags=True)", "ase-tag-reference",
     "ordered explicit P1 crystal geometry and site-aligned crystal-axis magnetic moment tags",
     "Å, Bohr magneton, boolean PBC", 1e-8, 1e-9, magnetic_cif_series)
)


def cp2k_restart(provider, directory):
    path = directory / "bulk.restart"
    cell = np.asarray(CELLS["triclinic"])
    positions = np.asarray(FRACTIONS) @ cell
    cell_rows = [" ".join([axis, *map(str, row)]) for axis, row in zip("ABC", cell)]
    atom_rows = [" ".join([symbol, *map(str, row)]) for symbol, row in zip(SYMBOLS, positions)]
    path.write_text("\n".join([
        "&FORCE_EVAL", "&SUBSYS", "&CELL", *cell_rows, "PERIODIC XYZ", "&END CELL",
        "&COORD", *atom_rows, "&END COORD", "&END SUBSYS", "&END FORCE_EVAL", "",
    ]), encoding="utf-8")
    if provider == "ase":
        from ase.io import read

        atoms = read(path, format="cp2k-restart")
    else:
        from canvas.core.structure import Structure

        atoms = Structure.from_file(path, format="cp2k-restart")
    return io_geometry(provider, atoms, False)


CASES.append(
    ("io.read.cp2k-restart", "Structure.from_file", "ase.io.read (cp2k-restart)",
     "independent-ase", "complete XYZ cell and explicit Cartesian positions in an inline restart",
     "Å, boolean PBC", 1e-9, 1e-10, cp2k_restart)
)


def dcd_fixture(path, topology, frame_count):
    """Write the common CP2K/CHARMM DCD records independently of both readers."""
    import struct

    def record(stream, payload):
        marker = struct.pack("<i", len(payload))
        stream.write(marker + payload + marker)

    # CP2K's two title rows and all-atom Cartesian records use Angstrom.
    with path.open("wb") as stream:
        record(stream, struct.pack("<4s9if10i", b"CORD",
                                   frame_count, 0, 1, frame_count, 0, 0, 0, 0, 0,
                                   0.5, 1, 0, 0, 0, 0, 0, 0, 0, 0, 24))
        record(stream, struct.pack("<i80s80s", 2, b"CP2K DCD_ALIGNED_CELL test fixture",
                                   b"Independent byte-level fixture, Angstrom"))
        record(stream, struct.pack("<i", len(SYMBOLS)))
        positions = np.array([[0.25, 0.51, 0.83], [1.20, 1.30, 2.10],
                              [2.05, 0.72, 3.58], [2.82, 2.97, 1.76]])
        for step in range(frame_count):
            a, b, c = 5.1 + 0.3 * step, 6.2 - 0.12 * step, 7.3 + 0.33 * step
            alpha, beta, gamma = 83.2 + 0.27 * step, 106.2 - step, 74.1 + 0.17 * step
            record(stream, struct.pack("<6d", a, gamma, b, beta, alpha, c))
            shifted = positions + step * np.array([0.13, -0.17, 0.031])
            for component in shifted.T:
                record(stream, struct.pack(f"<{len(SYMBOLS)}f", *component))

    rows = [
        f"ATOM  {i:5d} {symbol:>4s} MOL A   1    {0.:8.3f}{0.:8.3f}{0.:8.3f}"
        f"{1.:6.2f}{0.:6.2f}          {symbol.upper():>2s}  "
        for i, symbol in enumerate(SYMBOLS, 1)
    ]
    topology.write_text("\n".join([*rows, "END", ""]), encoding="utf-8")


def dcd_read(provider, directory, frame_count):
    path = directory / "aligned.dcd"
    topology = directory / "topology.pdb"
    dcd_fixture(path, topology, frame_count)
    default_index = object()
    if provider == "ase":
        from ase import Atoms
        from ase.io import read

        reference = Atoms(SYMBOLS)

        def read_frame(index=default_index):
            selection = {} if index is default_index else {"index": ":" if index is None else index}
            return read(path, format="cp2k-dcd", ref_atoms=reference, aligned=True, **selection)
    else:
        from canvas.core.structure import Structure

        def read_frame(index=default_index):
            selection = {} if index is default_index else {"index": index}
            return Structure.from_file(path, format="dcd", topology_path=topology.name, **selection)

    result = {
        "default": io_geometry(provider, read_frame(), False),
        "first": io_geometry(provider, read_frame(0), False),
        "last": io_geometry(provider, read_frame(-1), False),
        "frames": [io_geometry(provider, frame, False) for frame in read_frame(None)],
    }
    if frame_count > 1:
        result["second"] = io_geometry(provider, read_frame(1), False)
    return result


CASES.extend([
    ("io.read.dcd", "Structure.from_file(topology_path=...)",
     "ase.io.read (cp2k-dcd, aligned=True)", "independent-ase",
     "single CP2K-aligned DCD frame with topology-derived chemical species",
     "Å, boolean PBC", 1e-6, 1e-9, partial(dcd_read, frame_count=1)),
    ("io.read.dcd.multiple", "Structure.from_file(index=None/0/1/-1, topology_path=...)",
     "ase.io.read (cp2k-dcd, aligned=True)", "independent-ase",
     "CP2K-aligned DCD trajectory with variable triclinic cell and explicit selection",
     "Å, boolean PBC", 1e-6, 1e-9, partial(dcd_read, frame_count=3)),
])


def mass_density(provider, directory):
    """Compare molar mass per unit cell with ASE's species masses and volume."""
    atoms = structure(provider, CELLS["triclinic"], symbols=["Si", "Cu", "Cu", "Si"])
    if provider == "ase":
        return sum(atoms.get_masses()) / (6.02214076e23 * 1e-24 * atoms.get_volume())
    value = atoms.density()
    assert type(value) is float
    return value


CASES.append(
    ("geometry.density", "Structure.density", "ase.Atoms.get_masses + get_volume",
     "ase-composed", "mass density of a full-rank triclinic cell",
     "g/cm³", 1e-7, 1e-8, mass_density)
)
