"""Actual structure protocol capabilities, including bounded geometry variants."""

SCOPES = {
    "pdb": "Listed PDB models; explicit PBC, IDs/names/residues/B factors/charges; no partial occupancy or assemblies",
    "abacus": "Explicit STRU lattice and species groups; mobility, scalar/vector moments, atomic-unit velocity conversion",
    "vasp": "VASP 5 explicit element POSCAR/CONTCAR; one or three scales, selective constraints",
    "qe": "Expanded ibrav=0 pw input; explicit cell/atoms, unit cards and mobility",
    "cp2k": "Inline CELL/COORD/KIND/FIXED_ATOMS subset; external references reject",
    "gaussian": "Cartesian input and final orientation output; charge/multiplicity/freeze metadata",
    "xsf": "ATOMS/PRIMCOORD and animated AXSF geometry with frame selection, separate from scalar grids",
    "cif": "Independent ordered CIF blocks; space-group expansion, no partial/mixed occupancy",
    "abinit": "Single expanded dataset; acell/rprim/scalecart, explicit coordinate units, spinat vectors and atomic velocities",
    "siesta-xv": "Single XV geometry, species indices, atomic/cell velocities in angstrom/fs",
    "json": "Atomkit structure object; distinct from portable complete project documents",
    "ase-json": "ASE JSON database, with numeric trajectory fields; never Python scripts",
    "cfg": "AtomEye CFG; geometry and supported named per-atom arrays",
    "atat": "Ordered explicit reference/cell/site geometry; disordered occupations reject",
    "wannier90": "Explicit unit_cell_cart and exactly one atoms_cart/atoms_frac block",
    "openmx": "Inline explicit cell and atom records; FRAC/Ang/AU, IDs and spin populations",
    "orca": "One inline xyz input with charge/multiplicity and Angs/Bohrs; xyzfile/coords-block/constraints reject",
    "nwchem": "Expanded Cartesian molecule or explicit 3D crystal lattice input",
    "vasp-out": "Complete ionic POSITION/TOTAL-FORCE records; available results only",
    "vasp-xml": "Well-formed vasprun.xml calculation geometries/results; truncated XML rejects",
    "qe-out": "Completed pw output geometries/results; explicit ATOMIC_POSITIONS counts checked",
    "castep-out": "CASTEP calculation output with explicit geometry tables",
    "castep-geom": "CASTEP geom steps with complete cell/energy records and available atom properties",
    "castep-md": "CASTEP md steps with complete cell/energy records and available atom properties",
    "cp2k-restart": "One inline restart geometry using the validated CP2K CELL/COORD subset",
    "orca-out": "All listed complete Cartesian angstrom geometry tables; geometry only",
    "nwchem-out": "Explicit complete optimization geometry tables and available total energies",
    "wien2k": "WIEN2k struct; explicit equivalent sites; P/F/B cell geometry checked",
    "elk": "Explicit avec/scales and species groups; bfcmt vectors retained as applied fields",
    "crystal": "CRYSTAL P1/cubic space-group asymmetric units to primitive geometry or C1 molecule; noncubic symmetry rejects",
    "crystal-fort34": "Explicit fort.34 atoms and symmetry operations; dimensionality 0..3 from header; no guessed PBC",
    "exciting": "Explicit input XML crystal/species; Bohr, scale/stretch and coordinate basis",
    "fleur": "inpgen explicit bulk matrix, scale and positive-count sites; film/lattice-name variants reject",
    "fleur-xml": "Separate bulk bravaisMatrix/atomSpecies/atomGroup relPos XML subset",
    "jdftx": "Inline explicit lattice columns or named Cubic (P/F/B); ions and whole-atom 0/1 mobility",
    "cpmd": "CELL/CELL VECTORS and pseudopotential atoms; Bohr/ANGSTROM; isolated SYMMETRY 0",
    "gulp": "Explicit P1 core-only cell/vectors and fractional/Cartesian atoms; optional count/charge/unit occupancy/zero radius; shells reject",
    "rspt": "Keyword symt.inp lengthscale/latticevectors and xyz Z l label records; site labels retained",
    "dmol-incoor": "DMol3 explicit Bohr cell/coordinates; separate from CAR/ARC",
    "mol2": "Tripos explicit types/IDs/charges and 1/2/3/ar bonds; unsupported topology rejects",
    "xtd": "XTD plus colocated matching ARC; optional explicit bond mapping; path import only",
    "mcif": "Explicit expanded P1 identity symmetry; crystal-axis magnetic moment components",
    "mmcif": "PDBx listed Cartesian models/identifiers; no alternate occupancy or biological assemblies",
    "dcd": "Optional MDAnalysis; requires explicit colocated topology and valid chemical elements",
    "xtc": "Optional MDAnalysis; requires explicit colocated topology and valid chemical elements",
    "abinit-hist": "Optional netCDF4; standard rprimd/xred/typat/znucl, known forces/energy conversions",
}
EXTENSIONS = {
    "wien2k": ".struct",
    "elk": "elk.in",
    "exciting": "input.xml",
    "fleur": "inpgen.in",
    "crystal": ".d12",
    "jdftx": "jdftx.in",
    "cpmd": ".inp",
    "gulp": ".gin",
    "rspt": "symt.inp",
    "dmol-incoor": ".incoor",
    "vasp-out": "OUTCAR",
    "vasp-xml": "vasprun.xml",
    "qe-out": ".pwo",
    "castep-out": ".castep",
    "castep-geom": ".geom",
    "castep-md": ".md",
    "cp2k-restart": ".restart",
    "orca-out": ".out",
    "nwchem-out": ".nwo",
    "siesta-xv": ".XV",
    "ase-json": ".json",
    "crystal-fort34": "fort.34",
    "fleur-xml": "inp.xml",
    "abinit-hist": "_HIST.nc",
}
EXPERIMENTAL_FORMATS = {
    "mcif",
}


def option_schema(format_name):
    """Function: Describe optional user controls independently of frontend format names.

    Args: format_name: Canonical reader. Returns: Portable field schema list.
    Usage: option_schema('lammps').
    """
    from .interchange import MULTIFRAME_FORMATS

    fields = []
    if format_name in MULTIFRAME_FORMATS:
        fields.append(
            {
                "key": "index",
                "label": "Frame index",
                "type": "integer",
                "placeholder": "All frames (0 = first, -1 = last)",
            }
        )
    if format_name in ("lammps", "lammps-dump"):
        fields.extend(
            [
                {
                    "key": "units",
                    "label": "Units",
                    "type": "choice",
                    "choices": [
                        {"value": "", "label": "File/default"},
                        {"value": "metal", "label": "metal"},
                        {"value": "real", "label": "real"},
                    ],
                },
                {
                    "key": "type_map",
                    "label": "Atom types",
                    "type": "element-map",
                    "placeholder": "1=Si, 2=O",
                },
            ]
        )
    if format_name in ("xyz", "gaussian", "pdb", "cp2k"):
        fields.append(
            {
                "key": "vacuum",
                "label": "Vacuum (angstrom)",
                "type": "number",
                "min": 0,
                "placeholder": "Reader default",
            }
        )
    if format_name == "lammps":
        fields.append(
            {
                "key": "atom_style",
                "label": "Atom style",
                "type": "choice",
                "choices": [
                    {"value": "", "label": "File/default"},
                    *[
                        {"value": s, "label": s}
                        for s in ("atomic", "charge", "full", "molecular")
                    ],
                ],
            }
        )
    return fields


def capability(format_name):
    """Function: Describe registered directions, dependency presence and source channels.

    Args: format_name: Canonical protocol identifier.
    Returns: Additive serializable capability fields; no validation is inferred from registration.
    Usage: capability('vasp-out').
    """
    from .structure_reader import StructureReader
    from .structure_writer import StructureWriter
    from .interchange import MULTIFRAME_FORMATS, WRITE_MULTIFRAME_FORMATS
    from .optional_trajectories import DEPENDENCIES, available

    implemented = format_name in StructureReader._format_readers
    enabled = implemented and (
        format_name not in DEPENDENCIES or available(format_name)
    )
    binary = format_name in ("traj", "dcd", "xtc", "abinit-hist")
    channels = (
        ["path"]
        if format_name in ("xtd", "dcd", "xtc")
        else (["path", "upload"] if binary else ["path", "text", "upload"])
    )
    return {
        "read": enabled,
        "reader_implemented": implemented,
        "write": format_name in StructureWriter._format_writers,
        "frames": format_name in MULTIFRAME_FORMATS,
        "binary": binary,
        "read_frames": format_name in MULTIFRAME_FORMATS,
        "write_frames": format_name in WRITE_MULTIFRAME_FORMATS,
        "available": enabled,
        "optional_dependency": DEPENDENCIES.get(format_name),
        "input_channels": channels,
        "import_default": format_name not in EXPERIMENTAL_FORMATS,
        "release_tier": (
            "experimental" if format_name in EXPERIMENTAL_FORMATS else "mainstream"
        ),
        "reader_options": option_schema(format_name),
        "fidelity": {
            "scope": SCOPES.get(
                format_name,
                "Existing bounded reader/writer; see docs/structure-io-validation.md for evidence and limitations.",
            ),
            "complete_calculation_input": False,
            "all_attributes": False,
        },
        "validation_report": "docs/structure-io-validation.md",
    }
