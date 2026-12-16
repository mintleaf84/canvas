"""Join installed capabilities with explicit ASE validation cases."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

APPLICABILITY_FILES = (
    Path(__file__).with_name("ase_closure_md_dispositions.json"),
    Path(__file__).with_name("ase_closure_mechanics_dispositions.json"),
)

# Same-looking names can represent different file formats or directions.
FORMAT_ALIASES = {
    "abacus": ("abacus", "abacus-in"), "abinit": ("abinit-in",),
    "arc": ("dmol-arc",), "car": ("dmol-car",), "castep": ("castep-cell",),
    "crystal-fort34": ("crystal",), "dftbplus": ("gen",),
    "fhi-aims": ("aims",), "gaussian": ("gaussian-in",), "gro": ("gromacs",),
    "lammps": ("lammps-data",), "lammps-dump": ("lammps-dump-text",),
    "nwchem": ("nwchem-in",), "orca": ("orca",), "pdb": ("proteindatabank",),
    "qe": ("espresso-in",), "qe-out": ("espresso-out",), "siesta": ("siesta",),
    "castep-geom": ("castep-geom",), "castep-md": ("castep-md",),
    "elk": ("elk", "elk-in"), "dcd": ("cp2k-dcd",),
    "nwchem-out": ("nwchem-out",), "orca-out": ("orca-out",),
    "vasp-xml": ("vasp-xml",), "xdatcar": ("vasp-xdatcar",),
    "xyz": ("extxyz",), "ase-json": ("json",),
}
TASK_COMPARATORS = {
    "anharmonic": "ASE force snapshots and explicit mixed derivatives",
    "crystor": "ASE builders, local optimizers and candidate energies",
    "eos": "ase.eos",
    "gsfe": "ASE Atoms with layer shifts and forces",
    "mc": "ASE energy differences; no matching sampler API",
    "md": "ase.md, ase.geometry.rdf and geometry analysis",
    "neb": "ase.mep",
    "phonon": "ase.vibrations, ase.phonons, ase.dft.dos",
    "qha": "ASE phonons, thermochemistry and EOS at fixed volume",
    "relax": "ase.optimize and ase.filters",
    "soec": "ASE strain and stress finite differences",
    "sscha": "ASE force and harmonic limiting cases",
    "tensile": "ASE strain, stress and geometry optimization",
    "toec": "ASE finite-strain energy derivatives",
    "train": "ASE trajectory labels and shared calculator inference",
    "unfolding": "ASE supercell, force and harmonic phonon inputs",
    "workflow": "ASE sequential physics reference; no workflow engine equivalent",
    "active_learning": "ASE structure/label exchange; no matching campaign engine",
    "transport": "ase.md.analysis plus trajectory formulas",
}


# Walk public Structure methods individually. Each name belongs to one
# observable contract even when a reference uses several ASE operations.
STRUCTURE_REFERENCES = {
    "ase.Atoms properties, arrays and scalar geometry": """
        atomic_coords atomic_numbers atomic_species cart_coords cartesian_coords
        copy density fixed_atoms formula frac_coords get_site_property
        add_site_property remove_site_property lattice_angles lattice_lengths
        lattice_parameters lattice_vectors mag_moments masses num_atoms
        pbc selective_mask site_properties species to_cartesian to_direct
        velocities volume
    """,
    "ase.Atoms distances, angles, neighbor images and wrap": """
        get_angle get_dihedral get_distance get_neighbors set_angle set_dihedral
        set_distance wrap_positions
    """,
    "ase.Atoms editing, indexing, Atom and selection masks": """
        add_atom delete_selected_atoms duplicate_selected_atoms fix_selected_atoms
        free_selected_atoms mirror_selected_atoms move_selected_atoms
        perturb_selected_atoms rotate_selected_atoms select_atoms selected_atoms
        sort_atoms sort_by_species substitute_selected_atoms translate_atoms
    """,
    "ase.Atoms cell transforms and ase.build": """
        add_adsorbate add_vacuum apply_strain apply_transformation center_atoms
        make_slab make_supercell mirror_lattice modify_lattice orthogonalize
        permute_axes rotate_lattice swap_axes
    """,
    "ase.cell.Cell and ase.dft.kpoints": """
        kpath reciprocal reciprocal_lattice reciprocal_vectors wigner_seitz
    """,
    "ase.spacegroup / ase.build with explicit symmetry conventions": """
        conventional_cell get_spacegroup_info get_spglib_cell primitive_cell
        symmetry symmetry_dataset
    """,
    "ase.geometry / connectivity and PBC as reference ingredients": """
        dimension is_crystal merge_overlapping_atoms select_connected_atoms vacuum_axes
    """,
    "ase.io and ase.Atoms.todict/fromdict": """
        from_dict from_extxyz from_file from_poscar to_dict to_extxyz to_file to_poscar
    """,
}
STRUCTURE_FIXED = {
    **dict.fromkeys(("ELEMENT_TO_Z", "Z_TO_ELEMENT"), (
        "reference_data", "ase.data.atomic_numbers and chemical_symbols",
    )),
    **dict.fromkeys(("calculate", "coerce", "from_pystrukit", "to_pystrukit"), (
        "canvas_adapter", "CANVAS dispatch, native structure and PyStrukit conversion",
    )),
    **dict.fromkeys(("print", "record_history"), (
        "presentation_or_bookkeeping", "CANVAS text or structure history",
    )),
    "from_materialsproject": (
        "external_service", "Materials Project client rather than an ASE operation",
    ),
}
STRUCTURE_BY_NAME = {
    name: comparator for comparator, names in STRUCTURE_REFERENCES.items()
    for name in names.split()
}

DIRECT_MODULES = {
    "core.builder": "ase.build.make_supercell",
    "core.geometry": "ase.geometry.find_mic and ase.neighborlist",
    "core.kpath": "ase.cell.Cell.bandpath and ase.dft.kpoints",
    "core.selector": "ase.Atoms arrays, indexing and constraints",
    "core.structure": "ase.Atoms and ase.io by method and format",
    "io.extxyz": "ase.io.extxyz",
    "md.initialization": "ase.md.velocitydistribution",
    "md.neighborlist": "ase.neighborlist",
    "md.nve": "ase.md.verlet",
    "md.nvt": "ase.md thermostat classes at matched parameters",
    "md.structural": "ase.geometry, RDF and explicit counts",
    "eos.models": "ase.eos or independent analytic EOS derivatives",
    "neb.interpolator": "ase.mep NEB interpolation and IDPP",
    "neb.engine": "ase.mep.NEB and ase.optimize",
    "phonon.dos": "ase.phonons and ase.dft.dos",
    "phonon.mesh": "ase.dft.kpoints",
    "potentials.lennard_jones": "ase.calculators.lj.LennardJones",
    "potentials.mace": "mace.calculators.MACECalculator through ASE",
    "relax.filter": "ase.filters",
    "relax.optimizer": "ase.optimize",
    "relax.solvers": "ase.optimize with a matched solver and stopping rule",
    "qha.engine": "ase.thermochemistry",
}
SUPPORT_MODULES = {
    "core.execution", "core.structure_compat", "io.checkpoint", "io.config",
    "io.config_paths", "io.json_config", "io.logger", "io.schema", "io.template",
    "workflow.adapters", "workflow.artifacts", "workflow.checkpoint",
    "workflow.graph", "workflow.predicates", "workflow.reporting",
    "workflow.template", "active_learning.input_deck", "active_learning.committee",
}
REFERENCE_ONLY_MODULES = {
    "phonon.character_tables": "Group character tables are not an ASE phonon result.",
    "phonon.classifier": "ASE forces cannot validate little-group labels.",
    "phonon.irreps": "ASE phonon frequencies do not assign irreps.",
    "active_learning.vasp": "External VASP submission is outside this LJ/ASE suite.",
    "train.engine": "ASE exchanges labels or loads a calculator; training is MACE-owned.",
    "workflow.engine": "ASE runs physical tasks; CANVAS owns scheduling and resume.",
}
PHYSICAL_CONSTANTS = {
    "ATOMIC_MASS_MAP", "EV_AMU_ANG2_TO_THZ", "EV_PER_ANGSTROM_CUBED_TO_GPA",
    "THZ_TO_CM_MINUS_ONE", "HBAR_PLANCK_EV_PER_THZ", "ACCELERATION_FACTOR",
    "BOLTZMANN_CONSTANT_EV_K", "VELOCITY_SQUARED_TO_EV",
}


def classify(owner, name):
    """Classify one actual symbol by contract without implying coverage."""
    if owner == "Structure":
        if name in STRUCTURE_FIXED:
            return STRUCTURE_FIXED[name]
        if name in STRUCTURE_BY_NAME:
            return "ase_reference_pending", STRUCTURE_BY_NAME[name]
        return "unclassified", "New Structure member needs a contract mapping."
    if name in ("__affiliation__", "__author__", "__date__", "__description__",
                "__url__", "__version__"):
        return "presentation_or_bookkeeping", "Package metadata"
    if name == "EOS_REGISTRY":
        return "canvas_adapter", "CANVAS EOS model and alias registry"
    module = owner.removeprefix("canvas.")
    domain = module.split(".")[0]
    leaf = module.split(".")[-1]
    if name in PHYSICAL_CONSTANTS or domain == "constants":
        return "reference_data", "ASE units or data tables at an explicit convention"
    if leaf == "plotter" or name.startswith("plot_") or module.startswith("io.plot_"):
        return "presentation_or_bookkeeping", "Render or export CANVAS result data"
    if leaf == "result" or name.endswith("Result"):
        return "result_contract", "Compare fields when the exposing solver is exercised"
    if name.startswith("test_") or leaf in ("test", "verification") or " " in module:
        return "internal_diagnostic", "Example, check, or alternate implementation file"
    if (module in SUPPORT_MODULES or
            domain in ("cli", "controller", "settings", "exceptions") or
            owner == "CalculateController" or leaf in ("schema", "__main__") or
            name.startswith(("DEFAULT_", "TASK_", "resolve_", "generate_template")) or
            name.endswith(("_SPECS", "_ALIASES")) or name in ("SPECS", "LAYOUT_CONFIG")):
        return "canvas_adapter", "CANVAS input, lifecycle, diagnostics or dispatch contract"
    if module in REFERENCE_ONLY_MODULES:
        return "no_full_ase_peer", REFERENCE_ONLY_MODULES[module]
    if module in DIRECT_MODULES:
        return "ase_reference_pending", DIRECT_MODULES[module]
    if domain in TASK_COMPARATORS:
        return "suboperation_reference_pending", TASK_COMPARATORS[domain]
    if domain == "potentials":
        return "canvas_adapter", "Calculator protocol and dispatch"
    if module == "core.symmetry":
        return "suboperation_reference_pending", "ASE/spglib plus tensor transformations"
    if owner in ("canvas", "reexport"):
        return "unclassified", "Export owner or behavior could not be resolved."
    return "unclassified", f"Review public contract in {owner}."


MD_CASES = {
    "nve": ("md_nve_short",),
    "nvt_berendsen": ("md_nvt_berendsen",),
    "nvt_bussi": ("md_nvt_bussi",),
    "nvt_nhc": ("md_nvt_nhc",),
    "nvt_langevin": ("md_nvt_baoab",),
    "nvt_andersen": ("md_andersen_verlet_limit",),
    "npt_berendsen": ("md_npt_berendsen_volume_step",),
    "npt_mtk": ("md_npt_isotropic_mtk", "md_npt_isotropic_mtk_mass_matched"),
    "nph_pr": (),
}


def build_matrix(directory, cases):
    """Link each installed symbol and format direction to its evidence scope."""
    canvas = json.loads((directory / "canvas_inventory.json").read_text())
    ase = json.loads((directory / "ase_inventory.json").read_text())
    dispositions = {
        (item["canvas_entry"], item["option"], item["owner"]): item
        for path in APPLICABILITY_FILES
        for item in json.loads(path.read_text())
        if item["disposition"] == "inapplicable"
    }
    rows = []
    by_symbol = defaultdict(list)
    by_option = defaultdict(list)
    by_row = defaultdict(list)
    audit_path = directory / "schema-audit.json"
    schema_audit = {
        (row["task"], row["parameter"], str(row["option"])): row
        for row in json.loads(audit_path.read_text())
    } if audit_path.is_file() else {}
    for case in cases:
        for binding in case.get("inventory_rows", ()):
            by_row[tuple(binding)].append(case)
        for binding in case.get("schema_options", ()):
            by_option[tuple(map(str, binding))].append(case)
        for token in set(re.findall(r"[a-zA-Z_0-9]+", case["canvas_entry"])):
            by_symbol[token].append(case)

    def add(entry, option, matching=(), *, classification, reason="", **more):
        key = (entry, "" if option is None else option, more.get("owner", ""))
        exact = by_row[key]
        candidates = list({case["case_id"]: case for case in (*matching, *exact)}.values())
        if exact:
            classification = "case_linked"
        if classification == "case_linked" and not any(
            case.get("status") == "pass" for case in candidates
        ):
            classification = "case_validation_pending"
        if not candidates and (disposition := dispositions.get(key)):
            classification = "inapplicable"
            reason = disposition["reason"]
            evidence = disposition["evidence"]
            more["applicability_evidence"] = (
                evidence if isinstance(evidence, str) else " | ".join(evidence)
            )
        rows.append({
            "canvas_entry": entry, "option": option,
            "case_ids": ";".join(case["case_id"] for case in candidates),
            "case_status": ";".join(
                f"{case['case_id']}={case.get('status', 'not_run')}" for case in candidates
            ),
            "ase_entry": ";".join(dict.fromkeys(case["ase_entry"] for case in candidates)),
            "reference_kind": ";".join(sorted({case["reference_kind"] for case in candidates})),
            "classification": classification, "reason": reason, **more,
        })

    def add_symbol(entry, option, owner, name, matches):
        classification, reason = classify(owner, name)
        add(entry, option, matches, owner=owner, reason=reason,
            classification="case_linked" if matches else classification)

    owners_by_symbol = defaultdict(set)
    for owner, names in canvas["symbols"].items():
        for name in names:
            owners_by_symbol[name].add(owner)
    for entry in sorted(set(canvas["exports"])):
        owner = canvas.get("export_owners", {}).get(entry) or "canvas"
        candidates = owners_by_symbol[entry]
        if not owner.startswith("canvas.") and len(candidates) == 1:
            owner = next(iter(candidates))
        add_symbol(f"canvas.{entry}", "public export", owner, entry,
                   by_symbol[entry] if entry not in ("main", "run") else ())

    for namespace, key in (("Structure", "structure_members"),
                           ("CalculateController", "controller_members")):
        for name, signature in canvas[key].items():
            matches = [case for case in by_symbol[name]
                       if namespace in case["canvas_entry"]]
            add_symbol(f"{namespace}.{name}", signature, namespace, name, matches)
    for module, symbols in canvas["symbols"].items():
        for name in symbols:
            matches = by_symbol[name] if len(owners_by_symbol[name]) == 1 else [
                case for case in by_symbol[name] if module in case["canvas_entry"]
            ]
            add_symbol(f"{module}.{name}", "module-level API candidate",
                       module, name, matches)

    for task in sorted(set(canvas["task_schemas"]) |
                       set(canvas["workflow_and_other_entry_points"])):
        comparator = TASK_COMPARATORS.get(task, "")
        add(f"task:{task}", "entry", expected_reference=comparator,
            classification="module_reference_identified" if comparator else "unclassified")
        for field, choices in canvas["task_schemas"].get(task, {}).items():
            if field == "discovery_error":
                add(f"task:{task}", "schema", classification="blocked", reason=choices)
                continue
            if task == "md" and field == "cell_mode":
                choices = ("isotropic", "anisotropic", "flexible")
            for option in choices if choices else ["parameter"]:
                matches = []
                if task == "md" and field == "cell_mode":
                    matches = [case for case in cases
                               if case["case_id"].startswith(("md_nph_", "md_npt_"))
                               and option in case["case_id"]]
                elif task == "md" and field == "ensemble_type":
                    ids = MD_CASES.get(option, ())
                    provider = {"npt_mtk": "IsotropicMTKNPT", "nph_pr": "ParrinelloRahmanNPH"}
                    matches = [case for case in cases if case["case_id"] in ids or (
                        option in provider and provider[option] in case["canvas_entry"]
                    )]
                key = (task, field, str(option))
                matches = list({
                    case["case_id"]: case for case in (*matches, *by_option[key])
                }.values())
                audit = schema_audit.get(key)
                classification = "case_linked" if matches else "option_coverage_pending"
                schema_status = ""
                resolver_status = ""
                if audit:
                    resolver_status = ";".join(sorted({
                        probe["resolver_status"] for probe in audit["probes"]
                    }))
                    parsed = (audit["template_status"] == "pass"
                              and audit["invalid_status"] == "rejected"
                              and all(probe["ini_status"] == probe["json_status"] == "pass"
                                      for probe in audit["probes"]))
                    schema_status = "pass" if parsed else "fail"
                    if not matches and parsed:
                        if resolver_status == "expected_unsupported_alias":
                            classification = "unsupported_alias"
                        elif resolver_status == "accepted":
                            classification = "schema_checked_behavior_pending"
                add(f"task:{task}.{field}", option, matches,
                    expected_reference=comparator, classification=classification,
                    schema_status=schema_status, resolver_status=resolver_status,
                    schema_evidence="schema-audit.csv" if audit else "")

    formats = canvas["format_probes"]
    for direction in ("read", "write"):
        optional = formats.get("read.optional_dependencies", {}) if direction == "read" else {}
        names = set(formats.get(f"{direction}.get_supported_formats", ())) | set(optional)
        for fmt in sorted(names):
            aliases = FORMAT_ALIASES.get(fmt, (fmt,))
            # A CANVAS writer can be compared through ASE readback without an
            # ASE writer. Record the actual operation rather than labeling an
            # interoperability case as a parallel implementation.
            ase_formats = [alias for alias in aliases if alias in ase["formats"]
                           and ase["formats"][alias]["read"]]
            multiple = set(formats.get(f"{direction}.multiple", ()))
            for frame_kind in ("single", "multiple"):
                suffix = "" if frame_kind == "single" else ".multiple"
                cid = f"io.{direction}.{fmt}{suffix}"
                matches = [case for case in cases if case["case_id"] == cid]
                series_selection = False
                if direction == "read" and frame_kind == "single" and not matches:
                    matches = [case for case in cases if case["case_id"] == f"io.fixture.{fmt}"]
                    if not matches:
                        matches = [
                            case for case in cases
                            if case["case_id"] == f"{cid}.multiple"
                            and "index=None/0/1/-1" in case["canvas_entry"]
                        ]
                        series_selection = bool(matches)
                available = ase_formats
                if frame_kind == "multiple":
                    available = [alias for alias in ase_formats if ase["formats"][alias]["multi"]]
                if matches:
                    classification = "case_linked"
                    reason = ("Single-index selection from an ordered series"
                              if series_selection else "View fixture and observables in inventory.csv")
                elif fmt in ("crystal", "json"):
                    classification = "different_protocol"
                    reason = (
                        "CANVAS .d12 solver deck; ASE crystal reads fort.34. "
                        "See CANVAS crystal-fort34."
                        if fmt == "crystal" else
                        "CANVAS structural JSON; ASE json is an ASE database. "
                        "See CANVAS ase-json for database reads."
                    )
                    available = []
                elif frame_kind == "multiple" and fmt not in multiple:
                    classification = "format_direction_not_exposed"
                    reason = "CANVAS does not advertise series support in this direction."
                elif fmt in optional and not optional[fmt]["installed"] and available:
                    classification = "blocked"
                    reason = f"Optional CANVAS reader requires {optional[fmt]['dependency']}."
                    if fmt == "dcd":
                        reason += " ASE comparison is limited to its CP2K DCD reader."
                elif not available:
                    classification = "no_ase_format_mapping_identified"
                    reason = "No matching ASE reader found for this frame contract."
                else:
                    classification = "format_fixture_pending"
                    reason = "A common protocol is available; this fixture is not registered."
                add(f"format:{fmt}", f"{direction}:{frame_kind}", matches,
                    classification=classification, reason=reason,
                    expected_reference=";".join(available))
    return rows
