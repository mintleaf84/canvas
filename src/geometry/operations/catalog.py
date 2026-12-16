"""Declarative implementation paths; catalog import never imports algorithms."""

OPERATIONS = {
    "models.build_stroh_dislocation_with_report": (
        "canvas.geometry.modeling.dislocation.anisotropic", "StrohDislocations",
        "build_stroh_dislocation_with_report",
    ),
    "models.search_stroh_dislocation_core_candidates_with_report": (
        "canvas.geometry.modeling.dislocation.anisotropic", "StrohDislocations",
        "search_stroh_dislocation_core_candidates_with_report",
    ),
    "models.build_straight_dislocation_with_report": (
        "canvas.geometry.modeling.dislocation.search", "StraightDislocations",
        "build_straight_dislocation_with_report",
    ),
    "models.search_dislocation_core_candidates_with_report": (
        "canvas.geometry.modeling.dislocation.search", "StraightDislocations",
        "search_dislocation_core_candidates_with_report",
    ),
    "models.create_wulff_particle": ("canvas.geometry.modeling.nanostructures.wulff", "WulffParticle", "create_wulff_particle"),
    "models.screen_substrates": ("canvas.geometry.modeling.coherent.screening", "SubstrateScreening", "screen_substrates"),
    "models.generate_defect_complexes": ("canvas.geometry.modeling.defects.complexes", "DefectComplexes", "generate_defect_complexes"),
    "models.generate_defect_configurations": ("canvas.geometry.modeling.defects.configurations", "DefectConfigurations", "generate_defect_configurations"),
    "models.generate_adsorption_configurations": ("canvas.geometry.modeling.adsorption.configurations", "AdsorptionConfigurations", "generate_adsorption_configurations"),
    "models.create_liquid_box": ("canvas.geometry.modeling.solvent.solutions", "LiquidSolutions", "create_liquid_box"),
    "models.add_liquid_layer": ("canvas.geometry.modeling.solvent.solutions", "LiquidSolutions", "add_liquid_layer"),
    "models.add_solute": ("canvas.geometry.modeling.solvent.solutions", "LiquidSolutions", "add_solute"),
    "models.pack_molecules": ("canvas.geometry.modeling.solvent.packing", "MolecularPacking", "pack_molecules"),
    "builder.create_slab_by_layers": ("canvas.geometry.modeling.slab.builder", "Slab", "create_slab_by_layers"),
    "builder.enumerate_surface_roots": ("canvas.geometry.modeling.supercell.builder", "Supercell", "enumerate_surface_roots"),
    "builder.create_root_surface": ("canvas.geometry.modeling.supercell.builder", "Supercell", "create_root_surface"),
    "models.identify_surface_sites": ("canvas.geometry.modeling.adsorption.builder", "Adsorption", "identify_surface_sites"),
    "models.enumerate_non_cubic_grain_boundary_orientations": (
        "canvas.geometry.modeling.grain_boundary.non_cubic_orientations", "NonCubicGrainBoundaryOrientations",
        "enumerate_non_cubic_grain_boundary_orientations",
    ),
    "models.search_non_cubic_grain_boundary_candidates": (
        "canvas.geometry.modeling.grain_boundary.non_cubic_search", "NonCubicGrainBoundarySearch",
        "search_non_cubic_grain_boundary_candidates",
    ),
    "models.search_non_cubic_grain_boundary_candidates_with_report": (
        "canvas.geometry.modeling.grain_boundary.non_cubic_search", "NonCubicGrainBoundarySearch",
        "search_non_cubic_grain_boundary_candidates_with_report",
    ),
    "models.create_non_cubic_grain_boundary": (
        "canvas.geometry.modeling.grain_boundary.non_cubic", "NonCubicGrainBoundary",
        "create_non_cubic_grain_boundary",
    ),
    "models.create_oriented_grain_boundary": (
        "canvas.geometry.modeling.grain_boundary.oriented", "OrientedGrainBoundary",
        "create_oriented_grain_boundary",
    ),
    "models.search_grain_boundary_candidates": (
        "canvas.geometry.modeling.grain_boundary.search", "GrainBoundarySearch",
        "search_grain_boundary_candidates",
    ),
    "models.create_coherent_interfaces": (
        "canvas.geometry.modeling.coherent.builder", "CoherentInterface",
        "create_coherent_interfaces",
    ),
    "builder.from_spacegroup": (
        "canvas.geometry.modeling.crystal.builder", "CrystalGeneration", "from_spacegroup",
    ),
    "builder.from_prototype": (
        "canvas.geometry.modeling.crystal.builder", "CrystalGeneration", "from_prototype",
    ),
    "models.match_structures": (
        "canvas.geometry.geometry.structure_matching", "StructureMatcher", "match_structures",
    ),
    "builder.reduce_cell": (
        "canvas.geometry.modeling.supercell.builder", "Supercell", "reduce_cell",
    ),
    "builder.create_optimal_supercell": (
        "canvas.geometry.modeling.supercell.builder", "Supercell", "create_optimal_supercell",
    ),
    "models._pbc_distance_2d": (
        "canvas.geometry.geometry.model_geometry",
        "ModelGeometry",
        "_pbc_distance_2d",
    ),
    "models._find_unique_site_indices": (
        "canvas.geometry.geometry.model_geometry",
        "ModelGeometry",
        "_find_unique_site_indices",
    ),
    "models._internal_make_supercell": (
        "canvas.geometry.geometry.model_geometry",
        "ModelGeometry",
        "_internal_make_supercell",
    ),
    "models._get_gcd_of_rows": (
        "canvas.geometry.geometry.model_geometry",
        "ModelGeometry",
        "_get_gcd_of_rows",
    ),
    "models._stack_layers_robust": (
        "canvas.geometry.geometry.model_geometry",
        "ModelGeometry",
        "_stack_layers_robust",
    ),
    "models.create_trajectory_overlay": (
        "canvas.geometry.modeling.trajectory.trajectory",
        "Trajectory",
        "create_trajectory_overlay",
    ),
    "models.carve_geometry": (
        "canvas.geometry.modeling.nanostructures.builder",
        "Nanostructures",
        "carve_geometry",
    ),
    "models._get_geometry_mask": (
        "canvas.geometry.modeling.nanostructures.builder",
        "Nanostructures",
        "_get_geometry_mask",
    ),
    "models.create_nanotube": (
        "canvas.geometry.modeling.nanostructures.builder",
        "Nanostructures",
        "create_nanotube",
    ),
    "models.create_nanoribbon": (
        "canvas.geometry.modeling.nanostructures.builder",
        "Nanostructures",
        "create_nanoribbon",
    ),
    "models.create_nanowire": (
        "canvas.geometry.modeling.nanostructures.builder",
        "Nanostructures",
        "create_nanowire",
    ),
    "models._find_basis_transform": (
        "canvas.geometry.modeling.nanostructures.builder",
        "Nanostructures",
        "_find_basis_transform",
    ),
    "models.create_heterostructure": (
        "canvas.geometry.modeling.heterostructure.builder",
        "Heterostructure",
        "create_heterostructure",
    ),
    "models.create_moire_superlattice": (
        "canvas.geometry.modeling.moire.builder",
        "Moire",
        "create_moire_superlattice",
    ),
    "models.find_orthogonal_supercells": (
        "canvas.geometry.modeling.supercell.builder",
        "Supercell",
        "find_orthogonal_supercells",
    ),
    "models.add_explicit_solvent": (
        "canvas.geometry.modeling.solvent.builder",
        "SolventLayer",
        "add_explicit_solvent",
    ),
    "models.create_neb_path": (
        "canvas.geometry.modeling.neb.builder",
        "NEBPath",
        "create_neb_path",
    ),
    "models.generate_sqs": ("canvas.geometry.modeling.sqs.builder", "SQS", "generate_sqs"),
    "models.create_perturbed_dataset": (
        "canvas.geometry.modeling.perturbation.builder",
        "Perturbation",
        "create_perturbed_dataset",
    ),
    "models._create_perturbed_dataset_core": (
        "canvas.geometry.modeling.perturbation.builder",
        "Perturbation",
        "_create_perturbed_dataset_core",
    ),
    "models.create_normal_strain_dataset": (
        "canvas.geometry.modeling.perturbation.builder",
        "Perturbation",
        "create_normal_strain_dataset",
    ),
    "models.create_shear_strain_dataset": (
        "canvas.geometry.modeling.perturbation.builder",
        "Perturbation",
        "create_shear_strain_dataset",
    ),
    "models.create_thermal_displacement_dataset": (
        "canvas.geometry.modeling.perturbation.builder",
        "Perturbation",
        "create_thermal_displacement_dataset",
    ),
    "models.create_volume_perturbed_dataset": (
        "canvas.geometry.modeling.perturbation.builder",
        "Perturbation",
        "create_volume_perturbed_dataset",
    ),
    "models.create_fully_perturbed_dataset": (
        "canvas.geometry.modeling.perturbation.builder",
        "Perturbation",
        "create_fully_perturbed_dataset",
    ),
    "models.create_strained_dataset": (
        "canvas.geometry.modeling.perturbation.builder",
        "Perturbation",
        "create_strained_dataset",
    ),
    "models.add_adsorbate": (
        "canvas.geometry.modeling.adsorption.builder",
        "Adsorption",
        "add_adsorbate",
    ),
    "models.find_adsorption_sites": (
        "canvas.geometry.modeling.adsorption.builder",
        "Adsorption",
        "find_adsorption_sites",
    ),
    "models._transform_adsorbate": (
        "canvas.geometry.modeling.adsorption.builder",
        "Adsorption",
        "_transform_adsorbate",
    ),
    "models._get_surface_coordinates": (
        "canvas.geometry.modeling.adsorption.builder",
        "Adsorption",
        "_get_surface_coordinates",
    ),
    "models._generate_geometric_sites_supercell": (
        "canvas.geometry.modeling.adsorption.builder",
        "Adsorption",
        "_generate_geometric_sites_supercell",
    ),
    "models._wrap_and_dedup": (
        "canvas.geometry.modeling.adsorption.builder",
        "Adsorption",
        "_wrap_and_dedup",
    ),
    "models._get_surface_space_group": (
        "canvas.geometry.modeling.adsorption.builder",
        "Adsorption",
        "_get_surface_space_group",
    ),
    "models._symmetry_reduce_surface_group": (
        "canvas.geometry.modeling.adsorption.builder",
        "Adsorption",
        "_symmetry_reduce_surface_group",
    ),
    "models._classify_sites": (
        "canvas.geometry.modeling.adsorption.builder",
        "Adsorption",
        "_classify_sites",
    ),
    "models.passivate_surface": (
        "canvas.geometry.modeling.passivation.builder",
        "SurfacePassivation",
        "passivate_surface",
    ),
    "models.generate_defects": (
        "canvas.geometry.modeling.defects.point",
        "PointDefects",
        "generate_defects",
    ),
    "models._center_defect_in_structure": (
        "canvas.geometry.modeling.defects.point",
        "PointDefects",
        "_center_defect_in_structure",
    ),
    "models._gen_vacancies": (
        "canvas.geometry.modeling.defects.point",
        "PointDefects",
        "_gen_vacancies",
    ),
    "models._gen_substitutions": (
        "canvas.geometry.modeling.defects.point",
        "PointDefects",
        "_gen_substitutions",
    ),
    "models._gen_antisites": (
        "canvas.geometry.modeling.defects.point",
        "PointDefects",
        "_gen_antisites",
    ),
    "models._gen_interstitials": (
        "canvas.geometry.modeling.defects.point",
        "PointDefects",
        "_gen_interstitials",
    ),
    "models.build_twist_boundary": (
        "canvas.geometry.modeling.grain_boundary.builder",
        "GrainBoundary",
        "build_twist_boundary",
    ),
    "models.build_tilt_boundary": (
        "canvas.geometry.modeling.grain_boundary.builder",
        "GrainBoundary",
        "build_tilt_boundary",
    ),
    "models._find_tilt_plane_from_sigma": (
        "canvas.geometry.modeling.grain_boundary.builder",
        "GrainBoundary",
        "_find_tilt_plane_from_sigma",
    ),
    "models.build_twin_boundary": (
        "canvas.geometry.modeling.grain_boundary.builder",
        "GrainBoundary",
        "build_twin_boundary",
    ),
    "models.build_grain_boundary": (
        "canvas.geometry.modeling.grain_boundary.builder",
        "GrainBoundary",
        "build_grain_boundary",
    ),
    "models._get_sigma_and_theta": (
        "canvas.geometry.modeling.grain_boundary.builder",
        "GrainBoundary",
        "_get_sigma_and_theta",
    ),
    "models._find_csl_basis": (
        "canvas.geometry.modeling.grain_boundary.builder",
        "GrainBoundary",
        "_find_csl_basis",
    ),
    "models._get_rotation_matrix": (
        "canvas.geometry.modeling.grain_boundary.builder",
        "GrainBoundary",
        "_get_rotation_matrix",
    ),
    "models._create_supercell_from_matrix": (
        "canvas.geometry.geometry.model_geometry",
        "ModelGeometry",
        "_create_supercell_from_matrix",
    ),
    "models._get_alignment_matrix": (
        "canvas.geometry.modeling.grain_boundary.builder",
        "GrainBoundary",
        "_get_alignment_matrix",
    ),
    "models.merge_sites_into_structure": (
        "canvas.geometry.modeling.insertion.builder",
        "Insertion",
        "merge_sites_into_structure",
    ),
    "models.insert_structure": (
        "canvas.geometry.modeling.insertion.builder",
        "Insertion",
        "insert_structure",
    ),
    "models.find_stackings": (
        "canvas.geometry.modeling.stacking.builder",
        "Stacking",
        "find_stackings",
    ),
    "models._pbc_cart_distance_2d_exact": (
        "canvas.geometry.modeling.stacking.builder",
        "Stacking",
        "_pbc_cart_distance_2d_exact",
    ),
    "models._partition_layers_pbc": (
        "canvas.geometry.modeling.stacking.builder",
        "Stacking",
        "_partition_layers_pbc",
    ),
    "models._build_bilayer_from_monolayer": (
        "canvas.geometry.modeling.stacking.builder",
        "Stacking",
        "_build_bilayer_from_monolayer",
    ),
    "models._verify_stacking_bipartite": (
        "canvas.geometry.modeling.stacking.builder",
        "Stacking",
        "_verify_stacking_bipartite",
    ),
    "models._identify_stacking_configuration": (
        "canvas.geometry.modeling.stacking.builder",
        "Stacking",
        "_identify_stacking_configuration",
    ),
    "models._orient_dislocation_cell": (
        "canvas.geometry.modeling.dislocation.builder",
        "Dislocation",
        "_orient_dislocation_cell",
    ),
    "models.build_screw_dislocation": (
        "canvas.geometry.modeling.dislocation.builder",
        "Dislocation",
        "build_screw_dislocation",
    ),
    "models.build_edge_dislocation": (
        "canvas.geometry.modeling.dislocation.builder",
        "Dislocation",
        "build_edge_dislocation",
    ),
    "models.build_dislocation": (
        "canvas.geometry.modeling.dislocation.builder",
        "Dislocation",
        "build_dislocation",
    ),
    "models.build_polycrystal": (
        "canvas.geometry.modeling.polycrystal.builder",
        "Polycrystal",
        "build_polycrystal",
    ),
    "builder.create_supercell": (
        "canvas.geometry.modeling.supercell.builder",
        "Supercell",
        "create_supercell",
    ),
    "builder.redefine_cell": (
        "canvas.geometry.modeling.supercell.builder",
        "Supercell",
        "redefine_cell",
    ),
    "builder.apply_strain": (
        "canvas.geometry.modeling.supercell.builder",
        "Supercell",
        "apply_strain",
    ),
    "builder.add_vacuum": ("canvas.geometry.modeling.slab.builder", "Slab", "add_vacuum"),
    "builder.apply_transformation": (
        "canvas.geometry.geometry.cell_geometry",
        "CellGeometry",
        "apply_transformation",
    ),
    "builder.create_slab": ("canvas.geometry.modeling.slab.builder", "Slab", "create_slab"),
    "builder.create_terminated_slab": (
        "canvas.geometry.modeling.slab.builder",
        "Slab",
        "create_terminated_slab",
    ),
    "builder.create_unique_slabs": (
        "canvas.geometry.modeling.slab.builder",
        "Slab",
        "create_unique_slabs",
    ),
    "builder.orthogonalize": (
        "canvas.geometry.modeling.supercell.builder",
        "Supercell",
        "orthogonalize",
    ),
    "builder._from_parameters_to_matrix": (
        "canvas.geometry.geometry.cell_geometry",
        "CellGeometry",
        "_from_parameters_to_matrix",
    ),
    "builder._get_transformation_matrix": (
        "canvas.geometry.geometry.cell_geometry",
        "CellGeometry",
        "_get_transformation_matrix",
    ),
    "builder._working_structure": (
        "canvas.geometry.geometry.cell_geometry",
        "CellGeometry",
        "_working_structure",
    ),
    "builder._rotate_properties": (
        "canvas.geometry.geometry.cell_geometry",
        "CellGeometry",
        "_rotate_properties",
    ),
    "builder._bezout": (
        "canvas.geometry.geometry.cell_geometry",
        "CellGeometry",
        "_bezout",
    ),
    "builder._equivalent_slabs": (
        "canvas.geometry.modeling.slab.builder",
        "Slab",
        "_equivalent_slabs",
    ),
}

# Agent discovery checks the same operation ownership before advertising tools.
AGENT_OPERATIONS = {
    "tool_add_vacuum": ("builder.add_vacuum",),
    "tool_apply_strain": ("builder.apply_strain",),
    "tool_create_heterostructure": ("models.create_heterostructure",),
    "tool_create_moire_superlattice": ("models.create_moire_superlattice",),
    "tool_create_nanoribbon": ("models.create_nanoribbon",),
    "tool_create_nanotube": ("models.create_nanotube",),
    "tool_create_nanowire": ("models.create_nanowire",),
    "tool_create_perturbed_dataset": ("models.create_perturbed_dataset",),
    "tool_create_quantum_dot": ("models.carve_geometry",),
    "tool_create_slab": ("builder.create_unique_slabs",),
    "tool_create_strained_dataset": ("models.create_strained_dataset",),
    "tool_create_supercell": ("builder.create_supercell",),
    "tool_create_void": ("models.carve_geometry",),
    "tool_generate_defects": ("models.generate_defects",),
    "tool_generate_sqs": ("models.generate_sqs",),
    "tool_insert_structure": ("models.insert_structure",),
    "tool_mirror_lattice": ("builder._rotate_properties",),
    "tool_redefine_cell": ("builder.redefine_cell",),
    "tool_search_orthogonal": ("models.find_orthogonal_supercells",),
}
