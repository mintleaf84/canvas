"""Typed modeling operations resolved lazily from their domain implementations."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from canvas.geometry.operations.registry import resolve_operation
from canvas.geometry.structures.model import Structure



class StructureModels:
    """Preserve existing scientific method signatures and return contracts."""

    @staticmethod
    def build_stroh_dislocation_with_report(
        structure, *, stiffness_matrix, burgers_direction, burgers_scale=(1, 1),
        slip_plane, line_direction, supercell=(6, 4, 1), boundary='single',
        core_positions=None, stiffness_basis='input_cartesian', core_radius=None,
        vacuum=10., min_distance=.5, image_range=2, max_image_range=16,
        convergence_tol=1e-4, max_index=8, max_atoms=20000,
    ) -> Dict[str, Any]:
        """Function: Build a straight anisotropic Stroh initial structure and report.
        Args: Stiffness is 6x6 engineering Voigt xx,yy,zz,yz,xz,xy in GPa;
            its declared basis is input_cartesian or orthonormal dislocation_frame.
        Returns: Structure and explicit material, field and independent check evidence.
        Usage: StructureModels.build_stroh_dislocation_with_report(bulk,
            stiffness_matrix=C, burgers_direction=[0,0,1], slip_plane=[0,1,0],
            line_direction=[0,0,1]).
        """
        return resolve_operation('models.build_stroh_dislocation_with_report')(
            structure,stiffness_matrix=stiffness_matrix,burgers_direction=burgers_direction,
            burgers_scale=burgers_scale,slip_plane=slip_plane,line_direction=line_direction,
            supercell=supercell,boundary=boundary,core_positions=core_positions,
            stiffness_basis=stiffness_basis,core_radius=core_radius,vacuum=vacuum,
            min_distance=min_distance,image_range=image_range,max_image_range=max_image_range,
            convergence_tol=convergence_tol,max_index=max_index,max_atoms=max_atoms)

    @staticmethod
    def search_stroh_dislocation_core_candidates_with_report(
        structure, *, stiffness_matrix, burgers_direction, burgers_scale=(1, 1),
        slip_plane, line_direction, supercell=(6, 4, 1), boundary='dipole',
        stiffness_basis='input_cartesian', core_grid=(4, 4), pair_separation=(.5, 0.),
        core_radius=None, vacuum=10., min_distance=.5, image_range=2,
        max_image_range=16, convergence_tol=1e-4, max_index=8, max_atoms=20000,
        max_trials=256, max_candidates=5,
    ) -> Dict[str, Any]:
        """Function: Search finite Stroh core configurations with existing budgets.
        Args: Material inputs follow the Stroh builder; grid and limits bound work.
        Returns: Candidate structures/reports and exact search completeness/rejections.
        Usage: StructureModels.search_stroh_dislocation_core_candidates_with_report(
            bulk,stiffness_matrix=C,burgers_direction=[0,0,1],
            slip_plane=[0,1,0],line_direction=[0,0,1]).
        """
        return resolve_operation('models.search_stroh_dislocation_core_candidates_with_report')(
            structure,stiffness_matrix=stiffness_matrix,burgers_direction=burgers_direction,
            burgers_scale=burgers_scale,slip_plane=slip_plane,line_direction=line_direction,
            supercell=supercell,boundary=boundary,stiffness_basis=stiffness_basis,
            core_grid=core_grid,pair_separation=pair_separation,core_radius=core_radius,
            vacuum=vacuum,min_distance=min_distance,image_range=image_range,
            max_image_range=max_image_range,convergence_tol=convergence_tol,
            max_index=max_index,max_atoms=max_atoms,max_trials=max_trials,max_candidates=max_candidates)

    @staticmethod
    def build_straight_dislocation_with_report(
        structure, *, burgers_direction, burgers_scale=(1, 1),
        slip_plane, line_direction, supercell=(6, 4, 1),
        boundary="single", core_positions=None, poisson_ratio=0.30,
        core_radius=None, vacuum=10.0, min_distance=0.5, image_range=2,
        max_image_range=16, convergence_tol=1e-4, max_index=8, max_atoms=20000,
    ) -> Dict[str, Any]:
        """Function: Build a validated isotropic straight dislocation and report.
        Args: Indices use the supplied row lattice; Burgers scale is signed p/q.
            Single mode is transverse-open; dipole uses a fixed periodic cell.
        Returns: New Structure and numerical, topology and boundary diagnostics.
        Usage: StructureModels.build_straight_dislocation_with_report(bulk,
            burgers_direction=[1,1,1], burgers_scale=(1,2),
            slip_plane=[1,-1,0], line_direction=[1,1,1], boundary='dipole').
        """
        return resolve_operation("models.build_straight_dislocation_with_report")(
            structure, burgers_direction=burgers_direction, burgers_scale=burgers_scale,
            slip_plane=slip_plane, line_direction=line_direction, supercell=supercell,
            boundary=boundary, core_positions=core_positions, poisson_ratio=poisson_ratio,
            core_radius=core_radius, vacuum=vacuum, min_distance=min_distance,
            image_range=image_range, max_image_range=max_image_range,
            convergence_tol=convergence_tol, max_index=max_index, max_atoms=max_atoms)

    @staticmethod
    def search_dislocation_core_candidates_with_report(
        structure, *, burgers_direction, burgers_scale=(1, 1),
        slip_plane, line_direction, supercell=(6, 4, 1), boundary="dipole",
        core_grid=(4, 4), pair_separation=(0.5, 0.0), poisson_ratio=0.30,
        core_radius=None, vacuum=10.0, min_distance=0.5, image_range=2,
        max_image_range=16, convergence_tol=1e-4, max_index=8, max_atoms=20000,
        max_trials=256, max_candidates=5,
    ) -> Dict[str, Any]:
        """Function: Search a finite core grid without energy or stability claims.
        Args: Physical parameters follow the single builder; limits bound all trials.
        Returns: Candidates, rejected-reason counts and search completeness.
        Usage: StructureModels.search_dislocation_core_candidates_with_report(bulk,
            burgers_direction=[1,1,1], burgers_scale=(1,2),
            slip_plane=[1,-1,0], line_direction=[1,1,1], max_candidates=5).
        """
        return resolve_operation("models.search_dislocation_core_candidates_with_report")(
            structure, burgers_direction=burgers_direction, burgers_scale=burgers_scale,
            slip_plane=slip_plane, line_direction=line_direction, supercell=supercell,
            boundary=boundary, core_grid=core_grid, pair_separation=pair_separation,
            poisson_ratio=poisson_ratio, core_radius=core_radius, vacuum=vacuum,
            min_distance=min_distance, image_range=image_range,
            max_image_range=max_image_range, convergence_tol=convergence_tol,
            max_index=max_index, max_atoms=max_atoms, max_trials=max_trials,
            max_candidates=max_candidates)

    @staticmethod
    def generate_adsorption_configurations(
        structure, adsorbate, number=1, coverage=None, target_sites=None,
        height=1.8, orientations=None, min_distance=1.5, max_candidates=5,
        max_trials=5000, symprec=1e-3,
    ) -> List[Dict[str, Any]]:
        """Function: Generate bounded multi-site molecular adsorption candidates.
        Args: structure/adsorbate are preserved; coverage is a fraction of eligible sites.
        Returns: Candidate records with actual occupancy, geometry and search limits.
        Usage: StructureModels.generate_adsorption_configurations(slab, co, number=2).
        """
        return resolve_operation("models.generate_adsorption_configurations")(
            structure, adsorbate, number, coverage, target_sites, height,
            orientations, min_distance, max_candidates, max_trials, symprec)

    @staticmethod
    def generate_defect_configurations(
        structure, defect_type='vacancy', target_species=None, dopant_species=None,
        number=1, atomic_percent=None, supercell=(1, 1, 1), min_separation=0.,
        max_candidates=5, max_trials=10000, symprec=1e-3,
    ) -> List[Dict[str, Any]]:
        """Function: Enumerate multiple vacancies or substitutions in a finite cell.
        Args: atomic_percent uses eligible host sites after supercell replication.
        Returns: Candidate records preserving properties, identity and finite search reports.
        Usage: StructureModels.generate_defect_configurations(bulk, number=2).
        """
        return resolve_operation("models.generate_defect_configurations")(
            structure, defect_type, target_species, dopant_species, number,
            atomic_percent, supercell, min_separation, max_candidates, max_trials, symprec)

    @staticmethod
    def generate_defect_complexes(
        structure, mode='frenkel', species_a=None, species_b=None, dopant_species=None,
        supercell=(1, 1, 1), separation_min=0., separation_max=None,
        interstitial_min_distance=1., interstitial_frac_positions=None,
        interstitial_grid=(4, 4, 4), max_candidates=5, max_trials=10000, symprec=1e-3,
    ) -> List[Dict[str, Any]]:
        """Function: Generate bounded Frenkel, antisite-pair or dopant-vacancy complexes.
        Args: Separation is in angstrom with 3D PBC; interstitial positions use expanded-cell fractions.
        Returns: Candidate records with preserved atom fields, pair identities and limits.
        Usage: StructureModels.generate_defect_complexes(bulk, mode='antisite_pair').
        """
        return resolve_operation("models.generate_defect_complexes")(
            structure, mode, species_a, species_b, dopant_species, supercell,
            separation_min, separation_max, interstitial_min_distance,
            interstitial_frac_positions, interstitial_grid, max_candidates, max_trials, symprec)

    @staticmethod
    def screen_substrates(
        structure, substrates, max_miller=1, film_millers=None, substrate_millers=None,
        film_layers=2, substrate_layers=2, gap=2., vacuum=15., max_area=100.,
        length_tolerance=.03, angle_tolerance=.01, max_matches=5,
        max_candidates=5, max_plane_pairs=512, symprec=1e-3,
    ) -> List[Dict[str, Any]]:
        """Function: Screen multiple substrates and inequivalent signed Miller faces.
        Args: structure is film bulk; substrates are bulk Structures; tolerances are relative.
        Returns: Bounded coherent records with substrate/face provenance and truncation reports.
        Usage: StructureModels.screen_substrates(film, [substrate], max_miller=1).
        """
        return resolve_operation("models.screen_substrates")(
            structure, substrates, max_miller, film_millers, substrate_millers,
            film_layers, substrate_layers, gap, vacuum, max_area,
            length_tolerance, angle_tolerance, max_matches, max_candidates, max_plane_pairs, symprec)

    @staticmethod
    def create_wulff_particle(
        structure, miller_indices, surface_energies, size=15., vacuum=10.,
        max_atoms=20000, symprec=1e-3,
    ) -> List[Dict[str, Any]]:
        """Function: Construct a finite Wulff particle from supplied facet energies.
        Args: Miller planes refer to the input basis; size is the maximum support distance in angstrom.
        Returns: One candidate with geometry, facet report and atom-image provenance, or empty.
        Usage: StructureModels.create_wulff_particle(bulk, [[1,0,0]], [1.], size=10.).
        """
        return resolve_operation("models.create_wulff_particle")(
            structure, miller_indices, surface_energies, size, vacuum, max_atoms, symprec)

    @staticmethod
    def identify_surface_sites(
        structure: "Structure", surface_selection: str = "height",
        surface_side: str = "top", surface_layers=None,
        layer_tolerance: float = 0.2, surface_z_tol: float = 0.5,
        reference_bulk=None, neighbor_scale: float = 1.2,
        undercoord_threshold: float = 0.1,
    ) -> Dict[str, Any]:
        """Identify exposed atoms and optionally filter by physical atomic layer."""
        return resolve_operation("models.identify_surface_sites")(
            structure, surface_selection, surface_side, surface_layers,
            layer_tolerance, surface_z_tol, reference_bulk, neighbor_scale,
            undercoord_threshold,
        )

    @staticmethod
    def enumerate_non_cubic_grain_boundary_orientations(
        structure: "Structure", axis, plane, min_sigma=2, max_sigma=49,
        max_index=1000, max_denominator=128, max_orientations=100,
    ) -> Dict[str, Any]:
        """Find bounded physical-Sigma orientations for a fixed axis and plane."""
        return resolve_operation("models.enumerate_non_cubic_grain_boundary_orientations")(
            structure, axis, plane, min_sigma, max_sigma, max_index, max_denominator, max_orientations,
        )

    @staticmethod
    def search_non_cubic_grain_boundary_candidates(
        structure: "Structure", axis, angle, plane, shifts=((0.0, 0.0),),
        terminations=((0.0, 0.0),), gaps=(0.0,), n_layers=2, vacuum=0.0,
        merge_tol=0.5, preserve_composition=True, max_candidates=100, max_index=1000,
        bulk_cutoff=None,
    ) -> List[Dict[str, Any]]:
        """Search microscopic candidates using the source's actual lattice metric."""
        return resolve_operation("models.search_non_cubic_grain_boundary_candidates")(
            structure, axis, angle, plane, shifts, terminations, gaps, n_layers,
            vacuum, merge_tol, preserve_composition, max_candidates, max_index, bulk_cutoff,
        )

    @staticmethod
    def search_non_cubic_grain_boundary_candidates_with_report(
        structure: "Structure", axis, angle, plane, shifts=((0.0, 0.0),),
        terminations=((0.0, 0.0),), gaps=(0.0,), n_layers=2, vacuum=0.0,
        merge_tol=0.5, preserve_composition=True, max_candidates=100, max_index=1000,
        bulk_cutoff=None,
    ) -> Dict[str, Any]:
        """Keep rejected trials and search limits even when no candidates survive."""
        return resolve_operation("models.search_non_cubic_grain_boundary_candidates_with_report")(
            structure, axis, angle, plane, shifts, terminations, gaps, n_layers,
            vacuum, merge_tol, preserve_composition, max_candidates, max_index, bulk_cutoff,
        )

    @staticmethod
    def create_non_cubic_grain_boundary(
        structure: "Structure", axis, angle, plane, n_layers=2, gap=0.0,
        vacuum=0.0, merge_tol=0.5, max_index=1000,
    ) -> "Structure":
        """Construct a commensurate bicrystal without changing the source metric."""
        return resolve_operation("models.create_non_cubic_grain_boundary")(
            structure, axis, angle, plane, n_layers, gap, vacuum, merge_tol, max_index
        )

    @staticmethod
    def create_oriented_grain_boundary(
        structure: "Structure", axis, angle, plane, n_layers=2, gap=0.0,
        vacuum=0.0, merge_tol=0.5, max_search=20,
    ) -> "Structure":
        """Construct a commensurate cubic bicrystal from explicit orientation."""
        return resolve_operation("models.create_oriented_grain_boundary")(
            structure, axis, angle, plane, n_layers, gap, vacuum, merge_tol, max_search
        )

    @staticmethod
    def search_grain_boundary_candidates(
        structure: "Structure", axis, angle, plane, shifts=((0.0, 0.0),),
        terminations=((0.0, 0.0),), gaps=(0.0,), n_layers=2, vacuum=0.0,
        merge_tol=0.5, preserve_composition=True, max_candidates=100, max_search=20,
    ) -> List[Dict[str, Any]]:
        """Search finite microscopic arrangements without changing old GB returns."""
        return resolve_operation("models.search_grain_boundary_candidates")(
            structure, axis, angle, plane, shifts, terminations, gaps, n_layers,
            vacuum, merge_tol, preserve_composition, max_candidates, max_search,
        )

    @staticmethod
    def create_coherent_interfaces(
        substrate: "Structure", film: "Structure", substrate_miller, film_miller,
        substrate_layers=2, film_layers=2, gap=2.0, vacuum=15.0, max_area=100.0,
        length_tolerance=0.03, angle_tolerance=0.01, max_matches=20,
        max_candidates=100, strain_policy='film',
    ) -> List[Dict[str, Any]]:
        """Build termination-resolved bulk interfaces through a separate workflow."""
        return resolve_operation("models.create_coherent_interfaces")(
            substrate, film, substrate_miller, film_miller, substrate_layers,
            film_layers, gap, vacuum, max_area, length_tolerance, angle_tolerance,
            max_matches, max_candidates, strain_policy,
        )

    @staticmethod
    def match_structures(
        structure: "Structure", other: "Structure",
        lattice_tolerance: float = 1e-5, site_tolerance: float = 1e-3,
    ) -> Dict[str, Any]:
        """Compare reduced compositions and verify input-cell or explicit common-cell mappings."""
        return resolve_operation("models.match_structures")(
            structure, other, lattice_tolerance, site_tolerance
        )

    @staticmethod
    def _pbc_distance_2d(p1: np.ndarray, p2: np.ndarray, cell_xy: np.ndarray) -> float:
        """Function: Calculate an exact in-plane periodic distance by QR sphere
            decoding.

        Args:
            p1 (np.ndarray): First in-plane Cartesian point.
            p2 (np.ndarray): Second in-plane Cartesian point.
            cell_xy (np.ndarray): Independent 2x2 row lattice matrix spanning the
                projected periodic surface.

        Returns:
            float: Closest in-plane image distance in Angstroms.

        Usage:
            result = StructureModels._pbc_distance_2d(p1, p2, cell_xy)
        """
        return resolve_operation("models._pbc_distance_2d")(p1, p2, cell_xy)

    @classmethod
    def _find_unique_site_indices(
        cls, structure: Structure, symprec: float
    ) -> List[int]:
        """Function: Select one source atom from each decorated space-group site orbit.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            symprec (float): Cartesian tolerance in Angstroms for decorated symmetry
                operations.

        Returns:
            list[int]: Representative source atom indices.

        Usage:
            result = StructureModels._find_unique_site_indices(structure, symprec)
        """
        return resolve_operation("models._find_unique_site_indices").__func__(
            cls, structure, symprec
        )

    @staticmethod
    def _internal_make_supercell(structure: Structure, scaling: List[int]) -> Structure:
        """Function: Replicate a diagonal supercell and every indexed site property.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            scaling (List[int]): Three positive integer replication factors.

        Returns:
            Structure: New geometry with synchronized source site properties.

        Usage:
            result = StructureModels._internal_make_supercell(structure, scaling)
        """
        return resolve_operation("models._internal_make_supercell")(structure, scaling)

    @staticmethod
    def _get_gcd_of_rows(arr: np.ndarray) -> np.ndarray:
        """Function: Calculate the nonnegative greatest common divisor of each integer
            row.

        Args:
            arr (np.ndarray): Integer matrix whose row-wise greatest common divisors are
                requested.

        Returns:
            numpy.ndarray: Integer greatest common divisor for each row.

        Usage:
            result = StructureModels._get_gcd_of_rows(arr)
        """
        return resolve_operation("models._get_gcd_of_rows")(arr)

    @staticmethod
    def _stack_layers_robust(
        struct_bottom: "Structure",
        struct_top: "Structure",
        interlayer_gap: float,
        vacuum: float,
        center_z: bool,
    ) -> "Structure":
        """Function: Unwrap layers at their largest vacuum gaps and stack along the ab
            normal.

        Args:
            struct_bottom (Structure): Bottom slab defining the common in-plane lattice
                and surface normal.
            struct_top (Structure): Top slab sharing the bottom slab in-plane lattice.
            interlayer_gap (float): Nearest-plane separation in Angstroms between
                stacked layers.
            vacuum (float): Vacuum padding in Angstroms along nonperiodic bounding
                directions.
            center_z (bool): Center the assembled slab within its normal-direction
                vacuum box.

        Returns:
            Structure: New geometry with synchronized source site properties.

        Usage:
            result = StructureModels._stack_layers_robust(struct_bottom, struct_top,
                interlayer_gap, vacuum, center_z)
        """
        return resolve_operation("models._stack_layers_robust")(
            struct_bottom, struct_top, interlayer_gap, vacuum, center_z
        )

    @staticmethod
    def create_trajectory_overlay(
        structures: List[Union["Structure", Dict[str, Any]]],
        threshold: float = 0.5,
        reference_index: int = 0,
    ) -> "Structure":
        """Function: Overlay physical Cartesian frame positions using reference-cell
            images.

        Args:
            structures (List[Union['Structure', Dict[str, Any]]]): Ordered Structure
                frames or result dictionaries containing a structure.
            threshold (float): Minimum Cartesian displacement in Angstroms required to
                retain every frame position.
            reference_index (int): Frame used as the periodic image and stationary-site
                reference.

        Returns:
            Structure: New geometry with synchronized source site properties.

        Usage:
            result = StructureModels.create_trajectory_overlay(structures, threshold,
                reference_index)
        """
        return resolve_operation("models.create_trajectory_overlay")(
            structures, threshold, reference_index
        )

    @staticmethod
    def carve_geometry(
        bulk_structure: "Structure",
        radius: float,
        shape: str = "sphere",
        inverse: bool = False,
        angle_deg: float = 180.0,
        axis: Union[str, List[int]] = "z",
        vacuum: float = 15.0,
        center: Optional[List[float]] = None,
        coord_type: str = "fractional",
        use_conventional: bool = False,
        **kwargs,
    ) -> "Structure":
        """Function: Select complete lattice images inside a solid or remove a periodic
            void.

        Args:
            bulk_structure (Structure): Bulk crystal providing the lattice and atomic
                basis.
            radius (float): Shape radius or half-space support distance in Angstroms.
            shape (str): Supported geometric solid or wire cross-section name.
            inverse (bool): Remove periodic images inside the solid instead of
                extracting an isolated cluster.
            angle_deg (float): Cone half-opening angle in degrees; hemisphere uses 90
                degrees.
            axis (Union[str, List[int]]): Crystallographic direct direction [uvw], or a
                named lattice axis where supported.
            vacuum (float): Vacuum padding in Angstroms along nonperiodic bounding
                directions.
            center (Optional[List[float]]): Optional carving center in the coordinate
                system selected by coord_type.
            coord_type (str): Coordinate interpretation: fractional/direct or Cartesian.
            use_conventional (bool): Standardize the input cell to its conventional
                representation first.
            kwargs (Any): Additional supported options, including seed, core_radius, or
                image_range where applicable.

        Returns:
            Structure: New geometry with synchronized source site properties.

        Usage:
            result = StructureModels.carve_geometry(bulk_structure, radius, shape,
                inverse, angle_deg, axis, vacuum, center, coord_type, use_conventional)
        """
        return resolve_operation("models.carve_geometry")(
            bulk_structure,
            radius,
            shape,
            inverse,
            angle_deg,
            axis,
            vacuum,
            center,
            coord_type,
            use_conventional,
            **kwargs,
        )

    @staticmethod
    def _get_geometry_mask(
        coords: np.ndarray,
        radius: float,
        shape: str,
        angle_deg: float,
        axis_vec: np.ndarray,
    ) -> np.ndarray:
        """Function: Evaluate the half-space or radial inequalities defining a solid.

        Args:
            coords (np.ndarray): Centered Cartesian points to test against a geometric
                mask.
            radius (float): Shape radius or half-space support distance in Angstroms.
            shape (str): Supported geometric solid or wire cross-section name.
            angle_deg (float): Cone half-opening angle in degrees; hemisphere uses 90
                degrees.
            axis_vec (np.ndarray): Normalized Cartesian principal direction of the
                solid.

        Returns:
            numpy.ndarray: Boolean inclusion mask for the input points.

        Usage:
            result = StructureModels._get_geometry_mask(coords, radius, shape,
                angle_deg, axis_vec)
        """
        return resolve_operation("models._get_geometry_mask")(
            coords, radius, shape, angle_deg, axis_vec
        )

    @staticmethod
    def create_nanotube(
        sheet_structure: Structure,
        n: int,
        m: int,
        vacuum: float = 15.0,
        repetitions: int = 1,
        roll_angle: float = 360.0,
        roll_direction: str = "clockwise",
        layer_spacing: float = 3.4,
        radius: Optional[float] = None,
        **kwargs,
    ) -> Structure:
        """Function: Roll a periodic sheet into a closed tube, open arc, or spiral
            scroll.

        Args:
            sheet_structure (Structure): Sheet whose first two lattice vectors span the
                rolling or strip plane.
            n (int): First chiral/width coefficient multiplying lattice vector a.
            m (int): Second chiral/width coefficient multiplying lattice vector b.
            vacuum (float): Vacuum padding in Angstroms along nonperiodic bounding
                directions.
            repetitions (int): Positive integer axial repetitions for tubes or
                transverse strip repetitions.
            roll_angle (float): Rolling angle in degrees; values above 360 produce a
                spiral scroll.
            roll_direction (str): Clockwise or anticlockwise angular orientation.
            layer_spacing (float): Radial pitch per complete scroll turn in Angstroms.
            radius (Optional[float]): Shape radius or half-space support distance in
                Angstroms.
            kwargs (Any): Additional supported options, including seed, core_radius, or
                image_range where applicable.

        Returns:
            Structure: New geometry with synchronized source site properties.

        Usage:
            result = StructureModels.create_nanotube(sheet_structure, n, m, vacuum,
                repetitions, roll_angle, roll_direction, layer_spacing, radius)
        """
        return resolve_operation("models.create_nanotube")(
            sheet_structure,
            n,
            m,
            vacuum,
            repetitions,
            roll_angle,
            roll_direction,
            layer_spacing,
            radius,
            **kwargs,
        )

    @staticmethod
    def create_nanoribbon(
        sheet_structure: Structure,
        n: int,
        m: int,
        repetitions: int = 1,
        vacuum: float = 15.0,
        **kwargs,
    ) -> Structure:
        """Function: Extract a finite-width sheet strip with one commensurate periodic
            axis.

        Args:
            sheet_structure (Structure): Sheet whose first two lattice vectors span the
                rolling or strip plane.
            n (int): First chiral/width coefficient multiplying lattice vector a.
            m (int): Second chiral/width coefficient multiplying lattice vector b.
            repetitions (int): Positive integer axial repetitions for tubes or
                transverse strip repetitions.
            vacuum (float): Vacuum padding in Angstroms along nonperiodic bounding
                directions.
            kwargs (Any): Additional supported options, including seed, core_radius, or
                image_range where applicable.

        Returns:
            Structure: New geometry with synchronized source site properties.

        Usage:
            result = StructureModels.create_nanoribbon(sheet_structure, n, m,
                repetitions, vacuum)
        """
        return resolve_operation("models.create_nanoribbon")(
            sheet_structure, n, m, repetitions, vacuum, **kwargs
        )

    @staticmethod
    def create_nanowire(
        bulk_structure: "Structure",
        radius: float,
        shape: str = "circle",
        axis: str = "z",
        vacuum: float = 15.0,
        center: Optional[List[float]] = None,
        coord_type: str = "fractional",
        use_conventional: bool = False,
    ) -> "Structure":
        """Function: Project onto a wire-normal plane before cutting an image-complete
            cross-section.

        Args:
            bulk_structure (Structure): Bulk crystal providing the lattice and atomic
                basis.
            radius (float): Shape radius or half-space support distance in Angstroms.
            shape (str): Supported geometric solid or wire cross-section name.
            axis (str): Crystallographic direct direction [uvw], or a named lattice axis
                where supported.
            vacuum (float): Vacuum padding in Angstroms along nonperiodic bounding
                directions.
            center (Optional[List[float]]): Optional carving center in the coordinate
                system selected by coord_type.
            coord_type (str): Coordinate interpretation: fractional/direct or Cartesian.
            use_conventional (bool): Standardize the input cell to its conventional
                representation first.

        Returns:
            Structure: New geometry with synchronized source site properties.

        Usage:
            result = StructureModels.create_nanowire(bulk_structure, radius, shape,
                axis, vacuum, center, coord_type, use_conventional)
        """
        return resolve_operation("models.create_nanowire")(
            bulk_structure,
            radius,
            shape,
            axis,
            vacuum,
            center,
            coord_type,
            use_conventional,
        )

    @staticmethod
    def _find_basis_transform(target_c: np.ndarray) -> np.ndarray:
        """Function: Construct independent integer basis directions containing a
            requested axis.

        Args:
            target_c (np.ndarray): Nonzero integer lattice direction chosen as the final
                c axis.

        Returns:
            numpy.ndarray: Integer basis transformation with the requested final axis.

        Usage:
            result = StructureModels._find_basis_transform(target_c)
        """
        return resolve_operation("models._find_basis_transform")(target_c)

    @staticmethod
    def create_heterostructure(
        substrate: "Structure",
        layer: "Structure",
        max_mismatch: float = 5.0,
        min_atoms: int = 1,
        max_atoms: int = 200,
        min_angle: float = 0.0,
        max_angle: float = 180.0,
        vacuum: float = 15.0,
        interlayer_gap: float = 3.3,
        n_max: int = 5,
        center_z: bool = True,
        deduplicate: bool = True,
    ) -> List[Dict[str, Any]]:
        """Function: Search commensurate layer cells, strain the upper layer, and stack
            them.

        Args:
            substrate (Structure): Reference substrate whose in-plane supercell defines
                the target lattice.
            layer (Structure): Upper layer to match and strain onto the reference
                substrate.
            max_mismatch (float): Maximum permitted in-plane matching mismatch in
                percent.
            min_atoms (int): Minimum total number of atoms in a returned candidate cell.
            max_atoms (int): Maximum total number of atoms in a returned candidate cell.
            min_angle (float): Minimum candidate in-plane or twist angle in degrees.
            max_angle (float): Maximum candidate in-plane or twist angle in degrees.
            vacuum (float): Vacuum padding in Angstroms along nonperiodic bounding
                directions.
            interlayer_gap (float): Nearest-plane separation in Angstroms between
                stacked layers.
            n_max (int): Finite integer search bound for layer matching matrices.
            center_z (bool): Center the assembled slab within its normal-direction
                vacuum box.

        Returns:
            list[dict]: Generated structures with construction metadata.

        Usage:
            result = StructureModels.create_heterostructure(substrate, layer,
                max_mismatch, min_atoms, max_atoms, min_angle, max_angle, vacuum,
                interlayer_gap, n_max, center_z)
        """
        return resolve_operation("models.create_heterostructure")(
            substrate,
            layer,
            max_mismatch,
            min_atoms,
            max_atoms,
            min_angle,
            max_angle,
            vacuum,
            interlayer_gap,
            n_max,
            center_z,
            deduplicate,
        )

    @classmethod
    def create_moire_superlattice(
        cls,
        layer1: "Structure",
        layer2: "Structure",
        max_mismatch: float = 1.0,
        min_atoms: int = 1,
        max_atoms: int = 2000,
        min_angle: float = 0.0,
        max_angle: float = 60.0,
        vacuum: float = 20.0,
        interlayer_gap: float = 3.0,
        n_max: int = 40,
        center_z: bool = True,
        deduplicate: bool = True,
    ) -> List[Dict[str, Any]]:
        """Function: Search commensurate two-dimensional twist cells and stack the matched
            layers.

        Args:
            layer1 (Structure): Reference hexagonal layer.
            layer2 (Structure): Second hexagonal layer to rotate and strain.
            max_mismatch (float): Maximum permitted in-plane matching mismatch in
                percent.
            min_atoms (int): Minimum total number of atoms in a returned candidate cell.
            max_atoms (int): Maximum total number of atoms in a returned candidate cell.
            min_angle (float): Minimum candidate in-plane or twist angle in degrees.
            max_angle (float): Maximum candidate in-plane or twist angle in degrees.
            vacuum (float): Vacuum padding in Angstroms along nonperiodic bounding
                directions.
            interlayer_gap (float): Nearest-plane separation in Angstroms between
                stacked layers.
            n_max (int): Finite integer search bound for layer matching matrices.
            center_z (bool): Center the assembled slab within its normal-direction
                vacuum box.

            deduplicate (bool): Keep the smallest equivalent generated model by default.

        Returns:
            list[dict]: Generated structures with construction metadata.

        Usage:
            result = StructureModels.create_moire_superlattice(layer1, layer2,
                max_mismatch, min_atoms, max_atoms, min_angle, max_angle, vacuum,
                interlayer_gap, n_max, center_z)

        Notes:
            The bottom-cell shape is preserved; physical angles are not folded.
            The default top-layer deformation is rotation and uniform scaling.
        """
        return resolve_operation("models.create_moire_superlattice")(
            layer1,
            layer2,
            max_mismatch,
            min_atoms,
            max_atoms,
            min_angle,
            max_angle,
            vacuum,
            interlayer_gap,
            n_max,
            center_z,
            deduplicate,
        )

    @staticmethod
    def find_orthogonal_supercells(
        structure: "Structure",
        min_atoms: int = 1,
        max_atoms: int = 200,
        angle_tolerance: float = 5.0,
        max_strain: float = 0.05,
        target_shape: str = "cubic",
        deduplicate: bool = True,
    ) -> List[Dict[str, Any]]:
        """Function: Search a bounded integer grid including nonprimitive axes for
            orthogonal cells.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            min_atoms (int): Minimum total number of atoms in a returned candidate cell.
            max_atoms (int): Maximum total number of atoms in a returned candidate cell.
            angle_tolerance (float): Maximum deviation from a right angle in degrees.
            max_strain (float): Maximum permitted principal stretch deviation from unity
                after orthogonalization.
            target_shape (str): Candidate ranking preference, cubic or unrestricted.

        Returns:
            list[dict]: Generated structures with construction metadata.

        Usage:
            result = StructureModels.find_orthogonal_supercells(structure, min_atoms,
                max_atoms, angle_tolerance, max_strain, target_shape)

        Notes:
            This is a bounded search, not a proof that an arbitrary lattice has no
            commensurate orthogonal cell outside the searched integer range.
        """
        return resolve_operation("models.find_orthogonal_supercells")(
            structure, min_atoms, max_atoms, angle_tolerance, max_strain, target_shape, deduplicate
        )

    @staticmethod
    def create_liquid_box(structure: Structure, solvent_molecule: Structure, concentration=1.0,
                          concentration_unit='g/cm3', box_lengths=(20.,20.,20.), solute_molecule=None,
                          solute_amount=0, solute_unit='number', min_distance=1.5, seed=42,
                          total_molecules=None) -> Dict[str, Any]:
        """Function: Build a specified or automatically sized liquid box.

        Args:
            structure: Ignored host retained for the common builder contract.
            solvent_molecule, solute_molecule: Rigid molecular templates.
            concentration, concentration_unit: Density or legacy solvent molarity.
            box_lengths: Manual box lengths in angstrom.
            solute_amount, solute_unit: Number, mol/L, or mol% with mass density.
            min_distance, seed: Exclusion distance and random seed.
            total_molecules: Optional exact count for a cubic mol% density box.
        Returns:
            Dictionary containing the complete structure and packing report.
        Usage:
            StructureModels.create_liquid_box(None, water, solute_unit='mol%', total_molecules=300).
        """
        return resolve_operation('models.create_liquid_box')(structure,solvent_molecule,concentration,
            concentration_unit,box_lengths,solute_molecule,solute_amount,solute_unit,min_distance,seed,total_molecules)

    @staticmethod
    def add_liquid_layer(structure: Structure, solvent_molecule: Structure, region_height=10., gap=2.,
                         vacuum=10., concentration=1., concentration_unit='g/cm3', solute_molecule=None,
                         solute_amount=0, solute_unit='number', min_distance=1.5, seed=42) -> Dict[str, Any]:
        """Build a finite-thickness pure-liquid or solution layer over a fixed slab."""
        return resolve_operation('models.add_liquid_layer')(structure,solvent_molecule,region_height,gap,
            vacuum,concentration,concentration_unit,solute_molecule,solute_amount,solute_unit,min_distance,seed)

    @staticmethod
    def add_solute(structure: Structure, solute_molecule: Structure, amount=1, amount_unit='number',
                    mode='keep', liquid_region=None, min_distance=1.5, seed=42) -> Dict[str, Any]:
        """Insert solute into an existing liquid; optionally replace complete solvent molecules."""
        return resolve_operation('models.add_solute')(structure,solute_molecule,amount,amount_unit,
            mode,liquid_region,min_distance,seed)

    @staticmethod
    def pack_molecules(
        structure: Structure,
        solvent_molecule: Structure,
        region: str = 'surface',
        concentration: float = 1.0,
        concentration_unit: str = 'g/cm3',
        region_height: float = 10.0,
        box_lengths=None,
        min_distance: float = 2.0,
        seed: int = 42,
        validate: bool = True,
    ) -> Dict[str, Any]:
        """Pack a finite-height surface layer or independent periodic box, with a concentration report."""
        return resolve_operation("models.pack_molecules")(
            structure, solvent_molecule, region, concentration, concentration_unit,
            region_height, box_lengths, min_distance, seed, validate,
        )

    @staticmethod
    def add_explicit_solvent(
        surface: Structure,
        solvent_molecule: Structure,
        density: float = 1.0,
        region_height: float = 10.0,
        min_distance: float = 2.0,
        seed: int = 42,
        validate: bool = True,
    ) -> Structure:
        """Function: Pack rigid solvent molecules at a specified density with exact in-
            plane exclusion.

        Args:
            surface (Structure): Substrate slab defining the solvent surface normal.
            solvent_molecule (Structure): Rigid solvent geometry in Cartesian Angstrom
                units.
            density (float): Requested nominal density in g/cm^3; a rounded zero
                molecule count returns unchanged geometry.
            region_height (float): Available atom-height interval above the substrate
                in Angstroms; every accepted rigid molecule fits within it.
            min_distance (float): Required intermolecular and molecule-surface
                separation in Angstroms, including nonzero periodic self images.
            seed (int): Optional random seed for reproducible sampling.
            validate (bool): Retained compatibility option; accepted solvent placements
                always satisfy exclusion checks.

        Returns:
            Structure: New geometry with synchronized source site properties.

        Usage:
            result = StructureModels.add_explicit_solvent(surface, solvent_molecule,
                density, region_height, min_distance, seed, validate)
        """
        return resolve_operation("models.add_explicit_solvent")(
            surface,
            solvent_molecule,
            density,
            region_height,
            min_distance,
            seed,
            validate,
        )

    @staticmethod
    def create_neb_path(
        initial_structure: Structure,
        final_structure: Structure,
        n_images: int,
        method: str = "linear",
    ) -> List[Structure]:
        """Function: Interpolate mapped endpoints and optionally relax standard IDPP
            distance targets.

        Args:
            initial_structure (Structure): Initial endpoint, including atom identities
                and site constraints.
            final_structure (Structure): Final endpoint with matching chemical
                composition.
            n_images (int): Number of intermediate images, excluding the two endpoints.
            method (str): Named interpolation, optimization, or site-symmetry algorithm.

        Returns:
            list[dict]: Generated structures with construction metadata.

        Usage:
            result = StructureModels.create_neb_path(initial_structure, final_structure,
                n_images, method)
        """
        return resolve_operation("models.create_neb_path")(
            initial_structure, final_structure, n_images, method
        )

    @staticmethod
    def generate_sqs(
        structure: "Structure",
        composition: Union[Dict[str, float], str],
        scaling: List[int] = [1, 1, 1],
        method: str = "simulated_annealing",
        objective: str = "most_disordered",
        cluster_cutoff: float = 5.0,
        include_triplets: bool = False,
        use_conventional: bool = False,
        temp_start: float = 100.0,
        temp_end: float = 0.01,
        steps: int = 2000,
        **kwargs,
    ) -> "Structure":
        """Function: Optimize composition-preserving occupations using periodic
            pair/triplet symmetry orbits.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            composition (Union[Dict[str, float], str]): Element fractions or proportions
                on the exchangeable sublattice.
            scaling (List[int]): Three positive integer replication factors.
            method (str): 'simulated_annealing', 'monte_carlo', or 'icet' for pair/triplet SQS.
            objective (str): Random-alloy correlation, like-element clustering, or
                unlike-element ordering objective.
            cluster_cutoff (float): Maximum periodic pair/triplet edge length in
                Angstroms.
            include_triplets (bool): Include three-site periodic triangle cluster
                orbits.
            use_conventional (bool): Standardize the input cell to its conventional
                representation first.
            temp_start (float): Initial simulated-annealing temperature in
                objective-score units.
            temp_end (float): Positive final simulated-annealing temperature below
                temp_start.
            steps (int): Number of occupation proposals per annealing temperature or
                random permutations.
            kwargs (Any): Additional supported options, including seed, core_radius, or
                image_range where applicable.

        Returns:
            Structure: New geometry with synchronized source site properties.

        Usage:
            result = StructureModels.generate_sqs(structure, composition, scaling,
                method, objective, cluster_cutoff, include_triplets, use_conventional,
                temp_start, temp_end, steps)
        """
        return resolve_operation("models.generate_sqs")(
            structure,
            composition,
            scaling,
            method,
            objective,
            cluster_cutoff,
            include_triplets,
            use_conventional,
            temp_start,
            temp_end,
            steps,
            **kwargs,
        )

    @staticmethod
    def create_perturbed_dataset(
        structure: "Structure",
        mode: str = "full",
        n_samples: int = 5,
        strain_sigma: float = 0.03,
        displacement_sigma: float = 0.05,
        volume_sigma: float = 0.0,
        min_dist: float = 1.5,
        use_conventional: bool = False,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """Function: Dispatch normal, shear, thermal, volume, or combined structural
            perturbations.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            mode (str): Normal/diagonal, shear, tensor-only strain, thermal
                displacements, volume only, full combined, or random mixing.
            n_samples (int): Number of valid structures to generate.
            strain_sigma (float): Maximum absolute bounded strain component,
                dimensionless.
            displacement_sigma (float): Maximum absolute Cartesian displacement
                component in Angstroms.
            volume_sigma (float): Maximum absolute fractional volume-ratio perturbation.
            min_dist (float): Minimum permitted periodic atomic separation in Angstroms.
            use_conventional (bool): Standardize the input cell to its conventional
                representation first.
            kwargs (Any): Mode aliases perturb_mode/strain_mode and probabilities:
                five nonnegative relative weights for thermal, normal, shear, volume,
                and full modes, defaulting to [4, 1, 1, 2, 2] in random mode.

        Returns:
            list[dict]: Generated structures with construction metadata.

        Usage:
            result = StructureModels.create_perturbed_dataset(structure, mode,
                n_samples, strain_sigma, displacement_sigma, volume_sigma, min_dist,
                use_conventional)
        """
        return resolve_operation("models.create_perturbed_dataset")(
            structure,
            mode,
            n_samples,
            strain_sigma,
            displacement_sigma,
            volume_sigma,
            min_dist,
            use_conventional,
            **kwargs,
        )

    @staticmethod
    def _create_perturbed_dataset_core(
        structure: Structure,
        n_samples: int,
        strain_mode: str,
        strain_sigma: float,
        displacement_sigma: float,
        volume_sigma: float,
        min_dist: float,
        max_attempts: int = 100,
    ) -> List[Structure]:
        """Function: Generate perturbed samples and reject every sample violating the
            distance cutoff.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            n_samples (int): Number of valid structures to generate.
            strain_mode (str): Diagonal, symmetric shear, or full symmetric strain
                sampling mode.
            strain_sigma (float): Maximum absolute bounded strain component,
                dimensionless.
            displacement_sigma (float): Maximum absolute Cartesian displacement
                component in Angstroms.
            volume_sigma (float): Maximum absolute fractional volume-ratio perturbation.
            min_dist (float): Minimum permitted periodic atomic separation in Angstroms.
            max_attempts (int): Maximum proposals per requested valid sample before
                raising ValueError.

        Returns:
            list[dict]: Generated structures with construction metadata.

        Usage:
            result = StructureModels._create_perturbed_dataset_core(structure,
                n_samples, strain_mode, strain_sigma, displacement_sigma, volume_sigma,
                min_dist, max_attempts)
        """
        return resolve_operation("models._create_perturbed_dataset_core")(
            structure,
            n_samples,
            strain_mode,
            strain_sigma,
            displacement_sigma,
            volume_sigma,
            min_dist,
            max_attempts,
        )

    @staticmethod
    def create_normal_strain_dataset(
        structure: "Structure",
        n_samples: int,
        strain_max: float = 0.05,
        min_dist: float = 0.5,
    ) -> List[Dict[str, Any]]:
        """Function: Generate diagonal random strain samples with validated periodic
            separations.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            n_samples (int): Number of valid structures to generate.
            strain_max (float): Maximum absolute dimensionless strain component.
            min_dist (float): Minimum permitted periodic atomic separation in Angstroms.

        Returns:
            list[dict]: Generated structures with construction metadata.

        Usage:
            result = StructureModels.create_normal_strain_dataset(structure, n_samples,
                strain_max, min_dist)
        """
        return resolve_operation("models.create_normal_strain_dataset")(
            structure, n_samples, strain_max, min_dist
        )

    @staticmethod
    def create_shear_strain_dataset(
        structure: "Structure",
        n_samples: int,
        strain_max: float = 0.05,
        min_dist: float = 0.5,
    ) -> List[Dict[str, Any]]:
        """Function: Generate symmetric off-diagonal strains with zero normal strain
            components.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            n_samples (int): Number of valid structures to generate.
            strain_max (float): Maximum absolute dimensionless strain component.
            min_dist (float): Minimum permitted periodic atomic separation in Angstroms.

        Returns:
            list[dict]: Generated structures with construction metadata.

        Usage:
            result = StructureModels.create_shear_strain_dataset(structure, n_samples,
                strain_max, min_dist)
        """
        return resolve_operation("models.create_shear_strain_dataset")(
            structure, n_samples, strain_max, min_dist
        )

    @staticmethod
    def create_thermal_displacement_dataset(
        structure: "Structure",
        n_samples: int,
        displacement_max: float = 0.1,
        min_dist: float = 0.5,
    ) -> List[Dict[str, Any]]:
        """Function: Generate bounded random displacements without changing the lattice.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            n_samples (int): Number of valid structures to generate.
            displacement_max (float): Maximum absolute Cartesian displacement component
                in Angstroms.
            min_dist (float): Minimum permitted periodic atomic separation in Angstroms.

        Returns:
            list[dict]: Generated structures with construction metadata.

        Usage:
            result = StructureModels.create_thermal_displacement_dataset(structure,
                n_samples, displacement_max, min_dist)
        """
        return resolve_operation("models.create_thermal_displacement_dataset")(
            structure, n_samples, displacement_max, min_dist
        )

    @staticmethod
    def create_volume_perturbed_dataset(
        structure: "Structure",
        n_samples: int,
        volume_sigma: float = 0.1,
        displacement_sigma: float = 0.0,
        min_dist: float = 0.5,
    ) -> List[Dict[str, Any]]:
        """Function: Apply random volume ratios through their cube-root length factors.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            n_samples (int): Number of valid structures to generate.
            volume_sigma (float): Maximum absolute fractional volume-ratio perturbation.
            displacement_sigma (float): Maximum absolute Cartesian displacement
                component in Angstroms.
            min_dist (float): Minimum permitted periodic atomic separation in Angstroms.

        Returns:
            list[dict]: Generated structures with construction metadata.

        Usage:
            result = StructureModels.create_volume_perturbed_dataset(structure,
                n_samples, volume_sigma, displacement_sigma, min_dist)
        """
        return resolve_operation("models.create_volume_perturbed_dataset")(
            structure, n_samples, volume_sigma, displacement_sigma, min_dist
        )

    @staticmethod
    def create_fully_perturbed_dataset(
        structure: "Structure",
        n_samples: int,
        strain_mode: str = "full",
        strain_sigma: float = 0.05,
        displacement_sigma: float = 0.1,
        volume_sigma: float = 0.0,
        min_dist: float = 0.5,
    ) -> List[Dict[str, Any]]:
        """Function: Combine lattice strain, volume changes, and bounded atomic
            displacements.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            n_samples (int): Number of valid structures to generate.
            strain_mode (str): Diagonal, symmetric shear, or full symmetric strain
                sampling mode.
            strain_sigma (float): Maximum absolute bounded strain component,
                dimensionless.
            displacement_sigma (float): Maximum absolute Cartesian displacement
                component in Angstroms.
            volume_sigma (float): Maximum absolute fractional volume-ratio perturbation.
            min_dist (float): Minimum permitted periodic atomic separation in Angstroms.

        Returns:
            list[dict]: Generated structures with construction metadata.

        Usage:
            result = StructureModels.create_fully_perturbed_dataset(structure,
                n_samples, strain_mode, strain_sigma, displacement_sigma, volume_sigma,
                min_dist)
        """
        return resolve_operation("models.create_fully_perturbed_dataset")(
            structure,
            n_samples,
            strain_mode,
            strain_sigma,
            displacement_sigma,
            volume_sigma,
            min_dist,
        )

    @staticmethod
    def create_strained_dataset(
        structure: Structure,
        mode: Union[str, List[str]],
        start: float,
        end: float,
        n_steps: int,
        pre_strain: Optional[Union[float, List[float]]] = None,
        use_conventional: bool = False,
    ) -> List[Structure]:
        """Function: Apply baseline strain and a deterministic sequence of tensor
            strains or volume ratios.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            mode (Union[str, List[str]]): Named perturbation, strain, grain-boundary, or
                dislocation construction mode.
            start (float): First dimensionless tensor-strain value, or positive volume
                ratio for volume mode.
            end (float): Last strain value or volume ratio, included when n_steps
                exceeds one.
            n_steps (int): Positive number of deterministic strain samples.
            pre_strain (Optional[Union[float, List[float]]]): Baseline tensor strain:
                isotropic scalar, three diagonal entries, or six Voigt tensor
                components.
            use_conventional (bool): Standardize the input cell to its conventional
                representation first.

        Returns:
            list[dict]: Generated structures with construction metadata.

        Usage:
            result = StructureModels.create_strained_dataset(structure, mode, start,
                end, n_steps, pre_strain, use_conventional)

        Notes:
            Shear values are tensor components epsilon_ij; engineering shear is
            gamma_ij = 2 * epsilon_ij. Volume values are V_new / V_baseline.
        """
        return resolve_operation("models.create_strained_dataset")(
            structure, mode, start, end, n_steps, pre_strain, use_conventional
        )

    @staticmethod
    def add_adsorbate(
        slab_structure: "Structure",
        adsorbate_structure: "Structure",
        height: float,
        position: Sequence[float],
        rotation_angles: Optional[Dict[str, float]] = None,
    ) -> "Structure":
        """Function: Place a rigid adsorbate above the local surface along the ab-plane
            normal.

        Args:
            slab_structure (Structure): Substrate slab whose first two lattice rows
                define the surface plane.
            adsorbate_structure (Structure): Rigid molecular geometry to place on the
                substrate.
            height (float): Adsorption distance in Angstroms above the reference surface
                along its normal.
            position (Sequence[float]): Fractional in-plane adsorption point [u, v].
            rotation_angles (Optional[Dict[str, float]]): Euler angles in degrees about
                the molecular anchor.

        Returns:
            Structure: New geometry with synchronized source site properties.

        Usage:
            result = StructureModels.add_adsorbate(slab_structure, adsorbate_structure,
                height, position, rotation_angles)
        """
        return resolve_operation("models.add_adsorbate")(
            slab_structure, adsorbate_structure, height, position, rotation_angles
        )

    @classmethod
    def find_adsorption_sites(
        cls,
        structure: Structure,
        adsorbate: Union[str, Structure] = "X",
        height: float = 1.8,
        anchor_index: int = 0,
        orientations: Optional[List[List[float]]] = None,
        target_sites: Optional[List[str]] = None,
        symprec: float = 1e-3,
        method: str = "surface",
        site_tolerance: float = 0.1,
        min_surface_dist: float = 0.8,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """Function: Enumerate periodic surface sites and place anchor-selected
            molecular orientations.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            adsorbate (Union[str, Structure]): Element symbol, built-in molecule
                name, or explicit molecular Structure.
            height (float): Adsorption distance in Angstroms above the reference surface
                along its normal.
            anchor_index (int): Molecular anchor convention: zero selects the centroid;
                positive indices are one-based atoms.
            orientations (Optional[List[List[float]]]): Sequence of [x, y, z] Euler
                rotations in degrees in the original Cartesian frame.
            target_sites (Optional[List[str]]): Optional subset of ontop, bridge, and
                hollow site classes.
            symprec (float): Cartesian tolerance in Angstroms for decorated symmetry
                operations.
            method (str): surface or slab symmetry constrained by the full substrate
                and selected top side, or none to disable symmetry reduction.
            site_tolerance (float): Cartesian periodic site-deduplication tolerance in
                Angstroms.
            min_surface_dist (float): Minimum distance in Angstroms to substrate atoms
                and nonzero in-plane images of the adsorbate; zero disables rejection.
            kwargs (Any): Supported geometric options: dedup_tol, coord_tol,
                surface_z_tol and edge_ratio_max. Unknown options raise ValueError.

        Returns:
            list[dict]: Generated structures with construction metadata.

        Usage:
            result = StructureModels.find_adsorption_sites(structure, adsorbate, height,
                anchor_index, orientations, target_sites, symprec, method,
                site_tolerance, min_surface_dist)
        """
        return resolve_operation("models.find_adsorption_sites").__func__(
            cls,
            structure,
            adsorbate,
            height,
            anchor_index,
            orientations,
            target_sites,
            symprec,
            method,
            site_tolerance,
            min_surface_dist,
            **kwargs,
        )

    @staticmethod
    def _transform_adsorbate(
        adsorbate: Structure,
        target_site: np.ndarray,
        anchor_index: int,
        rotation_angles: List[float],
    ) -> Tuple[List[str], np.ndarray]:
        """Function: Rotate a molecule about its chosen anchor and translate that anchor
            to a site.

        Args:
            adsorbate (Structure): Element symbol, built-in molecule name, or
                explicit molecular Structure.
            target_site (np.ndarray): Cartesian adsorption anchor position in Angstroms.
            anchor_index (int): Molecular anchor convention: zero selects the centroid;
                positive indices are one-based atoms.
            rotation_angles (List[float]): Euler angles in degrees about the molecular
                anchor.

        Returns:
            tuple: Element symbols and transformed Cartesian molecular coordinates.

        Usage:
            result = StructureModels._transform_adsorbate(adsorbate, target_site,
                anchor_index, rotation_angles)
        """
        return resolve_operation("models._transform_adsorbate")(
            adsorbate, target_site, anchor_index, rotation_angles
        )

    @classmethod
    def _get_surface_coordinates(
        cls, structure: Structure, z_tol: float
    ) -> Tuple[np.ndarray, float]:
        """Function: Extract the original-frame topmost atoms, including small or flat
            primitive cells.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            z_tol (float): Depth in Angstroms below the highest surface atom to include.

        Returns:
            tuple: Surface Cartesian positions and original-frame maximum z.

        Usage:
            result = StructureModels._get_surface_coordinates(structure, z_tol)
        """
        return resolve_operation("models._get_surface_coordinates").__func__(
            cls, structure, z_tol
        )

    @classmethod
    def _generate_geometric_sites_supercell(
        cls,
        surface_pos: np.ndarray,
        cell_xy: np.ndarray,
        n_extend: int = 3,
        edge_ratio_max: float = 2.0,
    ) -> Dict[str, np.ndarray]:
        """Function: Generate atop, bridge, and triangle-circumcenter sites from
            periodic Delaunay images.

        Args:
            surface_pos (np.ndarray): Cartesian coordinates of the selected surface
                atoms.
            cell_xy (np.ndarray): Independent 2x2 row lattice matrix spanning the
                projected periodic surface.
            n_extend (int): Number of periodic surface images used for Delaunay
                candidate construction.
            edge_ratio_max (float): Maximum accepted ratio of longest to shortest
                Delaunay-triangle edge.

        Returns:
            dict: Periodic ontop, bridge, and hollow candidate arrays.

        Usage:
            result = StructureModels._generate_geometric_sites_supercell(surface_pos,
                cell_xy, n_extend, edge_ratio_max)
        """
        return resolve_operation("models._generate_geometric_sites_supercell").__func__(
            cls, surface_pos, cell_xy, n_extend, edge_ratio_max
        )

    @classmethod
    def _wrap_and_dedup(
        cls, points: np.ndarray, cell_xy: np.ndarray, tol: float = 0.10
    ) -> np.ndarray:
        """Function: Remove duplicate in-plane sites using exact periodic Cartesian
            distances.

        Args:
            points (np.ndarray): In-plane Cartesian candidate points.
            cell_xy (np.ndarray): Independent 2x2 row lattice matrix spanning the
                projected periodic surface.
            tol (float): Cartesian periodic equivalence tolerance in Angstroms.

        Returns:
            numpy.ndarray: Cartesian in-plane points after periodic deduplication.

        Usage:
            result = StructureModels._wrap_and_dedup(points, cell_xy, tol)
        """
        return resolve_operation("models._wrap_and_dedup").__func__(
            cls, points, cell_xy, tol
        )

    @classmethod
    def _get_surface_space_group(
        cls,
        surf_pos: np.ndarray,
        surf_numbers: np.ndarray,
        cell_xy: np.ndarray,
        symprec: float,
        vacuum: float = 20.0,
    ) -> Optional[Dict[str, np.ndarray]]:
        """Function: Find decorated symmetry operations of the projected surface layer.

        Args:
            surf_pos (np.ndarray): Cartesian positions of the decorated surface layer.
            surf_numbers (np.ndarray): Integer atomic numbers corresponding to the
                surface positions.
            cell_xy (np.ndarray): Independent 2x2 row lattice matrix spanning the
                projected periodic surface.
            symprec (float): Cartesian tolerance in Angstroms for decorated symmetry
                operations.
            vacuum (float): Vacuum padding in Angstroms along nonperiodic bounding
                directions.

        Returns:
            dict | None: Fractional surface operations, or no symmetry data.

        Usage:
            result = StructureModels._get_surface_space_group(surf_pos, surf_numbers,
                cell_xy, symprec, vacuum)
        """
        return resolve_operation("models._get_surface_space_group").__func__(
            cls, surf_pos, surf_numbers, cell_xy, symprec, vacuum
        )

    @classmethod
    def _symmetry_reduce_surface_group(
        cls,
        points: np.ndarray,
        sym_ops: Dict[str, np.ndarray],
        cell_xy: np.ndarray,
        tol: float,
    ) -> np.ndarray:
        """Function: Select inequivalent site representatives under the supplied surface
            operations.

        Args:
            points (np.ndarray): In-plane Cartesian candidate points.
            sym_ops (Dict[str, np.ndarray]): Fractional surface rotations and
                translations.
            cell_xy (np.ndarray): Independent 2x2 row lattice matrix spanning the
                projected periodic surface.
            tol (float): Cartesian periodic equivalence tolerance in Angstroms.

        Returns:
            numpy.ndarray: Inequivalent Cartesian in-plane representatives.

        Usage:
            result = StructureModels._symmetry_reduce_surface_group(points, sym_ops,
                cell_xy, tol)
        """
        return resolve_operation("models._symmetry_reduce_surface_group").__func__(
            cls, points, sym_ops, cell_xy, tol
        )

    @classmethod
    def _classify_sites(
        cls,
        points: np.ndarray,
        surface_pos: np.ndarray,
        zmax: float,
        cell_xy: np.ndarray,
        height: float,
        coord_tol: float,
    ) -> Dict[str, List[np.ndarray]]:
        """Function: Classify sites using nearest periodic coordination and attach
            physical adsorption heights.

        Args:
            points (np.ndarray): In-plane Cartesian candidate points.
            surface_pos (np.ndarray): Cartesian coordinates of the selected surface
                atoms.
            zmax (float): Original-reference Cartesian top-surface height in Angstroms.
            cell_xy (np.ndarray): Independent 2x2 row lattice matrix spanning the
                projected periodic surface.
            height (float): Adsorption distance in Angstroms above the reference surface
                along its normal.
            coord_tol (float): Distance-shell tolerance in Angstroms used to count
                nearest periodic coordination.

        Returns:
            dict: Physical adsorption coordinates grouped as ontop, bridge, or hollow.

        Usage:
            result = StructureModels._classify_sites(points, surface_pos, zmax, cell_xy,
                height, coord_tol)
        """
        return resolve_operation("models._classify_sites").__func__(
            cls, points, surface_pos, zmax, cell_xy, height, coord_tol
        )

    @staticmethod
    def passivate_surface(
        structure: "Structure",
        bond_length_tol: float = 1.25,
        min_h_dist: float = 0.8,
        passivant: str = "H",
        target_surface: str = "all",
        surface_z_tol: float = 3.0,
    ) -> "Structure":
        """Function: Fit ideal bond directions and add passivants only when every
            exclusion constraint holds.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            bond_length_tol (float): Multiplier on summed covalent radii defining
                existing bonds.
            min_h_dist (float): Minimum allowed passivant-to-atom separation in
                Angstroms.
            passivant (str): Monovalent H, F, Cl, Br or I used with the supported
                host geometry rules; unsupported chemistry raises ValueError.
            target_surface (str): top, bottom or all eligible host atoms, measured
                after unwrapping a slab across its normal periodic boundary.
            surface_z_tol (float): Depth in Angstroms from the selected surface for
                passivation.

        Returns:
            Structure: New geometry with synchronized source site properties.

        Usage:
            result = StructureModels.passivate_surface(structure, bond_length_tol,
                min_h_dist, passivant, target_surface, surface_z_tol)
        """
        return resolve_operation("models.passivate_surface")(
            structure,
            bond_length_tol,
            min_h_dist,
            passivant,
            target_surface,
            surface_z_tol,
        )

    @classmethod
    def generate_defects(
        cls,
        structure: "Structure",
        defect_type: str,
        supercell: Optional[Union[List[int], np.ndarray]] = None,
        use_conventional: bool = False,
        center_defect: bool = True,
        symprec: float = 1e-5,
        sort_atoms: bool = True,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """Function: Generate inequivalent vacancies, substitutions, single antisites,
            or Voronoi interstitials.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            defect_type (str): Vacancy, substitution, antisite, or interstitial
                construction.
            supercell (Optional[Union[List[int], np.ndarray]]): Positive integer
                replication factors applied before defect construction.
            use_conventional (bool): Standardize the input cell to its conventional
                representation first.
            center_defect (bool): Translate the defect site to fractional [0.5, 0.5,
                0.5].
            symprec (float): Cartesian tolerance in Angstroms for decorated symmetry
                operations.
            sort_atoms (bool): Sort the resulting atom arrays consistently with their
                indexed properties.
            kwargs (Any): Additional supported options, including seed, core_radius, or
                image_range where applicable.

        Returns:
            list[dict]: Generated structures with construction metadata.

        Usage:
            result = StructureModels.generate_defects(structure, defect_type, supercell,
                use_conventional, center_defect, symprec, sort_atoms)
        """
        return resolve_operation("models.generate_defects").__func__(
            cls,
            structure,
            defect_type,
            supercell,
            use_conventional,
            center_defect,
            symprec,
            sort_atoms,
            **kwargs,
        )

    @staticmethod
    def _center_defect_in_structure(
        structure: Structure, defect_frac_pos: np.ndarray
    ) -> None:
        """Function: Translate a defect and all atoms so its fractional position is the
            cell center.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            defect_frac_pos (np.ndarray): Fractional defect position before the
                centering translation.

        Returns:
            None: Translate the supplied Structure in place.

        Usage:
            result = StructureModels._center_defect_in_structure(structure,
                defect_frac_pos)
        """
        return resolve_operation("models._center_defect_in_structure")(
            structure, defect_frac_pos
        )

    @classmethod
    def _gen_vacancies(
        cls,
        structure: "Structure",
        symprec: float,
        target_species: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Function: Remove each symmetry-inequivalent eligible site and retain
            synchronized site arrays.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            symprec (float): Cartesian tolerance in Angstroms for decorated symmetry
                operations.
            target_species (Optional[str]): Optional element filter for vacancy sites.

        Returns:
            list[dict]: Generated structures with construction metadata.

        Usage:
            result = StructureModels._gen_vacancies(structure, symprec, target_species)
        """
        return resolve_operation("models._gen_vacancies").__func__(
            cls, structure, symprec, target_species
        )

    @classmethod
    def _gen_substitutions(
        cls, structure: "Structure", mapping: Dict[str, str], symprec: float
    ) -> List[Dict[str, Any]]:
        """Function: Replace one inequivalent host atom according to an element mapping.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            mapping (Dict[str, str]): Mapping from source host elements to substitution
                elements.
            symprec (float): Cartesian tolerance in Angstroms for decorated symmetry
                operations.

        Returns:
            list[dict]: Generated structures with construction metadata.

        Usage:
            result = StructureModels._gen_substitutions(structure, mapping, symprec)
        """
        return resolve_operation("models._gen_substitutions").__func__(
            cls, structure, mapping, symprec
        )

    @classmethod
    def _gen_antisites(
        cls, structure: "Structure", symprec: float
    ) -> List[Dict[str, Any]]:
        """Function: Generate single antisite substitutions using other elements already
            present.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            symprec (float): Cartesian tolerance in Angstroms for decorated symmetry
                operations.

        Returns:
            list[dict]: Generated structures with construction metadata.

        Usage:
            result = StructureModels._gen_antisites(structure, symprec)
        """
        return resolve_operation("models._gen_antisites").__func__(
            cls, structure, symprec
        )

    @classmethod
    def _gen_interstitials(
        cls,
        structure: "Structure",
        insert_species: str,
        min_dist: float,
        tol: float,
        symprec: float,
    ) -> List[Dict[str, Any]]:
        """Function: Filter periodic Voronoi vertices by host exclusion and decorated
            symmetry.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            insert_species (str): Element placed at eligible interstitial positions.
            min_dist (float): Minimum permitted periodic atomic separation in Angstroms.
            tol (float): Cartesian periodic equivalence tolerance in Angstroms.
            symprec (float): Cartesian tolerance in Angstroms for decorated symmetry
                operations.

        Returns:
            list[dict]: Generated structures with construction metadata.

        Usage:
            result = StructureModels._gen_interstitials(structure, insert_species,
                min_dist, tol, symprec)
        """
        return resolve_operation("models._gen_interstitials").__func__(
            cls, structure, insert_species, min_dist, tol, symprec
        )

    @staticmethod
    def build_twist_boundary(
        structure: "Structure",
        axis: List[int],
        sigma: int,
        gap: float = 0.0,
        vacuum: float = 0.0,
        merge_tol: float = 0.5,
        approx_orthogonal: bool = True,
        **kwargs,
    ) -> "Structure":
        """Function: Construct a cubic-conventional Sigma twist bicrystal with periodic
            overlap resolution.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            axis (List[int]): Crystallographic direct direction [uvw], or a named
                lattice axis where supported.
            sigma (int): Requested Bravais-lattice coincidence index, validated against
                the boundary plane.
            gap (float): Rigid boundary-normal expansion in Angstroms.
            vacuum (float): Vacuum padding in Angstroms along nonperiodic bounding
                directions.
            merge_tol (float): Minimum permitted atomic separation in Angstroms during
                overlap resolution.
            approx_orthogonal (bool): Prefer perpendicular coincidence basis vectors
                when available.
            kwargs (Any): Additional supported options, including seed, core_radius, or
                image_range where applicable.

        Returns:
            Structure: New geometry with synchronized source site properties.

        Usage:
            result = StructureModels.build_twist_boundary(structure, axis, sigma, gap,
                vacuum, merge_tol, approx_orthogonal)
        """
        return resolve_operation("models.build_twist_boundary")(
            structure, axis, sigma, gap, vacuum, merge_tol, approx_orthogonal, **kwargs
        )

    @staticmethod
    def build_tilt_boundary(
        structure: "Structure",
        axis: List[int] = [0, 0, 1],
        sigma: Optional[int] = 5,
        plane: Optional[List[int]] = None,
        gap: float = 0.0,
        vacuum: float = 0.0,
        merge_tol: float = 0.5,
        **kwargs,
    ) -> "Structure":
        """Function: Construct a mirrored tilt bicrystal after validating its Miller
            plane and Sigma.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            axis (List[int]): Crystallographic direct direction [uvw], or a named
                lattice axis where supported.
            sigma (Optional[int]): Requested Bravais-lattice coincidence index,
                validated against the boundary plane.
            plane (Optional[List[int]]): Optional explicit Miller boundary-plane indices
                (hkl).
            gap (float): Rigid boundary-normal expansion in Angstroms.
            vacuum (float): Vacuum padding in Angstroms along nonperiodic bounding
                directions.
            merge_tol (float): Minimum permitted atomic separation in Angstroms during
                overlap resolution.
            kwargs (Any): Additional supported options, including seed, core_radius, or
                image_range where applicable.

        Returns:
            Structure: New geometry with synchronized source site properties.

        Usage:
            result = StructureModels.build_tilt_boundary(structure, axis, sigma, plane,
                gap, vacuum, merge_tol)
        """
        return resolve_operation("models.build_tilt_boundary")(
            structure, axis, sigma, plane, gap, vacuum, merge_tol, **kwargs
        )

    @staticmethod
    def _find_tilt_plane_from_sigma(
        structure: "Structure", u_vec: np.ndarray, target_sigma: int, metric: np.ndarray
    ) -> np.ndarray:
        """Function: Search cubic-conventional Miller planes compatible with a requested
            tilt axis and Sigma.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            u_vec (np.ndarray): Primitive integer direct-lattice tilt-axis direction.
            target_sigma (int): Requested positive coincidence index.
            metric (np.ndarray): Direct-lattice row metric tensor; retained for
                private-call compatibility.

        Returns:
            numpy.ndarray: Primitive integer Miller plane indices.

        Usage:
            result = StructureModels._find_tilt_plane_from_sigma(structure, u_vec,
                target_sigma, metric)
        """
        return resolve_operation("models._find_tilt_plane_from_sigma")(
            structure, u_vec, target_sigma, metric
        )

    @staticmethod
    def build_twin_boundary(
        structure: "Structure",
        twin_plane: Optional[List[int]] = None,
        sigma: int = 3,
        axis: Optional[List[int]] = None,
        n_layers: int = 2,
        gap: float = 0.0,
        vacuum: float = 0.0,
        merge_tol: float = 0.5,
        **kwargs,
    ) -> "Structure":
        """Function: Reflect crystallographic layers across a validated coincidence twin
            plane.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            twin_plane (Optional[List[int]]): Optional Miller indices of the reflection
                plane.
            sigma (int): Requested Bravais-lattice coincidence index, validated against
                the boundary plane.
            axis (Optional[List[int]]): Crystallographic direct direction [uvw], or a
                named lattice axis where supported.
            n_layers (int): Positive number of oriented crystallographic blocks per
                grain.
            gap (float): Rigid boundary-normal expansion in Angstroms.
            vacuum (float): Vacuum padding in Angstroms along nonperiodic bounding
                directions.
            merge_tol (float): Minimum permitted atomic separation in Angstroms during
                overlap resolution.
            kwargs (Any): Additional supported options, including seed, core_radius, or
                image_range where applicable.

        Returns:
            Structure: New geometry with synchronized source site properties.

        Usage:
            result = StructureModels.build_twin_boundary(structure, twin_plane, sigma,
                axis, n_layers, gap, vacuum, merge_tol)
        """
        return resolve_operation("models.build_twin_boundary")(
            structure,
            twin_plane,
            sigma,
            axis,
            n_layers,
            gap,
            vacuum,
            merge_tol,
            **kwargs,
        )

    @classmethod
    def build_grain_boundary(
        cls,
        structure: "Structure",
        mode: str = "twist",
        axis: Optional[List[int]] = None,
        sigma: int = 3,
        plane: Optional[List[int]] = None,
        n_layers: int = 2,
        gap: float = 0.0,
        vacuum: float = 0.0,
        merge_tol: float = 0.5,
        approx_orthogonal: bool = True,
        **kwargs,
    ) -> "Structure":
        """Function: Dispatch twist, tilt, or twin boundary construction without
            changing parameter meaning.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            mode (str): Named perturbation, strain, grain-boundary, or dislocation
                construction mode.
            axis (Optional[List[int]]): Crystallographic direct direction [uvw], or a
                named lattice axis where supported.
            sigma (int): Requested Bravais-lattice coincidence index, validated against
                the boundary plane.
            plane (Optional[List[int]]): Optional explicit Miller boundary-plane indices
                (hkl).
            n_layers (int): Positive number of oriented crystallographic blocks per
                grain.
            gap (float): Rigid boundary-normal expansion in Angstroms.
            vacuum (float): Vacuum padding in Angstroms along nonperiodic bounding
                directions.
            merge_tol (float): Minimum permitted atomic separation in Angstroms during
                overlap resolution.
            approx_orthogonal (bool): Prefer perpendicular coincidence basis vectors
                when available.
            kwargs (Any): Additional supported options, including seed, core_radius, or
                image_range where applicable.

        Returns:
            Structure: New geometry with synchronized source site properties.

        Usage:
            result = StructureModels.build_grain_boundary(structure, mode, axis, sigma,
                plane, n_layers, gap, vacuum, merge_tol, approx_orthogonal)
        """
        return resolve_operation("models.build_grain_boundary").__func__(
            cls,
            structure,
            mode,
            axis,
            sigma,
            plane,
            n_layers,
            gap,
            vacuum,
            merge_tol,
            approx_orthogonal,
            **kwargs,
        )

    @staticmethod
    def _get_sigma_and_theta(
        axis: List[int], target_sigma: int
    ) -> Tuple[float, int, int, int]:
        """Function: Find cubic rational rotation parameters for a primitive integer
            axis and Sigma.

        Args:
            axis (List[int]): Crystallographic direct direction [uvw], or a named
                lattice axis where supported.
            target_sigma (int): Requested positive coincidence index.

        Returns:
            tuple: Angle in degrees, resolved Sigma, and integer rotation parameters.

        Usage:
            result = StructureModels._get_sigma_and_theta(axis, target_sigma)
        """
        return resolve_operation("models._get_sigma_and_theta")(axis, target_sigma)

    @staticmethod
    def _find_csl_basis(
        axis: Union[List[int], np.ndarray],
        theta_deg: float,
        sigma: int,
        approx_orthogonal: bool = True,
    ) -> np.ndarray:
        """Function: Search independent integer coincidence vectors for a cubic rational
            rotation.

        Args:
            axis (Union[List[int], np.ndarray]): Crystallographic direct direction
                [uvw], or a named lattice axis where supported.
            theta_deg (float): Active right-handed rotation angle in degrees.
            sigma (int): Requested Bravais-lattice coincidence index, validated against
                the boundary plane.
            approx_orthogonal (bool): Prefer perpendicular coincidence basis vectors
                when available.

        Returns:
            numpy.ndarray: Independent integer coincidence basis vectors.

        Usage:
            result = StructureModels._find_csl_basis(axis, theta_deg, sigma,
                approx_orthogonal)
        """
        return resolve_operation("models._find_csl_basis")(
            axis, theta_deg, sigma, approx_orthogonal
        )

    @staticmethod
    def _get_rotation_matrix(
        axis: Union[List[float], np.ndarray], theta_deg: float
    ) -> np.ndarray:
        """Function: Return the active right-handed Rodrigues rotation acting on
            Cartesian column vectors.

        Args:
            axis (Union[List[float], np.ndarray]): Crystallographic direct direction
                [uvw], or a named lattice axis where supported.
            theta_deg (float): Active right-handed rotation angle in degrees.

        Returns:
            numpy.ndarray: Active right-handed 3x3 Cartesian rotation matrix.

        Usage:
            result = StructureModels._get_rotation_matrix(axis, theta_deg)
        """
        return resolve_operation("models._get_rotation_matrix")(axis, theta_deg)

    @staticmethod
    def _create_supercell_from_matrix(
        structure: "Structure", p_matrix: np.ndarray
    ) -> "Structure":
        """Function: Populate an integer matrix supercell with determinant-checked site
            multiplicity.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            p_matrix (np.ndarray): Nonsingular integer 3x3 supercell transformation
                acting on row lattice vectors.

        Returns:
            Structure: New geometry with synchronized source site properties.

        Usage:
            result = StructureModels._create_supercell_from_matrix(structure, p_matrix)
        """
        return resolve_operation("models._create_supercell_from_matrix")(
            structure, p_matrix
        )

    @staticmethod
    def _get_alignment_matrix(vec_from: np.ndarray, vec_to: np.ndarray) -> np.ndarray:
        """Function: Return a proper rotation mapping one nonzero Cartesian vector to
            another.

        Args:
            vec_from (np.ndarray): Nonzero Cartesian direction to align.
            vec_to (np.ndarray): Nonzero target Cartesian direction.

        Returns:
            numpy.ndarray: Proper orthogonal 3x3 alignment matrix.

        Usage:
            result = StructureModels._get_alignment_matrix(vec_from, vec_to)
        """
        return resolve_operation("models._get_alignment_matrix")(vec_from, vec_to)

    @classmethod
    def merge_sites_into_structure(
        cls,
        structure: Structure,
        site_results: List[Dict[str, Any]],
        species_map: Optional[Dict[str, str]] = None,
    ) -> Structure:
        """Function: Insert visualization marker atoms at reported physical adsorption
            coordinates.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            site_results (List[Dict[str, Any]]): Adsorption result dictionaries
                containing physical Cartesian positions.
            species_map (Optional[Dict[str, str]]): Mapping from site classes to
                visualization marker elements.

        Returns:
            Structure: New geometry with synchronized source site properties.

        Usage:
            result = StructureModels.merge_sites_into_structure(structure, site_results,
                species_map)
        """
        return resolve_operation("models.merge_sites_into_structure").__func__(
            cls, structure, site_results, species_map
        )

    @staticmethod
    def insert_structure(
        base_structure: "Structure",
        guest_structure: "Structure",
        target_coords: List[float],
        coord_type: str = "fractional",
        auto_center: bool = True,
        z_offset: float = 0.0,
        min_dist: float = 0.0,
        wrap_coords: bool = True,
        **kwargs,
    ) -> "Structure":
        """Function: Translate a rigid guest into a host and optionally replace
            conflicting host atoms.

        Args:
            base_structure (Structure): Host crystal that retains its lattice during
                insertion.
            guest_structure (Structure): Guest whose Cartesian geometry is preserved
                during insertion.
            target_coords (List[float]): Insertion target in the coordinate system
                selected by coord_type.
            coord_type (str): Coordinate interpretation: fractional/direct or Cartesian.
            auto_center (bool): Align the guest lateral centroid and lowest Cartesian z
                with the target.
            z_offset (float): Additional Cartesian z displacement in Angstroms.
            min_dist (float): Minimum permitted periodic atomic separation in Angstroms.
            wrap_coords (bool): Wrap inserted positions into the unchanged host cell
                when true.
            kwargs (Any): Additional supported options, including seed, core_radius, or
                image_range where applicable.

        Returns:
            Structure: New geometry with synchronized source site properties.

        Usage:
            result = StructureModels.insert_structure(base_structure, guest_structure,
                target_coords, coord_type, auto_center, z_offset, min_dist, wrap_coords)
        """
        return resolve_operation("models.insert_structure")(
            base_structure,
            guest_structure,
            target_coords,
            coord_type,
            auto_center,
            z_offset,
            min_dist,
            wrap_coords,
            **kwargs,
        )

    @classmethod
    def find_stackings(
        cls,
        structure: "Structure",
        interlayer_gap: float = 3.35,
        vacuum: float = 18.0,
        search_dual_manifold: bool = True,
        cart_tol: float = 0.15,
        z_gap_tol: float = 2.50,
        center_z: bool = True,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """Function: Enumerate projected alignment shifts for parallel and antiparallel
            layered structures.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            interlayer_gap (float): Nearest-plane separation in Angstroms between
                stacked layers.
            vacuum (float): Vacuum padding in Angstroms along nonperiodic bounding
                directions.
            search_dual_manifold (bool): Search both parallel and antiparallel
                upper-layer orientations.
            cart_tol (float): Cartesian atom-matching tolerance in Angstroms.
            z_gap_tol (float): Minimum normal-height separation in Angstroms used to
                separate layers.
            center_z (bool): Center the assembled slab within its normal-direction
                vacuum box.
            kwargs (Any): Additional supported options, including seed, core_radius, or
                image_range where applicable.

        Returns:
            list[dict]: Generated structures with construction metadata.

        Usage:
            result = StructureModels.find_stackings(structure, interlayer_gap, vacuum,
                search_dual_manifold, cart_tol, z_gap_tol, center_z)
        """
        return resolve_operation("models.find_stackings").__func__(
            cls,
            structure,
            interlayer_gap,
            vacuum,
            search_dual_manifold,
            cart_tol,
            z_gap_tol,
            center_z,
            **kwargs,
        )

    @staticmethod
    def _pbc_cart_distance_2d_exact(
        u1: np.ndarray, u2: np.ndarray, a1: np.ndarray, a2: np.ndarray
    ) -> float:
        """Function: Find the closest in-plane image without assuming a reduced lattice
            basis.

        Args:
            u1 (np.ndarray): First fractional in-plane point.
            u2 (np.ndarray): Second fractional in-plane point.
            a1 (np.ndarray): First periodic Cartesian in-plane lattice row.
            a2 (np.ndarray): Second periodic Cartesian in-plane lattice row.

        Returns:
            float: Closest periodic Cartesian distance in Angstroms.

        Usage:
            result = StructureModels._pbc_cart_distance_2d_exact(u1, u2, a1, a2)
        """
        return resolve_operation("models._pbc_cart_distance_2d_exact")(u1, u2, a1, a2)

    @classmethod
    def _partition_layers_pbc(
        cls, frac_coords: np.ndarray, c_len: float, z_gap_tol: float = 2.50
    ) -> Tuple[np.ndarray, int]:
        """Function: Partition fractional c heights after cutting the largest periodic
            vacuum gap.

        Args:
            frac_coords (np.ndarray): Atomic fractional coordinates.
            c_len (float): Normal periodic cell height in Angstroms.
            z_gap_tol (float): Minimum normal-height separation in Angstroms used to
                separate layers.

        Returns:
            tuple: Per-atom integer layer labels and the number of resolved layers.

        Usage:
            result = StructureModels._partition_layers_pbc(frac_coords, c_len,
                z_gap_tol)
        """
        return resolve_operation("models._partition_layers_pbc").__func__(
            cls, frac_coords, c_len, z_gap_tol
        )

    @classmethod
    def _build_bilayer_from_monolayer(
        cls,
        frac_coords: np.ndarray,
        species: List[str],
        lattice: np.ndarray,
        interlayer_gap: float,
        vacuum: float,
        center_z: bool = True,
    ) -> Dict[str, Any]:
        """Function: Build a bilayer from an ab-plane monolayer with a specified
            physical gap.

        Args:
            frac_coords (np.ndarray): Atomic fractional coordinates.
            species (List[str]): Element symbols in source site order.
            lattice (np.ndarray): Direct row lattice matrix in Angstroms.
            interlayer_gap (float): Nearest-plane separation in Angstroms between
                stacked layers.
            vacuum (float): Vacuum padding in Angstroms along nonperiodic bounding
                directions.
            center_z (bool): Center the assembled slab within its normal-direction
                vacuum box.

        Returns:
            dict: Bilayer lattice, fractional positions, and source element symbols.

        Usage:
            result = StructureModels._build_bilayer_from_monolayer(frac_coords, species,
                lattice, interlayer_gap, vacuum, center_z)
        """
        return resolve_operation("models._build_bilayer_from_monolayer").__func__(
            cls, frac_coords, species, lattice, interlayer_gap, vacuum, center_z
        )

    @classmethod
    def _verify_stacking_bipartite(
        cls,
        s1: np.ndarray,
        s2: np.ndarray,
        frac_coords: np.ndarray,
        top_indices: np.ndarray,
        species: List[str],
        a1: np.ndarray,
        a2: np.ndarray,
        cart_tol: float,
    ) -> bool:
        """Function: Test element-preserving upper-layer translation equivalence by
            bipartite assignment.

        Args:
            s1 (np.ndarray): First fractional upper-layer translation.
            s2 (np.ndarray): Second fractional upper-layer translation.
            frac_coords (np.ndarray): Atomic fractional coordinates.
            top_indices (np.ndarray): Integer indices belonging to the movable upper
                layer.
            species (List[str]): Element symbols in source site order.
            a1 (np.ndarray): First periodic Cartesian in-plane lattice row.
            a2 (np.ndarray): Second periodic Cartesian in-plane lattice row.
            cart_tol (float): Cartesian atom-matching tolerance in Angstroms.

        Returns:
            bool: Whether upper-layer element-preserving translations match.

        Usage:
            result = StructureModels._verify_stacking_bipartite(s1, s2, frac_coords,
                top_indices, species, a1, a2, cart_tol)
        """
        return resolve_operation("models._verify_stacking_bipartite").__func__(
            cls, s1, s2, frac_coords, top_indices, species, a1, a2, cart_tol
        )

    @classmethod
    def _identify_stacking_configuration(
        cls,
        shift: np.ndarray,
        frac_coords: np.ndarray,
        bot_indices: np.ndarray,
        top_indices: np.ndarray,
        species: List[str],
        a1: np.ndarray,
        a2: np.ndarray,
        tol: float,
    ) -> Tuple[str, str]:
        """Function: Assign geometric reference labels to projected hexagonal stacking
            alignments.

        Args:
            shift (np.ndarray): Fractional in-plane upper-layer translation.
            frac_coords (np.ndarray): Atomic fractional coordinates.
            bot_indices (np.ndarray): Integer indices belonging to the reference bottom
                layer.
            top_indices (np.ndarray): Integer indices belonging to the movable upper
                layer.
            species (List[str]): Element symbols in source site order.
            a1 (np.ndarray): First periodic Cartesian in-plane lattice row.
            a2 (np.ndarray): Second periodic Cartesian in-plane lattice row.
            tol (float): Cartesian periodic equivalence tolerance in Angstroms.

        Returns:
            tuple[str, str]: Canonical shift label and geometric stacking label.

        Usage:
            result = StructureModels._identify_stacking_configuration(shift,
                frac_coords, bot_indices, top_indices, species, a1, a2, tol)
        """
        return resolve_operation("models._identify_stacking_configuration").__func__(
            cls, shift, frac_coords, bot_indices, top_indices, species, a1, a2, tol
        )

    @staticmethod
    def _orient_dislocation_cell(
        structure: "Structure",
        line_dir: List[int],
        glide_dir: List[int],
        slip_plane: List[int],
        supercell: List[int] = [6, 6, 1],
    ) -> Tuple["Structure", float, List[float]]:
        """Function: Orient a commensurate slip system using a reciprocal Miller normal
            and valid decorated periods.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            line_dir (List[int]): Integer direct-lattice dislocation-line direction.
            glide_dir (List[int]): Integer direct-lattice local glide direction
                perpendicular to the line.
            slip_plane (List[int]): Reciprocal Miller slip-plane indices (hkl), not a
                direct [uvw] vector.
            supercell (List[int]): Positive integer replication factors applied before
                defect construction.

        Returns:
            tuple: Oriented Structure, glide period in Angstroms, and local unit
                periods.

        Usage:
            result = StructureModels._orient_dislocation_cell(structure, line_dir,
                glide_dir, slip_plane, supercell)
        """
        return resolve_operation("models._orient_dislocation_cell")(
            structure, line_dir, glide_dir, slip_plane, supercell
        )

    @staticmethod
    def build_screw_dislocation(
        structure: "Structure",
        burgers_axis: Optional[List[int]] = None,
        slip_plane: Optional[List[int]] = None,
        supercell: List[int] = [6, 6, 1],
        dipole: bool = True,
        vacuum: float = 0.0,
        core_shift: Optional[List[float]] = None,
        **kwargs,
    ) -> "Structure":
        """Function: Apply an isotropic screw displacement to an element-consistent
            oriented crystal.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            burgers_axis (Optional[List[int]]): Integer direct-lattice direction
                parallel to the Burgers vector.
            slip_plane (Optional[List[int]]): Reciprocal Miller slip-plane indices
                (hkl), not a direct [uvw] vector.
            supercell (List[int]): Positive integer replication factors applied before
                defect construction.
            dipole (bool): Construct a neutral opposite-sign core pair instead of an
                isolated core.
            vacuum (float): Vacuum padding in Angstroms along nonperiodic bounding
                directions.
            core_shift (Optional[List[float]]): Optional local xy core offset in
                Angstroms.
            kwargs (Any): Additional supported options, including seed, core_radius, or
                image_range where applicable.

        Returns:
            Structure: New geometry with synchronized source site properties.

        Usage:
            result = StructureModels.build_screw_dislocation(structure, burgers_axis,
                slip_plane, supercell, dipole, vacuum, core_shift)
        """
        return resolve_operation("models.build_screw_dislocation")(
            structure,
            burgers_axis,
            slip_plane,
            supercell,
            dipole,
            vacuum,
            core_shift,
            **kwargs,
        )

    @staticmethod
    def build_edge_dislocation(
        structure: "Structure",
        burgers_axis: Optional[List[int]] = None,
        slip_plane: Optional[List[int]] = None,
        line_axis: Optional[List[int]] = None,
        supercell: List[int] = [10, 6, 1],
        poisson_ratio: float = 0.30,
        dipole: bool = False,
        vacuum: float = 0.0,
        merge_tol: float = 0.5,
        **kwargs,
    ) -> "Structure":
        """Function: Apply a dimensionally consistent regularized edge field to a single
            core or neutral pair.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            burgers_axis (Optional[List[int]]): Integer direct-lattice direction
                parallel to the Burgers vector.
            slip_plane (Optional[List[int]]): Reciprocal Miller slip-plane indices
                (hkl), not a direct [uvw] vector.
            line_axis (Optional[List[int]]): Optional direct-lattice edge-dislocation
                line perpendicular to the Burgers direction.
            supercell (List[int]): Positive integer replication factors applied before
                defect construction.
            poisson_ratio (float): Isotropic Poisson ratio in the stable range (-1,
                0.5).
            dipole (bool): Construct a neutral opposite-sign core pair instead of an
                isolated core.
            vacuum (float): Vacuum padding in Angstroms along nonperiodic bounding
                directions.
            merge_tol (float): Minimum permitted atomic separation in Angstroms during
                overlap resolution.
            kwargs (Any): Additional supported options, including seed, core_radius, or
                image_range where applicable.

        Returns:
            Structure: New geometry with synchronized source site properties.

        Usage:
            result = StructureModels.build_edge_dislocation(structure, burgers_axis,
                slip_plane, line_axis, supercell, poisson_ratio, dipole, vacuum,
                merge_tol)

        Notes:
            A single core requires positive transverse vacuum. A dipole uses a
            regularized finite image sum with matching opposite boundary values.
            Increase image_range to check elastic-field convergence; the core is
            an isotropic initialization, not a relaxed atomistic solution.
        """
        return resolve_operation("models.build_edge_dislocation")(
            structure,
            burgers_axis,
            slip_plane,
            line_axis,
            supercell,
            poisson_ratio,
            dipole,
            vacuum,
            merge_tol,
            **kwargs,
        )

    @classmethod
    def build_dislocation(
        cls,
        structure: "Structure",
        mode: str = "screw",
        burgers_axis: Optional[List[int]] = None,
        slip_plane: Optional[List[int]] = None,
        line_axis: Optional[List[int]] = None,
        supercell: Optional[List[int]] = None,
        poisson_ratio: float = 0.30,
        dipole: bool = True,
        vacuum: float = 0.0,
        merge_tol: float = 0.5,
        **kwargs,
    ) -> "Structure":
        """Function: Dispatch screw or edge construction, honoring the requested core
            topology.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            mode (str): Named perturbation, strain, grain-boundary, or dislocation
                construction mode.
            burgers_axis (Optional[List[int]]): Integer direct-lattice direction
                parallel to the Burgers vector.
            slip_plane (Optional[List[int]]): Reciprocal Miller slip-plane indices
                (hkl), not a direct [uvw] vector.
            line_axis (Optional[List[int]]): Optional direct-lattice edge-dislocation
                line perpendicular to the Burgers direction.
            supercell (Optional[List[int]]): Positive integer replication factors
                applied before defect construction.
            poisson_ratio (float): Isotropic Poisson ratio in the stable range (-1,
                0.5).
            dipole (bool): Construct a neutral opposite-sign core pair instead of an
                isolated core.
            vacuum (float): Vacuum padding in Angstroms along nonperiodic bounding
                directions.
            merge_tol (float): Minimum permitted atomic separation in Angstroms during
                overlap resolution.
            kwargs (Any): Additional supported options, including seed, core_radius, or
                image_range where applicable.

        Returns:
            Structure: New geometry with synchronized source site properties.

        Usage:
            result = StructureModels.build_dislocation(structure, mode, burgers_axis,
                slip_plane, line_axis, supercell, poisson_ratio, dipole, vacuum,
                merge_tol)
        """
        return resolve_operation("models.build_dislocation").__func__(
            cls,
            structure,
            mode,
            burgers_axis,
            slip_plane,
            line_axis,
            supercell,
            poisson_ratio,
            dipole,
            vacuum,
            merge_tol,
            **kwargs,
        )

    @staticmethod
    def build_polycrystal(
        structure: "Structure",
        box_size: List[float] = [40.0, 40.0, 40.0],
        num_grains: int = 4,
        seed: Optional[int] = 42,
        merge_tol: float = 1.5,
        columnar: bool = False,
        columnar_axis: str = "z",
        relax_seeds: int = 15,
        grain_centers: Optional[List[List[float]]] = None,
        grain_rotations: Optional[List[np.ndarray]] = None,
        **kwargs,
    ) -> "Structure":
        """Function: Populate periodic nearest-seed grains with rotated crystals and
            resolve overlaps.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            box_size (List[float]): Three positive orthogonal box dimensions in
                Angstroms.
            num_grains (int): Number of periodic Voronoi grains.
            seed (Optional[int]): Optional random seed for reproducible sampling.
            merge_tol (float): Minimum permitted atomic separation in Angstroms during
                overlap resolution.
            columnar (bool): Restrict nearest-seed partitioning to the plane normal to
                columnar_axis.
            columnar_axis (str): Cartesian axis of the columnar grain texture.
            relax_seeds (int): Number of periodic repulsive seed-placement iterations.
            grain_centers (Optional[List[List[float]]]): Optional fractional or
                Cartesian periodic grain seed positions.
            grain_rotations (Optional[List[np.ndarray]]): Optional proper orthogonal
                Cartesian orientation matrices.
            kwargs (Any): Additional supported options, including seed, core_radius, or
                image_range where applicable.

        Returns:
            Structure: New geometry with synchronized source site properties.

        Usage:
            result = StructureModels.build_polycrystal(structure, box_size, num_grains,
                seed, merge_tol, columnar, columnar_axis, relax_seeds, grain_centers,
                grain_rotations)
        """
        return resolve_operation("models.build_polycrystal")(
            structure,
            box_size,
            num_grains,
            seed,
            merge_tol,
            columnar,
            columnar_axis,
            relax_seeds,
            grain_centers,
            grain_rotations,
            **kwargs,
        )


