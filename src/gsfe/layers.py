"""Layer partitioning, species-aware registry alignment, and layer spacing.

Periodic normal positions are unwrapped across the largest empty interval.
Automatic AA-like alignment is performed only for identical species-labelled
motifs related by an in-plane translation. Other structures are left unchanged.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union
import warnings
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

from canvas.core.selector import AtomGroup, AtomSelector
from canvas.core.structure import Structure


def circular_mean_fractional(coords_1d: np.ndarray) -> float:
    """
    Computes the robust circular mean of periodic 1D fractional coordinates in [0, 1).
    Avoids topological edge tearing when atomic coordinates straddle cell boundaries.

    Parameters
    ----------
    coords_1d : np.ndarray
        Array of 1D fractional positions.

    Returns
    -------
    float
        Circular mean projected back into the [0, 1) fundamental domain.
    """
    coords_1d = np.asarray(coords_1d, dtype=float)
    if coords_1d.ndim != 1 or not np.isfinite(coords_1d).all():
        raise ValueError('Circular coordinates must be a finite one-dimensional array')
    if len(coords_1d) == 0:
        return 0.0
    thetas = 2.0 * np.pi * (coords_1d % 1.0)
    sin_sum = float(np.sum(np.sin(thetas)))
    cos_sum = float(np.sum(np.cos(thetas)))
    if np.hypot(sin_sum, cos_sum) <= 1e-12 * len(coords_1d):
        raise ValueError('Circular mean is undefined for this periodic distribution')
    mean_theta = np.arctan2(sin_sum, cos_sum)
    return float((mean_theta / (2.0 * np.pi)) % 1.0)


class LayerAnalyzer:
    """
    Analyzes layered 2D heterostructures, handles layer masking via automated
    van der Waals gap clustering or declarative AtomSelector expressions,
    performs AA calibration, and evaluates interlayer corrugations.
    """

    def __init__(
        self,
        struct: Structure,
        z_gap_threshold: float = 2.50,
        normal_axis: int = 2,
    ) -> None:
        """
        Initializes the layer analyzer.

        Parameters
        ----------
        struct : Structure
            Target crystal structure instance.
        z_gap_threshold : float
            Interlayer van der Waals gap threshold in Angstroms for layer splitting.
        normal_axis : int
            Cartesian index of out-of-plane axis (0=x, 1=y, 2=z; default: 2).
        """
        self.struct = struct
        self.z_gap_threshold = float(z_gap_threshold)
        self.normal_axis = int(normal_axis)
        if self.normal_axis not in (0, 1, 2):
            raise ValueError('normal_axis must be 0, 1, or 2')
        if not np.isfinite(self.z_gap_threshold) or self.z_gap_threshold <= 0:
            raise ValueError('z_gap_threshold must be finite and positive')
        self.aa_calibrated = False

        # Execute automatic layer identification
        (
            self.total_layers,
            self.layer_map,
            self.layer_mean_z,
            self.atom_layer_ids,
        ) = self._detect_layers()

    def _normal_positions(self, struct):
        """Unwrap a periodic slab at its largest empty normal interval."""
        values = np.asarray(struct.cartesian_coords[:, self.normal_axis], float)
        if not struct.pbc[self.normal_axis] or len(values) < 2:
            return values
        height = abs(float(struct.lattice[self.normal_axis, self.normal_axis]))
        if height <= 1e-12:
            raise ValueError('A nonzero aligned normal lattice vector is required')
        reduced = values % height
        ordered = np.sort(reduced)
        gaps = np.diff(np.r_[ordered, ordered[0] + height])
        # Equal gaps have no unique physical vacuum cut. Use a deterministic
        # coordinate-order tie break instead of amplifying roundoff noise.
        largest = float(gaps.max())
        candidates = np.flatnonzero(np.isclose(
            gaps, largest, rtol=0., atol=1e-10 * height,
        ))
        cut = int(candidates[0])
        origin = ordered[(cut + 1) % len(ordered)]
        return (reduced - origin) % height + origin

    def _checked_partition(self, mobile, fixed):
        """Reject empty, overlapping, duplicate, or out-of-range atom groups."""
        groups = []
        for group in (mobile, fixed):
            indices = np.asarray(group)
            if (indices.ndim != 1 or not len(indices)
                    or not np.issubdtype(indices.dtype, np.integer)
                    or np.any(indices < 0) or np.any(indices >= self.struct.num_atoms)
                    or len(np.unique(indices)) != len(indices)):
                raise ValueError('GSFE groups must be nonempty unique atom indices')
            groups.append(np.sort(indices.astype(int)))
        if np.intersect1d(*groups).size:
            raise ValueError('Sliding and substrate groups must not overlap')
        return tuple(groups)

    def _detect_layers(self) -> Tuple[int, Dict[int, List[int]], Dict[int, float], np.ndarray]:
        """
        Sorts Cartesian coordinates along the normal axis and splits clusters
        where consecutive distances exceed z_gap_threshold.
        """
        z_vals = self._normal_positions(self.struct)
        num_atoms = self.struct.num_atoms

        if num_atoms == 0:
            return 0, {}, {}, np.zeros(0, dtype=int)

        sorted_indices = np.argsort(z_vals)
        sorted_z = z_vals[sorted_indices]

        diff_z = np.diff(sorted_z)
        split_points = np.where(diff_z > self.z_gap_threshold)[0]

        atom_layer_ids = np.zeros(num_atoms, dtype=int)
        layer_map: Dict[int, List[int]] = {}
        layer_mean_z: Dict[int, float] = {}

        current_layer = 0
        prev_idx = 0

        for split_idx in split_points:
            orig_indices = sorted_indices[prev_idx : split_idx + 1].tolist()
            atom_layer_ids[orig_indices] = current_layer
            layer_map[current_layer] = sorted(orig_indices)
            layer_mean_z[current_layer] = float(np.mean(z_vals[orig_indices]))
            current_layer += 1
            prev_idx = split_idx + 1

        tail_indices = sorted_indices[prev_idx:].tolist()
        atom_layer_ids[tail_indices] = current_layer
        layer_map[current_layer] = sorted(tail_indices)
        layer_mean_z[current_layer] = float(np.mean(z_vals[tail_indices]))

        total_layers = current_layer + 1
        return total_layers, layer_map, layer_mean_z, atom_layer_ids

    @staticmethod
    def _has_active_selector_params(params: Optional[Dict[str, Any]]) -> bool:
        """
        Checks whether any declarative AtomSelector criterion is explicitly populated
        in the parameter dictionary.
        """
        if not params:
            return False
        selector_keys = (
            "select_atoms",
            "select_species",
            "select_x_range",
            "select_y_range",
            "select_z_range",
        )
        return any(
            params.get(k) is not None
            and str(params.get(k)).strip().lower() not in ("", "none", "null", "all", "*")
            for k in selector_keys
        )

    def resolve_slide_mask(
        self,
        layer_mode: str = "auto",
        slide_layer: Union[int, str] = 1,
        slide_atoms: Optional[Union[str, List[int]]] = None,
        fixed_atoms: Optional[Union[str, List[int]]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Resolves the 0-based index arrays for mobile (sliding) and fixed (substrate) atoms.

        Parameters
        ----------
        layer_mode : str
            'auto' uses geometric clustering; 'manual' uses explicit AtomSelector expressions.
        slide_layer : Union[int, str]
            Layer index to slide (0=bottom, 1=top, or 'top'/'bottom').
        slide_atoms : Optional[Union[str, List[int]]]
            Declarative atom selection expression or index list for sliding atoms.
            Supports semicolon syntax 'fixed_expr ; mobile_expr' or single-group syntax.
        fixed_atoms : Optional[Union[str, List[int]]]
            Declarative atom selection expression or index list for fixed atoms.
        params : Optional[Dict[str, Any]]
            Global GSFE configuration dictionary passed to AtomSelector.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            - mobile_indices: 1D array of 0-based indices belonging to the sliding layer.
            - fixed_indices: 1D array of 0-based indices belonging to the stationary substrate.
        """
        num_atoms = self.struct.num_atoms
        all_indices = np.arange(num_atoms, dtype=int)
        layer_mode = str(layer_mode).lower()
        if layer_mode not in ('auto', 'manual'):
            raise ValueError('layer_mode must be auto or manual')

        # 1. Explicit slide_atoms or fixed_atoms override (always honored)
        if slide_atoms is not None or fixed_atoms is not None:
            if slide_atoms is not None and fixed_atoms is not None:
                mob = (
                    np.array(
                        AtomSelector.parse_index_expression(
                            slide_atoms, num_atoms, self.struct.elements
                        ),
                        dtype=int,
                    )
                    if isinstance(slide_atoms, str)
                    else np.asarray(slide_atoms, dtype=int)
                )
                fix = (
                    np.array(
                        AtomSelector.parse_index_expression(
                            fixed_atoms, num_atoms, self.struct.elements
                        ),
                        dtype=int,
                    )
                    if isinstance(fixed_atoms, str)
                    else np.asarray(fixed_atoms, dtype=int)
                )
                return self._checked_partition(mob, fix)

            if slide_atoms is not None:
                if isinstance(slide_atoms, str):
                    # Support semicolon dual-channel syntax in slide_atoms: 'substrate ; mobile'
                    if ";" in slide_atoms:
                        groups = AtomSelector.resolve_groups(
                            self.struct, {"select_atoms": slide_atoms}
                        )
                        if len(groups) != 2:
                            raise ValueError('Exactly two nonempty partition groups are required')
                        if len(groups) == 2:
                            return self._checked_partition(groups[-1].indices, groups[0].indices)
                    mobile = np.array(
                        AtomSelector.parse_index_expression(
                            slide_atoms, num_atoms, self.struct.elements
                        ),
                        dtype=int,
                    )
                else:
                    mobile = np.asarray(slide_atoms, dtype=int)
                fixed = np.setdiff1d(all_indices, mobile)
                return self._checked_partition(mobile, fixed)

            if fixed_atoms is not None:
                if isinstance(fixed_atoms, str):
                    if ";" in fixed_atoms:
                        groups = AtomSelector.resolve_groups(
                            self.struct, {"select_atoms": fixed_atoms}
                        )
                        if len(groups) != 2:
                            raise ValueError('Exactly two nonempty partition groups are required')
                        if len(groups) == 2:
                            return self._checked_partition(groups[-1].indices, groups[0].indices)
                    fixed = np.array(
                        AtomSelector.parse_index_expression(
                            fixed_atoms, num_atoms, self.struct.elements
                        ),
                        dtype=int,
                    )
                else:
                    fixed = np.asarray(fixed_atoms, dtype=int)
                mobile = np.setdiff1d(all_indices, fixed)
                return self._checked_partition(mobile, fixed)

        # 2. Manual mode or multi-channel semicolon partitioning via AtomSelector.resolve_groups
        has_selector = self._has_active_selector_params(params)
        if params is not None and has_selector:
            groups: List[AtomGroup] = AtomSelector.resolve_groups(self.struct, params)
            if len(groups) > 1 and (
                len(groups) != 2 or any(len(group.indices) == 0 for group in groups)
            ):
                raise ValueError('Exactly two nonempty partition groups are required')
            valid_groups = [g for g in groups if len(g.indices) > 0]
            # Multi-channel semicolon expression (e.g., select_z_range = '0, 7.5 ; 7.5, 15')
            if len(valid_groups) >= 2:
                fixed = valid_groups[0].indices
                mobile = valid_groups[-1].indices
                return self._checked_partition(mobile, fixed)
            # Single-group expression when layer_mode == 'manual'
            if layer_mode.lower() == "manual" and len(valid_groups) == 1:
                if len(valid_groups[0].indices) < num_atoms:
                    mobile = valid_groups[0].indices
                    fixed = np.setdiff1d(all_indices, mobile)
                    return self._checked_partition(mobile, fixed)

        if layer_mode == 'manual':
            raise ValueError('Manual partitioning requires explicit atom selections')

        # 3. Automated topological routing by van der Waals layer gap
        if self.total_layers <= 1:
            values = self._normal_positions(self.struct)
            unique = np.unique(np.round(values, 8))
            if len(unique) < 2:
                raise ValueError('No normal layer separation exists; specify a '
                                 'physically layered input')
            midpoints = (unique[:-1] + unique[1:]) * .5
            middle = (unique[0] + unique[-1]) * .5
            cut = midpoints[np.argmin(np.abs(midpoints - middle))]
            warnings.warn('No interlayer gap exceeded z_gap_threshold; using a '
                          'central gap. Verify or explicitly set the partition.',
                          UserWarning)
            mobile = np.flatnonzero(values > cut)
            fixed = np.flatnonzero(values < cut)
            if str(slide_layer).lower() in ('0', 'bottom', 'lower'):
                mobile, fixed = fixed, mobile
            elif str(slide_layer).lower() not in ('1', 'top', 'upper'):
                raise ValueError('Central-gap partitioning has only layers 0 and 1')
            return self._checked_partition(mobile, fixed)

        target_idx: int
        if isinstance(slide_layer, str):
            if slide_layer.lower() in ('top', 'upper'):
                target_idx = self.total_layers - 1
            elif slide_layer.lower() in ('bottom', 'lower'):
                target_idx = 0
            else:
                target_idx = int(slide_layer)
        else:
            target_idx = int(slide_layer)
        if not 0 <= target_idx < self.total_layers:
            raise ValueError('slide_layer is outside the detected layer range')

        mobile = np.array(self.layer_map.get(target_idx, []), dtype=int)
        fixed = np.setdiff1d(all_indices, mobile)
        return self._checked_partition(mobile, fixed)

    def get_relative_offset(
        self, mobile_indices: np.ndarray, fixed_indices: np.ndarray, slip_axes: Tuple[int, int]
    ) -> Tuple[float, float]:
        """
        Return a species-preserving in-plane translation between layer motifs.

        Ambiguous or inequivalent motifs raise rather than inventing an origin
        from the undefined circular mean of a uniform periodic supercell.
        """
        mobile_indices, fixed_indices = self._checked_partition(
            mobile_indices, fixed_indices,
        )
        mobile_elements = np.asarray(self.struct.elements)[mobile_indices]
        fixed_elements = np.asarray(self.struct.elements)[fixed_indices]
        if (len(mobile_indices) != len(fixed_indices)
                or sorted(mobile_elements) != sorted(fixed_elements)):
            raise ValueError('AA calibration requires species-matched layer motifs')
        frac = self.struct.frac_coords[:, list(slip_axes)]
        mobile = frac[mobile_indices]
        fixed = frac[fixed_indices]
        reference_species = fixed_elements[0]
        candidates = mobile[mobile_elements == reference_species] - fixed[0]
        basis = self.struct.lattice[list(slip_axes)][:, list(slip_axes)]
        tolerance = 1e-5
        radius = tolerance * np.linalg.norm(np.linalg.inv(basis), ord=2)
        species_data = {}
        for species in np.unique(fixed_elements):
            bottom = fixed[fixed_elements == species] % 1.
            species_data[species] = (bottom, cKDTree(bottom, boxsize=1.))
        candidates = sorted(candidates, key=lambda candidate: (
            np.linalg.norm(((candidate + .5) % 1 - .5) @ basis),
            tuple(candidate % 1),
        ))
        for candidate in candidates:
            valid = True
            for species, (bottom, tree) in species_data.items():
                top = (mobile[mobile_elements == species] - candidate) % 1.
                neighbors = tree.query_ball_point(top, radius * (1 + 1e-10))
                if any(not matches for matches in neighbors):
                    valid = False
                    break
                rows, columns = [], []
                for index, choices in enumerate(neighbors):
                    delta = top[index] - bottom[choices]
                    delta -= np.round(delta)
                    distances = np.linalg.norm(delta @ basis, axis=1)
                    selected = np.asarray(choices)[distances <= tolerance]
                    rows.extend([index] * len(selected))
                    columns.extend(selected.tolist())
                    if len(rows) > 4_000_000:
                        raise ValueError('AA matching graph is excessively ambiguous')
                graph = csr_matrix(
                    (np.ones(len(rows)), (rows, columns)),
                    shape=(len(top), len(bottom)),
                )
                matching = maximum_bipartite_matching(graph, perm_type='column')
                if np.any(matching < 0):
                    valid = False
                    break
            if valid:
                # The first valid candidate is the deterministic nearest shift.
                return tuple(float(value) for value in candidate % 1.)
        raise ValueError('Layer motifs are not related by a species-preserving '
                         'in-plane translation; AA alignment is not defined')

    def calibrate_aa_alignment(
        self, mobile_indices: np.ndarray, fixed_indices: np.ndarray, slip_axes: Tuple[int, int]
    ) -> Tuple[Structure, Tuple[float, float]]:
        """
        Subtracts the initial relative in-plane offset to set the standard AA-stacking
        as the reference zero origin (u=0, v=0).

        Returns
        -------
        Tuple[Structure, Tuple[float, float]]
            - Calibrated Structure instance.
            - Initial relative offset (u0, v0) prior to calibration.
        """
        self.aa_calibrated = False
        try:
            u0, v0 = self.get_relative_offset(
                mobile_indices, fixed_indices, slip_axes,
            )
        except ValueError as error:
            warnings.warn(f'AA calibration skipped: {error}', UserWarning)
            return self.struct.copy(), (0., 0.)
        self.aa_calibrated = True
        new_struct = self.struct.copy()
        ax0, ax1 = slip_axes

        delta0 = (-u0 + 0.5) % 1.0 - 0.5
        delta1 = (-v0 + 0.5) % 1.0 - 0.5

        # Compatibility and Cartesian-storage getters return copies. Commit
        # through the setter so calibration changes the returned structure.
        calibrated_frac = new_struct.frac_coords.copy()
        calibrated_frac[mobile_indices, ax0] = (
            calibrated_frac[mobile_indices, ax0] + delta0
        ) % 1.0
        calibrated_frac[mobile_indices, ax1] = (
            calibrated_frac[mobile_indices, ax1] + delta1
        ) % 1.0
        new_struct.frac_coords = calibrated_frac

        return new_struct, (u0, v0)

    def compute_corrugation(
        self, struct: Structure, mobile_indices: np.ndarray, fixed_indices: np.ndarray
    ) -> float:
        """
        Computes the average vertical interlayer distance d_z between the centroid
        of the sliding layer and the centroid of the substrate layer.
        """
        z_vals = self._normal_positions(struct)
        if len(mobile_indices) > 0 and len(fixed_indices) > 0:
            z_top = float(np.mean(z_vals[mobile_indices]))
            z_bot = float(np.mean(z_vals[fixed_indices]))
            return float(abs(z_top - z_bot))
        return 0.0


__all__ = ["circular_mean_fractional", "LayerAnalyzer"]
