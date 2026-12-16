# -*- coding: utf-8 -*-
# PRESERVED CODE NOTICE - DO NOT DELETE: Architectural Core
# [GridSurfaceData Dual Physics Container, GridSurfaceReader Multi-Format Parser,
#  GridSurfaceWriter Exporter, GridInterpolator Sinc and Spline Resampling Engine,
#  GridSurfaceAnalysis Topological Mesh Engine, Adaptive Voronoi Brillouin Zone Tessellator,
#  Dynamic Bravais Lattice Neighbor Detector, Structure-Aware 2D SeeK-path Node Integrator,
#  Multi-Property Isolated Bounds Mapper, Orbital Weight Normalizer, 2D Iso-Energy Contour,
#  Dynamic Energy Shift Modulator, Adaptive Extended BZ & Parallelogram Tessellator].
# Future refactoring must preserve all mathematical formulations, file format dispatch
# registries, and public API interfaces intact.

r"""
grid_surface.py - High-Performance 2D Periodic Grid Surface & Band Manifold Analysis Engine.

Core Physics and Mathematical Formulations:
1. Dynamic Bravais Lattice Voronoi Facet-Neighbor Detection:
   Identifies the exact geometric coordination shell of the central Wigner-Seitz cell (0, 0)
   by analyzing Voronoi ridges across the 2D reciprocal lattice.
   - Hexagonal & Centered-Rectangular lattices: 6 facet-sharing neighbors -> 7-Cell Rosette Cluster.
   - Square & Primitive Rectangular lattices: 4 facet-sharing neighbors -> 5-Cell Cross Cluster.
   - Oblique lattices: Adaptively 4 or 6 facet-sharing neighbors depending on metric tensors.
   Eliminates artificial point-group symmetry breaking on non-hexagonal 2D crystal lattices.

2. Direct Structure to Reciprocal Metric Lattice Transformation:
   $$\mathbf{B} = 2\pi (\mathbf{A}^{-1})^T$$
   Derives exact reciprocal lattice vectors from the true crystal Structure instance,
   enabling genuine space-group symmetry identification, Bravais classification,
   and accurate in-plane high-symmetry k-path routing.

3. Group Velocity Vector Field:
   $$\mathbf{v}_g(\mathbf{k}) = \frac{1}{\hbar} \nabla_{\mathbf{k}} E(\mathbf{k})$$
   Evaluated via periodic finite-difference numerical gradients across 2D reciprocal grids.

4. Covariant Metric Lattice Basis Transformation (Non-Orthogonal In-Plane Cell):
   $$\nabla_{\mathbf{k}} E = \nabla_{\mathbf{u}} E \cdot (\mathbf{B}_{2D}^{-1})^T$$
   where $\mathbf{B}_{2D}$ is the $2 \times 2$ matrix with in-plane reciprocal lattice
   vectors $(\mathbf{b}_1, \mathbf{b}_2)$ as rows, and $\mathbf{u} \in [0, 1]^2$
   represents fractional reciprocal coordinates.

5. 1st Wigner-Seitz Brillouin Zone (2D Voronoi) Nearest-Center Distance Masking:
   $$|\mathbf{k} - \mathbf{0}| \le |\mathbf{k} - \mathbf{G}|, \quad \forall \mathbf{G} \in \mathcal{L}^*$$
   Evaluated via supercell expansion and nearest-neighbor query using cKDTree
   against all dynamically determined adjacent reciprocal lattice translation centers.

6. Effective Mass Curvature Tensor (Isotropic Trace of Hessian):
   $$\text{Tr}(\mathbf{H}) = \nabla_{\mathbf{k}}^2 E(\mathbf{k}) = \frac{\partial^2 E}{\partial k_x^2} + \frac{\partial^2 E}{\partial k_y^2}$$
   Inversely proportional to carrier effective mass: $(m^*)^{-1} = \frac{1}{\hbar^2} \frac{\partial^2 E}{\partial k^2}$.

7. Orbital Projection Character Weight:
   $$P_{n\mathbf{k}} = |\langle \phi_{\text{orb}} | \psi_{n\mathbf{k}} \rangle|^2 \in [0, 1]$$
   Strictly bracketed to the physical range $[0.0, 1.0]$ for scientific colormapping.

8. 2D Iso-Energy Cross-Section Contour & Onsager Quantum Frequency:
   $$S_F = \frac{1}{2} \left| \oint_{\mathcal{C}} (k_x \, dk_y - k_y \, dk_x) \right|$$
   $$F = \frac{\hbar}{2\pi e} S_F$$
   where $S_F$ is the enclosed area of the 2D Fermi contour loop in $\text{\AA}^{-2}$.
"""

from __future__ import annotations

import base64
import collections
import functools
import io
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union, Literal

import numpy as np

# --- Scientific Computing Dependencies ---
try:
    from scipy.spatial import Delaunay, Voronoi, cKDTree
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False

try:
    from skimage import measure
    _HAS_SKIMAGE = True
except ImportError:
    _HAS_SKIMAGE = False


# --- Crystallographic K-Path Analysis Dependency ---
try:
    from canvas.geometry.analysis.structure_kpath import KPath, KPath_2D
    _HAS_STRUCTURE_KPATH = True
except ImportError:
    try:
        from canvas.geometry.analysis.structure_kpath import KPath, KPath_2D
        _HAS_STRUCTURE_KPATH = True
    except ImportError:
        _HAS_STRUCTURE_KPATH = False

# --- Physical Constants & Unit Conversion Factors ---
RYD2EV = 13.605693122994
HBAR = 1.054571817e-34          # Reduced Planck constant in J*s
E_CHARGE = 1.602176634e-19      # Elementary electric charge in C
EV_TO_JOULE = 1.602176634e-19   # 1 eV in Joules
ANG_TO_METER = 1.0e-10          # 1 Angstrom in meters
ONSAGER_FACTOR = (HBAR / (2.0 * np.pi * E_CHARGE)) * 1.0e20  # Tesla * Angstrom^2


def _periodic_cartesian_gradient(values: np.ndarray, basis: np.ndarray) -> np.ndarray:
    r"""Return an owned Cartesian gradient of a borrowed periodic scalar plane.

    Args:
        values: Finite scalar samples (nx, ny), C logical order, without duplicate
            endpoints; each count is at least two. Scalar units are unchanged.
        basis: Finite nonsingular (2, 2) matrix of physical row vectors, in angstrom
            for real space or inverse angstrom for reciprocal space.
    Returns:
        Float64 (nx, ny, 2) gradient in scalar units divided by basis length units.
        Neither input is mutated. No SI velocity factor is applied here.
    Raises:
        ValueError: Invalid plane/basis shape, nonfinite data or singular basis.
    Equations:
        D_i E = N_i (E[i+1]-E[i-1])/2 with periodic wrap. For row coordinates r=uR,
        grad_r E = (D_u E,D_v E) R^(-T). This is second-order finite differencing,
        including seams; its Nyquist mode has the centered derivative's zero response.
    Usage:
        gradient = _periodic_cartesian_gradient(energy, np.stack([data.v1, data.v2]))
    """
    values = np.asarray(values, dtype=np.float64)
    basis = np.asarray(basis, dtype=np.float64)
    if values.ndim != 2 or min(values.shape) < 2 or not np.all(np.isfinite(values)):
        raise ValueError("Derivative requires a finite periodic plane with at least two samples per axis.")
    if basis.shape != (2, 2) or not np.all(np.isfinite(basis)):
        raise ValueError("Derivative basis must be a finite nonsingular 2x2 row matrix.")
    # Solve B*g=D by max-scaled partial-pivot LU; do not square the condition
    # number or replace the native general embedded-plane COD owner.
    scale = float(np.max(np.abs(basis)))
    if scale == 0:
        raise ValueError("Derivative basis must be nonsingular.")
    lu = basis / scale
    swapped = abs(float(lu[1, 0])) > abs(float(lu[0, 0]))
    if swapped:
        lu = lu[[1, 0]].copy()
    if lu[0, 0] == 0:
        raise ValueError("Derivative basis must be nonsingular.")
    multiplier = float(lu[1, 0]) / float(lu[0, 0])
    diagonal = float(lu[1, 1]) - multiplier * float(lu[0, 1])
    if diagonal == 0:
        raise ValueError("Derivative basis must be nonsingular.")
    fractional = [
        (np.roll(values, -1, axis) - np.roll(values, 1, axis)) * count / 2
        for axis, count in enumerate(values.shape)
    ]
    first, second = fractional[::-1] if swapped else fractional
    first, second = first / scale, second / scale
    gy = (second - multiplier * first) / diagonal
    gx = (first - float(lu[0, 1]) * gy) / float(lu[0, 0])
    return np.stack([gx, gy], axis=-1)


def _published_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute oriented area-weighted normals of published float32 geometry in float64.

    Args: vertices: (N,3) published positions; faces: (M,3) zero-based oriented indices.
    Returns: Owned float32 (N,3) unit normals; degenerate vertex fans remain zero.
        Corner-major face sums preserve deterministic rounding. Inputs are unchanged.
    Usage: Both single and batch mesh publication call this shared numerical owner.
    """
    points = vertices.astype(np.float64)
    normals = np.zeros_like(points)
    if len(faces):
        d10 = points[faces[:, 1]] - points[faces[:, 0]]
        d20 = points[faces[:, 2]] - points[faces[:, 0]]
        face_normals = np.column_stack([
            d10[:, 1] * d20[:, 2] - d10[:, 2] * d20[:, 1],
            d10[:, 2] * d20[:, 0] - d10[:, 0] * d20[:, 2],
            d10[:, 0] * d20[:, 1] - d10[:, 1] * d20[:, 0],
        ])
        for corner in range(3):
            np.add.at(normals, faces[:, corner], face_normals)
        lengths = np.sqrt(normals[:, 0]**2 + normals[:, 1]**2 + normals[:, 2]**2)
        normals = np.divide(normals, lengths[:, None], out=np.zeros_like(normals),
                            where=lengths[:, None] > 1e-12)
    return normals.astype(np.float32)


def _canonical_contours(contours: List[np.ndarray]) -> List[np.ndarray]:
    """Rotate closed loops without reversing orientation; sort lossless point records.

    Args: contours: Owned polylines (K,2), closed lines repeat their first point.
    Returns: New ordered list retaining every coordinate and open-line direction.
    Usage: Contour publication calls this before physical area reduction.
    """
    result = []
    for points in contours:
        if len(points) > 1 and np.array_equal(points[0], points[-1]):
            body = points[:-1]
            offset = min(range(len(body)), key=lambda i: tuple(body[i]))
            body = np.roll(body, -offset, axis=0)
            points = np.vstack([body, body[0]])
        result.append(points)
    return sorted(result, key=lambda points: tuple(map(tuple, points)))


def to_base64_string(numpy_array: np.ndarray, data_type=np.float32) -> str:
    """Encodes a contiguous NumPy array into a Base64 ASCII string for WebGL ingestion."""
    return base64.b64encode(np.ascontiguousarray(numpy_array, dtype=data_type).tobytes()).decode("ascii")


def _create_reciprocal_pseudo_structure(
    reciprocal_lattice: np.ndarray, filename: str, real_lattice: Optional[np.ndarray] = None
) -> Any:
    """
    Build an owned H pseudo-host, retaining a known direct row lattice exactly.

    Args: reciprocal_lattice: (3,3) inverse-angstrom rows. filename: comment label.
        real_lattice: Optional already known (3,3) angstrom rows; no reciprocal
            roundtrip is performed when supplied. Inputs are borrowed unchanged.
    Returns: Independent Structure, or None if the structural model is unavailable.
    Formula: When A is absent only, A=2*pi*B^(-T).
    Usage: _create_reciprocal_pseudo_structure(B, filename, A).
    """
    try:
        from canvas.geometry.structures.model import Structure
    except ImportError:
        try:
            from canvas.geometry.structures.model import Structure
        except ImportError:
            return None

    if real_lattice is None:
        inv_b = np.linalg.inv(reciprocal_lattice)
        real_lattice = 2.0 * np.pi * inv_b.T

    return Structure(
        lattice=real_lattice,
        species=["H"],
        coords=np.array([[0.0, 0.0, 0.0]]),
        coords_are_cartesian=False,
        comment=f"Dual Real-Space Primitive Cell Fallback for {filename}",
    )


# ==============================================================================
# 1. GridInterpolator (2D Sinc & Spline Resampling Engine)
# ==============================================================================

class GridInterpolator:
    """High-fidelity 2D spatial interpolation engine via Sinc and Splines."""

    @staticmethod
    def interpolate_2d_sinc(field_2d: np.ndarray, target_nx: int, target_ny: int) -> np.ndarray:
        r"""Refine a periodic scalar plane with symmetric real Fourier modes.

        Args:
            field_2d (numpy.ndarray): Shape (nx, ny), arbitrary scalar units.
                Samples occur at (j/nx, k/ny), without repeated endpoints.
            target_nx (int): Positive target extent of array axis zero, >= nx.
            target_ny (int): Positive target extent of array axis one, >= ny.

        Returns:
            numpy.ndarray: Independent (target_nx, target_ny) array, same dtype
                and units. No input mutation. Integer output casts truncate.
                Same-shape calls copy all values; refinement publishes the real
                periodic interpolation of the real scalar component for complex input.
                Imaginary Nyquist components no longer create spurious real sine modes.

        Equations:
            X[k] = sum_j x[j] exp(-2*pi*i*j*k/N). The inverse divides by M;
            multiplying by M/N per axis preserves the mean, not the sample sum.
            Keep signed frequencies at k and M-k. Refining an even axis splits
            its Nyquist coefficient equally between +/-N/2; two-axis Nyquist
            corners split along both axes. The existing real periodic owner
            handles DC alignment and these conjugate pairs without shifted pads.

        Raises:
            ValueError: Wrong rank, invalid extents or attempted downsampling.
            TypeError: Target counts are not integer indices.
            MemoryError: Output or FFT workspace cannot be allocated.

        Example:
            >>> GridInterpolator.interpolate_2d_sinc(np.ones((5, 5)), 8, 8).shape
            (8, 8)
        """
        nx, ny = field_2d.shape
        if (nx, ny) == (target_nx, target_ny):
            return field_2d.copy()
        if target_nx < nx or target_ny < ny:
            raise ValueError("Sinc interpolation requires refinement dimensions.")
        from canvas.geometry.fields.fourier_resampling import resample_periodic

        return resample_periodic(field_2d.real, (target_nx, target_ny)).astype(field_2d.dtype)

    @staticmethod
    def interpolate_2d_spline(field_2d: np.ndarray, target_nx: int, target_ny: int) -> np.ndarray:
        """Resample a real uniform plane by separable not-a-knot cubic interpolation.

        Args: field_2d: (nx,ny) real samples at inclusive uniform endpoints.
            target_nx, target_ny: Positive output counts; refined axes require n>=4.
        Returns: Owned output in the input dtype and logical x/y order; no mutation.
            An unchanged shape returns an exact copy, including small axes.
        Equations: D is the second derivative with respect to sample index, not
            physical length: D[i-1]+4D[i]+D[i+1]=6*(y[i+1]-2y[i]+y[i-1]).
            Not-a-knot elimination sets D[1]=delta2[1], D[n-2]=delta2[n-2];
            endpoint D values extrapolate linearly. The interior Thomas solve
            is strictly diagonally dominant, with O(n) work/storage per line.
        Raises: ValueError for refined source axes below four or nonpositive targets.
        Usage: GridInterpolator.interpolate_2d_spline(values, 80, 80).
        """
        nx, ny = field_2d.shape
        if (nx, ny) == (target_nx, target_ny):
            return field_2d.copy()

        if min(nx, ny) < 4:
            raise ValueError("Cubic grid spline requires at least four samples per axis")
        if min(target_nx, target_ny) < 1:
            raise ValueError("Spline target sizes must be positive")
        data = np.asarray(field_2d, dtype=np.float64)
        for axis, target in enumerate((target_nx, target_ny)):
            y = np.moveaxis(data, axis, 0)
            n = len(y)
            second = np.zeros_like(y)
            delta = y[2:] - 2.0 * y[1:-1] + y[:-2]
            second[1], second[-2] = delta[0], delta[-1]
            if n > 4:
                rhs = 6.0 * delta[1:-1]
                rhs[0] -= second[1]
                rhs[-1] -= second[-2]
                diagonal = np.full(n - 4, 4.0)
                for i in range(1, n - 4):
                    multiplier = 1.0 / float(diagonal[i - 1])
                    diagonal[i] -= multiplier
                    rhs[i] -= multiplier * rhs[i - 1]
                second[-3] = rhs[-1] / float(diagonal[-1])
                for i in range(n - 6, -1, -1):
                    second[i + 2] = (rhs[i] - second[i + 3]) / float(diagonal[i])
            second[0] = 2.0 * second[1] - second[2]
            second[-1] = 2.0 * second[-2] - second[-3]
            output = np.empty((target,) + y.shape[1:], dtype=float)
            for j in range(target):
                p = 0.0 if target == 1 else float(j) * (n - 1) / (target - 1)
                lo = min(int(p), n - 2)
                t, u = p - lo, 1.0 - (p - lo)
                output[j] = (u * y[lo] + t * y[lo + 1]
                             + ((u*u*u-u) * second[lo]
                                + (t*t*t-t) * second[lo + 1]) / 6.0)
            data = np.moveaxis(output, 0, axis)
        return data.astype(field_2d.dtype)


# ==============================================================================
# 2. GridSurfaceData (Dual Physics Container: Grid Fields + Structural Model)
# ==============================================================================

class GridSurfaceData:
    """
    Mathematical and physical container for 2D periodic grid surfaces.
    Guarantees strict immunity of embedded lattice metrics against external overwriting.
    """
    def __init__(
        self,
        lattice_vectors: Optional[Union[List[List[float]], np.ndarray]] = None,
        grid_dim: Tuple[int, int] = (48, 48),
        fields: Optional[np.ndarray] = None,
        energy_shift: float = 0.0,
        space: Literal["reciprocal", "real"] = "reciprocal",
        channel_names: Optional[List[str]] = None,
        extra_weights: Optional[Dict[str, np.ndarray]] = None,
        structure: Optional[Any] = None,
        filename: str = "surface_data.grd",
        has_embedded_lattice: bool = False,
        primary_property: str = "",
        primary_property_unit: str = "",
    ):
        self.primary_property = primary_property
        self.primary_property_unit = primary_property_unit
        self.filename = filename
        self.grid_dim = tuple(grid_dim)
        self.energy_shift = float(energy_shift)
        self.space: Literal["reciprocal", "real"] = "real" if space.lower() == "real" else "reciprocal"
        self.structure = structure
        self.has_embedded_lattice = bool(has_embedded_lattice)

        if fields is None:
            raise ValueError("fields array must be provided.")
        self.fields = np.array(fields, dtype=np.float64)
        if self.fields.ndim != 3:
            raise ValueError("fields must be a 3D array of shape (N_bands, nx, ny).")

        num_channels = len(self.fields)
        self.channel_names = channel_names or [f"Band {i + 1}" for i in range(num_channels)]

        self.extra_weights: Dict[str, np.ndarray] = {}
        if extra_weights:
            for k, v in extra_weights.items():
                clean_key = "orbital_weight" if k in ["p_z", "pz", "orbital_pz", "projection"] else k
                self.extra_weights[clean_key] = np.array(v, dtype=np.float64)

        if self.structure is not None and hasattr(self.structure, "lattice_vectors") and not self.has_embedded_lattice:
            self.lattice_vectors = np.array(self.structure.lattice_vectors, dtype=np.float64)
        elif lattice_vectors is not None:
            self.lattice_vectors = np.array(lattice_vectors, dtype=np.float64)
        else:
            a = 2.46
            self.lattice_vectors = np.array([
                [a, 0.0, 0.0],
                [-0.5 * a, np.sqrt(3.0) / 2.0 * a, 0.0],
                [0.0, 0.0, 15.0]
            ], dtype=np.float64)

        self._recompute_metric_tensors()

    def _recompute_metric_tensors(self) -> None:
        """Recomputes reciprocal and real metric tensors and basis vectors: B = 2*pi*(A^-1)^T."""
        self.real_lattice = self.lattice_vectors
        self.reciprocal_lattice = 2.0 * np.pi * np.linalg.inv(self.lattice_vectors).T
        self.reciprocal_lattice_2d = self.reciprocal_lattice[0:2, 0:2]

        if self.space == "real":
            self.v1 = self.real_lattice[0, :2]
            self.v2 = self.real_lattice[1, :2]
            self.length_unit = r"\mathrm{\AA}"
            self.axis_labels = {"x": r"x\ (\mathrm{\AA})", "y": r"y\ (\mathrm{\AA})"}
            self.default_val_name = "Potential"
        else:
            self.v1 = self.reciprocal_lattice[0, :2]
            self.v2 = self.reciprocal_lattice[1, :2]
            self.length_unit = r"\mathrm{\AA}^{-1}"
            self.axis_labels = {"x": r"k_x\ (\mathrm{\AA}^{-1})", "y": r"k_y\ (\mathrm{\AA}^{-1})"}
            self.default_val_name = "Energy (eV)"

    def update_structure(self, structure: Any) -> None:
        """
        Updates the host structural model.
        Strictly bypassed if self.has_embedded_lattice is True to preserve native .grd basis vectors.
        """
        if self.has_embedded_lattice:
            return
        if structure is None:
            return
        self.structure = structure
        if hasattr(structure, "lattice_vectors"):
            self.lattice_vectors = np.array(structure.lattice_vectors, dtype=np.float64)
            self._recompute_metric_tensors()

    def update_lattice(self, lattice_vectors: Union[List[List[float]], np.ndarray], force: bool = False) -> None:
        """
        Explicitly updates lattice vectors.
        Strictly blocked if has_embedded_lattice is True unless force is explicitly set.
        """
        if self.has_embedded_lattice and not force:
            return
        self.lattice_vectors = np.array(lattice_vectors, dtype=np.float64)
        self._recompute_metric_tensors()
        if self.structure is None:
            self.structure = _create_reciprocal_pseudo_structure(self.reciprocal_lattice, self.filename)

    @property
    def num_bands(self) -> int:
        return self.fields.shape[0]

    @property
    def cell_area(self) -> float:
        return float(abs(self.v1[0] * self.v2[1] - self.v1[1] * self.v2[0]))

    def shift_energy_level(self, new_shift: float) -> None:
        self.energy_shift = float(new_shift)

    def compute_group_velocity(self, band_idx: int) -> np.ndarray:
        """Return owned periodic band velocity (2,nx,ny), component first, in m/s.

        band_idx is zero-based. Fields are energies in eV and the cached reciprocal
        in-plane rows are in inverse angstrom. Centered derivatives use actual plane
        counts and inverse-transpose covector mapping, including skew cells and seams.
        Source fields/metrics are unchanged; invalid indices raise IndexError and
        malformed planes/bases raise ValueError. Example: data.compute_group_velocity(0).
        """
        if not (0 <= band_idx < self.num_bands):
            raise IndexError(f"Band index {band_idx} out of range [0, {self.num_bands - 1}].")

        e_grid = self.fields[band_idx]
        v_cart_grid = _periodic_cartesian_gradient(e_grid, self.reciprocal_lattice_2d)

        v_cart = v_cart_grid.transpose(2, 0, 1)
        ev_a_to_ms = (EV_TO_JOULE * ANG_TO_METER) / HBAR
        return v_cart * ev_a_to_ms


PeriodicGridSurfaceData = GridSurfaceData


# ==============================================================================
# 3. GridSurfaceReader (Multi-Format Deserializer Engine)
# ==============================================================================

def extract_lattice_from_grd_header(
    header_lines: List[str]
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Extracts reciprocal lattice basis vectors B from .grd header metadata and computes
    the corresponding dual direct lattice matrix A: A = 2 * pi * (B^-1)^T.
    """
    basis_vectors: List[List[float]] = []

    for line in header_lines:
        line_clean = line.strip()
        if re.search(r"^#\s*(BASIS_V\d|b\d|lattice_vector\d|v\d)\s*[:=]", line_clean, re.IGNORECASE):
            parts_str = re.split(r"[:=]", line_clean, maxsplit=1)[-1].strip()
            parts = parts_str.split()
            if len(parts) >= 3:
                try:
                    basis_vectors.append([float(parts[0]), float(parts[1]), float(parts[2])])
                except ValueError:
                    continue

    if len(basis_vectors) == 2:
        b1 = np.array(basis_vectors[0], dtype=np.float64)
        b2 = np.array(basis_vectors[1], dtype=np.float64)
        b3 = np.cross(b1, b2)
        norm_b3 = float(np.linalg.norm(b3))
        if norm_b3 > 1e-8:
            b3 = (b3 / norm_b3) * (2.0 * np.pi / 20.0)
        else:
            b3 = np.array([0.0, 0.0, 2.0 * np.pi / 20.0], dtype=np.float64)
        basis_vectors.append(b3.tolist())

    if len(basis_vectors) == 3:
        b_mat = np.array(basis_vectors, dtype=np.float64)
        try:
            inv_b = np.linalg.inv(b_mat)
            a_mat = 2.0 * np.pi * inv_b.T
            return b_mat, a_mat
        except np.linalg.LinAlgError:
            return None, None

    return None, None


class GridSurfaceReader:
    """Deserializer engine constructing GridSurfaceData with protected metric locks."""

    _format_readers = {
        "grd": "_from_grd",
        "txt": "_from_grd",
        "dat": "_from_grd",
    }

    @classmethod
    def get_supported_formats(cls) -> List[str]:
        return sorted(list(set(cls._format_readers.keys())))

    @classmethod
    def from_file(
        cls,
        filepath: Union[str, Path],
        fmt: Optional[str] = None,
        structure: Optional[Any] = None,
    ) -> GridSurfaceData:
        fp = Path(filepath)
        if not fp.is_file():
            raise FileNotFoundError(f"Grid surface file not found: {fp}")

        file_format = fmt.lower() if fmt else fp.suffix.lstrip(".").lower()
        reader_method = cls._format_readers.get(file_format, "_from_grd")
        reader_func = getattr(cls, reader_method)
        return reader_func(fp, structure=structure)

    @classmethod
    def _from_grd(cls, filepath: Path, structure: Optional[Any] = None) -> GridSurfaceData:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        return cls.from_string(content, filename=filepath.name, structure=structure)

    @classmethod
    def from_string(
        cls,
        content_str: str,
        filename: str = "uploaded_surface.grd",
        structure: Optional[Any] = None,
    ) -> GridSurfaceData:
        from .spin_texture_grd import read_spin_grid, spin_grid_dimension

        spin_dimensions = spin_grid_dimension(content_str[:8192])
        if spin_dimensions == 3:
            raise ValueError("Load 3D VASPKIT spin texture GRD as a Fermi surface")
        if spin_dimensions == 2:
            shape, band, basis, samples = read_spin_grid(content_str, 2)
            lattice = 2 * np.pi * np.linalg.inv(basis).T
            result = GridSurfaceData(
                lattice_vectors=lattice,
                grid_dim=shape,
                fields=samples[:, 2].reshape(1, *shape),
                channel_names=[f"Band {band}"],
                extra_weights={
                    f"spin_{axis}": samples[:, index].reshape(shape)
                    for index, axis in enumerate("xyz", start=3)
                },
                structure=_create_reciprocal_pseudo_structure(basis, filename, lattice),
                filename=filename,
                has_embedded_lattice=True,
                primary_property="energy",
                primary_property_unit="eV",
            )
            result.grid_coordinates = samples[:, :2].reshape(*shape, 2)
            return result

        lines = content_str.strip().splitlines()
        if not lines:
            raise ValueError(f"Empty content in {filename}")

        channel_names: List[str] = []
        grid_nx, grid_ny = 0, 0
        number_of_bands = 0
        energy_shift = 0.0

        header_lines = [l for l in lines if l.strip().startswith("#")]

        primary_property = primary_unit = ""
        for hline in header_lines:
            if not primary_property and hline.strip().lower().startswith("#properties:"):
                for descriptor in hline.split(":", 1)[1].split():
                    parts = descriptor.rstrip(",").split(":", 2)
                    if len(parts) == 3 and parts[0] and parts[1] == "1":
                        primary_property, primary_unit = parts[0], parts[2]
                        break
            m_nx = re.search(r"nx[:=]?\s*(\d+)", hline, re.IGNORECASE)
            m_ny = re.search(r"ny[:=]?\s*(\d+)", hline, re.IGNORECASE)
            m_nb = re.search(r"nbands[:=]?\s*(\d+)", hline, re.IGNORECASE)
            m_ef = re.search(r"e_fermi[:=]?\s*([+-]?\d+\.?\d*)", hline, re.IGNORECASE)

            if m_nx: grid_nx = int(m_nx.group(1))
            if m_ny: grid_ny = int(m_ny.group(1))
            if m_nb: number_of_bands = int(m_nb.group(1))
            if m_ef: energy_shift = float(m_ef.group(1))

            # Only a column-label row supplies channel names. In particular the
            # dimensions row '#nx: 2 ny: 2 nbands: 1' contains words, but no labels.
            if not any(tag in hline.lower() for tag in [
                "dimensions:", "representation:", "properties:", "python_load:",
                "nx:", "ny:", "nbands:", "e_fermi:", "basis_v1:", "basis_v2:",
            ]) and not any((m_nx, m_ny, m_nb, m_ef)):
                tokens = hline.replace("#", "").split()
                if len(tokens) >= 3 and any(re.search(r"[A-Za-z]", tok) for tok in tokens[2:]):
                    channel_names = tokens[2:]

        data_rows: List[List[float]] = []
        for line in lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            try:
                data_rows.append([float(t) for t in stripped.split()])
            except ValueError:
                continue

        data_matrix = np.array(data_rows, dtype=np.float64)
        if data_matrix.size == 0:
            raise ValueError(f"No numeric rows parsed from {filename}")

        total_cols = data_matrix.shape[1]
        if total_cols < 3:
            raise ValueError(f"Insufficient columns in {filename} (expected >= 3, found {total_cols}).")

        coord_cols = 2
        detected_nbands = total_cols - coord_cols
        if number_of_bands <= 0 or number_of_bands > detected_nbands:
            number_of_bands = detected_nbands

        total_pts = len(data_matrix)
        if grid_nx <= 0 or grid_ny <= 0 or grid_nx * grid_ny != total_pts:
            side = int(np.round(np.sqrt(total_pts)))
            if side * side == total_pts:
                grid_nx, grid_ny = side, side
            else:
                grid_nx = total_pts
                grid_ny = 1

        extra_weights_dict: Dict[str, np.ndarray] = {}
        is_interleaved = False
        if channel_names and len(channel_names) >= 2:
            if channel_names[0].endswith("_E") and channel_names[1].endswith("_W"):
                is_interleaved = True

        if is_interleaved:
            actual_active_bands = number_of_bands // 2
            energy_cols = data_matrix[:, coord_cols::2][:, :actual_active_bands]
            weight_cols = data_matrix[:, coord_cols + 1::2][:, :actual_active_bands]

            energy_bands_raw = energy_cols.reshape(grid_nx, grid_ny, actual_active_bands)
            fields = np.transpose(energy_bands_raw, (2, 0, 1))

            weight_bands_raw = weight_cols.reshape(grid_nx, grid_ny, actual_active_bands)
            extra_weights_dict["orbital_weight"] = np.clip(weight_bands_raw[:, :, 0], 0.0, 1.0)
            number_of_bands = actual_active_bands
        else:
            energy_bands_raw = data_matrix[:, coord_cols:coord_cols + number_of_bands].reshape(
                grid_nx, grid_ny, number_of_bands
            )
            fields = np.transpose(energy_bands_raw, (2, 0, 1))

        final_names: List[str] = []
        for i in range(number_of_bands):
            if i < len(channel_names):
                final_names.append(channel_names[i])
            else:
                final_names.append(f"Band {i + 1}")

        b_mat_header, a_mat_header = extract_lattice_from_grd_header(header_lines)

        has_embedded = False
        if a_mat_header is not None:
            host_struct = _create_reciprocal_pseudo_structure(b_mat_header, filename, a_mat_header)
            target_lattice = a_mat_header
            has_embedded = True
        elif structure is not None and hasattr(structure, "lattice_vectors"):
            target_lattice = np.array(structure.lattice_vectors, dtype=np.float64)
            host_struct = structure
            has_embedded = False
        else:
            a_default = 2.46
            target_lattice = np.array([
                [a_default, 0.0, 0.0],
                [-0.5 * a_default, np.sqrt(3.0) / 2.0 * a_default, 0.0],
                [0.0, 0.0, 15.0],
            ], dtype=np.float64)
            b_default = 2.0 * np.pi * np.linalg.inv(target_lattice).T
            host_struct = _create_reciprocal_pseudo_structure(b_default, filename, target_lattice)
            has_embedded = False

        return GridSurfaceData(
            lattice_vectors=target_lattice,
            grid_dim=(grid_nx, grid_ny),
            fields=fields,
            energy_shift=energy_shift,
            space="reciprocal",
            channel_names=final_names,
            extra_weights=extra_weights_dict,
            structure=host_struct,
            filename=filename,
            has_embedded_lattice=has_embedded,
            primary_property=primary_property,
            primary_property_unit=primary_unit,
        )


# ==============================================================================
# 4. GridSurfaceWriter (Multi-Format Serializer Engine)
# ==============================================================================

class GridSurfaceWriter:
    """Serializes GridSurfaceData to standard .grd format files."""

    def __init__(self, surface_data: GridSurfaceData):
        self.data = surface_data

    def to_grd_string(self) -> str:
        output = io.StringIO()
        nx, ny = self.data.grid_dim
        nbands = self.data.num_bands

        col_headers = "         ".join(self.data.channel_names)
        output.write(f"#Kx         Ky         {col_headers}\n")
        if self.data.primary_property:
            output.write(f"#Properties: {self.data.primary_property}:1:{self.data.primary_property_unit}\n")
        output.write(f"#nx:   {nx}   ny:   {ny}   nbands:    {nbands}\n")

        u = np.linspace(0.0, 1.0, nx, endpoint=False)
        v = np.linspace(0.0, 1.0, ny, endpoint=False)
        U, V = np.meshgrid(u, v, indexing="ij")

        b2d = self.data.reciprocal_lattice_2d
        kx = U * b2d[0, 0] + V * b2d[1, 0]
        ky = U * b2d[0, 1] + V * b2d[1, 1]

        for i in range(nx):
            for j in range(ny):
                line_tokens = [f"{kx[i, j]:12.6f}", f"{ky[i, j]:12.6f}"]
                for b in range(nbands):
                    line_tokens.append(f"{self.data.fields[b, i, j]:12.6f}")
                output.write("   ".join(line_tokens) + "\n")

        content = output.getvalue()
        output.close()
        return content

    def to_file(self, filepath: Union[str, Path]) -> None:
        content = self.to_grd_string()
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)


# ==============================================================================
# 5. Spatial Topology Cache Class
# ==============================================================================

class _SpatialTopology:
    """Cached Delaunay and Voronoi topology container."""
    __slots__ = (
        "target_nx",
        "target_ny",
        "min_u",
        "max_u",
        "min_v",
        "max_v",
        "num_tiles_u",
        "num_tiles_v",
        "mask",
        "kx",
        "ky",
        "faces",
        "active_idx",
        "wavevector",
    )

    def __init__(
        self,
        target_nx: int,
        target_ny: int,
        min_u: int,
        max_u: int,
        min_v: int,
        max_v: int,
        num_tiles_u: int,
        num_tiles_v: int,
        mask: np.ndarray,
        kx: np.ndarray,
        ky: np.ndarray,
        faces: np.ndarray,
        active_idx: np.ndarray,
        wavevector: np.ndarray,
    ):
        self.target_nx = target_nx
        self.target_ny = target_ny
        self.min_u = min_u
        self.max_u = max_u
        self.min_v = min_v
        self.max_v = max_v
        self.num_tiles_u = num_tiles_u
        self.num_tiles_v = num_tiles_v
        self.mask = mask
        self.kx = kx
        self.ky = ky
        self.faces = faces
        self.active_idx = active_idx
        self.wavevector = wavevector


# ==============================================================================
# 6. GridSurfaceAnalysis (Topological Mesh & Adaptive 2D KPath Engine)
# ==============================================================================

class GridSurfaceAnalysis:
    """High-performance 2D elevation manifold topological analysis engine."""

    _SUPPORTED_PROPERTIES = {
        "height": {
            "type": "energy",
            "label": "Band Energy",
            "unit": r"\text{eV}",
            "description": "Eigenvalue elevation surface",
            "scale_type": "sequential",
        },
        "velocity": {
            "type": "velocity",
            "label": r"Group Velocity (|\mathbf{v}_g|)",
            "unit": r"\text{m/s}",
            "description": "In-plane band dispersion gradient",
            "scale_type": "sequential",
        },
        "curvature": {
            "type": "curvature",
            "label": r"Curvature (\nabla^2 E)",
            "unit": r"\text{eV}\cdot\text{\AA}^2",
            "description": "Trace of the energy Hessian in physical in-plane coordinates",
            "scale_type": "diverging",
        },
        "wavevector": {
            "type": "wavevector",
            "label": r"Wavevector Magnitude (|\mathbf{k}|)",
            "unit": r"\text{\AA}^{-1}",
            "description": "Momentum distance from zone center Gamma",
            "scale_type": "sequential",
        },
        "orbital_weight": {
            "type": "weight",
            "label": "Orbital Weight",
            "unit": r"\text{Weight}",
            "description": "Projected localized orbital / Wannier character weight",
            "scale_type": "clamped_0_1",
        },
        "band_index": {
            "type": "index",
            "label": "Band Index",
            "unit": r"\text{Index}",
            "description": "Discrete band state index",
            "scale_type": "discrete",
        },
    }

    def __init__(self, surface_data: GridSurfaceData, structure: Optional[Any] = None):
        """
        Initializes the analysis engine.
        Guarantees that embedded metrics parsed from file headers are NEVER overwritten.
        """
        if not isinstance(surface_data, GridSurfaceData):
            raise TypeError("surface_data must be an instance of GridSurfaceData.")
        self.data = surface_data

        if getattr(surface_data, "has_embedded_lattice", False):
            self.structure = surface_data.structure
        else:
            self.structure = structure or surface_data.structure
            if self.structure is not None:
                self.data.update_structure(self.structure)

        self._topology_cache: Dict[Tuple[Any, ...], _SpatialTopology] = {}
        self._facet_neighbors_cache: Dict[Tuple[Any, ...], List[Tuple[int, int]]] = {}
        self._kpath_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

    @classmethod
    def get_supported_properties(cls) -> Dict[str, Dict[str, str]]:
        return cls._SUPPORTED_PROPERTIES

    def _compute_voronoi_facet_neighbors(self) -> List[Tuple[int, int]]:
        cache_key = (tuple(self.data.v1.tolist()), tuple(self.data.v2.tolist()))
        if cache_key in self._facet_neighbors_cache:
            return list(self._facet_neighbors_cache[cache_key])

        shifts = [(u, v) for u in range(-2, 3) for v in range(-2, 3)]
        coords_2d = np.array([
            u * self.data.v1 + v * self.data.v2 for u, v in shifts
        ], dtype=np.float64)

        origin_idx = shifts.index((0, 0))
        vor = Voronoi(coords_2d)

        facet_seeds: List[Tuple[int, int]] = [(0, 0)]
        for p1, p2 in vor.ridge_points:
            if p1 == origin_idx:
                facet_seeds.append(shifts[p2])
            elif p2 == origin_idx:
                facet_seeds.append(shifts[p1])

        seen = set()
        unique_seeds: List[Tuple[int, int]] = []
        for s in facet_seeds:
            if s not in seen:
                seen.add(s)
                unique_seeds.append(s)

        self._facet_neighbors_cache[cache_key] = unique_seeds
        return unique_seeds

    def _get_active_seeds(self, bz_mode: str) -> List[Tuple[int, int]]:
        mode = bz_mode.lower()
        if "extended_wigner_seitz" in mode or mode == "extended_bz":
            return self._compute_voronoi_facet_neighbors()
        elif "extended_primitive" in mode:
            return [(0, 0), (1, 0), (0, 1), (1, 1)]
        else:
            return [(0, 0)]

    def _get_translation_vectors(self, bz_mode: str) -> List[np.ndarray]:
        seeds = self._get_active_seeds(bz_mode)
        t_vecs = []
        for u, v in seeds:
            t_cart = np.array([
                u * self.data.v1[0] + v * self.data.v2[0],
                u * self.data.v1[1] + v * self.data.v2[1],
                0.0
            ], dtype=np.float64)
            t_vecs.append(t_cart)
        return t_vecs

    @staticmethod
    def _compute_wigner_seitz_brillouin_zone(reciprocal_lattice_vectors: np.ndarray) -> list:
        grid_indices = (np.indices((3, 3, 3)) - 1).reshape((3, 27))
        reciprocal_points = np.dot(reciprocal_lattice_vectors.T, grid_indices).T
        voronoi_diagram = Voronoi(reciprocal_points)
        brillouin_zone_facets = []

        for point_id, ridge_id in zip(
            voronoi_diagram.ridge_points, voronoi_diagram.ridge_vertices
        ):
            if -1 not in ridge_id and 13 in point_id:
                brillouin_zone_facets.append(voronoi_diagram.vertices[ridge_id])
        return brillouin_zone_facets

    def _get_ws_bz_edges(
        self,
        translation_vectors: Optional[List[np.ndarray]] = None,
        cylinder_height: float = 2.0,
        visual_z_center: float = 0.0,
    ) -> List[List[List[float]]]:
        scaled_reciprocal = self.data.reciprocal_lattice.copy()
        z_lattice_val = self.data.reciprocal_lattice[2, 2]
        if z_lattice_val != 0:
            scaled_reciprocal[2, :] = (scaled_reciprocal[2, :] / z_lattice_val) * cylinder_height
        else:
            scaled_reciprocal[2, :] = np.array([0.0, 0.0, cylinder_height])

        bz_facets = self._compute_wigner_seitz_brillouin_zone(scaled_reciprocal)
        trans = translation_vectors if translation_vectors is not None else [np.zeros(3)]
        edges: List[List[List[float]]] = []

        for t_vec in trans:
            tx, ty = t_vec[0], t_vec[1]
            for facets in bz_facets:
                for i in range(len(facets)):
                    p1 = facets[i].tolist()
                    p2 = facets[(i + 1) % len(facets)].tolist()
                    p1[0] += tx
                    p1[1] += ty
                    p1[2] += visual_z_center
                    p2[0] += tx
                    p2[1] += ty
                    p2[2] += visual_z_center
                    edges.append([p1, p2])
        return edges

    def _get_primitive_bz_edges(
        self,
        translation_vectors: Optional[List[np.ndarray]] = None,
        z_bottom: float = -1.0,
        z_top: float = 1.0,
    ) -> List[List[List[float]]]:
        p1_2d = -0.5 * self.data.v1 - 0.5 * self.data.v2
        p2_2d =  0.5 * self.data.v1 - 0.5 * self.data.v2
        p3_2d =  0.5 * self.data.v1 + 0.5 * self.data.v2
        p4_2d = -0.5 * self.data.v1 + 0.5 * self.data.v2
        corners_2d = [p1_2d, p2_2d, p3_2d, p4_2d]

        trans = translation_vectors if translation_vectors is not None else [np.zeros(3)]
        edges: List[List[List[float]]] = []

        for t_vec in trans:
            tx, ty = t_vec[0], t_vec[1]
            c_shifted = [[c[0] + tx, c[1] + ty] for c in corners_2d]
            for i in range(4):
                c1 = c_shifted[i]
                c2 = c_shifted[(i + 1) % 4]
                edges.append([[c1[0], c1[1], z_bottom], [c2[0], c2[1], z_bottom]])
                edges.append([[c1[0], c1[1], z_top], [c2[0], c2[1], z_top]])
                edges.append([[c1[0], c1[1], z_bottom], [c1[0], c1[1], z_top]])
        return edges

    def _compute_curvature(self, energy_surface: np.ndarray) -> np.ndarray:
        """Return the owned periodic Cartesian energy Laplacian, without source mutation.

        energy_surface is a finite (nx,ny) scalar plane, possibly refined independently
        of data.grid_dim. Active v1/v2 supply physical row metrics. The same centered
        derivative is applied twice via div(grad E), including mixed metric terms.
        Reciprocal eV fields yield eV*angstrom^2; real fields yield scalar/angstrom^2.
        Validation/ValueError follow _periodic_cartesian_gradient. This is not geometric
        mean curvature or effective mass itself. Example: analysis._compute_curvature(E).
        """
        basis = np.stack([self.data.v1, self.data.v2])
        gradient = _periodic_cartesian_gradient(energy_surface, basis)
        return sum(_periodic_cartesian_gradient(gradient[..., axis], basis)[..., axis]
                   for axis in range(2))

    def _compute_gradient_magnitude(self, energy_surface: np.ndarray) -> np.ndarray:
        """Return an owned physical gradient magnitude on the supplied periodic plane.

        energy_surface, validation, active basis and lifetime follow _compute_curvature.
        Reciprocal eV fields are converted to group-speed m/s; real fields retain scalar
        units/angstrom with no electronic velocity conversion. Actual plane dimensions
        determine the derivative step, including after refinement. No source mutation.
        Example: speed = analysis._compute_gradient_magnitude(energy).
        """
        gradient = _periodic_cartesian_gradient(energy_surface, np.stack([self.data.v1, self.data.v2]))
        scale = (EV_TO_JOULE * ANG_TO_METER) / HBAR if self.data.space == "reciprocal" else 1.0
        return np.linalg.norm(gradient, axis=-1) * scale

    def _get_spatial_topology(
        self,
        zoom_factor: float,
        bz_mode: str,
        base_shape: Tuple[int, int],
    ) -> _SpatialTopology:
        mode = bz_mode.lower()
        cache_key = (
            round(float(zoom_factor), 6),
            mode,
            tuple(base_shape),
            tuple(self.data.v1.tolist()),
            tuple(self.data.v2.tolist()),
        )
        if cache_key in self._topology_cache:
            return self._topology_cache[cache_key]

        is_extended_ws = "extended_wigner_seitz" in mode or mode == "extended_bz"
        is_extended_prim = "extended_primitive" in mode
        is_single_ws = "wigner_seitz" in mode and not is_extended_ws

        active_seeds = self._get_active_seeds(bz_mode)

        if is_extended_ws:
            min_u = min(u for u, v in active_seeds) - 1
            max_u = max(u for u, v in active_seeds) + 2
            min_v = min(v for u, v in active_seeds) - 1
            max_v = max(v for u, v in active_seeds) + 2
        elif is_extended_prim:
            min_u, max_u = -1, 3
            min_v, max_v = -1, 3
        else:
            min_u, max_u = -1, 2
            min_v, max_v = -1, 2

        target_nx = max(8, int(round(base_shape[0] * zoom_factor)))
        target_ny = max(8, int(round(base_shape[1] * zoom_factor)))

        num_tiles_u = max_u - min_u
        num_tiles_v = max_v - min_v

        total_nx = target_nx * num_tiles_u
        total_ny = target_ny * num_tiles_v

        idx_u = np.arange(total_nx)
        idx_v = np.arange(total_ny)
        mesh_u, mesh_v = np.meshgrid(idx_u, idx_v, indexing="ij")

        frac_u = (mesh_u / target_nx) + min_u
        frac_v = (mesh_v / target_ny) + min_v
        frac_k_points = np.c_[frac_u.ravel(), frac_v.ravel()]

        recip_2d = self.data.reciprocal_lattice_2d * 0.99999
        cart_k_points = np.matmul(frac_k_points, recip_2d)
        cart_kx = cart_k_points[:, 0]
        cart_ky = cart_k_points[:, 1]

        if is_single_ws or is_extended_ws:
            bz_tensor_grid = np.mgrid[-5:6, -5:6]
            bz_centers = np.tensordot(self.data.reciprocal_lattice_2d, bz_tensor_grid, axes=[0, 0])
            centers_stacked = np.c_[bz_centers[0].ravel(), bz_centers[1].ravel()]
            kdtree = cKDTree(centers_stacked)

            target_center_indices = set()
            for u, v in active_seeds:
                cart_center = u * self.data.v1 + v * self.data.v2
                idx = kdtree.query(cart_center)[1]
                target_center_indices.add(idx)

            _, closest_indices = kdtree.query(cart_k_points)
            mask = np.isin(closest_indices, list(target_center_indices))
        else:
            if is_extended_prim:
                mask = (
                    (frac_u.ravel() >= -0.5) & (frac_u.ravel() <= 1.5) &
                    (frac_v.ravel() >= -0.5) & (frac_v.ravel() <= 1.5)
                )
            else:
                mask = (
                    (frac_u.ravel() >= -0.5) & (frac_u.ravel() <= 0.5) &
                    (frac_v.ravel() >= -0.5) & (frac_v.ravel() <= 0.5)
                )

        kx_masked = cart_kx[mask].astype(np.float32)
        ky_masked = cart_ky[mask].astype(np.float32)

        mesh_points = np.column_stack((kx_masked, ky_masked))
        delaunay_topology = Delaunay(mesh_points, qhull_options="Q12")
        faces = delaunay_topology.simplices.astype(np.uint32)

        p0 = mesh_points[faces[:, 0]]
        p1 = mesh_points[faces[:, 1]]
        p2 = mesh_points[faces[:, 2]]
        d01 = np.sum((p1 - p0)**2, axis=1)
        d12 = np.sum((p2 - p1)**2, axis=1)
        d20 = np.sum((p0 - p2)**2, axis=1)
        max_edge_sq = np.maximum(np.maximum(d01, d12), d20)

        pts_density = np.sqrt(self.data.cell_area / max(1, len(mesh_points) / max(1, len(active_seeds))))
        edge_threshold_sq = (pts_density * 3.5)**2
        valid_triangles = max_edge_sq < edge_threshold_sq
        faces_valid = faces[valid_triangles]

        active_idx = np.unique(faces_valid) if len(faces_valid) > 0 else np.array([], dtype=np.uint32)
        wavevector = np.sqrt(kx_masked**2 + ky_masked**2).astype(np.float32)

        topo = _SpatialTopology(
            target_nx=target_nx,
            target_ny=target_ny,
            min_u=min_u,
            max_u=max_u,
            min_v=min_v,
            max_v=max_v,
            num_tiles_u=num_tiles_u,
            num_tiles_v=num_tiles_v,
            mask=mask,
            kx=kx_masked,
            ky=ky_masked,
            faces=faces_valid,
            active_idx=active_idx,
            wavevector=wavevector,
        )
        self._topology_cache[cache_key] = topo
        return topo

    def _generate_continuous_cluster_mesh(
        self,
        energy_slice: np.ndarray,
        zoom_factor: float = 1.0,
        bz_mode: str = "wigner_seitz",
        extra_weights_slices: Optional[Dict[str, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        topo = self._get_spatial_topology(zoom_factor, bz_mode, energy_slice.shape)

        energy_hires = GridInterpolator.interpolate_2d_sinc(energy_slice, topo.target_nx, topo.target_ny)
        grad_hires = self._compute_gradient_magnitude(energy_hires)
        curv_hires = self._compute_curvature(energy_hires)

        weights_hires: Dict[str, np.ndarray] = {}
        if extra_weights_slices:
            for w_name, w_arr in extra_weights_slices.items():
                if w_name in ("spin_x", "spin_y", "spin_z"):
                    continue
                w_sinc = GridInterpolator.interpolate_2d_sinc(w_arr, topo.target_nx, topo.target_ny)
                weights_hires[w_name] = np.clip(w_sinc, 0.0, 1.0)

        energy_super = np.tile(energy_hires, (topo.num_tiles_u, topo.num_tiles_v)).ravel()[topo.mask].astype(np.float32)
        grad_super = np.tile(grad_hires, (topo.num_tiles_u, topo.num_tiles_v)).ravel()[topo.mask].astype(np.float32)
        curv_super = np.tile(curv_hires, (topo.num_tiles_u, topo.num_tiles_v)).ravel()[topo.mask].astype(np.float32)

        filtered_weights = {
            w_name: np.tile(w_field, (topo.num_tiles_u, topo.num_tiles_v)).ravel()[topo.mask].astype(np.float32)
            for w_name, w_field in weights_hires.items()
        }

        return (
            topo.kx,
            topo.ky,
            energy_super,
            grad_super,
            curv_super,
            filtered_weights,
        )

    def _get_high_symmetry_kpath_data(self, bz_mode: str = "wigner_seitz") -> Dict[str, Any]:
        cache_key = (tuple(self.data.reciprocal_lattice.flat), bz_mode.lower())

        if cache_key in self._kpath_cache:
            return self._kpath_cache[cache_key]

        if not _HAS_STRUCTURE_KPATH:
            fallback_res = {
                "kpoints": [{
                    "raw_label": "GAMMA",
                    "label": r"\Gamma",
                    "cart_coords": [0.0, 0.0, 0.0],
                    "frac_coords": [0.0, 0.0, 0.0],
                    "is_primary": True,
                    "cell_index": 0,
                }],
                "kpath_lines": [],
                "bravais_lattice": "Unknown",
            }
            self._kpath_cache[cache_key] = fallback_res
            return fallback_res

        target_struct = _create_reciprocal_pseudo_structure(
            self.data.reciprocal_lattice, self.data.filename
        )

        try:
            kpath_engine = KPath(target_struct, dimension=2, primitive_reduction=True)
            # KPath's fractional coordinates are in its reduced primitive cell.
            # Request coordinates transformed back to the grid's input basis.
            kpath_geometry = kpath_engine.get_brillouin_zone_geometry(cell_type="current")
            bravais_type = kpath_geometry["bravais_lattice"]
            path_segments = kpath_engine.path
            base_kpoints = kpath_geometry["kpoint_labels"]
            cart_coord_lookup = {
                kp["raw_label"]: kp["cart_coords"] for kp in base_kpoints
            }

            kpath_lines: List[List[List[float]]] = []
            for seg in path_segments:
                if len(seg) >= 2:
                    start_key, end_key = seg[0], seg[1]
                    if start_key in cart_coord_lookup and end_key in cart_coord_lookup:
                        kpath_lines.append([
                            cart_coord_lookup[start_key],
                            cart_coord_lookup[end_key]
                        ])

            active_seeds = self._get_active_seeds(bz_mode)
            all_kpoints = []

            for cell_idx, (u, v) in enumerate(active_seeds):
                g_shift = np.array([
                    u * self.data.v1[0] + v * self.data.v2[0],
                    u * self.data.v1[1] + v * self.data.v2[1],
                    0.0
                ], dtype=float)

                is_primary_cell = (u == 0 and v == 0)

                for kp in base_kpoints:
                    c_orig = np.array(kp["cart_coords"], dtype=float)
                    c_shifted = (c_orig + g_shift).tolist()

                    f_orig = np.array(kp["frac_coords"], dtype=float)
                    f_shifted = (f_orig + np.array([u, v, 0.0])).tolist()

                    label_suffix = f"_{{{u},{v}}}" if not is_primary_cell else ""

                    all_kpoints.append({
                        "raw_label": f"{kp['raw_label']}{label_suffix}",
                        "label": f"{kp['label']}{label_suffix}",
                        "cart_coords": [round(float(x), 8) for x in c_shifted],
                        "frac_coords": [round(float(x), 8) for x in f_shifted],
                        "is_primary": is_primary_cell,
                        "cell_index": cell_idx,
                    })

            result = {
                "kpoints": all_kpoints,
                "kpath_lines": kpath_lines,
                "bravais_lattice": bravais_type,
            }
            self._kpath_cache[cache_key] = result
            return result
        except Exception as exc:
            err_res = {
                "kpoints": [{
                    "raw_label": "GAMMA",
                    "label": r"\Gamma",
                    "cart_coords": [0.0, 0.0, 0.0],
                    "frac_coords": [0.0, 0.0, 0.0],
                    "is_primary": True,
                    "cell_index": 0,
                }],
                "kpath_lines": [],
                "bravais_lattice": f"Error: {exc}",
            }
            self._kpath_cache[cache_key] = err_res
            return err_res

    def _get_basis_geometry(self, bz_mode: str = "wigner_seitz") -> Dict[str, Any]:
        basis_lines, basis_labels = [], []
        basis_label_strings = ["b1", "b2", "b3"]
        basis_colors_list = [0xef4444, 0x22c55e, 0x3b82f6]

        for index in range(3):
            vector = self.data.reciprocal_lattice[index].tolist()
            basis_lines.append({
                "point1": [0.0, 0.0, 0.0],
                "point2": vector,
                "color": basis_colors_list[index],
            })
            basis_labels.append({
                "position": [vector[0] * 1.12, vector[1] * 1.12, vector[2] * 1.12],
                "text": basis_label_strings[index],
                "color": basis_colors_list[index],
            })

        kpath_info = self._get_high_symmetry_kpath_data(bz_mode)

        return {
            "lines": basis_lines,
            "labels": basis_labels,
            "kpoints": kpath_info["kpoints"],
            "kpath_lines": kpath_info["kpath_lines"],
            "bravais_lattice": kpath_info["bravais_lattice"],
        }

    def compute_all_properties_meta(
        self,
        zoom_factor: float = 1.0,
        bz_mode: str = "wigner_seitz",
        energy_shift: float = 0.0,
        cached_band_props: Optional[List[Dict[str, np.ndarray]]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        topo = self._get_spatial_topology(zoom_factor, bz_mode, self.data.fields[0].shape)
        active_idx = topo.active_idx

        all_props_pool: Dict[str, List[np.ndarray]] = {
            "height": [],
            "velocity": [],
            "curvature": [],
            "wavevector": [],
            "orbital_weight": [],
            "band_index": [],
        }

        if len(active_idx) > 0:
            if cached_band_props is not None:
                for ib, p_dict in enumerate(cached_band_props):
                    all_props_pool["height"].append(p_dict["height"][active_idx])
                    all_props_pool["velocity"].append(p_dict["velocity"][active_idx])
                    all_props_pool["curvature"].append(p_dict["curvature"][active_idx])
                    all_props_pool["wavevector"].append(topo.wavevector[active_idx])
                    all_props_pool["orbital_weight"].append(p_dict["orbital_weight"][active_idx])
                    all_props_pool["band_index"].append(np.full(len(active_idx), float(ib + 1), dtype=np.float32))
            else:
                for ib in range(self.data.num_bands):
                    energy_raw = self.data.fields[ib] - energy_shift
                    _, _, energy, grad, curv, w_dict = self._generate_continuous_cluster_mesh(
                        energy_raw,
                        zoom_factor=zoom_factor,
                        bz_mode=bz_mode,
                        extra_weights_slices=self.data.extra_weights,
                    )

                    all_props_pool["height"].append(energy[active_idx])
                    all_props_pool["velocity"].append(grad[active_idx])
                    all_props_pool["curvature"].append(curv[active_idx])
                    all_props_pool["wavevector"].append(topo.wavevector[active_idx])

                    if w_dict:
                        first_w = next(iter(w_dict.values()))
                        all_props_pool["orbital_weight"].append(first_w[active_idx])
                    else:
                        all_props_pool["orbital_weight"].append(np.ones(len(active_idx), dtype=np.float32))

                    all_props_pool["band_index"].append(np.full(len(active_idx), float(ib + 1), dtype=np.float32))

        properties_meta: Dict[str, Dict[str, Any]] = {}

        for p_key, p_def in self._SUPPORTED_PROPERTIES.items():
            if all_props_pool[p_key]:
                arr = np.concatenate(all_props_pool[p_key]).astype(np.float64)
            else:
                arr = np.array([0.0, 1.0], dtype=np.float64)

            act_min = float(np.min(arr))
            act_max = float(np.max(arr))

            if p_key == "orbital_weight":
                rec_min = 0.0
                rec_max = 1.0
            elif p_key in ["velocity", "curvature"]:
                rec_min = float(np.percentile(arr, 2.0))
                rec_max = float(np.percentile(arr, 98.0))
            elif p_key == "wavevector":
                rec_min = 0.0
                rec_max = act_max
            elif p_key == "band_index":
                rec_min = 1.0
                rec_max = float(self.data.num_bands)
            else:
                rec_min = act_min
                rec_max = act_max

            if abs(rec_max - rec_min) < 1e-6:
                rec_max = rec_min + 1e-4

            properties_meta[p_key] = {
                "type": p_def["type"],
                "label": p_def["label"],
                "unit": p_def["unit"],
                "scale_type": p_def["scale_type"],
                "data_min": rec_min,
                "data_max": rec_max,
                "actual_min": act_min,
                "actual_max": act_max,
            }
            if self.data.space == "real" and p_key in ("velocity", "curvature"):
                properties_meta[p_key]["label"] = "Gradient Magnitude" if p_key == "velocity" else "Energy Laplacian"
                properties_meta[p_key]["unit"] = (r"\text{eV}/\text{\AA}" if p_key == "velocity"
                                                    else r"\text{eV}/\text{\AA}^2")

        return properties_meta

    def get_property_bounds(
        self,
        property_name: str = "velocity",
        zoom_factor: float = 1.0,
        bz_mode: str = "wigner_seitz",
        energy_shift: float = 0.0,
    ) -> Tuple[float, float]:
        meta = self.compute_all_properties_meta(zoom_factor, bz_mode, energy_shift)
        prop_info = meta.get(property_name, meta["height"])
        return prop_info["data_min"], prop_info["data_max"]

    def extract_surface_mesh(
        self,
        band_idx: int = 0,
        property_name: str = "height",
        bz_mode: str = "wigner_seitz",
        energy_shift: float = 0.0,
        zoom_factor: float = 1.0,
    ) -> Dict[str, Any]:
        if not (0 <= band_idx < self.data.num_bands):
            raise IndexError(f"Band index {band_idx} out of range [0, {self.data.num_bands - 1}].")

        energy_raw = self.data.fields[band_idx] - energy_shift

        kx, ky, energy, grad, curv, w_dict = self._generate_continuous_cluster_mesh(
            energy_raw,
            zoom_factor=zoom_factor,
            bz_mode=bz_mode,
            extra_weights_slices=self.data.extra_weights,
        )

        topo = self._get_spatial_topology(zoom_factor, bz_mode, energy_raw.shape)
        faces = topo.faces

        vertices = np.column_stack([kx, ky, energy]).astype(np.float32)

        normals = _published_vertex_normals(vertices, faces)

        clean_prop = "orbital_weight" if property_name in ["orbital_projection", "weight"] else property_name

        if clean_prop == "height":
            values = energy
        elif clean_prop == "velocity":
            values = grad
        elif clean_prop == "curvature":
            values = curv
        elif clean_prop == "band_index":
            values = np.full(len(vertices), float(band_idx + 1), dtype=np.float32)
        elif clean_prop == "wavevector":
            values = topo.wavevector
        elif clean_prop == "orbital_weight":
            if w_dict:
                first_w = next(iter(w_dict.values()))
                values = np.clip(first_w, 0.0, 1.0)
            else:
                values = np.ones(len(vertices), dtype=np.float32)
        else:
            values = energy

        return {
            "vertices": vertices,
            "faces": faces,
            "normals": normals,
            "values": values.astype(np.float32),
            "bounds": {
                "min": float(np.min(values)) if len(values) > 0 else 0.0,
                "max": float(np.max(values)) if len(values) > 0 else 1.0,
            },
        }

    def get_render_package(
        self,
        zoom_factor: float = 1.0,
        bz_mode: str = "extended_wigner_seitz",
        property_name: str = "height",
        energy_shift: float = 0.0,
    ) -> Dict[str, Any]:
        clean_prop = "orbital_weight" if property_name in ["orbital_projection", "weight"] else property_name
        bands_geometry_list: List[Dict[str, Any]] = []

        global_min = float(np.min(self.data.fields)) - energy_shift
        global_max = float(np.max(self.data.fields)) - energy_shift
        delta_z = max(1e-4, global_max - global_min)

        topo = self._get_spatial_topology(zoom_factor, bz_mode, self.data.fields[0].shape)
        faces = topo.faces

        cached_band_props: List[Dict[str, np.ndarray]] = []

        for ib in range(self.data.num_bands):
            energy_raw = self.data.fields[ib] - energy_shift
            kx, ky, energy, grad, curv, w_dict = self._generate_continuous_cluster_mesh(
                energy_raw,
                zoom_factor=zoom_factor,
                bz_mode=bz_mode,
                extra_weights_slices=self.data.extra_weights,
            )

            if len(faces) == 0:
                continue

            vertices = np.column_stack([kx, ky, energy]).astype(np.float32)

            normals = _published_vertex_normals(vertices, faces)

            orb_weight_val = next(iter(w_dict.values())) if w_dict else np.ones(len(vertices), dtype=np.float32)

            cached_band_props.append({
                "height": energy,
                "velocity": grad,
                "curvature": curv,
                "orbital_weight": orb_weight_val,
            })

            if clean_prop == "height":
                active_values = energy
            elif clean_prop == "velocity":
                active_values = grad
            elif clean_prop == "curvature":
                active_values = curv
            elif clean_prop == "band_index":
                active_values = np.full(len(vertices), float(ib + 1), dtype=np.float32)
            elif clean_prop == "wavevector":
                active_values = topo.wavevector
            elif clean_prop == "orbital_weight":
                active_values = orb_weight_val
            else:
                active_values = energy

            bands_geometry_list.append({
                "band_index": ib,
                "band_name": self.data.channel_names[ib],
                "num_vertices": int(len(vertices)),
                "num_faces": int(len(faces)),
                "vertices_base64": to_base64_string(vertices),
                "normals_base64": to_base64_string(normals),
                "props_base64": to_base64_string(active_values),
                "indices_base64": to_base64_string(faces, data_type=np.uint32),
            })

        z_pad = max(0.1, delta_z * 0.1)
        z_bottom = global_min - z_pad
        z_top = global_max + z_pad
        cylinder_height = z_top - z_bottom
        visual_z_center = (z_top + z_bottom) / 2.0

        translation_vectors = self._get_translation_vectors(bz_mode)
        is_ws = "wigner_seitz" in bz_mode.lower() or bz_mode == "extended_bz"

        if is_ws:
            bz_edges = self._get_ws_bz_edges(translation_vectors, cylinder_height, visual_z_center)
        else:
            bz_edges = self._get_primitive_bz_edges(translation_vectors, z_bottom, z_top)

        basis_geometry = self._get_basis_geometry(bz_mode)
        properties_meta = self.compute_all_properties_meta(
            zoom_factor=zoom_factor,
            bz_mode=bz_mode,
            energy_shift=energy_shift,
            cached_band_props=cached_band_props,
        )
        active_prop_meta = properties_meta.get(clean_prop, properties_meta["height"])

        k_range_x = float(np.linalg.norm(self.data.v1))
        k_range_y = float(np.linalg.norm(self.data.v2))
        recommended_z_scale = float((k_range_x / delta_z) * 0.38) if delta_z > 1e-4 else 1.0

        return {
            "bands_geometry": bands_geometry_list,
            "brillouin_zone_edges": np.asarray(bz_edges, dtype=float).tolist(),
            "basis_geometry": basis_geometry,
            "high_symmetry_kpoints": basis_geometry.get("kpoints", []),
            "kpath_lines": basis_geometry.get("kpath_lines", []),
            "reciprocal_lattice": self.data.reciprocal_lattice.tolist(),
            "latticeBasis": self.data.reciprocal_lattice.tolist(),
            "number_of_bands": self.data.num_bands,
            "property_name": clean_prop,
            "primary_property": self.data.primary_property,
            "primary_property_unit": self.data.primary_property_unit,
            "energy_bounds": [z_bottom, z_top],
            "unit_label": f"{active_prop_meta['label']}\\ ({active_prop_meta['unit']})",
            "data_min": active_prop_meta["data_min"],
            "data_max": active_prop_meta["data_max"],
            "actual_min": active_prop_meta["actual_min"],
            "actual_max": active_prop_meta["actual_max"],
            "properties_meta": properties_meta,
            "spatial_scaling": {
                "range_x": k_range_x,
                "range_y": k_range_y,
                "range_z": delta_z,
                "recommended_z_scale": recommended_z_scale,
            },
        }

    def to_frontend_payload(
        self,
        band_idx: int = 0,
        property_name: str = "height",
        bz_mode: str = "wigner_seitz",
        energy_shift: float = 0.0,
        zoom_factor: float = 1.0,
    ) -> Dict[str, Any]:
        clean_prop = "orbital_weight" if property_name in ["orbital_projection", "weight"] else property_name
        mesh = self.extract_surface_mesh(
            band_idx=band_idx,
            property_name=clean_prop,
            bz_mode=bz_mode,
            energy_shift=energy_shift,
            zoom_factor=zoom_factor,
        )

        verts = mesh["vertices"].astype(np.float32)
        normals = mesh["normals"].astype(np.float32)
        values = mesh["values"].astype(np.float32)
        faces = mesh["faces"].astype(np.uint32)

        return {
            "band_idx": band_idx,
            "band_name": self.data.channel_names[band_idx],
            "property_name": clean_prop,
            "bz_mode": bz_mode,
            "energy_shift": energy_shift,
            "num_vertices": len(verts),
            "num_faces": len(faces),
            "bounds": mesh["bounds"],
            "vertices_b64": base64.b64encode(verts.tobytes()).decode("ascii"),
            "normals_b64": base64.b64encode(normals.tobytes()).decode("ascii"),
            "values_b64": base64.b64encode(values.tobytes()).decode("ascii"),
            "faces_b64": base64.b64encode(faces.tobytes()).decode("ascii"),
        }

    def extract_iso_energy_contours(
        self,
        band_idx: int = 0,
        target_energy: float = 0.0,
        resolution: int = 256,
    ) -> Dict[str, Any]:
        """Extract oriented inclusive-spline contours and closed-region integrals.

        Args:
            band_idx: Zero-based band, default 0.
            target_energy: Level in eV after the stored shift, default 0.
            resolution: Inclusive samples per axis, default 256.
        Returns:
            Owned ragged Cartesian loops in inverse angstrom. Area in inverse
            angstrom squared and Onsager frequency in tesla are None if any
            contour is open; empty geometry has zero integrals. Closed loops
            repeat their first point and retain low-side orientation.
        Raises:
            ImportError: Missing scikit-image; numerical/backend errors propagate.
            ValueError: Nonfinite closed integrals.
        Equations:
            A=sum(abs(sum(x_i*y_(i+1)-x_(i+1)*y_i)))/2 for closed loops;
            F=hbar*A*1e20/(2*pi*e). Open paths enclose no defined area.
        Usage:
            result = analysis.extract_iso_energy_contours(target_energy=0.04)
            if result["cross_section_area_ang2"] is not None:
                area = result["cross_section_area_ang2"]
        """
        if not _HAS_SKIMAGE:
            raise ImportError("scikit-image is required for contour extraction.")

        e_grid = self.data.fields[band_idx] - self.data.energy_shift
        e_hires = GridInterpolator.interpolate_2d_spline(e_grid, resolution, resolution)

        contours = measure.find_contours(e_hires, level=target_energy)
        b2d = self.data.reciprocal_lattice_2d

        loops = []
        for c in contours:
            u_pts = c[:, 0] / (resolution - 1.0) - 0.5
            v_pts = c[:, 1] / (resolution - 1.0) - 0.5
            kx = u_pts * b2d[0, 0] + v_pts * b2d[1, 0]
            ky = u_pts * b2d[0, 1] + v_pts * b2d[1, 1]
            loops.append(np.column_stack([kx, ky]))
        loops = _canonical_contours(loops)
        has_open = any(len(loop) > 1 and not np.array_equal(loop[0], loop[-1])
                       for loop in loops)
        total_area = 0.0
        for loop in loops:
            integral = 0.0
            for first, second in zip(loop[:-1], loop[1:]):
                integral += float(first[0]) * float(second[1]) - float(second[0]) * float(first[1])
            total_area += abs(integral) / 2.0
        if not np.isfinite(total_area):
            raise ValueError("Contour area is nonfinite.")
        frequency = ONSAGER_FACTOR * total_area
        if not np.isfinite(frequency):
            raise ValueError("Contour frequency is nonfinite.")
        return {
            "target_energy": target_energy,
            "cross_section_area_ang2": None if has_open else float(total_area),
            "onsager_frequency_tesla": None if has_open else float(frequency),
            "contour_loops_2d": [loop.tolist() for loop in loops],
        }

    def plot_plotly(
        self,
        band_idx: int = 0,
        property_name: str = "height",
        bz_mode: str = "wigner_seitz",
        colormap: str = "Jet",
        energy_shift: float = 0.0,
        zoom_factor: float = 1.0,
        show: bool = True,
    ) -> Any:
        """Function: Delegate optional plotting without loading it for calculations.

        Args: See the preserved signature; inputs retain their original units.
        Returns: The optional plotter result.
        Usage: Call this compatibility entry or tools.atomkit.grid_surface_plotter.
        """
        from tools.atomkit.grid_surface_plotter import plot_grid_surface

        return plot_grid_surface(
            self,
            band_idx=band_idx,
            property_name=property_name,
            bz_mode=bz_mode,
            colormap=colormap,
            energy_shift=energy_shift,
            zoom_factor=zoom_factor,
            show=show,
        )
