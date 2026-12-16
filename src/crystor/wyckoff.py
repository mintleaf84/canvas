r"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.crystor.wyckoff
Author: CANVAS Core Development Team

File Capabilities & Theoretical Overview:
==========================================
1. Wyckoff Multiplicity Combinatorial Integer Partitioning:
   Solves the bounded integer Diophantine combination problem:
       \sum_{i=1}^{k} m(w_i) = N_{\text{species}}
   using depth-first search (DFS) with backtracking and zero-DOF site pruning.
   Specifically, any fixed Wyckoff position $w$ with zero continuous degrees of
   freedom ($\text{FreeVars}(w) = \emptyset$, such as $4a (0,0,0)$ in $Fm\bar{3}m$ or
   $8a$ in $Fd\bar{3}m$) can be occupied at most once across the entire crystal.

2. Asymmetric Unit (ASU) Parameter Sampling Across Dimensions:
   - 0D Point Groups: Real-space Cartesian coordinates within $[-R_{\text{cluster}}, +R_{\text{cluster}}]$.
   - 1D Rod Groups: Uniform area-preserving disk sampling $(r = R_{\max}\sqrt{u}, \theta = 2\pi v)$
     for $(x, y)$ within wire radius $R_{\text{wire}}$; periodic uniform sampling for $z \in [0, 1)$.
   - 2D Layer Groups: Fractional $(x, y)$ sampling in ASU; $z$ sampled within $[-d_{\text{slab}}/(2L_z), +d_{\text{slab}}/(2L_z)]$.
   - 3D Space Groups: Sample free fractional parameters on the full unit interval.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from canvas.crystor.symmetry import SymmetryGroup, WyckoffSite


class WyckoffCombinator:
    """
    Solves compatible integer partitions of Wyckoff positions to match species counts.
    Enforces strict exclusion of already-occupied fixed (zero-degree-of-freedom) orbits.
    """

    def __init__(self, group: SymmetryGroup, prefer_general: bool = False) -> None:
        self.group = group
        self.prefer_general = prefer_general

        all_sites = list(group.sites.values())
        self.sorted_sites = sorted(
            all_sites,
            key=lambda s: s.multiplicity,
            reverse=self.prefer_general,
        )

        self._fixed_sites = {
            site.tag: site.multiplicity
            for site in all_sites if not site.get_free_variables()
        }
        self._free_multiplicities = sorted({
            site.multiplicity for site in all_sites
            if site.tag not in self._fixed_sites
        })
        self._free_reachable = [True]
        self._compatibility = {}

    def _is_compatible(self, counts, occupied=frozenset()):
        """Check joint stoichiometry without enumerating equivalent free orbits."""
        if not counts:
            return True
        key = (counts, occupied)
        if key in self._compatibility:
            return self._compatibility[key]

        target = counts[0]
        while len(self._free_reachable) <= target:
            remainder = len(self._free_reachable)
            self._free_reachable.append(any(
                m <= remainder and self._free_reachable[remainder - m]
                for m in self._free_multiplicities
            ))
        available = [
            (tag, m) for tag, m in self._fixed_sites.items()
            if tag not in occupied and m <= target
        ]

        def assign_fixed(remainder, start, used):
            if self._free_reachable[remainder]:
                if self._is_compatible(counts[1:], used):
                    return True
                # Using another fixed site can only constrain later species.
                return False
            for index in range(start, len(available)):
                tag, multiplicity = available[index]
                if multiplicity <= remainder and assign_fixed(
                    remainder - multiplicity, index + 1, used | {tag}
                ):
                    return True
            return False

        feasible = assign_fixed(target, 0, occupied)
        self._compatibility[key] = feasible
        return feasible

    def solve_partition(
        self,
        target_count: int,
        occupied_tags: Optional[Set[str]] = None,
        max_solutions: int = 50,
    ) -> List[List[WyckoffSite]]:
        """
        Finds combinations of Wyckoff sites whose multiplicities sum to target_count.
        Any Wyckoff site lacking continuous free variables ('x', 'y', 'z') cannot be
        selected more than once within the same partition or across previously occupied tags.
        """
        if (
            int(target_count) != target_count or target_count < 0
            or int(max_solutions) != max_solutions or max_solutions < 1
        ):
            raise ValueError(
                "Wyckoff partition requires nonnegative integer counts "
                "and positive max_solutions."
            )
        return self._solve_partitions(
            int(target_count), occupied_tags, int(max_solutions)
        )

    def _solve_partitions(
        self, target_count, occupied_tags, max_solutions=50, remaining_counts=()
    ):
        """Collect at most max_solutions partitions that allow later species."""
        occupied = frozenset(tag for tag in occupied_tags or ()
                             if tag in self._fixed_sites)
        available = [site for site in self.sorted_sites if site.tag not in occupied]
        solutions = []

        def backtrack(remainder, start, path, used):
            if not remainder:
                solutions.append(list(path))
                return

            for index in range(start, len(available)):
                if len(solutions) >= max_solutions:
                    break
                site = available[index]
                multiplicity = site.multiplicity
                if multiplicity > remainder:
                    continue
                fixed = site.tag in self._fixed_sites
                next_used = used | {site.tag} if fixed else used
                if fixed and not self._is_compatible(remaining_counts, next_used):
                    continue
                max_copies = 1 if fixed else remainder // multiplicity
                for copies in range(max_copies, 0, -1):
                    if len(solutions) >= max_solutions:
                        break
                    path.extend([site] * copies)
                    backtrack(
                        remainder - copies * multiplicity, index + 1,
                        path, next_used,
                    )
                    del path[-copies:]

        if self._is_compatible(remaining_counts, occupied):
            backtrack(target_count, 0, [], occupied)
        return solutions


class ASUSampler:
    """
    Generates candidate seed parameter vectors $(x, y, z)$ bounded within crystallographic
    asymmetric unit domains. Dynamically scales bounds based on spatial dimensionality
    and explicit physical confinement constraints.
    """

    def __init__(
        self,
        group: SymmetryGroup,
        dimension: str = "3D",
        random_seed: Optional[int] = None,
    ) -> None:
        self.group = group
        self.dimension = dimension.strip().upper()
        self.bounds = group.asymmetric_bounds
        self.rng = np.random.default_rng(random_seed)

    def _sample_rod_transverse(self, site, z, radius, basis):
        """Sample the intersection of the physical disk and the site's affine span."""
        operation = site.operations[0].matrix
        mapping = basis.T @ operation[:2, :2]
        offset = (operation[:2, 3] + z * operation[:2, 2]) @ basis
        u, singular_values, vt = np.linalg.svd(mapping)
        rank = int(np.linalg.matrix_rank(mapping))
        if rank == 0:
            return np.zeros(2)

        tangent = u[:, :rank]
        offset_parallel = tangent.T @ offset
        normal = offset - tangent @ offset_parallel
        available = np.sqrt(max(0.0, radius**2 - np.dot(normal, normal)))
        if rank == 1:
            point = np.array([self.rng.uniform(-available, available)])
        else:
            r = available * np.sqrt(self.rng.random())
            theta = self.rng.uniform(0, 2 * np.pi)
            point = r * np.array([np.cos(theta), np.sin(theta)])
        return vt[:rank].T @ ((point - offset_parallel) / singular_values[:rank])

    def sample_seed(
        self,
        site: WyckoffSite,
        scale: float = 1.0,
        box_length: float = 18.0,
    ) -> np.ndarray:
        """
        Samples an initial raw parameter vector $(x, y, z)$ for the given Wyckoff site.
        Note: Coordinate affine expressions (such as 'x+1/4, -x+1/4, 1/8') are NOT
        evaluated here; they are evaluated exactly once inside `site.scatter(seed)`
        to preserve space-group algebraic invariance.

        Args:
            site: Wyckoff site domain object.
            scale: Explicit physical constraint in Angstroms:
                   - 0D: cluster_radius
                   - 1D: wire_radius
                   - 2D: layer_thickness
            box_length: In-plane or out-of-plane box length (Angstroms) for fractional conversion.

        Returns:
            np.ndarray: Shape (3,) raw parameter vector [x, y, z].
        """
        if not np.isfinite(scale) or scale <= 0 or not np.isfinite(box_length) or box_length <= 0:
            raise ValueError("Sampling scale and box length must be finite and positive.")
        free_vars = site.get_free_variables()
        sampled_vars: Dict[str, float] = {"x": 0.0, "y": 0.0, "z": 0.0}

        if self.dimension == "0D":
            # Reject outside the physical sphere after scattering the orbit.
            for var in ("x", "y", "z"):
                if var in free_vars:
                    if var in self.bounds:
                        low = float(self.bounds[var][0]) * scale
                        high = float(self.bounds[var][1]) * scale
                    else:
                        low, high = -scale, scale
                    sampled_vars[var] = float(self.rng.uniform(low, high))

        elif self.dimension == "1D":
            # 1D Rod Groups: z is periodic [0, 1); (x, y) bounded inside circular disc of wire_radius
            if "z" in free_vars:
                low_z, high_z = 0.0, 1.0
                if "z" in self.bounds:
                    low_z = float(self.bounds["z"][0])
                    high_z = float(self.bounds["z"][1])
                sampled_vars["z"] = float(self.rng.uniform(low_z, high_z))

            basis = getattr(self, "_rod_transverse_basis", None)
            if basis is None:
                basis = np.eye(2) * box_length
            x, y = self._sample_rod_transverse(site, sampled_vars["z"], scale, basis)
            sampled_vars.update(x=float(x), y=float(y))

        elif self.dimension == "2D":
            # 2D Layer Groups: (x, y) standard ASU fractional sampling; z bounded within layer_thickness
            for var in ("x", "y"):
                if var in free_vars:
                    low, high = 0.0, 1.0
                    if var in self.bounds:
                        low = float(self.bounds[var][0])
                        high = float(self.bounds[var][1])
                    sampled_vars[var] = float(self.rng.uniform(low, high))

            if "z" in free_vars:
                z_half_frac = scale / (2.0 * box_length)
                sampled_vars["z"] = float(self.rng.uniform(-z_half_frac, z_half_frac))

        else:
            # ASU coordinate bounds need not span the parameters of a
            # special position and may collapse a valid orbit.
            for var in ("x", "y", "z"):
                if var in free_vars:
                    sampled_vars[var] = float(self.rng.random())

        return np.array(
            [sampled_vars["x"], sampled_vars["y"], sampled_vars["z"]],
            dtype=np.float64,
        )


__all__ = ["WyckoffCombinator", "ASUSampler"]