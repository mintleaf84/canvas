"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.crystor.dedup
Author: CANVAS Core Development Team

Theoretical Foundations & Deduplication Pipeline:
=================================================
1. Dimensionally Selective Radial Distribution Fingerprinting (Continuous RDF):
   For a crystal or cluster configuration with N atoms, pairwise interatomic
   distances r_ij = ||r_i - r_j + T|| are accumulated across periodic lattice translations 
   T = n_1 a_1 + n_2 a_2 + n_3 a_3, where translation indices n_k are activated 
   strictly along axes where pbc[k] == True. The raw histogram is convolved with 
   a normalized Gaussian kernel and normalized to unit Euclidean length:
       g_hat = g_tilde / ||g_tilde||_2

2. Two-Stage Thermodynamic & Topological Clustering:
   - Stage 1 (Thermodynamic Window): Under finite hydrostatic pressure P > 0,
     polymorphs are ranked and filtered by specific enthalpy h = (E + PV) / N,
     and at zero pressure by specific internal energy e = E / N.
   - Stage 2: RDF similarity prioritizes comparisons. Species-preserving geometry
     matching with bounded residual periodic strain confirms equivalence; a low
     RDF cosine score is never an independent veto.

"""

from __future__ import annotations

from collections import OrderedDict
from hashlib import sha256
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from canvas.crystor.fingerprint import (
    MappingSearchLimitError,
    compute_rdf_fingerprint,
    cosine_similarity,
    gaussian_smooth_1d,
    same_structure,
    _chemical_fingerprint,
    _histograms,
)

from canvas.core.structure import Structure


def _extract_cartesian_coords(struct: Structure) -> np.ndarray:
    """Safely extracts Cartesian coordinates supporting both property conventions."""
    coords = getattr(struct, "cartesian_coords", getattr(struct, "cart_coords", None))
    if coords is None:
        return np.asarray(struct.frac_coords, dtype=np.float64) @ np.asarray(struct.lattice, dtype=np.float64)
    return np.asarray(coords, dtype=np.float64)


def _get_struct_thermodynamic_metric(s: Structure) -> float:
    """
    Retrieves the primary thermodynamic potential per atom for ranking and clustering.
    Prioritizes enthalpy_per_atom when available, falling back to energy_per_atom.
    """
    info = getattr(s, "info", {})
    val = info.get("enthalpy_per_atom")
    if val is None:
        val = info.get("energy_per_atom")
    if val is None:
        val = info.get("energy")
        if val is not None:
            val = float(val) / s.num_atoms
    if val is None or not np.isfinite(float(val)):
        raise ValueError("Thermodynamic clustering requires a finite energy/enthalpy per atom.")
    if info.get("converged") is False:
        raise ValueError("Unconverged candidates cannot enter polymorph ranking.")
    return float(val)


def _compare_geometry(exemplar, candidate, max_search=None):
    """Preserve unresolved mappings and identify the comparison in the error."""
    try:
        if max_search is None:
            return same_structure(exemplar, candidate)
        return same_structure(exemplar, candidate, max_search=max_search)
    except MappingSearchLimitError as err:
        first_id = exemplar.info.get("trial_id", "unknown")
        second_id = candidate.info.get("trial_id", "unknown")
        raise MappingSearchLimitError(
            f"Crystor deduplication could not resolve trials {first_id} "
            f"and {second_id}: {err}"
        ) from err


class PolymorphCluster:
    """
    Represents an equivalence basin of crystal structures sharing identical topology and energy,
    utilizing dimension-aware morphological metrics to isolate vacuum layers in low-dimensional systems.
    """

    def __init__(self, exemplar: Structure, dimension: str = "3D") -> None:
        self.exemplar: Structure = exemplar
        self.dimension = dimension.upper()
        self.fingerprint: np.ndarray = compute_rdf_fingerprint(exemplar)
        self._chemical = _chemical_fingerprint(exemplar)
        self.energy_per_atom: float = _get_struct_thermodynamic_metric(exemplar)
        self.morph_metric, self.morph_label = self._compute_morphological_metric(exemplar, self.dimension)
        self.members: List[Structure] = [exemplar]
        self.hit_count: int = 1
        self._compare = _compare_geometry

    @staticmethod
    def _compute_morphological_metric(struct: Structure, dimension: str) -> Tuple[float, str]:
        """Computes dimension-aware morphological metric, isolating vacuum layers."""
        dim = dimension.upper()
        num_atoms = max(1, struct.num_atoms)
        lat = struct.lattice

        if dim == "0D":
            coords = _extract_cartesian_coords(struct)
            centroid = np.mean(coords, axis=0)
            rg = float(np.sqrt(np.mean(np.sum((coords - centroid) ** 2, axis=-1))))
            return rg, "Rg"
        elif dim == "2D":
            # 2D: In-plane basal area per atom (cross product of a and b vectors along z)
            axes = np.flatnonzero(struct.pbc)
            area_at = float(np.linalg.norm(np.cross(lat[axes[0]],lat[axes[1]]))) / num_atoms
            return area_at, "Area_per_atom"
        elif dim == "1D":
            # 1D: Axial period length per atom along c-axis
            axis = np.flatnonzero(struct.pbc)[0]
            length_at = float(np.linalg.norm(lat[axis])) / num_atoms
            return length_at, "Length_per_atom"
        else:
            # 3D: Volume per atom
            vol_at = float(struct.volume) / num_atoms
            return vol_at, "Vol_per_atom"

    def matches(
        self,
        candidate: Structure,
        cand_fp: np.ndarray,
        energy_tol: float = 0.005,
        similarity_tol: float = 0.95,
        vol_tol_ratio: float = 0.08,
    ) -> bool:
        """Determines whether a candidate structure belongs to this polymorph basin."""
        cand_energy = _get_struct_thermodynamic_metric(candidate)
        if abs(cand_energy - self.energy_per_atom) > energy_tol:
            return False

        # Periodic strain is evaluated by the lattice matcher. An independent
        # measure cutoff can reject cells within its allowed strain tolerance.
        if not any(self.exemplar.pbc) and not any(candidate.pbc):
            cand_morph, _ = self._compute_morphological_metric(
                candidate, self.dimension
            )
            if (
                self.morph_metric > 1e-3
                and abs(cand_morph - self.morph_metric) / self.morph_metric
                > vol_tol_ratio
            ):
                return False

        channels, _ = _chemical_fingerprint(candidate)
        if channels != self._chemical[0]:
            return False
        # An absolute-distance RDF is a noisy prefilter: small strains shift
        # whole shells across histogram bins. A low cosine score must not veto a
        # species-preserving geometric match.
        return self._compare(self.exemplar, candidate)

    def add_member(self, candidate: Structure) -> None:
        """Adds a structure to the cluster and updates the exemplar if lower in energy."""
        cand_energy = _get_struct_thermodynamic_metric(candidate)
        if cand_energy < self.energy_per_atom:
            self.exemplar = candidate
            self.energy_per_atom = cand_energy
            self.morph_metric, _ = self._compute_morphological_metric(candidate, self.dimension)
            self.fingerprint = compute_rdf_fingerprint(candidate)
            self._chemical = _chemical_fingerprint(candidate)

        self.members.append(candidate)
        self.hit_count += 1


class PolymorphDeduplicator:
    """Executes two-stage polymorph clustering across a pool of quenched trial structures."""

    def __init__(
        self,
        energy_tol: float = 0.005,
        similarity_tol: float = 0.95,
        dimension: str = "3D",
    ) -> None:
        self.energy_tol = float(energy_tol)
        self.similarity_tol = float(similarity_tol)
        self.dimension = dimension.upper()
        self.last_match_count = 0
        self.last_unresolved_pairs = []
        self._unresolved_structures = []
        self._retain_unresolved = False
        self._geometry_cache = OrderedDict()

    @staticmethod
    def _geometry_key(structure):
        """Key immutable geometry contents, independent of rank and energy."""
        digest = sha256()
        digest.update(np.asarray(structure.lattice, dtype=np.float64).tobytes())
        digest.update(np.asarray(structure.frac_coords, dtype=np.float64).tobytes())
        return tuple(structure.pbc), tuple(structure.elements), digest.digest()

    def _cached_comparison(self, first, second, max_search=None):
        key = self._geometry_key(first), self._geometry_key(second)
        if key not in self._geometry_cache:
            self.last_match_count += 1
            self._geometry_cache[key] = _compare_geometry(first, second, max_search)
            if len(self._geometry_cache) > 20_000:
                self._geometry_cache.popitem(last=False)
        self._geometry_cache.move_to_end(key)
        return self._geometry_cache[key]

    def _retry_finalists(self, finalists, budget):
        """Spend extra work on at most four comparisons involving finalists."""
        if not budget:
            return []
        priorities = {id(structure): rank for rank, structure in enumerate(finalists)}
        eligible = [
            (min(priorities.get(id(a), len(finalists)),
                 priorities.get(id(b), len(finalists))), a, b)
            for a, b in self._unresolved_structures
            if id(a) in priorities or id(b) in priorities
        ]
        retries = []
        for _, a, b in sorted(eligible, key=lambda item: item[0])[:4]:
            outcome = "unresolved"
            try:
                match = self._cached_comparison(a, b, budget)
            except MappingSearchLimitError:
                pass
            else:
                outcome = "equivalent" if match else "distinct"
            retries.append({
                "trial_a": a.info.get("trial_id"),
                "trial_b": b.info.get("trial_id"),
                "outcome": outcome,
            })
        return retries

    def _record_unresolved(self, first, second, error):
        if not self._retain_unresolved:
            raise error
        self.last_unresolved_pairs.append({
            "trial_a": first.info.get("trial_id"),
            "trial_b": second.info.get("trial_id"),
            "reason": str(error),
        })
        self._unresolved_structures.append((first, second))

    def deduplicate(self, structures: List[Structure]) -> List[Structure]:
        """Clusters equivalent structures and returns strictly sorted, unique polymorph exemplars."""
        self.last_match_count = 0
        self.last_unresolved_pairs = []
        self._unresolved_structures = []
        if not structures:
            return []

        if any(s.info.get('converged') is False for s in structures):
            raise ValueError("Failed or unconverged candidates cannot be deduplicated as valid phases.")
        has_energy = [any(s.info.get(k) is not None for k in
                          ('energy','energy_per_atom','enthalpy_per_atom')) for s in structures]
        if not any(has_energy):
            # Pure geometric generation has no thermodynamic rank or invented energies.
            unique = []
            for struct in structures:
                match = None
                for other in unique:
                    try:
                        equivalent = self._cached_comparison(other, struct)
                    except MappingSearchLimitError as err:
                        self._record_unresolved(other, struct, err)
                        continue
                    if equivalent:
                        match = other
                        break
                if match is not None:
                    match.info['hit_count'] += 1
                else:
                    struct.info.update(csp_rank=len(unique)+1,hit_count=1,relative_energy_mev=None)
                    unique.append(struct)
            return unique
        if not all(has_energy):
            raise ValueError("Do not mix geometric candidates with thermodynamic polymorphs.")
        sorted_pool = sorted(structures, key=_get_struct_thermodynamic_metric)
        clusters: List[PolymorphCluster] = []

        for struct in sorted_pool:
            cand_fp = compute_rdf_fingerprint(struct)
            matched = False

            # Use the RDF threshold to prioritize likely matches, never to
            # reject candidates before a geometric equivalence check.
            prioritized = sorted(clusters, key=lambda c:
                cosine_similarity(cand_fp, c.fingerprint) >= self.similarity_tol, reverse=True)
            for cluster in prioritized:
                try:
                    equivalent = cluster.matches(
                        struct,
                        cand_fp,
                        energy_tol=self.energy_tol,
                        similarity_tol=self.similarity_tol,
                    )
                except MappingSearchLimitError as err:
                    self._record_unresolved(cluster.exemplar, struct, err)
                    continue
                if equivalent:
                    cluster.add_member(struct)
                    matched = True
                    break

            if not matched:
                cluster = PolymorphCluster(struct, dimension=self.dimension)
                cluster._compare = self._cached_comparison
                clusters.append(cluster)

        # Ensure clusters are strictly sorted by thermodynamic energy/enthalpy ascending
        clusters.sort(key=lambda c: c.energy_per_atom)

        unique_phases: List[Structure] = []
        ground_state_metric = clusters[0].energy_per_atom if clusters else 0.0

        for rank_idx, cluster in enumerate(clusters, start=1):
            ex = cluster.exemplar
            rel_e = (cluster.energy_per_atom - ground_state_metric) * 1000.0

            if not hasattr(ex, "info") or ex.info is None:
                ex.info = {}
            
            # Assign strictly sequential rank numbers matching sorted thermodynamic order
            ex.info["csp_rank"] = rank_idx
            ex.info["hit_count"] = cluster.hit_count
            if ex.info.get("energy_per_atom") is None and ex.info.get("energy") is not None:
                ex.info["energy_per_atom"] = float(ex.info["energy"])/ex.num_atoms
            ex.info["relative_energy_mev"] = rel_e

            unique_phases.append(ex)

        return unique_phases


__all__ = [
    "compute_rdf_fingerprint",
    "cosine_similarity",
    "PolymorphCluster",
    "PolymorphDeduplicator",
]
