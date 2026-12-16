"""Symmetry orbits and atom-preserving neutral defect construction."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations, product

import numpy as np
from scipy.spatial import cKDTree, Voronoi
import spglib

from canvas.core.builder import StructureBuilder
from canvas.core.geometry import minimum_image
from canvas.core.selector import AtomSelector
from canvas.core.structure import Structure
from canvas.defect.schema import resolve_defect_params


@dataclass
class Candidate:
    """A representative, its supercell multiplicity and zero-based origin map."""

    structure: Structure
    sites: tuple
    multiplicity: int
    origins: list
    distance: float = 0.0
    insertion: tuple = ()


def edit(host, remove=(), replace=None, add=None, order=None):
    """Copy retained sites in order. A new atom has no host index."""
    keep = [i for i in range(host.num_atoms) if i not in remove]
    if order is not None:
        keep = list(order)
    if not keep and add is None:
        raise ValueError("Removing every atom is undefined. Increase supercell.")
    elements = [(replace or {}).get(i, host.elements[i]) for i in keep]
    coords = host.frac_coords[keep]
    mask = host.selective_mask[keep]
    if add is not None:
        elements.append(add[0])
        coords = np.vstack((coords, add[1]))
        mask = np.vstack((mask, np.ones(3, dtype=bool)))
    result = Structure._from_native(
        lattice=host.lattice.copy(),
        frac_coords=coords,
        elements=elements,
        pbc_dimension=host.pbc_dimension,
        selective_mask=mask,
        comment=host.comment,
    )
    result.pbc = host.pbc
    result.info = deepcopy(host.info)
    props = host.site_properties
    if getattr(host, "velocities", None) is not None:
        props["velocities"] = host.velocities
    for key, values in props.items():
        subset = values[keep]
        if add is not None:
            if key == "workflow_atom_id":
                label = "interstitial"
                while label in set(map(str, subset)):
                    label += "@"
                subset = np.asarray([*map(str, subset), label])
            elif key in ("velocities", "mag_moments", "magmoms"):
                subset = np.concatenate((subset, np.zeros_like(values[:1])))
            else:
                raise ValueError(f"Define the inserted atom's {key} before insertion")
        result.add_site_property(key, subset)
    return result, keep + ([None] if add is not None else [])


class DefectGenerator:
    """Build a supercell and enumerate distinct sites using pristine symmetry."""

    def __init__(self, struct, params=None):
        self.params = resolve_defect_params(params)
        p = self.params
        self.source = Structure.coerce(struct).copy()
        self.host, self.primitive_indices, self.translations = (
            StructureBuilder.make_supercell(self.source, p["supercell"])
        )
        host = self.host
        if host.pbc_dimension not in (2, 3) or "Vac" in host.elements:
            raise ValueError("Use a fully occupied periodic crystal or sheet")
        for key in ("element", "dopant"):
            if p[key] and p[key] not in Structure.ELEMENT_TO_Z:
                raise ValueError(f"Unknown element {p[key]!r}")
        self.tol = p["symmetry_prec"]
        self.flags = np.array(host.pbc, dtype=bool)
        self.selected = (
            AtomSelector(host)
            .select(
                species=(
                    [p["element"]]
                    if p["element"] and p["defect_type"] != "interstitial"
                    else None
                ),
                atoms=p["select_atoms"] or None,
            )
            .tolist()
        )
        self._operations = None

    def _symmetry(self):
        """Use layer symmetry for sheets. Never identify sites across vacuum."""
        if self._operations is not None:
            return self._operations
        h = self.host
        cell = (h.lattice, h.frac_coords, h.atomic_numbers)
        if not h.selective_mask.all() or set(h.site_properties) - {"workflow_atom_id"}:
            # Constraints and arbitrary site labels can break geometric symmetry.
            ops = (np.eye(3)[None], np.zeros((1, 3)))
        else:
            if h.pbc_dimension == 3:
                ds = spglib.get_symmetry_dataset(cell, symprec=self.tol)
            elif hasattr(spglib, "get_symmetry_layerdataset"):
                ds = spglib.get_symmetry_layerdataset(
                    cell, aperiodic_dir=int(np.argmin(self.flags)), symprec=self.tol
                )
            else:
                raise RuntimeError("Layer symmetry requires spglib layer support")
            if ds is None:
                raise ValueError(
                    "Symmetry detection failed. Check sites and symmetry_prec"
                )
            ops = (np.asarray(ds.rotations), np.asarray(ds.translations))
        self._operations = ops
        return ops

    def _wrapped(self, frac):
        points = np.array(frac, dtype=float)
        points[..., self.flags] %= 1.0
        points[..., self.flags] = np.where(
            points[..., self.flags] >= 1, 0, points[..., self.flags]
        )
        return points

    def _lookup(self, coords):
        """Find fractional images and verify matches in Cartesian distance."""
        tree = cKDTree(self._wrapped(coords), boxsize=self.flags.astype(float))
        rotations, shifts = self._symmetry()

        def images(index):
            transformed = rotations @ coords[index] + shifts
            _, ids = tree.query(self._wrapped(transformed))
            delta = transformed - coords[ids]
            delta[:, self.flags] -= np.rint(delta[:, self.flags])
            valid = np.linalg.norm(delta @ self.host.lattice, axis=1) <= self.tol * 2
            return np.where(valid, ids, -1)

        return images

    def orbits(self, groups, coords=None):
        """Reduce unordered tuples under simultaneous operations on all members."""
        pending = {tuple(sorted(map(int, sites))) for sites in groups}
        images = self._lookup(self.host.frac_coords if coords is None else coords)
        cache = {}
        for sites in sorted(pending):
            if sites not in pending:
                continue
            for i in sites:
                if i not in cache:
                    cache[i] = images(i)
            mapped = np.sort(np.stack([cache[i] for i in sites], axis=1), axis=1)
            orbit = pending.intersection(map(tuple, mapped))
            if sites not in orbit:
                raise ValueError("Ambiguous site mapping. Check for coincident atoms.")
            pending.difference_update(orbit)
            yield sites, len(orbit)

    def distance(self, i, j):
        """Shortest periodic separation in Angstrom."""
        h = self.host
        d = (h.frac_coords[j] - h.frac_coords[i]) @ h.lattice
        return float(np.linalg.norm(minimum_image(d, h.lattice, h.pbc)))

    def pairs(self, kind):
        """Enumerate nearest or cutoff-limited vacancy pairs and vacancy hops."""
        p, h = self.params, self.host
        explicit = tuple(i - 1 for i in p["defect_sites"])
        if explicit:
            if max(explicit) >= h.num_atoms:
                raise ValueError("defect_sites exceeds the supercell atom count")
            if kind == "cluster":
                span = max(self.distance(i, j) for i, j in combinations(explicit, 2))
                yield explicit, 1, span
                return
            if (
                kind == "migration"
                and h.elements[explicit[0]] == h.elements[explicit[1]]
            ):
                yield explicit, 1, self.distance(*explicit)
                return
            pairs = [explicit]
        else:
            pairs = list(combinations(self.selected, 2))
        if not pairs:
            raise ValueError("Select at least two sites for a pair")
        i, j = np.asarray(pairs).T
        coords = h.frac_coords
        delta = (coords[j] - coords[i]) @ h.lattice
        norms = np.linalg.norm(minimum_image(delta, h.lattice, h.pbc), axis=1)
        distances = {}
        elements = h.elements
        for (i, j), distance in zip(pairs, norms):
            same = elements[i] == elements[j]
            if kind == "migration" and not same:
                continue
            if kind == "schottky" and same:
                continue
            distances[tuple(sorted((i, j)))] = float(distance)
        if not distances:
            raise ValueError("No eligible pair. Check species and supercell size.")
        limit = p["pair_cutoff"] or min(distances.values())
        for sites, count in self.orbits(
            pair for pair, d in distances.items() if d <= limit + self.tol
        ):
            yield sites, count, distances[sites]

    def _voids(self):
        """Find periodic Voronoi vertices or replicate a user-supplied site."""
        cell = self.source
        point = self.params["interstitial_site"]
        if point:
            points = np.array([point])
        else:
            if cell.pbc_dimension != 3:
                raise ValueError("Provide interstitial_site for sheets to avoid vacuum")
            # Voronoi centers of a periodic cloud in a reduced lattice.
            reduced = spglib.niggli_reduce(cell.lattice)
            if reduced is None:
                raise ValueError("Cannot reduce lattice. Specify interstitial_site.")
            frac = (cell.cartesian_coords @ np.linalg.inv(reduced)) % 1
            offsets = np.array(list(product(range(-1, 2), repeat=3)))
            cloud = (frac[:, None] + offsets).reshape(-1, 3) @ reduced
            centers = Voronoi(cloud).vertices
            local = centers @ np.linalg.inv(reduced)
            inside = np.all((local >= -1e-8) & (local < 1 - 1e-8), axis=1)
            points = (centers[inside] @ np.linalg.inv(cell.lattice)) % 1
        repeats = self.params["supercell"]
        shifts = np.array(list(product(*(range(i) for i in repeats))))
        coords = self._wrapped(((points[:, None] + shifts) / repeats).reshape(-1, 3))
        unique = []
        for q in coords:
            if unique:
                delta = (np.asarray(unique) - q) @ self.host.lattice
                d = minimum_image(delta, self.host.lattice, self.host.pbc)
                if np.min(np.linalg.norm(d, axis=1)) < self.tol:
                    continue
            unique.append(q)
        if not unique:
            raise ValueError("No Voronoi sites. Specify interstitial_site.")
        return np.asarray(unique)

    def generate(self):
        """Yield candidate structures before any energy evaluation."""
        h, p = self.host, self.params
        kind = p["defect_type"]
        symbols = set(h.elements)
        if kind == "schottky" and p["element"]:
            raise ValueError("Schottky pairs require both species. Omit element.")
        if kind == "schottky":
            if len(symbols) != 2 or len({h.elements.count(e) for e in symbols}) != 1:
                raise ValueError("Pair Schottky generation requires a binary AB cell")
        if kind in ("divacancy", "cluster", "schottky", "migration"):
            for sites, count, distance in self.pairs(kind):
                remove = sites[:1] if kind == "migration" else sites
                target, origins = edit(h, remove=remove)
                yield Candidate(target, sites, count, origins, distance)
            return
        if kind in ("interstitial", "frenkel"):
            atom = p["element"] or (h.elements[0] if len(symbols) == 1 else "")
            if not atom:
                raise ValueError("Specify element for insertion in a compound")
            voids = self._voids()
            if kind == "frenkel":
                if not p["interstitial_site"]:
                    raise ValueError("Specify interstitial_site for a Frenkel pair")
                # Keep the insertion site fixed and reduce by its stabilizer.
                combined = np.vstack((h.frac_coords, voids[0]))
                groups = self.orbits(
                    ((i, h.num_atoms) for i in self.selected), combined
                )
            else:
                groups = self.orbits(((i,) for i in range(len(voids))), voids)
            for indices, count in groups:
                sites = indices[:1] if kind == "frenkel" else ()
                q = voids[0] if sites else voids[indices[0]]
                delta = (h.frac_coords - q) @ h.lattice
                d = np.linalg.norm(minimum_image(delta, h.lattice, h.pbc), axis=1)
                if d.min() <= self.tol:
                    raise ValueError("Interstitial site coincides with a host atom")
                target, origins = edit(h, remove=sites, add=(atom, q))
                yield Candidate(
                    target,
                    sites,
                    count,
                    origins,
                    float(d[sites[0]]) if sites else 0,
                    tuple(q),
                )
            return
        if kind == "antisite" and p["dopant"] not in symbols:
            raise ValueError("An antisite dopant must belong to the host")
        selected = [
            i
            for i in self.selected
            if kind not in ("antisite", "substitution") or h.elements[i] != p["dopant"]
        ]
        if kind == "dumbbell":
            axis = np.asarray(p["dumbbell_axis"])
            axis /= np.linalg.norm(axis)
            rotations, shifts = self._symmetry()
            inv = np.linalg.inv(h.lattice)
            rotated = (rotations @ (axis @ inv)) @ h.lattice
            valid = abs(rotated @ axis) > 1 - 1e-9
            self._operations = rotations[valid], shifts[valid]
        for sites, count in self.orbits((i,) for i in selected):
            i = sites[0]
            if kind == "vacancy":
                target, origins = edit(h, remove=sites)
            elif kind == "dumbbell":
                delta = 0.5 * p["split_distance"] * axis @ inv
                target, origins = edit(h, add=(h.elements[i], h.frac_coords[i] + delta))
                coords = target.frac_coords.copy()
                coords[i] -= delta
                shifted = (coords[:-1] - coords[-1]) @ h.lattice
                if (
                    np.min(
                        np.linalg.norm(minimum_image(shifted, h.lattice, h.pbc), axis=1)
                    )
                    < self.tol
                ):
                    raise ValueError("Dumbbell overlaps a periodic site")
                target.frac_coords = self._wrapped(coords)
            else:
                target, origins = edit(h, replace={i: p["dopant"]})
            yield Candidate(target, sites, count, origins)
