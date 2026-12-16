"""Candidate period discovery and exact common cells; never establishes a match alone."""
from collections import Counter
from math import lcm

import numpy as np
import spglib
from sympy import Matrix
from sympy.matrices.normalforms import hermite_normal_form

from canvas.geometry.geometry.cell_geometry import CellGeometry
from canvas.geometry.structures.model import Structure

MAX_COMMON_ATOMS = 4096
MAX_ASSIGNMENT_PAIRS = 2_000_000
MAX_MATRIX_COEFFICIENT = 1_000_000


class PeriodicMatchUnavailable(Exception):
    """Candidate discovery or bounded construction could not establish equivalence."""


def _integer_matrix(matrix):
    values = []
    for row in matrix.tolist():
        if any(value.q != 1 or abs(value) > MAX_MATRIX_COEFFICIENT for value in row):
            raise PeriodicMatchUnavailable('Common-cell integer matrix exceeds the supported coefficient bound.')
        values.append([int(value) for value in row])
    return np.asarray(values, dtype=int)


def require_assignment_budget(counts, copies=1):
    if sum((count * copies) ** 2 for count in counts) > MAX_ASSIGNMENT_PAIRS:
        raise PeriodicMatchUnavailable(f'Periodic assignment exceeds the {MAX_ASSIGNMENT_PAIRS} pair budget.')


def primitive_candidate(structure, lattice_tolerance, site_tolerance):
    if structure.num_atoms > MAX_COMMON_ATOMS:
        raise PeriodicMatchUnavailable(f'Periodic comparison supports at most {MAX_COMMON_ATOMS} atoms per common cell.')
    species = {name: i + 1 for i, name in enumerate(sorted(set(structure.atomic_species)))}
    cell = (structure.lattice_vectors, structure.frac_coords, [species[s] for s in structure.atomic_species])
    try:
        dataset = spglib.get_symmetry_dataset(cell, symprec=site_tolerance)
    except (ValueError, RuntimeError) as error:
        raise PeriodicMatchUnavailable('Primitive-period discovery failed.') from error
    if dataset is None:
        raise PeriodicMatchUnavailable('Primitive-period discovery failed.')
    labels = np.asarray(dataset.mapping_to_primitive)
    representatives = [int(np.flatnonzero(labels == label)[0]) for label in dict.fromkeys(labels.tolist())]
    count = len(representatives)
    if not count or structure.num_atoms % count:
        raise PeriodicMatchUnavailable('Primitive-period multiplicities could not be resolved.')
    multiplicity = structure.num_atoms // count
    if any(np.count_nonzero(labels == labels[i]) != multiplicity for i in representatives):
        raise PeriodicMatchUnavailable('Primitive-period multiplicities are inconsistent.')
    try:
        candidate_lattice = np.asarray(dataset.primitive_lattice)
        raw = structure.lattice_vectors @ np.linalg.inv(candidate_lattice)
        if not np.isfinite(raw).all() or np.max(np.abs(raw)) > MAX_MATRIX_COEFFICIENT:
            raise PeriodicMatchUnavailable('Primitive-period matrix exceeds the supported coefficient bound.')
        integer = Matrix(np.rint(raw).astype(int).tolist())
        if abs(integer.det()) != multiplicity:
            raise PeriodicMatchUnavailable('Primitive-period cell index could not be verified.')
        residual = np.asarray(integer, dtype=float) @ candidate_lattice - structure.lattice_vectors
        if np.any(np.linalg.norm(residual, axis=1) > lattice_tolerance * np.linalg.norm(structure.lattice_vectors, axis=1)):
            raise PeriodicMatchUnavailable('Primitive-period lattice reconstruction exceeds the lattice tolerance.')
        # Exact input basis relation; do not accept idealized/averaged lattice or sites.
        lattice = np.linalg.solve(np.asarray(integer, dtype=float), structure.lattice_vectors)
        coordinates = structure.cart_coords[representatives] @ np.linalg.inv(lattice)
    except np.linalg.LinAlgError as error:
        raise PeriodicMatchUnavailable('Primitive-period lattice is singular.') from error
    primitive = Structure(lattice, [structure.atomic_species[i] for i in representatives], coordinates % 1)
    return primitive, integer


def _expand_original(structure, transformation):
    geometry = Structure(structure.lattice_vectors, structure.atomic_species, structure.cart_coords,
                         coords_are_cartesian=True,
                         site_properties={'matching_source_index': np.arange(structure.num_atoms)})
    expanded = CellGeometry.apply_transformation(geometry, transformation)
    sources = np.asarray(expanded.site_properties['matching_source_index'], dtype=int)
    images = (expanded.cart_coords - structure.cart_coords[sources]) @ np.linalg.inv(structure.lattice_vectors)
    rounded = np.rint(images)
    residual = (images - rounded) @ structure.lattice_vectors
    if np.linalg.norm(residual, axis=1).max() > 1e-7:
        raise PeriodicMatchUnavailable('Original-atom image reconstruction could not be verified.')
    return expanded, sources.tolist(), rounded.astype(int).tolist()


def common_supercells(first, second, first_period, second_period, primitive_transform):
    """Intersect row lattices by the exact dual sum, then expand the actual inputs."""
    a = first_period
    b = second_period @ Matrix(primitive_transform).inv()
    denominator = lcm(abs(int(a.det())), abs(int(b.det())))
    dual = (denominator * a.inv().T).col_join(denominator * b.inv().T)
    h = hermite_normal_form(dual.T.applyfunc(int))
    common = denominator * h.inv()
    ta, tb = _integer_matrix(common @ a.inv()), _integer_matrix(common @ b.inv())
    count_a = first.num_atoms * abs(int(Matrix(ta.tolist()).det()))
    count_b = second.num_atoms * abs(int(Matrix(tb.tolist()).det()))
    if count_a != count_b:
        raise PeriodicMatchUnavailable('A common cell with compatible atom counts could not be constructed.')
    if count_a > MAX_COMMON_ATOMS:
        raise PeriodicMatchUnavailable(f'Common cell requires {count_a} atoms; limit is {MAX_COMMON_ATOMS}.')
    copies = count_a // first.num_atoms
    require_assignment_budget(Counter(first.atomic_species).values(), copies)
    ea, sa, ia = _expand_original(first, ta)
    eb, sb, ib = _expand_original(second, tb)
    return ea, eb, dict(num_atoms=count_a, first_expansion=ta.tolist(), second_expansion=tb.tolist(),
                       first_source_indices=sa, second_source_indices=sb, first_images=ia, second_images=ib)
