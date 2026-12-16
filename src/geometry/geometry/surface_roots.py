"""Bounded integer similarities of the full metric of two surface lattice rows."""

from numbers import Integral, Real

import numpy as np

from canvas.geometry.geometry.cell_geometry import CellGeometry


def enumerate_surface_roots(structure, max_root=25, tolerance=1e-8):
    """Return one smallest nonnegative-angle proper similarity per area root.

    Roots are integers 1..1000; tolerance is a relative Cartesian similarity
    residual in (0, 1e-3]. A two-dimensional integer Gauss reduction makes the
    length-bounded vector search independent of arbitrary input basis shears.
    Reduction takes at most 100 steps; reduction and final transformation
    coefficients are limited to absolute value 1e6. Inputs beyond those finite
    numerical/work limits raise ValueError rather than claiming infeasibility.
    """
    if isinstance(max_root, (bool, np.bool_)) or not isinstance(max_root, Integral) or not 1 <= max_root <= 1000:
        raise ValueError('max_root/root must be an integer from 1 through 1000.')
    if (isinstance(tolerance, (bool, np.bool_)) or not isinstance(tolerance, Real)
            or not np.isfinite(tolerance) or not 0 < tolerance <= 1e-3):
        raise ValueError('tolerance must be finite and in (0, 1e-3].')
    work = CellGeometry._working_structure(structure)
    surface = work.lattice_vectors[:2]
    basis = surface.copy()
    mapping = np.eye(2, dtype=np.int64)
    for _ in range(100):
        lengths = np.einsum('ij,ij->i', basis, basis)
        if lengths[1] < lengths[0]:
            basis = np.array([basis[1], -basis[0]])
            mapping = np.array([mapping[1], -mapping[0]])
            lengths = lengths[::-1]
        projection = float(np.dot(basis[0], basis[1]) / lengths[0])
        # Equivalent hexagonal bases can oscillate across +/-0.5 by roundoff.
        # Stop at that reduced boundary; enumeration below still uses the
        # actual metric and length bounds, so no candidate vectors are omitted.
        if abs(projection) <= 0.5 + 1e-12:
            break
        quotient = int(np.rint(projection))
        if abs(quotient) > 1_000_000:
            raise ValueError('Surface basis reduction exceeds the 1e6 integer coefficient limit.')
        mapping[1] -= quotient * mapping[0]
        if np.max(np.abs(mapping)) > 1_000_000:
            raise ValueError('Surface basis reduction exceeds the 1e6 integer coefficient limit.')
        basis = mapping @ surface
    else:
        raise ValueError('Surface basis reduction exceeds the 100-step search limit.')

    normal = np.cross(basis[0], basis[1])
    normal /= np.linalg.norm(normal)
    length = np.linalg.norm(basis[0])
    first_axis = basis[0] / length
    second_axis = np.cross(normal, first_axis)
    x = float(basis[1] @ first_axis)
    y = float(basis[1] @ second_axis)
    # Rows in an orthonormal physical plane; no metric component is dropped.
    planar = np.array([[length, 0.], [x, y]])
    inverse_planar = np.linalg.inv(planar)
    inverse_mapping = np.array([[mapping[1, 1], -mapping[0, 1]],
                                [-mapping[1, 0], mapping[0, 0]]], dtype=np.int64)
    radius = np.sqrt(max_root * (1 + tolerance))
    q_limit = int(np.ceil(radius * length / y))
    records = {}
    for q in range(-q_limit, q_limit + 1):
        remaining = radius**2 - (q * y / length)**2
        if remaining < 0:
            continue
        half_width = np.sqrt(remaining)
        center = -q * x / length
        for p in range(int(np.ceil(center - half_width)), int(np.floor(center + half_width)) + 1):
            # A proper planar similarity is fixed by its first row. Its second
            # row must also lie on the integer lattice, not merely have a
            # matching first-vector length (which fails on oblique cells).
            r = int(np.rint(-q * (x*x + y*y) / length**2))
            s = int(np.rint(p + 2*q*x / length))
            root = p*s - q*r
            if not 1 <= root <= max_root:
                continue
            reduced_transform = np.array([[p, q], [r, s]], dtype=np.int64)
            physical = inverse_planar @ reduced_transform @ planar
            if not np.allclose(physical @ physical.T, root * np.eye(2),
                               atol=tolerance * root, rtol=0):
                continue
            transform = inverse_mapping @ reduced_transform @ mapping
            if np.max(np.abs(transform)) > 1_000_000:
                raise ValueError('Root transformation exceeds the 1e6 integer coefficient search limit.')
            angle = float(np.degrees(np.arctan2(physical[0, 1], physical[0, 0])) % 360)
            if min(angle, 360 - angle) < 1e-10:
                angle = 0.
            matrix = np.eye(3, dtype=np.int64)
            matrix[:2, :2] = transform
            entry = {'root': int(root), 'rotation': angle, 'matrix': matrix.tolist(),
                     'area_multiple': int(root), 'num_atoms': int(root * work.num_atoms)}
            previous = records.get(root)
            if previous is None or (round(angle, 10), matrix.tolist()) < (round(previous['rotation'], 10), previous['matrix']):
                records[root] = entry
    return [records[root] for root in sorted(records)]
