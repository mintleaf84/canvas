"""Complete lattice-image searches for pair and joint-triplet interpolation."""
import itertools
import numpy as np


def images_within(delta, lattice, radius, *, pbc=(True, True, True)):
    """Return all delta+n@lattice inside a Cartesian sphere, with their n@lattice.

    If |v|<=r, |(v@inv(A))[i]|<=r*|inv(A)[:,i]|. Thus these integer
    bounds are complete even for highly skew, unreduced lattice bases.
    Nonperiodic lattice coefficients are fixed to zero, including slabs/wires.
    """
    lattice = np.asarray(lattice, float)
    delta = np.asarray(delta, float)
    inv = np.linalg.inv(lattice)
    frac = delta @ inv
    span = (radius + 1e-9) * np.linalg.norm(inv, axis=0)
    lo = np.ceil(-frac-span-1e-10).astype(int)
    hi = np.floor(-frac+span+1e-10).astype(int)
    periodic = np.asarray(pbc, dtype=bool)
    if periodic.shape != (3,):
        raise ValueError("pbc must contain three flags.")
    lo = np.where(periodic, lo, 0)
    hi = np.where(periodic, hi, 0)
    translations, vectors = [], []
    for n in itertools.product(*(range(a, b+1) for a, b in zip(lo, hi))):
        shift = np.asarray(n) @ lattice
        v = delta + shift
        if np.dot(v, v) <= (radius+1e-9)**2:
            translations.append(shift)
            vectors.append(v)
    return np.asarray(vectors).reshape(-1, 3), np.asarray(translations).reshape(-1, 3)


def nearest_images(delta, lattice, *, pbc=(True, True, True)):
    lattice = np.asarray(lattice, float)
    center = -np.rint(np.asarray(delta) @ np.linalg.inv(lattice))
    periodic = np.asarray(pbc, dtype=bool)
    if periodic.shape != (3,):
        raise ValueError("pbc must contain three flags.")
    center = np.where(periodic, center, 0.)
    offsets = [(-1, 0, 1) if flag else (0,) for flag in periodic]
    trial = np.array(list(itertools.product(*offsets))) + center
    radius = np.linalg.norm(np.asarray(delta) + trial @ lattice, axis=1).min()
    vectors, shifts = images_within(delta, lattice, radius, pbc=pbc)
    d2 = np.einsum('ij,ij->i', vectors, vectors)
    mask = np.abs(d2-d2.min()) <= 1e-9 * max(1., d2.min())
    return vectors[mask], shifts[mask]


def joint_images(delta_k, delta_i, lattice, cutoff=None, *, shortest=False,
                 pbc=(True, True, True)):
    """Joint images minimizing the symmetric sum of three squared edge lengths.

    Unlike independent pair MICs this choice is invariant under all three
    choices of anchor atom. With cutoff, return every embedding whose three
    edges satisfy it. Set shortest=True to retain only the joint minima within
    that support for Fourier interpolation.
    """
    if cutoff is None:
        x, _ = nearest_images(delta_k, lattice, pbc=pbc)
        y, _ = nearest_images(delta_i, lattice, pbc=pbc)
        bound = min(np.dot(a,a)+np.dot(b,b)+np.dot(a-b,a-b) for a in x for b in y)
        radius = np.sqrt(bound)
    else:
        radius = float(cutoff)
        bound = 3.0 * radius**2
    xs, ks = images_within(delta_k, lattice, radius, pbc=pbc)
    ys, ins = images_within(delta_i, lattice, radius, pbc=pbc)
    best = np.inf
    result = []
    for x, k in zip(xs, ks):
        d2 = np.einsum('ij,ij->i', ys-x, ys-x)
        scores = np.dot(x,x) + np.einsum('ij,ij->i', ys, ys) + d2
        for pos in range(len(ys)):
            if cutoff is not None:
                if d2[pos] > (cutoff+1e-9)**2:
                    continue
                if not shortest:
                    result.append((k, ins[pos]))
                    continue
            score = scores[pos]
            tol = 1e-9*max(1., bound)
            if score < best-tol:
                best, result = score, [(k, ins[pos])]
            elif abs(score-best) <= tol:
                result.append((k, ins[pos]))
    return np.asarray(result, float).reshape(-1, 2, 3)
