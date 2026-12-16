"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.crystor.fingerprint
Author: CANVAS Core Development Team

Structure fingerprints and geometric equivalence for Crystor.
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.md.result
Author: CANVAS Core Development Team
This module owns descriptors and structural matching; it does not rank energies,
manage clusters, call potentials, or write outputs. Low-level periodic geometry
is implemented here as matcher infrastructure. Deduplication consumes these
functions from dedup.py.

RDF is an auxiliary descriptor, not a proof of equivalence. same_structure
checks species-preserving coordinates after supported cell mappings and bounded
residual strain. Integer basis maps and common supercells are enumerated with
reciprocal bounds and an explicit search budget; budget exhaustion is unresolved,
not evidence of inequivalence.
"""
from __future__ import annotations

from itertools import combinations, product
from collections import Counter
from math import gcd, lcm
import numpy as np
from scipy.optimize import linear_sum_assignment

from canvas.core.structure import Structure
from canvas.core.builder import StructureBuilder


def validate_lattice(lattice):
    a = np.asarray(lattice, dtype=float)
    if a.shape != (3, 3) or not np.all(np.isfinite(a)) or not np.isfinite(np.linalg.det(a)) or abs(np.linalg.det(a)) < 1e-10:
        raise ValueError('Crystor requires a finite, nonsingular 3x3 lattice.')
    return a


def nearest_displacement(delta, lattice, pbc):
    """Exact closest image using a Cartesian upper bound and reciprocal bounds."""
    a = validate_lattice(lattice)
    d = np.asarray(delta, dtype=float).copy()
    flags = np.asarray(pbc, dtype=bool)
    d[flags] -= np.rint(d[flags])
    best = d @ a
    radius = np.linalg.norm(best)
    bounds = radius * np.linalg.norm(np.linalg.inv(a), axis=0) + 1e-10
    axes = [range(int(np.ceil(d[k]-bounds[k])), int(np.floor(d[k]+bounds[k]))+1)
            if flags[k] else (0,) for k in range(3)]
    for shift in product(*axes):
        trial = (d - shift) @ a
        if np.dot(trial, trial) < np.dot(best, best):
            best = trial
    return best


def image_shifts(lattice, pbc, radius, delta=None):
    """Enumerate translations whose image can be within a Cartesian sphere."""
    a = validate_lattice(lattice)
    d = np.zeros(3) if delta is None else np.asarray(delta, dtype=float)
    bound = float(radius) * np.linalg.norm(np.linalg.inv(a), axis=0) + 1e-10
    axes = [range(int(np.ceil(-d[k]-bound[k])), int(np.floor(-d[k]+bound[k]))+1)
            if pbc[k] else (0,) for k in range(3)]
    return product(*axes)


def neighbor_distances(struct, cutoff):
    """Directed physical neighbors including self images, excluding only i=j,R=0."""
    a = validate_lattice(struct.lattice)
    pbc = tuple(struct.pbc)
    frac = np.array(struct.frac_coords, dtype=float, copy=True)
    for k in range(3):
        if pbc[k]:
            frac[:, k] %= 1.0
    # Wrapped periodic coordinates differ by at most one lattice unit.
    bound = cutoff*np.linalg.norm(np.linalg.inv(a),axis=0)+1+1e-10
    axes = [range(-int(np.ceil(bound[k])),int(np.ceil(bound[k]))+1) if pbc[k] else (0,)
            for k in range(3)]
    delta = frac[None,:,:]-frac[:,None,:]
    for shift in product(*axes):
        distances = np.linalg.norm((delta+shift) @ a,axis=-1)
        valid = distances <= cutoff+1e-10
        if not any(shift):
            np.fill_diagonal(valid,False)
        ii,jj = np.nonzero(valid)
        for i,j in zip(ii,jj):
            yield int(i),int(j),float(distances[i,j])


def gaussian_smooth_1d(
    signal: np.ndarray,
    sigma_bins: float = 1.5,
    kernel_radius: int = 5,
) -> np.ndarray:
    """Applies a 1D discrete Gaussian smoothing convolution to a radial histogram."""
    x = np.arange(-kernel_radius, kernel_radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / max(sigma_bins, 1e-4)) ** 2)
    kernel /= np.sum(kernel)
    smoothed = np.convolve(signal, kernel, mode="full")
    return smoothed[kernel_radius:kernel_radius + len(signal)]


def compute_rdf_fingerprint(
    struct: Structure,
    r_max: float = 8.0,
    num_bins: int = 80,
    sigma: float = 0.10,
) -> np.ndarray:
    """
    Computes the unit-normalized smoothed Radial Distribution Function (RDF)
    topological fingerprint vector. Respects directional periodic boundary conditions.
    """
    if not np.isfinite(r_max) or r_max <= 0 or int(num_bins) != num_bins or num_bins < 2:
        raise ValueError("RDF requires positive r_max and at least two integer bins.")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("RDF sigma must be finite and positive.")
    _, channels = _histograms(struct,r_max,int(num_bins))
    histogram = channels.sum(axis=0)
    smoothed = gaussian_smooth_1d(histogram, sigma_bins=sigma/(r_max/num_bins),
                                   kernel_radius=min(5, (int(num_bins)-1)//2))
    norm = np.linalg.norm(smoothed)
    return smoothed/norm if norm > 0 else smoothed


def _histograms(struct,r_max=8.,num_bins=80):
    key = (r_max,num_bins,np.asarray(struct.lattice).tobytes(),
           np.asarray(struct.frac_coords).tobytes(),tuple(struct.elements),tuple(struct.pbc))
    cached = getattr(struct,'_crystor_rdf_cache',None)
    if cached is not None and cached[0] == key:
        return cached[1]
    labels = sorted(set(struct.elements))
    pairs = [(a,b) for i,a in enumerate(labels) for b in labels[i:]]
    counts = np.zeros((len(pairs),num_bins))
    indices = {pair:i for i,pair in enumerate(pairs)}
    for i,j,distance in neighbor_distances(struct,r_max):
        pair = tuple(sorted((struct.elements[i],struct.elements[j])))
        counts[indices[pair],min(int(distance/r_max*num_bins),num_bins-1)] += 1
    struct._crystor_rdf_cache = (key,(pairs,counts))
    return pairs,counts


def compute_chemical_fingerprint(struct):
    """Return element-pair channel labels and the normalized channel descriptor."""
    pairs,counts = _histograms(struct)
    flat = np.concatenate([gaussian_smooth_1d(row,sigma_bins=1.) for row in counts])
    norm = np.linalg.norm(flat)
    return pairs,flat/norm if norm else flat


def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    """Evaluates the inner-product cosine similarity between two fingerprint vectors."""
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    if denom < 1e-12:
        return 0.0
    return float(np.dot(v1, v2) / denom)


def _canonical(struct):
    lattice, frac, elements = struct.lattice, struct.frac_coords, struct.elements
    if any(struct.pbc):
        import spglib
        numbers = np.asarray(struct.atomic_numbers)
        partial = not all(struct.pbc)
        cell = spglib.standardize_cell((lattice,frac,numbers),to_primitive=True,
                                       no_idealize=True,symprec=1e-3)
        if cell is not None:
            primitive,positions,types = cell
            if partial:
                # A non-idealized primitive basis stays in the original Cartesian
                # frame. Accept only reductions along physical periodic axes.
                transform = primitive @ np.linalg.inv(lattice)
                nonperiodic = np.where(~np.asarray(struct.pbc))[0]
                is_periodic = np.max(abs(transform[:,nonperiodic]),axis=1) < 1e-6
                if int(is_periodic.sum()) != sum(struct.pbc):
                    return np.asarray(lattice),np.asarray(frac),np.asarray(elements)
                remaining = transform[~is_periodic][:,nonperiodic]
                if not np.allclose(np.sort(abs(remaining),axis=1),np.sort(np.eye(len(nonperiodic)),axis=1),atol=1e-6):
                    return np.asarray(lattice),np.asarray(frac),np.asarray(elements)
                periodic_rows = iter(np.where(is_periodic)[0])
                open_rows = iter(np.where(~is_periodic)[0])
                order = [next(periodic_rows) if flag else next(open_rows) for flag in struct.pbc]
                lattice = primitive[order].copy()
                if np.linalg.det(lattice) < 0: lattice[0] *= -1
                frac = (positions @ primitive) @ np.linalg.inv(lattice)
            else:
                lattice,frac = primitive,positions
            elements = [Structure.Z_TO_ELEMENT[int(z)] for z in types]
    return np.asarray(lattice),np.asarray(frac),np.asarray(elements)


class MappingSearchLimitError(RuntimeError):
    """Matching is unresolved because its explicit search budget was exhausted."""


class _MappingBudget:
    def __init__(self, limit):
        self.left = int(limit)
    def spend(self, amount=1):
        self.left -= int(amount)
        if self.left < 0:
            raise MappingSearchLimitError("Crystal mapping search budget exhausted; equivalence is unresolved")


def _integer_det(matrix):
    rows = [[int(value) for value in row] for row in matrix]
    if len(rows) == 1:
        return rows[0][0]
    if len(rows) == 2:
        return rows[0][0]*rows[1][1]-rows[0][1]*rows[1][0]
    a,b,c = rows
    return a[0]*(b[1]*c[2]-b[2]*c[1])-a[1]*(b[0]*c[2]-b[2]*c[0])+a[2]*(b[0]*c[1]-b[1]*c[0])


def _reduce_periodic(cell, flags, budget):
    """LLL row-basis reduction with an integer transformation; open axes untouched."""
    lattice, frac, elements = cell
    periodic = np.flatnonzero(flags)
    basis = lattice[periodic].copy()
    transform = np.eye(len(periodic), dtype=np.int64)
    def orthogonalize():
        star = basis.copy();mu = np.zeros((len(basis),len(basis)))
        for i in range(len(basis)):
            for j in range(i):
                mu[i,j] = np.dot(basis[i],star[j])/np.dot(star[j],star[j])
                star[i] -= mu[i,j]*star[j]
        return mu,np.sum(star*star,axis=1)
    k = 1
    while k < len(basis):
        budget.spend()
        mu,norms = orthogonalize()
        for j in range(k-1,-1,-1):
            q = int(np.rint(mu[k,j]))
            if q:
                if abs(q) > 10**8 or int(np.max(abs(transform)))*(1+abs(q)) > 2**50:
                    raise MappingSearchLimitError("Integer basis reduction exceeds reliable numerical range")
                basis[k] -= q*basis[j]
                transform[k] -= q*transform[j]
                mu,norms = orthogonalize()
        if norms[k] >= (.75-mu[k,k-1]**2)*norms[k-1]:
            k += 1
        else:
            basis[[k,k-1]] = basis[[k-1,k]]
            transform[[k,k-1]] = transform[[k-1,k]]
            k = max(1,k-1)
    full = np.eye(3,dtype=np.int64)
    full[np.ix_(periodic,periodic)] = transform
    if np.linalg.det(full @ lattice) < 0:
        full[periodic[0]] *= -1
    result_lattice = full @ lattice
    result_frac = frac @ np.linalg.inv(full.astype(float))
    result_frac[:,flags] %= 1.
    return result_lattice,result_frac,np.asarray(elements)


def _lattice_mappings(target, source, index, strain, budget):
    """Enumerate all integer row maps within a singular-strain length bound.

    Reciprocal bounds, not a fixed coefficient range, bound the search. Pair
    scalar products prune incompatible rows; exact integer determinants certify
    the requested sublattice index. Final singular values check the actual strain.
    """
    d = len(target)
    reciprocal = np.linalg.pinv(source)
    lists = []
    for vector in target:
        length = np.linalg.norm(vector)
        upper = length*np.exp(strain)+1e-8
        lower = max(0.,length*np.exp(-strain)-1e-8)
        raw_bounds = upper*np.linalg.norm(reciprocal,axis=0)+1e-8
        if not np.all(np.isfinite(raw_bounds)) or np.any(raw_bounds > 10**8):
            raise MappingSearchLimitError("Lattice-vector enumeration exceeds reliable numerical range")
        bounds = np.floor(raw_bounds).astype(int)
        count = 1
        for bound in bounds:count *= 2*int(bound)+1
        budget.spend(count)
        candidates = []
        for row in product(*(range(-int(bound),int(bound)+1) for bound in bounds)):
            value = np.asarray(row) @ source
            norm = np.linalg.norm(value)
            if lower <= norm <= upper and norm > 1e-10:
                candidates.append((np.asarray(row,dtype=np.int64),value))
        candidates.sort(key=lambda item:abs(np.linalg.norm(item[1])-length))
        if not candidates:return
        lists.append(candidates)
    selected = [];vectors = []
    def build(depth):
        if depth == d:
            matrix = np.asarray(selected)
            if abs(_integer_det(matrix)) == index:
                yield matrix.copy()
            return
        for row,vector in lists[depth]:
            budget.spend()
            if any(abs(np.dot(vector,previous)-np.dot(target[depth],target[j])) >
                   np.expm1(2*strain)*np.linalg.norm(vector)*np.linalg.norm(previous)+1e-7
                   for j,previous in enumerate(vectors)):
                continue
            if depth and np.linalg.matrix_rank(np.asarray(vectors+[vector]),tol=1e-9) < depth+1:
                continue
            selected.append(row);vectors.append(vector)
            yield from build(depth+1)
            selected.pop();vectors.pop()
    yield from build(0)


def _hnf_matrices(index, dimension, budget):
    """Row Hermite forms enumerate finite-index periodic sublattices once."""
    for a in range(1,index+1):
        if index % a:continue
        if dimension == 1:
            if a == index:
                budget.spend();yield np.array([[a]],dtype=np.int64)
        elif dimension == 2:
            b = index//a
            for x in range(b):
                budget.spend();yield np.array([[a,x],[0,b]],dtype=np.int64)
        else:
            for b in range(1,index//a+1):
                if index % (a*b):continue
                c = index//(a*b)
                for x,y,z in product(range(b),range(c),range(c)):
                    budget.spend();yield np.array([[a,x,y],[0,b,z],[0,0,c]],dtype=np.int64)


def _expand_periodic(cell, flags, matrix, budget):
    lattice,frac,elements = cell
    index = abs(_integer_det(matrix))
    full = np.eye(3,dtype=np.int64)
    periodic = np.flatnonzero(flags)
    full[np.ix_(periodic,periodic)] = matrix
    # Bound native builder enumeration before invoking it.
    corners = np.asarray(list(product((0,1),repeat=3))) @ full
    cost = 1
    for span in corners.max(axis=0)-corners.min(axis=0)+3:cost *= int(span)
    budget.spend(cost)
    original = Structure(lattice,frac,list(elements))
    expanded,indices,_ = StructureBuilder.make_supercell(original,full)
    if expanded.num_atoms != len(elements)*index:
        raise RuntimeError("Native supercell builder returned an inconsistent atom count")
    coords = expanded.frac_coords.copy()
    # Native builder wraps all directions; restore unwrapped open coordinates.
    coords[:,~flags] = frac[indices][:,~flags]
    return expanded.lattice,coords,np.asarray(expanded.elements)


def _support_ball(points):
    """Smallest enclosing ball of at most four 3D support points."""
    if not len(points):return np.zeros(3),-1.
    best = None
    for n in range(1,len(points)+1):
        for chosen in combinations(points,n):
            chosen = np.asarray(chosen);delta = chosen[1:]-chosen[0]
            if n == 1:center = chosen[0]
            else:
                if np.linalg.matrix_rank(delta,tol=1e-11) < n-1:continue
                center = chosen[0]+np.linalg.lstsq(2*delta,np.sum(delta*delta,axis=1),rcond=None)[0]
            radius = float(np.max(np.linalg.norm(chosen-center,axis=1)))
            if np.all(np.linalg.norm(points-center,axis=1) <= radius+1e-9):
                if best is None or radius < best[1]:best = center,radius
    if best is None:raise RuntimeError("Failed to construct a finite enclosing ball")
    return best


def _translation_fits(vectors, tolerance, budget):
    points = np.asarray(vectors)/max(tolerance,1e-15)
    mean = points.mean(axis=0)
    if np.max(np.linalg.norm(points-mean,axis=1)) <= 1.+1e-8:return True
    # Iterative Welzl search avoids Python recursion depth on large cells.
    points = points[np.random.default_rng(0).permutation(len(points))]
    stack = [[len(points),[],0]];ball = (np.zeros(3),-1.)
    while stack:
        budget.spend()
        n,boundary,stage = stack[-1]
        if n == 0 or len(boundary) == 4:
            ball = _support_ball(np.asarray(boundary).reshape(-1,3));stack.pop();continue
        if stage == 0:
            stack[-1][2] = 1;stack.append([n-1,boundary,0])
        elif stage == 1:
            if np.linalg.norm(points[n-1]-ball[0]) <= ball[1]+1e-9:
                stack.pop()
            else:
                stack[-1][2] = 2;stack.append([n-1,boundary+[points[n-1]],0])
        else:stack.pop()
    actual_radius = np.max(np.linalg.norm(points-ball[0],axis=1))
    if actual_radius > ball[1]+1e-7:
        raise MappingSearchLimitError("Translation centering is numerically unresolved")
    return ball[1] <= 1.+1e-8 and actual_radius <= 1.+1e-8


def _match_atoms(target, aligned, ex, ey, lattice, flags, tolerance, budget):
    """Element-preserving bijection plus optimized global translation.

    A feasible maximum-displacement assignment takes precedence over a smaller
    total-distance assignment that exceeds tolerance. Ambiguous assignments and
    periodic images are enumerated if the fast assignment does not certify a fit.
    """
    n = len(ex)
    inverse = np.linalg.inv(lattice)
    flags = np.asarray(flags, dtype=bool)
    diameter = 2 * tolerance + 1e-9
    bound = diameter * np.linalg.norm(inverse, axis=0) + 1e-10
    counts = Counter(ex)
    anchor = min(range(n), key=lambda i: counts[ex[i]])
    species_match = ex[:, None] == ey[None, :]
    for j in np.flatnonzero(ey == ex[anchor]):
        budget.spend(n*n)
        shifted = aligned + target[anchor] - aligned[j]
        delta = (target[:, None, :] - shifted[None, :, :]) @ inverse
        wrapped = delta.copy()
        wrapped[..., flags] -= np.rint(wrapped[..., flags])
        # Reciprocal bounds are necessary for every short periodic image.
        # Apply them to all pairs at once before enumerating image options.
        feasible = species_match & np.all(abs(wrapped) <= bound, axis=-1)
        feasible[anchor, :] = False
        feasible[:, j] = False
        feasible[anchor, j] = True
        if not np.all(feasible.any(axis=0)) or not np.all(feasible.any(axis=1)):
            continue
        options = {}
        cost = np.full((n, n), 1e6)
        for k, l in zip(*np.nonzero(feasible)):
            if k == anchor:
                vectors = [np.zeros(3)]
            else:
                value = wrapped[k, l]
                axes = [
                    range(int(np.ceil(-value[i] - bound[i])),
                          int(np.floor(-value[i] + bound[i])) + 1)
                    if flags[i] else (0,) for i in range(3)
                ]
                vectors = [(value + shift) @ lattice for shift in product(*axes)]
                vectors = [v for v in vectors if np.linalg.norm(v) <= diameter]
                vectors.sort(key=np.linalg.norm)
            if vectors:
                options[k, l] = vectors
                cost[k, l] = np.linalg.norm(vectors[0])
        if np.any(cost.min(axis=0) >= 1e6) or np.any(cost.min(axis=1) >= 1e6):continue
        rows,cols = linear_sum_assignment(cost)
        if np.max(cost[rows,cols]) >= 1e6:continue
        if _translation_fits([options[k,l][0] for k,l in zip(rows,cols)],tolerance,budget):return True
        choices = [[(l,v) for l in range(n) for v in options.get((k,l),())] for k in range(n)]
        order = sorted(range(n),key=lambda k:len(choices[k]))
        selected = [];used = set();assigned = []
        stack = [iter(choices[order[0]])]
        while stack:
            budget.spend()
            try:l,v = next(stack[-1])
            except StopIteration:
                stack.pop()
                if assigned:
                    used.remove(assigned.pop());selected.pop()
                continue
            if l in used or any(np.linalg.norm(v-w) > 2*tolerance+1e-9 for w in selected):continue
            used.add(l);assigned.append(l);selected.append(v)
            if len(selected) == n:
                if _translation_fits(selected,tolerance,budget):return True
                used.remove(assigned.pop());selected.pop()
            else:
                stack.append(iter(choices[order[len(selected)]]))
    return False


def _rod_angle_search(target, aligned, ex, ey, lattice, flags, tolerance, axis, budget):
    """Certified angular interval pruning for the remaining 1D azimuth.

    Rotation moves a centered atom by at most 2*r*sin(delta_angle/2).
    Enlarging the displacement tolerance by this bound gives a necessary test
    for the entire interval. Near an unresolved numerical boundary we raise,
    rather than silently returning an inequivalence verdict.
    """
    centered = aligned-aligned.mean(axis=0)
    radial = centered-np.outer(centered @ axis,axis)
    radius = np.max(np.linalg.norm(radial,axis=1),initial=0.)
    if radius < 1e-12:return False
    cross = np.array([[0.,-axis[2],axis[1]],[axis[2],0.,-axis[0]],[-axis[1],axis[0],0.]])
    stack = [(0.,np.pi)]
    while stack:
        budget.spend()
        angle,half = stack.pop()
        rotation = np.cos(angle)*np.eye(3)+(1-np.cos(angle))*np.outer(axis,axis)-np.sin(angle)*cross
        trial = centered @ rotation
        if _match_atoms(target,trial,ex,ey,lattice,flags,tolerance,budget):return True
        uncertainty = 2*radius*np.sin(half/2)
        if not _match_atoms(target,trial,ex,ey,lattice,flags,tolerance+uncertainty,budget):continue
        if uncertainty <= max(1e-9,tolerance*1e-7):
            raise MappingSearchLimitError("Rod rotation is unresolved at the numerical tolerance boundary")
        stack.extend(((angle-half/2,half/2),(angle+half/2,half/2)))
    return False


def _match_cells(target, source, flags, index, tolerance, strain, budget):
    a,x,ex = target;b,y,ey = source;periodic = np.flatnonzero(flags)
    cartx = x @ a
    for matrix in _lattice_mappings(a[periodic],b[periodic],index,strain,budget):
        budget.spend()
        bb,yy,types = _expand_periodic(source,flags,matrix,budget)
        if sorted(ex) != sorted(types):continue
        source_basis = bb[periodic];target_basis = a[periodic]
        u,_,vt = np.linalg.svd(source_basis.T @ target_basis)
        sign = np.eye(3);sign[-1,-1] = np.linalg.det(u @ vt)
        rotations = [u @ sign @ vt]
        if len(periodic) == 1:
            axis = target_basis[0]/np.linalg.norm(target_basis[0])
            reference = cartx-cartx[0]
            transverse = reference-np.outer(reference @ axis,axis)
            k = int(np.argmax(np.linalg.norm(transverse,axis=1)))
            if np.linalg.norm(transverse[k]) > 1e-8:
                def frame(basis,direction):
                    z = basis[0]/np.linalg.norm(basis[0]);v = direction-z*np.dot(direction,z)
                    if np.linalg.norm(v) < 1e-10:return None
                    v /= np.linalg.norm(v)
                    return np.array([v,np.cross(z,v),z])
                first = frame(target_basis,reference[k])
                carts = yy @ bb
                for j in np.flatnonzero(types == ex[0]):
                    for l in np.flatnonzero(types == ex[k]):
                        second = frame(source_basis,carts[l]-carts[j])
                        if second is not None:rotations.append(second.T @ first)
        for rotation in rotations:
            base = source_basis @ rotation;pinv = np.linalg.pinv(base)
            affine = pinv @ target_basis+np.eye(3)-pinv @ base
            stretches = np.linalg.svd(affine,compute_uv=False)
            if np.linalg.det(affine) <= 0 or np.max(abs(np.log(stretches))) > strain+1e-8:continue
            aligned = yy @ bb @ rotation @ affine
            if _match_atoms(cartx,aligned,ex,types,a,flags,tolerance,budget):return True
        if len(periodic) == 1:
            base = source_basis @ rotations[0];pinv = np.linalg.pinv(base)
            affine = pinv @ target_basis+np.eye(3)-pinv @ base
            stretches = np.linalg.svd(affine,compute_uv=False)
            if np.linalg.det(affine) > 0 and np.max(abs(np.log(stretches))) <= strain+1e-8:
                aligned = yy @ bb @ rotations[0] @ affine
                axis = target_basis[0]/np.linalg.norm(target_basis[0])
                if _rod_angle_search(cartx,aligned,ex,types,a,flags,tolerance,axis,budget):return True
    return False


def _periodic_measure(lattice, flags):
    basis = lattice[flags]
    return np.prod(np.linalg.svd(basis, compute_uv=False))


def _pair_distances(struct, cutoff):
    """Cache exact, species-resolved distances used by the necessary bound."""
    key = (struct.lattice.tobytes(), struct.frac_coords.tobytes(),
           tuple(struct.elements), tuple(struct.pbc), cutoff)
    cached = getattr(struct, "_match_distance_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    pairs = {}
    for i, j, distance in neighbor_distances(struct, cutoff):
        label = (struct.elements[i], struct.elements[j])
        pairs.setdefault(label, []).append(distance)
    values = {label: np.sort(distances) for label, distances in pairs.items()}
    struct._match_distance_cache = (key, values)
    return values


def _distance_bound_excludes(first, second, tolerance, strain):
    """Reject only a violation of the deformation and displacement bounds.

    In any common cell the directed pair distributions repeat in proportion
    to its atom count. Each mapped distance can grow by at most the largest
    allowed stretch and two atomic residuals (including the inverse map).
    The same inequality then holds for every sorted order statistic.
    """
    if strain > 1.0:
        return False
    cutoff = 6.0
    multiplicity = lcm(first.num_atoms, second.num_atoms)
    if multiplicity > 256 or max(first.num_atoms, second.num_atoms) > 64:
        return False
    for struct in (first, second):
        periodic = np.asarray(struct.pbc)
        bound = cutoff * np.linalg.norm(np.linalg.inv(struct.lattice), axis=0)
        if np.prod(2 * np.ceil(bound[periodic] + 1) + 1) > 4096:
            return False
    a, b = _pair_distances(first, cutoff), _pair_distances(second, cutoff)
    stretch = np.exp(strain + 1e-8)
    for label in a.keys() | b.keys():
        x = np.repeat(a.get(label, ()), multiplicity // first.num_atoms)
        y = np.repeat(b.get(label, ()), multiplicity // second.num_atoms)
        n = min(len(x), len(y))
        if (np.any(y[:n] > stretch * (x[:n] + 2*tolerance) + 1e-7)
                or np.any(x[:n] > stretch * (y[:n] + 2*tolerance) + 1e-7)):
            return True
        # A missing neighbor has a distance beyond the cutoff. Reject only
        # when its mapped counterpart would have had to appear below it.
        if len(x) > n and stretch * (x[n] + 2*tolerance) + 1e-7 < cutoff:
            return True
        if len(y) > n and stretch * (y[n] + 2*tolerance) + 1e-7 < cutoff:
            return True
    return False


def _certified_primitive(struct, budget):
    """Propose a primitive cell and verify all atoms of its exact expansion."""
    original = (struct.lattice, struct.frac_coords, np.asarray(struct.elements))
    proposal = _canonical(struct)
    n = len(proposal[2])
    if not n or n >= struct.num_atoms or struct.num_atoms % n:
        return original, 0.0
    transform = original[0] @ np.linalg.inv(proposal[0])
    nearest = np.rint(transform)
    if not np.allclose(transform, nearest, atol=1e-9, rtol=0.0):
        return original, 0.0
    integer = nearest.astype(np.int64)
    if abs(_integer_det(integer)) != struct.num_atoms // n:
        return original, 0.0
    # Derive the basis from the original cell after validating the integer
    # relation so the certified periodic lattice cannot drift across repeats.
    proposal = (np.linalg.solve(integer, original[0]), proposal[1], proposal[2])
    flags = np.ones(3, dtype=bool)
    lattice, coords, labels = _expand_periodic(proposal, flags, integer, budget)
    epsilon = 1e-8
    if _match_atoms(
        original[1] @ original[0], coords @ lattice, original[2], labels,
        original[0], flags, epsilon, budget,
    ):
        return proposal, epsilon
    return original, 0.0


def _periodic_match(first, second, flags, tolerance, strain, budget):
    dimension = int(sum(flags))
    first_measure = _periodic_measure(first.lattice, flags) / first.num_atoms
    second_measure = _periodic_measure(
        second.lattice, np.asarray(second.pbc, dtype=bool)
    ) / second.num_atoms
    if abs(np.log(first_measure / second_measure)) > dimension * (strain + 1e-8):
        return False
    ca, cb = Counter(first.elements), Counter(second.elements)
    fa, fb = gcd(*ca.values()), gcd(*cb.values())
    if {k: v//fa for k,v in ca.items()} != {k: v//fb for k,v in cb.items()}:
        return False
    if _distance_bound_excludes(first, second, tolerance, strain):
        return False

    # A certified reduction is used only to find a positive match. The full
    # common-cell search still decides cases the shortcut cannot establish.
    if dimension == 3 and (fa > 1 or fb > 1) and budget.left >= 10_000:
        shortcut = _MappingBudget(min(30_000, budget.left // 10))
        initial = shortcut.left
        try:
            a, error_a = _certified_primitive(first, shortcut)
            b, error_b = _certified_primitive(second, shortcut)
            remaining_tol = tolerance - error_a - np.exp(strain + 1e-8)*error_b
            if (error_a or error_b) and remaining_tol > 0 and len(a[2]) == len(b[2]):
                a = _reduce_periodic(a, flags, shortcut)
                b = _reduce_periodic(b, flags, shortcut)
                if _match_cells(a, b, flags, 1, remaining_tol, strain, shortcut):
                    budget.spend(initial - shortcut.left)
                    return True
        except MappingSearchLimitError:
            pass
        budget.spend(initial - max(0, shortcut.left))

    first = _reduce_periodic((first.lattice.copy(),first.frac_coords.copy(),np.asarray(first.elements)),flags,budget)
    second_flags = np.asarray(second.pbc,dtype=bool)
    periodic_rows = iter(np.flatnonzero(second_flags))
    open_rows = iter(np.flatnonzero(~second_flags))
    order = [next(periodic_rows) if flag else next(open_rows) for flag in flags]
    second = _reduce_periodic((second.lattice[order].copy(),second.frac_coords[:,order].copy(),np.asarray(second.elements)),flags,budget)
    # The intersection of two sublattices has index dividing fa*fb. HNF forms
    # cover the possible common cells, including unequal non-nested supercells.
    common = lcm(fa,fb);overlap = gcd(fa,fb)
    multipliers = [m for m in range(1,overlap+1) if overlap % m == 0]
    for multiplier in multipliers:
        total_units = common*multiplier
        ia,ib = total_units//fa,total_units//fb
        if ia <= ib:
            target,source,index,target_index = first,second,ib,ia
        else:
            target,source,index,target_index = second,first,ia,ib
        for matrix in _hnf_matrices(target_index,int(sum(flags)),budget):
            expanded = (target if target_index == 1
                        else _expand_periodic(target,flags,matrix,budget))
            if _match_cells(expanded,source,flags,index,tolerance,strain,budget):return True
    return False


def same_structure(first, second, tolerance=.05, strain_tolerance=.03, max_search=2000000):
    """Species-preserving matching with bounded homogeneous periodic strain.

    Small residual lattice strain may be removed for comparing positions. Open
    directions keep Cartesian distances, so vacuum and slab thickness are not
    conflated with a periodic rescaling. Local distortions still obey tolerance.
    General basis and common-cell enumeration verify every original atom.
    MappingSearchLimitError means unresolved, not inequivalent. max_search limits
    enumeration work, and does not relax any physical matching threshold.
    """
    if not np.isfinite(tolerance) or tolerance <= 0 or not np.isfinite(strain_tolerance) or strain_tolerance < 0:
        raise ValueError("Matching tolerances must be finite, with positive position and nonnegative strain tolerance")
    if not isinstance(max_search,(int,np.integer)) or max_search < 1:
        raise ValueError("max_search must be a positive integer")
    budget = _MappingBudget(max_search)
    for struct in (first,second):
        validate_lattice(struct.lattice)
        if not np.all(np.isfinite(struct.frac_coords)) or not struct.num_atoms:
            raise ValueError("Matching requires finite, nonempty structures")
    if sum(first.pbc) != sum(second.pbc):
        return False
    if not any(first.pbc):
        if sorted(first.elements) != sorted(second.elements):
            return False
        x, y = first.cartesian_coords, second.cartesian_coords
        dx = np.linalg.norm(x[:, None]-x[None, :], axis=-1)
        dy = np.linalg.norm(y[:, None]-y[None, :], axis=-1)
        labels = sorted(set(first.elements))
        sigx = np.array([np.concatenate([np.sort(dx[i, np.array(first.elements)==el]) for el in labels])
                         for i in range(len(x))])
        sigy = np.array([np.concatenate([np.sort(dy[i, np.array(second.elements)==el]) for el in labels])
                         for i in range(len(y))])
        candidates = [list(np.where((np.max(abs(sigy-sigx[i]), axis=1) <= 2*tolerance)
                                    & (np.array(second.elements)==first.elements[i]))[0]) for i in range(len(x))]
        order = sorted(range(len(x)), key=lambda i:len(candidates[i]))
        mapping = {}
        def search(depth):
            budget.spend()
            if depth == len(x):
                xx = x-x.mean(axis=0)
                yy = y[[mapping[i] for i in range(len(x))]]
                yy = yy-yy.mean(axis=0)
                u, _, vt = np.linalg.svd(xx.T @ yy)
                signs = np.eye(3); signs[-1,-1] = np.linalg.det(u @ vt)
                return bool(np.max(np.linalg.norm(xx @ (u @ signs @ vt)-yy, axis=1)) <= tolerance)
            i = order[depth]
            for j in candidates[i]:
                if j in mapping.values():
                    continue
                if any(abs(dx[i,k]-dy[j,l]) > 2*tolerance for k,l in mapping.items()):
                    continue
                mapping[i] = j
                if search(depth+1):
                    return True
                del mapping[i]
            return False
        return search(0)
    return _periodic_match(first,second,np.asarray(first.pbc,dtype=bool),
                           tolerance,strain_tolerance,budget)

# Preserve the former private helper import used by existing callers.
_chemical_fingerprint = compute_chemical_fingerprint

__all__ = [
    "compute_rdf_fingerprint",
    "compute_chemical_fingerprint",
    "cosine_similarity",
    "gaussian_smooth_1d",
    "same_structure",
    "MappingSearchLimitError",
]
