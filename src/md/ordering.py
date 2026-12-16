"""Local order parameters, crystallinity and nonaffine displacement in CANVAS.

q_lm is calculated from normalized Y_lm spherical harmonics; global
Steinhardt Q_l from averaged local q_lm; local per-particle q_l is reported.
"""
from __future__ import annotations
from functools import lru_cache
import math
import numpy as np
try:
    from scipy.special import sph_harm_y
except ImportError:  # SciPy <1.15 fallback; coordinate argument order differs
    from scipy.special import sph_harm as _legacy_sph_harm
    def sph_harm_y(l,m,theta,phi):
        return _legacy_sph_harm(m,l,phi,theta)
from ._geometry import validate_trajectory, selection, neighbor_vectors, min_image


@lru_cache(maxsize=None)
def _wigner3(l,m1,m2,m3):
    """Wigner 3j(l,l,l;m1,m2,m3) using finite Racah factorial formula."""
    if m1+m2+m3!=0 or any(abs(m)>l for m in (m1,m2,m3)):
        return 0.
    lf=math.factorial
    pref=(-1)**(-m3) * math.sqrt(lf(l)**3/lf(3*l+1))
    pref*=math.sqrt(np.prod([lf(l+m)*lf(l-m) for m in (m1,m2,m3)],dtype=float))
    lo=max(0,-m1,m2);hi=min(l,l-m1,l+m2)
    s=0.
    for z in range(lo,hi+1):
        den=lf(z)*lf(l-z)*lf(l-m1-z)*lf(l+m2-z)*lf(m1+z)*lf(-m2+z)
        s+=(-1)**z/den
    return pref*s


def _qlm_graph(coords,cell,l,cutoff,pbc):
    graph=neighbor_vectors(coords,cell,cutoff,pbc)
    return _qlm_neighbors(graph,l)


def _qlm_neighbors(graph,l):
    n_atoms = len(graph)
    q = np.zeros((n_atoms, 2 * l + 1), complex)
    centers = np.repeat(np.arange(n_atoms), [len(row) for row in graph])
    if not len(centers):
        return q, np.zeros(n_atoms, dtype=int)
    vectors = np.asarray([vector for row in graph for _, vector in row])
    radii = np.linalg.norm(vectors, axis=1)
    keep = radii > 1e-12
    centers, vectors, radii = centers[keep], vectors[keep], radii[keep]
    theta = np.arccos(np.clip(vectors[:, 2] / radii, -1., 1.))
    phi = np.arctan2(vectors[:, 1], vectors[:, 0])
    harmonics = sph_harm_y(
        l, np.arange(-l, l + 1)[None, :], theta[:, None], phi[:, None],
    )
    np.add.at(q, centers, harmonics)
    counts = np.bincount(centers, minlength=n_atoms)
    q /= np.maximum(counts, 1)[:, None]
    return q, counts


def compute_steinhardt(positions,cell,cutoff,l_values=(4,6),pbc=(True,True,True),w_values=(4,6)):
    """Return per-atom q_l and w_l plus system-average Q_l for a single frame.

    w_l is the normalized complex triple-invariant's real component; isolated
    atoms yield NaN. Counts and q_lm are also exposed for bond classification.
    """
    x=np.asarray(positions,float);h=np.asarray(cell,float)
    if x.ndim!=2 or x.shape[1]!=3 or h.shape!=(3,3):raise ValueError('positions (N,3), cell (3,3) required')
    ls=sorted(set(tuple(l_values)+tuple(w_values)));result={'coordination':None,'local_q':{},'global_Q':{},'local_w':{},'qlm':{}}
    for l in ls:
        if l<1 or l>16:raise ValueError('Supported 1<=l<=16')
        qm,count=_qlm_graph(x,h,l,cutoff,pbc);result['coordination']=count
        s=np.sum(abs(qm)**2,axis=1)
        local=np.sqrt(4*np.pi/(2*l+1)*s);local[count==0]=np.nan
        valid=count>0
        avg=np.mean(qm[valid],axis=0) if valid.any() else np.zeros(2*l+1,complex)
        result['local_q'][l]=local
        result['global_Q'][l]=float(np.sqrt(4*np.pi/(2*l+1)*np.sum(abs(avg)**2))) if valid.any() else np.nan
        result['qlm'][l]=qm
        if l not in w_values:continue
        # independent of orientation, cubic scalar over products of qlm
        triple=np.zeros(len(x),complex)
        for m1 in range(-l,l+1):
            for m2 in range(-l,l+1):
                m3=-m1-m2
                if abs(m3)>l:continue
                w3=_wigner3(l,m1,m2,m3)
                if w3:triple+=w3*qm[:,m1+l]*qm[:,m2+l]*qm[:,m3+l]
        norm=s**1.5
        w=np.full(len(x),np.nan)
        w[valid]=(triple[valid]/np.maximum(norm[valid],1e-300)).real
        result['local_w'][l]=w
    return result


def compute_crystallinity(coords,cells,cutoff,correlation_threshold=0.7,min_solid_bonds=7,pbc=(True,True,True)):
    """Lechner/ten Wolde-style q6 bond similarity crystallinity classifier.

    For each bond, normalized q6(i) dot conj(q6(j)) > threshold. Atom is
    solid-like when at least min_solid_bonds pass. Parameters must be tuned
    to target crystal and local coordination; no universal FCC/BCC classifier.
    """
    x,h=validate_trajectory(coords,cells)
    if not -1<=correlation_threshold<=1 or min_solid_bonds<1:raise ValueError('Invalid threshold')
    flags=np.zeros(x.shape[:2],bool);connected=np.zeros(x.shape[:2],int)
    for t in range(len(x)):
        adj=neighbor_vectors(x[t],h[t],cutoff,pbc)
        q,_=_qlm_neighbors(adj,6)
        norm=np.linalg.norm(q,axis=1);q=q/np.maximum(norm[:,None],1e-300)
        centers = np.repeat(np.arange(len(q)), [len(row) for row in adj])
        partners = np.asarray([j for row in adj for j, _ in row], dtype=int)
        overlap = np.einsum("ij,ij->i", q[centers].conj(), q[partners]).real
        bonded = ((overlap > correlation_threshold)
                  & (norm[centers] > 0) & (norm[partners] > 0))
        connected[t] = np.bincount(centers[bonded], minlength=len(q))
        flags[t]=connected[t]>=min_solid_bonds
    return {'solid_like':flags,'solid_bonds':connected,'crystalline_fraction':flags.mean(axis=1)}


def _fit_affine(reference, current):
    """Fit row bonds to current = reference @ F.T and sum squared errors in Å²."""
    dim = reference.shape[1]
    rank = np.linalg.matrix_rank(reference) if len(reference) else 0
    if rank < dim:
        return rank, np.full((dim, dim), np.nan), np.nan
    transform = np.linalg.lstsq(reference, current, rcond=None)[0]
    residual = np.sum((current - reference @ transform) ** 2)
    return rank, transform.T, residual


def compute_nonaffine_d2min(reference_positions,deformed_positions,reference_cell,deformed_cell=None,
                            cutoff=4.,axes=(0,1,2),pbc=(True,True,True)):
    """Falk–Langer D2min, best local affine map r_new = F r_old.

    Keep each reference neighbor image. In the target cell its vector is
    the mapped reference bond plus the difference of the two particles'
    minimum-image endpoint displacements. Returns D2min Å², F and validity.
    2D axes must be orthonormal Cartesian projections (e.g. (0,1)).
    """
    a=np.asarray(reference_positions,float);b=np.asarray(deformed_positions,float)
    h0=np.asarray(reference_cell,float);h1=h0 if deformed_cell is None else np.asarray(deformed_cell,float)
    ax=tuple(axes);dim=len(ax)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=3 or dim not in (2,3) or len(set(ax))!=dim or any(z not in (0,1,2) for z in ax):
        raise ValueError('Valid matching positions and distinct 2D/3D Cartesian axes required')
    adj=neighbor_vectors(a,h0,cutoff,pbc)
    cell_map = np.linalg.solve(h0,h1)
    displacement = min_image(b-a@cell_map,h1,pbc)
    resid=np.full(len(a),np.nan);F=np.full((len(a),dim,dim),np.nan);rank=np.zeros(len(a),int)
    for i,nbs in enumerate(adj):
        js=np.array([int(j) for j,_ in nbs],int)
        if len(js)<dim:continue
        reference = np.array([vector for _,vector in nbs])
        u = reference[:,ax]
        v = (reference@cell_map + displacement[js] - displacement[i])[:,ax]
        rank[i], F[i], resid[i] = _fit_affine(u, v)
    return {'d2min_a2':resid,'deformation_gradient':F,'rank':rank,'valid':np.isfinite(resid)}


def compute_warren_cowley(coords,cells,center_indices,neighbor_indices,cutoff,pbc=(True,True,True),
                          return_counts=False):
    """alpha_AB(t) = 1 - p(B|A)/c_B for specified atom subsets.

    B concentration is N_B/N_all; dynamic alpha is averaged over selected A
    sites with nonzero total coordination in each sampled frame.
    """
    x,h=validate_trajectory(coords,cells);ia=selection(center_indices,x.shape[1]);ib=selection(neighbor_indices,x.shape[1])
    cb=len(ib)/x.shape[1];out=np.full(len(x),np.nan)
    counts = np.zeros((len(x),2),int)
    for t in range(len(x)):
        graph=neighbor_vectors(x[t],h[t],cutoff,pbc);num=0;den=0
        b=set(ib.tolist())
        for i in ia:
            nbs=[j for j,_ in graph[i]]
            num+=sum(j in b for j in nbs);den+=len(nbs)
        counts[t] = den,num
        if den:out[t]=1.-(num/den)/cb
    if return_counts:
        return dict(alpha=out,contacts_all=counts[:,0],contacts_ab=counts[:,1])
    return out
