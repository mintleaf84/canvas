"""Time-correlation and molecular topology analysis for CANVAS MD.

Coordinates (frames, atoms, 3) in Å; row-vector cells; time spacing fs.
All correlations use every available time origin; reported point estimates
are not uncertainty estimates. Heat transport is in canvas.md.thermal.
"""
from __future__ import annotations
import numpy as np
from scipy.fft import next_fast_len, rfft, irfft
from ._geometry import validate_trajectory, selection, pair_distances, min_image


def _acorr_complex(a):
    """Unbiased autocorrelation of complex series along axis 0, sum trailing axes."""
    v = np.asarray(a, dtype=complex)
    n = len(v)
    f = np.fft.fft(v, n=next_fast_len(2*n-1), axis=0)
    ac = np.fft.ifft(f.conj()*f, axis=0)[:n]
    return ac / np.arange(n, 0, -1).reshape((-1,) + (1,)*(v.ndim-1))


def compute_distinct_van_hove(coords, cells, group_a, group_b, lag_frame, r_max=8., n_bins=160,
                              pbc=(True,True,True)):
    """Distinct van Hove G_d(r,t), per A atom per shell, units Å^-3.

    Normalized so G_d(r,t)->rho_B for homogeneous liquid, excluding identical
    atom self-pairs for overlapping A and B selections. Reference-cell volume
    and selection choices must be specified for comparison with literature.
    """
    x,h=validate_trajectory(coords,cells)
    ia=selection(group_a,x.shape[1]); ib=selection(group_b,x.shape[1])
    if int(lag_frame)!=lag_frame or not 0 <= lag_frame < len(x) or r_max<=0 or n_bins<1:
        raise ValueError('Invalid van Hove lag or radial grid')
    edges=np.linspace(0.,r_max,int(n_bins)+1); hist=np.zeros(n_bins)
    for t in range(len(x)-lag_frame):
        # compare B(t+lag) against A(t), applying minimum image at origin cell
        _,dist=pair_distances_cross(x[t,ia],x[t+lag_frame,ib],h[t],ia,ib,pbc)
        hist+=np.histogram(dist[dist<r_max],edges)[0]
    shell=4*np.pi/3*(edges[1:]**3-edges[:-1]**3)
    return (edges[1:]+edges[:-1])/2,hist/(len(ia)*(len(x)-lag_frame)*shell)


def pair_distances_cross(a,b,cell,ids_a,ids_b,pbc):
    d=min_image(b[None,:,:]-a[:,None,:],cell,pbc)
    r=np.linalg.norm(d,axis=-1)
    r[np.asarray(ids_a)[:,None]==np.asarray(ids_b)[None,:]]=np.inf
    return d,r


def compute_intermediate_scattering(coords, selection_indices, q_vectors, max_lag=None, coherent=False,
                                    pbc=(True,True,True)):
    """Self or coherent intermediate scattering F(q,t) (complex-valued).

    Self mode uses unwrapped trajectories and averages exp(i*q·[r(t+tau)-r(t)]).
    Coherent mode uses rho(q,t)=sum_j exp(i*q·r_j(t)), correlation / N.
    q is a Cartesian reciprocal vector in Å^-1. For coherent periodic simulations,
    choose q compatible with reciprocal lattice vectors to avoid artifacts.
    """
    x=np.asarray(coords,float)
    if x.ndim!=3 or x.shape[-1]!=3 or not np.all(np.isfinite(x)) or len(x)<2:
        raise ValueError('Need finite two-or-more-frame trajectory')
    ids=selection(selection_indices,x.shape[1]); q=np.atleast_2d(np.asarray(q_vectors,float))
    if q.ndim!=2 or q.shape[1]!=3 or len(q)==0 or not np.all(np.isfinite(q)):
        raise ValueError('q_vectors must have shape (Nq,3)')
    n=len(x); max_lag=n-1 if max_lag is None else int(max_lag)
    if not 0 <= max_lag < n: raise ValueError('Invalid max_lag')
    phase=np.exp(1j*np.einsum('tad,qd->tqa',x[:,ids,:],q,optimize=True))
    if coherent:
        rho=phase.sum(axis=2)
        ac=_acorr_complex(rho)[:max_lag+1]/len(ids)
    else:
        ac=_acorr_complex(phase)[:max_lag+1].mean(axis=2)
    return np.arange(max_lag+1),ac


def compute_dynamic_structure_factor(coords, ids, q_vectors, timestep_fs, max_lag=None,
                                     coherent=False, window='hann', spectrum_grid='native'):
    """Finite-time dynamic structure factor by Fourier transform of F(q,t).

    Cyclic THz frequencies; S units are ps. Windowed estimate (not absolute
    spectrometer intensity). Full Hermitian correlation reconstructed from
    nonnegative lags so real S(q,f) can be compared to independently computed PSD.
    """
    if timestep_fs<=0: raise ValueError('timestep_fs must be positive')
    lags,F=compute_intermediate_scattering(coords,ids,q_vectors,max_lag,coherent)
    return _scattering_transform(F, timestep_fs, window, spectrum_grid)


def _scattering_transform(F, timestep_fs, window, spectrum_grid):
    """Transform a precomputed positive-lag correlation without repeating its FFT."""
    n=len(F)
    if n<2: raise ValueError('Need at least two correlation lags')
    taper=np.hanning(2*n-1)[n-1:] if window=='hann' else np.ones(n)
    if window not in ('hann','none'): raise ValueError('window must be hann or none')
    if spectrum_grid == "vaspkit":
        nfft = 1 << (2*(n-1)-1).bit_length()
        frequency = np.fft.rfftfreq(nfft,d=timestep_fs/1000)
        # Place positive and negative lags in their own circular FFT slots.
        padded = np.zeros((nfft,F.shape[1]),complex)
        padded[:n] = F*taper[:,None]
        for lag in range(1,n):
            padded[-lag] += (F[lag]*taper[lag]).conj()
        return frequency,np.fft.fft(padded,axis=0).real[:len(frequency)]*timestep_fs
    if spectrum_grid != "native":
        raise ValueError("spectrum_grid must be native or vaspkit.")
    sym=np.concatenate((F*taper[:,None],(F[1:][::-1]*taper[1:][::-1,None]).conj()),axis=0)
    ps=np.fft.fftshift(np.fft.fft(sym,axis=0).real,axes=0)*timestep_fs/1000.
    f=np.fft.fftshift(np.fft.fftfreq(2*n-1,d=timestep_fs/1000.))
    return f,ps


def compute_four_point_susceptibility(coords, ids, dt_fs, overlap_cutoff, max_lag=None):
    """Q(t)=fraction with displacement below threshold; chi4=N Var_t0[Q]."""
    x=np.asarray(coords,float); selection(ids,x.shape[1])
    if dt_fs<=0 or overlap_cutoff<=0: raise ValueError('Positive spacing and cutoff required')
    y=x[:,ids,:]; n=len(x); m=n//2 if max_lag is None else int(max_lag)
    if not 0<=m<n: raise ValueError('Invalid lag')
    q=np.zeros(m+1); chi=np.zeros(m+1)
    for lag in range(m+1):
        delta=y[lag:]-y[:n-lag] if lag else np.zeros_like(y)
        qt=(np.sum(delta*delta,axis=-1)<overlap_cutoff**2).mean(axis=1)
        q[lag]=qt.mean(); chi[lag]=len(ids)*qt.var()
    return np.arange(m+1)*dt_fs/1000.,q,chi


def compute_residence_correlation(present, max_lag=None, continuous=False):
    """Contact survival probability conditional on contact at time origin."""
    h=np.asarray(present,bool)
    if h.ndim!=2 or not h.shape[0] or h.shape[1]<2: raise ValueError('Contacts must be (pairs,frames)')
    n=h.shape[1]; m=n-1 if max_lag is None else int(max_lag)
    if not 0<=m<n: raise ValueError('Invalid lag')
    corr=np.zeros(m+1); counts=np.zeros(m+1,int)
    alive=h.copy()
    for lag in range(m+1):
        valid=h[:,:n-lag]; counts[lag]=valid.sum()
        if continuous:
            alive=alive[:,:n-lag] & h[:,lag:]
            end=alive
        else:
            end=h[:,lag:]
        if counts[lag]:
            corr[lag]=(valid & end).sum()/counts[lag]
    return corr,counts


def compute_dynamic_coordination(coords,cells,group_a,group_b,cutoff,pbc=(True,True,True)):
    x,h=validate_trajectory(coords,cells)
    ia=selection(group_a,x.shape[1]);ib=selection(group_b,x.shape[1])
    if cutoff<=0: raise ValueError('Positive cutoff required')
    out=np.zeros((len(x),len(ia)),int)
    for t in range(len(x)):
        _,r=pair_distances(x[t],h[t],ia,ib,pbc)
        out[t]=(r<cutoff).sum(axis=1)
    return out


def compute_hydrogen_bond_dynamics(coords,cells,donors,hydrogens,acceptors,
                                   distance_cutoff=3.5, angle_min_deg=150.,
                                   max_lag=None,pbc=(True,True,True),continuous=False):
    """Donor/H atom IDs are paired one-to-one; D-H···A angle at H.

    Reports fixed-triplet contact population and conditional residence correlation.
    Hydrogen bond assignment is geometric and cannot infer covalent connectivity.
    """
    x,h=validate_trajectory(coords,cells)
    d,hy = np.asarray(donors),np.asarray(hydrogens)
    for ids in (d,hy):
        if ids.ndim!=1 or not len(ids) or ids.dtype.kind not in "iu" or np.any(ids<0) or np.any(ids>=x.shape[1]):
            raise ValueError("Donor and H lists need valid ordered atom IDs.")
    a=selection(acceptors,x.shape[1])
    if len(d)!=len(hy) or not 0<=angle_min_deg<=180 or distance_cutoff<=0:
        raise ValueError('Donors and H must be paired, with valid geometric criteria')
    pres=np.zeros((len(d),len(a),len(x)),bool)
    for t in range(len(x)):
        da=min_image(x[t,a][None,:,:]-x[t,d][:,None,:],h[t],pbc)
        hd=min_image(x[t,d]-x[t,hy],h[t],pbc)
        ha=min_image(x[t,a][None,:,:]-x[t,hy][:,None,:],h[t],pbc)
        denom=np.linalg.norm(hd,axis=1)[:,None]*np.linalg.norm(ha,axis=-1)
        cosine=np.sum(hd[:,None,:]*ha,axis=-1)/np.maximum(denom,1e-30)
        theta=np.degrees(np.arccos(np.clip(cosine,-1.,1.)))
        pres[:,:,t]=(np.linalg.norm(da,axis=-1)<distance_cutoff)&(theta>=angle_min_deg)&(denom>0)&(d[:,None]!=a)&(hy[:,None]!=a)&(d[:,None]!=hy[:,None])
    corr,orig=compute_residence_correlation(pres.reshape(-1,len(x)),max_lag,continuous)
    return {'contacts':pres,'population':pres.sum(axis=(0,1)), 'correlation':corr,'origins':orig}
