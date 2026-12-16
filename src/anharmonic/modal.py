"""Modal transport, first-zone momentum and eigenvector projections."""

import numpy as np

from canvas.anharmonic._geometry import nearest_images
from canvas.anharmonic.integration import _multiplets


def zone_images(cart, cell, mesh):
    """Return all first-zone representatives as doubled integer addresses."""
    basis = cell.reciprocal_lattice
    inverse = np.linalg.inv(basis)
    images = []
    for q in cart:
        vectors, _ = nearest_images(q, basis, pbc=cell.pbc)
        images.append(np.rint((vectors @ inverse) * (2 * np.asarray(mesh))).astype(int))
    return images


def normal_mask(images, iq, left, right):
    """Choose zero transfer whenever equivalent zone-face images permit it."""
    a = images[iq]
    return np.array(
        [
            np.any(
                np.all(a[:, None, None] + images[j][:, None] + images[k] == 0, axis=-1)
            )
            for j, k in zip(left, right)
        ]
    )


def atom_weights(eigenvectors, frequencies):
    """Average the mass-weighted projector over unresolved multiplets."""
    weights = np.sum(abs(eigenvectors) ** 2, axis=2).transpose(0, 2, 1)
    for q, row in enumerate(frequencies):
        for group in _multiplets(row):
            weights[q, group] = weights[q, group].mean(axis=0)
    return weights


def cumulative(values, tensors):
    """Sum all modes up to each distinct abscissa, including tied modes."""
    x, index = np.unique(values, return_inverse=True)
    rows = np.zeros((len(x), 3, 3))
    np.add.at(rows, index.ravel(), tensors.reshape(-1, 3, 3))
    return x, np.cumsum(rows, axis=0)


def project(tensors, weights, elements):
    """Resolve the conductivity by frequency rank, atom and chemical species."""
    branch = tensors.sum(axis=0)
    atom = np.zeros((len(elements), 3, 3))
    for i, w in enumerate(weights.transpose(2, 0, 1)):
        active = w > 0
        atom[i] = (tensors[active] * w[active, None, None]).sum(axis=0)
    symbols, ids = np.unique(elements, return_inverse=True)
    species = np.zeros((len(symbols), 3, 3))
    np.add.at(species, ids, atom)
    return branch, atom, symbols, species


def transport_diagnostics(frequencies, linewidths, modal, tensors):
    """Check tensor closure without replacing nonfinite ballistic results."""
    low = (frequencies > 0) & (frequencies <= 1e-4)
    info = dict(
        minimum_frequency_thz=float(np.min(frequencies)),
        near_zero_positive_modes=int(low.sum()),
        negative_linewidths=int(np.count_nonzero(linewidths < 0)),
        finite_transport=bool(np.isfinite(tensors).all() and np.isfinite(modal).all()),
    )
    if info["finite_transport"]:
        reconstructed = modal.sum(axis=(1, 2))
        delta = np.max(abs(tensors - reconstructed))
        asymmetry = np.max(abs(tensors - tensors.swapaxes(-1, -2)))
        bound = 1e-10 + 1e-8 * np.max(abs(tensors))
        minimum = np.linalg.eigvalsh((tensors + tensors.swapaxes(-1, -2)) / 2).min()
        info.update(
            modal_residual_w_m_k=float(delta),
            asymmetry_w_m_k=float(asymmetry),
            minimum_principal_w_m_k=float(minimum),
            tensor_consistent=bool(max(delta, asymmetry, -minimum) <= bound),
        )
    else:
        info["tensor_consistent"] = False
    return info


def directional(tensors, vectors, axis):
    """Return signed conductivity contributions grouped by absolute projected MFP."""
    if not np.isfinite(tensors).all() or not np.isfinite(vectors).all():
        raise ValueError("Directional accumulation requires finite transport. "
                         "Check ballistic modes and scattering channels.")
    modes = np.einsum("i,...ij,j->...", axis, tensors, axis)
    paths = abs(vectors @ axis)
    edges, ids = np.unique(paths, return_inverse=True)
    total = np.cumsum(np.bincount(ids.ravel(), weights=modes.ravel()))
    fraction = total / total[-1] if total[-1] > 0 else np.full_like(total, np.nan)
    return dict(modal=modes, paths=paths, edges=edges, cumulative=total,
                fraction=fraction)
