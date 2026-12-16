"""Participation of atomic sites in normalized phonon eigenstates."""

import numpy as np


def participation(eigenvectors, frequencies=None, *, masses=None, tolerance_thz=1e-5):
    """Return atom weights, PR and IPR for modes stored in columns.

    Supplying masses changes the convention to displacement participation.
    Average the diagonal of unresolved subspace projectors before normalizing.
    """
    e = np.asarray(eigenvectors)
    if e.ndim != 3 or e.shape[1] % 3 or not e.shape[1] or not np.isfinite(e).all():
        raise ValueError("Expected finite (q, 3N, modes) eigenvectors.")
    nq, dim, nb = e.shape
    weights = (abs(e.reshape(nq, dim // 3, 3, nb)) ** 2).sum(2).transpose(0, 2, 1)
    norms = weights.sum(axis=-1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError("Zero-norm eigenvector.")
    weights = weights / norms
    if frequencies is not None:
        freq = np.asarray(frequencies)
        if (
            freq.shape != (nq, nb)
            or not np.isfinite(freq).all()
            or not np.isfinite(tolerance_thz)
            or tolerance_thz < 0
        ):
            raise ValueError("Invalid frequency shape or degeneracy tolerance.")
        for q, row in enumerate(freq):
            order = np.argsort(row)
            for group in np.split(
                order, np.flatnonzero(np.diff(row[order]) > tolerance_thz) + 1
            ):
                if len(group) > 1:
                    weights[q, group] = weights[q, group].mean(axis=0)
    if masses is not None:
        masses = np.asarray(masses, float)
        if (
            masses.shape != (dim // 3,)
            or not np.isfinite(masses).all()
            or np.any(masses <= 0)
        ):
            raise ValueError("Supply a positive mass for every primitive atom.")
        weights /= masses
        weights /= weights.sum(axis=-1, keepdims=True)
    ipr = np.sum(weights**2, axis=-1)
    return dict(weights=weights, ipr=ipr, pr=1 / (weights.shape[-1] * ipr))


def export_localization(result, prefix, plot):
    """Export path-resolved frequencies and participation without re-solving."""
    values = result.participation()
    nq, nb = result.bands.shape
    rows = np.column_stack(
        [
            np.repeat(np.arange(1, nq + 1), nb),
            np.tile(np.arange(1, nb + 1), nq),
            np.repeat(result.q_path_dist, nb),
            result.bands.ravel(),
            values["pr"].ravel(),
            values["ipr"].ravel(),
        ]
    )
    np.savetxt(
        f"{prefix}localization.dat", rows, header="q branch distance_inv_A THz PR IPR"
    )
    spectrum = localization_spectrum(result.bands, values)
    np.savetxt(
        f"{prefix}localization_spectrum.dat",
        spectrum,
        header="lower_THz upper_THz path_mode_count mean_PR mean_IPR",
    )
    if plot:
        import matplotlib.pyplot as plt
        from canvas.io.plot_runtime import add_colorbar, save_plot

        fig, ax = plt.subplots(layout="constrained")
        points = ax.scatter(rows[:, 2], rows[:, 3], c=rows[:, 4], s=8, vmin=0, vmax=1)
        add_colorbar(fig, points, ax=ax, label="Participation ratio")
        ax.set_xticks(result.q_ticks, result.q_labels)
        ax.set_ylabel("Frequency (THz)")
        save_plot(fig, f"{prefix}localization.pdf")
        plt.close(fig)


def localization_spectrum(frequencies, values, bins=100):
    """Bin path modes with equal weight, preserving signed frequencies."""
    frequency = np.asarray(frequencies, dtype=float)
    if type(bins) is not int or bins < 1 or frequency.ndim != 2:
        raise ValueError("Expected positive bin count and a 2D band array.")
    keep = ~np.isnan(frequency).all(axis=1)
    valid = frequency[keep].ravel()
    if not valid.size or not np.isfinite(valid).all():
        raise ValueError("No valid path or non-finite mode frequency.")
    counts, edges = np.histogram(valid, bins=bins)
    columns = [edges[:-1], edges[1:], counts]
    for name in ("pr", "ipr"):
        ratios = np.asarray(values[name])
        if ratios.shape != frequency.shape or not np.isfinite(ratios[keep]).all():
            raise ValueError("Expected finite PR/IPR at each real path point.")
        sums = np.histogram(valid, bins=edges, weights=ratios[keep].ravel())[0]
        columns.append(
            np.divide(sums, counts, out=np.full(bins, np.nan), where=counts > 0)
        )
    return np.column_stack(columns)
