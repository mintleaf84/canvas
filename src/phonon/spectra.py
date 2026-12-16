"""Mass-weighted normal velocities, kinetic spectra and isolated peak fits."""

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks

from canvas.constants import AMU_TO_EV_FS2_PER_ANG2


def project_velocities(solver, velocities, q_cart, eigenvectors):
    """Project Å/fs velocities onto cell-periodic harmonic eigenvectors."""
    fc = solver.fc
    phase = np.exp(-1j * (fc.r_lattice_shifts @ q_cart))
    columns = []
    for site, mass in enumerate(solver._masses()):
        mask = fc.prim_indices == site
        weights = phase[mask] * np.sqrt(mass / mask.sum())
        columns.append(np.einsum("tij,i->tj", velocities[:, mask], weights))
    return np.hstack(columns) @ eigenvectors.conj()


def kinetic_spectrum(projected, timestep_fs):
    """Fold both frequency signs, preserving DC and Nyquist exactly once."""
    frames = len(projected)
    freq = np.fft.rfftfreq(frames, timestep_fs / 1000)
    power = abs(np.fft.fft(projected, axis=0) / frames) ** 2
    folded = power[: len(freq)].copy()
    folded[1 : (frames + 1) // 2] += power[: len(freq) - 1 : -1]
    return freq, folded * (0.5 * AMU_TO_EV_FS2_PER_ANG2 / freq[1])


def fit_peak(frequency, power, reference, half_window):
    """Return peak THz, FWHM THz, energy lifetime ps, R² and fit status.

    The spectrum must have a uniform native FFT grid starting at zero.
    Reject competing peaks and unresolved or truncated linewidths.
    """
    missing = np.nan
    unavailable = (missing,) * 4
    df = frequency[1]
    if reference <= 0 or reference >= frequency[-1]:
        return unavailable + ("outside_band",)
    selected = (abs(frequency - reference) <= half_window) & (frequency > 0)
    x, y = frequency[selected], power[selected]
    if len(x) < 7:
        return unavailable + ("short_window",)
    if y.max() <= 0:
        return unavailable + ("no_signal",)
    y = y / y.max()
    peak = y.argmax()
    if peak < 2 or peak >= len(y) - 2:
        return unavailable + ("edge",)
    if len(find_peaks(y, prominence=0.3)[0]) != 1:
        return unavailable + ("ambiguous",)

    def residual(p):
        center, width, height, background = p
        return background + height / (1 + (2 * (x - center) / width) ** 2) - y

    fit = least_squares(
        residual,
        (x[peak], 2 * df, 1, 0),
        gtol=1e-13,
        bounds=([x[0], df / 100, 0, 0], [x[-1], 2 * half_window, 2, 1]),
    )
    center, width = fit.x[:2]
    quality = 1 - 2 * fit.cost / np.sum((y - y.mean()) ** 2)
    if not fit.success or quality < 0.8 or abs(center - x[peak]) > df:
        return missing, missing, missing, quality, "poor_fit"
    if width < 2 * df:
        return x[peak], missing, missing, quality, "unresolved"
    if min(center - x[0], x[-1] - center) < width:
        return center, missing, missing, quality, "truncated"
    return center, width, 1 / (2 * np.pi * width), quality, "resolved"
