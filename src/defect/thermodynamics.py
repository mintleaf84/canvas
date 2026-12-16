"""Dilute noninteracting defect statistics at fixed chemical potentials."""

from math import exp, isfinite

from canvas.constants import BOLTZMANN_CONSTANT_EV_K


def formation_free_energy(
    energy_ev, vibrational_ev=0.0, entropy_ev_k=0.0, temperature_k=0.0
):
    """Apply a vibrational free-energy difference and additional entropy once."""
    if temperature_k < 0:
        raise ValueError("Temperature must be nonnegative")
    return energy_ev + vibrational_ev - temperature_k * entropy_ev_k


def dilute_fraction(free_energy_ev, temperature_k):
    """Return a dilute estimate per available configuration."""
    if not isfinite(temperature_k) or temperature_k <= 0:
        raise ValueError("Temperature must be positive and finite")
    if not isfinite(free_energy_ev) or free_energy_ev <= 0:
        raise ValueError("Dilute estimate requires positive formation free energy")
    return exp(-free_energy_ev / (BOLTZMANN_CONSTANT_EV_K * temperature_k))
