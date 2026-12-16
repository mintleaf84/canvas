"""Neutral formation energies with explicit atom reservoirs."""

from collections import Counter
from math import fsum


def composition_change(host, defect):
    """Return signed numbers added to the host, with zero entries omitted."""
    change = Counter(defect.elements)
    change.subtract(host.elements)
    return {k: n for k, n in change.items() if n}


def formation_energy(perfect_ev, defect_ev, delta_atoms, chemical_potentials):
    """Return eV per defect complex. Removed atoms have negative counts."""
    missing = set(delta_atoms) - chemical_potentials.keys()
    if missing:
        raise ValueError(f"Missing chemical_potentials for {sorted(missing)}")
    exchange = fsum(n * chemical_potentials[k] for k, n in delta_atoms.items())
    return defect_ev - perfect_ev - exchange
