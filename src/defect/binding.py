"""Composition-conserving binding of isolated point defects."""

from math import fsum

from canvas.defect.generator import edit


def isolated_structures(host, candidate):
    """Generate independent defects on copies of the same perfect cell."""
    for site in candidate.sites:
        yield edit(host, remove=(site,))[0]
    if candidate.insertion:
        atom = candidate.structure.elements[-1]
        yield edit(host, add=(atom, candidate.insertion))[0]


def binding_energy(perfect_ev, cluster_ev, isolated_ev):
    """Positive values favor the cluster. All energies are cell totals in eV."""
    if len(isolated_ev) < 2:
        raise ValueError("Binding requires at least two isolated defects")
    return fsum(isolated_ev) - cluster_ev - (len(isolated_ev) - 1) * perfect_ev
