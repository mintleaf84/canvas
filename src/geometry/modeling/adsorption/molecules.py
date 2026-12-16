"""Gas-phase starting geometries for common adsorbates, in angstrom."""

import numpy as np


def molecule(name):
    """Return a starting geometry for relaxation, with the anchor listed first."""
    lengths = {
        "H2": ("H", "H", 0.7414),
        "O2": ("O", "O", 1.208),
        "N2": ("N", "N", 1.098),
        "CO": ("O", "C", 1.128),
        "NO": ("N", "O", 1.151),
        "OH": ("O", "H", 0.970),
        "HCl": ("H", "Cl", 1.275),
        "HF": ("H", "F", 0.917),
    }
    if name in lengths:
        a, b, length = lengths[name]
        return [a, b], [[0, 0, length / 2], [0, 0, -length / 2]]
    if name == "CH4":
        offsets = (
            np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
            * 1.09
            / np.sqrt(3)
        )
        return list("CHHHH"), np.vstack(([0, 0, 0], offsets))
    return {
        "H2O": (list("OHH"), [[0, 0, 0], [0, 0.757, -0.586], [0, -0.757, -0.586]]),
        "CO2": (list("COO"), [[0, 0, 0], [0, 0, 1.162], [0, 0, -1.162]]),
        "NH3": (
            list("NHHH"),
            [
                [0, 0, 0],
                [0, 0.94, -0.38],
                [0.814, -0.47, -0.38],
                [-0.814, -0.47, -0.38],
            ],
        ),
    }[name]
