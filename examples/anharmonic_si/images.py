"""Isolate three-anchor versus joint-image Fourier interpolation on 16 Si atoms."""

import sys
from pathlib import Path

import numpy as np

from canvas.anharmonic import ThreePhononScatteringEngine
from canvas.core.builder import StructureBuilder
from canvas.phonon.force_constants import StrictForceConstants
from si import SI


class AnchorAverage(ThreePhononScatteringEngine):
    """Reference-only independent shortest pairs with three choices of origin."""

    def _precompute_ws_phase_table(self, q_cart_grid):
        self.pairs = super()._precompute_ws_phase_table(q_cart_grid)
        return self.pairs

    def _leg(self, b, c):
        j, k, i = self.active_j, self.active_k_sc, self.active_i_sc
        phase = self.pairs[b[:, None], j, k] * self.pairs[c[:, None], j, i]
        result = np.zeros((len(b), 8, 27), complex)
        for site, idx, blocks in self._site_groups:
            result[:, site] = phase[:, idx] @ blocks
        return result.reshape(len(b), 2, 2, 2, 3, 3, 3).transpose(0, 1, 4, 2, 5, 3, 6)

    def _fourier_batch(self, b, c):
        shape = self.mesh
        a = (
            -np.array(np.unravel_index(b, shape)) - np.array(np.unravel_index(c, shape))
        ) % np.array(shape)[:, None]
        a = np.ravel_multi_index(a, shape)
        return (
            self._leg(b, c)
            + self._leg(a, c).transpose(0, 3, 4, 1, 2, 5, 6)
            + self._leg(b, a).transpose(0, 5, 6, 3, 4, 1, 2)
        ) / 3


def check(folder):
    """Hold all terms other than the interpolation prescription fixed."""
    data = np.load(folder / "small/ifcs.npz")
    ref = np.load(folder / "n2.npz")
    sc, idx, r = StructureBuilder.make_supercell(SI, [2] * 3)
    ids = np.argsort(data["ids"])
    fc = StrictForceConstants(
        SI,
        sc,
        np.eye(3, dtype=int) * 2,
        idx,
        r,
        data["p2"][:, ids].transpose(0, 2, 1, 3),
    )
    third = data["p3"][:, ids][:, :, ids].transpose(0, 3, 1, 4, 2, 5)
    result = AnchorAverage(
        fc,
        third,
        idx,
        r,
        sc,
        q_mesh=[3] * 3,
        temperatures=ref["temperatures"],
        smearing_width=0.3,
    ).run()
    for name, key in [("linewidths_thz", "rg"), ("kappa_tensors", "rk")]:
        print(
            name,
            "joint, three anchors, phono3py",
            ref[name][1].max(),
            result[name][1].max(),
            ref[key][1].max(),
        )
        np.testing.assert_allclose(result[name], ref[key], rtol=1e-5, atol=1e-9)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
