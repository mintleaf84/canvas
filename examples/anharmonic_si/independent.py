"""Check separately extracted IFCs and the reference integration weights."""

import sys
from pathlib import Path

import numpy as np
from phono3py.phonon3.triplets import get_triplets_integration_weights
from phonopy.phonon.grid import get_qpoints_from_bz_grid_points

from canvas.anharmonic import ThreePhononScatteringEngine
from canvas.core.builder import StructureBuilder
from canvas.phonon.force_constants import StrictForceConstants
from si import SI, reference


def check(folder):
    """Use native CANVAS IFC2 and IFC3, with phono3py results from resolved."""
    data = np.load(folder / "fine/ifcs.npz")
    shared = np.load(folder / "resolved.npz")
    p = reference(3)
    p.fc2 = data["p2"]
    p.fc3 = data["p3"]
    p.mesh_numbers = [3] * 3
    p.init_phph_interaction()
    pp = p.phph_interaction
    pp.run_phonon_solver()
    gps = pp.bz_grid.grg2bzg
    addr = get_qpoints_from_bz_grid_points(gps, pp.bz_grid)
    ids = np.argsort(
        np.ravel_multi_index((np.rint(addr * 3).astype(int) % 3).T, (3, 3, 3))
    )
    phase = []
    for q, gp in enumerate(gps[ids]):
        pp.set_grid_point(int(gp))
        tr = pp.get_triplets_at_q()[0]
        freq = shared["rf"][q]
        valid = freq > 0.05
        weights, _ = get_triplets_integration_weights(
            pp, freq, 0.3, is_collision_matrix=True
        )
        modes = pp.phonons.frequencies[tr]
        mask = (
            valid[None, :, None, None]
            & (modes[:, 1, None, :, None] > 0.05)
            & (modes[:, 2, None, None, :] > 0.05)
        )
        g0, g1, g2 = (weights * mask).sum(axis=(1, 3, 4)) / 54
        phase.append([g0, g2 - g0])
    phase = np.array(phase)
    for name, ref in zip(
        ("w_minus_thz_inv", "w_plus_thz_inv"), phase.transpose(1, 0, 2)
    ):
        actual = shared[name]
        print(name, actual.mean(), ref.mean(), abs(actual - ref).max())
        np.testing.assert_allclose(actual, ref, atol=1e-8, rtol=1e-7)
    sc, idx, r = StructureBuilder.make_supercell(SI, [3] * 3)
    ids = np.argsort(data["ids"])
    fc = StrictForceConstants(
        SI,
        sc,
        np.eye(3, dtype=int) * 3,
        idx,
        r,
        data["c2"][:, ids].transpose(0, 2, 1, 3),
    )
    third = data["c3"][:, ids][:, :, ids].transpose(0, 3, 1, 4, 2, 5)
    result = ThreePhononScatteringEngine(
        fc,
        third,
        idx,
        r,
        sc,
        q_mesh=[3] * 3,
        temperatures=shared["temperatures"],
        smearing_width=0.3,
    ).run()
    print("independent", result["kappa_tensors"], shared["rk"])
    np.savez_compressed(folder / "independent.npz", phase=phase, **result)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
