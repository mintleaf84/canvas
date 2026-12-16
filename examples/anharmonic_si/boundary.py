"""Resolve the q versus q+G convention at degenerate zone faces."""

import sys
from pathlib import Path

import numpy as np
from phonopy.phonon.grid import get_qpoints_from_bz_grid_points
from phonopy.phonon.group_velocity import GroupVelocity

from si import reference


def check(folder):
    """Compare the reference group-velocity solver at identical reduced q."""
    data = np.load(folder / "fine/ifcs.npz")
    p = reference(3)
    p.fc2, p.fc3 = data["p2"], data["p3"]
    p.mesh_numbers = [4] * 3
    p.init_phph_interaction()
    pp = p.phph_interaction
    gv = GroupVelocity(
        pp.dynamical_matrix,
        symmetry=pp.primitive_symmetry,
        frequency_factor_to_THz=pp.frequency_factor_to_THz,
    )
    d = np.load(folder / "q4.npz")
    frac = d["q_frac"]
    grid = pp.bz_grid
    qs = get_qpoints_from_bz_grid_points(grid.grg2bzg, grid)
    ids = np.argsort(
        np.ravel_multi_index((np.rint(qs * 4).astype(int) % 4).T, (4, 4, 4))
    )
    delta = qs[ids] - frac
    np.testing.assert_allclose(delta, np.rint(delta), atol=1e-10)
    gv.run(frac)
    matched = gv.group_velocities * 100
    native = d["group_velocities_m_s"]
    changed = np.flatnonzero(abs(d["rv"] - native).max(axis=(1, 2)) > 1e-4)
    print("different representative", changed, qs[ids[changed]], frac[changed])
    print("matched maximum absolute error m/s", abs(matched - native).max())
    np.testing.assert_allclose(matched, native, atol=1e-4, rtol=0)
    np.savez_compressed(folder / "boundary.npz", rv=matched, q=frac, other=qs[ids])


if __name__ == "__main__":
    check(Path(sys.argv[1]))
