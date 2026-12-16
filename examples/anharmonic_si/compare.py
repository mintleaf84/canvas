"""Compare full-mesh Si RTA calculations on the same aligned IFC arrays."""

import sys
from pathlib import Path

import numpy as np

from canvas.anharmonic import ThreePhononScatteringEngine
from canvas.core.builder import StructureBuilder
from canvas.phonon.force_constants import StrictForceConstants
from si import SI, reference


def vertices(p, solver, mesh, t, ids):
    """Sum strengths over all polarizations to remove degenerate gauge freedom."""
    from phonopy.phonon.grid import get_qpoints_from_bz_grid_points

    from canvas.constants import AMU_TO_KG, HBAR_SI

    _, _, _, freq, ev, _ = solver._build_q_grid()
    pp = p.phph_interaction
    rows = []
    modes = []
    for q in (1, mesh + 2):
        pp.set_grid_point(int(t.grid_points[ids[q]]))
        pp.run()
        triplets, weights, _, _ = pp.get_triplets_at_q()
        qfrac = get_qpoints_from_bz_grid_points(triplets, pp.bz_grid)
        addresses = np.rint(qfrac * mesh).astype(int) % mesh
        if np.any(addresses.sum(axis=1) % mesh) or not np.all(weights == 1):
            raise ValueError("Unexpected momentum or triplet weights")
        a, b, c = np.ravel_multi_index(addresses.transpose(2, 1, 0), (mesh,) * 3)
        vertex = np.einsum(
            "pjbkgia,pjbs,pkgt,piau->pstu",
            solver._fourier_batch(b, c),
            ev[a],
            ev[b],
            ev[c],
            optimize=True,
        )
        u, v, w = freq[a, :, None, None], freq[b, None, :, None], freq[c, None, None, :]
        allowed = (u > 0.05) & (v > 0.05) & (w > 0.05)
        factor = (HBAR_SI / (AMU_TO_KG * 2 * np.pi * 1e12 * 1e-20)) ** 3 / (
            288 * mesh**3
        )
        strength = factor * abs(vertex) ** 2 / np.where(allowed, u * v * w, np.inf)
        ref = pp.interaction_strength
        unique = np.all(
            np.abs(freq[:, :, None] - freq[:, None, :]) + np.eye(6)[None, :, :] > 1e-4,
            axis=2,
        )
        selected = (
            allowed
            & unique[a, :, None, None]
            & unique[b, None, :, None]
            & unique[c, None, None, :]
        )
        pos, s, t1, t2 = np.nonzero(selected)
        modes.extend(
            np.column_stack(
                [a[pos], b[pos], c[pos], s, t1, t2, strength[selected], ref[selected]]
            )
        )
        rows.extend(
            np.column_stack([a, b, c, strength.sum((1, 2, 3)), ref.sum((1, 2, 3))])
        )
    return np.array(rows), np.array(modes).reshape(-1, 8)


def run(source, mesh, sigma, output):
    """Compare fixed-cell force constants using all mesh addresses."""
    data = np.load(source / "ifcs.npz")
    n = int(data["n"])
    p = reference(n)
    fc2, fc3 = data["p2"], data["p3"]
    p.fc2, p.fc3 = fc2.copy(), fc3.copy()
    p.mesh_numbers = [mesh] * 3
    p.sigmas = [sigma]
    p.init_phph_interaction()
    temps = [100.0, 300.0, 600.0]
    p.run_thermal_conductivity(temperatures=temps, is_kappa_star=False, is_full_pp=True)
    t = p.thermal_conductivity
    print(
        "reference",
        p.unit_conversion_factor,
        t.kappa,
        t.gamma.shape,
        t.frequencies.shape,
    )
    addr = np.rint(t.qpoints * mesh).astype(int) % mesh
    ids = np.argsort(np.ravel_multi_index(addr.T, [mesh] * 3))
    np.testing.assert_array_equal(
        np.ravel_multi_index(addr.T, [mesh] * 3)[ids], np.arange(mesh**3)
    )
    rf = t.frequencies[ids]
    rv = t.group_velocities[ids] * 100
    rg = t.gamma[0][:, ids]
    rk = t.kappa[0][:, [0, 5, 4, 5, 1, 3, 4, 3, 2]].reshape(-1, 3, 3)
    cell, index, shifts = StructureBuilder.make_supercell(SI, np.eye(3, dtype=int) * n)
    order = np.argsort(data["ids"])
    f2 = StrictForceConstants(
        SI,
        cell,
        np.eye(3, dtype=int) * n,
        index,
        shifts,
        fc2[:, order].transpose(0, 2, 1, 3),
    )
    f3 = fc3[:, order][:, :, order].transpose(0, 3, 1, 4, 2, 5)
    solver = ThreePhononScatteringEngine(
        f2,
        f3,
        index,
        shifts,
        cell,
        q_mesh=[mesh] * 3,
        temperatures=temps,
        smearing_width=sigma,
    )
    res = solver.run()
    f = res["frequencies_thz"]
    v = res["group_velocities_m_s"]
    g = res["linewidths_thz"]
    k = res["kappa_tensors"]
    print("canvas", k)
    valid = rf > 0.05
    for name, a, b in [
        ("frequency", f[valid], rf[valid]),
        ("v", v[valid], rv[valid]),
        ("gamma", g[:, valid], rg[:, valid]),
        ("k", k, rk),
    ]:
        pos = np.unravel_index(np.argmax(abs(a - b)), a.shape)
        print(
            name,
            a[pos],
            b[pos],
            "max",
            abs(a - b).max(),
            "relative",
            np.linalg.norm(a - b) / np.linalg.norm(b),
        )
    vertex, modes = vertices(p, solver, mesh, t, ids)
    print("vertex", abs(vertex[:, 3] - vertex[:, 4]).max(), vertex[:, 3:].max())
    np.savez_compressed(
        output, vertex=vertex, modes=modes, rf=rf, rv=rv, rg=rg, rk=rk, **res
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), Path(sys.argv[4]))
