"""Check mode transport against full-grid phono3py and independent reductions."""

import csv
import sys
from pathlib import Path

import numpy as np

from canvas.anharmonic.modal import cumulative, project
from compare import load


def case(folder, output, name, n, length=None, iterative=False):
    """Match all addresses before comparing modes, not just their totals."""
    sigma = 0.3 if name == "Si" else 0.8
    mesh = [n] * 3
    engine, p = load(folder, name, "ref", mesh, [300], sigma)
    tag = f"{name}_{n}_{length or 'bulk'}_{'lbte' if iterative else 'rta'}"
    p.sigmas = [sigma]
    p.init_phph_interaction()
    p.run_thermal_conductivity(
        temperatures=[300],
        is_kappa_star=False,
        is_full_pp=True,
        is_N_U=not iterative,
        boundary_mfp=None if length is None else length / 1000,
        is_LBTE=iterative,
        is_reducible_collision_matrix=iterative,
        pinv_cutoff=1e-14 if iterative else None,
    )
    t = p.thermal_conductivity
    keys = np.ravel_multi_index((np.rint(t.qpoints * n).astype(int) % n).T, mesh)
    ids = np.argsort(keys)
    np.testing.assert_array_equal(keys[ids], np.arange(n**3))
    r = engine.configure_transport(
        boundary_mfp_nm=length,
        bte_solver="iterative" if iterative else "rta",
        bte_tolerance=1e-10,
    ).run()
    mode = r["mode_kappa_tensors"][0]
    ref = (
        t.mode_kappa[0, 0, ids][:, :, [0, 5, 4, 5, 1, 3, 4, 3, 2]].reshape(mode.shape)
        / n**3
    )
    totals = mode.sum((0, 1))
    np.testing.assert_allclose(totals, r["kappa_tensors"][0], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(ref.sum((0, 1))[0, 0], t.kappa[0, 0, 0], rtol=1e-10)
    pairs = {}

    def check(label, a, b, metric="xx"):
        a, b = np.asarray(a), np.asarray(b)
        assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
        relative = np.linalg.norm(a - b) / max(np.linalg.norm(b), 1.0e-30)
        maximum = np.max(abs(a - b))
        if metric == "peak":
            av, bv = a.max(), b.max()
        else:
            av, bv = a[0, 0], b[0, 0]
        print(tag, label, av, bv, relative, flush=True)
        pairs[label] = (av, bv, relative, maximum)

    check("total", totals, ref.sum((0, 1)))
    check("mode_peak", mode, ref, "peak")
    freq = t.frequencies[ids]
    speed = np.linalg.norm(t.group_velocities[ids], axis=-1) * 0.1
    gamma = t.gamma[0, 0, ids].copy()
    if length:
        gamma += speed / (4 * np.pi * length)
    paths = np.divide(
        speed,
        4 * np.pi * gamma,
        out=np.zeros_like(speed),
        where=(freq > 0.05) & (gamma > 0),
    )
    check("mfp_peak", r["mean_free_paths_nm"][0], paths, "peak")
    if not iterative:
        for key, rate in zip(("normal", "umklapp"), t.get_gamma_N_U()):
            check(key, r[key + "_linewidths_thz"][0], rate[0, 0, ids], "peak")
    for key, x, other, limits in [
        ("THz", r["frequencies_thz"], freq, [5, 10]),
        ("nm", r["mean_free_paths_nm"][0], paths, [10, 100, 1000]),
    ]:
        edges, sums = cumulative(x, mode)
        for cutoff in limits:
            i = np.searchsorted(edges, cutoff, side="right")
            check(
                f"below_{cutoff}_{key}",
                sums[i - 1] if i else np.zeros((3, 3)),
                ref[other <= cutoff].sum(axis=0),
            )
    elements = engine.primitive.elements
    branch, atom, symbols, element = project(mode, r["atom_weights"], elements)
    ev = p.get_phonon_data()[1][t.grid_points[ids]]
    weights = (abs(ev) ** 2).reshape(n**3, len(elements), 3, -1).sum(2)
    for q, row in enumerate(freq):
        for bands in np.split(
            np.arange(len(row)), np.flatnonzero(np.diff(row) >= 1e-4) + 1
        ):
            weights[q][:, bands] = weights[q][:, bands].mean(axis=1, keepdims=True)
    projected = np.einsum("qbs,qsij->bij", weights, ref)
    for j, value in enumerate(branch):
        check(f"branch_{j + 1}", value, ref[:, j].sum(axis=0))
    for j, value in enumerate(atom):
        check(f"atom_{j + 1}", value, projected[j])
    for symbol, value in zip(symbols, element):
        check(symbol, value, projected[np.array(elements) == symbol].sum(axis=0))
    np.savez_compressed(
        output / (tag + ".npz"),
        canvas=mode,
        phono3py=ref,
        reference_weights=weights,
        canvas_weights=r["atom_weights"],
        reference_paths=paths,
        canvas_paths=r["mean_free_paths_nm"][0],
        reference_freq=freq,
        canvas_freq=r["frequencies_thz"],
        **(
            {}
            if iterative
            else dict(
                reference_N=t.get_gamma_N_U()[0][0, 0, ids],
                reference_U=t.get_gamma_N_U()[1][0, 0, ids],
                canvas_N=r["normal_linewidths_thz"][0],
                canvas_U=r["umklapp_linewidths_thz"][0],
            )
        ),
    )
    return [[tag, label, *values] for label, values in pairs.items()]


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    dest = Path(sys.argv[2]).resolve()
    dest.mkdir(exist_ok=True, parents=True)
    rows = []
    for options in [
        ("Si", 3),
        ("Si", 3, 100),
        ("Si", 3, 1000),
        ("Si", 3, None, True),
        ("ZnO", 3),
        ("Si", 5),
    ]:
        rows.extend(case(root, dest, *options))
    with (dest / "comparison.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["case", "quantity", "CANVAS", "phono3py", "relative_norm", "max_abs"]
        )
        writer.writerows(rows)
    failed = [row[:2] for row in rows if row[-2] > 1.0e-4 and row[-1] > 1.0e-7]
    if failed:
        raise AssertionError(failed)
    print("PASS", len(rows))
