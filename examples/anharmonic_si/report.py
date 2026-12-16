"""Summarize aligned measurements without recalculating any force constants."""

import csv
import sys
from pathlib import Path

import numpy as np

from si import reference


def audit(p, fc):
    """Check the two transpositions generating S3 with periodic recentering."""
    sc = p.supercell
    homes = p.primitive.p2s_map
    sites = np.array([p.primitive.p2p_map[i] for i in p.primitive.s2p_map])
    frac = sc.scaled_positions
    error = abs(fc - fc.transpose(0, 2, 1, 3, 5, 4)).max()
    for k, site in enumerate(sites):
        delta = frac[:, None] - frac[k] + frac[homes[site]] - frac[None, :]
        distance = np.linalg.norm(delta - np.rint(delta), axis=-1)
        ids = distance.argmin(axis=1)
        if distance.min(axis=1).max() > 1e-8 or len(np.unique(ids)) != len(ids):
            raise ValueError("Non-bijective permutation")
        other = fc[site, ids[homes]][:, ids].swapaxes(2, 3)
        error = max(error, abs(fc[:, k] - other).max())
    return error, max(abs(fc.sum(axis=1)).max(), abs(fc.sum(axis=2)).max())


def summarize(folder):
    """Write component comparisons, convergence and consistency checks."""
    with (folder / "forces.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "case",
                "order",
                "canvas_max",
                "phono3py_max",
                "max_error",
                "relative_frobenius",
                "canvas_S3",
                "phono3py_S3",
                "canvas_ASR",
                "phono3py_ASR",
            ]
        )
        for name in ("small", "si3", "fine", "large"):
            data = np.load(folder / name / "ifcs.npz")
            p = reference(int(data["n"]))
            for order in (2, 3):
                c, r = data[f"c{order}"], data[f"p{order}"]
                rel = np.linalg.norm(c - r) / np.linalg.norm(r)
                extra = []
                if order == 3:
                    cs, ca = audit(p, c)
                    rs, ra = audit(p, r)
                    extra = [cs, rs, ca, ra]
                    if max(extra) > 1e-8:
                        print("FAIL S3 or ASR", name, extra)
                if not rel < 5e-5:
                    print("FAIL tensor comparison", name, order, rel)
                writer.writerow(
                    [
                        name,
                        order,
                        abs(c).max(),
                        abs(r).max(),
                        abs(c - r).max(),
                        rel,
                        *extra,
                    ]
                )
    with (folder / "transport.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "case",
                "T_K",
                "canvas_W_mK",
                "phono3py_W_mK",
                "relative_tensor",
                "max_gamma_error_THz",
                "max_lifetime_relative",
                "max_velocity_error_m_s",
                "vertex_relative",
                "within_tolerance",
            ]
        )
        for case in (
            "commensurate",
            "n2",
            "resolved",
            "n4",
            "q4",
            "q5n",
            "q5",
            "q5w",
            "q7",
            "independent",
        ):
            d = np.load(folder / (case + ".npz"))
            ref = d if "rk" in d else np.load(folder / "resolved.npz")
            active = ref["rf"] > 0.05
            dv = abs(d["group_velocities_m_s"][active] - ref["rv"][active]).max()
            vertex = None
            if "vertex" in d:
                a, b = d["vertex"][:, 3:].T
                vertex = np.linalg.norm(a - b) / np.linalg.norm(b)
            for it, temp in enumerate(d["temperatures"]):
                a, b = d["kappa_tensors"][it], ref["rk"][it]
                rel = np.linalg.norm(a - b) / np.linalg.norm(b)
                g = ref["rg"][it][active]
                gamma = abs(d["linewidths_thz"][it][active] - g).max()
                tau = abs(4 * np.pi * d["lifetimes_ps"][it][active] * g - 1).max()
                ok = (
                    rel < 1e-4
                    and gamma < 1e-6
                    and tau < 1e-4
                    and dv < 1e-4
                    and (vertex is None or vertex < 1e-4)
                )
                writer.writerow(
                    [
                        case,
                        temp,
                        np.trace(a) / 3,
                        np.trace(b) / 3,
                        rel,
                        gamma,
                        tau,
                        dv,
                        vertex,
                        ok,
                    ]
                )
    d = np.load(folder / "resolved.npz")
    modes = d["modes"]
    np.savetxt(
        folder / "vertices.csv",
        modes,
        delimiter=",",
        header="q,q1,q2,s,s1,s2,canvas,phono3py",
    )
    if not len(modes):
        raise ValueError("No nondegenerate vertex")
    print("vertex", len(modes), modes[np.argmax(modes[:, -1])])
    print(
        "relative vertex error",
        np.linalg.norm(modes[:, -2] - modes[:, -1]) / np.linalg.norm(modes[:, -1]),
    )
    with (folder / "modes.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "T",
                "q1",
                "q2",
                "q3",
                "branch",
                "canvas_THz",
                "phono3py_THz",
                "canvas_speed_m_s",
                "phono3py_speed_m_s",
                "canvas_gamma_THz",
                "phono3py_gamma_THz",
                "canvas_ps",
                "phono3py_ps",
            ]
        )
        for it, temp in enumerate(d["temperatures"]):
            for q, j in zip(*np.nonzero(d["rf"] > 0.05)):
                writer.writerow(
                    [
                        temp,
                        *d["q_frac"][q],
                        j + 1,
                        d["frequencies_thz"][q, j],
                        d["rf"][q, j],
                        np.linalg.norm(d["group_velocities_m_s"][q, j]),
                        np.linalg.norm(d["rv"][q, j]),
                        d["linewidths_thz"][it, q, j],
                        d["rg"][it, q, j],
                        d["lifetimes_ps"][it, q, j],
                        1 / (4 * np.pi * d["rg"][it, q, j]),
                    ]
                )


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
