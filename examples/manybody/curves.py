"""Compare native static energy and stress curves with LAMMPS metal units."""

import sys
from pathlib import Path

import lammps
import matplotlib.pyplot as plt
import numpy as np

from canvas import Structure
from canvas.potentials import get_potential
from compare import reference


def scan(models, output):
    """Use a common strain grid and retain both predictions and residuals."""
    output.mkdir(parents=True, exist_ok=True)
    lib = lammps.lammps(cmdargs=["-log", "none", "-screen", "none"])
    for filename, labels, a in [
        ("GaN.sw", ["Ga", "N"], 4.50),
        ("SiC.tersoff", ["Si", "C"], 4.36),
        ("SiC.tersoff", ["C", "C"], 3.567),
    ]:
        model = models / filename
        native = get_potential(model.suffix[1:], model_path=model)
        lattice = np.linalg.cholesky((np.eye(3) + 1) * a**2 / 4)
        for mode in ("volume", "strain"):
            rows = []
            for x in np.linspace(-0.04, 0.04, 9):
                scale = [1 + x, 1, 1] if mode == "strain" else (1 + x) ** (1 / 3)
                s = Structure(lattice * scale, labels, [[0.1] * 3, [0.35] * 3])
                e, f, t = native.compute(s)
                er, fr, tr = reference(lib, model, s)
                rows.append(
                    [
                        x,
                        abs(np.linalg.det(s.lattice)) / 2,
                        e / 2,
                        er / 2,
                        t[0, 0] * 160.21765,
                        tr[0, 0] * 160.21765,
                        abs(f - fr).max(),
                        abs(t - tr).max() * 160.21765,
                    ]
                )
            save(output / ("".join(labels) + "_" + mode), rows, mode)
    # Buckled graphene tests the out-of-plane force under partial PBC.
    cell = [[2.46, 0, 0], [-1.23, 2.46 * np.sqrt(0.75), 0], [0, 0, 18]]
    s = Structure(
        cell,
        ["C", "C"],
        [[0.1, 0.1, 0.5], [0.1 + 1 / 3, 0.1 + 2 / 3, 0.505]],
        pbc=(True, True, False),
    )
    e, f, t = native.compute(s)
    er, fr, tr = reference(lib, model, s)
    np.savetxt(
        output / "graphene.dat", np.c_[f, fr], header="CANVAS xyz LAMMPS xyz eV/A"
    )
    np.testing.assert_allclose(f, fr, atol=1e-7, rtol=0)
    assert abs(e - er) < 2e-8 and abs(t - tr).max() < 1e-8
    lib.close()


def save(path, rows, mode):
    """Plot clamped-ion curves and absolute differences."""
    a = np.array(rows)
    np.savetxt(
        path.with_suffix(".dat"),
        a,
        header="strain V_atom E E_ref stress_xx ref_xx dFmax dStressMax",
    )
    assert abs(a[:, 2] - a[:, 3]).max() < 1e-8 and a[:, 6].max() < 1e-7
    assert a[:, 7].max() < 1e-6
    if mode == "strain":
        x, y, xlabel, ylabel = 100 * a[:, 0], 4, "Axial strain (%)", "Stress (GPa)"
    else:
        x, y, xlabel, ylabel = a[:, 1], 2, "Volume (Å³/atom)", "Energy (eV/atom)"
    fig, (ax, err) = plt.subplots(
        2, sharex=True, height_ratios=[3, 1], layout="constrained"
    )
    ax.plot(x, a[:, y], label="CANVAS")
    ax.plot(x, a[:, y + 1], "o", mfc="none", label="LAMMPS")
    ax.legend()
    ax.set(
        title=path.stem.split("_")[0] + "   /   Fixed fractional coordinates",
        ylabel=ylabel,
    )
    err.plot(x, abs(a[:, y] - a[:, y + 1]), ".-", color="teal")
    err.set(xlabel=xlabel, ylabel="|Δ|")
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


if __name__ == "__main__":
    scan(Path(sys.argv[1]), Path(sys.argv[2]))
