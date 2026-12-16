"""Run a single small Si boundary case through each CANVAS interface."""

import json
import sys
from pathlib import Path

import numpy as np

from canvas import Structure
from canvas.anharmonic import AnharmonicEngine
from routes import ROUTES, directory, invoke, prepare


def run(folder, target):
    """Compare every modal output with Python in a fresh working directory."""
    for route in ROUTES:
        with directory(target / route):
            doc = prepare(folder, "si")
            params = doc["anharmonic"]
            params.update(
                integration_method="gaussian",
                bte_solver="rta",
                isotope_scattering=False,
                boundary_mfp_nm=100.0,
            )
            params.pop("mass_variances")
            Path("task.json").write_text(json.dumps(doc, indent=2))
            lines = []
            for section, fields in doc.items():
                if isinstance(fields, dict):
                    lines.append(f"[{section}]")
                    for k, v in fields.items():
                        value = json.dumps(v)
                        if isinstance(v, bool):
                            value = ".TRUE." if v else ".FALSE."
                        lines.append(f"{k} = {value}")
            Path("task.in").write_text("\n".join(lines) + "\n")
            if route == "python":
                result = AnharmonicEngine(
                    Structure.from_poscar("POSCAR"), None, params, auto_plot=False
                ).run()
                result.plot("sample_summary.pdf")
                assert len(list(Path.cwd().glob("sample_summary*.pdf"))) == 10
            else:
                invoke(route, doc, Path.cwd())
            control = target / "python"
            for name in ("modes", "frequency", "mfp", "branch", "atom", "element"):
                f = Path(f"sample_kappa_{name}.dat")
                data = np.loadtxt(f, ndmin=2)
                np.testing.assert_allclose(
                    data, np.loadtxt(control / f, ndmin=2), rtol=1.0e-10, atol=1.0e-10
                )
                total = (
                    data[-1, -6] if name in ("frequency", "mfp") else data[:, -6].sum()
                )
                np.testing.assert_allclose(total, 68.87869510783544, rtol=1.0e-4)
            f = Path("sample_modal.npz")
            with np.load(f) as a, np.load(control / f) as b:
                for k in b.files:
                    if b[k].dtype.kind == "U":
                        np.testing.assert_array_equal(a[k], b[k])
                    else:
                        np.testing.assert_allclose(
                            a[k], b[k], rtol=1.0e-10, atol=1.0e-10
                        )
            print("PASS", route, total, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
