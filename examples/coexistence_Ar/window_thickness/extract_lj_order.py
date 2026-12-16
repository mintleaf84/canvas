"""Recompute Q6 bond counts from saved LJ coordinates without running MD."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from canvas.coexistence import analysis
from canvas.md import ordering

ROOT = Path(__file__).resolve().parents[3]
ARCHIVE = ROOT / "benchmark/coexistence/lj-liquid-long-20261212"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def extract(folder, engine, out):
    """Preserve frame order and atom identity across the archived blocks."""
    paths = (sorted((folder / "canvas-blocks").glob("step-*.npz"))
             if engine == "canvas" else [folder / "lammps.npz"])
    source = folder / f"{engine}-analysis.json"
    times, positions, cells = [], [], []
    for path in paths:
        with np.load(path) as block:
            times.append(block["time_ps"])
            positions.append(block["trajectory"][:, :, :3])
            cells.append(block["cells"])
    times = np.concatenate(times)
    np.testing.assert_allclose(times, np.arange(len(times)) * .2, atol=1e-10)
    use = times >= 8 - 1e-10
    t = times[use]
    prior = json.loads(source.read_text())
    np.testing.assert_allclose(t, prior["tracked_time_ps"], atol=1e-10)
    x, cell = np.concatenate(positions)[use], np.concatenate(cells)[use]
    np.testing.assert_allclose(cell, cell * np.eye(3), atol=1e-12)
    h = cell[:, 2, 2]
    bonds = ordering.compute_crystallinity(x, cell, 4.8)["solid_bonds"]
    s = x[:, :, 2] / h[:, None] % 1
    stem = f"{folder.name}-{engine}"
    np.savez_compressed(out / f"{stem}.npz", time=t, z=s, height=h,
                        bonds=bonds.astype(np.int16))
    print(stem, bonds.shape, flush=True)
    return {str(p.relative_to(ROOT)): digest(p) for p in [source, *paths]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    sources = [Path(p).resolve() for p in (analysis.__file__, ordering.__file__)]
    assert sources[0] == ROOT / "src/coexistence/analysis.py"
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in sources}
    for name in ("70K", "79K"):
        for engine in ("canvas", "lammps"):
            hashes.update(extract(ARCHIVE / name, engine, out))
    (out / "sources.json").write_text(json.dumps(hashes, indent=2) + "\n")


if __name__ == "__main__":
    main()
