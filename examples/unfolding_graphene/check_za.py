"""Replay pristine graphene IFCs on the paper path using the local CANVAS source."""
import importlib.util
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BENCH = ROOT / "benchmark"
OUT = BENCH / "graphene_za_local"
OUT.mkdir(exist_ok=True)
spec = importlib.util.spec_from_file_location("canvas", ROOT / "src/__init__.py")
canvas = importlib.util.module_from_spec(spec)
sys.modules["canvas"] = canvas
spec.loader.exec_module(canvas)

from canvas.core.builder import StructureBuilder
from canvas.core.structure import Structure
from canvas.phonon.engine import PhononEngine
from canvas.potentials.mace import MACEPotential
from canvas.phonon.solver import StrictPhononSolver
from canvas.unfolding.engine import PhononUnfoldingEngine

paper = BENCH / "paper_20261215/raw/maps/universal_benchmark/inputs/19"
ref = np.load(paper / "19-graphene-GT__M1/result_phonon_localization.npz")
summary = json.loads((BENCH / "phonon_graphene_za/summary.json").read_text())


def branches(freq, weight):
    """Resolve six branches by cumulative weight even at degeneracies."""
    order = np.argsort(freq)
    total = np.cumsum(weight[order])
    np.testing.assert_allclose(total[-1], 6, atol=1e-8)
    return freq[order[np.searchsorted(total, np.arange(6) + .5)]]


model = ROOT / "models/mace-mh-1.model"
assert hashlib.sha256(model.read_bytes()).hexdigest() == summary["model_sha256"]
potential = MACEPotential(model, dtype="float64", dataset_type="omat_pbe")


def calculate(name, path):
    data = json.loads((BENCH / path / "checkpoint.json").read_text())
    meta = data["fingerprint_details"]
    assert meta["potential"]["model_sha256"] == summary["model_sha256"]
    assert meta["displacement_angstrom"] == .01
    p = data["primitive"]
    cell = Structure(p["lattice"], p["elements"], p["frac_coords"], pbc=p["pbc"])
    if name == "fixed":
        np.testing.assert_allclose(cell.lattice, np.loadtxt(
            HERE / "initial.POSCAR", skiprows=2, max_rows=3))
    _, force, stress = potential.compute(cell)
    print(name, "force", abs(force).max(), "stress", stress[:2,:2])
    engine = PhononEngine(cell, potential, {
        "phonon_method": "fd", "supercell_matrix": [9, 9, 1],
        "finite_disp": .01, "auto_relax": False, "auto_kpath": False,
        "resume_calc": True, "cpu_threads": 4, "asr_type": "none",
        "checkpoint_file": str(OUT / (name + ".json")),
        "output_prefix": str(OUT / name),
    })
    return engine.extract_ifc()


def check(name, fc, mode):
    cell = fc.primitive
    sc = fc.supercell
    raw = fc.ifc
    direct = replace(fc, ifc=raw.copy())
    direct.apply_asr(mode)
    solver = StrictPhononSolver(direct, quiet=True)
    engine = PhononUnfoldingEngine(fc, {"asr_type": mode})
    rows = []
    for i, q in enumerate(ref["q_frac"]):
        ordinary, vec = solver.solve_eigenvalues(q @ cell.reciprocal_lattice)
        k, g = engine.mapper.fold_qpoint(q)
        freq, vectors = engine.solver.solve(k @ sc.reciprocal_lattice)
        weight, _ = engine.projector.compute_weights(g, vectors)
        unfolded = branches(freq, weight)
        original = branches(ref["frequencies"][i], ref["weights"][i])
        rows.append([i, *q, *ordinary, *unfolded, *original,
                     np.sum(abs(vec[2::3, 0])**2), weight.sum()])
    result = np.array(rows)
    labels = [f"{kind}_{j+1}_THz" for kind in ("direct", "unfold", "paper")
              for j in range(6)]
    np.savetxt(OUT / f"{name}_{mode}.csv", result, delimiter=",",
               header="index,h,k,l," + ",".join(labels) + ",z_fraction,trace",
               comments="")
    delta = np.abs(result[:, 4:10] - result[:, 10:16]).max()
    print(name, mode, "max difference", delta, "Gamma", result[0, 10:13],
          "finite q minima", result[1:51, 10].min(), result[100:-1, 10].min(),
          "z at first q", result[1, 22], "negative", (result[:, 10] < -1e-4).sum())
    if name == "fixed":
        print("paper max difference", abs(result[:, 10:16]-result[:, 16:22]).max())
    assert delta < 1e-5


fixed = calculate("fixed", "tutorial_runs/unfolding_graphene/run01/calculation")
relaxed = calculate("relaxed", "phonon_graphene_za")
check("fixed", fixed, "simple")
for scheme in ("simple", "stress_free"):
    check("relaxed", relaxed, scheme)
