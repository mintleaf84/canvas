"""Verify structure identities, EAM rankings and an Al-Cu mixing hull."""

import itertools
import json
import sys
from pathlib import Path

import lammps
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "regression"))
from reference_cells import bulk
from scipy.optimize import linprog

from canvas import EAMPotential, Structure
from canvas.crystor.dedup import PolymorphDeduplicator
from canvas.crystor.fingerprint import same_structure
from canvas.phase import phase_diagram

POT = Path(lammps.__file__).parent / "share/lammps/potentials"


def energy(lib, model, s):
    """Use a restricted triclinic cell preserving the row-vector metric."""
    box = np.linalg.cholesky(s.lattice @ s.lattice.T)
    x, y, z = box.diagonal()
    species = sorted(set(s.elements))
    ids = [1 + species.index(e) for e in s.elements]
    lib.commands_string(f"""
clear
units metal
atom_style atomic
region box prism 0 {x} 0 {y} 0 {z} {box[1, 0]} {box[2, 0]} {box[2, 1]} units box
create_box {len(species)} box
pair_style eam/alloy
pair_coeff * * "{model}" {" ".join(species)}
""")
    positions = ((s.frac_coords + 0.12345) % 1) @ box
    count = lib.create_atoms(s.num_atoms, None, ids, positions.ravel())
    assert count == s.num_atoms
    lib.commands_string("thermo_style custom step pe\nrun 0")
    return lib.get_thermo("pe") / s.num_atoms


def references(symbol, a):
    """Build FCC, HCP, BCC and double HCP at comparable neighbor distances."""
    d = a / np.sqrt(2)
    refs = {}
    for name, atoms in [
        ("fcc", bulk(symbol, "fcc", a=a, cubic=True)),
        ("hcp", bulk(symbol, "hcp", a=d)),
        ("bcc", bulk(symbol, "bcc", a=a / 2 ** (1 / 3), cubic=True)),
    ]:
        refs[name] = Structure(
            atoms.cell.array, [symbol] * len(atoms), atoms.get_scaled_positions()
        )
    h = refs["hcp"].lattice.copy()
    h[2] *= 2
    refs["dhcp"] = Structure(
        h,
        [symbol] * 4,
        [[0, 0, 0], [2 / 3, 1 / 3, 0.25], [0, 0, 0.5], [1 / 3, 2 / 3, 0.75]],
    )
    return refs


def check_matches(refs):
    """Challenge the matcher with equivalent representations and different stackings."""
    cells = []
    for name, s in refs.items():
        transform = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]])
        other = Structure(
            transform @ s.lattice,
            s.elements,
            (s.frac_coords[::-1] @ np.linalg.inv(transform) + [0.17, 0.31, 0.43]) % 1,
        )
        cells.extend([(name, s), (name, other)])
    for (a, x), (b, y) in itertools.combinations(cells, 2):
        assert bool(same_structure(x, y)) == (a == b), (a, b)
    dedup = PolymorphDeduplicator()
    unique = dedup.deduplicate([s for _, s in cells])
    assert len(unique) == 4 and all(s.info["hit_count"] == 2 for s in unique)
    bad = unique[0].copy()
    bad.info["converged"] = False
    try:
        dedup.deduplicate([bad])
    except ValueError as exc:
        assert "unconverged" in str(exc)
    else:
        raise AssertionError("Unconverged candidate retained")


def rankings(lib, root):
    """Check all retained states, including unsuccessful target searches."""
    rows = []
    for symbol, a in (("Al", 4.08), ("Cu", 3.615)):
        refs = references(symbol, a)
        check_matches(refs)
        for file in sorted((root / "search" / symbol).glob("*/*/search.json")):
            data = json.loads(file.read_text())
            assert not data["unresolved"]
            assert data["accepted"] + data["failed"] == 6
            trials = {t["trial_id"]: t for t in data["trials"]}
            for k, t in trials.items():
                for p in (t["parent_trial_id"], t.get("partner_trial")):
                    if p is not None:
                        assert p < k and trials[p]["status"] == "Converged"
            values = []
            for c in data["candidates"]:
                s = Structure(np.array(c["lattice"]), [symbol] * 4, c["frac"])
                assert trials[c["trial"]]["status"] == "Converged"
                ref = energy(lib, POT / f"{symbol}_zhou.eam.alloy", s)
                matches = [
                    name for name, target in refs.items() if same_structure(s, target)
                ]
                assert len(matches) <= 1
                assert c["fcc"] == (c["group"] == 225)
                values.append(
                    dict(
                        trial=c["trial"],
                        canvas=c["energy"],
                        lammps=ref,
                        matches=matches,
                    )
                )
                assert abs(c["energy"] - ref) < 1e-7, (file, c["energy"], ref)
            assert np.all(np.diff([v["lammps"] for v in values]) >= -1e-7)
            row = dict(
                symbol=symbol,
                mode=file.parents[1].name,
                seed=file.parent.name,
                origins=data["origins"],
                failed=data["failed"],
                ranked=values,
            )
            rows.append(row)
            print(
                symbol,
                row["mode"],
                row["seed"],
                [v["matches"] for v in values],
                flush=True,
            )
    assert len(rows) == 16
    (root / "ranking.json").write_text(json.dumps(rows, indent=2))


def hull(lib, root):
    """Compare fixed FCC decorations at zero pressure using LAMMPS and ASE."""
    model = POT / "AlCu.eam.alloy"
    pot = EAMPotential(model)
    phases = []
    refs = []
    for i in (0, 1, 2, 3, 4, 2):
        a = 4.05 + (3.615 - 4.05) * i / 4
        if len(phases) == 5:
            a *= 1.05
        atoms = bulk("Al", "fcc", a=a, cubic=True)
        species = ["Al"] * (4 - i) + ["Cu"] * i
        s = Structure(atoms.cell.array, species, atoms.get_scaled_positions())
        composition = {e: species.count(e) for e in sorted(set(species))}
        name = "".join(e + str(n) for e, n in composition.items())
        label = name if len(phases) < 5 else name + "_expanded"
        phases.append(
            dict(name=label, composition=composition, energy_ev=pot.compute(s)[0])
        )
        refs.append((name, energy(lib, model, s) * 4))
    counts = [p["composition"].get("Cu",0) for p in phases]
    table = []
    for i, row in enumerate(phase_diagram(phases)["phases"]):
        e = refs[i][1] / 4
        count = row["composition"].get("Cu", 0)
        h = e - ((4 - count) * refs[0][1] + count * refs[4][1]) / 16
        gap = e - linprog([v for _,v in refs], A_eq=[np.ones(len(refs)),counts], b_eq=[1,count]).fun / 4
        actual = [
            row[k]
            for k in ("enthalpy_ev_atom", "formation_ev_atom", "above_hull_ev_atom")
        ]
        np.testing.assert_allclose(actual, [e, h, gap], atol=1e-7, rtol=0)
        table.append(dict(name=row["name"], canvas=actual, lammps_lp=[e, h, gap]))
    assert table[-1]["canvas"][2] > 0
    (root / "hull.json").write_text(json.dumps(table, indent=2))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    with lammps.lammps(cmdargs=["-log", "none", "-screen", "none"]) as lib:
        hull(lib, root)
        rankings(lib, root)
