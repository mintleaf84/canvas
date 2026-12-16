"""Check whether pruning discarded a distinct phase or a lower-energy copy."""

import json
import sys
from pathlib import Path

import numpy as np
import spglib
from canvas.io.extxyz import read_frames

from canvas import Structure
from canvas.crystor.fingerprint import same_structure


def verify(root):
    """Map every excluded geometry to a retained lower-energy representative."""
    records = []
    for file in sorted((root / "search").glob("*/*/*/search.json")):
        data = json.loads(file.read_text())
        frames = read_frames(file.parent / "crystor_all_quenched_trials.extxyz")
        retained = {row["trial"] for row in data["candidates"]}
        states = {}
        for frame in frames:
            if frame["info"]["crystor_status"] == "Converged":
                states[int(frame["info"]["trial_id"])] = Structure(
                    frame["lattice"],
                    frame["elements"],
                    frame["positions"] @ np.linalg.inv(frame["lattice"]),
                )
        assert len(states) == data["accepted"]
        energies = {r["trial_id"]: r["enthalpy_per_atom"] for r in data["trials"]}
        groups = {}
        for trial, state in states.items():
            dataset = spglib.get_symmetry_dataset(
                (state.lattice, state.frac_coords, [1] * state.num_atoms), symprec=0.05
            )
            groups[trial] = (int(dataset.number), len(dataset.std_positions))
        for trial in sorted(states.keys() - retained):
            matches = [
                k
                for k in sorted(retained)
                if -1e-8 <= energies[trial] - energies[k] <= 0.005
                and same_structure(states[trial], states[k])
            ]
            assert matches, (file, trial)
            assert groups[trial] == groups[matches[0]]
            records.append(
                dict(
                    run=str(file.parent.relative_to(root)),
                    trial=trial,
                    symmetry=groups[trial],
                    representative=matches[0],
                )
            )
    (root / "retention.json").write_text(json.dumps(records, indent=2))
    print(len(records), "excluded copies verified")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
