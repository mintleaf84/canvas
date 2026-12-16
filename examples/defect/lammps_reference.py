"""Calculate fixed-cell vacancy and nearest-neighbor binding with LAMMPS."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def reference(lmp, root, symbol, a, size, model):
    """Remove the origin and its nearest FCC neighbor before minimizing."""
    output = root / symbol / f"n{size}" / "lammps"
    output.mkdir(exist_ok=True, parents=True)
    commands = []
    for count in range(3):
        commands += [
            "clear",
            "units metal",
            "atom_style atomic",
            f"lattice fcc {a}",
            f"region cube block 0 {size} 0 {size} 0 {size}",
            "create_box 1 cube",
            "create_atoms 1 box",
            "pair_style eam/alloy",
            f'pair_coeff * * "{model}" {symbol}',
            "mass 1 1",
        ]
        for i, center in enumerate(["0 0 0", "0 0.5 0.5"][:count]):
            commands += [
                f"region site{i} sphere {center} 0.05 units lattice",
                f"delete_atoms region site{i}",
            ]
        commands += [
            "thermo_style custom step pe fmax",
            "thermo 100",
            "min_style cg",
            "minimize 0.0 1e-7 1000 10000",
            'print "CHECK $(count(all):%.0f) $(pe:%.16g) $(fmax:%.10g)"',
        ]
    (output / "in.defect").write_text("\n".join(commands) + "\n")
    result = subprocess.run(
        [str(lmp), "-in", "in.defect"],
        cwd=output,
        text=True,
        capture_output=True,
        timeout=180,
    )
    (output / "stdout.txt").write_text(result.stdout + result.stderr)
    result.check_returncode()
    checks = [
        list(map(float, line.split()[1:]))
        for line in result.stdout.splitlines()
        if line.startswith("CHECK ")
    ]
    n = 4 * size**3
    assert [row[0] for row in checks] == [n, n - 1, n - 2]
    assert max(row[2] for row in checks) < 1e-5, checks
    bulk, single, pair = [row[1] for row in checks]
    record = dict(
        lammps=result.stdout.splitlines()[0],
        model=model.name,
        sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        lattice=a,
        checks=checks,
        vacancy=single - (n - 1) * bulk / n,
        binding=2 * single - pair - bulk,
    )
    (output / "reference.json").write_text(json.dumps(record, indent=2))
    print(symbol, size, record["vacancy"], record["binding"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lammps", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    directory = args.lammps.resolve()
    for symbol, a in [("Al", 4.08165490), ("Cu", 3.615)]:
        for size in (2, 3, 4):
            reference(
                directory / "lmp",
                args.output,
                symbol,
                a,
                size,
                directory / "share/lammps/potentials" / f"{symbol}_zhou.eam.alloy",
            )
