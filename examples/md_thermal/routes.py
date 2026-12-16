"""Verify identical LJ heat-transport requests through all five CANVAS routes."""

from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys

from canvas import LennardJonesPotential, MDEngine, Structure

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "regression"))
from interfaces import invoke


def main(output):
    """Use a short deterministic trajectory to compare the primary JSON."""
    doc = json.loads((HERE / "Ar.json").read_text())
    doc["plot"]["auto_plot"] = False
    doc["system"]["input_structure"] = "POSCAR"
    doc["md"].update(
        total_steps=8,
        equil_steps=0,
        heat_max_lag=2,
        output_prefix="test",
        checkpoint_file="restart.json",
    )
    baseline = None
    for route in ("python", "in", "json", "cli", "mcp"):
        folder = output / route
        folder.mkdir(parents=True)
        shutil.copyfile(HERE.parent / "md_Ar/initial.POSCAR", folder / "POSCAR")
        (folder / "task.json").write_text(json.dumps(doc, indent=2))
        blocks = []
        for section, values in doc.items():
            if isinstance(values, dict):
                blocks.append(f"[{section}]")
                blocks.extend(f"{k} = {json.dumps(v)}" for k, v in values.items())
        (folder / "task.in").write_text("\n".join(blocks) + "\n")
        previous = Path.cwd()
        try:
            os.chdir(folder)
            if route == "python":
                result = MDEngine(
                    Structure.from_poscar("POSCAR"),
                    LennardJonesPotential(cutoff=5.5),
                    dict(doc["md"], auto_plot=False),
                ).run()
                assert result.thermal_conductivity["plateau_w_m_k"] is None
            else:
                invoke(route, doc, folder)
            raw = Path("test_thermal_conductivity.json").read_bytes()
            if baseline is None:
                baseline = raw
            assert raw == baseline
            print(route, sha256(raw).hexdigest(), "PASS", flush=True)
        finally:
            os.chdir(previous)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(Path(sys.argv[1]).resolve())
