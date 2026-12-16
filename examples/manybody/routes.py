"""Exercise selected models through all five public single-point routes."""

import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from canvas import Structure
from canvas.cli import run_task
from canvas.potentials import get_potential

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "regression"))


def check(models, output, names=("sw", "tersoff")):
    """Compare energy, forces and stress against direct evaluation."""
    from interfaces import invoke

    cli = Path(sys.executable).with_name("canvas")
    for name in names:
        model = "Si.pth" if name == "deepmd" else "Si." + name
        potential = dict(potential_type=name, potential_file=model)
        poscar = "POSCAR"
        options = {}
        flags = []
        deck = (HERE / "task.in").read_text().replace("sw", name)
        deck = deck.replace("Si." + name, model)
        if name == "meam":
            poscar = "POSCAR.meam"
            model = "MoCoNiVFeAlCr_2nn.meam"
            deck = (HERE / "meam.in").read_text()
            library = "library_2nn.meam"
            order = "Mo Co Ni V Fe Al Cr"
            flags = ["--library-file", library, "--meam-elements", order]
            options = dict(library_file=models / library, meam_elements=order)
            potential.update(
                potential_file=model, library_file=library, meam_elements=order
            )
        doc = dict(
            schema_version="1.0",
            system=dict(task_type="single_point", input_structure=poscar),
            potential=potential,
        )
        calculator = get_potential(name, model_path=models / model, **options)
        cell = Structure.from_poscar(HERE / poscar)
        expected = calculator.compute(cell)
        for route in ("python", "in", "json", "cli", "mcp"):
            folder = output / name / route
            folder.mkdir(parents=True)
            shutil.copyfile(HERE / poscar, folder / poscar)
            if name == "meam":
                shutil.copyfile(models / library, folder / library)
            shutil.copyfile(models / model, folder / model)
            receipt = folder / "result.json"
            if route == "python":
                run_task(
                    "single_point",
                    base_dir=folder,
                    result_file=receipt,
                    system={"input_structure": poscar},
                    potential=potential,
                )
            elif route == "mcp":
                invoke(route, doc, folder)
                (receipt,) = folder.rglob("result.json")
            else:
                (folder / "task.in").write_text(deck)
                (folder / "task.json").write_text(json.dumps(doc))
                args = (
                    [
                        "--task",
                        "single_point",
                        "--input-structure",
                        poscar,
                        "--potential-type",
                        name,
                        "--potential-file",
                        model,
                        *flags,
                    ]
                    if route == "cli"
                    else ["--run", "task." + route]
                )
                subprocess.run(
                    [cli, *args, "--result-file", receipt], cwd=folder, check=True
                )
            record = json.loads(receipt.read_text())
            assert record["status"] == "succeeded"
            data = record["data"]
            energy = data["tasks"][0]["scalars"]["energy"]
            with np.load(receipt.parent / data["array_file"]) as arrays:
                np.testing.assert_allclose(
                    arrays["0_virial"], -cell.volume * expected[2], rtol=0, atol=1e-12
                )
                for a, b in zip(
                    expected, [energy, arrays["0_forces"], arrays["0_stress"]]
                ):
                    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)
            print("PASS", name, route, energy, flush=True)


if __name__ == "__main__":
    check(
        Path(sys.argv[1]).resolve(),
        Path(sys.argv[2]).resolve(),
        sys.argv[3:] or ("sw", "tersoff"),
    )
