"""Run both physical cases with the five public CANVAS entry points."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import canvas
from canvas import InterfaceEngine, SegregationEngine

import interfaces

root = Path(__file__).resolve().parents[2]
assert Path(canvas.__file__).resolve() == root / "src/__init__.py"

model = Path(sys.argv[1]).resolve()
output = Path(sys.argv[2]).resolve()
task = sys.argv[3]
reject = "--one-step" in sys.argv[4:]
if not __debug__ or task not in ("interface", "segregation"):
    raise ValueError("Run without -O and choose interface or segregation")
output.mkdir(exist_ok=True, parents=True)

print("python", sys.executable, "source", canvas.__file__)
print("cli", Path(sys.executable).with_name("canvas"))
print("model", hashlib.sha256(model.read_bytes()).hexdigest())
example = root / "examples" / task
stem = "relaxed" if task == "interface" else "gb_Ni"
interfaces.CASES[task] = (
    InterfaceEngine if task == "interface" else SegregationEngine,
)
doc = json.loads((example / f"{stem}.json").read_text())
ini = (example / f"{stem}.in").read_text()
source = doc["system"]["input_structure"]
ini = ini.replace(source, "POSCAR").replace(
    doc[task]["output_prefix"].replace("_json/", "_in/"), "sample"
)
ini = ini.replace(doc["potential"]["potential_file"], model.name)
doc["system"]["input_structure"] = "POSCAR"
doc[task]["output_prefix"] = "sample"
doc["potential"]["potential_file"] = model.name
if reject:
    ini = ini.replace(f'max_iters = {doc[task]["max_iters"]}', "max_iters = 1")
    doc[task]["max_iters"] = 1
records = []
baseline = None
for route in ("python", "in", "json", "cli", "mcp"):
    folder = output / task / route
    folder.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(example / source, folder / "POSCAR")
    if task == "interface":
        shutil.copyfile(example / "Ni.vasp", folder / "Ni.vasp")
    shutil.copyfile(model, folder / model.name)
    (folder / "task.json").write_text(json.dumps(doc, indent=2))
    (folder / "task.in").write_text(ini)
    previous = Path.cwd()
    try:
        os.chdir(folder)
        interfaces.invoke(route, doc, folder)
        assert not reject, "Unexpected success with one step"
        primary = (folder / f"sample_{task}.json").read_bytes()
        checksum = hashlib.sha256(primary).hexdigest()
        if route == "python":
            baseline = checksum
        rows = json.loads(primary)["rows"]
        assert len(rows) == (4 if task == "interface" else 18)
        assert sum("relaxation" in row for row in rows) == (
            2 if task == "interface" else 5
        )
        status = "PASS" if checksum == baseline else "MISMATCH"
    except Exception as e:
        status, checksum = "ERROR", repr(e)
        if (
            reject
            and "did not converge" in str(e)
            and "steps=1" in str(e)
            and not (folder / f"sample_{task}.json").exists()
        ):
            status = "PASS"
    finally:
        os.chdir(previous)
        (folder / model.name).unlink()
    records.append(
        dict(route=route, task=task, status=status, sha256_or_error=checksum)
    )
    print(records[-1], flush=True)
    (output / task / "routes.json").write_text(json.dumps(records, indent=2))
assert all(r["status"] == "PASS" for r in records)
