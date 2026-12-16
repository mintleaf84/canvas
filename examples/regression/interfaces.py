"""Exercise five public routes with the same physical inputs on macOS."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from canvas import DefectEngine, EAMPotential, FractureEngine, Structure, SurfaceEngine
from canvas.soec import SOECEngine

HERE = Path(__file__).resolve().parent
CASES = {
    "soec": (
        SOECEngine,
        "Al.vasp",
        "Al_mm.eam.fs",
        "soec_tensors.dat",
        dict(
            soec_method="stress",
            strain_range=0.001,
            num_points=4,
            auto_relax=False,
            relax_atoms=False,
            directional_analysis=False,
        ),
    ),
    "defect": (
        DefectEngine,
        "../defect/POSCAR",
        "Al_zhou.eam.alloy",
        "defects.json",
        dict(
            defect_type="vacancy", supercell=[2] * 3, relax_atoms=True, force_tol=0.0001
        ),
    ),
    "surface": (
        SurfaceEngine,
        "../defect/POSCAR",
        "Al_zhou.eam.alloy",
        "surface.json",
        dict(
            surface_type="energy",
            layers=8,
            symmetric_only=True,
            relax_atoms=True,
            force_tol=0.0001,
        ),
    ),
    "fracture": (
        FractureEngine,
        "../interface/Cu.vasp",
        "CuNi.eam.alloy",
        "fracture.json",
        dict(
            fracture_type="cleavage",
            separation_range=[0.0, 8.0],
            separation_step=1.0,
            relax_atoms=True,
            adaptive_step=True,
            fixed_layers=5,
            force_tol=0.0001,
            max_iters=1000,
        ),
    ),
}


def invoke(route, doc, folder):
    """Dispatch equivalent input without sharing computed artifacts."""
    task = doc["system"]["task_type"]
    cli = str(Path(sys.executable).with_name("canvas"))
    cmd = [cli]
    payload = None
    if route == "python":
        args = doc[task].copy()
        args["output_prefix"] = str(folder / "sample")
        args["auto_plot"] = False
        args["checkpoint_file"] = str(folder / "checkpoint.json")
        CASES[task][0](
            Structure.from_poscar(folder / "POSCAR"),
            EAMPotential(str(folder / doc["potential"]["potential_file"])),
            args,
        ).run()
        return
    if route == "mcp":
        cmd += [
            "--mcp",
            "--root",
            str(folder),
            "--allow-execute",
            "--allow-operation",
            task,
        ]
        calls = [
            dict(id=1, method="initialize", params=dict(protocolVersion="2025-06-18")),
            dict(method="notifications/initialized"),
            dict(
                id=2,
                method="tools/call",
                params=dict(name="execute_request", arguments=dict(request=doc)),
            ),
        ]
        payload = "".join(
            json.dumps(dict(jsonrpc="2.0", **call)) + "\n" for call in calls
        )
    elif route == "cli":
        cmd += ["--task", task]
        for section, group in doc.items():
            if isinstance(group, dict):
                for key, value in group.items():
                    if key != "task_type":
                        cmd += [
                            "--" + section + "." + key.replace("_", "-"),
                            value if isinstance(value, str) else json.dumps(value),
                        ]
    else:
        cmd += ["--run", "task." + route]
    (folder / "command.json").write_text(json.dumps(dict(command=cmd, payload=payload)))
    proc = subprocess.run(
        cmd, input=payload, cwd=folder, text=True, capture_output=True
    )
    (folder / "console.log").write_text(proc.stdout + proc.stderr)
    if proc.returncode:
        raise RuntimeError((proc.stdout + proc.stderr)[-500:])
    if payload:
        reply = json.loads(proc.stdout.splitlines()[-1])["result"]
        if reply["isError"]:
            raise RuntimeError(str(reply["structuredContent"]))


def check(models, out):
    """Compare primary artifacts, keeping one fresh directory per invocation."""
    records = []
    for task, (engine, structure, model, suffix, params) in CASES.items():
        doc = dict(
            schema_version="1.0",
            system=dict(task_type=task, input_structure="POSCAR", pbc_dimension=3),
            potential=dict(potential_type="eam", potential_file=model),
            plot=dict(auto_plot=False),
        )
        doc[task] = dict(params, output_prefix="sample")
        baseline = None
        for route in ("python", "in", "json", "cli", "mcp"):
            folder = out / task / route
            folder.mkdir(parents=True)
            shutil.copyfile(HERE / structure, folder / "POSCAR")
            shutil.copyfile(models / model, folder / model)
            (folder / "task.json").write_text(json.dumps(doc, indent=2))
            lines = []
            for section, group in doc.items():
                if isinstance(group, dict):
                    lines.append(f"[{section}]")
                    lines.extend(f"{k} = {json.dumps(v)}" for k, v in group.items())
            (folder / "task.in").write_text("\n".join(lines) + "\n")
            result = folder / ("sample_" + suffix)
            try:
                invoke(route, doc, folder)
                value = hashlib.sha256(result.read_bytes()).hexdigest()
                if route == "python":
                    baseline = value
                status = "PASS" if value == baseline else "MISMATCH"
            except Exception as exc:
                value = str(exc)
                status = "ERROR"
            finally:
                (folder / model).unlink()
            records.append(
                dict(task=task, route=route, status=status, hash_or_reason=value)
            )
            print(records[-1], flush=True)
            (out / "routes.json").write_text(json.dumps(records, indent=2))
    return all(r["status"] == "PASS" for r in records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.exit(0 if check(args.models.resolve(), args.output.resolve()) else 1)
