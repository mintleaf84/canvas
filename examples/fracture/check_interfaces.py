"""Run the same adaptive Cu calculation via the public CANVAS interfaces."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from canvas import EAMPotential, FractureEngine, Structure

HERE = Path(__file__).resolve().parent


def check(model, folder):
    """Use a fresh, isolated MCP root and compare complete numeric outputs."""
    cli = str(Path(sys.executable).with_name("canvas"))
    shutil.copyfile(model, folder / "CuNi.eam.alloy")
    shutil.copyfile(HERE / "../interface/Cu.vasp", folder / "Cu.vasp")
    for suffix in ("in", "json"):
        shutil.copyfile(HERE / f"adaptive.{suffix}", folder / f"adaptive.{suffix}")
    request = json.loads((folder / "adaptive.json").read_text())
    params = request["fracture"].copy()
    params["output_prefix"] = str(folder / "adaptive")
    FractureEngine(
        Structure.from_poscar(folder / "Cu.vasp"), EAMPotential(str(model)), **params
    ).run()
    files = {
        f.name: f.read_bytes()
        for f in folder.glob("adaptive_*")
        if f.suffix in {".json", ".dat", ".extxyz"}
    }
    assert "adaptive_clean_planes.dat" in files
    for kind, cmd in [
        (
            "module-ini",
            [sys.executable, "-m", "canvas.fracture", "--run", "adaptive.in"],
        ),
        (
            "module-json",
            [sys.executable, "-m", "canvas.fracture", "--run", "adaptive.json"],
        ),
        ("cli", [cli, "--run", "adaptive.in"]),
        (
            "mcp",
            [
                cli,
                "--mcp",
                "--root",
                str(folder),
                "--allow-execute",
                "--allow-operation",
                "fracture",
            ],
        ),
    ]:
        for name in files:
            (folder / name).unlink()
        payload = None
        if kind == "mcp":
            calls = [
                dict(
                    id=1, method="initialize", params=dict(protocolVersion="2025-06-18")
                ),
                dict(method="notifications/initialized"),
                dict(
                    id=2,
                    method="tools/call",
                    params=dict(
                        name="execute_request", arguments=dict(request=request)
                    ),
                ),
            ]
            payload = "".join(
                json.dumps(dict(jsonrpc="2.0", **c)) + "\n" for c in calls
            )
        result = subprocess.run(
            cmd,
            cwd=folder,
            input=payload,
            text=True,
            stdout=subprocess.PIPE,
            check=True,
        )
        if payload:
            reply = json.loads(result.stdout.splitlines()[-1])["result"]
            assert not reply["isError"], reply
            print(reply["structuredContent"]["status"])
        for name, expected in files.items():
            assert (folder / name).read_bytes() == expected, (kind, name)
        print(kind, "matches Python import", sorted(files), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        check(args.model.resolve(), Path(tmp).resolve())
