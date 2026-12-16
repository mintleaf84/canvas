"""Prepare one mixed Al slab and branch into three adiabatic runs."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
POT = Path(os.environ["POT"]).resolve()
LMP = Path(os.environ["LM"]).resolve()
ROOT = Path(sys.argv[1]).resolve()
SHA = "6c9b9351a06ee7986ac54266485f5bc759c1f82f1fba5cfc860ad97caba163b5"


def run(temp):
    """Reserve time for writing restarts and offline checks."""
    name = "nph" if temp else "prepare"
    case = ROOT
    args = [str(LMP), "-log", "none", "-var", "pot", str(POT)]
    if temp:
        case = ROOT / f"{temp}K"
        case.mkdir()
        seconds = int(start + 750 - time.monotonic())
        if seconds < 5:
            raise TimeoutError("Insufficient time to release the slab")
        args.extend(["-var", "limit", str(seconds), "-var", "T", str(temp)])
    args.extend(["-in", str(HERE / (name + ".in"))])
    with (case / (name + ".log")).open("x") as log:
        subprocess.run(args, cwd=case, stdout=log, stderr=subprocess.STDOUT,
                       timeout=start + 780 - time.monotonic(), check=True)
    elapsed = time.monotonic() - start
    print(name, temp, elapsed, flush=True)
    return elapsed


if __name__ == "__main__":
    assert hashlib.sha256(POT.read_bytes()).hexdigest() == SHA
    ROOT.mkdir()
    start = time.monotonic()
    (ROOT / "start.unix").write_text(str(time.time()) + "\n")
    times = {"preparation_s": run(None)}
    targets = (900, 930, 960)
    with ThreadPoolExecutor(max_workers=3) as pool:
        times.update(dict(zip(targets, pool.map(run, targets))))
    (ROOT / "elapsed.json").write_text(json.dumps(times, indent=2) + "\n")
