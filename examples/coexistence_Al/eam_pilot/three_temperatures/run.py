"""Run three matched Al preparations within one shared wall-clock budget."""

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
sys.path.insert(0, str(PILOT))
PARENT = HERE.parents[3] / "benchmark/coexistence/eam-al-pilot-20261212"


def pair(temp, out, start):
    """Prepare a slab and start both engines from this exact state."""
    import paired

    case = out / f"{temp}K"
    case.mkdir()
    os.chdir(case)
    with open("pair.log", "w", buffering=1) as log:
        sys.stdout = log
        try:
            cmd = [os.environ["LM"], "-var", "T", str(temp),
                   "-var", "pot", os.environ["POT"],
                   "-var", "parent", str(PARENT / "initial.data"),
                   "-in", str(HERE / "prepare.in"), "-log", "none"]
            with open("prepare.log", "w") as prep:
                subprocess.run(cmd, stdout=prep, stderr=subprocess.STDOUT,
                               timeout=start + 700 - time.time(), check=True)
            paired.main(deadline=start + 735)
        finally:
            sys.stdout = sys.__stdout__
    return temp, time.time() - start


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    out.mkdir(exist_ok=True)
    expected = json.loads((PARENT / "checksums.json").read_text())["initial.data"]
    parent = (PARENT / "initial.data").read_bytes()
    assert hashlib.sha256(parent).hexdigest() == expected
    table = hashlib.sha256(Path(os.environ["POT"]).read_bytes()).hexdigest()
    assert table == json.loads((PARENT / "potential.json").read_text())["Al_mm.eam.fs"]
    start = time.time()
    with (out / "start.unix").open("x") as stream:
        print(start, file=stream)
    with ProcessPoolExecutor(max_workers=3) as workers:
        runs = [workers.submit(pair, t, out, start) for t in (880, 930, 980)]
        for run in runs:
            print(run.result(), flush=True)
