"""Resume the three archived Al trajectories to a total of 50 ps."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
PARENT = Path(sys.argv[1]).resolve()
ROOT = Path(sys.argv[2]).resolve()
POT = Path(os.environ["POT"]).resolve()
TARGETS = (900, 930, 960)


def resume(target):
    """Keep each continuation separate from the 12 ps archive."""
    branch = f"{target}K"
    case = ROOT / branch
    case.mkdir()
    restart = PARENT / branch / "final.restart"
    args = [os.environ["LM"], "-log", "none", "-var", "pot", str(POT),
            "-var", "restart_file", str(restart), "-in", str(HERE / "continue.in")]
    with (case / "nph.log").open("x") as log:
        subprocess.run(args, cwd=case, stdout=log, stderr=subprocess.STDOUT,
                       check=True)
    elapsed = time.monotonic() - start
    print(target, elapsed, flush=True)
    return elapsed


if __name__ == "__main__":
    checks = json.loads((PARENT / "checksums.json").read_text())
    for t in TARGETS:
        name = f"{t}K/final.restart"
        assert hashlib.sha256((PARENT / name).read_bytes()).hexdigest() == checks[name]
    model = json.loads((PARENT / "static.json").read_text())["potential_sha256"]
    assert hashlib.sha256(POT.read_bytes()).hexdigest() == model["setfl"]
    ROOT.mkdir()
    start = time.monotonic()
    (ROOT / "start.unix").write_text(str(time.time()) + "\n")
    with ThreadPoolExecutor(max_workers=3) as pool:
        times = dict(zip(TARGETS, pool.map(resume, TARGETS)))
    (ROOT / "elapsed.json").write_text(json.dumps(times, indent=2) + "\n")
