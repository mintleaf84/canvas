"""Run a bounded, single-pair LJ pilot with matched CANVAS/LAMMPS starts."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ARCH = HERE.parents[2] / "benchmark/coexistence"
RULES = json.loads((HERE / "protocol.json").read_text())
sys.path.insert(0, str(ARCH))


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def prepare_slab(case, rule, binary):
    """Melt the mobile section while retaining the prescribed solid thickness."""
    from compare_lammps import read_dump, write_data
    from run_pilot import fcc_slab
    from canvas.md.initialization import thermalize_velocities

    slab = fcc_slab("Ar", 5.32, tuple(rule["repeats"]))
    v = thermalize_velocities(slab, rule["temperature_K"], seed=rule["seed"])
    write_data(
        case / "crystal.data", slab.lattice, slab.cartesian_coords, v, slab.masses[0]
    )
    deck = (ARCH / rule["source"] / "prepare.in").read_text()
    old = "variable center equal (zlo+zhi)/2.0"
    assert deck.count(old) == 1
    solid = rule["nominal_solid_cells"]
    repeats = rule["repeats"][2]
    assert solid + rule["nominal_liquid_cells"] == repeats
    center = f"variable center equal zlo+(zhi-zlo)*{solid}.0/{repeats}.0"
    deck = deck.replace(old, center)
    (case / "prepare.in").write_text(deck)
    with (case / "prepare.log").open("w") as log:
        subprocess.run(
            [binary, "-in", "prepare.in", "-log", "none"],
            cwd=case,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    _, cells, data = read_dump(case / "prepared.dump")
    write(
        case / "initial.json",
        dict(
            lattice=cells[0].tolist(),
            positions=data[0, :, :3].tolist(),
            velocities=(data[0, :, 3:] / 1000).tolist(),
        ),
    )


def native(case, rule, stop, *, restart=None):
    import numpy as np
    from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA
    from canvas.io.checkpoint import atomic_dump_json
    from canvas.md.checkpoint import _integrator_state, _restore_integrator
    from canvas.md.npt import IsotropicMTKNPT
    from canvas.potentials.lennard_jones import LennardJonesPotential
    from diagnose_normal_pressure import read_state

    engine = IsotropicMTKNPT(
        read_state(case / "initial.json"),
        LennardJonesPotential(0.01032, 3.405, 8.5125),
        8.0,
        rule["temperature_K"],
        0.0,
        1800.0,
        1800.0,
        cell_mode="normal",
    )
    if restart is not None:
        saved = json.loads(restart.read_text())
        _restore_integrator(engine, saved["integrator"])
        assert engine.step_count == saved["step"]
    target = rule["production_steps"]
    frames, cells, bath, times = [], [], [], []
    path = case / "canvas-blocks"
    path.mkdir()

    def observe(state):
        frames.append(np.column_stack((state.positions, state.velocities)))
        cells.append(state.cell.copy())
        bath.append(
            [
                state.get_temperature(),
                state.get_pressure_tensor_ev_ang3()[2, 2]
                * EV_PER_ANGSTROM_CUBED_TO_GPA,
            ]
        )
        times.append(state.time_fs / 1000)

    engine.attach(observe, RULES["frame_stride"])
    while engine.step_count < target and time.time() < stop:
        engine.run(min(25, target - engine.step_count))
        if (
            engine.step_count % 125 == 0
            or engine.step_count == target
            or time.time() >= stop
        ):
            tmp = path / "writing.npz"
            np.savez(tmp, time_ps=times, trajectory=frames, cells=cells, thermo=bath)
            tmp.replace(path / f"step-{engine.step_count:06d}.npz")
            frames.clear()
            cells.clear()
            bath.clear()
            times.clear()
            print(engine.step_count, flush=True)
    atomic_dump_json(
        {"step": engine.step_count, "integrator": _integrator_state(engine)},
        case / "canvas-restart.json",
    )
    return engine.step_count


def worker(opts):
    import numpy as np
    from diagnose_normal_pressure import external, read_state

    rule = RULES[opts.case]
    p = opts.out / f"{rule['temperature_K']}K"
    if opts.stage == "prepare":
        prepare_slab(p, rule, opts.lammps)
        return
    slab = read_state(p / "initial.json")
    assert np.all(slab.masses == RULES["pair"]["mass_u"])
    start = time.time()
    if opts.stage == "canvas":
        steps = native(p, rule, opts.stop)
    else:
        steps = rule["production_steps"]
        bath, cells, data = external(
            str(opts.lammps),
            slab,
            p / "lammps",
            "npt",
            8.0,
            steps,
            25,
            thermostat_fs=1800.0,
            temperature_k=rule["temperature_K"],
        )
        np.savez(
            p / "lammps.npz",
            time_ps=np.arange(len(cells)) * 0.2,
            cells=cells,
            trajectory=data,
            thermo=bath[:, :2],
        )
    write(
        p / f"{opts.stage}-receipt.json",
        dict(
            steps=steps,
            start_unix=start,
            end_unix=time.time(),
            initial_sha256=sha256((p / "initial.json").read_bytes()).hexdigest(),
        ),
    )


def launch(opts):
    out = opts.out
    if (out / "clock.json").exists():
        raise FileExistsError("Use a new output directory for each pilot.")
    for temp in (70, 79):
        (out / f"{temp}K").mkdir(parents=True, exist_ok=True)
    prepare = {key: RULES[key].get("prepare", key == "hot") for key in ("cold", "hot")}
    for key, required in prepare.items():
        if not required:
            rule = RULES[key]
            source = ARCH / rule["source"] / "initial.json"
            digest = rule.get("prepared_sha256")
            if digest and sha256(source.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Prepared state differs from the protocol: {source}")
            shutil.copyfile(source, out / f"{rule['temperature_K']}K/initial.json")
    write(out / "protocol.json", RULES)
    start = time.time()
    stop = start + RULES["md_stop_s"]
    write(
        out / "clock.json",
        dict(
            start_unix=start,
            md_stop_unix=stop,
            deadline_unix=start + RULES["wall_budget_s"],
        ),
    )
    jobs, results = {}, {}

    def submit(case, stage):
        log = (out / f"{case}-{stage}.log").open("w")
        try:
            jobs[case, stage] = subprocess.Popen(
                [
                    sys.executable,
                    __file__,
                    "--out",
                    str(out),
                    "--lammps",
                    str(opts.lammps),
                    "--case",
                    case,
                    "--stage",
                    stage,
                    "--stop",
                    str(stop),
                    *(["--case-plan", str(opts.case_plan)] if opts.case_plan else []),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            log.close()

    try:
        for case, required in prepare.items():
            for stage in (("prepare",) if required else ("canvas", "lammps")):
                submit(case, stage)
        while jobs:
            for key, process in list(jobs.items()):
                rc = process.poll()
                if rc is None and time.time() >= stop + 7:
                    os.killpg(process.pid, signal.SIGKILL)
                    rc = process.wait()
                if rc is not None:
                    results["-".join(key)] = rc
                    del jobs[key]
                    if key[1] == "prepare" and rc == 0 and time.time() < stop:
                        submit(key[0], "canvas")
                        submit(key[0], "lammps")
            time.sleep(0.4)
    finally:
        for process in jobs.values():
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
        write(
            out / "md-status.json",
            dict(results=results, end_unix=time.time(), elapsed_s=time.time() - start),
        )
    if len(results) != 4 + sum(prepare.values()) or any(results.values()):
        raise RuntimeError(f"One or more pilot jobs stopped early. Check {out}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lammps", type=Path, required=True)
    parser.add_argument("--case", choices=("cold", "hot"))
    parser.add_argument("--stage", choices=("prepare", "canvas", "lammps"))
    parser.add_argument("--stop", type=float)
    parser.add_argument("--case-plan", type=Path,
                        help="Override the cold and hot benchmark cases.")
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.lammps = args.lammps.resolve(strict=True)
    if args.case_plan:
        args.case_plan = args.case_plan.resolve(strict=True)
        plan = json.loads(args.case_plan.read_text())
        for key in ("cold", "hot"):
            RULES[key].update(plan[key])
    worker(args) if args.stage else launch(args)
