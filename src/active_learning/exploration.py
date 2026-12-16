"""Run fixed-cell MD exploration using the existing CANVAS integrator."""

from pathlib import Path
from tempfile import TemporaryDirectory

from canvas.core.structure import ExtXYZWriter, read_extxyz
from canvas.io.checkpoint import atomic_dump_json
from canvas.md.engine import MDEngine
from canvas.workflow.artifacts import digest_file

from .engine import ActiveLearningEngine, _load_committee


class _StopExploration(Exception):
    """An assessed configuration triggered a configured exploration limit."""


def explore(initial, selection_params, md_params, steps, *, base_dir=None,
            validate_only=False):
    """Run one fixed-cell branch, stopping at high disagreement or close contact.

    The interval is specified by selection_params.frame_stride, in MD steps.
    Committed output contains the monitored trajectory and the selection
    report. The trigger configuration is recorded with its step and reason.
    """
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    if not isinstance(md_params, dict) or md_params.get("ensemble_type") not in (
        "nve", "nvt_langevin"
    ):
        raise ValueError("Exploration requires ensemble_type nve or nvt_langevin")
    if not isinstance(selection_params, dict):
        raise ValueError("selection must be an object")
    if "trajectories" in selection_params:
        raise ValueError("Online exploration produces its own trajectory")
    base = Path.cwd() if base_dir is None else Path(base_dir).resolve()
    initial = (base / Path(initial).expanduser()).resolve()
    initial_hash = digest_file(initial)
    structure = read_extxyz(initial)
    output = (base / Path(selection_params.get("output_dir", "active_learning_selection"))).resolve()
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    if validate_only:
        from canvas.md.schema import sanitize_md_params

        from .schema import _resolve_selection

        _resolve_selection(selection_params, base_dir=base, offline=False)
        sanitize_md_params(md_params)
        return None
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".explore-", dir=output.parent) as work:
        trajectory = Path(work) / "exploration.extxyz"
        trajectory.touch()
        engine = ActiveLearningEngine(dict(selection_params, trajectories=[str(trajectory)]),
                                      base_dir=base)
        p = engine.params
        models, hashes = _load_committee(p)
        md = MDEngine(structure, models[0], dict(md_params, __config_directory__=str(base)))
        integrator = md.integrator
        records, structures, features, seen = [], {}, {}, set()
        sampled_interval = p["frame_stride"]
        # Stored frames are already sampled. Preserve spacing in MD steps.
        final_trajectory = str(output / trajectory.name)
        p["trajectories"] = [final_trajectory]
        reason = "steps_completed"
        with ExtXYZWriter(trajectory) as writer:
            def observe(state):
                step = state.step_count
                snapshot = state.structure.copy()
                snapshot.lattice = state.cell.copy()
                snapshot.cartesian_coords = state.positions.copy()
                snapshot.velocities = state.velocities.copy()
                frame = {"lattice": snapshot.lattice, "positions": snapshot.cartesian_coords,
                         "elements": snapshot.elements, "pbc": snapshot.pbc,
                         "info": {"step": step},
                         "properties": {"selective_mask": snapshot.selective_mask}}
                frame_id = f"trajectory-0000-frame-{step:08d}"
                record, candidate, pairs = engine._assess(models, final_trajectory, step,
                                                          frame_id, frame)
                writer.write_frame(snapshot, step=step, time_fs=state.time_fs)
                engine._record_candidate(record, candidate, pairs, records, structures,
                                         features, seen)
                if record.classification in ("high_uncertainty", "invalid_geometry"):
                    raise _StopExploration(record.classification)

            integrator.attach(observe, interval=sampled_interval)
            try:
                integrator.run(steps)
            except _StopExploration as stop:
                reason = str(stop)
        result = engine._finish(records, structures, features, hashes, (digest_file(trajectory),))
        staged = Path(work) / "result"
        result.save(staged)
        trajectory.rename(staged / trajectory.name)
        atomic_dump_json({"initial_structure": str(initial), "initial_sha256": initial_hash,
                          "requested_steps": steps, "completed_steps": integrator.step_count,
                          "termination_reason": reason, "md_parameters": md_params,
                          "sampling_interval_steps": sampled_interval}, staged / "exploration.json")
        staged.rename(output)
    return output / "selection.json"
