"""Displacement-controlled opening with fixed grips and mobile interiors."""

import numpy as np
from scipy.optimize import minimize

from canvas.core.structure import ExtXYZWriter, write_extxyz
from canvas.relax.solvers import FireSolver
from canvas.surface.builder import subset
from canvas.surface.cleavage import prepare_scan
from canvas.surface.energy import evaluate
from canvas.surface.stress import J_M2


class _Unconverged(RuntimeError):
    """The requested mobile-force tolerance was not reached."""


def _minimize(struct, potential, p, label, *, trial=False, refine=False):
    """Minimize mobile Cartesian components and retain unmasked grip forces."""
    free = struct.selective_mask
    xyz = struct.cartesian_coords.copy()

    def objective(values):
        xyz[free] = values
        struct.cartesian_coords = xyz
        energy, forces, _ = evaluate(potential, struct)
        return energy, -forces[free]

    gradient_tol = p["force_tol"] / np.sqrt(3)
    if refine:
        gradient_tol = min(gradient_tol, 1e-7)
    result = minimize(
        objective,
        xyz[free],
        jac=True,
        method="L-BFGS-B",
        options=dict(
            maxiter=p["max_iters"], ftol=0.0, maxls=50, gtol=gradient_tol
        ),
    )
    xyz[free] = result.x
    struct.cartesian_coords = xyz
    energy, forces, _ = evaluate(potential, struct)
    residual = float(np.linalg.norm(forces * free, axis=1).max())
    # Energy-based termination can precede force convergence near instabilities.
    if residual > p["force_tol"]:
        solver = FireSolver(dt_max=0.2)
        velocity = np.zeros_like(result.x)
        remaining = p["max_iters"] - result.nit
        if trial:
            remaining = min(remaining, 20)
        for _ in range(remaining):
            values, velocity = solver.step(
                xyz[free], velocity, forces[free], max_step_norm=0.1
            )
            xyz[free] = values
            struct.cartesian_coords = xyz
            energy, forces, _ = evaluate(potential, struct)
            residual = float(np.linalg.norm(forces * free, axis=1).max())
            if residual <= p["force_tol"]:
                break
    if residual > p["force_tol"]:
        raise _Unconverged(
            f"{label}: Fmax={residual:.6g} eV/Å exceeds "
            f"{p['force_tol']} after {result.nit + remaining} steps"
        )
    return energy, forces, residual


def _restart(stack, potential, p, label):
    """Resolve nearby minima after a surface restart without moving grips."""
    best = _minimize(stack, potential, p, label, trial=True, refine=True)
    center = stack.cartesian_coords.copy()
    selected = center
    mobile = stack.selective_mask[:, 2]
    for offset in (-0.01, 0.01):
        seed = center.copy()
        seed[mobile, 2] += offset
        stack.cartesian_coords = seed
        try:
            candidate = _minimize(stack, potential, p, label, trial=True, refine=True)
        except _Unconverged:
            continue
        if candidate[0] < best[0] - 1e-8:
            best = candidate
            selected = stack.cartesian_coords.copy()
    stack.cartesian_coords = selected
    return best


def _plane(z, lower, upper, labels):
    """Find the largest empty interval between grips and its bordering atoms."""
    order = np.argsort(z, kind="stable")
    gaps = np.diff(z[order])
    valid = (z[order[:-1]] >= max(z[lower])) & (z[order[1:]] <= min(z[upper]))
    if not valid.any():
        raise ValueError("No interval between the grips")
    i = int(np.argmax(np.where(valid, gaps, -np.inf)))
    left, right = order[i : i + 2]
    return dict(
        gap_a=float(gaps[i]),
        center_a=float((z[left] + z[right]) / 2),
        layers=[int(labels[left]) + 1, int(labels[right]) + 1],
        lower_count=i + 1,
    )


def _advance(stack, potential, p, prefix, groups, upper, shifts, surfaces, events):
    """Rollback failed trials and refine sharp drops before committing frames."""
    adaptive = p["adaptive_step"]
    previous = 0.0
    last_force = None
    pending = list(reversed(shifts.tolist()))
    minimum = min(np.diff(shifts).max(), p["separation_step"]) / 8
    endpoint = pending[0]
    rejected = False
    while pending:
        target = pending.pop()
        start = stack.cartesian_coords.copy()
        step = target - previous
        guess = start.copy()
        guess[groups == 1, 2] += step
        stack.cartesian_coords = guess
        label = f"{prefix} shift {target} Å"
        failed = None
        try:
            state = _minimize(stack, potential, p, label, trial=adaptive)
        except _Unconverged as exc:
            if not adaptive or last_force is None:
                raise
            failed = exc
            state = None
        drop = (
            adaptive
            and state is not None
            and last_force is not None
            and last_force > 0
            and last_force + state[1][upper, 2].sum()
            > max(0.25 * last_force, 10 * p["force_tol"] * len(groups))
        )
        if (
            not rejected
            and (failed or drop)
            and step >= 2 * minimum - 1e-12
            and step > 1e-10
        ):
            stack.cartesian_coords = start
            mid = (target + previous) / 2
            pending.extend([target, mid])
            events.append(
                dict(
                    shift_a=target,
                    action="bisect",
                    next_a=mid,
                    reason=str(failed).split(": ")[-1] if failed else "traction drop",
                )
            )
            continue
        source = "continuation"
        if adaptive and target > 0 and (failed or drop or state[0] > surfaces[1]):
            current = stack.cartesian_coords.copy()
            continuation_ev = state[0] if state else None
            restart = surfaces[0].copy()
            restart[groups == 1, 2] += target
            stack.cartesian_coords = restart
            try:
                other = _restart(stack, potential, p, label)
            except _Unconverged:
                other = None
            if other and (state is None or other[0] < state[0] - 1e-8):
                source = "surfaces"
                state = other
            else:
                stack.cartesian_coords = current
            events.append(
                dict(
                    shift_a=target,
                    action="restart",
                    continuation_ev=continuation_ev,
                    surfaces_ev=other[0] if other else None,
                    selected=source if state else None,
                    reason=(
                        str(failed).split(": ")[-1]
                        if failed
                        else "drop or excess energy"
                    ),
                )
            )
        if state is None:
            stack.cartesian_coords = start
            if target in (0.0, endpoint) or not pending:
                raise failed
            next_target = pending[-1]
            replacement = min(
                next_target, target + 2 * minimum, previous + p["separation_step"]
            )
            if replacement <= target + 1e-12:
                raise failed
            rejected = True
            if replacement < next_target - 1e-10:
                pending.append(replacement)
            events.append(
                dict(
                    shift_a=target,
                    action="replace",
                    next_a=replacement,
                    reason=str(failed).split(": ")[-1],
                )
            )
            continue
        rejected = False
        last_force = float(-state[1][upper, 2].sum())
        previous = target
        yield target, state, source


def relax_scan(host, potential, p, prefix):
    """Advance each block from its last minimum at a prescribed grip shift."""
    stack, _, labels, groups, shifts, gaps, area = prepare_scan(
        host, dict(p, surface_type="cleavage")
    )
    planes = int(labels.max()) + 1
    width = p["fixed_layers"]
    lower = labels < width
    upper = labels >= planes - width
    if width >= min(np.unique(labels[groups == i]).size for i in (0, 1)):
        raise ValueError("Leave at least one internal plane on each side")
    stack.selective_mask[lower | upper] = False
    if not stack.selective_mask[~(lower | upper), 2].all():
        raise ValueError("Release internal z constraints to measure the grip reaction")
    surfaces = stack.cartesian_coords.copy()
    isolated = []
    controls = []
    for side in (0, 1):
        ids = np.flatnonzero(groups == side)
        block = subset(stack, ids, stack.lattice, stack.cartesian_coords[ids])
        energy, _, residual = _minimize(
            block, potential, p, f"{prefix} fragment {side}"
        )
        surfaces[ids] = block.cartesian_coords
        surfaces[ids, :2] = np.where(
            block.selective_mask[:, :2],
            surfaces[ids, :2],
            stack.cartesian_coords[ids, :2],
        )
        isolated.append(energy)
        controls.append(residual)

    scale = J_M2 / area
    energies, tractions, residuals, clearances = [], [], [], []
    events, tracking, accepted, seeds = [], [], [], []
    path = _advance(
        stack,
        potential,
        p,
        prefix,
        groups,
        upper,
        shifts,
        (surfaces, sum(isolated)),
        events,
    )
    with ExtXYZWriter(f"{prefix}_path.extxyz") as writer:
        for j, (shift, (energy, forces, residual), seed) in enumerate(path):
            accepted.append(shift)
            seeds.append(seed)
            tracking.append(_plane(stack.cartesian_coords[:, 2], lower, upper, labels))
            energies.append(energy)
            tractions.append(float(-forces[upper, 2].sum() * 10 * scale))
            residuals.append(residual)
            z = stack.cartesian_coords[:, 2]
            clearances.append(float(z[groups == 1].min() - z[groups == 0].max()))
            writer.write_frame(stack, energy=energy, forces=forces, step=j)
            if shift == 0:
                write_extxyz(f"{prefix}.extxyz", [stack], [energy])

    shifts = np.array(accepted)
    zero = accepted.index(0.0)
    base = energies[zero]
    error = (energies[-1] - sum(isolated)) * scale
    separated = abs(error) <= p["convergence_tol"] and clearances[-1] > 0
    final = tracking[-1]
    actual = stack.cartesian_coords[:, 2] > final["center_a"]
    migrated = not np.array_equal(actual, groups)
    actual_isolated = isolated
    if migrated:
        actual_isolated = []
        for mask in (~actual, actual):
            ids = np.flatnonzero(mask)
            block = subset(stack, ids, stack.lattice, stack.cartesian_coords[ids])
            if stack.selective_mask[ids].any():
                try:
                    value = _minimize(block, potential, p, f"{prefix} actual fragment")[
                        0
                    ]
                except _Unconverged:
                    actual_isolated = None
                    break
            else:
                value = evaluate(potential, block)[0]
            actual_isolated.append(value)
    actual_error = (
        None
        if actual_isolated is None
        else (energies[-1] - sum(actual_isolated)) * scale
    )
    verified = (
        actual_error is not None
        and abs(actual_error) <= p["convergence_tol"]
        and final["gap_a"] > 0
        and abs(tractions[-1]) <= 10 * scale * len(groups) * p["force_tol"]
    )
    peak = zero + int(np.argmax(tractions[zero:]))
    interior = zero < peak < len(shifts) - 1 and tractions[peak] > 0
    status = "OK"
    if p["adaptive_step"]:
        separated = separated and verified and not migrated
    if migrated and verified and interior:
        status = "Separated on a different plane"
    elif clearances[-1] <= 0:
        status = "Original fragments overlap in z at the final shift"
    elif not separated:
        status = (
            "Final separation not verified against the original fragments"
            if p["adaptive_step"]
            else "Final energy differs from the isolated fragments"
        )
    elif not interior:
        status = "Tensile peak not bracketed"
    return dict(
        relax_atoms=True,
        adaptive_step=p["adaptive_step"],
        step_events=events,
        seeds=seeds,
        plane_trace=tracking,
        actual_lower_ids=(np.flatnonzero(~actual) + 1).tolist(),
        actual_isolated_ev=actual_isolated,
        actual_residual_j_m2=actual_error,
        actual_separation_converged=bool(verified),
        actual_work_j_m2=(sum(actual_isolated) - base) * scale if verified else None,
        plane_migrated=bool(migrated) if verified else None,
        fixed_layers=width,
        force_tol=p["force_tol"],
        max_iters=p["max_iters"],
        sheets=planes,
        interfaces=1,
        area_a2=area,
        group_ids=groups.tolist(),
        gaps_a=list(map(float, gaps)),
        isolated_ev=isolated,
        isolated_fmax_ev_a=controls,
        initial_ev=base,
        work_j_m2=(sum(isolated) - base) * scale,
        shift_a=shifts.tolist(),
        energy_ev=energies,
        traction_gpa=tractions,
        change_j_m2=((np.array(energies) - base) * scale).tolist(),
        fmax_ev_a=residuals,
        gap_a=clearances,
        residual_j_m2=error,
        separation_converged=separated,
        sampled_peak_gpa=tractions[peak],
        peak_interior=interior,
        status=status,
        strength_gpa=tractions[peak] if interior and separated else None,
        critical_opening_a=float(shifts[peak]) if interior and separated else None,
        equilibrium_shift_a=None,
        equilibrium_work_j_m2=None,
        uber=None,
    )
