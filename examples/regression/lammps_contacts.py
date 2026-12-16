"""Independent fixed-box reference for CuNi.eam.alloy cutoff minima."""

import ctypes

from canvas.core.neighborlist import half_neighbors
import numpy as np
from scipy.optimize import minimize


def _gather(lmp, field):
    """Collect coordinates or forces ordered by the original one-based IDs."""
    data = lmp.gather_atoms(field, 1, 3)
    return np.ctypeslib.as_array(data).reshape(-1, 3).copy()


def _peak(force):
    return float(np.linalg.norm(force, axis=1).max())


def _polish(evaluate, xyz, box, slab, cutoff, tol):
    """Use periodic image IDs and constrained SLSQP with LAMMPS forces only."""
    i, j, shifts, _, radius = half_neighbors(xyz, box, (True, True, not slab), cutoff + 1e-5)
    i,j,shifts,radius = np.r_[i,j],np.r_[j,i],np.vstack([shifts,-shifts]),np.tile(radius,2)
    near = (i < j) & (abs(radius - cutoff) < 1e-5)
    if not near.any():
        return None
    _, ids = np.unique(np.c_[i[near], j[near]], axis=0, return_index=True)
    i, j, shifts = (v[near][ids] for v in (i, j, shifts))
    assert np.unique([i, j]).size == 2 * len(i)
    active = np.ones_like(xyz, dtype=bool)
    if slab:
        active[:, :2] = False

    def positions(values):
        coords = xyz.copy()
        coords[active] = values
        return coords

    # SLSQP starts with an identity Hessian. Scale the objective by
    # 10 eV to condition the ionic steps and remove the large total offset.
    reference = evaluate(xyz)[0]

    def objective(values):
        energy, force = evaluate(positions(values))
        return (energy - reference) / 10.0, -force[active] / 10.0

    def constraints(values):
        pos = positions(values)
        delta = pos[j] - pos[i] + shifts @ box
        return (delta**2).sum(axis=1) - (cutoff - 1e-9) ** 2

    def jacobian(values):
        pos = positions(values)
        delta = pos[j] - pos[i] + shifts @ box
        matrix = np.zeros((len(i), *pos.shape))
        matrix[np.arange(len(i)), i] = -2 * delta
        matrix[np.arange(len(i)), j] = 2 * delta
        return matrix[:, active]

    result = minimize(
        objective,
        xyz[active],
        jac=True,
        method="SLSQP",
        constraints=dict(type="eq", fun=constraints, jac=jacobian),
        options=dict(ftol=1e-12, maxiter=500),
    )
    if not result.success:
        raise RuntimeError(f"LAMMPS constrained refinement: {result.message}")
    if abs(constraints(result.x)).max() > 1e-9:
        raise RuntimeError("LAMMPS contact distance exceeded the equality tolerance")
    basis = jacobian(result.x)
    basis /= np.linalg.norm(basis, axis=1, keepdims=True)
    point = positions(result.x)
    slopes = []
    residuals = []
    for sign in (-1, 1):
        displaced = result.x + sign * 1e-7 * basis.sum(axis=0)
        _, forces = evaluate(positions(displaced))
        normal = basis @ forces[active]
        slopes.append(normal / np.sqrt(2.0))
        tangent = np.zeros_like(point)
        tangent[active] = forces[active] - normal @ basis
        residuals.append(_peak(tangent))
    if max(residuals) > tol or min(slopes[0]) <= 0 or max(slopes[1]) >= 0:
        return None
    energy, forces = evaluate(point)
    return dict(
        status="cutoff_stationary",
        energy_ev=energy,
        raw_fmax_ev_a=_peak(forces),
        tangent_fmax_ev_a=max(residuals),
        force_converged=_peak(forces) <= tol,
        inside_ev_a=slopes[0].tolist(),
        outside_ev_a=slopes[1].tolist(),
        slsqp_steps=int(result.nit),
        slsqp_message=result.message,
        contact_ids=(np.c_[i, j] + 1).tolist(),
        positions_a=point.tolist(),
    )


def relaxed_reference(lmp, model, xyz, box, slab, tol):
    """Continue stalled CG and FIRE minima without reading any CANVAS result."""
    with model.open() as stream:
        for _ in range(4):
            next(stream)
        cutoff = float(next(stream).split()[4])
    bounds = np.diag(box)
    periodic = np.array([True, True, not slab])

    def evaluate(coords):
        data = np.array(coords, dtype=np.float64, order="C", copy=True)
        data[:, periodic] %= bounds[periodic]
        pointer = data.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        lmp.scatter_atoms("x", 1, 3, pointer)
        lmp.command("run 0 post no")
        assert int(lmp.get_natoms()) == len(data)
        return lmp.get_thermo("pe"), _gather(lmp, "f")

    def objective(values):
        energy, force = evaluate(values.reshape(-1, 3))
        return energy, -force.ravel()

    def capture(method):
        return dict(
            method=method,
            energy_ev=lmp.get_thermo("pe"),
            raw_fmax_ev_a=_peak(_gather(lmp, "f")),
            positions_a=_gather(lmp, "x").tolist(),
        )

    starts = [capture("cg")]
    if starts[0]["raw_fmax_ev_a"] < tol:
        return dict(**starts[0], status="force_converged", force_converged=True)
    if not slab:
        evaluate(xyz)
        lmp.commands_string(
            "min_style fire\ntimestep 0.0002\nminimize 0 1e-7 3000 45000"
        )
        starts.append(capture("fire"))
        lmp.command("timestep 0.001")

    valid = []
    for record in starts:
        coords = np.array(record["positions_a"])
        # The unconstrained GB may still slide into a smooth minimum.
        if not slab:
            result = minimize(
                objective,
                coords.ravel(),
                jac=True,
                method="L-BFGS-B",
                options=dict(maxiter=500, gtol=1e-7, maxls=50, ftol=0.0),
            )
            coords = result.x.reshape(-1, 3)
        energy, force = evaluate(coords)
        record.update(restart_ev=energy, restart_fmax_ev_a=_peak(force))
        if _peak(force) < tol:
            candidate = dict(
                status="force_converged",
                force_converged=True,
                raw_fmax_ev_a=_peak(force),
                energy_ev=energy,
                positions_a=coords.tolist(),
            )
        else:
            candidate = _polish(evaluate, coords, box, slab, cutoff, tol)
        record["accepted"] = bool(
            candidate and candidate["energy_ev"] <= record["energy_ev"] + 1e-10
        )
        if record["accepted"]:
            candidate["method"] = record["method"]
            valid.append(candidate)
            record["checked_ev"] = candidate["energy_ev"]
    if not valid:
        raise RuntimeError("No stationary LAMMPS result after cutoff checks")
    best = min(valid, key=lambda r: r["energy_ev"])
    if best["energy_ev"] > min(r["restart_ev"] for r in starts) + 1e-9:
        raise RuntimeError("Unresolved lower-energy LAMMPS restart")
    return dict(best, attempts=starts)
