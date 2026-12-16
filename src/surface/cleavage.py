"""Rigid separation of layered structures with a nonperiodic normal."""

import numpy as np

from canvas.constants import EV_AMU_ANG2_TO_THZ, EV_PER_ANGSTROM_CUBED_TO_GPA
from canvas.gsfe.layers import LayerAnalyzer
from canvas.surface.builder import subset
from canvas.surface.energy import evaluate
from canvas.surface.stress import J_M2


def prepare_scan(host, p):
    """Prepare an open slab, fixed layer membership and the signed shift grid."""
    cell = host.lattice.copy()
    if not all(host.pbc[:2]) or np.max(abs(cell[:2, 2])) > 1e-8 or cell[2, 2] <= 0:
        raise ValueError(
            "Layer planes must be parallel to xy with positive cell height"
        )
    if host.pbc[2] and np.linalg.norm(cell[2, :2]) > 1e-8:
        raise ValueError("Periodic stacks require the third vector along z")
    layers = LayerAnalyzer(host, z_gap_threshold=p["layer_gap"])
    n = layers.total_layers
    if n < 2:
        raise ValueError(
            "Need at least two sheets. Check layer_gap and the input stack"
        )
    xyz = host.cartesian_coords.copy()
    xyz[:, 2] = layers._normal_positions(host)
    labels = layers.atom_layer_ids
    mode = p["surface_type"]
    split = p["split_after"] or n // 2
    if split >= n or (p["split_after"] and mode != "cleavage"):
        raise ValueError(
            "split_after applies to a cut strictly inside a cleavage stack"
        )
    if mode == "exfoliation":
        split = n - 1
    groups = labels if mode == "binding" else (labels >= split).astype(int)
    interfaces = int(groups.max())
    gaps = [
        xyz[groups == i + 1, 2].min() - xyz[groups == i, 2].max()
        for i in range(interfaces)
    ]
    lo, hi = p["separation_range"]
    if lo + min(gaps) <= 0 or not lo <= 0 < hi:
        raise ValueError("Scan must include zero, positive shifts and no overlap")
    steps = int(np.ceil((hi - lo) / p["separation_step"]))
    shifts = np.unique(np.round(np.r_[np.linspace(lo, hi, steps + 1), 0.0], 12))
    if len(shifts) < 3:
        raise ValueError("Use a finer separation_step")
    cell[2] = [0, 0, np.ptp(xyz[:, 2]) + hi * interfaces + p["vacuum"]]
    xyz[:, 2] += p["vacuum"] / 2 - xyz[:, 2].min()
    stack = subset(host, np.arange(len(groups)), cell, xyz)
    area = float(np.linalg.norm(np.cross(*cell[:2])))
    return stack, xyz, labels, groups, shifts, gaps, area


def separate(host, potential, p):
    """Separate two blocks, the top sheet, or every sheet at fixed registry."""
    stack, xyz, labels, groups, shifts, gaps, area = prepare_scan(host, p)
    n = int(labels.max()) + 1
    cell = stack.lattice
    interfaces = len(gaps)
    isolated = []
    for i in range(interfaces + 1):
        ids = np.flatnonzero(groups == i)
        block = subset(host, ids, cell, xyz[ids])
        isolated.append(evaluate(potential, block)[0])
    energies = []
    tractions = []
    for shift in shifts:
        stack.cartesian_coords = xyz + np.outer(groups, [0.0, 0.0, shift])
        energy, forces, _ = evaluate(potential, stack)
        energies.append(energy)
        derivative = -groups @ forces[:, 2]
        tractions.append(
            float(derivative * EV_PER_ANGSTROM_CUBED_TO_GPA / (area * interfaces))
        )
    base = energies[list(shifts).index(0)]
    scale = J_M2 / (area * interfaces)
    row = dict(
        sheets=n,
        interfaces=interfaces,
        area_a2=area,
        group_ids=groups.tolist(),
        gaps_a=list(map(float, gaps)),
        isolated_ev=isolated,
        initial_ev=base,
        work_j_m2=(sum(isolated) - base) * scale,
        shift_a=shifts.tolist(),
        energy_ev=energies,
        change_j_m2=((np.array(energies) - base) * scale).tolist(),
        traction_gpa=tractions,
        residual_j_m2=(energies[-1] - sum(isolated)) * scale,
        separation_converged=abs(energies[-1] - sum(isolated)) * scale
        <= p["convergence_tol"],
    )
    i = int(np.argmin(energies))
    peak = i + int(np.argmax(tractions[i:]))
    row["sampled_peak_gpa"] = tractions[peak]
    row["peak_interior"] = bool(i < peak < len(shifts) - 1)
    row["minimum_interior"] = bool(0 < i < len(shifts) - 1)
    if row["minimum_interior"]:
        # A local three-point fit has curvature 2a in eV per Angstrom squared.
        local = slice(i - 1, i + 2)
        a, b, _ = np.polyfit(
            shifts[local] - shifts[i], np.array(energies)[local] - energies[i], 2
        )
        if a > 0:
            optimum = float(shifts[i] - b / (2 * a))
            row["equilibrium_gaps_a"] = [float(g + optimum) for g in gaps]
            if interfaces == 1:
                masses = [stack.masses[groups == j].sum() for j in (0, 1)]
                row["breathing_thz"] = float(
                    EV_AMU_ANG2_TO_THZ * np.sqrt(2 * a * sum(1 / m for m in masses))
                )
    stack.cartesian_coords = xyz
    return stack, row
