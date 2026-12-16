"""Extract DXA lines, endpoint connectivity and frame-local statistics."""

import numpy as np

from canvas.md.trajectory import _iter_extxyz_frames


def _network(cell, positions, pbc, lattice):
    """Keep DXA vertices unwrapped and distinguish cyclic lines from junctions."""
    try:
        from ovito.data import DataCollection
        from ovito.modifiers import DislocationAnalysisModifier as DXA
    except ImportError as exc:
        raise ImportError("DXA requires the optional OVITO Python package.") from exc

    data = DataCollection()
    data.create_cell(np.column_stack([cell.T, np.zeros(3)]), pbc=tuple(pbc))
    data.create_particles().create_property("Position", data=positions)
    data.apply(DXA(input_crystal_structure=getattr(DXA.Lattice, lattice)))
    network = data.dislocations
    if not hasattr(network, "find_nodes"):
        raise RuntimeError("DXA network extraction requires OVITO >= 3.10.2.")
    lines = []
    for line in network.lines:
        lines.append({
            "id": int(line.id),
            "length_a": float(line.length),
            "burgers_crystal": np.asarray(line.true_burgers_vector).tolist(),
            "burgers_spatial_a": np.asarray(line.spatial_burgers_vector).tolist(),
            "points_a": np.asarray(line.points).tolist(),
            "loop": bool(line.is_loop),
            "periodic_line": bool(line.is_infinite_line),
        })
    nodes = []
    for node in network.find_nodes():
        arms = sorted(
            (int(arm.line.id), "head" if arm.is_head else "tail")
            for arm in node.arms()
        )
        nodes.append([[line_id, end] for line_id, end in arms])
    nodes.sort()
    prefix = "DislocationAnalysis.length."
    families = {
        key[len(prefix):]: float(value)
        for key, value in data.attributes.items() if key.startswith(prefix)
    }
    length = sum((line["length_a"] for line in lines), 0.0)
    volume = abs(float(np.linalg.det(cell)))
    return dict(
        lattice=lattice,
        line_count=len(lines),
        total_length_a=length,
        volume_a3=volume,
        density_m2=length * 1e20 / volume if all(pbc) else None,
        family_lengths_a=families,
        junction_count=sum(len(node) >= 3 for node in nodes),
        lines=lines,
        nodes=nodes,
    )


def extract_networks(structure, lattice, trajectory):
    """Analyze the input snapshot and optional separate ExtXYZ frame series."""
    return _extract_series(structure, lattice, trajectory, True)


def _extract_series(structure, lattice, trajectory, keep_geometry):
    """Stream input coordinates and optionally discard per-frame line geometry."""
    result = _network(
        structure.lattice, structure.cartesian_coords, structure.pbc, lattice
    )
    if trajectory is None:
        return result
    frames = []
    properties = None
    for record in _iter_extxyz_frames(trajectory):
        xyz, cell, elements, pbc, _, index, time, vel, force, header = record
        if not frames:
            if sorted(elements) != sorted(structure.elements) or not np.array_equal(
                pbc, structure.pbc
            ):
                raise ValueError("DXA trajectory must match input composition and PBC.")
            properties = (vel is not None, force is not None)
        if "Lattice" not in header:
            raise ValueError("DXA requires Lattice in every ExtXYZ frame.")
        if properties != (vel is not None, force is not None):
            raise ValueError("Inconsistent trajectory velocity or force fields.")
        for vector in (vel, force):
            if vector is not None and (
                vector.shape != xyz.shape or not np.isfinite(vector).all()
            ):
                raise ValueError("Invalid trajectory velocity or force array.")
        if time is not None and not np.isfinite(time):
            raise ValueError("DXA trajectory time must be finite.")
        frame = _network(cell, xyz, pbc, lattice)
        if not keep_geometry:
            del frame["lines"], frame["nodes"]
        frame.update(frame=index, time=time)
        frames.append(frame)
    if not frames:
        raise ValueError("No trajectory frames selected.")
    result["frames"] = frames
    return result
