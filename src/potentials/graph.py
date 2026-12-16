"""Build directed periodic graphs in checkpoint species order."""

import numpy as np
import torch

from canvas.core.neighborlist import directed_neighbors


def atomic_graph(structures, model, head):
    """Batch disconnected cells, retaining opposite images and periodic loops."""
    param = next(model.parameters())
    species = {int(z): i for i, z in enumerate(model.atomic_numbers.tolist())}
    ptr = [0]
    edges, offsets, shifts, types = [], [], [], []
    for cell in structures:
        xyz = cell.cartesian_coords
        try:
            types.extend(species[int(z)] for z in cell.atomic_numbers)
        except KeyError as error:
            raise ValueError(f"Unsupported atomic number {error.args[0]}") from error
        src, dst, offset, _ = directed_neighbors(cell, float(model.r_max))
        edges.append(np.array([src, dst]) + ptr[-1])
        offsets.append(offset)
        shifts.append(offset @ cell.lattice)
        ptr.append(ptr[-1] + len(xyz))

    def indices(values):
        return torch.as_tensor(values, dtype=torch.long, device=param.device)

    return dict(
        positions=param.new_tensor(
            np.vstack([s.cartesian_coords for s in structures])
        ).requires_grad_(),
        node_attrs=torch.nn.functional.one_hot(indices(types), len(species)).to(
            param.dtype
        ),
        ptr=indices(ptr),
        batch=indices(np.repeat(np.arange(len(structures)), np.diff(ptr))),
        edge_index=indices(np.hstack(edges)),
        unit_shifts=param.new_tensor(np.vstack(offsets)),
        shifts=param.new_tensor(np.vstack(shifts)),
        cell=param.new_tensor(np.vstack([s.lattice for s in structures])),
        pbc=torch.as_tensor(
            np.array([s.pbc for s in structures]), device=param.device, dtype=torch.bool
        ),
        head=indices([head] * len(structures)),
    )
