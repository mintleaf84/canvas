"""NEP minibatch errors, validation statistics and species-specific ranking."""

import math

import torch


def parameter_groups(model):
    """Map each flat coefficient to its central species or the shared bias."""
    count = len(model.types)
    species = torch.arange(count, device=model.parameters_flat.device)
    ann = species.repeat_interleave(model.hidden * (model.width + 2))
    blocks = sum((n + 1) * (k + 1) for n, k in zip(model.orders, model.basis))
    pairs = species.repeat_interleave(count).repeat(blocks)
    return torch.cat((ann, species.new_tensor([count]), pairs))


def penalty(parameters, settings):
    """Return mean absolute and RMS costs with a finite zero subgradient."""
    value = settings["lambda_1"] * parameters.abs().mean(-1)
    return value + settings["lambda_2"] * torch.linalg.vector_norm(
        parameters, dim=-1
    ) / math.sqrt(parameters.shape[-1])


def _root(value):
    """Avoid the infinite derivative of sqrt at an exact fit."""
    zero = value == 0
    return value.masked_fill(zero, 1).sqrt().masked_fill(zero, 0)


def errors(model, frame, stress, candidates=None):
    """Collect per-frame squared residuals and sample counts."""
    cell, energy, forces, sigma = frame
    if candidates is None:
        e, f, s = model(cell)
    else:
        e, f, s = model.population(cell, candidates)
    n = len(cell)
    terms = [
        ((e - energy) / n).square(),
        (f - f.new_tensor(forces)).square().mean((-2, -1)),
    ]
    if stress:
        diff = s - s.new_tensor(sigma)
        voigt = diff[..., [0, 1, 2, 0, 1, 2], [0, 1, 2, 1, 2, 0]]
        terms.extend(
            [
                diff.square().mean((-2, -1)),
                (voigt * (cell.volume / n)).square().mean(-1),
            ]
        )
    return torch.stack(terms, -1)


def reduce_errors(values, sizes, p):
    """Aggregate per-frame energy and virial, and per-component force."""
    means = values.mean(0)
    force = (values[..., 1] * sizes).sum(0) / sizes.sum()
    if p["loss_type"] == "rmse":
        objective = p["energy_weight"] * _root(means[..., 0]) + p[
            "forces_weight"
        ] * _root(force)
        if p["compute_stress"]:
            objective = objective + p["stress_weight"] * _root(means[..., 3])
    else:
        objective = (
            p["energy_weight"] * means[..., 0] + p["forces_weight"] * means[..., 1]
        )
        if p["compute_stress"]:
            objective = objective + p["stress_weight"] * means[..., 2]
    return objective, means, force


def batch_loss(model, frames, p, candidates=None, groups=None):
    """Score a common set of frames for one model or a population chunk."""
    values = torch.stack(
        [errors(model, frame, p["compute_stress"], candidates) for frame in frames]
    )
    if p.get("config_weights"):
        from canvas.train.dataset import frame_weight

        weights = values.new_tensor([frame_weight(f[0], p) for f in frames])
        values = values * weights.reshape(len(frames), *([1] * (values.ndim - 1)))
    sizes = values.new_tensor([len(frame[0]) for frame in frames])
    sizes = sizes.reshape(len(frames), *([1] * (values.ndim - 2)))
    parameters = model.parameters_flat if candidates is None else candidates
    regularize = p["lambda_1"] or p["lambda_2"]
    score = reduce_errors(values, sizes, p)[0]
    if regularize:
        score = score + penalty(parameters, p)
    if groups is None:
        return score
    scores = []
    for symbol, index in model.types.items():
        present = [i for i, frame in enumerate(frames) if symbol in frame[0].elements]
        if not present:
            scores.append(torch.zeros_like(score))
            continue
        local = reduce_errors(values[present], sizes[present], p)[0]
        if regularize:
            local = local + penalty(parameters[:, groups == index], p)
        scores.append(local)
    return torch.stack([*scores, score], 1)


def report(model, frames, p):
    """Evaluate frozen weights without accumulating parameter gradients."""
    values = torch.stack(
        [errors(model, frame, p["compute_stress"]).detach() for frame in frames]
    )
    if not torch.isfinite(values).all():
        raise ValueError("Non-finite NEP prediction errors")
    sizes = values.new_tensor([len(frame[0]) for frame in frames])
    score, means, force = reduce_errors(values, sizes, p)
    metrics = dict(
        energy_meV_atom=1000 * math.sqrt(means[0]), force_eV_A=math.sqrt(force)
    )
    if p["compute_stress"]:
        metrics["stress_GPa"] = 160.21766208 * math.sqrt(means[2])
    return score.item(), metrics
