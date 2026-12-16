"""Initialize and restart NEP4 using only native CANVAS frames and Torch."""

import hashlib
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from canvas.potentials import get_potential
from canvas.train.finetune import gradient_epoch
from canvas.train.nep_loss import batch_loss, parameter_groups, report
from canvas.train.snes import SNES


def check_partitions(*splits):
    """Reject repeated ordered geometries across named partitions."""
    seen = set()
    for frames in splits:
        current = set()
        for cell, *_ in frames:
            digest = hashlib.sha256(" ".join(cell.elements).encode())
            for array in (cell.lattice, cell.cartesian_coords):
                digest.update(np.round(array, 10).tobytes())
            current.add(digest.digest())
        if seen.intersection(current):
            raise ValueError("Overlapping NEP train, validation or test frames")
        seen.update(current)


def initialize(engine, target):
    """Create a standard NEP4 seed file using training species only."""
    p = engine.params
    symbols = engine.inspect_extxyz(engine.train_file)["elements"]
    count = len(symbols)
    if not count:
        raise ValueError("No NEP training species")
    radial, angular = (n + 1 for n in p["n_max"])
    degree, four, five = p["l_max"]
    width = radial + angular * (degree + bool(four) + five)
    hidden = p["neurons"]
    rng = np.random.default_rng(engine.random_seed)
    header = [f"nep4 {count} " + " ".join(symbols)]
    for key in ("cutoff", "n_max", "basis_size", "l_max"):
        header.append(key + " " + " ".join(map(str, p[key])))
    header[1] += " 200 100"
    header.append(f"ANN {hidden} 0")
    blocks = []
    for _ in symbols:
        blocks.extend(
            [
                rng.normal(0, 1 / math.sqrt(width), hidden * width),
                rng.uniform(-0.1, 0.1, hidden),
                rng.normal(0, 0.1 / math.sqrt(hidden), hidden),
            ]
        )
    blocks.append([0.0])
    for order, basis in zip(p["n_max"], p["basis_size"]):
        size = (order + 1) * (basis + 1) * count**2
        blocks.append(rng.normal(0, 1 / math.sqrt(basis + 1), size))
    blocks.append(np.ones(width))
    np.savetxt(target, np.concatenate(blocks), header="\n".join(header), comments="")
    return get_potential(
        "nep", model_path=target, device=p["compute_device"],
        tensor_dtype=p["tensor_dtype"],
    )


@torch.no_grad()
def calibrate(model, frames, references=None):
    """Fit training-only descriptor ranges and composition energy offsets."""
    low = torch.full_like(model.scaler, float("inf"))
    high = -low
    fractions, energies = [], []
    maxima = [0, 0]
    for cell, energy, _, _ in frames:
        features, bonds, centers, _, _ = model._descriptors(cell)
        low = torch.minimum(low, features.amin(0))
        high = torch.maximum(high, features.amax(0))
        radii = bonds.norm(dim=1)
        for i, radius in enumerate(model.radii):
            degrees = centers[radii < radius].bincount(minlength=len(cell))
            maxima[i] = max(maxima[i], int(degrees.max()))
        fractions.append(
            [list(cell.elements).count(s) / len(cell) for s in model.types]
        )
        energies.append(energy / len(cell))
    if not torch.isfinite(high - low).all():
        raise ValueError("Non-finite training descriptors")
    # Constant channels carry no measurable range. Avoid amplifying roundoff.
    span = high - low
    scale = torch.maximum(low.abs(), high.abs()).clamp_min(1)
    constant = span <= 1e-10 * scale
    model.scaler.copy_(span.masked_fill(constant, 1.0).reciprocal())
    capacities = [max(base, math.ceil(n * 1.25)) for base, n in zip((100, 50), maxima)]
    model.header[1] = " ".join(model.header[1].split()[:3] + list(map(str, capacities)))
    refs, _, rank, _ = np.linalg.lstsq(fractions, energies, rcond=1e-10)
    if references is not None:
        if set(references) != set(model.types):
            raise ValueError(f"Provide reference_energies for {list(model.types)}")
        refs = np.array([references[s] for s in model.types], dtype=float)
    if not np.isfinite(refs).all():
        raise ValueError("Non-finite elemental energy offsets")
    # Encode the common offset in the shared NEP output bias and species
    # differences in a trainable initially constant hidden unit.
    shared = float(np.mean(refs))
    h = model.hidden
    size = len(refs) * h * (model.width + 2)
    model.parameters_flat[size] = -shared
    ann = model.parameters_flat[:size].view(len(refs), -1)
    if len(refs) > 1:
        # Leave a single-unit network responsive to its descriptors.
        if h > 1:
            ann[:, : model.width] = 0
        ann[:, -2 * h] = -1
        offset = ann.new_tensor(refs - shared) / math.tanh(1)
        if h == 1:
            ann[:, -h] += offset
        else:
            ann[:, -h] = offset
    return dict(
        reference_ev=dict(zip(model.types, refs.tolist())),
        composition_rank=int(rank),
        reference_source=(
            "explicit"
            if references is not None
            else "minimum_norm_underdetermined" if rank < len(refs) else "least_squares"
        ),
        constant_channels=int((span <= 1e-10 * scale).sum()),
    )


def _identity(engine, model):
    """Bind a restart to data content, model and optimization settings."""
    keys = (
        "optimizer_type",
        "batch_size",
        "learning_rate",
        "random_seed",
        "shuffle",
        "compute_stress",
        "energy_weight",
        "forces_weight",
        "stress_weight",
        "weight_decay",
        "clip_grad",
        "early_stopping_patience",
        "population_size",
        "population_batch",
        "initial_sigma",
        "compute_device",
        "energy_key",
        "forces_key",
    )
    identity = {key: engine.params.get(key) for key in keys}
    identity["header"] = model.header
    if model.parameters_flat.dtype != torch.float64:
        identity["tensor_dtype"] = str(model.parameters_flat.dtype)
    for key, default in (
        ("config_weights", {}),
        ("loss_type", "mse"),
        ("lambda_1", 0),
        ("lambda_2", 0),
        ("snes_ranking", "global"),
        ("scheduler", None),
        ("lr_factor", None),
        ("scheduler_patience", None),
        ("reference_energies", None),
    ):
        value = engine.params.get(key, default)
        if value != default:
            identity[key] = value
    for key in ("train_file", "valid_file", "potential_path"):
        path = getattr(engine, key)
        if path:
            with path.open("rb") as stream:
                digest = hashlib.sha256()
                for block in iter(lambda: stream.read(1024**2), b""):
                    digest.update(block)
                identity[key] = digest.hexdigest()
    return identity


def optimize(engine, model, train, valid, loss, optimizer, checkpoint):
    """Run NEP training with atomic restart at each completed epoch."""
    p = engine.params
    evolution = p["optimizer_type"] == "snes"
    if evolution:
        optimizer = SNES(
            model, p["population_size"], p["initial_sigma"], engine.random_seed
        )
    path = engine.output_dir / (checkpoint.stem.removesuffix("_best") + "_restart.pt")
    if path.resolve() in (
        engine.train_file,
        engine.valid_file,
        engine.potential_path,
        p["test_file"],
    ):
        raise ValueError("NEP restart would overwrite an input")
    identity = _identity(engine, model)
    rng = np.random.default_rng(engine.random_seed)
    order = np.arange(len(train))
    history = []
    traces = []
    groups = parameter_groups(model) if p.get("snes_ranking") == "element" else None
    scheduler = None
    if p.get("scheduler") == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            factor=p["lr_factor"],
            patience=p["scheduler_patience"],
            threshold=0.0,
        )
    best_epoch = 0
    best = float("inf")
    if engine.restart_latest:
        if not path.is_file():
            raise FileNotFoundError(f"Missing NEP restart: {path}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("NEP restart data, model or settings changed")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["rng"]
        order[:] = state["order"]
        history = state["history"]
        traces = state.get("traces", [{} for _ in history])
        if scheduler:
            scheduler.load_state_dict(state["scheduler"])
        best_epoch = state["best_epoch"]
        best = history[best_epoch - 1][1]
        best_weights = state["best_weights"].to(model.parameters_flat.device)
        if len(history) - best_epoch >= p["early_stopping_patience"]:
            raise ValueError("This NEP run already reached early stopping")
        if len(history) >= p["total_epochs"]:
            raise ValueError(
                "Increase total_epochs or generations beyond the saved step"
            )
    size = p["batch_size"]
    for epoch in range(len(history) + 1, p["total_epochs"] + 1):
        if p["shuffle"]:
            rng.shuffle(order)
        if evolution:
            batch = (
                order[:size]
                if p["shuffle"]
                else order.take(
                    np.arange(min(size, len(order))) + (epoch - 1) * size, mode="wrap"
                )
            )

            subset = [train[i] for i in batch]

            def objective(candidates):
                return batch_loss(model, subset, p, candidates, groups)

            optimizer.step(model, objective, p["population_batch"])
        elif p["loss_type"] == "mse" and not (p["lambda_1"] or p["lambda_2"]):
            training = gradient_epoch(model, optimizer, train, order, loss, p)
        else:
            model.train()
            total = 0.0
            for first in range(0, len(order), size):
                subset = [train[i] for i in order[first : first + size]]
                optimizer.zero_grad(set_to_none=True)
                value = batch_loss(model, subset, p)
                if not torch.isfinite(value):
                    raise ValueError("Non-finite NEP objective")
                value.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    p.get("clip_grad", float("inf")),
                    error_if_nonfinite=True,
                )
                optimizer.step()
                total += value.item() * len(subset)
            training = total / len(train)
        model.eval()
        _, training_errors = report(model, train, p)
        if evolution:
            # Preserve the original training trace on the selected batch.
            if p["loss_type"] == "mse" and not (
                p["lambda_1"] or p["lambda_2"] or p.get("config_weights")
            ):
                training = sum(loss(frame).item() for frame in subset) / len(subset)
            else:
                training = batch_loss(model, subset, p).item()
        score, validation_errors = report(model, valid, p)
        trace = {"train_" + key: value for key, value in training_errors.items()}
        trace.update(
            {"valid_" + key: value for key, value in validation_errors.items()}
        )
        if scheduler:
            trace["learning_rate"] = optimizer.param_groups[0]["lr"]
            scheduler.step(score)
        traces.append(trace)
        history.append((training, score))
        if score < best:
            best, best_epoch = score, epoch
            best_weights = model.parameters_flat.detach().clone()
        state = dict(
            identity=identity,
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            rng=rng.bit_generator.state,
            order=order.tolist(),
            history=history,
            traces=traces,
            scheduler=scheduler.state_dict() if scheduler else None,
            best_epoch=best_epoch,
            best_weights=best_weights,
        )
        with TemporaryDirectory(dir=path.parent) as folder:
            temp = Path(folder) / path.name
            torch.save(state, temp)
            temp.replace(path)
        if epoch - best_epoch >= p["early_stopping_patience"]:
            break
    with torch.no_grad():
        model.parameters_flat.copy_(best_weights)
    model.eval()
    model.save(checkpoint)
    saved = []
    for frame in valid:
        loss(frame, saved)
    curves = {
        key: np.asarray([row.get(key, float("nan")) for row in traces])
        for key in traces[-1]
    }
    return history, best_epoch, saved, curves
