"""Native MACE training on CANVAS ExtXYZ frames."""

import ast
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from e3nn import o3
from e3nn.util.jit import compile as compile_model

from canvas.constants import ATOMIC_NUMBER_MAP
from canvas.core.neighborlist import half_neighbors
from canvas.potentials.graph import atomic_graph
from canvas.potentials.mace_core.modules import blocks, models
from canvas.potentials.mace_loader import load_model, precision
from canvas.train.dataset import file_hash
from canvas.train.finetune import _TrainingFrames, gradient_epoch
from canvas.train.result import TrainResult


class _Species:
    """Validate the training and validation basis before inference."""

    def __init__(self, numbers):
        self.numbers = set(numbers)

    def validate_structure(self, cell):
        if not self.numbers.issuperset(cell.atomic_numbers):
            raise ValueError("Species outside the training basis")


def _references(setting, numbers, frames):
    """Map atomic references to the actual graph basis."""
    if setting == "average":
        counts = [
            [list(cell.atomic_numbers).count(z) for z in numbers] for cell, *_ in frames
        ]
        values = np.linalg.lstsq(counts, [f[1] for f in frames], rcond=None)[0]
    else:
        if isinstance(setting, str):
            setting = (
                json.loads(Path(setting).read_text())
                if setting.endswith(".json")
                else ast.literal_eval(setting)
            )
        refs = {
            int(ATOMIC_NUMBER_MAP.get(key, key)): float(v) for key, v in setting.items()
        }
        if not set(numbers) <= refs.keys():
            raise ValueError("Missing atomic reference energies")
        values = np.array([refs[z] for z in numbers])
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite reference energies")
    return values


def _network(engine, numbers, frames):
    """Construct ScaleShiftMACE or retain the foundation architecture and basis."""
    p = engine.params
    if engine.is_finetune:
        model = load_model(engine.potential_path)
        if isinstance(model, torch.jit.ScriptModule):
            raise ValueError("Use the trainable .model for fine-tuning")
        heads = list(getattr(model, "heads", ["Default"]))
        head = p.get("foundation_head") or (heads[0] if len(heads) == 1 else None)
        if head not in heads:
            raise ValueError(f"Specify foundation_head from {heads}")
        basis = model.atomic_numbers.tolist()
        if not set(numbers) <= set(basis):
            raise ValueError("Foundation model lacks training species")
        index = heads.index(head)
        if p.get("E0s") not in (None, "foundation"):
            refs = _references(p["E0s"], numbers, frames)
            table = model.atomic_energies_fn.atomic_energies.reshape(len(heads), -1)
            table[index, [basis.index(z) for z in numbers]] = table.new_tensor(refs)
        model.canvas_head = head
        p["dataset_type"] = head
        return model.requires_grad_(True), index

    cutoff = p["cutoff_radius"]
    bonds = atoms = 0
    for cell, *_ in frames:
        bonds += 2 * len(
            half_neighbors(cell.cartesian_coords, cell.lattice, cell.pbc, cutoff)[0]
        )
        atoms += len(cell)
    if not bonds:
        raise ValueError("No neighbors inside the training cutoff")
    width = p["channel_width"]
    degree = p["max_harmonic_l"]
    hidden = o3.Irreps([(width, (l, (-1) ** l)) for l in range(degree + 1)])
    net = models.ScaleShiftMACE(
        r_max=cutoff,
        num_bessel=p.get("num_radial_basis", 8),
        radial_type=p.get("radial_type", "bessel"),
        num_polynomial_cutoff=5,
        max_ell=max(3, degree),
        interaction_cls=blocks.RealAgnosticResidualInteractionBlock,
        interaction_cls_first=blocks.RealAgnosticInteractionBlock,
        num_interactions=p["interaction_layers"],
        num_elements=len(numbers),
        hidden_irreps=hidden,
        MLP_irreps=o3.Irreps("16x0e"),
        atomic_energies=_references(p["E0s"], numbers, frames)[None, :],
        avg_num_neighbors=bonds / atoms,
        atomic_numbers=numbers,
        correlation=p["correlation_order"],
        gate=torch.nn.functional.silu,
        atomic_inter_scale=1.0,
        atomic_inter_shift=0.0,
        heads=[p.get("dataset_type") or "Default"],
        use_reduced_cg=False,
    )
    return net, 0


def _objective(model, head, p):
    """Return the weighted per-frame objective in CANVAS units."""
    stress = p["compute_stress"]
    weights = [
        p["energy_weight"],
        p["forces_weight"],
        p["stress_weight"] if stress else 0,
    ]
    if not np.isfinite(weights).all() or min(weights) < 0 or not max(weights):
        raise ValueError("Require finite nonnegative weights and a positive objective")

    def loss(frame):
        cell, energy, forces, sigma = frame
        if stress and not any(cell.pbc):
            raise ValueError("Stress requires a periodic cell")
        out = model(
            atomic_graph([cell], model, head),
            training=model.training,
            compute_force=True,
            compute_stress=stress,
        )
        residuals = [
            (out["energy"][0] - energy) / len(cell),
            out["forces"] - out["forces"].new_tensor(forces),
        ]
        if stress:
            residuals.append(out["stress"][0] - out["stress"].new_tensor(sigma))
        value = sum(w * r.square().mean() for w, r in zip(weights, residuals))
        if not torch.isfinite(value):
            raise ValueError("Nonfinite MACE objective")
        return value

    return loss


def _identity(engine):
    """Allow extending epochs while binding restart to inputs and fit controls."""
    p = engine.params
    paths = [engine.train_file, engine.valid_file, engine.potential_path]
    if str(p.get("E0s")).endswith(".json"):
        paths.append(Path(p["E0s"]))
    keys = """foundation_head reference_energies random_seed batch_size shuffle
        learning_rate optimizer_type weight_decay amsgrad ema ema_decay scheduler
        lr_factor scheduler_patience clip_grad config_weights energy_weight forces_weight
        stress_weight compute_stress energy_key forces_key tensor_dtype cutoff_radius
        channel_width max_harmonic_l interaction_layers correlation_order num_radial_basis
        radial_type eval_interval dataset_type""".split()
    return (
        [file_hash(path).hex() for path in paths if path],
        {k: p.get(k) for k in keys},
    )


def _fit(engine, model, head, frames, valid, restart, identity):
    """Resume optimizer, shuffle order and best validation state together."""
    p = engine.params
    cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}.get(
        p["optimizer_type"]
    )
    schedule_free = p["optimizer_type"] == "schedulefree"
    if schedule_free:
        from schedulefree import AdamWScheduleFree

        cls = AdamWScheduleFree
    if not cls:
        raise ValueError("Expected adam, adamw or schedulefree")
    kwargs = {} if schedule_free else {"amsgrad": p.get("amsgrad", False)}
    optimizer = cls(
        model.parameters(),
        lr=p["learning_rate"],
        weight_decay=p.get("weight_decay", 0.0),
        **kwargs,
    )
    scheduler = None
    if p.get("scheduler"):
        if p["scheduler"].lower() not in ("plateau", "reducelronplateau"):
            raise ValueError("Use scheduler=plateau")
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            factor=p.get("lr_factor", 0.8),
            patience=p.get("scheduler_patience", 5),
        )
    ema = deepcopy(model).eval() if p.get("ema") else None
    loss = _objective(model, head, p)
    evaluate = _objective(ema, head, p) if ema is not None else loss
    rng = np.random.default_rng(engine.random_seed)
    order = np.arange(len(frames))
    history = []
    best = float("inf")
    best_epoch = 0
    if engine.restart_latest:
        state = torch.load(restart, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("MACE restart inputs or settings changed")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scheduler:
            scheduler.load_state_dict(state["scheduler"])
        if ema is not None:
            ema.load_state_dict(state["ema"])
        rng.bit_generator.state = state["rng"]
        order = np.array(state["order"])
        history, best_epoch, best_model = (
            state["history"],
            state["epoch"],
            state["best"],
        )
        best = history[best_epoch - 1][1]
        if len(history) > p["total_epochs"]:
            raise ValueError("Increase total_epochs to resume")
    for epoch in range(len(history) + 1, p["total_epochs"] + 1):
        if p["shuffle"]:
            rng.shuffle(order)
        if schedule_free:
            optimizer.train()
        training = gradient_epoch(model, optimizer, frames, order, loss, p)
        if schedule_free:
            optimizer.eval()
        model.eval()
        if ema is not None:
            with torch.no_grad():
                for avg, param in zip(ema.parameters(), model.parameters()):
                    avg.lerp_(param, 1 - p.get("ema_decay", 0.99))
        if epoch % p.get("eval_interval", 1) and epoch != p["total_epochs"]:
            history.append((training, float("nan")))
            continue
        score = sum(evaluate(frame).item() for frame in valid) / len(valid)
        history.append((training, score))
        if scheduler:
            scheduler.step(score)
        if score < best:
            best, best_epoch = score, epoch
            best_model = deepcopy((ema if ema is not None else model).state_dict())
        if _identity(engine) != identity:
            raise ValueError("MACE training inputs changed")
        with TemporaryDirectory(dir=restart.parent) as tmp:
            path = Path(tmp) / restart.name
            torch.save(
                dict(
                    identity=identity,
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict() if scheduler else None,
                    ema=ema.state_dict() if ema is not None else None,
                    history=history,
                    epoch=best_epoch,
                    best=best_model,
                    rng=rng.bit_generator.state,
                    order=order.tolist(),
                ),
                path,
            )
            path.replace(restart)
        if epoch - best_epoch >= p["early_stopping_patience"]:
            break
    model.load_state_dict(best_model)
    return np.array(history), best_epoch


def train(engine):
    """Fit and verify a deployable model alongside its trainable checkpoint."""
    p = engine.params
    if not engine.valid_file or engine.train_file.samefile(engine.valid_file):
        raise ValueError("MACE requires separate training and validation sets")
    if not 0 <= p.get("ema_decay", 0.99) < 1 or not 0 < p["learning_rate"] < float(
        "inf"
    ):
        raise ValueError("Invalid EMA decay or learning rate")
    if (
        min(
            p.get("eval_interval", 1),
            p["batch_size"],
            p["total_epochs"],
            p["early_stopping_patience"],
        )
        < 1
    ):
        raise ValueError("Batch size, epochs and patience must be positive")
    name = engine.output_prefix + "_mace"
    eager, compiled, restart = [
        engine.output_dir / (name + s)
        for s in (".model", "_compiled.model", "_restart.pt")
    ]
    for path in (eager, compiled, restart):
        if path.resolve() in (
            engine.potential_path,
            engine.train_file,
            engine.valid_file,
            p.get("test_file"),
        ):
            raise ValueError("Training output would overwrite an input")
    numbers = sorted(
        ATOMIC_NUMBER_MAP[s]
        for s in engine.inspect_extxyz(engine.train_file)["elements"]
    )

    def samples(path):
        frames = _TrainingFrames(engine, _Species(numbers), path)
        return frames if p["streaming"] else list(frames)

    with torch.random.fork_rng(devices=[]), precision(
        getattr(torch, p["tensor_dtype"])
    ):
        torch.random.default_generator.manual_seed(engine.random_seed)
        inputs = _identity(engine)[0]
        frames, valid = samples(engine.train_file), samples(engine.valid_file)
        model, head = _network(engine, numbers, frames)
        model.to(device=p["compute_device"], dtype=torch.get_default_dtype())
        identity = _identity(engine)
        if inputs != identity[0]:
            raise ValueError("Training inputs changed during initialization")
        history, best_epoch = _fit(
            engine, model, head, frames, valid, restart, identity
        )
        with TemporaryDirectory(dir=engine.output_dir) as tmp:
            model.cpu().eval()
            # e3nn can cache a non-picklable ScriptFunction on this layer.
            # Save the equivalent importable kernel before compiling the model.
            for layer in model.modules():
                if isinstance(layer, o3.SphericalHarmonics) and isinstance(
                    getattr(layer, "sph_func", None), torch.jit.ScriptFunction
                ):
                    from e3nn.o3._spherical_harmonics import _spherical_harmonics

                    layer.sph_func = _spherical_harmonics
            torch.save(model, Path(tmp) / eager.name)
            staged = Path(tmp) / compiled.name
            torch.jit.save(compile_model(model), str(staged))
            parity, metrics = engine._evaluate_model_accuracy(staged)
            if _identity(engine) != identity:
                raise ValueError("Training inputs changed during validation")
            (Path(tmp) / eager.name).replace(eager)
            staged.replace(compiled)
    return TrainResult(
        epochs=np.arange(1, len(history) + 1),
        train_loss=history[:, 0],
        valid_loss=history[:, 1],
        loss_components={},
        parity_data=parity,
        metrics=metrics,
        deployed_model_path=compiled,
        is_finetune=engine.is_finetune,
        base_model_path=engine.potential_path,
        total_time=0.0,
        metadata=dict(
            potential_type="mace",
            trainable_model_path=str(eager),
            best_epoch=best_epoch,
            foundation_head=p.get("foundation_head"),
            r_max=float(model.r_max),
            **{
                k: p[k]
                for k in (
                    "compute_device",
                    "tensor_dtype",
                    "batch_size",
                    "learning_rate",
                )
            },
        ),
    )
