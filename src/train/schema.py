"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.train.schema
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & ARCHITECTURAL SPECIFICATIONS:
================================================================================
1. Autonomous Discovery Metadata:
   - Exports TASK_NAME and TASK_DESCRIPTION for dynamic CLI catalog reflection.

2. Canonical Two-Word Parameter Conventions & Precondition Contracts:
   - Standardizes on train_file, valid_file, auto_split, valid_fraction, random_seed,
     resume_calc, total_epochs, batch_size, learning_rate, compute_stress, etc.
   - Categorizes parameters into 5 logical ML domains with explicit activation
     conditions ('Active only when ...') directly in descriptions.

3. Neural Network Interatomic Potential Training & Fine-Tuning:
   - Multi-task loss balancing across per-atom energy, Cartesian forces, and virial stresses.
   - Equivariant graph representations (spherical harmonics degree max_L, message-passing layers).
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from canvas.io.schema import (
    ParamSpec,
    specs_to_aliases,
    specs_to_defaults,
)

# Autonomous discovery metadata for dynamic CLI catalog reflection
TASK_NAME: str = "train"
TASK_ALIASES = ('training', 'finetune', 'fine_tune')
TASK_DESCRIPTION: str = "Neural network interatomic potential fine-tuning & training"

# ==============================================================================
# Canonical ParamSpec Registry for Neural Network Training (SSOT)
# ==============================================================================

TRAIN_SPECS: List[ParamSpec] = [
    # --------------------------------------------------------------------------
    # Category 1: Dataset Partitioning & Checkpoint Restart
    # --------------------------------------------------------------------------
    ParamSpec(
        name="output_prefix",
        default="canvas",
        type=str,
        aliases=("prefix",),
        section="TRAIN",
        category="1. Dataset Partitioning & Checkpoint Restart",
        description="Prefix prepended to trained checkpoint models and training logs.",
        is_path=False,
    ),
    ParamSpec(
        name="train_file",
        default="dataset.extxyz",
        type=str,
        aliases=("input_structure", "structure"),
        section="TRAIN",
        category="1. Dataset Partitioning & Checkpoint Restart",
        description="Path to target training Extended XYZ dataset file.",
        is_path=True,
    ),
    ParamSpec(
        name="valid_file",
        default="none",
        type=str,
        section="TRAIN",
        category="1. Dataset Partitioning & Checkpoint Restart",
        description="Explicit validation dataset (leave 'none' to enable auto_split).",
        is_path=True,
    ),
    ParamSpec(
        name="auto_split",
        default=True,
        type=bool,
        section="TRAIN",
        category="1. Dataset Partitioning & Checkpoint Restart",
        description="Automatically partition train_file into training and validation sets. [Active when valid_file='none'].",
    ),
    ParamSpec(
        name="valid_fraction",
        default=0.15,
        type=float,
        aliases=("split_ratio",),
        section="TRAIN",
        category="1. Dataset Partitioning & Checkpoint Restart",
        description="Fraction of dataset reserved for validation (0.0 < f < 1.0). [Active only when auto_split=True].",
    ),
    ParamSpec(
        name="random_seed",
        default=42,
        type=int,
        aliases=("seed",),
        section="TRAIN",
        category="1. Dataset Partitioning & Checkpoint Restart",
        description="Pseudo-random number generator seed for reproducible dataset partitioning.",
    ),
    ParamSpec(
        name="resume_calc",
        default=False,
        type=bool,
        aliases=("restart_latest", "restart", "resume"),
        section="TRAIN",
        category="1. Dataset Partitioning & Checkpoint Restart",
        description="Resume interrupted training from the latest checkpoint model.",
    ),

    # --------------------------------------------------------------------------
    # Category 2: Optimization Schedules & Hyperparameters
    # --------------------------------------------------------------------------
    ParamSpec(
        name="total_epochs",
        default=120,
        type=int,
        aliases=("max_num_epochs", "epochs"),
        section="TRAIN",
        category="2. Optimization Schedules & Hyperparameters",
        description="Maximum optimization epochs for neural network potential training.",
    ),
    ParamSpec(
        name="batch_size",
        default=8,
        type=int,
        section="TRAIN",
        category="2. Optimization Schedules & Hyperparameters",
        description="Mini-batch size per optimization step.",
    ),
    ParamSpec(
        name="learning_rate",
        default=0.005,
        type=float,
        aliases=("lr",),
        section="TRAIN",
        category="2. Optimization Schedules & Hyperparameters",
        description="Peak initial learning rate for the optimizer.",
    ),
    ParamSpec(
        name="optimizer_type",
        default="adamw",
        type=str,
        choices=["adam", "adamw", "schedulefree", "snes"],
        aliases=("optimizer",),
        section="TRAIN",
        category="2. Optimization Schedules & Hyperparameters",
        description="Stochastic optimization algorithm (AdamW, Adam, schedulefree or NEP SNES).",
    ),
    ParamSpec(
        name="early_stopping_patience",
        default=25,
        type=int,
        aliases=("patience",),
        section="TRAIN",
        category="2. Optimization Schedules & Hyperparameters",
        description="Early stopping tolerance epochs on validation loss plateaus.",
    ),

    # --------------------------------------------------------------------------
    # Category 3: Multi-Task Loss Balancing Weights
    # --------------------------------------------------------------------------
    ParamSpec(
        name="energy_weight",
        default=10.0,
        type=float,
        section="TRAIN",
        category="3. Multi-Task Loss Balancing Weights",
        description="Objective loss weight for per-atom energy residuals.",
    ),
    ParamSpec(
        name="forces_weight",
        default=200.0,
        type=float,
        section="TRAIN",
        category="3. Multi-Task Loss Balancing Weights",
        description="Objective loss weight for Cartesian force residuals.",
    ),
    ParamSpec(
        name="compute_stress",
        default=False,
        type=bool,
        section="TRAIN",
        category="3. Multi-Task Loss Balancing Weights",
        description="Evaluate and fit Cauchy/virial stress tensors (False for isolated molecules).",
    ),
    ParamSpec(
        name="stress_weight",
        default=10.0,
        type=float,
        section="TRAIN",
        category="3. Multi-Task Loss Balancing Weights",
        description="Objective loss weight for virial stress residuals. [Active only when compute_stress=True].",
    ),

    # --------------------------------------------------------------------------
    # Category 4: Equivariant Graph Representation Geometry
    # --------------------------------------------------------------------------
    ParamSpec(
        name="cutoff_radius",
        default=5.0,
        type=float,
        aliases=("r_max", "rcut"),
        section="TRAIN",
        category="4. Equivariant Graph Representation",
        description="Spatial graph atomic neighborhood cutoff radius in Angstroms.",
    ),
    ParamSpec(
        name="interaction_layers",
        default=2,
        type=int,
        aliases=("num_interactions", "layers"),
        section="TRAIN",
        category="4. Equivariant Graph Representation",
        description="Number of equivariant message passing interaction layers.",
    ),
    ParamSpec(
        name="channel_width",
        default=64,
        type=int,
        aliases=("num_channels", "channels"),
        section="TRAIN",
        category="4. Equivariant Graph Representation",
        description="Hidden equivariant node and edge feature channel width.",
    ),
    ParamSpec(
        name="max_harmonic_l",
        default=1,
        type=int,
        choices=[0, 1, 2],
        aliases=("max_L",),
        section="TRAIN",
        category="4. Equivariant Graph Representation",
        description="Maximum spherical harmonic tensor degree (1: vectors, 2: quadrupole).",
    ),
    ParamSpec(
        name="correlation_order",
        default=2,
        type=int,
        choices=[2, 3],
        aliases=("correlation",),
        section="TRAIN",
        category="4. Equivariant Graph Representation",
        description="Body-order expansion correlation (2: three-body, 3: four-body).",
    ),
]

# Additional public controls consumed by the existing engine.
TRAIN_SPECS.extend([
    ParamSpec(
        name='output_dir', default='./train_output', type=str,
        section='TRAIN', description='Training output directory.',
        is_path=True,
    ),
    ParamSpec(
        name='shuffle', default=True, type=bool,
        section='TRAIN', description='Shuffle dataset frames before splitting.',
    ),
    ParamSpec(
        name='energy_key', default=None, type=str,
        section='TRAIN',
        description='Optional energy property name; null uses automatic detection.',
    ),
    ParamSpec(
        name='forces_key', default=None, type=str,
        section='TRAIN',
        description='Optional force property name; null uses automatic detection.',
    ),
    ParamSpec(
        name='reference_energies', default=None, type=str,
        section='TRAIN',
        description=(
            'MACE isolated-atom energies (e.g. average or a dictionary string); '
            'required for MACE scratch training. Fine-tuning defaults to foundation E0s '
            'when the training data do not supply isolated-atom references.'
        ),
        aliases=('E0s',),
    ),
    ParamSpec(
        name='foundation_head', default=None, type=str,
        section='TRAIN', description='Source head for a multihead MACE foundation model.',
    ),
    ParamSpec(
        name='ema', default=False, type=bool,
        section='TRAIN', description='Enable exponential moving averages.',
    ),
    ParamSpec(
        name='ema_decay', default=None, type=float,
        section='TRAIN', description='Optional exponential moving-average decay.',
    ),
    ParamSpec(
        name='amsgrad', default=False, type=bool,
        section='TRAIN', description='Enable AMSGrad optimization.',
    ),
    ParamSpec(
        name='weight_decay', default=None, type=float,
        section='TRAIN', description='Optional MACE weight decay setting.',
    ),
    ParamSpec(
        name='scheduler', default=None, type=str,
        section='TRAIN', description='Optional MACE scheduler setting.',
    ),
    ParamSpec(
        name='lr_factor', default=None, type=float,
        section='TRAIN', description='Optional MACE lr factor setting.',
    ),
    ParamSpec(
        name='scheduler_patience', default=None, type=int,
        section='TRAIN', description='Optional MACE scheduler patience setting.',
    ),
    ParamSpec(
        name='eval_interval', default=None, type=int,
        section='TRAIN', description='Optional MACE eval interval setting.',
    ),
    ParamSpec(
        name='clip_grad', default=None, type=float,
        section='TRAIN', description='Optional MACE clip grad setting.',
    ),
    ParamSpec(
        name='huber_delta', default=None, type=float,
        section='TRAIN', description='Optional MACE huber delta setting.',
    ),
    ParamSpec(
        name='valid_batch_size', default=None, type=int,
        section='TRAIN', description='Optional MACE valid batch size setting.',
    ),
    ParamSpec(
        name='radial_type', default=None, type=str,
        section='TRAIN', description='Optional MACE radial type setting.',
    ),
    ParamSpec(
        name='num_radial_basis', default=None, type=int,
        section='TRAIN', description='Optional MACE num radial basis setting.',
    ),
])

NEP_ARCHITECTURE = {
    "cutoff": ([6.0, 4.0], "Radial and angular cutoff radii in angstrom."),
    "n_max": ([4, 4], "Highest radial and angular descriptor orders."),
    "basis_size": ([8, 8], "Highest radial and angular basis orders."),
    "l_max": ([4, 2, 1], "Angular degree, four-body and five-body flags."),
    "neurons": (50, "Number of hidden units per element."),
}
TRAIN_SPECS.extend(
    ParamSpec(key, None, type(default), section="TRAIN", description=description)
    for key, (default, description) in NEP_ARCHITECTURE.items()
)
TRAIN_SPECS.extend([
    ParamSpec("test_file", None, str, is_path=True, section="TRAIN",
              description="Independent test set evaluated after model selection."),
    ParamSpec("loss_type", None, str, section="TRAIN",
              description="NEP objective, mse (default) or rmse (virial per atom)."),
    ParamSpec("snes_ranking", None, str, section="TRAIN",
              description="SNES ranking, global (default) or element."),
    ParamSpec("lambda_1", None, float, section="TRAIN",
              description="NEP mean absolute parameter penalty."),
    ParamSpec("lambda_2", None, float, section="TRAIN",
              description="NEP RMS parameter penalty."),
    ParamSpec("population_batch", None, int, section="TRAIN",
              description="Maximum number of simultaneous SNES candidates (default 4)."),
    ParamSpec("population_size", None, int, section="TRAIN",
              description="SNES candidates per generation (default 50)."),
    ParamSpec("generations", None, int, section="TRAIN",
              description="Total SNES updates, equivalent to total_epochs."),
    ParamSpec("initial_sigma", None, float, section="TRAIN",
              description="Initial SNES parameter deviation (default 0.05)."),
])


def _resolve_nep(params, fine):
    """Validate architecture and evolution settings before allocating tensors."""
    for name in ("lambda_1", "lambda_2"):
        value = params.get(name)
        if value is None:
            value = 0.0
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
        params[name] = float(value)
    if params.get("loss_type") is None:
        params["loss_type"] = "mse"
    if params["loss_type"] not in ("mse", "rmse"):
        raise ValueError("NEP loss_type must be mse or rmse")
    if params.get("snes_ranking") is not None and params["optimizer_type"] != "snes":
        raise ValueError("snes_ranking requires SNES")
    if params["optimizer_type"] == "snes":
        if params.get("snes_ranking") is None:
            params["snes_ranking"] = "global"
        if params["snes_ranking"] not in ("global", "element"):
            raise ValueError("snes_ranking must be global or element")
    if params.get("scheduler") is not None:
        if params["scheduler"] != "plateau" or params["optimizer_type"] == "snes":
            raise ValueError("NEP scheduler=plateau requires Adam or AdamW")
        params.setdefault("lr_factor", 0.5)
        params.setdefault("scheduler_patience", 5)
        if not 0 < params["lr_factor"] < 1 or params["scheduler_patience"] < 0:
            raise ValueError("Require 0 < lr_factor < 1 and scheduler_patience >= 0")
    elif "lr_factor" in params or "scheduler_patience" in params:
        raise ValueError("Use scheduler=plateau with learning-rate controls")
    _resolve_references(params, fine)


def _resolve_test(params):
    """Keep test data separate from optimization and generated partitions."""
    if params.get("test_file") not in (None, "none", ""):
        test = Path(params["test_file"]).expanduser().resolve()
        if not test.is_file():
            raise FileNotFoundError(f"Missing test set: {test}")
        if any(test.samefile(f) for f in (params["train_file"],params["valid_file"]) if f):
            raise ValueError("Use an independent test_file")
        prefix = params["output_prefix"]
        for suffix in ("dataset_train.extxyz", "dataset_valid.extxyz",
                       "dataset_partition.json"):
            name = f"{prefix}_{suffix}" if prefix else suffix
            if params["auto_split"] and test == (params["output_dir"]/name).resolve():
                raise ValueError("test_file conflicts with the training partition")
        params["test_file"] = test
    else:
        params["test_file"] = None


def _resolve_references(params, fine):
    """Check NEP initialization and architecture."""
    if params.get("reference_energies") is not None:
        if fine:
            raise ValueError("NEP reference_energies are for scratch training only")
        refs = params["reference_energies"]
        if isinstance(refs, str):
            try:
                refs = ast.literal_eval(refs)
            except (ValueError, SyntaxError) as exc:
                raise ValueError("Expected an element-to-energy dictionary") from exc
        if not isinstance(refs, dict) or not refs or not all(
            type(v) in (float, int) and math.isfinite(v) for v in refs.values()
        ):
            raise ValueError("Supply finite element reference energies in eV")
        params["reference_energies"] = refs
    for key, (default, _) in NEP_ARCHITECTURE.items():
        if params.get(key) is not None and fine:
            raise ValueError(f"{key} is defined by the NEP checkpoint")
        if params.get(key) is None:
            params[key] = default
        value = params[key]
        if key == "neurons":
            if type(value) is not int or value < 1:
                raise ValueError("neurons must be a positive integer")
        elif not isinstance(value, (list, tuple)) or len(value) != len(default):
            raise ValueError(f"{key} requires {len(default)} numbers")
        elif key == "cutoff":
            if not all(type(v) in (float, int) and math.isfinite(v) and v > 0
                       for v in value) or value[0] < value[1]:
                raise ValueError("Require radial cutoff >= angular cutoff > 0")
        elif not all(type(v) is int and v >= 0 for v in value):
            raise ValueError(f"{key} requires nonnegative integers")
    degree, four, five = params["l_max"]
    if not (1 <= degree <= 8 and four in (0, 2) and five in (0, 1)):
        raise ValueError("l_max requires degree 1..8, then 0/2 and 0/1")
    if params["optimizer_type"] == "snes":
        if params.get("generations") is not None:
            if type(params["generations"]) is not int or params["generations"] < 1:
                raise ValueError("generations must be a positive integer")
            params["total_epochs"] = params["generations"]
        if params.get("population_batch") is None:
            params["population_batch"] = 4
        if type(params["population_batch"]) is not int or params["population_batch"] < 1:
            raise ValueError("population_batch must be a positive integer")
        if params.get("population_size") is None:
            params["population_size"] = 50
        if params.get("initial_sigma") is None:
            params["initial_sigma"] = 0.05
        if type(params["population_size"]) is not int or params["population_size"] < 2:
            raise ValueError("SNES requires population_size >= 2")
        if not 0 < params["initial_sigma"] <= 1:
            raise ValueError("SNES requires 0 < initial_sigma <= 1")
        if params.get("clip_grad") is not None or params.get("weight_decay") is not None:
            raise ValueError("SNES does not use clip_grad or weight_decay")
    elif any(params.get(k) is not None for k in
             ("population_size", "generations", "initial_sigma", "population_batch")):
        raise ValueError("SNES settings require optimizer_type=snes")


TRAIN_SPECS.extend(
    ParamSpec(key, default, type(default), section="TRAIN", description=desc)
    for key, default, desc in (
        ("ensemble_size", 1, "Independent seeds sharing one fixed dataset split."),
        ("geometry_cache_mb", 64, "Memory budget for native NEP geometry arrays."),
        ("check_dataset", False, "Scan labels, distances and species coverage."),
        ("check_duplicates", False, "Reject repeated ordered or permuted geometries."),
        ("min_distance", 0.0, "Reject closer pairs in angstrom, zero disables."),
        ("max_force", 0.0, "Maximum atomic force norm in eV/Å, zero disables."),
        ("split_method", "legacy", "legacy, random, stratified or trajectory."),
        ("test_fraction", 0.0, "Fraction reserved for independent testing."),
        ("config_weights", {}, "Training multipliers keyed by ExtXYZ config_type."),
        ("streaming", False, "Index native training frames on disk."),
    )
)

SPECS: List[ParamSpec] = TRAIN_SPECS

DEFAULT_TRAIN_PARAMS: Dict[str, Any] = specs_to_defaults(TRAIN_SPECS)
TRAIN_ALIASES: Dict[str, str] = specs_to_aliases(TRAIN_SPECS)
_SPEC_MAP: Dict[str, ParamSpec] = {spec.name: spec for spec in TRAIN_SPECS}


def resolve_train_params(raw_params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Sanitizes, validates, and completes training configuration parameters.
    """
    params = {
        TRAIN_ALIASES.get(str(key).lower(), key): value
        for key, value in raw_params.items()
    }
    for key in ('energy_key', 'forces_key', 'ema_decay', 'weight_decay',
                'scheduler', 'lr_factor', 'scheduler_patience', 'eval_interval',
                'clip_grad', 'huber_delta', 'valid_batch_size', 'radial_type',
                'num_radial_basis'):
        if params.get(key) is None:
            params.pop(key, None)

    # 1. Potential Architecture & Task Mode
    potential_type = str(params.get("potential_type", "mace")).strip().lower()
    params["potential_type"] = potential_type

    from canvas.potentials.ml import ML_TYPES

    raw_pot_path = params.get("potential_path")
    if potential_type in ML_TYPES and not raw_pot_path:
        raw_pot_path = params.get("potential_file")
        if potential_type != "nep" and raw_pot_path in (None, "", "mace_model.model"):
            raise ValueError(f"{potential_type} requires a local fine-tuning checkpoint")
    is_finetune = False
    resolved_pot_path = None

    if raw_pot_path not in (None, "", "none", "None", "null", False):
        p_path = Path(raw_pot_path).expanduser().resolve()
        if not p_path.is_file():
            raise FileNotFoundError(
                f"[Train Schema] Foundation model checkpoint specified for fine-tuning "
                f"was not found at: '{p_path}'"
            )
        resolved_pot_path = p_path
        is_finetune = True

    params["potential_path"] = resolved_pot_path
    params["is_finetune"] = is_finetune
    head = params.get("foundation_head")
    if head is not None:
        if not is_finetune or not isinstance(head, str) or not head.strip():
            raise ValueError("foundation_head requires a foundation model and a nonempty head name")
        params["foundation_head"] = head.strip()
    energies = params.get('reference_energies')
    if potential_type != "nep" and not is_finetune and energies is None:
        raise ValueError(
            'reference_energies (legacy E0s) is required for scratch training'
        )
    if energies is not None:
        params['E0s'] = energies

    # 2. Input Dataset Resolution
    raw_input = params.get("input_structure", None) or params.get("train_file", None)
    if not raw_input:
        raise ValueError(
            "[Train Schema] Missing mandatory training dataset. Please specify "
            "'input_structure' or 'train_file' pointing to an .extxyz dataset."
        )

    train_file = Path(raw_input).expanduser().resolve()
    if not train_file.is_file():
        raise FileNotFoundError(
            f"[Train Schema] Training dataset not found at: '{train_file}'"
        )
    params["train_file"] = train_file

    raw_valid = params.get("valid_file", None)
    if raw_valid not in (None, "", "none", "None"):
        valid_file = Path(raw_valid).expanduser().resolve()
        if not valid_file.is_file():
            raise FileNotFoundError(
                f"[Train Schema] Validation dataset not found at: '{valid_file}'"
            )
        params["valid_file"] = valid_file
        params["auto_split"] = False
    else:
        params["valid_file"] = None
        params["auto_split"] = bool(params.get("auto_split", True))

    valid_fraction = float(params.get("valid_fraction", params.get("split_ratio", 0.15)))
    if not (0.0 < valid_fraction < 1.0):
        valid_fraction = 0.15
    params["valid_fraction"] = valid_fraction
    cache = params.setdefault("geometry_cache_mb", 64)
    if type(cache) is not int or cache < 0 or (potential_type != "nep" and cache != 64):
        raise ValueError("geometry_cache_mb requires a nonnegative NEP cache size")
    size = params.setdefault("ensemble_size", 1)
    if type(size) is not int or size < 1:
        raise ValueError("ensemble_size must be a positive integer")
    if size > 1 and potential_type != "nep":
        raise ValueError("Seed ensembles require NEP scratch training. Use explicit "
                         "checkpoints for inference or the MACE committee workflow.")
    if size > 1 and is_finetune:
        raise ValueError("Independent initialization requires NEP scratch training")
    for key in ("check_dataset", "check_duplicates", "min_distance", "max_force",
                "split_method", "test_fraction", "config_weights", "streaming"):
        params.setdefault(key, DEFAULT_TRAIN_PARAMS[key])
    for key in ("min_distance", "max_force", "test_fraction"):
        if not math.isfinite(params[key]) or params[key] < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if params["split_method"] not in ("legacy", "random", "stratified", "trajectory"):
        raise ValueError("Use legacy, random, stratified or trajectory split_method")
    if params["test_fraction"]:
        if params.get("test_file") not in (None, "none", "") or (
            params["test_fraction"] + valid_fraction >= 1
        ):
            raise ValueError("test_fraction requires no test_file and a training share")
        if params["split_method"] == "legacy":
            params["split_method"] = "random"
    if params["split_method"] != "legacy":
        if not 0 < float(raw_params.get("valid_fraction", valid_fraction)) < 1:
            raise ValueError("Require 0 < valid_fraction < 1")
        params["check_duplicates"] = True
    if params["split_method"] != "legacy" and not params["auto_split"]:
        raise ValueError("Custom split_method needs auto_split and no valid_file")
    weights = params["config_weights"]
    if not isinstance(weights, dict) or any(
        type(v) not in (int, float) or not 0 < v < math.inf for v in weights.values()
    ):
        raise ValueError("Provide config_weights as a mapping of positive numbers")
    params["shuffle"] = bool(params.get("shuffle", True))
    params["random_seed"] = int(params.get("random_seed", params.get("seed", 42)))

    # Checkpoint restart configuration
    params["resume_calc"] = bool(
        params.get(
            "resume_calc",
            params.get("restart_latest", params.get("restart", params.get("resume", False))),
        )
    )

    # 3. Hardware Acceleration & Numerical Precision
    device = str(params.get("compute_device", params.get("device", "cpu"))).strip().lower()
    if device in ("gpu", "cuda:0"):
        device = "cuda"
    params["compute_device"] = device

    from canvas.potentials.precision import resolve_dtype

    default = "float32" if potential_type == "mace" else "auto"
    params["tensor_dtype"] = resolve_dtype(
        params.get("tensor_dtype", params.get("dtype", "auto")), default
    )

    params["output_prefix"] = str(params.get("output_prefix", "canvas")).strip()
    params["output_dir"] = Path(params.get("output_dir", "./train_output")).expanduser().resolve()

    # 4. Multi-Task Objective Loss Balancing
    if is_finetune:
        params["energy_weight"] = float(params.get("energy_weight", 5.0))
        params["forces_weight"] = float(params.get("forces_weight", 1000.0))
        params["stress_weight"] = float(params.get("stress_weight", 50.0))
    else:
        params["energy_weight"] = float(params.get("energy_weight", 10.0))
        params["forces_weight"] = float(params.get("forces_weight", 200.0))
        params["stress_weight"] = float(params.get("stress_weight", 10.0))

    params["compute_stress"] = bool(params.get("compute_stress", False))

    _resolve_test(params)

    # 5. Optimizer & Schedules
    params["total_epochs"] = int(params.get("total_epochs", params.get("max_num_epochs", 100 if is_finetune else 120)))
    params["batch_size"] = int(params.get("batch_size", 8))
    params["learning_rate"] = float(params.get("learning_rate", params.get("lr", 1e-4 if is_finetune else 0.005)))
    params["optimizer_type"] = str(params.get("optimizer_type", params.get("optimizer", "adamw"))).lower()
    params["early_stopping_patience"] = int(params.get("early_stopping_patience", params.get("patience", 25)))

    if potential_type == "nep":
        if params.get("generations") is not None and "total_epochs" in raw_params:
            if params["generations"] != params["total_epochs"]:
                raise ValueError("Use only generations or total_epochs for SNES")
        _resolve_nep(params, is_finetune)
    elif any(params.get(k) is not None for k in
             ("lambda_1","lambda_2","snes_ranking","loss_type")):
        raise ValueError("NEP training controls require potential_type=nep")
    elif params["optimizer_type"] == "snes" or any(
        params.get(k) is not None for k in
        ("population_size", "population_batch", "initial_sigma", "generations")
    ):
        raise ValueError("SNES requires potential_type=nep")
    if potential_type in ML_TYPES:
        devices = ("cpu", "cuda") if potential_type == "nep" else ("cpu",)
        if potential_type != "nep" and not is_finetune:
            raise ValueError("ML fine-tuning requires a local model")
        if device not in devices:
            raise ValueError(f"{potential_type} fine-tuning requires {devices}")
        if not math.isfinite(params["learning_rate"]) or params["learning_rate"] <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if params["valid_file"] == params["train_file"]:
            raise ValueError("Use separate training and validation data")
        if params["early_stopping_patience"] < 1:
            raise ValueError("early_stopping_patience must be positive")
        if "clip_grad" in params and not (
            math.isfinite(params["clip_grad"]) and params["clip_grad"] > 0
        ):
            raise ValueError("clip_grad must be finite and positive")
        if params["optimizer_type"] not in ("adam", "adamw", "snes"):
            raise ValueError("Use Adam or AdamW, or SNES for NEP")
        if not params["auto_split"] and not params["valid_file"]:
            raise ValueError("Provide valid_file or set auto_split=True")
        if params["total_epochs"] < 1 or params["batch_size"] < 1:
            raise ValueError("total_epochs and batch_size must be positive")
        if any(params.get(key) for key in (
            "foundation_head", "ema",
            *(() if potential_type == "nep" else ("reference_energies", "scheduler")),
            "radial_type", "num_radial_basis", "huber_delta", "amsgrad",
        )):
            raise ValueError("MACE-specific options do not apply to ML fine-tuning")

    # 6. Equivariant Graph Representation
    params["cutoff_radius"] = float(params.get("cutoff_radius", params.get("r_max", 5.0)))
    params["interaction_layers"] = int(params.get("interaction_layers", params.get("num_interactions", 2)))
    params["channel_width"] = int(params.get("channel_width", params.get("num_channels", 64)))
    params["max_harmonic_l"] = int(params.get("max_harmonic_l", params.get("max_L", 1)))
    params["correlation_order"] = int(params.get("correlation_order", params.get("correlation", 2)))

    # -------------------------------------------------------------------------
    # Backward Compatibility Bridge for Legacy Training Engines & CLI
    # -------------------------------------------------------------------------
    params["epochs"] = params["total_epochs"]
    params["max_num_epochs"] = params["total_epochs"]
    params["lr"] = params["learning_rate"]
    params["optimizer"] = params["optimizer_type"]
    params["patience"] = params["early_stopping_patience"]
    params["seed"] = params["random_seed"]
    params["split_ratio"] = params["valid_fraction"]
    params["r_max"] = params["cutoff_radius"]
    params["rcut"] = params["cutoff_radius"]
    params["layers"] = params["interaction_layers"]
    params["num_interactions"] = params["interaction_layers"]
    params["channels"] = params["channel_width"]
    params["num_channels"] = params["channel_width"]
    params["max_L"] = params["max_harmonic_l"]
    params["correlation"] = params["correlation_order"]
    params["prefix"] = params["output_prefix"]
    params["restart"] = params["resume_calc"]
    params['restart_latest'] = params['resume_calc']
    params["resume"] = params["resume_calc"]

    return params


def generate_template(output_filename: Union[str, Path] = "task.in") -> Path:
    """
    Directly generates a self-documenting configuration template for model training.
    """
    from canvas.io.template import generate_template as _generate
    return _generate(task="train", output_filename=output_filename, custom_specs=TRAIN_SPECS)


__all__ = [
    "TASK_NAME", "TASK_ALIASES",
    "TASK_DESCRIPTION",
    "TRAIN_SPECS",
    "SPECS",
    "TRAIN_ALIASES",
    "DEFAULT_TRAIN_PARAMS",
    "resolve_train_params",
    "generate_template",
]
