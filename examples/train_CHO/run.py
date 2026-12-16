"""train_CHO: input calculation example.

The CONFIG dictionary is the Python API parameter template. It is equivalent
to the accompanying task.in and JSON deck. Use --check before launching;
use --compare to execute all three formats in isolated directories.
"""

from __future__ import annotations

from pathlib import Path
import sys

EXAMPLES_ROOT = next(
    parent
    for parent in Path(__file__).resolve().parents
    if (parent / "_common.py").is_file()
)
if str(EXAMPLES_ROOT) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_ROOT))

from _common import main

CONFIG = {
    "schema_version": "1.0",
    "system": {"task_type": "train"},
    "potential": {
        "potential_type": "mace",
        "compute_device": "cpu",
        "tensor_dtype": "float32",
        "potential_path": None,
    },
    "train": {
        "train_file": "solvent_mace_small1_train.xyz",
        "auto_split": True,
        "valid_fraction": 0.15,
        "random_seed": 42,
        "total_epochs": 25,
        "batch_size": 8,
        "learning_rate": 0.005,
        "optimizer_type": "adamw",
        "energy_weight": 10.0,
        "forces_weight": 200.0,
        "compute_stress": False,
        "stress_weight": 0.0,
        "cutoff_radius": 5.0,
        "interaction_layers": 2,
        "channel_width": 64,
        "max_harmonic_l": 1,
        "correlation_order": 3,
        "reference_energies": "{1: -10.707211383396714, 6: -48.847445262804705, "
        "8: -102.57117256025786}",
        "output_dir": "../../benchmark/example_outputs/train_CHO/training",
        "output_prefix": "MACE_Model",
    },
    "execution": {"cpu_threads": None, "num_workers": 1, "inference_batch": 1},
}


if __name__ == "__main__":
    raise SystemExit(
        main(
            CONFIG,
            EXAMPLES_ROOT / "train_CHO" / "run.py",
            stem="input",
        )
    )
