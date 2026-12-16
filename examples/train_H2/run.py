"""train_H2: input calculation example.

The CONFIG dictionary is the Python API parameter template. It is equivalent
to the accompanying task.in and JSON deck. Use --check before launching;
use --compare to execute all three formats in isolated directories.
"""

from __future__ import annotations

from pathlib import Path
import sys

EXAMPLES_ROOT = next(
    parent for parent in Path(__file__).resolve().parents
    if (parent / '_common.py').is_file()
)
if str(EXAMPLES_ROOT) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_ROOT))

from _common import main


CONFIG = {'schema_version': '1.0',
 'system': {'task_type': 'train'},
 'potential': {'potential_type': 'mace',
               'compute_device': 'cpu',
               'tensor_dtype': 'float64'},
 'train': {'train_file': 'dimer_train.extxyz',
           'valid_file': 'dimer_valid.extxyz',
           'auto_split': False,
           'random_seed': 42,
           'total_epochs': 12,
           'batch_size': 4,
           'channel_width': 4,
           'interaction_layers': 1,
           'max_harmonic_l': 0,
           'correlation_order': 2,
           'cutoff_radius': 3.0,
           'reference_energies': '{1: 0.0}',
           'compute_stress': False,
           'learning_rate': 0.01,
           'energy_weight': 10.0,
           'forces_weight': 10.0,
           'energy_key': 'REF_energy',
           'forces_key': 'forces',
           'eval_interval': 1,
           'output_dir': '../../benchmark/example_outputs/train_H2/training',
           'output_prefix': 'dimer'},
 'execution': {'cpu_threads': 1, 'num_workers': 1, 'inference_batch': 1}}


if __name__ == '__main__':
    raise SystemExit(main(
        CONFIG, EXAMPLES_ROOT / 'train_H2' / 'run.py',
        stem='input',
    ))
