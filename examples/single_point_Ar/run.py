"""single_point_Ar: input calculation example.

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
 'system': {'task_type': 'single_point',
            'input_structure': 'initial.POSCAR',
            'output_prefix': '../../benchmark/example_outputs/single_point_Ar/run'},
 'potential': {'potential_type': 'lj',
               'lj_epsilon': 0.01032,
               'lj_sigma': 3.405,
               'lj_cutoff': 5.5},
 'single_point': {},
 'execution': {'cpu_threads': None, 'num_workers': 1, 'inference_batch': 1}}


if __name__ == '__main__':
    raise SystemExit(main(
        CONFIG, EXAMPLES_ROOT / 'single_point_Ar' / 'run.py',
        stem='input',
    ))
