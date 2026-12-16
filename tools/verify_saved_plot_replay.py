"""Replay the repository's real plotter fixtures into a separate output directory."""

import argparse
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from matplotlib.figure import Figure

from canvas.io import plot_data
from canvas.io.plot_config import load_plot_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'tests'))
    original_record = plot_data.save_plot_data
    original_save = Figure.savefig
    config = load_plot_config({'color_map': 'viridis', 'figure_dpi': 80,
                               'marker_scale': 1., 'contour_levels': 8}, home=output)
    cases = []

    def collect(figure, filename, enabled=False):
        key = f'{len(cases):03d}_{Path(filename).stem}'
        case = {'source_name': Path(filename).name}
        cases.append(case)
        try:
            with plot_data.record_outputs() as records:
                original_record(figure, output / (key + '.pdf'), True)
            entry = records['plots'][0]
            case['data'] = Path(entry['data']).name
            with patch.object(Figure, 'savefig', original_save), patch.object(
                plot_data, 'save_plot_data', original_record
            ):
                result = plot_data.replot_data(entry['data'], output / (key + '_replay.pdf'), config)
            assert all(path.read_bytes().startswith(b'%PDF-') for path in result)
            case.update(status='passed', plots=[path.name for path in result])
        except Exception as exc:
            case.update(status='failed', error=str(exc))

    suite = unittest.defaultTestLoader.loadTestsFromNames(['test_plot_runtime', 'test_plot_export'])
    with patch.object(plot_data, 'save_plot_data', collect):
        result = unittest.TextTestRunner().run(suite)
    (output / 'replay_matrix.json').write_text(json.dumps(cases, indent=2) + '\n', encoding='utf-8')
    passed = sum(case['status'] == 'passed' for case in cases)
    print(f'{passed}/{len(cases)} saved figures replayed; full results in {output}')
    return int(not result.wasSuccessful() or passed != len(cases) or not cases)


if __name__ == '__main__':
    raise SystemExit(main())
