"""Regression checks for specified atom pairs and per-atom MSD."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from canvas.io.config import read_input
from canvas.md.__main__ import main as md_cli
from canvas.md.analysis import TrajectoryAnalyzer, export_selected_analyses
from canvas.md.schema import resolve_md_params


class PairAndAtomicMSDTests(unittest.TestCase):
    def test_plot_only_and_legacy_cli_read_saved_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = dict(time_ps=[0., 0.01], atom_ids=[1], msd_a2=[[0.], [0.2]])
            saved = root / 'saved.json'
            preset = root / 'plot.in'
            preset.write_text("marker_symbols = ['None']\nfigure_format = 'pdf'\n")
            for arguments, payload in (
                (['--plot-only', '--plot-data'],
                 {'property': 'atomic_msd', 'result': data}),
                (['--analysis', 'atomic_msd', '--plot-only', '--plot-data'], data),
                (['--analysis', 'atomic_msd', '--plot-analysis-from'], data),
            ):
                saved.write_text(json.dumps(payload))
                with patch('sys.argv', ['canvas.md', *arguments, str(saved),
                                        '--plot-config-file', str(preset)]):
                    with redirect_stdout(StringIO()):
                        md_cli()
                figure = root / 'saved_msd.pdf'
                self.assertEqual(figure.read_bytes()[:5], b'%PDF-')
                self.assertEqual(json.loads(saved.read_text()), payload)
                figure.unlink()

            for arguments in (['--plot-only'], ['--plot-data', str(saved)],
                              ['--plot-only', '--plot-data', str(saved)],
                              ['--plot-only', '--plot-data', str(saved),
                               '--traj', 'unused.extxyz']):
                with patch('sys.argv', ['canvas.md', *arguments]):
                    with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exc:
                        md_cli()
                    self.assertEqual(exc.exception.code, 2)

            saved.write_text(json.dumps({'property': 'atomic_msd', 'result': data}))
            command = ['canvas.md', '--plot-only', '--plot-data', str(saved),
                       '--analysis', 'pair_distances']
            with patch('sys.argv', command), redirect_stderr(StringIO()) as stderr:
                with self.assertRaises(SystemExit) as exc:
                    md_cli()
            self.assertEqual(exc.exception.code, 2)
            self.assertIn('does not match saved property', stderr.getvalue())

    def test_pair_distances_use_each_cell_and_only_periodic_axes(self):
        cells = np.array([
            [[8., 0., 0.], [3., 7., 0.], [1., 2., 10.]],
            [[7., 0., 0.], [3., 6., 0.], [1., 2., 10.]],
        ])
        coords = np.array([
            [[0., 0., 0.], [7., 1., 0.], [2., 1., 9.]],
            [[0., 0., 0.], [5., 1., 0.], [2., 1., 9.]],
        ])
        analyzer = TrajectoryAnalyzer(
            coords, ['Ag', 'I', 'Ag'], cells[0], timestep_fs=5.,
            trajectory_cells=cells, pbc=(True, True, False),
            coordinates_unwrapped=False,
        )
        pairs = [(2, 1), (1, 0)]
        result = analyzer.calculate_pair_distances(pairs, cutoff=2.)
        images = np.array(list(product(range(-2, 3), range(-2, 3), (0,))))
        expected = [[np.linalg.norm(frame[j] - frame[i] + images @ cell, axis=1).min()
                     for i, j in pairs] for frame, cell in zip(coords, cells)]
        np.testing.assert_allclose(result['distance_a'], expected, atol=1e-14)
        np.testing.assert_array_equal(
            result['contact'], [[False, True], [False, False]],
        )
        np.testing.assert_array_equal(result['pair_atom_ids'], [[3, 2], [2, 1]])
        np.testing.assert_array_equal(result['time_fs'], [0., 5.])

    def test_pair_distance_cutoff_and_invalid_indices(self):
        coords = np.array([[[0., 0., 0.], [2., 0., 0.]]])
        analyzer = TrajectoryAnalyzer(coords, ['Ag', 'I'], np.eye(3) * 10.)
        result = analyzer.calculate_pair_distances([[0, 1]], cutoff=2.)
        self.assertFalse(result['contact'][0, 0])
        assert 'contact' not in analyzer.calculate_pair_distances([[0, 1]])
        for pairs in ([], [0, 1], [[0, 0]], [[0, 2]], [[-1, 1]], [[0.5, 1]]):
            with np.testing.assert_raises(ValueError):
                analyzer.calculate_pair_distances(pairs)
        for cutoff in (0., -1., np.nan, np.inf, True, '2.0', [2.]):
            with np.testing.assert_raises(ValueError):
                analyzer.calculate_pair_distances([[0, 1]], cutoff=cutoff)

    def test_atomic_msd_matches_all_origins_and_legacy_group_average(self):
        coords = np.zeros((4, 3, 3))
        coords[:, 0, 0] = [0., 1., 3., 6.]
        coords[:, 2, 1] = [0., 2., 2., 2.]
        coords += 1e6
        analyzer = TrajectoryAnalyzer(coords, ['Ag', 'I', 'Ag'], np.eye(3) * 10., 20.)
        expected = [[0., 0.], [14./3, 4./3], [17., 2.], [36., 4.]]
        for method in ('direct', 'fft'):
            result = analyzer.calculate_atomic_msd('Ag', method=method)
            np.testing.assert_array_equal(result['atom_ids'], [1, 3])
            np.testing.assert_allclose(result['msd_a2'], expected, atol=1e-13)
            time, group_msd = analyzer.calculate_msd('Ag', method=method)
            np.testing.assert_array_equal(result['time_ps'], time)
            np.testing.assert_allclose(
                result['msd_a2'].mean(axis=1), group_msd, atol=1e-13,
            )

        wrapped = TrajectoryAnalyzer(
            coords, ['Ag', 'I', 'Ag'], np.eye(3) * 10., coordinates_unwrapped=False,
        )
        with np.testing.assert_raises_regex(ValueError, 'unwrapped'):
            wrapped.calculate_atomic_msd()

    def test_new_analyses_export_through_md_schema(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        tmp_path = Path(directory.name)
        coords = np.array([[[0., 0., 0.], [2., 0., 0.]],
                           [[0., 0., 0.], [1., 0., 0.]]])
        analyzer = TrajectoryAnalyzer(coords, ['Ag', 'I'], np.eye(3) * 10.)
        options = tmp_path / 'analysis.json'
        options.write_text('{"pair_distances": {"pairs": [[0, 1]], "cutoff": 1.5}}',
                           encoding='utf-8')
        assert not resolve_md_params({})['calculate_pair_distances']
        assert not resolve_md_params({})['calculate_atomic_msd']
        controls = {
            'calculate_pair_distances': True,
            'calculate_atomic_msd': True,
            'analysis_options_file': options.name,
            'output_prefix': 'md',
        }
        task_in = tmp_path / 'task.in'
        ini_controls = dict(controls, analysis_options_file=options,
                            output_prefix=tmp_path / 'md')
        task_in.write_text('task_type = md\n' + ''.join(
            f'{key} = {value}\n' for key, value in ini_controls.items()),
            encoding='utf-8')
        task_json = tmp_path / 'task.json'
        task_json.write_text(json.dumps({'md': controls}), encoding='utf-8')
        for task in (task_in, task_json):
            with self.subTest(task=task.name):
                params = resolve_md_params(read_input(task))
                paths = export_selected_analyses(analyzer, params)
                assert set(paths) == {'pair_distances', 'atomic_msd'}
                pair = json.loads(Path(paths['pair_distances']).read_text())['result']
                self.assertEqual(pair['contact'], [[False], [True]])
