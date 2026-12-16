"""Run all offline MD analyses from a versioned JSON request."""

import json
import math
from pathlib import Path


def template(analysis="atomic_msd"):
    """Return an offline analysis request with trajectory controls."""
    return dict(
        md_analysis_version=1, analysis=analysis,
        trajectories=["trajectory.extxyz"], analysis_params={},
        trajectory_options={}, analysis_output=f"{analysis}.json",
        plot=False, plot_config_file=None,
    )


def arguments(payload, base, *, protected=()):
    """Build canonical CLI arguments after validating manifest-native values."""
    from canvas.md.__main__ import ANALYSIS_CHOICES

    if (not isinstance(payload, dict) or type(payload.get('md_analysis_version')) is not int
            or payload['md_analysis_version'] != 1
            or payload.keys() - template().keys()):
        raise ValueError('Invalid MD analysis request or unsupported version')
    analysis = payload.get('analysis')
    if analysis not in ANALYSIS_CHOICES:
        raise ValueError(f'Unknown MD analysis {analysis!r}')
    base = Path(base)

    def path(value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError('Analysis paths must be nonempty strings')
        return str((base / Path(value).expanduser()).resolve())

    data = payload.get('trajectories', [])
    if not isinstance(data, list):
        raise ValueError('trajectories must be a JSON list of paths')
    files = [path(name) for name in data]
    kwargs = payload.get('analysis_params', {})
    if not isinstance(kwargs, dict):
        raise ValueError('analysis_params must be a JSON object')
    kwargs = dict(kwargs)
    for key in ('filename', 'msd_file', 'output'):
        if key in kwargs and kwargs[key] is not None:
            kwargs[key] = path(kwargs[key])
    target = path(payload.get('analysis_output') or f'{analysis}.json')
    from canvas.io.config_paths import check_output_path

    inputs = [*files, kwargs.get("filename"), kwargs.get("msd_file")]
    check_output_path(target, [*inputs, kwargs.get("output"), *protected])
    if kwargs.get("output"):
        check_output_path(kwargs["output"], [*inputs, target, *protected])
    receipt = protected[1] if len(protected) > 1 else None
    if receipt is not None:
        check_output_path(receipt, inputs)
    result = ['--analysis', analysis, '--analysis-params',
              json.dumps(kwargs, allow_nan=False), '--analysis-out', target]
    if files:
        result.extend(['--traj', *files])
    options = payload.get('trajectory_options', {})
    integers = ('frame_start', 'frame_end', 'skip_steps', 'stride', 'traj_interval')
    numbers = ('frame_spacing', 'dt')
    if (not isinstance(options, dict)
            or options.keys() - {*integers, *numbers, 'traj_format', 'velocity_file'}):
        raise ValueError('Unknown MD trajectory option')
    for name, value in options.items():
        if name == 'velocity_file':
            value = path(value)
            check_output_path(target, [value])
            if receipt is not None:
                check_output_path(receipt, [value])
        elif name in integers and type(value) is not int:
            raise ValueError(f'{name} must be an integer')
        elif name in numbers and (type(value) not in (int, float) or not math.isfinite(value)):
            raise ValueError(f'{name} must be a finite number')
        elif name == 'traj_format' and value not in ('auto', 'extxyz', 'xdatcar'):
            raise ValueError('traj_format must be auto, extxyz or xdatcar')
        result.extend(('--' + name.replace('_', '-'), str(value)))
    plot = payload.get('plot', False)
    if type(plot) is not bool:
        raise ValueError('plot must be a boolean')
    if plot:
        result.append('--plot')
    config = payload.get('plot_config_file')
    if config is not None:
        config = path(config)
        check_output_path(target, [config])
        if receipt is not None:
            check_output_path(receipt, [config])
        result.extend(('--plot-config-file', config))
    return result
