"""Strict JSON manifests shared by CANVAS task schemas and CLI entry points.

Only explicitly supplied algorithm parameters are forwarded to engines.
Schema resolvers validate values without replacing the input by a dictionary
of defaults. Relative paths are resolved using explicit ``ParamSpec.is_path``
metadata against the manifest directory; selection expressions stay unchanged.
"""

from __future__ import annotations

import importlib
import json
import math
from dataclasses import replace
from pathlib import Path

from canvas.io.logger import resolve_output_logfile
from canvas.io.schema import EXECUTION_SPECS, POTENTIAL_SPECS, SYSTEM_SPECS, ParamSpec


__all__ = [
    'ConfigParameters', 'canonical_task', 'task_specs',
    'parse_json_config', 'read_json_config',
    'add_json_cli_options', 'handle_module_cli',
]


class ConfigParameters(dict):
    """Engine-compatible parameters retaining field sources for inspection."""

    def __init__(self, values, *, sources, source_path=None):
        super().__init__(values)
        self.sources = dict(sources)
        self.source_path = source_path


def canonical_task(task):
    """Resolve task names using aliases declared by each task schema."""
    from canvas.io.template import discover_available_tasks

    requested = str(task).strip().lower()
    tasks = discover_available_tasks()
    if requested in tasks:
        return requested
    for name in tasks:
        module = importlib.import_module(f'canvas.{name}.schema')
        if requested in getattr(module, 'TASK_ALIASES', ()):
            return name
    raise ValueError(f'Unknown task {task!r}; choose from {", ".join(tasks)}')


def task_specs(task):
    """Return local specs, including schemas needed by a composite workflow."""
    from canvas.io.template import TemplateEmitter

    name = canonical_task(task)
    module = importlib.import_module(f'canvas.{name}.schema')
    return list(getattr(module, 'JSON_SPECS',
                        TemplateEmitter._discover_specs(name)))


def _lookup(specs):
    """Prefer canonical names over historical aliases in a section registry."""
    names = {spec.name: spec for spec in specs}
    aliases = {}
    for spec in specs:
        for alias in spec.aliases:
            previous = aliases.get(alias.lower())
            if previous is not None and previous.name != spec.name:
                raise ValueError(f'Ambiguous schema alias: {alias!r}')
            aliases.setdefault(alias.lower(), spec)
    return {**aliases, **names}


def _finite_values(value, location):
    """Reject exponent overflows as well as non-standard JSON constants."""
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f'{location}: numbers must be finite')
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f'{location}: JSON keys must be strings')
            _finite_values(item, f'{location}.{key}')
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _finite_values(item, f'{location}[{index}]')
    elif value is not None and type(value) not in (str, bool, int, float):
        raise ValueError(f'{location}: expected a JSON-native value')


def _typed_value(value, spec, location):
    """Check JSON types before legacy resolvers can coerce invalid values."""
    if value is None:
        nullable_plot = spec.section == 'PLOT' and spec.name == 'save_bbox'
        if spec.default not in (None, '', 'none', 'null') and not nullable_plot:
            raise ValueError(f'{location}: null is not allowed')
        return None
    kind = spec.type
    if spec.is_path:
        valid = isinstance(value, str)
    elif kind is float:
        valid = type(value) in (int, float)
    elif kind is int:
        valid = type(value) is int
    elif kind is bool:
        valid = type(value) is bool
    elif kind in (list, tuple):
        valid = isinstance(value, list)
    elif kind is Path:
        valid = isinstance(value, str)
    else:
        valid = isinstance(value, kind)
    if not valid:
        raise ValueError(f'{location}: expected {kind.__name__}')
    return value


def _section(values, specs, name, base, sources):
    """Canonicalize one section while detecting alias collisions."""
    if not isinstance(values, dict):
        raise ValueError(f'{name}: expected a JSON object')
    registry = _lookup(specs)
    result = {}
    for raw_key, value in values.items():
        key = raw_key.strip().lower()
        location = f'{name}.{raw_key}'
        if key not in registry:
            raise ValueError(f'{location}: unknown parameter')
        spec = registry[key]
        if spec.name in result:
            raise ValueError(f'{location}: repeats canonical key {spec.name!r}')
        if spec.name == 'task_type':
            if not isinstance(value, (str, list)):
                raise ValueError(f'{location}: expected a task name or list')
        else:
            value = _typed_value(value, spec, location)
        if name in ('system', 'potential') and spec.choices:
            if value is not None and value not in spec.choices:
                raise ValueError(f'{location}: choose from {spec.choices!r}')
        if spec.section == 'PLOT' and spec.name != 'plot_config_file':
            from canvas.io.plot_config import cast_plot_value

            try:
                value = cast_plot_value(spec.name, value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f'{location}: {exc}') from exc
        if spec.is_path and value not in (None, '', 'none', 'None', 'null'):
            path = Path(value).expanduser()
            value = str((path if path.is_absolute() else base / path).resolve())
        result[spec.name] = value
        sources[f'{name}.{spec.name}'] = location
    return result


def _merge(common, specific, location):
    """Reject ambiguous cross-section values rather than silently overwrite."""
    for key in common.keys() & specific.keys():
        if common[key] != specific[key]:
            raise ValueError(f'{location}.{key}: conflicts with a shared section')
    return {**common, **specific}


def parse_json_config(payload, *, base_dir=None, expected_task=None,
                      validate=True, source_path=None):
    """Parse an in-memory manifest without loading structures or potentials.

    A multi-task manifest supplies one section per task. Its parameters remain
    isolated until controller dispatch. ``validate=False`` skips physical and
    required-file checks in task resolvers, but retains strict JSON validation.
    """
    from canvas.io.plot_config import PLOT_SPECS

    if not isinstance(payload, dict):
        raise ValueError('Manifest root must be a JSON object')
    _finite_values(payload, '$')
    version = payload.get('schema_version', '1.0')
    if version != '1.0':
        raise ValueError('schema_version: only "1.0" is supported')
    base = Path.cwd() if base_dir is None else Path(base_dir)
    base = base.expanduser().resolve()
    sources = {}
    system = _section(payload.get('system', {}), SYSTEM_SPECS,
                      'system', base, sources)
    declared = system.get('task_type', expected_task)
    if declared is None:
        candidates = set(payload) - {'schema_version', 'system', 'potential', 'plot', 'execution'}
        if len(candidates) != 1:
            raise ValueError('system.task_type: a task or task sequence is required')
        declared = next(iter(candidates))
    if isinstance(declared, str):
        declared = [declared]
    if not declared or any(not isinstance(t, str) for t in declared):
        raise ValueError('system.task_type: expected a nonempty list of task names')
    tasks = [canonical_task(t) for t in declared]
    if len(tasks) != len(set(tasks)):
        raise ValueError('system.task_type: repeated tasks are not supported')
    if 'train' in tasks and len(tasks) != 1:
        raise ValueError('Training must be a standalone JSON task')
    if expected_task and tasks != [canonical_task(expected_task)]:
        raise ValueError(f'system.task_type: expected only {expected_task!r}')
    allowed = {'schema_version', 'system', 'potential', 'plot', 'execution', *tasks}
    unknown = set(payload) - allowed
    if unknown:
        raise ValueError(f'Unknown manifest sections: {sorted(unknown)}')
    potential_specs = list(POTENTIAL_SPECS)
    if tasks == ['train']:
        if 'output_prefix' in system:
            train_system_specs = [
                replace(spec, is_path=False) if spec.name == 'output_prefix' else spec
                for spec in SYSTEM_SPECS
            ]
            system = _section(payload['system'], train_system_specs,
                              'system', base, sources)
        potential_specs.append(ParamSpec(
            'potential_path', None, str, is_path=True,
            aliases=('potential_file', 'model_file', 'model_path'),
        ))
        # TrainEngine owns model initialization; paths are not global aliases.
        potential_specs = [s for s in potential_specs if s.name != 'potential_file']
    potential = _section(payload.get('potential', {}), potential_specs,
                         'potential', base, sources)
    for key in ('lj_epsilon', 'lj_sigma', 'lj_cutoff'):
        if key in potential and potential[key] <= 0:
            raise ValueError(f'potential.{key}: must be positive')
    plot = _section(payload.get('plot', {}), PLOT_SPECS,
                    'plot', base, sources)
    common = _merge(system, potential, 'potential')
    common = _merge(common, plot, 'plot')
    from canvas.core.execution import resolve_execution_params

    execution = _section(payload.get('execution', {}), EXECUTION_SPECS,
                         'execution', base, sources)
    common = _merge(common, resolve_execution_params(execution), 'execution')
    common['task_type'] = tasks
    if 'input_structure' not in common and tasks[0] not in ('train', 'crystor'):
        common['input_structure'] = str(base / 'POSCAR')
        sources['system.input_structure'] = 'schema default'
    scoped = {}
    for task in tasks:
        specs = task_specs(task)
        values = _section(payload.get(task, {}), specs, task, base, sources)
        log_file = resolve_output_logfile(_merge(common, values, task))
        # Bind default path locations to the manifest, without materializing
        # unrelated algorithm/plot defaults as explicitly supplied parameters.
        for spec in specs:
            if (spec.is_path and spec.name not in values
                    and spec.name not in common and spec.default is not None):
                default = _section({spec.name: spec.default}, [spec], task,
                                   base, sources)
                values.update(default)
                sources[f'{task}.{spec.name}'] = 'schema default'
        merged = _merge(common, values, task)
        from canvas.core.execution import validate_execution_support

        validate_execution_support(merged, task)
        if validate:
            schema = importlib.import_module(f'canvas.{task}.schema')
            resolver = getattr(schema, 'validate_json_params',
                               getattr(schema, f'resolve_{task}_params'))
            try:
                resolved = resolver(dict(merged))
                for spec in specs:
                    if not spec.choices:
                        continue
                    value = (
                        resolved.get(spec.name) if isinstance(resolved, dict)
                        else getattr(resolved, spec.name, None)
                    )
                    if value is not None and value not in spec.choices:
                        raise ValueError(
                            f'{spec.name}: choose from {spec.choices!r}'
                        )
            except (ValueError, TypeError, KeyError, FileNotFoundError) as exc:
                raise ValueError(f'{task}: {exc}') from exc
        if not common.get("output_logfile"):
            values["output_logfile"] = log_file
        scoped[task] = values
    if len(tasks) == 1:
        result = {**common, **scoped[tasks[0]]}
    else:
        result = {**common, '__task_parameters__': scoped}
    result['__config_directory__'] = str(base)
    return ConfigParameters(result, sources=sources, source_path=source_path)


def read_json_config(filename, *, expected_task=None, validate=True, overrides=None):
    """Read strict UTF-8 JSON and resolve paths relative to its directory."""
    path = Path(filename).expanduser().resolve()

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f'Duplicate JSON key: {key!r}')
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError(f'Non-standard JSON constant: {value}')

    try:
        with path.open(encoding='utf-8') as stream:
            payload = json.load(stream, object_pairs_hook=pairs,
                                parse_constant=invalid_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f'{path}: {exc}') from exc
    for section, values in (overrides or {}).items():
        specs = {"system": SYSTEM_SPECS, "potential": POTENTIAL_SPECS}.get(section)
        registry = _lookup(task_specs(section) if specs is None else specs)
        original = payload.setdefault(section, {})
        if not isinstance(original, dict):
            raise ValueError(f"{section}: expected a JSON object")
        for key, value in values.items():
            for existing in list(original):
                spec = registry.get(existing.strip().lower())
                if spec is not None and spec.name == key:
                    del original[existing]
            original[key] = value
    return parse_json_config(
        payload, base_dir=path.parent, expected_task=expected_task,
        validate=validate, source_path=path,
    )


def __getattr__(name):
    """Keep the former CLI-helper imports available for existing callers."""
    if name in {"add_json_cli_options", "handle_module_cli"}:
        from canvas.cli import module

        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
