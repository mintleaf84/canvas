"""Export independent property figures without rebuilding scientific artists.

Property groups may contain several axes, for example a segmented reciprocal
path or a secondary unit axis. Colorbars belong to their mappable's group.
Export operates on copies, preserving the original figure and returned APIs.
"""

from __future__ import annotations

import re
from copy import deepcopy
from pathlib import Path


def property_axes(name, *axes):
    """Assign a stable output name to axes representing one property."""
    for axis in axes:
        axis._canvas_property = name


def _groups(figure):
    """Collect data axes, keeping untagged twins together by position."""
    groups = {}
    for axis in figure.axes:
        if not axis.get_visible() or not axis.axison:
            continue
        if getattr(axis, '_colorbar', None) is not None:
            continue
        name = getattr(axis, '_canvas_property', None)
        key = name or tuple(round(v, 8) for v in axis.get_position().bounds)
        groups.setdefault(key, []).append(axis)
    return groups


def _slug(text):
    """Produce a portable filename component from a property identifier."""
    return re.sub(r'[^a-z0-9]+', '_', text.lower()).strip('_') or 'property'


def export_properties(figure, path, config, save_kwargs):
    """Save one file per property and return all actual output paths.

    Single-property figures keep their requested filename and layout. Multiple
    properties receive stable suffixes. Copies retain line, marker, image and
    collection data; only placement and shared-axis label visibility change.
    """
    from canvas.io.plot_data import save_plot_data

    groups = _groups(figure)
    if len(groups) < 2 or not config['separate_figures']:
        figure.savefig(path, **save_kwargs)
        save_plot_data(figure, path, config['export_plot_data'])
        return (path,)

    from matplotlib import pyplot as plt
    from matplotlib.transforms import Bbox

    paths = []
    used_names = set()
    for index, (key, original_axes) in enumerate(groups.items(), start=1):
        name = key if isinstance(key, str) else f'property_{index:02d}'
        name = _slug(name)
        stem = name
        duplicate = 2
        while name in used_names:
            name = f'{stem}_{duplicate:02d}'
            duplicate += 1
        used_names.add(name)
        output = Path(path).with_name(f'{path.stem}_{name}{path.suffix}')
        copied = deepcopy(figure)
        try:
            copied.set_layout_engine(None)
            selected = [copied.axes[figure.axes.index(a)] for a in original_axes]
            keep = list(selected)
            for axis in copied.axes:
                colorbar = getattr(axis, '_colorbar', None)
                if colorbar is not None and colorbar.mappable.axes in selected:
                    keep.append(axis)
            bounds = Bbox.union([axis.get_position() for axis in selected])
            positions = {axis: axis.get_position().frozen() for axis in keep}
            for axis in list(copied.axes):
                if axis not in keep:
                    axis.remove()
            copied.set_size_inches(config['figure_width'], config['figure_height'])
            bars = [axis for axis in keep if axis not in selected]
            horizontal = any(a._colorbar.orientation == 'horizontal' for a in bars)
            left, bottom, width, height = (
                (0.14, 0.30, 0.70, 0.52) if horizontal
                else (0.14, 0.16, 0.64 if bars else 0.70, 0.66)
            )
            for axis in selected:
                position = positions[axis]
                axis.set_axes_locator(None)
                axis.set_position([
                    left + width * (position.x0 - bounds.x0) / bounds.width,
                    bottom + height * (position.y0 - bounds.y0) / bounds.height,
                    width * position.width / bounds.width,
                    height * position.height / bounds.height,
                ])
            # Colorbar locators refer to the original GridSpec. Allocate a
            # separate margin so labels cannot overlap the property axes.
            for bar_index, axis in enumerate(bars):
                axis.set_axes_locator(None)
                axis.set_box_aspect(None)
                shrink = config['colorbar_shrink']
                if axis._colorbar.orientation == 'horizontal':
                    axis.set_position([
                        left + width * (1 - shrink) / 2,
                        0.12 - 0.09 * bar_index, width * shrink, 0.025,
                    ])
                else:
                    axis.set_position([
                        0.84 + 0.10 * bar_index,
                        bottom + height * (1 - shrink) / 2,
                        0.025, height * shrink,
                    ])
            # Standalone plots need labels hidden by sharex/sharey layouts.
            if len(selected) == 1:
                axis = selected[0]
                axis.xaxis.set_visible(True)
                axis.yaxis.set_visible(True)
                axis.yaxis.set_ticks_position('left')
                axis.yaxis.set_label_position('left')
                axis.tick_params(labelbottom=True, labelleft=True)
                for coordinate in ('x', 'y'):
                    getter = f'get_{coordinate}label'
                    setter = f'set_{coordinate}label'
                    if not getattr(axis, getter)():
                        siblings = getattr(
                            original_axes[0], f'get_shared_{coordinate}_axes'
                        )().get_siblings(original_axes[0])
                        label = next((getattr(a, getter)() for a in siblings
                                      if getattr(a, getter)()), '')
                        getattr(axis, setter)(label)
            copied.savefig(output, **save_kwargs)
            save_plot_data(copied, output, config['export_plot_data'])
            paths.append(output)
        finally:
            plt.close(copied)
    return tuple(paths)
