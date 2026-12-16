"""Exercise installed MD plot settings on rendered synthetic observables."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


@contextmanager
def observe_saved_figures(measure, observations):
    """Inspect the actual Figure submitted to the unmodified file writer."""
    from matplotlib.figure import Figure

    savefig = Figure.savefig

    def record(fig, filename, **kwargs):
        fig.canvas.draw()
        observations.append(measure(fig))
        return savefig(fig, filename, **kwargs)

    with patch.object(Figure, "savefig", record):
        yield


def plotter(directory, settings, result=None):
    """Pass an isolated project's plot.json into the public plotting entry."""
    import json

    from canvas.io.plot_config import load_plot_config
    from canvas.md.plotter import MDPlotter

    config_path = directory / "plot.json"
    config_path.write_text(json.dumps(settings))
    config = load_plot_config(launch_dir=directory, home=directory)
    return MDPlotter(result, config)


def line_data():
    time = np.arange(1., 6.)
    return time, time**2, 2 * time, time + 2


def line_style(provider, directory):
    """Inspect visible artists, bounds, formatting and untouched curve data."""
    from matplotlib.colors import to_hex
    from matplotlib.markers import MarkerStyle

    time, first, *_ = line_data()
    if provider == "ase":
        return {
            "width": 6., "height": 4., "xlabel": "Lag time", "ylabel": "Moment",
            "xlim": [1., 7.], "ylim": [1., 30.], "xscale": "symlog",
            "yscale": "log", "spacing": [1., .25, 5., 1.],
            "format": "2.000", "font": ["DejaVu Serif"], "labels": 13.,
            "tick_font": 9., "title_font": 17., "legend_font": 7.,
            "legend": [2, 2, False], "grid": ["#993399", "--", 1.25, .45],
            "line": ["#123456", "--", 2.3, .7],
            "markers": [[25.0, "#ff5500", .6], [36.0, "#994400", .8]],
            "x": time.tolist(), "y": first.tolist(),
            "marker_paths": [
                MarkerStyle(shape).get_path().transformed(
                    MarkerStyle(shape).get_transform()).vertices.tolist()
                for shape in ("s", "^")
            ],
        }
    settings = {
        "figure_width": 6, "figure_height": 4,
        "x_label": "Lag time", "y_label": "Moment", "x_limits": [1, 7],
        "y_limits": [1, 30], "x_scale": "symlog", "y_scale": "log",
        "x_major_locator": 1., "x_minor_locator": .25,
        "y_major_locator": 5., "y_minor_locator": 1., "number_format": "%.3f",
        "font_family": "DejaVu Serif", "label_font_size": 13,
        "tick_font_size": 9, "title_font_size": 17, "legend_font_size": 7,
        "legend_columns": 2, "legend_frame": False, "show_legend": True,
        "legend_location": "upper left", "show_grid": True, "grid_color": "#993399",
        "grid_style": "--", "grid_width": 1.25, "grid_alpha": .45,
        "line_colors": ["#123456"], "line_styles": ["--"], "line_widths": [2.3],
        "line_alpha": [.7], "marker_symbols": ["s", "^"],
        "marker_sizes": [12.5, 18.], "marker_colors": ["#ff5500", "#994400"],
        "marker_alpha": [.6, .8], "marker_scale": 2.,
    }

    def measure(fig):
        ax = fig.axes[0]
        line = ax.lines[0]
        grid = ax.xaxis.get_gridlines()[0]
        assert grid.get_visible()
        legend = ax.get_legend()
        bars = [ax.xaxis, ax.yaxis]
        spacing = [np.diff(getter(0., 5.))[0] for axis in bars for getter in
                   (axis.get_major_locator().tick_values,
                    axis.get_minor_locator().tick_values)]
        return {
            "width": fig.get_figwidth(), "height": fig.get_figheight(),
            "xlabel": ax.get_xlabel(), "ylabel": ax.get_ylabel(),
            "xlim": ax.get_xlim(), "ylim": ax.get_ylim(), "xscale": ax.get_xscale(),
            "yscale": ax.get_yscale(), "spacing": spacing,
            "format": ax.xaxis.get_major_formatter()(2.),
            "font": ax.xaxis.label.get_fontfamily(),
            "labels": ax.xaxis.label.get_size(),
            "tick_font": ax.get_xticklabels()[0].get_size(),
            "title_font": ax.title.get_size(),
            "legend_font": legend.get_texts()[0].get_size(),
            "legend": [legend._loc, legend._ncols, legend.get_frame_on()],
            "grid": [to_hex(grid.get_color()), grid.get_linestyle(),
                     grid.get_linewidth(), grid.get_alpha()],
            "line": [to_hex(line.get_color()), line.get_linestyle(),
                     line.get_linewidth(), line.get_alpha()],
            "markers": [[a.get_sizes()[0], to_hex(a.get_facecolors()[0]), a.get_alpha()]
                        for a in ax.collections[:2]],
            "x": line.get_xdata(), "y": line.get_ydata(),
            "marker_paths": [a.get_paths()[0].vertices for a in ax.collections[:2]],
        }

    render = plotter(directory, settings, SimpleNamespace(calculate_values=line_data))
    seen = []
    with observe_saved_figures(measure, seen):
        render.plot_advanced("values", filename=directory / "lines.pdf")
    assert len(seen) == 1
    return seen[0]


def plot_switches(provider, directory):
    """Observe explicit disable switches on artists that normally exist."""
    if provider == "ase":
        return {"gridlines": 0, "legend": False}

    def measure(fig):
        ax = fig.axes[0]
        return {"gridlines": sum(child.get_visible() for child in ax.get_xgridlines()),
                "legend": ax.get_legend() is not None}

    result = SimpleNamespace(calculate_values=line_data)
    render = plotter(directory, {"show_grid": False, "show_legend": False}, result)
    seen = []
    with observe_saved_figures(measure, seen):
        render.plot_advanced("values", filename=directory / "disabled.pdf")
    return seen[0]


def plot_export(provider, directory):
    """Read actual alpha and dimensions from PNG exports and verify splitting."""
    from PIL import Image

    time = np.arange(1., 6.)
    names = ("energy", "temperature", "pressure", "volume")
    if provider == "ase":
        return {"split": [f"series_{name}.png" for name in names],
                "shape_alpha": [[240, 160, 0]] * 4,
                "combined": ["series.png"], "explicit": ["explicit.svg"]}

    result = SimpleNamespace(time_points_fs=time, kinetic_energies=time,
                             total_energies=time, potential_energies=time,
                             conserved_quantities=time, temperatures=time,
                             pressures=time, volumes=time, ensemble="nve")
    common = {"figure_width": 3, "figure_height": 2, "figure_dpi": 80,
              "figure_format": "png", "save_bbox": None,
              "transparent_background": True, "set_tight_layout": False}
    split_dir = directory / "split"
    split_dir.mkdir()
    plotter(directory, {**common, "separate_figures": True}, result).plot_summary(
        split_dir / "series")
    files = [split_dir / f"series_{name}.png" for name in names]
    dimensions = []
    for path in files:
        with Image.open(path) as image:
            dimensions.append([*image.size, image.convert("RGBA").getpixel((0, 0))[3]])
    combined = directory / "combined"
    combined.mkdir()
    render = plotter(directory, {**common, "separate_figures": False}, result)
    render.plot_summary(combined / "series")
    render.plot_summary(combined / "explicit.svg")
    return {"split": [p.name for p in files], "shape_alpha": dimensions,
            "combined": sorted(p.name for p in combined.glob("*.png")),
            "explicit": sorted(p.name for p in combined.glob("*.svg"))}


def heatmap(provider, directory):
    """Measure scalar mapping, layout and the preserved scalar field."""
    field = [[0., 1., 2.], [3., 4., 5.]]
    if provider == "ase":
        return {"cmap": "plasma", "limits": [0., 8.], "horizontal": True,
                "relative_width": .55, "hidden": True, "field": field}

    settings = {"color_map": "plasma", "contour_limits": [0., 8.],
                "colorbar_orientation": "horizontal", "colorbar_shrink": .55,
                "set_tight_layout": False}

    def measure(fig):
        ax, bar = fig.axes
        image = ax.collections[0]
        return {"cmap": image.get_cmap().name, "limits": image.get_clim(),
                "horizontal": bar._colorbar.orientation == "horizontal",
                "relative_width": bar.get_position().width / ax.get_position().width,
                "hidden": not bar.get_visible(), "field": np.asarray(image.get_array())
                .reshape(2, 3).tolist()}

    seen = []
    data = ([1., 2., 3.], field)
    with observe_saved_figures(measure, seen):
        plotter(directory, {**settings, "display_colorbar": True}).plot_analysis(
            "rdf_2d", data, str(directory / "visible"))
        plotter(directory, {**settings, "display_colorbar": False}).plot_analysis(
            "rdf_2d", data, str(directory / "hidden"))
    return {**seen[0], "hidden": seen[1]["hidden"]}


CASES = [
    ("schema_plot_md_lines", "canvas.md.plotter.MDPlotter.plot_advanced",
     "Matplotlib artists and documented plot setting contracts", "renderer contract",
     "Line coordinates, fonts, axes, ticks, grid, legend and markers", "renderer units",
     1e-9, 1e-9, line_style),
    ("schema_plot_md_switches", "canvas.md.plotter.MDPlotter.plot_advanced",
     "Matplotlib artist visibility", "renderer contract", "Hidden grid and legend",
     "boolean / count", 0., 0., plot_switches),
    ("schema_plot_md_export", "canvas.md.plotter.MDPlotter.plot_summary",
     "PNG and SVG output, Pillow", "renderer contract",
     "Named outputs, output format, pixel dimensions and background alpha",
     "pixels / alpha byte", 0., 0., plot_export),
    ("schema_plot_md_heatmap", "canvas.md.plotter.MDPlotter.plot_analysis",
     "Matplotlib colorbar and scalar mapping", "renderer contract",
     "Color map, limits, shrink, orientation, visibility and preserved field",
     "scalar / aspect ratio", 1e-9, 1e-9, heatmap),
]

CASE_OPTIONS = {
    case: tuple(("md", name, "parameter") for name in keys.split())
    for case, keys in {
        "schema_plot_md_lines": (
            "figure_width figure_height x_label y_label x_limits y_limits "
            "x_scale y_scale "
            "x_major_locator x_minor_locator y_major_locator y_minor_locator "
            "number_format "
            "font_family label_font_size tick_font_size title_font_size "
            "legend_font_size "
            "legend_columns legend_frame legend_location show_grid grid_color "
            "grid_style "
            "grid_width grid_alpha line_colors line_styles line_widths line_alpha "
            "marker_symbols marker_sizes marker_colors marker_alpha marker_scale"
        ),
        "schema_plot_md_switches": "show_grid show_legend",
        "schema_plot_md_export": (
            "separate_figures figure_format figure_dpi transparent_background save_bbox"
        ),
        "schema_plot_md_heatmap": (
            "color_map contour_limits colorbar_orientation colorbar_shrink "
            "display_colorbar"
        ),
    }.items()
}


def plot_presets(provider, directory):
    """Check rendered preset colors, font defaults and marker fallback."""
    import json

    from matplotlib import colormaps, rcParams
    from matplotlib.colors import to_hex

    colors = [to_hex(colormaps["viridis"](index / 2)) for index in range(3)]
    if provider == "ase":
        return {
            "figure_size": [10., 6.], "title_font": 20.,
            "lines": colors, "markers": colors,
            "independent_marker": "#1f77b4",
            "rc_font_size": 15., "axes_face": "#000000", "restored": True,
        }

    from canvas.io.plot_config import load_plot_config
    from canvas.md.plotter import MDPlotter

    settings = {"plot_preset": "presentation", "color_palette": "viridis",
                "palette_size": 3, "marker_symbols": ["o"],
                "figure_style": "dark_background", "global_font_size": 15}
    (directory / "plot.json").write_text('{"figure_width": 5, "figure_height": 3}')
    chosen = directory / "chosen.json"
    chosen.write_text(json.dumps(settings))
    saved_font = rcParams["font.size"]
    saved_face = rcParams["axes.facecolor"]
    seen = []

    def measure(fig):
        ax = fig.axes[0]
        return {
            "figure_size": fig.get_size_inches(), "title_font": ax.title.get_size(),
            "lines": [to_hex(line.get_color()) for line in ax.lines],
            "markers": [to_hex(a.get_facecolors()[0]) for a in ax.collections],
            "rc_font_size": rcParams["font.size"],
            "axes_face": to_hex(ax.get_facecolor()),
        }

    config = load_plot_config({"plot_config_file": chosen.name},
                              launch_dir=directory, home=directory)
    native = SimpleNamespace(calculate_values=line_data)
    with observe_saved_figures(measure, seen):
        MDPlotter(native, config).plot_advanced(
            "values", filename=directory / "preset.svg")
        config = config.with_overrides({
            "marker_follow_line": False, "color_palette": "default",
            "line_colors": ["#123456"],
        })
        MDPlotter(native, config).plot_advanced(
            "values", filename=directory / "marker_color.svg")
    return {**seen[0], "independent_marker": seen[1]["markers"][0],
            "restored": rcParams["font.size"] == saved_font
            and rcParams["axes.facecolor"] == saved_face}


def plot_layout(provider, directory):
    """Check tight layout moves axes and save padding adds geometric margin."""
    from PIL import Image

    if provider == "ase":
        return {"layout_moves": True, "padding_delta": [30, 30]}

    result = SimpleNamespace(calculate_values=line_data)
    settings = {"figure_width": 6, "figure_height": 4, "figure_dpi": 100,
                "save_bbox": "tight", "set_tight_layout": False}
    positions = []
    with observe_saved_figures(
        lambda fig: fig.axes[0].get_position().bounds, positions
    ):
        for name, tight, pad in (("small", False, .05),
                                 ("wide", False, .20),
                                 ("fitted", True, .05)):
            render = plotter(directory, {**settings, "set_tight_layout": tight,
                                         "save_pad_inches": pad}, result)
            render.plot_advanced("values", filename=directory / f"{name}.png")
    assert positions[0] == positions[1]
    sizes = []
    for name in ("small", "wide"):
        with Image.open(directory / f"{name}.png") as image:
            sizes.append(image.size)
    return {"layout_moves": positions[0] != positions[2],
            "padding_delta": np.subtract(sizes[1], sizes[0])}


CASES.extend([
    ("schema_plot_md_presets", "canvas.md.plotter.MDPlotter.plot_advanced",
     "Matplotlib style and colormap sampling", "renderer contract",
     "File priority, preset dimensions, color sampling, rc context and marker fallback",
     "renderer units", 1e-9, 1e-9, plot_presets),
    ("schema_plot_md_layout", "canvas.md.plotter.MDPlotter.plot_advanced",
     "Tight bounding box geometry and decoded PNG pixels", "renderer contract",
     "Layout adjustment and DPI-scaled padding", "pixel", 1., 0., plot_layout),
])

CASE_OPTIONS.update({
    "schema_plot_md_presets": tuple(("md", name, "parameter") for name in (
        "plot_preset", "color_palette", "palette_size", "plot_config_file",
        "figure_style", "global_font_size", "marker_follow_line",
    )),
    "schema_plot_md_layout": (
        ("md", "set_tight_layout", "parameter"),
        ("md", "save_pad_inches", "parameter"),
    ),
})
