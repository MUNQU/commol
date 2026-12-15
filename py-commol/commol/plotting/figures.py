"""The drawing functions of the figures, private to commol.

Each result builds the data of its figure and passes it here: the panels of
a run, of replicates and of a predictive (`series_figure`,
`cumulative_figure`, `observations_figure`), and the charts of a result with
one figure (`chart_figure`). `plot_compared` reads each result through its
`plot` accessor (`commol.plotting.panels.PanelSource`). Each figure is drawn
in a copy of `matplotlib.rcParams` (`_scoped_style`) and is returned as the
matplotlib `Figure`. Each panel holds the id of its series as the
label of its `Axes`, so a later figure given that `Figure` as `axes` draws on
the same panels.

Importing this module imports matplotlib, the optional extra ``commol[plot]``.
"""

import functools
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from datetime import time
from typing import TYPE_CHECKING, Literal, cast

try:
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from matplotlib.collections import PathCollection
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter
    from matplotlib.typing import ColorType
except ModuleNotFoundError as error:
    raise ImportError(
        "The figures of commol need matplotlib. Install it with: "
        "pip install 'commol[plot]'"
    ) from error

from commol.commol_rs import _commol_rs as commol_rs
from commol.plotting import panels as _panels
from commol.plotting.charts import Bars, Chart, Interval, Line, Point
from commol.plotting.config import PlotConfig
from commol.plotting.panels import (
    Plotted,
    ComparedObservationPanel,
    ObservationPanel,
    Panel,
)
from commol.plotting.sums import SeriesSum

if TYPE_CHECKING:
    from commol._model.axis_units import AxisUnits
    from commol._model.model import Model
    from commol._problem.problem import ObservedDataPoint
    from commol._data.intervals import PredictionIntervalsData

logger = logging.getLogger("commol.plotting")

PositionLabel = Callable[[float], str]
LineKeywords = str | int | float | bool | None
WindowStyle = Literal["steps", "points"]


def _scoped_style[**P, R](draw: Callable[P, R]) -> Callable[P, R]:
    """
    Run `draw` in a copy of `matplotlib.rcParams`.

    The style of a `PlotConfig` applies to the figure that `draw` makes, and
    `matplotlib.rcParams` is as it was before the call when `draw` returns or
    raises.
    """

    @functools.wraps(draw)
    def scoped(*args: P.args, **kwargs: P.kwargs) -> R:
        with mpl.rc_context():
            return draw(*args, **kwargs)

    return scoped


@_scoped_style
def _compared_series(
    results: Mapping[str, Plotted],
    series: "list[str | SeriesSum] | None" = None,
    window: float | None = None,
    observed_data: "list[ObservedDataPoint] | None" = None,
    panels: Literal["series", "observations"] = "series",
    axes: Figure | None = None,
    output_file: str | None = None,
    config: PlotConfig | None = None,
    show_legend: bool = True,
    position_label: PositionLabel | None = None,
    tick_every: float | None = None,
    x_label: str = "Step",
    confidence_level: float = 0.95,
    window_style: WindowStyle = "steps",
    band_keywords: dict[str, LineKeywords] | None = None,
    observed_keywords: dict[str, LineKeywords] | None = None,
    **kwargs: LineKeywords,
) -> Figure:
    """The figure of `plot_compared`."""
    config = config or PlotConfig()
    _apply_style(config)
    _check_window_style(window_style)
    _check_observed_label(observed_keywords)
    if panels == "observations":
        if series is not None or window is not None:
            raise ValueError(
                "The panels of observed series are the labels of `observed_data`, "
                "read through their observation operators: give no `series` "
                "and no `window`."
            )
        figure = _compared_observations_figure(
            _panels.compared_observation_panels(
                results, confidence_level, observed_data or []
            ),
            next(iter(results.values())).plot._panel_model(),
            config,
            show_legend,
            position_label,
            tick_every,
            x_label,
            axes,
            kwargs,
            window_style,
            band_keywords or {},
            observed_keywords or {},
        )
    elif panels == "series":
        compared = _panels.compared_panels(
            results, confidence_level, observed_data, series, window
        )
        _check_observed_keywords(
            observed_keywords, [panel.observed for panel in compared]
        )
        figure = _compared_series_figure(
            compared,
            next(iter(results.values())).plot._panel_model(),
            config,
            show_legend,
            position_label,
            tick_every,
            x_label,
            axes,
            kwargs,
            band_keywords or {},
            observed_keywords or {},
        )
    else:
        raise ValueError(f"`panels` is 'series' or 'observations', not {panels!r}.")
    _finish(figure, output_file, config, "Compared")
    return figure


@_scoped_style
def series_figure(
    panels: list[Panel],
    model: "Model | None",
    output_file: str | None,
    config: PlotConfig | None,
    show_legend: bool,
    position_label: PositionLabel | None,
    tick_every: float | None,
    x_label: str,
    prediction_intervals: "PredictionIntervalsData | None",
    axes: Figure | None,
    keywords: dict[str, LineKeywords],
    band_keywords: dict[str, LineKeywords] | None,
    observed_keywords: dict[str, LineKeywords] | None,
) -> Figure:
    """Draw the panels of series, with their prediction intervals."""
    config = config or PlotConfig()
    _apply_style(config)
    _check_observed_keywords(observed_keywords, [panel.observed for panel in panels])
    panels = _panels.with_intervals(panels, prediction_intervals)
    figure, grid = _axes_of([panel.series for panel in panels], config, axes)
    for ax, panel in zip(grid, panels, strict=True):
        _draw_panel(
            ax, panel, keywords, band_keywords or {}, observed_keywords or {}, x_label
        )
        _label_positions(ax, panel.line.positions, position_label, tick_every, model)
        if show_legend:
            ax.legend()
    _finish(figure, output_file, config, "Series")
    return figure


@_scoped_style
def cumulative_figure(
    panels: list[Panel],
    output_file: str | None,
    config: PlotConfig | None,
    axes: Figure | None,
    keywords: dict[str, LineKeywords],
    band_keywords: dict[str, LineKeywords] | None,
    observed_keywords: dict[str, LineKeywords] | None,
) -> Figure:
    """Draw the panels of running totals, of the size of the configuration."""
    config = config or PlotConfig()
    _apply_style(config)
    _check_observed_keywords(observed_keywords, [panel.observed for panel in panels])
    figure, grid = _axes_of(
        [panel.series for panel in panels], config, axes, config.figsize
    )
    for ax, panel in zip(grid, panels, strict=True):
        _draw_panel(
            ax, panel, keywords, band_keywords or {}, observed_keywords or {}, "Step"
        )
        ax.legend()
    _finish(figure, output_file, config, "Cumulative")
    return figure


def _compared_series_figure(
    panels: list[_panels.ComparedPanel],
    model: "Model | None",
    config: PlotConfig,
    show_legend: bool,
    position_label: PositionLabel | None,
    tick_every: float | None,
    x_label: str,
    axes: Figure | None,
    keywords: dict[str, LineKeywords],
    band_keywords: dict[str, LineKeywords],
    observed_keywords: dict[str, LineKeywords],
) -> Figure:
    """Draw the panels of series of a comparison."""
    figure, grid = _axes_of([panel.series for panel in panels], config, axes)
    for ax, panel in zip(grid, panels, strict=True):
        _draw_compared_panel(
            ax, panel, keywords, band_keywords, observed_keywords, x_label
        )
        positions = sorted({at for line in panel.lines for at in line.positions})
        _label_positions(ax, positions, position_label, tick_every, model)
        if show_legend:
            ax.legend()
    return figure


def _compared_observations_figure(
    panels: list[ComparedObservationPanel],
    model: "Model | None",
    config: PlotConfig,
    show_legend: bool,
    position_label: PositionLabel | None,
    tick_every: float | None,
    x_label: str,
    axes: Figure | None,
    keywords: dict[str, LineKeywords],
    window_style: WindowStyle,
    band_keywords: dict[str, LineKeywords],
    observed_keywords: dict[str, LineKeywords],
) -> Figure:
    """Draw the panels of observed series of a comparison."""
    figure, grid = _axes_of([panel.series for panel in panels], config, axes)
    for ax, panel in zip(grid, panels, strict=True):
        for index, (trace, band) in enumerate(
            zip(panel.models, panel.bands, strict=True)
        ):
            _draw_observation_model(
                ax,
                trace,
                panel.windows,
                band,
                keywords,
                window_style,
                band_keywords,
                f"C{index}",
            )
        _draw_observed(ax, panel.observed, observed_keywords)
        _label_panel(ax, panel, x_label)
        _label_positions(
            ax, panel.observed.positions, position_label, tick_every, model
        )
        if show_legend:
            ax.legend()
    return figure


@_scoped_style
def observations_figure(
    panels: list[ObservationPanel],
    model: "Model | None",
    output_file: str | None,
    config: PlotConfig | None,
    show_legend: bool,
    position_label: PositionLabel | None,
    tick_every: float | None,
    x_label: str,
    axes: Figure | None,
    keywords: dict[str, LineKeywords],
    window_style: WindowStyle,
    band_keywords: dict[str, LineKeywords] | None,
    observed_keywords: dict[str, LineKeywords] | None,
) -> Figure:
    """Draw the panels of observed series."""
    config = config or PlotConfig()
    _apply_style(config)
    _check_window_style(window_style)
    _check_observed_label(observed_keywords)
    figure, grid = _axes_of([panel.series for panel in panels], config, axes)
    for ax, panel in zip(grid, panels, strict=True):
        _draw_observation_panel(
            ax,
            panel,
            keywords,
            window_style,
            band_keywords or {},
            observed_keywords or {},
            x_label,
        )
        _label_positions(ax, panel.model.positions, position_label, tick_every, model)
        if show_legend:
            ax.legend()
    _finish(figure, output_file, config, "Observations")
    return figure


@_scoped_style
def chart_figure(
    charts: list[Chart],
    output_file: str | None,
    config: PlotConfig | None,
    axes: Figure | None,
    name: str,
) -> Figure:
    """Draw the charts of a result, one panel each, as the figure `name`."""
    config = config or PlotConfig()
    _apply_style(config)
    figure, grid = _axes_of([chart.name for chart in charts], config, axes)
    for ax, chart in zip(grid, charts, strict=True):
        _draw_chart(ax, chart)
    _finish(figure, output_file, config, name)
    return figure


def _draw_chart(ax: Axes, chart: Chart) -> None:
    """Draw the marks, the rules and the labels of one chart."""
    for mark in chart.marks:
        _draw_mark(ax, mark)
    for rule in chart.rules:
        if rule.vertical:
            ax.axvline(
                rule.at, color="grey", linestyle=rule.style, linewidth=rule.width
            )
        else:
            ax.axhline(
                rule.at, color="grey", linestyle=rule.style, linewidth=rule.width
            )
    if chart.ticks is not None:
        ax.set_xticks(range(len(chart.ticks)))
        ax.set_xticklabels(chart.ticks)
    if chart.y_ticks is not None:
        ax.set_yticks(range(len(chart.y_ticks)))
        ax.set_yticklabels(chart.y_ticks)
    if chart.x_label is not None:
        ax.set_xlabel(chart.x_label)
    ax.set_ylabel(chart.y_label)
    if chart.y_limits is not None:
        ax.set_ylim(*chart.y_limits)
    ax.set_title(chart.name)
    if chart.legend:
        ax.legend()


def _draw_mark(ax: Axes, mark: Line | Point | Bars | Interval) -> None:
    """Draw one mark of a chart."""
    if isinstance(mark, Line):
        ax.plot(
            mark.positions,
            mark.values,
            marker="o",
            label=mark.label,
            markersize=mark.size,
        )
    elif isinstance(mark, Point):
        ax.scatter([mark.position], [mark.value], label=mark.label)
        ax.annotate(mark.label, (mark.position, mark.value))
    elif isinstance(mark, Interval):
        _draw_interval(ax, mark)
    else:
        ax.bar(
            mark.places,
            mark.heights,
            mark.width,
            yerr=mark.errors,
            capsize=3,
            label=mark.label,
        )


def _draw_interval(ax: Axes, mark: Interval) -> None:
    """Draw an interval: a line between its ends and a point at its centre."""
    color = "grey" if mark.muted else "C0"
    span = [mark.lower, mark.upper]
    across = [mark.position, mark.position]
    ends, centre = (
        ((span, across), ([mark.centre], [mark.position]))
        if mark.horizontal
        else ((across, span), ([mark.position], [mark.centre]))
    )
    ax.plot(*ends, color=color, linewidth=2, solid_capstyle="round")
    ax.plot(*centre, marker="o", linestyle="none", color=color, label=mark.label)


def _draw_observation_panel(
    ax: Axes,
    panel: ObservationPanel,
    keywords: dict[str, LineKeywords],
    window_style: WindowStyle,
    band_keywords: dict[str, LineKeywords],
    observed_keywords: dict[str, LineKeywords],
    x_label: str,
) -> None:
    """
    Draw one observed series: the model value of each observation, its band,
    the observed values, styled by `observed_keywords`, and the labels.
    """
    _draw_observation_model(
        ax,
        panel.model,
        panel.windows,
        panel.band,
        keywords,
        window_style,
        band_keywords,
    )
    _draw_observed(ax, panel.observed, observed_keywords)
    _label_panel(ax, panel, x_label)


def _check_window_style(window_style: str) -> None:
    """Refuse a `window_style` that is neither ``"steps"`` nor ``"points"``."""
    if window_style not in ("steps", "points"):
        raise ValueError(
            f"`window_style` is 'steps' or 'points', not {window_style!r}."
        )


def _draw_observation_model(
    ax: Axes,
    model: _panels.Trace,
    windows: list[float | None],
    band: _panels.Band | None,
    keywords: dict[str, LineKeywords],
    window_style: WindowStyle,
    band_keywords: dict[str, LineKeywords],
    color: ColorType | None = None,
) -> None:
    """
    Draw the model value of each observation and its band, in `color` or in
    the next color of the cycle.

    With ``"steps"``, a value with a window is a total over
    ``(at - window, at]``: a step over its window with a marker at ``at``,
    and its band a rectangle over the same window. With ``"points"``, it is
    a marker at ``at``, which carries the label of the model, and the band
    of every value is one area filled through the values at their ``at``. A
    value with no window is a marker; a dotted line joins these markers only
    as a guide, and their band is filled between them. `keywords` go to the
    steps, or to the markers with ``"points"``, and to the guide;
    `band_keywords` go to the band. The markers and the band take the colour
    of the model.
    """
    points = list(zip(model.positions, windows, model.values, range(len(model.values))))
    windowed = [(at, window, value, i) for at, window, value, i in points if window]
    single = [(at, value, i) for at, window, value, i in points if not window]
    if window_style == "points":
        _draw_points(ax, model, single, band, keywords, band_keywords, color)
        return
    lines = []
    if windowed:
        xs: list[float] = []
        ys: list[float] = []
        for at, window, value, _ in windowed:
            xs += [commol_rs.calibration.window_start(at, window), at, math.nan]
            ys += [value, value, math.nan]
        (steps,) = ax.plot(xs, ys, label=model.label, color=color)
        lines.append(steps)
    if single:
        (guide,) = ax.plot(
            [at for at, _, _ in single],
            [value for _, value, _ in single],
            linestyle=":",
            linewidth=1,
            color=lines[0].get_color() if lines else color,
            label="_nolegend_" if lines else model.label,
        )
        lines.append(guide)
    for line in lines:
        line.set(**keywords)
    color = lines[0].get_color()
    ax.plot(
        model.positions,
        model.values,
        marker="o",
        linestyle="none",
        color=color,
        label="_nolegend_",
    )
    if band is not None:
        if windowed:
            bars = ax.bar(
                [
                    commol_rs.calibration.window_start(at, window)
                    for at, window, _, _ in windowed
                ],
                [band.upper[i] - band.lower[i] for _, _, _, i in windowed],
                width=[window for _, window, _, _ in windowed],
                bottom=[band.lower[i] for _, _, _, i in windowed],
                align="edge",
                color=color,
                alpha=0.3,
                label=band.label,
            )
            for bar in bars:
                bar.set(**band_keywords)
        if single:
            _fill(
                ax,
                _panels.Band(
                    [at for at, _, _ in single],
                    [band.lower[i] for _, _, i in single],
                    [band.upper[i] for _, _, i in single],
                    "_nolegend_" if windowed else band.label,
                ),
                color,
                band_keywords,
            )


def _draw_points(
    ax: Axes,
    model: _panels.Trace,
    single: list[tuple[float, float, int]],
    band: _panels.Band | None,
    keywords: dict[str, LineKeywords],
    band_keywords: dict[str, LineKeywords],
    color: ColorType | None,
) -> None:
    """
    Draw the model of `_draw_observation_model` with ``"points"``: a labelled
    marker at each value, the dotted guide of the values with no window
    (`single`), and one area through the whole band.
    """
    (markers,) = ax.plot(
        model.positions,
        model.values,
        marker="o",
        linestyle="none",
        color=color,
        label=model.label,
    )
    markers.set(**keywords)
    color = markers.get_color()
    if single:
        (guide,) = ax.plot(
            [at for at, _, _ in single],
            [value for _, value, _ in single],
            linestyle=":",
            linewidth=1,
            color=color,
            label="_nolegend_",
        )
        guide.set(**keywords)
    if band is not None:
        _fill(ax, band, color, band_keywords)


def _draw_panel(
    ax: Axes,
    panel: Panel,
    keywords: dict[str, LineKeywords],
    band_keywords: dict[str, LineKeywords],
    observed_keywords: dict[str, LineKeywords],
    x_label: str,
) -> None:
    """
    Draw one panel: its line, which takes `keywords`, its band, which takes
    `band_keywords`, its observed points, which take `observed_keywords`, its
    prediction intervals, in the style of commol, and its labels.
    """
    line = panel.line
    (drawn,) = ax.plot(line.positions, line.values, label=line.label)
    drawn.set(**keywords)
    if panel.band is not None:
        _fill(ax, panel.band, None, band_keywords)
    if panel.observed is not None:
        _draw_observed(ax, panel.observed, observed_keywords)
    if panel.intervals is not None and panel.prediction is not None:
        _fill(ax, panel.intervals)
        ax.plot(
            panel.prediction.positions,
            panel.prediction.values,
            linestyle="--",
            label=panel.prediction.label,
        )
    _label_panel(ax, panel, x_label)


def _draw_compared_panel(
    ax: Axes,
    panel: _panels.ComparedPanel,
    keywords: dict[str, LineKeywords],
    band_keywords: dict[str, LineKeywords],
    observed_keywords: dict[str, LineKeywords],
    x_label: str,
) -> None:
    """
    Draw one panel of a comparison: the line and the band of each result in
    its own color of the cycle (``C0``, ``C1``, …), the line styled by
    `keywords` and the band by `band_keywords`, the observed points, styled
    by `observed_keywords`, and the labels.
    """
    for index, (line, band) in enumerate(zip(panel.lines, panel.bands, strict=True)):
        color = f"C{index}"
        (drawn,) = ax.plot(line.positions, line.values, label=line.label, color=color)
        drawn.set(**keywords)
        if band is not None:
            _fill(ax, band, color, band_keywords)
    if panel.observed is not None:
        _draw_observed(ax, panel.observed, observed_keywords)
    _label_panel(ax, panel, x_label)


OBSERVED_STYLE: dict[str, LineKeywords] = {
    "color": "red",
    "s": 30,
    "alpha": 0.7,
    "zorder": 5,
}
"""The style of the observed points, which `observed_keywords` replace one by
one."""


def _draw_observed(
    ax: Axes, observed: _panels.Trace, keywords: dict[str, LineKeywords]
) -> None:
    """
    Draw the observed values as points, in the style of `OBSERVED_STYLE`
    with each of `keywords` in place of its default, under the label of
    commol.

    matplotlib checks each keyword of `keywords` when it draws: the stub of
    `Axes.scatter` types each one, and a dict of the caller has one type for
    all.
    """
    scatter = cast("Callable[..., PathCollection]", ax.scatter)
    scatter(
        observed.positions,
        observed.values,
        label=observed.label,
        **(OBSERVED_STYLE | keywords),
    )


def _check_observed_label(keywords: dict[str, LineKeywords] | None) -> None:
    """Refuse `observed_keywords` that hold ``label``."""
    if keywords is not None and "label" in keywords:
        raise ValueError(
            "commol sets the label of the observed points, which the legend "
            "shows: give `observed_keywords` no `label`."
        )


def _check_observed_keywords(
    keywords: dict[str, LineKeywords] | None,
    observed: Sequence[_panels.Trace | None],
) -> None:
    """
    Refuse `observed_keywords` that hold ``label``, or that a figure with no
    observed points (`observed`, of each panel) is given.
    """
    _check_observed_label(keywords)
    if keywords is not None and all(trace is None for trace in observed):
        raise ValueError(
            "The figure has no observed points to style with "
            "`observed_keywords`: give `observed_data`, or no "
            "`observed_keywords`."
        )


def _label_panel(
    ax: Axes,
    panel: Panel | _panels.ComparedPanel | ObservationPanel | ComparedObservationPanel,
    x_label: str,
) -> None:
    """
    Label a panel: the id of its series as the label of its `Axes`, the
    axes, the title and the grid.
    """
    ax.set_label(panel.series)
    ax.set_xlabel(x_label)
    ax.set_ylabel(panel.unit)
    ax.set_title(panel.name)
    ax.grid(True, alpha=0.3)


def _fill(
    ax: Axes,
    band: _panels.Band,
    color: ColorType | None = None,
    keywords: dict[str, LineKeywords] | None = None,
) -> None:
    """Fill a band, in `color` or in the next color of the cycle, styled by
    `keywords`."""
    area = ax.fill_between(
        band.positions,
        band.lower,
        band.upper,
        alpha=0.3,
        color=color,
        label=band.label,
    )
    area.set(**(keywords or {}))


def _apply_style(config: PlotConfig) -> None:
    """
    Apply the matplotlib style of `config`.

    It sets `matplotlib.rcParams`, so only a function under `_scoped_style`
    calls it: the style stays in the figure of that function.
    """
    if config.style:
        plt.style.use(config.style)


def _axes_of(
    ids: Sequence[str],
    config: PlotConfig,
    axes: Figure | None,
    figsize: tuple[float, float] | None = None,
) -> tuple[Figure, list[Axes]]:
    """
    The figure and the panel of each id.

    With `axes`, the panel of an id is the `Axes` of that figure whose label
    is the id. Otherwise a new figure of the layout of `config`, of `figsize`
    or of the size of its panels, whose panels beyond the ids are hidden.

    Raises
    ------
    ValueError
        If `axes` has no panel of an id.
    """
    if axes is not None:
        by_label = {ax.get_label(): ax for ax in axes.axes}
        missing = [series_id for series_id in ids if series_id not in by_label]
        if missing:
            raise ValueError(
                f"The figure has no panel of {missing}. Its panels: "
                f"{[label for label in by_label if label]}."
            )
        return axes, [by_label[series_id] for series_id in ids]
    rows, cols = config.layout or _layout(len(ids))
    figure, grid = plt.subplots(
        rows,
        cols,
        figsize=figsize or (cols * 4.5, rows * 3.5 + 1.0),
        dpi=config.dpi,
        squeeze=False,
    )
    panels = list(grid.flat)
    for ax, series_id in zip(panels, ids, strict=False):
        ax.set_label(series_id)
    for ax in panels[len(ids) :]:
        ax.set_visible(False)
    return figure, panels[: len(ids)]


def _layout(count: int) -> tuple[int, int]:
    """The rows and columns of a figure of `count` panels."""
    if count == 1:
        return (1, 1)
    if count == 2:
        return (1, 2)
    if count <= 4:
        return (2, 2)
    cols = math.ceil(math.sqrt(count))
    return (math.ceil(count / cols), cols)


def _finish(
    figure: Figure, output_file: str | None, config: PlotConfig, name: str
) -> None:
    """Lay the figure out, and save it to `output_file` when there is one."""
    figure.tight_layout()
    if output_file:
        figure.savefig(output_file, dpi=config.dpi, bbox_inches="tight")
        logger.info(f"{name} figure saved to {output_file}")


def _label_positions(
    ax: Axes,
    positions: Sequence[float],
    position_label: PositionLabel | None,
    tick_every: float | None,
    model: "Model | None",
) -> None:
    """
    Label the x axis with `position_label`, or with dates on a dated axis.

    With no `position_label` and a model with an origin, a tick shows the
    date of its position: at the plotted positions `tick_every` apart, or at
    the ticks matplotlib places when `tick_every` is None. With neither, the
    ticks show the position.
    """
    if position_label is None:
        if model is None or model.origin is None:
            return
        axis = model.axis_units()
        if tick_every is None:
            ax.xaxis.set_major_formatter(
                FuncFormatter(lambda at, _: _date_label(axis, at))
            )
            ax.tick_params(axis="x", labelrotation=45)
            return
        position_label = functools.partial(_date_label, axis)
    _apply_x_labels(ax, positions, position_label, tick_every)


def _apply_x_labels(
    ax: Axes,
    positions: Sequence[float],
    position_label: PositionLabel,
    tick_every: float | None,
) -> None:
    """
    Label the x axis at the plotted positions `tick_every` apart.

    The tick grid is phased to the first plotted position rather than to
    position 0: a series read at its observations is plotted at their
    positions, so anchoring at 0 would put ticks on positions that carry no
    plotted point.
    """
    if tick_every is not None and positions:
        anchor = positions[0]
        windows_in = commol_rs.calibration.windows_in
        ticks = [
            position
            for position in positions
            if windows_in(position - anchor, tick_every).is_integer()
        ]
    else:
        ticks = list(positions)
    ax.set_xticks(ticks)
    ax.set_xticklabels(
        [position_label(position) for position in ticks], rotation=45, ha="right"
    )


def _date_label(axis: "AxisUnits", position: float) -> str:
    """The date of a position, with its time when it is not midnight."""
    moment = axis.moment_of(position)
    if moment.time() == time():
        return moment.date().isoformat()
    return moment.isoformat(sep=" ")
