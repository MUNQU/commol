# Plotting API

[Back to API Reference](https://munqu.github.io/commol/latest/api/index.md)

The module `commol.plotting`: `plot_compared`, `plot_forest`, the style of a figure, `PlotConfig`, and `SeriesSum`, a panel that draws the sum of several series. The figures are read from the results they draw, and return a matplotlib `Figure`. `results.plot`, `replicates.plot` and `predictive.plot` give the figures of a run, of replicates and of a predictive: `plot.series()`, `plot.cumulative()` and `plot.observations()`; each accessor is on the page of the object that gives it: [Simulation](https://munqu.github.io/commol/latest/api/simulation/index.md) and [Uncertainty](https://munqu.github.io/commol/latest/api/uncertainty/index.md). The results of PRCC, Morris, Sobol and polynomial chaos, and the result of a profile likelihood, draw their figure with `plot()`. `plot_compared` draws several runs, replicates or predictives on the same panels, and `plot_forest` the central values and intervals of several results, one panel per quantity. The figures need the optional extra `commol[plot]`. Guide: [Plotting](https://munqu.github.io/commol/latest/guide/simulations/#plotting).

## plot_compared

```python
plot_compared(results: Mapping[str, Plotted], series: list[str | SeriesSum] | None = None, window: float | None = None, observed_data: list[ObservedDataPoint] | None = None, panels: Literal['series', 'observations'] = 'series', axes: Figure | None = None, output_file: str | None = None, config: PlotConfig | None = None, show_legend: bool = True, position_label: Callable[[float], str] | None = None, tick_every: float | None = None, x_label: str = 'Step', confidence_level: float = 0.95, window_style: Literal['steps', 'points'] = 'steps', band_keywords: dict[str, str | int | float | bool | None] | None = None, observed_keywords: dict[str, str | int | float | bool | None] | None = None, **kwargs: str | int | float | bool | None) -> Figure
```

Draw several results of the same model on the same panels, one panel per series or one per observed series.

Each panel has one line per result, labelled with its key and in the same color in every panel (`C0` for the first key, `C1` for the second, …). Replicates show their mean and the band of the replicates, and a predictive the weighted median of its draws and their band, in the color of their key. The observations are drawn once.

Parameters:

| Name                | Type                                | Description                                                                                                                                                                                                                                                                 | Default                                                                                                                                                                                                                                                                                                                     |
| ------------------- | ----------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `results`           | \`Mapping\[str, SimulationResults   | SimulationReplicates                                                                                                                                                                                                                                                        | Predictive\]\`                                                                                                                                                                                                                                                                                                              |
| `series`            | \`list\[str                         | SeriesSum\]                                                                                                                                                                                                                                                                 | None\`                                                                                                                                                                                                                                                                                                                      |
| `window`            | \`float                             | None\`                                                                                                                                                                                                                                                                      | The length of a window on the axis. Each line is then the gain of the series over each complete window, as Simulation.windowed_totals reads it, at the end of the window; a band is the band of these gains. If None, each line is the line of the plot.series of its result with observed_data. Only with panels="series". |
| `observed_data`     | \`list[ObservedDataPoint]           | None\`                                                                                                                                                                                                                                                                      | Observations, each drawn once as a point on the panel of its label. Without window, they also set how each line is read, as in ResultsPlot.series.                                                                                                                                                                          |
| `panels`            | `Literal['series', 'observations']` | "series": one panel per entry of series. "observations": one panel per label of observed_data, with each result read only at the observations, through the observation operator of each one, as ResultsPlot.observations reads one result.                                  | `'series'`                                                                                                                                                                                                                                                                                                                  |
| `axes`              | \`Figure                            | None\`                                                                                                                                                                                                                                                                      | A figure of commol to draw on: each series is drawn on its panel, the Axes whose label is the id of the series (or the label of the observed series). If None, a new figure.                                                                                                                                                |
| `output_file`       | \`str                               | None\`                                                                                                                                                                                                                                                                      | Path to save the figure to. If None, the figure is only returned.                                                                                                                                                                                                                                                           |
| `config`            | \`PlotConfig                        | None\`                                                                                                                                                                                                                                                                      | Layout and style. If None, the defaults.                                                                                                                                                                                                                                                                                    |
| `show_legend`       | `bool`                              | Whether each panel shows its legend.                                                                                                                                                                                                                                        | `True`                                                                                                                                                                                                                                                                                                                      |
| `position_label`    | \`Callable\[[float], str\]          | None\`                                                                                                                                                                                                                                                                      | Turns a position into a tick label, as in ResultsPlot.series.                                                                                                                                                                                                                                                               |
| `tick_every`        | \`float                             | None\`                                                                                                                                                                                                                                                                      | The distance between labelled positions, as in ResultsPlot.series.                                                                                                                                                                                                                                                          |
| `x_label`           | `str`                               | The label of the x axis.                                                                                                                                                                                                                                                    | `'Step'`                                                                                                                                                                                                                                                                                                                    |
| `confidence_level`  | `float`                             | The level of the bands of replicates and predictives, strictly between 0 and 1.                                                                                                                                                                                             | `0.95`                                                                                                                                                                                                                                                                                                                      |
| `window_style`      | `Literal['steps', 'points']`        | How a value with a window is drawn, as in ResultsPlot.observations: a step over its window, or a marker at at over one band filled through the values at their at. Only read with panels="observations"; the lines of panels="series" already join the ends of the windows. | `'steps'`                                                                                                                                                                                                                                                                                                                   |
| `band_keywords`     | \`dict\[str, str                    | int                                                                                                                                                                                                                                                                         | float                                                                                                                                                                                                                                                                                                                       |
| `observed_keywords` | \`dict\[str, str                    | int                                                                                                                                                                                                                                                                         | float                                                                                                                                                                                                                                                                                                                       |
| `**kwargs`          | \`str                               | int                                                                                                                                                                                                                                                                         | float                                                                                                                                                                                                                                                                                                                       |

Returns:

| Type     | Description            |
| -------- | ---------------------- |
| `Figure` | The matplotlib figure. |

Raises:

| Type          | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `ValueError`  | If there are no results; a result does not have the outputs of the first (the message names its key and the outputs that differ); a SeriesSum of series has the label of an output, of a bin or accumulator id or of another sum, or sums an output twice; window is not positive; the confidence level is out of range; axes has no panel of a series; panels is neither "series" nor "observations"; window_style is neither "steps" nor "points"; observed_keywords hold label, or, with panels="series", are given with no observations to draw; or, with panels="observations", series or window is given, there are no observations, or a result has no value at the position of an observation or at the start of its window. |
| `KeyError`    | If an entry of series, or a series of a SeriesSum, is neither an output nor a bin or accumulator id of the model.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `ImportError` | If matplotlib is not installed (pip install 'commol[plot]').                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |

Examples:

```pycon
>>> figure = plot_compared({"k1 = 0.3": results, "k1 = 0.5": faster})
>>> checked = plot_compared(
...     {"k1 = 0.3": results, "k1 = 0.5": faster},
...     observed_data=observed,
...     panels="observations",
... )
```

Source code in `commol/plotting/compared.py`

```python
def plot_compared(
    results: "Mapping[str, Plotted]",
    series: "list[str | SeriesSum] | None" = None,
    window: float | None = None,
    observed_data: "list[ObservedDataPoint] | None" = None,
    panels: Literal["series", "observations"] = "series",
    axes: "Figure | None" = None,
    output_file: str | None = None,
    config: "PlotConfig | None" = None,
    show_legend: bool = True,
    position_label: Callable[[float], str] | None = None,
    tick_every: float | None = None,
    x_label: str = "Step",
    confidence_level: float = 0.95,
    window_style: Literal["steps", "points"] = "steps",
    band_keywords: dict[str, str | int | float | bool | None] | None = None,
    observed_keywords: dict[str, str | int | float | bool | None] | None = None,
    **kwargs: str | int | float | bool | None,
) -> "Figure":
    """
    Draw several results of the same model on the same panels, one panel per
    series or one per observed series.

    Each panel has one line per result, labelled with its key and in the
    same color in every panel (``C0`` for the first key, ``C1`` for the
    second, …). Replicates show their mean and the band of the replicates,
    and a predictive the weighted median of its draws and their band, in the
    color of their key. The observations are drawn once.

    Parameters
    ----------
    results : Mapping[str, SimulationResults | SimulationReplicates | Predictive]
        The results, by the label of their lines. Each has the outputs of
        the first; the model of the first names the series.
    series : list[str | SeriesSum] | None
        What to draw, one panel each, as in ``ResultsPlot.series``: an
        output, a bin or accumulator id, or a `SeriesSum`, whose line in each
        result is the sum of its series and whose band is the band of the
        sums of each replicate or draw. If None, every output. Only with
        ``panels="series"``.
    window : float | None
        The length of a window on the axis. Each line is then the gain of
        the series over each complete window, as `Simulation.windowed_totals`
        reads it, at the end of the window; a band is the band of these
        gains. If None, each line is the line of the ``plot.series`` of its
        result with `observed_data`. Only with ``panels="series"``.
    observed_data : list[ObservedDataPoint] | None
        Observations, each drawn once as a point on the panel of its label.
        Without `window`, they also set how each line is read, as in
        ``ResultsPlot.series``.
    panels : Literal["series", "observations"]
        ``"series"``: one panel per entry of `series`. ``"observations"``:
        one panel per label of `observed_data`, with each result read only
        at the observations, through the observation operator of each one,
        as ``ResultsPlot.observations`` reads one result.
    axes : Figure | None
        A figure of commol to draw on: each series is drawn on its panel,
        the `Axes` whose label is the id of the series (or the label of the
        observed series). If None, a new figure.
    output_file : str | None
        Path to save the figure to. If None, the figure is only returned.
    config : PlotConfig | None
        Layout and style. If None, the defaults.
    show_legend : bool
        Whether each panel shows its legend.
    position_label : Callable[[float], str] | None
        Turns a position into a tick label, as in ``ResultsPlot.series``.
    tick_every : float | None
        The distance between labelled positions, as in
        ``ResultsPlot.series``.
    x_label : str
        The label of the x axis.
    confidence_level : float
        The level of the bands of replicates and predictives, strictly
        between 0 and 1.
    window_style : Literal["steps", "points"]
        How a value with a window is drawn, as in
        ``ResultsPlot.observations``: a step over its window, or a marker at
        ``at`` over one band filled through the values at their ``at``. Only
        read with ``panels="observations"``; the lines of
        ``panels="series"`` already join the ends of the windows.
    band_keywords : dict[str, str | int | float | bool | None] | None
        Passed to the band of each replicates and predictive, which keeps
        the color of its key: as in ``ReplicatesPlot.series`` with
        ``panels="series"``, with or without `window`, and as in
        ``ReplicatesPlot.observations`` with ``panels="observations"``. A
        run has no band.
    observed_keywords : dict[str, str | int | float | bool | None] | None
        The style of the observed points, as in ``ResultsPlot.series``.
    **kwargs : str | int | float | bool | None
        Passed to ``Axes.plot`` for the line of each result, such as
        ``linewidth``; with ``panels="observations"``, as in
        ``ResultsPlot.observations``.

    Returns
    -------
    Figure
        The matplotlib figure.

    Raises
    ------
    ValueError
        If there are no results; a result does not have the outputs of the
        first (the message names its key and the outputs that differ);
        a `SeriesSum` of ``series`` has the label of an output, of a bin
        or accumulator id or of another sum, or sums an output twice;
        `window` is not positive; the confidence level is out of range;
        ``axes`` has no panel of a series; `panels` is neither ``"series"``
        nor ``"observations"``; `window_style` is neither ``"steps"`` nor
        ``"points"``; `observed_keywords` hold ``label``, or, with
        ``panels="series"``, are given with no observations to draw; or,
        with ``panels="observations"``, `series` or `window` is given, there
        are no observations, or a result has no value at the position of an
        observation or at the start of its window.
    KeyError
        If an entry of ``series``, or a series of a `SeriesSum`, is neither
        an output nor a bin or accumulator id of the model.
    ImportError
        If matplotlib is not installed (``pip install 'commol[plot]'``).

    Examples
    --------
    >>> figure = plot_compared({"k1 = 0.3": results, "k1 = 0.5": faster})
    >>> checked = plot_compared(
    ...     {"k1 = 0.3": results, "k1 = 0.5": faster},
    ...     observed_data=observed,
    ...     panels="observations",
    ... )
    """
    from commol.plotting.figures import _compared_series

    return _compared_series(
        results,
        series=series,
        window=window,
        observed_data=observed_data,
        panels=panels,
        axes=axes,
        output_file=output_file,
        config=config,
        show_legend=show_legend,
        position_label=position_label,
        tick_every=tick_every,
        x_label=x_label,
        confidence_level=confidence_level,
        window_style=window_style,
        band_keywords=band_keywords,
        observed_keywords=observed_keywords,
        **kwargs,
    )
```

## plot_forest

```python
plot_forest(estimates: Mapping[str, Mapping[str, _Estimate]], reference: float | None = None, highlight: str | None = None, axes: Figure | None = None, output_file: str | None = None, config: PlotConfig | None = None) -> Figure
```

Draw a forest plot: one panel per quantity and one row per result, with the central value as a point and its interval as a line.

The rows run from top to bottom in the order in which they first appear, and every panel names them. A quantity with no estimate of a row leaves that row empty. Each interval is drawn as given: the figure computes no quantile, so the level is the one each estimate was computed at.

Parameters:

| Name          | Type                                   | Description                                                                                                                                                                                                                                                                                                                                       | Default                                                                                                           |
| ------------- | -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `estimates`   | `Mapping[str, Mapping[str, estimate]]` | For each quantity, the title of its panel, the estimate of each row. An estimate is an object with median, lower and upper (ParameterSample.summary(level)[name], a summary of Scenarios.summary or Scenarios.compare), a mapping with median, ci_lower and ci_upper (member_statistics, a block of a report), or a tuple (centre, lower, upper). | *required*                                                                                                        |
| `reference`   | \`float                                | None\`                                                                                                                                                                                                                                                                                                                                            | Where to draw a dashed grey rule across every panel, such as 0. If None, no rule.                                 |
| `highlight`   | \`str                                  | None\`                                                                                                                                                                                                                                                                                                                                            | A row drawn in the first color of the style (C0), the other rows in grey. If None, every row is C0.               |
| `axes`        | \`Figure                               | None\`                                                                                                                                                                                                                                                                                                                                            | A figure of commol to draw on: each quantity is drawn on the Axes whose label is its name. If None, a new figure. |
| `output_file` | \`str                                  | None\`                                                                                                                                                                                                                                                                                                                                            | Path to save the figure to. If None, the figure is only returned.                                                 |
| `config`      | \`PlotConfig                           | None\`                                                                                                                                                                                                                                                                                                                                            | Layout and style. If None, the defaults, with the panels in one row.                                              |

Returns:

| Type     | Description            |
| -------- | ---------------------- |
| `Figure` | The matplotlib figure. |

Raises:

| Type          | Description                                                                                                                                                                                                                                                                                                   |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ValueError`  | If there are no quantities, a quantity has no rows, highlight is not a row, axes has no panel of a quantity, or an estimate has no interval (a summary of one run), a centre outside its ends, a mapping without one of its keys or a tuple not of three values (the message names the quantity and the row). |
| `ImportError` | If matplotlib is not installed (pip install 'commol[plot]').                                                                                                                                                                                                                                                  |

Examples:

```pycon
>>> figure = plot_forest(
...     {"k1": {"bootstrap": bootstrap_summary["k1"], "by hand": (0.4, 0.3, 0.5)}},
...     reference=0.0,
...     highlight="bootstrap",
... )
```

Source code in `commol/plotting/forest.py`

```python
def plot_forest(
    estimates: Mapping[str, Mapping[str, _Estimate]],
    reference: float | None = None,
    highlight: str | None = None,
    axes: "Figure | None" = None,
    output_file: str | None = None,
    config: "PlotConfig | None" = None,
) -> "Figure":
    """
    Draw a forest plot: one panel per quantity and one row per result, with
    the central value as a point and its interval as a line.

    The rows run from top to bottom in the order in which they first appear,
    and every panel names them. A quantity with no estimate of a row leaves
    that row empty. Each interval is drawn as given: the figure computes no
    quantile, so the level is the one each estimate was computed at.

    Parameters
    ----------
    estimates : Mapping[str, Mapping[str, estimate]]
        For each quantity, the title of its panel, the estimate of each row.
        An estimate is an object with ``median``, ``lower`` and ``upper``
        (``ParameterSample.summary(level)[name]``, a summary of
        ``Scenarios.summary`` or ``Scenarios.compare``), a mapping with
        ``median``, ``ci_lower`` and ``ci_upper`` (``member_statistics``, a
        block of a report), or a tuple ``(centre, lower, upper)``.
    reference : float | None
        Where to draw a dashed grey rule across every panel, such as 0. If
        None, no rule.
    highlight : str | None
        A row drawn in the first color of the style (``C0``), the other rows
        in grey. If None, every row is ``C0``.
    axes : Figure | None
        A figure of commol to draw on: each quantity is drawn on the `Axes`
        whose label is its name. If None, a new figure.
    output_file : str | None
        Path to save the figure to. If None, the figure is only returned.
    config : PlotConfig | None
        Layout and style. If None, the defaults, with the panels in one row.

    Returns
    -------
    Figure
        The matplotlib figure.

    Raises
    ------
    ValueError
        If there are no quantities, a quantity has no rows, `highlight` is not
        a row, ``axes`` has no panel of a quantity, or an estimate has no
        interval (a summary of one run), a centre outside its ends, a mapping
        without one of its keys or a tuple not of three values (the message
        names the quantity and the row).
    ImportError
        If matplotlib is not installed (``pip install 'commol[plot]'``).

    Examples
    --------
    >>> figure = plot_forest(
    ...     {"k1": {"bootstrap": bootstrap_summary["k1"], "by hand": (0.4, 0.3, 0.5)}},
    ...     reference=0.0,
    ...     highlight="bootstrap",
    ... )
    """
    from commol.plotting.config import PlotConfig
    from commol.plotting.figures import chart_figure

    charts = forest_charts(estimates, reference, highlight)
    config = config or PlotConfig()
    if config.layout is None:
        config = config.model_copy(update={"layout": (1, len(charts))})
    return chart_figure(charts, output_file, config, axes, "Forest")
```

## plot

```python
plot(output_file: str | None = None, config: PlotConfig | None = None, x_label: str = 'Step', axes: Figure | None = None) -> Figure
```

Draw the PRCC of each input: one panel per series.

A series of a `Trajectory` draws one line per input over its positions; any other quantity draws one bar per input.

Parameters:

| Name          | Type         | Description                                         | Default                                                                                                             |
| ------------- | ------------ | --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `output_file` | \`str        | None\`                                              | Path to save the figure to. If None, the figure is only returned.                                                   |
| `config`      | \`PlotConfig | None\`                                              | Layout and style. If None, the defaults.                                                                            |
| `x_label`     | `str`        | The label of the x axis of a series over positions. | `'Step'`                                                                                                            |
| `axes`        | \`Figure     | None\`                                              | A figure of commol to draw on: each panel is the Axes whose label is the name of its series. If None, a new figure. |

Returns:

| Type     | Description            |
| -------- | ---------------------- |
| `Figure` | The matplotlib figure. |

Raises:

| Type          | Description                                                  |
| ------------- | ------------------------------------------------------------ |
| `ValueError`  | If axes has no panel of a series.                            |
| `ImportError` | If matplotlib is not installed (pip install 'commol[plot]'). |

Source code in `commol/sensitivity/results.py`

```python
def plot(
    self,
    output_file: str | None = None,
    config: "PlotConfig | None" = None,
    x_label: str = "Step",
    axes: "Figure | None" = None,
) -> "Figure":
    """
    Draw the PRCC of each input: one panel per series.

    A series of a `Trajectory` draws one line per input over its
    positions; any other quantity draws one bar per input.

    Parameters
    ----------
    output_file : str | None
        Path to save the figure to. If None, the figure is only returned.
    config : PlotConfig | None
        Layout and style. If None, the defaults.
    x_label : str
        The label of the x axis of a series over positions.
    axes : Figure | None
        A figure of commol to draw on: each panel is the `Axes` whose
        label is the name of its series. If None, a new figure.

    Returns
    -------
    Figure
        The matplotlib figure.

    Raises
    ------
    ValueError
        If ``axes`` has no panel of a series.
    ImportError
        If matplotlib is not installed (``pip install 'commol[plot]'``).
    """
    from commol.sensitivity.plots import prcc_figure

    return prcc_figure(
        self, output_file=output_file, config=config, x_label=x_label, axes=axes
    )
```

## plot

```python
plot(output_file: str | None = None, config: PlotConfig | None = None, axes: Figure | None = None) -> Figure
```

Draw `σ` against `μ*` of each input: one panel per quantity, one labelled point per input.

An input far to the right matters; one high up acts through interactions or a non-linear effect.

Parameters:

| Name          | Type         | Description | Default                                                                                                                |
| ------------- | ------------ | ----------- | ---------------------------------------------------------------------------------------------------------------------- |
| `output_file` | \`str        | None\`      | Path to save the figure to. If None, the figure is only returned.                                                      |
| `config`      | \`PlotConfig | None\`      | Layout and style. If None, the defaults.                                                                               |
| `axes`        | \`Figure     | None\`      | A figure of commol to draw on: each panel is the Axes whose label is the label of its quantity. If None, a new figure. |

Returns:

| Type     | Description            |
| -------- | ---------------------- |
| `Figure` | The matplotlib figure. |

Raises:

| Type          | Description                                                  |
| ------------- | ------------------------------------------------------------ |
| `ValueError`  | If axes has no panel of a quantity.                          |
| `ImportError` | If matplotlib is not installed (pip install 'commol[plot]'). |

Source code in `commol/sensitivity/results.py`

```python
def plot(
    self,
    output_file: str | None = None,
    config: "PlotConfig | None" = None,
    axes: "Figure | None" = None,
) -> "Figure":
    """
    Draw ``σ`` against ``μ*`` of each input: one panel per quantity,
    one labelled point per input.

    An input far to the right matters; one high up acts through
    interactions or a non-linear effect.

    Parameters
    ----------
    output_file : str | None
        Path to save the figure to. If None, the figure is only returned.
    config : PlotConfig | None
        Layout and style. If None, the defaults.
    axes : Figure | None
        A figure of commol to draw on: each panel is the `Axes` whose
        label is the label of its quantity. If None, a new figure.

    Returns
    -------
    Figure
        The matplotlib figure.

    Raises
    ------
    ValueError
        If ``axes`` has no panel of a quantity.
    ImportError
        If matplotlib is not installed (``pip install 'commol[plot]'``).
    """
    from commol.sensitivity.plots import morris_figure

    return morris_figure(self, output_file=output_file, config=config, axes=axes)
```

## plot

```python
plot(output_file: str | None = None, config: PlotConfig | None = None, axes: Figure | None = None) -> Figure
```

Draw the first-order and total Sobol indices: one panel per quantity, one pair of bars per input, with their intervals.

Parameters:

| Name          | Type         | Description | Default                                                                                                                |
| ------------- | ------------ | ----------- | ---------------------------------------------------------------------------------------------------------------------- |
| `output_file` | \`str        | None\`      | Path to save the figure to. If None, the figure is only returned.                                                      |
| `config`      | \`PlotConfig | None\`      | Layout and style. If None, the defaults.                                                                               |
| `axes`        | \`Figure     | None\`      | A figure of commol to draw on: each panel is the Axes whose label is the label of its quantity. If None, a new figure. |

Returns:

| Type     | Description            |
| -------- | ---------------------- |
| `Figure` | The matplotlib figure. |

Raises:

| Type          | Description                                                  |
| ------------- | ------------------------------------------------------------ |
| `ValueError`  | If axes has no panel of a quantity.                          |
| `ImportError` | If matplotlib is not installed (pip install 'commol[plot]'). |

Source code in `commol/sensitivity/results.py`

```python
def plot(
    self,
    output_file: str | None = None,
    config: "PlotConfig | None" = None,
    axes: "Figure | None" = None,
) -> "Figure":
    """
    Draw the first-order and total Sobol indices: one panel per
    quantity, one pair of bars per input, with their intervals.

    Parameters
    ----------
    output_file : str | None
        Path to save the figure to. If None, the figure is only returned.
    config : PlotConfig | None
        Layout and style. If None, the defaults.
    axes : Figure | None
        A figure of commol to draw on: each panel is the `Axes` whose
        label is the label of its quantity. If None, a new figure.

    Returns
    -------
    Figure
        The matplotlib figure.

    Raises
    ------
    ValueError
        If ``axes`` has no panel of a quantity.
    ImportError
        If matplotlib is not installed (``pip install 'commol[plot]'``).
    """
    from commol.sensitivity.plots import sobol_figure

    return sobol_figure(self, output_file=output_file, config=config, axes=axes)
```

## plot

```python
plot(output_file: str | None = None, config: PlotConfig | None = None, axes: Figure | None = None) -> Figure
```

Draw the first-order and total Sobol indices of the expansion: one panel per quantity, one pair of bars per input.

Parameters:

| Name          | Type         | Description | Default                                                                                                                |
| ------------- | ------------ | ----------- | ---------------------------------------------------------------------------------------------------------------------- |
| `output_file` | \`str        | None\`      | Path to save the figure to. If None, the figure is only returned.                                                      |
| `config`      | \`PlotConfig | None\`      | Layout and style. If None, the defaults.                                                                               |
| `axes`        | \`Figure     | None\`      | A figure of commol to draw on: each panel is the Axes whose label is the label of its quantity. If None, a new figure. |

Returns:

| Type     | Description            |
| -------- | ---------------------- |
| `Figure` | The matplotlib figure. |

Raises:

| Type          | Description                                                  |
| ------------- | ------------------------------------------------------------ |
| `ValueError`  | If axes has no panel of a quantity.                          |
| `ImportError` | If matplotlib is not installed (pip install 'commol[plot]'). |

Source code in `commol/sensitivity/results.py`

```python
def plot(
    self,
    output_file: str | None = None,
    config: "PlotConfig | None" = None,
    axes: "Figure | None" = None,
) -> "Figure":
    """
    Draw the first-order and total Sobol indices of the expansion: one
    panel per quantity, one pair of bars per input.

    Parameters
    ----------
    output_file : str | None
        Path to save the figure to. If None, the figure is only returned.
    config : PlotConfig | None
        Layout and style. If None, the defaults.
    axes : Figure | None
        A figure of commol to draw on: each panel is the `Axes` whose
        label is the label of its quantity. If None, a new figure.

    Returns
    -------
    Figure
        The matplotlib figure.

    Raises
    ------
    ValueError
        If ``axes`` has no panel of a quantity.
    ImportError
        If matplotlib is not installed (``pip install 'commol[plot]'``).
    """
    from commol.sensitivity.plots import sobol_figure

    return sobol_figure(self, output_file=output_file, config=config, axes=axes)
```

## plot

```python
plot(output_file: str | None = None, config: PlotConfig | None = None, axes: Figure | None = None) -> Figure
```

Draw each profile: one panel per parameter or prediction, with the statistic of each point, the threshold, and the ends of the interval.

A profile that stays under the threshold up to a bound is open on that side; a flat one stays near 0 over its whole range.

Parameters:

| Name          | Type         | Description | Default                                                                                                              |
| ------------- | ------------ | ----------- | -------------------------------------------------------------------------------------------------------------------- |
| `output_file` | \`str        | None\`      | Path to save the figure to. If None, the figure is only returned.                                                    |
| `config`      | \`PlotConfig | None\`      | Layout and style. If None, the defaults.                                                                             |
| `axes`        | \`Figure     | None\`      | A figure of commol to draw on: each panel is the Axes whose label is the name of its profile. If None, a new figure. |

Returns:

| Type     | Description            |
| -------- | ---------------------- |
| `Figure` | The matplotlib figure. |

Raises:

| Type          | Description                                                  |
| ------------- | ------------------------------------------------------------ |
| `ValueError`  | If axes has no panel of a profile.                           |
| `ImportError` | If matplotlib is not installed (pip install 'commol[plot]'). |

Source code in `commol/profiles/results.py`

```python
def plot(
    self,
    output_file: str | None = None,
    config: "PlotConfig | None" = None,
    axes: "Figure | None" = None,
) -> "Figure":
    """
    Draw each profile: one panel per parameter or prediction, with the
    statistic of each point, the threshold, and the ends of the interval.

    A profile that stays under the threshold up to a bound is open on that
    side; a flat one stays near 0 over its whole range.

    Parameters
    ----------
    output_file : str | None
        Path to save the figure to. If None, the figure is only returned.
    config : PlotConfig | None
        Layout and style. If None, the defaults.
    axes : Figure | None
        A figure of commol to draw on: each panel is the `Axes` whose
        label is the name of its profile. If None, a new figure.

    Returns
    -------
    Figure
        The matplotlib figure.

    Raises
    ------
    ValueError
        If ``axes`` has no panel of a profile.
    ImportError
        If matplotlib is not installed (``pip install 'commol[plot]'``).
    """
    from commol.profiles.plots import profiles_figure

    return profiles_figure(self, output_file=output_file, config=config, axes=axes)
```

## PlotConfig

Bases: `BaseModel`

Configuration for plot layout and styling.

Attributes:

| Name      | Type                  | Description                                                                                                                |
| --------- | --------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| `figsize` | `tuple[float, float]` | Figure size in inches (width, height), of a figure of running totals; the other figures take their size from their panels. |
| `dpi`     | `int`                 | Dots per inch for figure resolution.                                                                                       |
| `layout`  | \`tuple[int, int]     | None\`                                                                                                                     |
| `style`   | \`str                 | list[str]                                                                                                                  |

Notes

The style applies to the figure of one call only: after the call, `matplotlib.rcParams` is as it was before it, so the figures that you draw with matplotlib keep your style. Given `axes=`, a figure draws on the panels of an earlier figure, and `figsize`, `dpi` and `layout` are those of that figure.

Examples:

```pycon
>>> # Direct configuration
>>> config = PlotConfig(style=["seaborn-v0_8-whitegrid", "seaborn-v0_8-talk"])
```

```pycon
>>> # Using presets
>>> config = PlotConfig.presentation()
>>> config = PlotConfig.publication()
```

Source code in `commol/plotting/config.py`

```python
class PlotConfig(BaseModel):
    """
    Configuration for plot layout and styling.

    Attributes
    ----------
    figsize : tuple[float, float]
        Figure size in inches (width, height), of a figure of running totals;
        the other figures take their size from their panels.
    dpi : int
        Dots per inch for figure resolution.
    layout : tuple[int, int] | None
        Panel layout as (rows, cols). If None, computed from the number of
        panels.
    style : str | list[str] | None
        A matplotlib style, or a list of styles applied in order: a name of
        ``matplotlib.style.available`` (such as ``"ggplot"`` or
        ``"seaborn-v0_8-whitegrid"``) or the path of a style file.
        See: https://matplotlib.org/stable/users/explain/customizing.html

    Notes
    -----
    The style applies to the figure of one call only: after the call,
    ``matplotlib.rcParams`` is as it was before it, so the figures that you
    draw with matplotlib keep your style. Given ``axes=``, a figure draws on
    the panels of an earlier figure, and `figsize`, `dpi` and `layout` are
    those of that figure.

    Examples
    --------
    >>> # Direct configuration
    >>> config = PlotConfig(style=["seaborn-v0_8-whitegrid", "seaborn-v0_8-talk"])

    >>> # Using presets
    >>> config = PlotConfig.presentation()
    >>> config = PlotConfig.publication()
    """

    model_config = ConfigDict(extra="forbid")

    figsize: tuple[float, float] = Field(
        default=(12, 8),
        description="Figure size in inches (width, height)",
    )
    dpi: int = Field(
        default=100,
        description="Dots per inch for figure resolution",
    )
    layout: tuple[int, int] | None = Field(
        default=None,
        description="Panel layout as (rows, cols). If None, computed.",
    )
    style: str | list[str] | None = Field(
        default=None,
        description="A matplotlib style, or styles applied in order",
    )

    @classmethod
    def presentation(cls) -> Self:
        """
        Create a configuration optimized for presentations.

        Large figure size, high DPI, a white grid, the large text of the
        "talk" style and a palette for colour-blind readers.

        Returns
        -------
        PlotConfig
            Configuration with presentation-friendly settings.
        """
        return cls(
            figsize=(16, 10),
            dpi=150,
            style=[
                "seaborn-v0_8-whitegrid",
                "seaborn-v0_8-talk",
                "seaborn-v0_8-colorblind",
            ],
        )

    @classmethod
    def publication(cls) -> Self:
        """
        Create a configuration optimized for academic publications.

        Smaller figure size suitable for journal columns, high DPI for print
        quality, ticks and the small text of the "paper" style.

        Returns
        -------
        PlotConfig
            Configuration with publication-friendly settings.
        """
        return cls(
            figsize=(8, 6),
            dpi=300,
            style=["seaborn-v0_8-ticks", "seaborn-v0_8-paper"],
        )

    @classmethod
    def notebook(cls) -> Self:
        """
        Create a configuration optimized for Jupyter notebooks.

        Balanced defaults for interactive exploration.

        Returns
        -------
        PlotConfig
            Configuration with notebook-friendly settings.
        """
        return cls(
            figsize=(12, 8),
            dpi=100,
            style=["seaborn-v0_8-whitegrid", "seaborn-v0_8-notebook"],
        )
```

### Methods:

#### presentation

```python
presentation() -> Self
```

Create a configuration optimized for presentations.

Large figure size, high DPI, a white grid, the large text of the "talk" style and a palette for colour-blind readers.

Returns:

| Type         | Description                                        |
| ------------ | -------------------------------------------------- |
| `PlotConfig` | Configuration with presentation-friendly settings. |

Source code in `commol/plotting/config.py`

```python
@classmethod
def presentation(cls) -> Self:
    """
    Create a configuration optimized for presentations.

    Large figure size, high DPI, a white grid, the large text of the
    "talk" style and a palette for colour-blind readers.

    Returns
    -------
    PlotConfig
        Configuration with presentation-friendly settings.
    """
    return cls(
        figsize=(16, 10),
        dpi=150,
        style=[
            "seaborn-v0_8-whitegrid",
            "seaborn-v0_8-talk",
            "seaborn-v0_8-colorblind",
        ],
    )
```

#### publication

```python
publication() -> Self
```

Create a configuration optimized for academic publications.

Smaller figure size suitable for journal columns, high DPI for print quality, ticks and the small text of the "paper" style.

Returns:

| Type         | Description                                       |
| ------------ | ------------------------------------------------- |
| `PlotConfig` | Configuration with publication-friendly settings. |

Source code in `commol/plotting/config.py`

```python
@classmethod
def publication(cls) -> Self:
    """
    Create a configuration optimized for academic publications.

    Smaller figure size suitable for journal columns, high DPI for print
    quality, ticks and the small text of the "paper" style.

    Returns
    -------
    PlotConfig
        Configuration with publication-friendly settings.
    """
    return cls(
        figsize=(8, 6),
        dpi=300,
        style=["seaborn-v0_8-ticks", "seaborn-v0_8-paper"],
    )
```

#### notebook

```python
notebook() -> Self
```

Create a configuration optimized for Jupyter notebooks.

Balanced defaults for interactive exploration.

Returns:

| Type         | Description                                    |
| ------------ | ---------------------------------------------- |
| `PlotConfig` | Configuration with notebook-friendly settings. |

Source code in `commol/plotting/config.py`

```python
@classmethod
def notebook(cls) -> Self:
    """
    Create a configuration optimized for Jupyter notebooks.

    Balanced defaults for interactive exploration.

    Returns
    -------
    PlotConfig
        Configuration with notebook-friendly settings.
    """
    return cls(
        figsize=(12, 8),
        dpi=100,
        style=["seaborn-v0_8-whitegrid", "seaborn-v0_8-notebook"],
    )
```

## SeriesSum

Bases: `BaseModel`

One panel that draws the sum of several series under one label: an entry of the argument `series` of the figures of series.

Each replicate or draw is summed first, and the band of a summed panel is the band of these sums, with the weights of the draws: not the sum of the bands of its parts.

Attributes:

| Name     | Type        | Description                                                                                                                                                     |
| -------- | ----------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `label`  | `str`       | The title of the panel and the label of its Axes. The panel draws the observations of this label. It is not an output, a bin or an accumulator id of the model. |
| `series` | `list[str]` | The series summed: output names, or bin or accumulator ids, each of which stands for the sum of its outputs. No output is summed twice.                         |

Examples:

```pycon
>>> total = SeriesSum(label="A and B", series=["A", "B"])
>>> figure = results.plot.series(series=[total, "C"])
```

Source code in `commol/plotting/sums.py`

```python
class SeriesSum(BaseModel):
    """
    One panel that draws the sum of several series under one label: an entry
    of the argument ``series`` of the figures of series.

    Each replicate or draw is summed first, and the band of a summed panel is
    the band of these sums, with the weights of the draws: not the sum of the
    bands of its parts.

    Attributes
    ----------
    label : str
        The title of the panel and the label of its `Axes`. The panel draws
        the observations of this label. It is not an output, a bin or an
        accumulator id of the model.
    series : list[str]
        The series summed: output names, or bin or accumulator ids, each of
        which stands for the sum of its outputs. No output is summed twice.

    Examples
    --------
    >>> total = SeriesSum(label="A and B", series=["A", "B"])
    >>> figure = results.plot.series(series=[total, "C"])
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str = Field(min_length=1, description="The label of the panel.")
    series: list[str] = Field(
        min_length=1, description="The output names, bin or accumulator ids summed."
    )

    @field_validator("series")
    @classmethod
    def _distinct(cls, series: list[str]) -> list[str]:
        """Refuse a series named twice."""
        repeated = sorted({name for name in series if series.count(name) > 1})
        if repeated:
            raise ValueError(f"A sum names {repeated} more than once.")
        return series
```
