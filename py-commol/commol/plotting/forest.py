"""The forest plot: a central value and its interval for each result, one
panel per quantity.

`plot_forest` is a function, not a method: a forest compares several results,
and a method of one of them would give that result a special role. It draws
each interval as its source gives it and computes no quantile: the caller
reduces each result at the level it chooses, with the weighted quantile of
the engine (`ParameterSample.summary`, `Scenarios.summary`,
`Scenarios.compare`, `member_statistics`, the blocks of a report).
`forest_charts` builds the charts, and `chart_figure` of
`commol.plotting.figures` draws them; matplotlib is imported when the figure
is drawn.
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Protocol

from commol.plotting.charts import Chart, Interval, Rule

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from commol.plotting.config import PlotConfig


class Summarized(Protocol):
    """
    A central value and the ends of its interval, read by name:
    `ParameterSummary` and `ScenarioSummary` are such objects.
    """

    @property
    def median(self) -> float:
        """The central value."""
        ...

    @property
    def lower(self) -> float | None:
        """The lower end, or None when there is no interval."""
        ...

    @property
    def upper(self) -> float | None:
        """The upper end, or None when there is no interval."""
        ...


type _Estimate = Summarized | Mapping[str, float | None] | tuple[float, float, float]
"""A central value and its interval: an object with `median`, `lower` and
`upper`, a mapping with ``median``, ``ci_lower`` and ``ci_upper``, or a tuple
``(centre, lower, upper)``."""

_KEYS = ("median", "ci_lower", "ci_upper")
"""The keys of a mapping that `member_statistics` and a report give."""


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


def forest_charts(
    estimates: Mapping[str, Mapping[str, _Estimate]],
    reference: float | None,
    highlight: str | None,
) -> list[Chart]:
    """The chart of each quantity of a forest plot; `plot_forest` documents
    the arguments and the errors."""
    if not estimates:
        raise ValueError("Give at least one quantity.")
    empty = [quantity for quantity, by_row in estimates.items() if not by_row]
    if empty:
        raise ValueError(f"The quantities {empty} have no rows.")
    rows = list(dict.fromkeys(row for by_row in estimates.values() for row in by_row))
    if highlight is not None and highlight not in rows:
        raise ValueError(f"No row '{highlight}' to highlight. The rows: {rows}.")
    place = {row: len(rows) - 1 - index for index, row in enumerate(rows)}
    rules = (
        []
        if reference is None
        else [Rule(reference, vertical=True, width=0.8, style="--")]
    )
    return [
        Chart(
            name=quantity,
            y_label="",
            marks=[
                Interval(
                    place[row],
                    *_ends(quantity, row, estimate),
                    horizontal=True,
                    muted=highlight is not None and row != highlight,
                )
                for row, estimate in by_row.items()
            ],
            rules=rules,
            y_ticks=rows[::-1],
            y_limits=(-0.5, len(rows) - 0.5),
        )
        for quantity, by_row in estimates.items()
    ]


def _ends(quantity: str, row: str, estimate: _Estimate) -> tuple[float, float, float]:
    """
    The centre, the lower and the upper end of one estimate.

    Raises
    ------
    ValueError
        If it has no interval, its centre is outside its ends, a mapping lacks
        a key or a tuple is not of three values; the message names `quantity`
        and `row`.
    """
    where = f"Quantity '{quantity}', row '{row}'"
    if isinstance(estimate, Mapping):
        missing = [key for key in _KEYS if key not in estimate]
        if missing:
            raise ValueError(
                f"{where}: the mapping has no {missing}; it needs the keys "
                f"{list(_KEYS)}."
            )
        centre, lower, upper = (estimate[key] for key in _KEYS)
    elif isinstance(estimate, tuple):
        if len(estimate) != 3:
            raise ValueError(
                f"{where}: a tuple is (centre, lower, upper), not "
                f"{len(estimate)} values."
            )
        centre, lower, upper = estimate
    else:
        centre, lower, upper = estimate.median, estimate.lower, estimate.upper
    if centre is None or lower is None or upper is None:
        raise ValueError(f"{where}: it has no interval, as a summary of one run.")
    if not lower <= centre <= upper:
        raise ValueError(
            f"{where}: its centre {centre} is not between its ends {lower} and {upper}."
        )
    return float(centre), float(lower), float(upper)
