"""``commol.plotting.plot_forest`` and the interval mark of a chart: a central
value and its interval for each result, one panel per quantity."""

import numpy as np
import pytest
from matplotlib.colors import to_rgba

from commol.plotting import plot_forest
from commol.plotting.charts import Chart, Interval
from commol.plotting.figures import chart_figure
from commol.uncertainty import (
    ParameterSample,
    SampleMethod,
    ScenarioSummary,
    member_statistics,
)
from tests.support.plotted import legend_texts, visible

ROWS = ["sample", "draws", "by hand", "scenario"]
"""The rows of the forest of four sources, from top to bottom."""


def _intervals(ax) -> list[tuple[list[float], list[float], list[float], list[float]]]:
    """
    The x and y of the line and of the point of each interval of a panel, in
    the order they were drawn; the dashed rules are left out.
    """
    lines = [line for line in ax.lines if line.get_linestyle() != "--"]
    return [
        (
            [float(x) for x in span.get_xdata()],
            [float(y) for y in span.get_ydata()],
            [float(x) for x in centre.get_xdata()],
            [float(y) for y in centre.get_ydata()],
        )
        for span, centre in zip(lines[::2], lines[1::2], strict=True)
    ]


def _colors(ax) -> list[tuple[float, ...]]:
    """The color of each line of a panel."""
    return [to_rgba(line.get_color()) for line in ax.lines]


def test_a_horizontal_interval_is_a_line_and_a_point_at_its_centre() -> None:
    chart = Chart(
        name="q", y_label="", marks=[Interval(2.0, 0.5, 0.1, 0.9, horizontal=True)]
    )

    [ax] = visible(chart_figure([chart], None, None, None, "Chart"))

    assert _intervals(ax) == [([0.1, 0.9], [2.0, 2.0], [0.5], [2.0])]
    assert set(_colors(ax)) == {to_rgba("C0")}


def test_a_vertical_interval_spans_the_y_axis() -> None:
    chart = Chart(
        name="q",
        y_label="value",
        marks=[Interval(1.0, 3.0, 2.0, 5.0, label="fit")],
        legend=True,
    )

    [ax] = visible(chart_figure([chart], None, None, None, "Chart"))

    assert _intervals(ax) == [([1.0, 1.0], [2.0, 5.0], [1.0], [3.0])]
    assert legend_texts(ax) == {"fit"}


def test_each_panel_has_a_row_per_result_drawn_as_its_source_gives_it() -> None:
    """
    A sample summary, ``member_statistics``, a tuple and a scenario summary
    each give the point and the line of their row, as computed by their
    source; rows run from top to bottom in their order, in one row of panels.
    """
    values = [[0.1, 2.0], [0.3, 1.0], [0.2, 4.0], [0.5, 3.0], [0.4, 5.0]]
    sample = ParameterSample.equally_weighted(
        names=["k1", "k2"],
        bounds=[(0.0, 1.0), (0.0, 10.0)],
        values=values,
        method=SampleMethod(name="by hand"),
    )
    summary = sample.summary(0.9)
    interval = sample.interval(0.9)
    weights = [0.1, 0.2, 0.3, 0.2, 0.2]
    draws = {
        name: member_statistics([row[column] for row in values], 0.9, weights)
        for column, name in enumerate(["k1", "k2"])
    }
    scenario = ScenarioSummary(
        label="k", confidence_level=0.9, mean=0.0, median=0.1, lower=-1.0, upper=2.0
    )
    estimates = {
        name: {
            "sample": summary[name],
            "draws": draws[name],
            "by hand": (1.0, 0.5, 1.5),
            "scenario": scenario,
        }
        for name in ["k1", "k2"]
    }

    figure = plot_forest(estimates)

    axes = visible(figure)
    assert [ax.get_title() for ax in axes] == ["k1", "k2"]
    assert axes[0].get_subplotspec().get_gridspec().get_geometry() == (1, 2)
    for ax, name in zip(axes, ["k1", "k2"], strict=True):
        assert [label.get_text() for label in ax.get_yticklabels()] == ROWS[::-1]
        np.testing.assert_allclose(ax.get_yticks(), [0, 1, 2, 3])
        expected = [
            (summary[name].median, *interval[name]),
            (draws[name]["median"], draws[name]["ci_lower"], draws[name]["ci_upper"]),
            (1.0, 0.5, 1.5),
            (0.1, -1.0, 2.0),
        ]
        drawn = _intervals(ax)
        for place, (centre, lower, upper), (span_x, span_y, point_x, point_y) in zip(
            [3.0, 2.0, 1.0, 0.0], expected, drawn, strict=True
        ):
            np.testing.assert_allclose(span_x, [lower, upper], rtol=1e-12)
            np.testing.assert_allclose(point_x, [centre], rtol=1e-12)
            assert span_y == [place, place]
            assert point_y == [place]


def test_a_row_a_quantity_lacks_is_empty_in_its_panel() -> None:
    figure = plot_forest(
        {
            "a": {"r1": (1.0, 0.0, 2.0), "r2": (3.0, 2.0, 4.0)},
            "b": {"r2": (5.0, 4.0, 6.0)},
        }
    )

    first, second = visible(figure)
    for ax in (first, second):
        assert [label.get_text() for label in ax.get_yticklabels()] == ["r2", "r1"]
    assert _intervals(second) == [([4.0, 6.0], [0.0, 0.0], [5.0], [0.0])]


def test_a_forest_draws_on_given_axes() -> None:
    figure = plot_forest({"a": {"r": (1.0, 0.0, 2.0)}, "b": {"r": (1.0, 0.0, 2.0)}})

    again = plot_forest({"b": {"r": (7.0, 6.0, 8.0)}}, axes=figure)

    assert again is figure
    first, second = visible(figure)
    assert len(_intervals(first)) == 1
    assert _intervals(second)[1] == ([6.0, 8.0], [0.0, 0.0], [7.0], [0.0])


@pytest.mark.parametrize(
    ("estimates", "highlight", "message"),
    [
        ({}, None, r"Give at least one quantity\."),
        ({"a": {}, "b": {"r": (1.0, 0.0, 2.0)}}, None, r"\['a'\] have no rows"),
        (
            {"a": {"r": (1.0, 0.0, 2.0)}},
            "s",
            r"No row 's' to highlight\. The rows: \['r'\]",
        ),
        (
            {
                "a": {
                    "r": ScenarioSummary(
                        label="q",
                        confidence_level=0.9,
                        mean=1.0,
                        median=1.0,
                        lower=None,
                        upper=None,
                    )
                }
            },
            None,
            r"Quantity 'a', row 'r': it has no interval",
        ),
        (
            {"a": {"r": (2.0, 0.0, 1.0)}},
            None,
            r"row 'r': its centre 2\.0 is not between its ends 0\.0 and 1\.0",
        ),
        (
            {"a": {"r": {"median": 1.0}}},
            None,
            r"Quantity 'a', row 'r': the mapping has no \['ci_lower', 'ci_upper'\]",
        ),
        (
            {"a": {"r": (1.0, 0.0)}},
            None,
            r"Quantity 'a', row 'r': a tuple is \(centre, lower, upper\), not 2 values",
        ),
    ],
    ids=[
        "no quantity",
        "no rows",
        "highlight",
        "one run",
        "centre outside",
        "mapping",
        "tuple",
    ],
)
def test_a_forest_names_the_estimate_it_refuses(estimates, highlight, message) -> None:
    with pytest.raises(ValueError, match=message):
        plot_forest(estimates, highlight=highlight)


def test_a_reference_is_a_dashed_rule_in_every_panel() -> None:
    figure = plot_forest(
        {"a": {"r": (1.0, 0.5, 2.0)}, "b": {"r": (-1.0, -2.0, 1.0)}}, reference=0.0
    )

    for ax in visible(figure):
        [rule] = [line for line in ax.lines if line.get_linestyle() == "--"]
        assert [float(x) for x in rule.get_xdata()] == [0.0, 0.0]
        assert to_rgba(rule.get_color()) == to_rgba("grey")


def test_a_highlighted_row_keeps_its_color_and_the_others_are_grey() -> None:
    estimates = {"a": {"main": (1.0, 0.0, 2.0), "other": (1.5, 0.5, 2.5)}}

    [highlighted] = visible(plot_forest(estimates, highlight="main"))
    [plain] = visible(plot_forest(estimates))

    c0, grey = to_rgba("C0"), to_rgba("grey")
    assert _colors(highlighted) == [c0, c0, grey, grey]
    assert _colors(plain) == [c0, c0, c0, c0]
