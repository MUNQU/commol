"""``window_style`` and ``band_keywords`` of ``plot.observations`` and of
``plot_compared(panels="observations")``: a value with a window drawn as a
point at its end, over one band filled through the ends."""

from collections.abc import Callable

import numpy as np
import pytest
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure

from commol import ObservedDataPoint, Simulation
from commol.observations import NoNoise
from commol.plotting import plot_compared
from tests.support import a_to_b_builder, build, build_stochastic
from tests.support.plotted import MODEL_BAND, legend_texts, predictive_of

WEEKS = [
    ObservedDataPoint(at=at, output="events", value=1.0, window=10) for at in (20, 30)
]
"""Two values of ``events``, each a total over a window of 10."""


def _events_run(steps: int = 20):
    """`steps` steps of a model from A to B that counts its events."""
    return Simulation(build(a_to_b_builder(accumulator="events"))).run(steps)


def _replicates():
    """5 replicates of 40 steps of a stochastic model from A to B with events."""
    model = build_stochastic(
        a_to_b_builder(parameters={"k1": 0.1}, rate="k1", accumulator="events"),
        "StochasticSteps",
    )
    return Simulation(model).replicates(5, seed=2).run(40)


def _areas(ax) -> list[PolyCollection]:
    """The filled areas of a panel."""
    return [c for c in ax.collections if isinstance(c, PolyCollection)]


def _vertices(area: PolyCollection) -> set[tuple[float, float]]:
    """The vertices of the one path of a filled area."""
    (path,) = area.get_paths()
    return {(float(x), float(y)) for x, y in path.vertices.tolist()}


def _legend_handle(ax, text: str):
    """The handle of the legend entry `text` of a panel."""
    legend = ax.get_legend()
    return next(
        handle
        for handle, label in zip(legend.legend_handles, legend.get_texts(), strict=True)
        if label.get_text() == text
    )


def _is_point(handle) -> bool:
    return handle.get_marker() == "o" and handle.get_linestyle() == "None"


def test_a_windowed_value_is_a_point_at_its_end() -> None:
    run = _events_run()
    observed = [
        ObservedDataPoint(at=at, output="events", value=1.0, window=5)
        for at in (5, 10, 15, 20)
    ]

    fig = run.plot.observations(observed, window_style="points")

    (ax,) = fig.axes
    (points,) = ax.lines
    assert points.get_marker() == "o" and points.get_linestyle() == "None"
    assert points.get_label() == "Simulation"
    np.testing.assert_allclose(
        [points.get_xdata(), points.get_ydata()],
        [[5, 10, 15, 20], run.windowed_totals(["events"], 5, [5, 10, 15, 20])],
    )
    assert _is_point(_legend_handle(ax, "Simulation"))


def test_the_band_is_one_area_through_the_ends() -> None:
    """
    One area through ``(at, lower, upper)`` of the weighted band at 20, 30
    and 50, unbroken over the gap from 30 to 40, in the colour of the
    points, and no bar.
    """
    predictive = predictive_of([0.02, 0.05, 0.1, 0.2], weights=[1, 2, 3, 4], end=50)
    observed = [
        ObservedDataPoint(at=at, output="events", value=1.0, window=10)
        for at in (20, 30, 50)
    ]

    fig = predictive.plot.observations(
        observed, confidence_level=0.9, window_style="points"
    )

    (ax,) = fig.axes
    expected = predictive.at_observations(observed, NoNoise()).band(0.9)
    (area,) = _areas(ax)
    vertices = _vertices(area)
    assert {x for x, _ in vertices} == {20, 30, 50}
    for at, lower, upper in zip(
        (20, 30, 50), expected.lower, expected.upper, strict=True
    ):
        assert any(x == at and y == pytest.approx(lower) for x, y in vertices)
        assert any(x == at and y == pytest.approx(upper) for x, y in vertices)
    assert len(ax.patches) == 0
    (points,) = ax.lines
    assert to_rgba(area.get_facecolor()[0])[:3] == to_rgba(points.get_color())[:3]
    assert legend_texts(ax) == {
        "Median of the draws",
        f"90% of the draws:\n{MODEL_BAND}",
        "Observed",
    }


def test_a_value_with_no_window_keeps_its_guide() -> None:
    run = _events_run(30)
    observed = [
        ObservedDataPoint(at=at, output="events", value=1.0, window=5)
        for at in (10, 20)
    ] + [ObservedDataPoint(at=at, output="events", value=1.0) for at in (25, 30)]

    fig = run.plot.observations(observed, window_style="points")

    (ax,) = fig.axes
    points, guide = ax.lines
    assert guide.get_linestyle() == ":"
    np.testing.assert_allclose(
        [guide.get_xdata(), guide.get_ydata()],
        [[25, 30], run.sample(["events"], [25, 30])],
    )
    assert guide.get_color() == points.get_color()
    np.testing.assert_allclose(points.get_xdata(), [10, 20, 25, 30])


def test_compared_results_are_points_and_areas() -> None:
    fig = plot_compared(
        {"replicates": _replicates(), "draws": predictive_of([0.02, 0.1])},
        observed_data=WEEKS,
        panels="observations",
        window_style="points",
    )

    (ax,) = fig.axes
    assert len(ax.patches) == 0
    colors = [to_rgba(c)[:3] for c in ("C0", "C1")]
    assert [to_rgba(line.get_color())[:3] for line in ax.lines] == colors
    assert [to_rgba(a.get_facecolor()[0])[:3] for a in _areas(ax)] == colors
    for key in ("replicates", "draws"):
        assert _is_point(_legend_handle(ax, key))


def test_the_keywords_go_to_the_points() -> None:
    fig = _events_run().plot.observations(
        [
            ObservedDataPoint(at=at, output="events", value=1.0, window=5)
            for at in (5, 10)
        ],
        window_style="points",
        markersize=3.5,
    )

    (ax,) = fig.axes
    (points,) = ax.lines
    assert points.get_markersize() == 3.5
    (observed,) = ax.collections
    np.testing.assert_allclose(observed.get_sizes(), [30])


def _replicates_figure(window_style: str) -> Figure:
    return _replicates().plot.observations(
        WEEKS + [ObservedDataPoint(at=40, output="events", value=1.0)],
        window_style=window_style,
        band_keywords={"alpha": 0.15},
    )


def _compared_figure(window_style: str) -> Figure:
    return plot_compared(
        {"draws": predictive_of([0.02, 0.1])},
        observed_data=WEEKS,
        panels="observations",
        window_style=window_style,
        band_keywords={"alpha": 0.15},
    )


@pytest.mark.parametrize("window_style", ["steps", "points"])
@pytest.mark.parametrize(
    "draw", [_replicates_figure, _compared_figure], ids=["replicates", "compared"]
)
def test_band_keywords_style_the_band(
    draw: Callable[[str], Figure], window_style: str
) -> None:
    (ax,) = draw(window_style).axes

    band = [*ax.patches, *_areas(ax)]
    assert band
    assert {artist.get_alpha() for artist in band} == {0.15}


def test_band_keywords_need_observation_panels() -> None:
    with pytest.raises(ValueError, match="`band_keywords`.*observations"):
        plot_compared({"run": _events_run()}, band_keywords={"alpha": 0.15})


@pytest.mark.parametrize(
    "draw",
    [
        lambda style: _events_run(30).plot.observations(WEEKS, window_style=style),
        lambda style: plot_compared(
            {"run": _events_run(30)},
            observed_data=WEEKS,
            panels="observations",
            window_style=style,
        ),
    ],
    ids=["run", "compared"],
)
def test_an_unknown_window_style_is_refused(draw: Callable[[str], Figure]) -> None:
    with pytest.raises(ValueError, match="not 'lines'"):
        draw("lines")
