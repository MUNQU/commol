"""``observed_keywords`` and ``band_keywords`` of every figure: the style of
the observed points and of the band of the model, over the defaults of
commol."""

import inspect
from collections.abc import Callable

import numpy as np
import pytest
from matplotlib.collections import PathCollection, PolyCollection
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.markers import MarkerStyle

from commol import ObservedDataPoint, Simulation
from commol._simulation.plots import ResultsPlot
from commol.conformal.results import PredictionIntervals, SeriesIntervals
from commol.plotting import plot_compared
from tests.support import a_to_b_builder, build, build_stochastic
from tests.support.plotted import predictive_of

POINTS = [ObservedDataPoint(at=at, output="events", value=1.0) for at in (10, 20)]
"""Two values of ``events`` with no window."""

WEEKS = [
    ObservedDataPoint(at=at, output="events", value=1.0, window=10) for at in (20, 30)
]
"""Two values of ``events``, each a total over a window of 10."""


def _run():
    """40 steps of a model from A to B that counts its events."""
    return Simulation(build(a_to_b_builder(accumulator="events"))).run(40)


def _replicates():
    """5 replicates of 40 steps of a stochastic model from A to B with events."""
    model = build_stochastic(
        a_to_b_builder(parameters={"k1": 0.1}, rate="k1", accumulator="events"),
        "StochasticSteps",
    )
    return Simulation(model).replicates(5, seed=2).run(40)


def _predictive():
    """A predictive of two draws of the model of `_run`."""
    return predictive_of([0.02, 0.1])


def _observed(ax) -> PathCollection:
    """The observed points of a panel."""
    (points,) = [c for c in ax.collections if isinstance(c, PathCollection)]
    return points


def _areas(ax) -> list[PolyCollection]:
    """The filled areas of a panel."""
    return [c for c in ax.collections if isinstance(c, PolyCollection)]


def _rgb(color) -> tuple[float, float, float]:
    return to_rgba(color)[:3]


def test_observed_keywords_replace_their_defaults() -> None:
    fig = _predictive().plot.observations(WEEKS, observed_keywords={"s": 18})

    (ax,) = fig.axes
    points = _observed(ax)
    np.testing.assert_allclose(points.get_sizes(), [18])
    assert _rgb(points.get_facecolor()[0]) == _rgb("red")
    assert points.get_alpha() == 0.7
    assert points.get_zorder() == 5
    assert points.get_label() == "Observed"


def test_observed_keywords_style_only_the_observed_points() -> None:
    def draw(**keywords) -> Figure:
        return _replicates().plot.series(
            observed_data=POINTS, series=["events"], **keywords
        )

    (plain,) = draw().axes
    (styled,) = draw(observed_keywords={"color": "black", "marker": "x"}).axes

    points = _observed(styled)
    assert _rgb(points.get_edgecolor()[0]) == _rgb("black")
    cross = MarkerStyle("x")
    np.testing.assert_allclose(
        points.get_paths()[0].vertices,
        cross.get_path().transformed(cross.get_transform()).vertices,
    )
    (line,), (plain_line,) = styled.lines, plain.lines
    assert line.get_color() == plain_line.get_color()
    assert line.get_linewidth() == plain_line.get_linewidth()
    (band,), (plain_band,) = _areas(styled), _areas(plain)
    np.testing.assert_allclose(band.get_facecolor(), plain_band.get_facecolor())
    assert band.get_alpha() == plain_band.get_alpha() == 0.3


OBSERVED_FIGURES: dict[str, Callable[..., Figure]] = {
    "run series": lambda **k: _run().plot.series(
        observed_data=POINTS, series=["events"], **k
    ),
    "run cumulative": lambda **k: _run().plot.cumulative(
        observed_data=POINTS, series=["events"], **k
    ),
    "run observations": lambda **k: _run().plot.observations(WEEKS, **k),
    "replicates series": lambda **k: _replicates().plot.series(
        observed_data=POINTS, series=["events"], **k
    ),
    "replicates cumulative": lambda **k: _replicates().plot.cumulative(
        observed_data=POINTS, series=["events"], **k
    ),
    "replicates observations": lambda **k: _replicates().plot.observations(
        WEEKS, **k
    ),
    "predictive series": lambda **k: _predictive().plot.series(
        observed_data=POINTS, series=["events"], **k
    ),
    "predictive cumulative": lambda **k: _predictive().plot.cumulative(
        observed_data=POINTS, series=["events"], **k
    ),
    "predictive observations": lambda **k: _predictive().plot.observations(
        WEEKS, **k
    ),
    "compared series": lambda **k: plot_compared(
        {"run": _run(), "draws": _predictive()},
        observed_data=POINTS,
        series=["events"],
        **k,
    ),
    "compared observations": lambda **k: plot_compared(
        {"run": _run(), "draws": _predictive()},
        observed_data=WEEKS,
        panels="observations",
        **k,
    ),
}


@pytest.mark.parametrize("draw", OBSERVED_FIGURES.values(), ids=OBSERVED_FIGURES)
def test_every_figure_of_observed_points_takes_observed_keywords(
    draw: Callable[..., Figure],
) -> None:
    (ax,) = draw(observed_keywords={"s": 12}).axes

    np.testing.assert_allclose(_observed(ax).get_sizes(), [12])


def test_observed_keywords_need_observed_points() -> None:
    with pytest.raises(ValueError, match="no observed points"):
        _run().plot.series(series=["events"], observed_keywords={"s": 12})


def test_the_label_of_the_observed_points_is_refused() -> None:
    with pytest.raises(ValueError, match="sets the label of the observed points"):
        _run().plot.observations(WEEKS, observed_keywords={"label": "Data"})


def test_band_keywords_style_the_band_of_a_series() -> None:
    fig = _predictive().plot.series(
        series=["events"], band_keywords={"alpha": 0.15, "linewidth": 0}
    )

    (ax,) = fig.axes
    (band,) = _areas(ax)
    assert band.get_alpha() == 0.15
    np.testing.assert_allclose(band.get_linewidth(), [0])


BAND_FIGURES: dict[str, Callable[..., Figure]] = {
    "replicates series": lambda **k: _replicates().plot.series(series=["events"], **k),
    "predictive series": lambda **k: _predictive().plot.series(series=["events"], **k),
    "predictive cumulative": lambda **k: _predictive().plot.cumulative(
        series=["events"], **k
    ),
    "compared series": lambda **k: plot_compared(
        {"replicates": _replicates(), "draws": _predictive()}, series=["events"], **k
    ),
    "compared window": lambda **k: plot_compared(
        {"replicates": _replicates(), "draws": _predictive()},
        series=["events"],
        window=10,
        **k,
    ),
}


@pytest.mark.parametrize("draw", BAND_FIGURES.values(), ids=BAND_FIGURES)
def test_every_figure_of_bands_takes_band_keywords(
    draw: Callable[..., Figure],
) -> None:
    (ax,) = draw(band_keywords={"alpha": 0.15}).axes

    areas = _areas(ax)
    assert areas
    assert {area.get_alpha() for area in areas} == {0.15}


def test_compared_bands_keep_their_colours() -> None:
    fig = plot_compared(
        {"slow": predictive_of([0.02, 0.05]), "fast": predictive_of([0.1, 0.2])},
        series=["events"],
        band_keywords={"alpha": 0.15},
    )

    (ax,) = fig.axes
    areas = _areas(ax)
    assert [_rgb(area.get_facecolor()[0]) for area in areas] == [
        _rgb("C0"),
        _rgb("C1"),
    ]
    assert [area.get_alpha() for area in areas] == [0.15, 0.15]


def test_band_keywords_leave_the_prediction_intervals() -> None:
    intervals = PredictionIntervals(
        confidence_level=0.9,
        series={
            "events": SeriesIntervals(
                positions=[10.0, 20.0, 30.0],
                prediction=[0.5, 0.6, 0.7],
                lower=[0.4, 0.45, 0.5],
                upper=[0.6, 0.75, 0.9],
            )
        },
        unbounded={},
    )

    fig = _predictive().plot.series(
        series=["events"],
        prediction_intervals=intervals,
        band_keywords={"alpha": 0.15},
    )

    for method in (ResultsPlot.series, ResultsPlot.cumulative):
        assert "band_keywords" not in inspect.signature(method).parameters
    (ax,) = fig.axes
    band, interval = _areas(ax)
    assert band.get_alpha() == 0.15
    assert interval.get_alpha() == 0.3
    assert interval.get_label() == "90% prediction interval"
