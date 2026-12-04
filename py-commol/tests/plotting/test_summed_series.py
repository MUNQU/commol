"""A panel that draws the sum of several series (``SeriesSum``): its line, the
band of the sums of the replicates or draws, its windows and its
observations."""

import numpy as np
import pytest

from commol import ObservedDataPoint, Simulation
from commol._simulation.results import SimulationResults
from commol.plotting import SeriesSum, plot_compared
from commol.uncertainty.intervals import member_statistics
from tests.support import (
    a_to_b_builder,
    abc_builder,
    build,
    build_stochastic,
    mixed_units_builder,
)
from tests.support.plotted import predictive_of, scatter, visible

STRATA = {"group": {"g1": 0.3, "g2": 0.7}}
"""Two categories of ``a_to_b_builder``: the outputs ``A_g1``, ``A_g2``,
``B_g1`` and ``B_g2``."""


def _band(ax, index: int = 0) -> tuple[list[float], list[float], list[float]]:
    """The positions of a filled band of a panel, and its lower and upper end
    at each."""
    filled = [c for c in ax.collections if c.get_paths()]
    vertices = filled[index].get_paths()[0].vertices
    positions = sorted({float(x) for x, _ in vertices})
    lower = [min(y for x, y in vertices if x == at) for at in positions]
    upper = [max(y for x, y in vertices if x == at) for at in positions]
    return positions, lower, upper


def _stratified_run(k: float = 0.1) -> SimulationResults:
    """20 steps of ``a_to_b_builder`` with two categories, at rate `k`."""
    model = build(a_to_b_builder(parameters={"k": k}, stratifications=STRATA))
    return Simulation(model).run(20)


def _weighted_quantile(
    values: np.ndarray, weights: list[float], level: float
) -> np.ndarray:
    """The quantile of each column of `values` (one row per draw), with the
    rule of the one quantile: interpolated between the midpoints of the
    cumulative weights."""
    result = []
    for column in values.T:
        order = np.argsort(column)
        sorted_weights = np.asarray(weights)[order] / np.sum(weights)
        midpoints = np.cumsum(sorted_weights) - sorted_weights / 2
        result.append(np.interp(level, midpoints, column[order]))
    return np.asarray(result)


class TestRun:
    """The panel of a sum in the figures of one run."""

    def test_a_summed_panel_draws_the_sum_of_its_series(
        self, run: SimulationResults
    ) -> None:
        fig = run.plot.series(series=[SeriesSum(label="A and B", series=["A", "B"])])

        (ax,) = visible(fig)
        np.testing.assert_allclose(
            np.asarray(ax.lines[0].get_ydata()), np.add(run["A"], run["B"])
        )
        assert ax.get_title() == "A and B"
        assert ax.get_label() == "A and B"

    def test_a_sum_has_the_unit_its_outputs_share(self) -> None:
        results = Simulation(build(mixed_units_builder())).run(5)

        fig = results.plot.series(
            series=[
                SeriesSum(label="A and B", series=["A", "B"]),
                SeriesSum(label="A and C", series=["A", "C"]),
            ]
        )

        assert [ax.get_ylabel() for ax in visible(fig)] == ["item", ""]

    def test_a_sum_takes_its_place_among_the_series(self) -> None:
        """The panels follow the order of `series`; a bin id in a sum stands
        for its outputs; ``axes=`` finds the panel of a sum by its label."""
        first, second = _stratified_run(0.1), _stratified_run(0.3)
        total = SeriesSum(label="A and B_g1", series=["A", "B_g1"])

        fig = first.plot.series(series=["A", total, "B_g2"])
        again = second.plot.series(series=[total], axes=fig)

        assert again is fig
        assert [ax.get_label() for ax in visible(fig)] == ["A", "A and B_g1", "B_g2"]
        panel = visible(fig)[1]
        for line, results in zip(panel.lines, (first, second), strict=True):
            np.testing.assert_allclose(
                np.asarray(line.get_ydata()),
                np.sum([results[name] for name in ("A_g1", "A_g2", "B_g1")], axis=0),
            )

    def test_a_cumulative_sum_is_the_running_total_of_the_sum(
        self, run: SimulationResults
    ) -> None:
        fig = run.plot.cumulative(
            series=[SeriesSum(label="A and B", series=["A", "B"])]
        )

        (ax,) = visible(fig)
        np.testing.assert_allclose(
            np.asarray(ax.lines[0].get_ydata()),
            np.cumsum(np.add(run["A"], run["B"])),
        )
        assert ax.get_title() == "A and B"

    def test_a_summed_panel_draws_the_observations_of_its_label(
        self, run: SimulationResults
    ) -> None:
        """The observations of the label of the sum are drawn and read the
        model through their operator (here a scale of 2); an observation of a
        part is not."""
        observed = [
            ObservedDataPoint(
                at=at, outputs=["A", "B"], label="A and B", value=at, scale=2.0
            )
            for at in (10, 20)
        ] + [ObservedDataPoint(at=10, output="A", value=1.0)]

        fig = run.plot.series(
            observed_data=observed,
            series=[SeriesSum(label="A and B", series=["A", "B"])],
        )

        (ax,) = visible(fig)
        np.testing.assert_allclose(scatter(ax), [[10.0, 10.0], [20.0, 20.0]])
        np.testing.assert_allclose(
            np.asarray(ax.lines[0].get_ydata()), 2.0 * np.add(run["A"], run["B"])
        )


class TestRules:
    """A sum that names its outputs unclearly is refused, and the message says
    why."""

    def test_a_sum_names_at_least_one_series_once(self) -> None:
        with pytest.raises(ValueError, match="at least 1 item"):
            SeriesSum(label="none", series=[])
        with pytest.raises(ValueError, match=r"\['A'\] more than once"):
            SeriesSum(label="twice", series=["A", "B", "A"])

    @pytest.mark.parametrize(
        ("series", "message"),
        [
            (
                [SeriesSum(label="A_g1", series=["A_g2", "B_g1"])],
                "The sum 'A_g1' has the label of another series",
            ),
            (
                [SeriesSum(label="A", series=["A_g2", "B_g1"])],
                "The sum 'A' has the label of another series",
            ),
            (
                [
                    SeriesSum(label="total", series=["A_g1"]),
                    SeriesSum(label="total", series=["B_g1"]),
                ],
                "The sum 'total' has the label of another series",
            ),
            (
                [SeriesSum(label="total", series=["A", "A_g1"])],
                r"The sum 'total' counts the outputs \['A_g1'\] more than once",
            ),
        ],
    )
    def test_a_sum_is_refused(self, series: list[SeriesSum], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            _stratified_run().plot.series(series=series)

    def test_a_sum_of_an_unknown_series_names_it(self) -> None:
        with pytest.raises(KeyError, match="'D'"):
            _stratified_run().plot.series(
                series=[SeriesSum(label="total", series=["A", "D"])]
            )


class TestBands:
    """The band of a sum is the band of the sum of each replicate or draw, not
    the sum of the bands of its parts."""

    def test_the_band_of_replicates_is_the_band_of_their_sums(self) -> None:
        """A and B of a model from A to B always sum to 1000, so the band of
        their sum has no width, while the bands of A and of B add to a wider
        one."""
        model = build_stochastic(a_to_b_builder(), "StochasticSteps")
        replicates = Simulation(model).replicates(20, seed=2).run(30)

        fig = replicates.plot.series(
            series=[SeriesSum(label="A and B", series=["A", "B"]), "A", "B"]
        )

        summed, of_a, of_b = visible(fig)
        np.testing.assert_allclose(np.asarray(summed.lines[0].get_ydata()), 1000.0)
        _, lower, upper = _band(summed)
        np.testing.assert_allclose(lower, 1000.0)
        np.testing.assert_allclose(upper, 1000.0)
        _, lower_a, upper_a = _band(of_a)
        _, lower_b, upper_b = _band(of_b)
        assert min(np.add(lower_a, lower_b)) < 990.0
        assert max(np.add(upper_a, upper_b)) > 1010.0

    def test_the_band_of_a_predictive_is_the_weighted_band_of_its_sums(
        self,
    ) -> None:
        """
        Draws of unequal weights: A + B is 1000 in every draw, so its band
        has no width, while the lower ends of the bands of A and of B add to
        less; B + events has the weighted quantiles of the sums of each draw,
        which equal weights would not give.
        """
        weights = [0.8, 0.1, 0.1]
        predictive = predictive_of([0.02, 0.05, 0.1], weights)
        runs = predictive.runs()

        fig = predictive.plot.series(
            series=[
                SeriesSum(label="A and B", series=["A", "B"]),
                SeriesSum(label="B and events", series=["B", "events"]),
            ],
            confidence_level=0.9,
        )

        constant, summed = visible(fig)
        np.testing.assert_allclose(np.asarray(constant.lines[0].get_ydata()), 1000.0)
        _, lower, upper = _band(constant)
        np.testing.assert_allclose(lower, 1000.0)
        np.testing.assert_allclose(upper, 1000.0)
        lower_ends = np.add(
            predictive.series_band(["A"], 0.9).lower,
            predictive.series_band(["B"], 0.9).lower,
        )
        assert min(lower_ends) < 990.0

        sums = np.asarray([np.add(run["B"], run["events"]) for run in runs])
        median = np.asarray(summed.lines[0].get_ydata())
        np.testing.assert_allclose(median, _weighted_quantile(sums, weights, 0.5))
        _, lower, upper = _band(summed)
        np.testing.assert_allclose(lower, _weighted_quantile(sums, weights, 0.05))
        np.testing.assert_allclose(upper, _weighted_quantile(sums, weights, 0.95))
        assert not np.allclose(median, _weighted_quantile(sums, [1.0] * 3, 0.5))

    def test_a_cumulative_band_of_a_predictive_is_that_of_its_sums(self) -> None:
        predictive = predictive_of([0.02, 0.1])

        fig = predictive.plot.cumulative(
            series=[SeriesSum(label="A and B", series=["A", "B"])]
        )

        (ax,) = visible(fig)
        running = 1000.0 * np.arange(1, 42)
        np.testing.assert_allclose(np.asarray(ax.lines[0].get_ydata()), running)
        _, lower, upper = _band(ax)
        np.testing.assert_allclose(lower, running)
        np.testing.assert_allclose(upper, running)


class TestCompared:
    """A sum in ``plot_compared``, with and without windows."""

    def test_compared_results_draw_a_sum(self) -> None:
        slow, fast = (
            Simulation(build(abc_builder(parameters={"k1": k1, "k2": 0.1}))).run(20)
            for k1 in (0.3, 0.6)
        )

        fig = plot_compared(
            {"slow": slow, "fast": fast},
            series=[SeriesSum(label="A and B", series=["A", "B"]), "C"],
        )

        summed, _ = visible(fig)
        assert summed.get_label() == "A and B"
        for line, results in zip(summed.lines, (slow, fast), strict=True):
            np.testing.assert_allclose(
                np.asarray(line.get_ydata()), np.add(results["A"], results["B"])
            )

    def test_a_windowed_sum_is_the_gain_of_the_sum(self) -> None:
        """
        Each line is the sum of the gains of the parts over each window; the
        band of the replicates is the band of the gains of their sums, and
        the gain of A + B, which the model keeps, has a band of no width.
        """
        builder = a_to_b_builder(accumulator="events")
        run = Simulation(build(builder)).run(30)
        replicates = (
            Simulation(build_stochastic(builder, "StochasticSteps"))
            .replicates(10, seed=4)
            .run(30)
        )
        draws = predictive_of([0.02, 0.1])

        fig = plot_compared(
            {"run": run, "replicates": replicates, "draws": draws},
            series=[
                SeriesSum(label="A and B", series=["A", "B"]),
                SeriesSum(label="B and events", series=["B", "events"]),
            ],
            window=10,
            confidence_level=0.9,
        )

        constant, summed = visible(fig)
        for line in constant.lines:
            np.testing.assert_allclose(np.asarray(line.get_ydata()), 0.0, atol=1e-9)
        for index in (0, 1):
            _, lower, upper = _band(constant, index)
            np.testing.assert_allclose(lower, 0.0, atol=1e-9)
            np.testing.assert_allclose(upper, 0.0, atol=1e-9)

        ends = [10, 20, 30]
        line_of_run, mean_of_replicates, _ = summed.lines
        assert np.asarray(line_of_run.get_xdata(), dtype=float).tolist() == ends
        np.testing.assert_allclose(
            np.asarray(line_of_run.get_ydata()),
            np.add(
                run.windowed_totals(["B"], window=10),
                run.windowed_totals(["events"], window=10),
            ),
        )
        gains = [
            [
                results["B"][end]
                + results["events"][end]
                - results["B"][end - 10]
                - results["events"][end - 10]
                for end in ends
            ]
            for results in replicates
        ]
        statistics = member_statistics(gains, 0.9)
        np.testing.assert_allclose(
            np.asarray(mean_of_replicates.get_ydata()), statistics["mean"]
        )
        positions, lower, upper = _band(summed)
        assert positions == ends
        np.testing.assert_allclose(lower, statistics["ci_lower"])
        np.testing.assert_allclose(upper, statistics["ci_upper"])
