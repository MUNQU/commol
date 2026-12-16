"""The curvature of observations whose scale is beyond the range of its
square: an observation model reads its information in the unit of its scale,
and a normalized loss each series in the unit of its own.

The first tests fit ``far_calibrator`` with the observation "far" at 0.2 times
its scale and an sd equal to its scale, so its standardized residual and its
derivatives are those of a scale of 1. The information of ``c`` is
``Σ (t / 0.1)² + (20 · scale / sd)² = 20400 + 400``.
"""

import pytest

from commol import (
    CalibrationProblem,
    Calibrator,
    NelderMeadConfig,
    ObservedDataPoint,
    Simulation,
)
from commol.local import Laplace, Sandwich
from tests.support import far_calibrator
from tests.support.models import a_to_b_builder, build
from tests.support.problems import bounded


def _information_of_c(calibrator: Calibrator, curvature: str) -> float:
    """The curvature of ``c`` of a ``far_calibrator`` on the scale of ``c``,
    from the variance of its Laplace approximation on the unbounded scale."""
    result = calibrator.uncertainty(Laplace(draws=2, curvature=curvature))
    c = result.fit.best_parameters["c"]
    # dθ/du of the logit between the bounds 0 and 100.
    derivative = c * (100.0 - c) / 100.0
    return 1.0 / (result.covariance[0][0] * derivative**2)


@pytest.mark.parametrize(
    ("curvature", "rel"), [("gauss_newton", 1e-9), ("hessian", 1e-5)]
)
def test_the_information_of_a_large_standard_deviation_does_not_underflow(
    curvature: str, rel: float
) -> None:
    # sd² is above the largest number at 1e170.
    calibrator = far_calibrator(1e170, far=0.2, sd=1e170)

    assert _information_of_c(calibrator, curvature) == pytest.approx(20800.0, rel=rel)


@pytest.mark.parametrize(
    ("curvature", "rel"), [("gauss_newton", 1e-9), ("hessian", 1e-5)]
)
def test_the_information_of_a_small_standard_deviation_does_not_overflow(
    curvature: str, rel: float
) -> None:
    # sd² is below any number at 1e-170, and a normal model has no edge of its
    # means.
    calibrator = far_calibrator(1e-170, far=0.2, sd=1e-170)

    assert _information_of_c(calibrator, curvature) == pytest.approx(20800.0, rel=rel)


def _loss_fit_and_variance(scale: float, loss: str) -> tuple[float, float]:
    """The fit of ``c`` and its sandwich variance, for a flow from A to B whose
    observations of B, at 1 to 8, are ``scale`` times B and seen at ``scale``
    times their values, with the normalized ``loss``."""
    model = build(
        a_to_b_builder(
            parameters={"c": None}, rate="c * A / A", amounts={"A": 1e15, "B": 0.0}
        )
    )
    observed = [
        ObservedDataPoint(
            at=t, output="B", value=(0.01 * t + 0.01 * (-1) ** t) * scale, scale=scale
        )
        for t in range(1, 9)
    ]
    problem = CalibrationProblem(
        observed_data=observed,
        parameters=[bounded("c", 0.0, 100.0, initial_guess=50.0)],
        loss_function=loss,
        normalize_observations=True,
        optimization_config=NelderMeadConfig(max_iterations=5000, sd_tolerance=1e-12),
        seed=2,
    )
    result = Calibrator(Simulation(model), problem).uncertainty(
        Sandwich(block_length=2, draws=2)
    )
    return result.fit.best_parameters["c"], result.covariance[0][0]


@pytest.mark.parametrize("loss", ["sse", "rmse"])
@pytest.mark.parametrize("scale", [1e170, 1e-170])
def test_a_normalized_loss_reads_each_series_in_its_own_scale(
    loss: str, scale: float
) -> None:
    # The squares of the values are beyond the range of a number: the root
    # mean square of the series is its own, so the fit and the sandwich of c
    # are those of a scale of 1, up to the rounding of the values.
    c, variance = _loss_fit_and_variance(scale, loss)
    expected_c, expected_variance = _loss_fit_and_variance(1.0, loss)

    assert c == pytest.approx(expected_c, rel=1e-12)
    assert variance == pytest.approx(expected_variance, rel=1e-12)
