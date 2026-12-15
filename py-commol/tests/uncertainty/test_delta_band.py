"""The delta band of a local approximation (``LocalResult.delta_band``) at
derivatives of any size."""

import math

import pytest

from commol import (
    CalibrationProblem,
    Calibrator,
    NelderMeadConfig,
    ObservedDataPoint,
    Simulation,
)
from commol.local import Laplace
from commol.observations import NormalObservations
from tests.support import a_to_b_builder, bounded, build


def test_a_band_is_finite_where_its_derivatives_are() -> None:
    # B(t) = c · 10³⁰⁶ · t at c ≈ 0.01: at 8 the derivative 8·10³⁰⁶ and the
    # standard deviation, about 6·10³⁰⁴, are finite, and their square is
    # not; at 400 the derivatives of A and B, ∓4·10³⁰⁸, are not finite, and
    # the band names the first output.
    model = a_to_b_builder(
        parameters={"c": None},
        rate="c * 1e306 * (A / A)",
        amounts={"A": 1.7e308, "B": 0},
    )
    data = [
        ObservedDataPoint(at=t, output="B", value=0.01 * t, scale=1e-306)
        for t in range(1, 9)
    ]
    calibrator = Calibrator(
        Simulation(build(model)),
        CalibrationProblem(
            observed_data=data,
            parameters=[bounded("c", 0.0, 1.0, initial_guess=0.02)],
            observation_models={"B": NormalObservations(sd=0.1)},
            optimization_config=NelderMeadConfig(
                max_iterations=500, sd_tolerance=1e-12
            ),
            seed=2,
        ),
    )
    result = calibrator.uncertainty(Laplace(draws=2))
    c = result.fit.best_parameters["c"]

    band = result.delta_band(calibrator, [8], 0.9)

    # The derivative of c on the unbounded scale of [0, 1] is c (1 − c).
    deviation = 8e306 * c * (1 - c) * math.sqrt(result.covariance[0][0])
    half = 1.6448536269514722 * deviation
    assert band.center["B"][0] == pytest.approx(8e306 * c, rel=1e-9)
    assert band.upper["B"][0] - band.center["B"][0] == pytest.approx(half, rel=1e-6)
    assert band.center["B"][0] - band.lower["B"][0] == pytest.approx(half, rel=1e-6)
    with pytest.raises(
        RuntimeError,
        match=r"^The derivatives of the band at the fit are not finite: output "
        r"'A' at 400 has the derivative -inf with respect to 'c'$",
    ):
        result.delta_band(calibrator, [8, 400], 0.9)
