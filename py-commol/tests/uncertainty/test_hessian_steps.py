"""The steps of ``curvature="hessian"`` where the curvature is so large that a
step of ``δ^{1/4}`` moves the objective above the largest number: a flow ``c``
read by the observation "far" of a large scale (``far_calibrator``). And the
notes of a Hessian so large that its square overflows."""

import math

import pytest

from commol import (
    CalibrationProblem,
    Calibrator,
    NelderMeadConfig,
    ObservedDataPoint,
    Simulation,
)
from commol.engines import ODESolver
from commol.local import Laplace
from commol.observations import NormalObservations
from tests.support import a_to_b_builder, bounded, build_ode, far_calibrator


@pytest.mark.parametrize(
    ("rate", "low"), [("c * A / A", 0.0), ("(c - 1e6) * A / A", 1e6)]
)
def test_a_hessian_reads_a_curvature_whose_differences_would_overflow(
    rate: str, low: float
) -> None:
    # At a scale of 1e156 the curvature on the unbounded scale is 2.5e317:
    # steps of δ^{1/4} there move the objective above the largest number. c in
    # [1e6, 1e6 + 100] gives the runs of c in [0, 100], and the shorter step,
    # 2⁻¹⁴, is far above the rounding of c and of the runs.
    calibrator = far_calibrator(1e156, rate=rate, low=low)

    expected = calibrator.uncertainty(Laplace(draws=2))
    observed = calibrator.uncertainty(Laplace(draws=2, curvature="hessian"))

    assert expected.covariance[0][0] == pytest.approx(4e-318, rel=1e-3)
    assert observed.covariance[0][0] == pytest.approx(
        expected.covariance[0][0], rel=1e-5
    )


@pytest.mark.parametrize(
    ("scale", "rate", "low", "amount", "far"),
    [
        (1e157, "c * A / A", 0.0, 1e12, 1e12 + 1000.0),
        (1e156, "(c + 1e11) * A / A", -50.0, 0.0, 2e12),
    ],
)
def test_a_hessian_refuses_a_step_that_the_rounding_of_the_runs_hides(
    scale: float, rate: str, low: float, amount: float, far: float
) -> None:
    # The runs of far, about 1e169 and 2e168, round by about their change at a
    # step that keeps the objective a number.
    calibrator = far_calibrator(scale, rate=rate, low=low, amount=amount, far=far)

    with pytest.raises(
        RuntimeError,
        match="too large for the Hessian: .* within the rounding of the "
        "predictions of the model at the fit",
    ):
        calibrator.uncertainty(Laplace(draws=2, curvature="hessian"))


@pytest.mark.parametrize("scale", [1.0, 1e100, 1e150])
def test_a_note_of_the_hessian_does_not_depend_on_the_units(scale: float) -> None:
    # B of an ODE solved to 1 %, observed in units of 1/scale: the Hessian of
    # c in the units of its step grows as scale², and its square overflows
    # from a scale of about 1e75. The share of its error is the same.
    model = build_ode(
        a_to_b_builder(
            parameters={"c": None}, rate="c * A / 1000", amounts={"A": 1000, "B": 0}
        ),
        ODESolver(rtol=1e-2, atol=1e-2),
    )
    observed = [
        ObservedDataPoint(
            at=t,
            output="B",
            value=scale * 1000 * (1 - math.exp(-0.1 * t)),
            scale=scale,
        )
        for t in range(1, 11)
    ]
    problem = CalibrationProblem(
        observed_data=observed,
        parameters=[bounded("c", 0.0, 500.0, initial_guess=50.0)],
        observation_models={"B": NormalObservations(sd=1.0)},
        optimization_config=NelderMeadConfig(max_iterations=500),
        seed=1,
    )

    result = Calibrator(Simulation(model), problem).uncertainty(
        Laplace(draws=2, curvature="hessian")
    )

    assert result.notes == [
        "The curvature of ('c', 'c') has an estimated error of 4.4% of the scale "
        "of its row and column"
    ]
