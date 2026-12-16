# Local Approximations: Laplace, Sandwich and Importance Sampling

[Back to Uncertainty](https://munqu.github.io/commol/latest/guide/uncertainty/index.md)

These methods give fast uncertainty around a fit from the curvature of the objective there, with a few runs per parameter instead of one fit per replicate. The **Laplace approximation** is a normal centred on the fit; the **delta method** gives the band of the outputs from it with no run per draw; the **sandwich** holds when the noise model is wrong or the noise is dependent, and needs no noise model; the **Laplace mixture** puts a Laplace approximation at each optimum of a multi-start fit and corrects it towards the posterior by importance sampling, with a check of when that fails. They run in Rust (`crates/commol-inference/src/local/`) through `Calibrator.uncertainty`.

## Quick path

```python
import numpy as np

from commol import (
    Aggregate,
    CalibrationParameter,
    CalibrationProblem,
    Calibrator,
    ModelBuilder,
    NelderMeadConfig,
    ObservedDataPoint,
    Simulation,
)
from commol.local import Laplace, LaplaceMixture, LikelihoodTarget, Sandwich
from commol.observations import NormalObservations
from commol.distributions import Priors


def flow_model(rate: str):
    """A flow from A to B each step, of the rate `rate`."""
    return (
        ModelBuilder(name="Flow")
        .add_bin(id="A", name="A")
        .add_bin(id="B", name="B")
        .add_parameter(id="c", value=None)
        .add_transition(id="t_ab", source=["A"], target=["B"], rate=rate)
        .build(
            Aggregate(bin_amounts={"A": 1000, "B": 0}),
            engine="DifferenceEquations",
        )
    )


# The flow of each of 30 steps, 10 plus a normal noise of sd 1.
rng = np.random.default_rng(1)
flows = 10.0 + rng.normal(0.0, 1.0, 30)
problem = CalibrationProblem(
    observed_data=[
        ObservedDataPoint(at=step, output="B", value=float(value), window=1)
        for step, value in enumerate(flows, start=1)
    ],
    parameters=[
        CalibrationParameter(id="c", parameter_type="parameter", min_bound=0.0, max_bound=30.0)
    ],
    observation_models={"B": NormalObservations(sd=1.0)},
    optimization_config=NelderMeadConfig(max_iterations=500),
    seed=3,
)
calibrator = Calibrator(Simulation(flow_model("c * A / A")), problem)

laplace = calibrator.uncertainty(Laplace(draws=2000))
lower, upper = laplace.sample.interval(0.9)["c"]
print(round(lower, 2), round(upper, 2))  # 9.64 10.25

band = laplace.delta_band(calibrator, [10, 20, 30], 0.9)
print([round(value, 1) for value in band.center["B"]])  # [99.3, 198.7, 298.0]

sandwich = calibrator.uncertainty(Sandwich(block_length=1, draws=2000))
print(sandwich.blocks)  # 30
# The noise of these data is smaller than sd = 1: the sandwich reads it.
print(round(sandwich.covariance[0][0] / laplace.covariance[0][0], 2))  # 0.71
```

## The curvature and the unbounded scale

Every method of this page reads the curvature `H` of the objective at the fit: `−log L` of the [observation models](https://munqu.github.io/commol/latest/guide/uncertainty/observation-models/index.md), or the loss. The setting `curvature` of each method chooses it:

| `curvature`                | What it is                                                                                                                                                                     | Runs                          | Use it when                                                                 |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------- | --------------------------------------------------------------------------- |
| `"gauss_newton"` (default) | The expected curvature: `Jᵀ W J`, with `J` the derivatives of the predictions and `W` the Fisher information of each observation, plus the information of each noise parameter | `4p + 1` (finite differences) | The model fits and the noise model is right or close                        |
| `"hessian"`                | The observed curvature: central differences of the objective                                                                                                                   | `4p² + 1`                     | The residuals are large, the mean is wrong, or the fit sits on a constraint |

The Fisher information of each observation model (`Noise::scaled_information` in `crates/commol-calibration/src/likelihood/density.rs`):

| Model                          | Mean `μ`                     | Noise arguments                                                       |
| ------------------------------ | ---------------------------- | --------------------------------------------------------------------- |
| `NormalObservations`           | `1/σ²`                       | `sd`: `2/σ²`                                                          |
| `LogNormalObservations`        | `1/(μ²σ²)`                   | `sigma`: `2/σ²`; with `center="mean"` also `1` and `−1/(μσ)` with `μ` |
| `StudentTObservations`         | `(ν+1)/((ν+3)s²)`            | `df` and `scale`, and their cross term                                |
| `PoissonObservations`          | `1/μ`                        |                                                                       |
| `NegativeBinomialObservations` | `1/(μ + φμ²)`                | `overdispersion`: the variance of its score, summed over the counts   |
| `BinomialObservations`         | `1/(n p (1 − p))`, `p = μ/n` |                                                                       |

The information of a model with a scale is computed in a unit of each argument, the power of two at its scale (`sd`, `scale`, `μ · sigma` for the mean of a log-normal, `sigma`), so it stays a number whatever the size of the scale: multiplying the value, the `scale` and the `sd` of an observation by one number leaves what it adds to the Gauss–Newton curvature unchanged, from `1e-300` to `1e300`, and to the Hessian within the rounding of its differences. A count model has no scale. With `normalize_observations`, the mean of a loss is read in the unit of the scale of its series, so a series of any size gives the curvature of a series of size 1. A term whose noise arguments are all numbers adds the information of its mean only.

The Hessian steps are `δ^{1/4} · dθ/du` for a parameter with a bound and `δ^{1/4} · max(|θ|, 1)` for one without, where `δ` is the accuracy of the engine (machine precision, or the `rtol` of the ODE engine): the step that balances the truncation error of the differences with the error of the runs, and keeps every run inside the bounds. For a curvature so large that such a step moves the objective near the largest number, the step is shorter, so that by the Gauss–Newton curvature the objective stays a number, as it does for an objective that grows like its quadratic. For a step of `δ^{1/4}` on the unbounded scale, that is from a curvature there of about `4e314` with machine precision, and lower for a coarser engine (`6e309` at `rtol = 1e-6`); the larger step of a parameter without bounds and `|θ|` above 1 is shorter from a smaller curvature. When that step is within the rounding of `θ` or of the predictions of the model at the fit, `"hessian"` raises a `RuntimeError` that says the curvature of the parameter is too large for the Hessian. Each entry of either curvature has an estimated error. An entry whose error is above 1 % of `√H_jj · √H_kk` is listed in `notes` and logged as a warning. The error is read as a share of a correlation: an off-diagonal entry near 0 is compared with the diagonal of its row and column, not with its own size. A note changes no result. A share above 100 % says that the entry, and any covariance that reads it, is unknown.

Every distribution lives on the **unbounded scale** of the parameters, the scale on which the [sampler](https://munqu.github.io/commol/latest/guide/uncertainty/smc/#how-the-sampler-works) of sequential Monte Carlo proposes its moves. The curvature there is `H_u = D · H · D` with `D = dθ/du` at the fit, and `covariance` is on that scale. Every draw maps back inside the bounds, so a fit near a bound gives a skewed sample, not draws outside it.

A bound **near** the fit is a note. On the scale of the parameters the sd of parameter `j` is `D_j √Σ_jj`, with `Σ` the covariance of the distribution that is drawn: `H_u⁻¹` for `Laplace`, `(s·H_u)⁻¹` for each component of `LaplaceMixture` (`s` the curvature of its target, 1 for a likelihood), and the sandwich itself for `Sandwich`. The Student t of a sandwich reads the distance of a normal with the same mass past the bound, so with few degrees of freedom a bound beyond 3 units of the scale of the t can be noted: with one degree of freedom, 16.3 units of its scale put the mass of a normal at 2.06 sd past the bound. When a bound is less than 3 sd from the fit, where a normal puts 0.135 % of its mass past it, `notes` names the parameter, the bound and the distance in sd, and the note is logged as a warning. The covariance and `delta_band` still describe the fit there; the sample may not. The normal on the unbounded scale has the sd `1/D_j` times that one, which grows as the inverse of the distance to the bound, so its draws, mapped back, bunch at the bound and spread far from the fit on the other side: with a flat prior and a normal likelihood that the bound cuts, its 90 % intervals are 1.05, 1.18, 1.94 and 6.0 times as wide as the exact ones at 3, 2, 1 and 0.5 sd from the bound. The note of `Laplace` and `Sandwich` points to a [profile likelihood](https://munqu.github.io/commol/latest/guide/uncertainty/profiles/index.md), which describes such a parameter, as a posterior sampler does ([Sequential Monte Carlo](https://munqu.github.io/commol/latest/guide/uncertainty/smc/index.md)). The importance weights of `LaplaceMixture` correct the skew of its components as far as `k_hat` says, and its note says so.

With the upper bound of `c` at 10.1, 0.9 sd above the fit, the draws reach 0.7 below it, where the interval of the quick path reaches 0.3:

```python
near = problem.model_copy(
    update={
        "parameters": [
            CalibrationParameter(
                id="c", parameter_type="parameter", min_bound=0.0, max_bound=10.1
            )
        ]
    }
)
near_laplace = Calibrator(Simulation(flow_model("c * A / A")), near).uncertainty(
    Laplace(draws=2000)
)
print([round(value, 2) for value in near_laplace.sample.interval(0.9)["c"]])  # [9.19, 10.08]
print(near_laplace.notes[0].split(":")[0])  # 'c' is 0.91 sd from its bound 10.1, within 3 sd
```

A fit **on** a bound of its parameter (within `1e-8` of the width of its bounds, or of `max(1, |bound|)` when the parameter has one finite bound) raises a `ValueError`: its variance on the unbounded scale is infinite there, and a [profile likelihood](https://munqu.github.io/commol/latest/guide/uncertainty/profiles/index.md) describes it. Information matching reads its curvature on the scale of the parameters, so it gives `η` near a bound and on it, with no note ([What `η` means](https://munqu.github.io/commol/latest/guide/uncertainty/smc/#what-means)).

`Laplace`, `Sandwich` and information matching raise a `ValueError` for a curvature that the data do not determine: one with a parameter that moves no observation, or with two that the model reads only as their product. `LaplaceMixture` gives no component for such an end and says so in `notes` ([Reading `k_hat`](#reading-k_hat)). With `H` scaled to a diagonal of 1, its smallest eigenvalue is then at most `p·ε` times the largest, for `p` parameters and the machine precision `ε ≈ 2.2e-16`. The unit of a parameter does not change the answer. A window split into parts can read a parameter that its total does not: its diagonal entry is then a rounding, which the rule reads as 0.

The rule sees such a product, or a parameter that moves no observation, only when the derivatives are accurate to about `1e-8`. The finite differences of any engine can miss it: with an ODE, with `"hessian"`, with a long series or with bounds much wider than the value. The covariance then means nothing, whether its draws are wide or narrow. `StructuralRank` tells such parameters apart ([Structural rank](https://munqu.github.io/commol/latest/guide/uncertainty/identifiability/#structural-rank)), and [When the solver tolerance sets the rank](https://munqu.github.io/commol/latest/guide/uncertainty/identifiability/#when-the-solver-tolerance-sets-the-rank) says how the error of the derivatives moves it.

A covariance too large or too small for a number is refused. A variance above the largest number raises a `ValueError` (the covariance is not positive definite), and one below the smallest number a `RuntimeError` that names the parameter whose curvature is too large for its covariance to be a number. A variance below the smallest normal number is given. Information matching reads no covariance and gives `η` in both cases, unless the scores are too small against the curvature for `η` to be a number, which raises a `RuntimeError`.

A curvature needs finite predictions and derivatives. One that is not finite at the fit raises a `RuntimeError` that names the observation and, for a derivative, the parameter, whatever the weight and the noise of the observation. The runs can be finite and their difference overflow: change the units or the `scale` of that observation. With finite derivatives, a curvature that is not finite has a count model whose mean sits on the edge of its means (0 for a Poisson or a negative binomial) with a slope: the `RuntimeError` names the observation, the parameter and the derivative. A mean that cannot leave its means has no slope at the edge where it is differentiable, so the model gives means beyond the edge next to the fit, or the mean is not differentiable there. A mean held at 0 on one side of the fit, such as before a calibrated day of onset, has a derivative of 0 and adds nothing.

## Laplace approximation and the delta method

`Laplace(draws, curvature="gauss_newton", starts=1)` fits the problem (`Calibrator.run(starts)`) and returns a `LaplaceResult`: the fit, the covariance `Σ = H⁻¹` of the normal on the unbounded scale, the draws mapped back (`sample`, equal weights) and the notes. It needs `observation_models`. A loss has no scale of the noise, and its curvature is no inverse variance, and `Laplace` with a loss raises a `ValueError`. To get a Laplace approximation, give a model with a noise parameter, such as `NormalObservations(sd="sd")` with `sd` calibrated, or use `Sandwich`, which needs none.

Every local approximation sits at the best of its `starts`, as [several starts](https://munqu.github.io/commol/latest/guide/calibration-optimizers/#several-starts) of `Calibrator.run`. `Sandwich` takes `starts` the same way.

With a noise parameter the fit estimates the noise by maximum likelihood: for `NormalObservations(sd="sd")`, `σ̂² = SSE/n`, not `SSE/(n − p)`. The Laplace intervals are then narrower than the classical ones by `√(n/(n − p))`, which is negligible when `n ≫ p`.

`result.delta_band(calibrator, positions, confidence_level)` gives the band of every output by the delta method: the prediction at the fit plus and minus the quantile of the normal times `√(J Σ Jᵀ)`, with `J` the derivatives of the output on the unbounded scale. It runs the model a few times per parameter, not once per draw, and for a model linear in its parameters it equals the band of the draws (`Predictive(calibrator, result.sample, positions).band(confidence_level)`). It reads only the fields of the result, so a result that `LaplaceResult.from_json` read back works. The standard deviation is finite wherever it is below the largest number, also when the squares of the derivatives are not; an end beyond the largest number is infinite. An output, or its derivative on either scale, that is not finite at a position raises a `RuntimeError` that names the output, the position and the parameter, and a covariance that is not finite raises a `ValueError`.

```python
widths = [round(high - low, 2) for low, high in zip(band.lower["B"], band.upper["B"])]
print(widths)  # [6.01, 12.01, 18.02]
```

## Sandwich

`Sandwich(block_length, draws, curvature="gauss_newton", starts=1)` gives the covariance `√(f_j f_k) · (H⁻¹ Σ_b s̃_b s̃_bᵀ H⁻¹)_jk`, which sums the outer products of the **scores** of blocks of observations, with `s_b` the sum of the gradients of the terms of block `b` (the clustered estimator, Cameron and Miller 2015), taken after one Gauss–Newton step to the zero of their sum `g`: `s̃_b = s_b − J_b J⁻¹ g`, with `J_b` the curvature of block `b` and `J` their sum. The blocks hold every series in a window of `block_length` positions, as the [bootstraps](https://munqu.github.io/commol/latest/guide/uncertainty/resampling/#blocks-and-their-length) do, and you [choose the length](https://munqu.github.io/commol/latest/guide/uncertainty/resampling/#choose-the-length). It returns a `SandwichResult`: a `LaplaceResult` with `degrees_of_freedom` (one per parameter), `blocks` (`G`, those with no curvature included) and `block_length`.

What the sandwich protects against depends on `H`:

| `curvature`      | It holds when                                                                                                       |
| ---------------- | ------------------------------------------------------------------------------------------------------------------- |
| `"gauss_newton"` | The noise model is wrong (its size changes, it is not normal, it is dependent inside a block) but the mean is right |
| `"hessian"`      | Also when the mean is wrong: the fit estimates the parameters that minimize the expected objective                  |

It needs no noise model: with a loss, `H` and the scores are those of the loss (the sum of squares and the root mean squared error share them, since rescaling the objective does not change the sandwich).

- **A Student t per parameter, from the share of each block.** With few blocks, the sum of the scores is a noisy estimate; a t widens the intervals by the right amount, instead of a warning at an arbitrary number of blocks. The factor `f_j` and the degrees of freedom `ν_j` of each parameter come from the share of its Gauss–Newton curvature that each block holds (Bell and McCaffrey 2002), also with the Hessian: when every block holds the same share, `f_j = G/(G − 1)` (CR1) and `ν_j = G − 1`; a parameter that only a few blocks read has a larger factor and fewer degrees of freedom; a block with no curvature, such as a window of observations that carry no information, counts for nothing. The draws are a grouped t, whose margin for each parameter is the t of its `ν_j`; `LocalResult.delta_band` gives each output at each position the degrees of freedom of its own direction.
- **Too few blocks with curvature are refused.** A block has curvature when it holds more than `10⁻¹⁰` of the curvature, so a window of observations of weight `1e-12` does not count. With no more blocks with curvature than parameters, the sum of their scores has rank below the parameters after the fit, so some directions would get zero variance; so are block scores whose rank is below the parameters for any other reason, as when the scores of two parameters move together in every block, and blocks that each hold all the curvature of a parameter, whose scores sum to zero at the fit. The `ValueError` suggests another block length. The rank holds for a fit an optimizer returns: each block's scores are read after one step to the zero of their sum, so the covariance does not follow the error of the fit.
- **`loss_function="mae"` is refused.** The absolute error has no curvature: its sandwich would need the density of the residuals at 0, with a bandwidth that the library would choose for you. Use a [bootstrap](https://munqu.github.io/commol/latest/guide/uncertainty/resampling/index.md).

## Laplace mixture and importance sampling

A multi-start fit can end at several optima. `LaplaceMixture(draws, target, curvature="gauss_newton", starts=1)` runs `Calibrator.run(starts)`, keeps the distinct ends (an end closer than one Mahalanobis unit to a kept one merges into it), puts a Laplace approximation at each, weights each by its Laplace evidence, draws from the mixture, and weights every draw by the target over the mixture on the unbounded scale. The largest weights are smoothed by Pareto-smoothed importance sampling (PSIS, Vehtari et al. 2024).

| `target`                   | Density                                                                                                                                         |
| -------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| `LikelihoodTarget(priors)` | `prior(θ) · L(θ)`: the posterior of the observation models                                                                                      |
| `GibbsTarget(priors, eta)` | `prior(θ) · exp(−η · loss(θ))`: the [Gibbs posterior](https://munqu.github.io/commol/latest/guide/uncertainty/smc/#gibbs-posterior) of the loss |

```python
# A flow c² has the two optima ±√ȳ.
square = problem.model_copy(
    update={
        "parameters": [
            CalibrationParameter(
                id="c", parameter_type="parameter", min_bound=-5.0, max_bound=5.0,
                initial_guess=1.0,
            )
        ],
        "observed_data": [
            ObservedDataPoint(at=step, output="B", value=float(value), window=1)
            for step, value in enumerate(4.0 + rng.normal(0.0, 1.0, 10), start=1)
        ],
    }
)
mixture = Calibrator(Simulation(flow_model("c * c * A / A")), square).uncertainty(
    LaplaceMixture(
        starts=8, draws=2000, target=LikelihoodTarget(priors=Priors.uniform_on_bounds())
    )
)
print([round(component.center["c"], 2) for component in mixture.components])  # [2.05, -2.05]
print(round(mixture.k_hat, 2), mixture.reliable)  # 0.24 True
```

It returns an `ImportanceResult`: the fit, the weighted `sample`, the `components` (centre, weight, covariance, log evidence), `k_hat`, the `effective_size` and `reliable`.

### Reading `k_hat`

`k_hat` is the estimated shape of the tail of the importance weights: how far the mixture misses the target.

| `k_hat`    | Meaning                                                                                                                                                         |
| ---------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Up to 0.5  | The weights have a finite variance: the estimates converge at the usual rate                                                                                    |
| 0.5 to 0.7 | They converge, more slowly: use more draws                                                                                                                      |
| Above 0.7  | The mixture misses mass of the target, as for a curved (banana) posterior: `reliable` is false, `notes` and a warning say so, and the sample should not be used |

A start whose end is on a bound, whose curvature the data do not determine, or whose covariance is refused, gives no component, and `notes` says why. When its objective is at least as good as that of the worst kept component, the mixture leaves out an optimum, whose mass `k_hat` cannot see: `reliable` is false too. Such an end that fits worse than every component only adds the note. When no end gives a component, `LaplaceMixture` raises a `ValueError` that lists each end and why.

An unreliable sample calls for a method that samples the posterior itself: `BayesianPosterior` or `GibbsPosterior` ([Sequential Monte Carlo](https://munqu.github.io/commol/latest/guide/uncertainty/smc/index.md)).

## When a local approximation is good enough

| Situation                                                                    | Good enough?                                                                                                                                                                                                                          |
| ---------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A model near linear in its parameters around the fit, a correct noise model  | Laplace, with `LocalResult.delta_band` for the outputs                                                                                                                                                                                |
| A wrong or unknown noise model, dependent residuals, a right mean            | Sandwich with `"gauss_newton"` and blocks longer than the dependence                                                                                                                                                                  |
| A mean that may be wrong, large residuals                                    | Sandwich with `"hessian"`                                                                                                                                                                                                             |
| Several optima of equal or similar loss                                      | Laplace mixture; check `k_hat`                                                                                                                                                                                                        |
| A curved posterior, a parameter whose data barely bound it, a fit on a bound | No: sample the posterior ([Sequential Monte Carlo](https://munqu.github.io/commol/latest/guide/uncertainty/smc/index.md)), or a bootstrap ([Resampling](https://munqu.github.io/commol/latest/guide/uncertainty/resampling/index.md)) |

## Checklist

- [ ] The fit is a minimum inside the bounds; no `ValueError` names a parameter on its bound, and no note a bound less than 3 sd from it.
- [ ] `notes` is empty, or you know why an entry of the curvature is uncertain.
- [ ] A Laplace approximation has a noise model you trust; otherwise use the sandwich.
- [ ] A sandwich has more blocks with curvature than parameters, of a length that holds the dependence, and `degrees_of_freedom` of each parameter that are not few.
- [ ] A Laplace mixture has `k_hat` at most 0.7.

## Next steps

| To learn                                                   | Read                                                                                                      |
| ---------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| What every method returns and reads                        | [Uncertainty](https://munqu.github.io/commol/latest/guide/uncertainty/index.md)                           |
| The observation models and their likelihood                | [Observation Models](https://munqu.github.io/commol/latest/guide/uncertainty/observation-models/index.md) |
| Posteriors that do not rely on a local shape               | [Sequential Monte Carlo](https://munqu.github.io/commol/latest/guide/uncertainty/smc/index.md)            |
| Uncertainty by fitting again: bootstraps and the jackknife | [Resampling](https://munqu.github.io/commol/latest/guide/uncertainty/resampling/index.md)                 |
| Which parameters the data determine                        | [Identifiability](https://munqu.github.io/commol/latest/guide/uncertainty/identifiability/index.md)       |
