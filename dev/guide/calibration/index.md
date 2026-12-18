# Model Calibration

[Back to Home](https://munqu.github.io/commol/latest/index.md)

Calibration finds the parameter values (and, if you want, initial conditions and the factors of observations) that make a model reproduce observed data. You describe the observations and the unknowns in a `CalibrationProblem`, and a `Calibrator` runs an optimizer in the Rust engine.

| Topic                                                                                                        | Page                                                                                                                  |
| ------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------- |
| The workflow, the problem, losses and results                                                                | This page                                                                                                             |
| Maximum likelihood with a model of the noise of each series                                                  | [Observation Models](https://munqu.github.io/commol/latest/guide/uncertainty/observation-models/index.md)             |
| Calibrating initial conditions                                                                               | [Calibrating Initial Conditions](https://munqu.github.io/commol/latest/guide/calibration-initial-conditions/index.md) |
| Several outputs, aggregates, weighted sums, weights, factors, known scales, known backgrounds, windowed data | [Observations](https://munqu.github.io/commol/latest/guide/calibration-observations/index.md)                         |
| Nelder-Mead and particle swarm settings                                                                      | [Optimizers](https://munqu.github.io/commol/latest/guide/calibration-optimizers/index.md)                             |
| Relations the result must respect                                                                            | [Constraints](https://munqu.github.io/commol/latest/guide/calibration-constraints/index.md)                           |
| Reports of a calibrated model and run                                                                        | [Reports](https://munqu.github.io/commol/latest/guide/reports/index.md)                                               |
| Samples, predictive bands and scores                                                                         | [Uncertainty](https://munqu.github.io/commol/latest/guide/uncertainty/index.md)                                       |

## Quick path

```python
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

def basic_model(k1: float | None, k2: float | None, engine="DifferenceEquations"):
    return (
        ModelBuilder(name="Basic Model")
        .add_bin(id="A", name="State A")
        .add_bin(id="B", name="State B")
        .add_bin(id="C", name="State C")
        .add_parameter(id="k1", value=k1)
        .add_parameter(id="k2", value=k2)
        .add_transition(id="t_ab", source=["A"], target=["B"], rate="k1 * A * B / total")
        .add_transition(id="t_bc", source=["B"], target=["C"], rate="k2 * B")
        .build(
            Aggregate(
                bin_amounts={"A": 990, "B": 10, "C": 0},
            ),
            engine=engine,
        )
    )

# Observations generated from k1 = 0.4, k2 = 0.1
truth = Simulation(basic_model(0.4, 0.1)).run(num_steps=50)
observed_data = [
    ObservedDataPoint(at=step, output="B", value=truth["B"][step])
    for step in range(5, 51, 5)
]

# 1. A model whose unknowns are None
model = basic_model(None, None)

# 2. The problem: observations, unknowns, loss and optimizer
problem = CalibrationProblem(
    observed_data=observed_data,
    parameters=[
        CalibrationParameter(id="k1", parameter_type="parameter", min_bound=0.0, max_bound=1.0),
        CalibrationParameter(id="k2", parameter_type="parameter", min_bound=0.0, max_bound=1.0),
    ],
    loss_function="sse",
    optimization_config=NelderMeadConfig(max_iterations=2000),
    seed=42,
)

# 3. Calibrate
result = Calibrator(Simulation(model), problem).run()
print({name: round(value, 3) for name, value in sorted(result.best_parameters.items())})
# {'k1': 0.4, 'k2': 0.1}

# 4. Write the values back, and simulate
model.apply_calibration_parameters(result, problem)
calibrated = Simulation(model).run(num_steps=100)
```

A `Simulation` follows its model: after `apply_calibration_parameters` or `update_parameters`, its next `run` (and its `engine`) uses the new values, also when it was created while a parameter was `None`. See [Simulations](https://munqu.github.io/commol/latest/guide/simulations/#simulation).

## The problem

| `CalibrationProblem` field    | Type                                                                 | Default  | Meaning                                                                                                                                                                                                                                                                                                                         |
| ----------------------------- | -------------------------------------------------------------------- | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `observed_data`               | `list[ObservedDataPoint]`                                            | required | What the model must reproduce, at least one observation. See [Observations](https://munqu.github.io/commol/latest/guide/calibration-observations/index.md).                                                                                                                                                                     |
| `parameters`                  | `list[CalibrationParameter]`                                         | required | The unknowns and their bounds, at least one, each with an id of its own.                                                                                                                                                                                                                                                        |
| `loss_function`               | `str \| None`                                                        | `None`   | How the misfit is measured; see [Losses](#losses). A problem has `loss_function` or `observation_models`, exactly one.                                                                                                                                                                                                          |
| `observation_models`          | `dict[str, NormalObservations \| … \| BinomialObservations] \| None` | `None`   | One observation model per series label: the fit maximizes their likelihood. See [Observation Models](https://munqu.github.io/commol/latest/guide/uncertainty/observation-models/index.md).                                                                                                                                      |
| `optimization_config`         | `NelderMeadConfig` or `ParticleSwarmConfig`                          | required | The optimizer and its settings. See [Optimizers](https://munqu.github.io/commol/latest/guide/calibration-optimizers/index.md).                                                                                                                                                                                                  |
| `constraints`                 | `list[CalibrationConstraint]`                                        | `[]`     | Relations the result must respect. See [Constraints](https://munqu.github.io/commol/latest/guide/calibration-constraints/index.md).                                                                                                                                                                                             |
| `normalize_observations`      | `bool`                                                               | `False`  | Divides each residual by the RMS of its observation series, so series of very different size weigh the same. Needs a loss.                                                                                                                                                                                                      |
| `initial_condition_remainder` | `str \| None`                                                        | `None`   | The compartment or bin that absorbs the difference when initial conditions are calibrated. See [Calibrating Initial Conditions](https://munqu.github.io/commol/latest/guide/calibration-initial-conditions/index.md).                                                                                                           |
| `replicates`                  | `int \| None`                                                        | `None`   | How many replicates of a stochastic engine each evaluation runs. Required with a stochastic engine. See [Stochastic engines](#stochastic-engines) and [Stochastic Simulation](https://munqu.github.io/commol/latest/guide/stochastic/index.md).                                                                                 |
| `replicate_summary`           | `"mean"`, `"median"`, `"crps"`, `Quantile(q)` or `None`              | `None`   | What each observation is compared with when an evaluation runs replicates. Required with a stochastic engine. See [Stochastic engines](#stochastic-engines).                                                                                                                                                                    |
| `seed`                        | `int \| None`                                                        | `None`   | The seed of every random number of a calibration: the replicates of a stochastic engine, the starts, a particle swarm and the uncertainty methods. Without it, the engine draws one, which `Calibrator.seed` gives. See [Reproducibility](https://munqu.github.io/commol/latest/guide/calibration-optimizers/#reproducibility). |

### Observations

An `ObservedDataPoint(at=..., output=..., value=...)` is one observed value of an output at a position on the axis. Its other fields observe a sum of outputs, weigh it, multiply the prediction by an unknown factor or a known scale, add a known background, or compare a gain over a window: [Observations](https://munqu.github.io/commol/latest/guide/calibration-observations/index.md) lists them all.

### Unknowns

| `CalibrationParameter` field | Type            | Default    | Meaning                                                                                                                                                                                                                                                                                                                                                      |
| ---------------------------- | --------------- | ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `id`                         | `str`           | required   | What to calibrate; depends on `parameter_type`.                                                                                                                                                                                                                                                                                                              |
| `parameter_type`             | `str`           | required   | `"parameter"`, `"initial_condition"`, `"factor"` or `"noise"`.                                                                                                                                                                                                                                                                                               |
| `min_bound`, `max_bound`     | `float`         | required   | The search interval: numbers, with `max_bound` above `min_bound`. A bound may be infinite, for a prior on a half-line; an optimizer refuses it (see [Infinite bounds](#infinite-bounds)).                                                                                                                                                                    |
| `initial_guess`              | `float \| None` | `None`     | Where the optimizer starts, a finite number between the bounds; the middle of the bounds on `scale` if `None`: the midpoint, or the geometric mean on the log scale.                                                                                                                                                                                         |
| `scale`                      | `str`           | `"linear"` | The scale an optimizer searches the value in: `"linear"`, or `"log"` for a value whose bounds span several orders of magnitude, such as a probability between `1e-5` and 1. On `"log"` the bounds must be positive and finite; see [The scale of a parameter](https://munqu.github.io/commol/latest/guide/calibration-optimizers/#the-scale-of-a-parameter). |

| `parameter_type`      | `id` names                                                                                                                                      | The value is                                                                                                                                                                            |
| --------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `"parameter"`         | A model parameter with a number, or one declared with `value=None`; not a formula or a series parameter, which the engine computes at each step | The parameter value                                                                                                                                                                     |
| `"initial_condition"` | A bin, a category, or an expanded compartment                                                                                                   | An amount in the unit of its bin, or the split of a category; see [Calibrating Initial Conditions](https://munqu.github.io/commol/latest/guide/calibration-initial-conditions/index.md) |
| `"factor"`            | Any new id, used by observations through `factor_id`                                                                                            | A factor on the predictions; not part of the model                                                                                                                                      |
| `"noise"`             | Any new id, named by an [observation model](https://munqu.github.io/commol/latest/guide/uncertainty/observation-models/#noise-parameters)       | An argument of the model, such as its standard deviation; not part of the model                                                                                                         |

`"parameter"`, `"factor"` and `"noise"` work with every kind of model. The other types are values of the model kind, and the kind declares which it accepts (`model.structure.calibration_value_types()`): an aggregate model accepts `"initial_condition"`. A type the kind does not accept raises a `ValueError` with the engine's message, which names the kind, when you create the `Calibrator`. A `"parameter"` that the model does not have, or that a formula or a series sets, raises a `ValueError` with the engine's message at the same time.

The engine holds every rule of a problem and of its parameters, and checks them when you build the object: the Python classes send their JSON to it and raise its message. The same rules refuse a problem written as JSON, which no Python class checked.

#### Infinite bounds

An infinite bound gives a prior on a half-line, such as `[0, inf]` for [sequential Monte Carlo](https://munqu.github.io/commol/latest/guide/uncertainty/smc/index.md), so a problem keeps it with either optimizer. An optimizer needs finite bounds: each start of a fit refuses an infinite bound, with a message that names the parameter (see [Optimizers](https://munqu.github.io/commol/latest/guide/calibration-optimizers/#nelder-mead)). So do the methods that read the bounds as a box: `StructuralRank`, which draws its points inside them, and `SampleIdentifiability(reference="bounds")`, which measures the sample against the uniform distribution on them; give it `reference="prior"`. A NaN bound is always refused.

## Losses

A problem has a loss or observation models, exactly one, and neither has a default: what to fit is a modelling choice. A loss measures the residuals; [observation models](https://munqu.github.io/commol/latest/guide/uncertainty/observation-models/index.md) say how each series scatters, and the fit maximizes their likelihood, so its loss is `−log L`. `CalibrationProblem` raises a `ValueError` with both or neither.

| `loss_function` | Formula (residual `r = observed − predicted`, weight `w`) | Use when                              |
| --------------- | --------------------------------------------------------- | ------------------------------------- |
| `"sse"`         | `Σ w·r²`                                                  | The usual choice                      |
| `"rmse"`        | `√(Σ w·r² / Σ w)`                                         | You want the error in the data's unit |
| `"mae"`         | \`Σ w·                                                    | r                                     |

How weights count

Every loss uses a weight the same way: `weight=2.0` makes an observation count twice as much as one with weight 1.0. With every weight at its default of 1.0, the losses are the plain sum of squares, root mean square and mean absolute error. `LossConfig` in `crates/commol-calibration/src/types.rs` computes them; the discrepancy (`crates/commol-calibration/src/discrepancy.rs`) applies them.

With `normalize_observations=True`, each residual is first divided by the RMS of the observations of its series (its `label`), whatever their size; a series of zeros keeps its residuals.

A run the model does not allow gets a penalty instead of a loss: a run with values that are not finite, or a difference step that leaves an amount below zero (`InfeasibleStateError`, see [Amounts below zero](https://munqu.github.io/commol/latest/guide/transitions/#amounts-below-zero)). The penalty is much larger than any fit, and the run is not recorded in the history, so the optimizer moves away from it and goes on. Any other error of a run, such as a rate that cannot be evaluated or that is not a number, stops the calibration with its message (`OptimizationObjective` in `crates/commol-calibration/src/objective.rs`, the only place that turns an infeasible point into a penalty).

## Stochastic engines

With a stochastic engine, one run per evaluation would make the loss change from one evaluation to the next for the same parameters, and Nelder-Mead and particle swarm would chase the noise. So each evaluation runs `replicates` replicates with **common random numbers**: the same replicate seeds at every evaluation, derived from `seed`. The loss is then a deterministic function of the parameters (`CalibrationProblem::with_replicates` in `crates/commol-calibration/src/calibration_problem.rs`).

You choose what each observation is compared with; there is no default, because what to fit is a modelling choice:

| `replicate_summary` | Compared with each observation               | Loss                                         |
| ------------------- | -------------------------------------------- | -------------------------------------------- |
| `"mean"`            | The mean of the replicates                   | `loss_function`                              |
| `"median"`          | The median                                   | `loss_function`                              |
| `Quantile(q)`       | The quantile `q`, a level between 0 and 1    | `loss_function`                              |
| `"crps"`            | The empirical distribution of the replicates | The continuous ranked probability score, \`E |

```python
stochastic = basic_model(None, 0.1, engine="StochasticSteps")
runs = Simulation(basic_model(0.4, 0.1)).run(num_steps=50)
problem = CalibrationProblem(
    observed_data=[
        ObservedDataPoint(at=step, output="B", value=runs["B"][step])
        for step in range(5, 51, 5)
    ],
    parameters=[CalibrationParameter(id="k1", parameter_type="parameter", min_bound=0.0, max_bound=1.0)],
    loss_function="sse",
    optimization_config=NelderMeadConfig(max_iterations=200),
    replicates=50,
    replicate_summary="crps",  # or "mean", "median", Quantile(0.9)
    seed=7,
)
result = Calibrator(Simulation(stochastic), problem).run()
print(round(result.best_parameters["k1"], 1))  # 0.4
```

| Rule                                                                                                                                                                                                                   | Where                                                                                                                                      |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| A stochastic engine needs `replicates`, `replicate_summary` and `seed`; without one, `Calibrator` raises a `ValueError` that names the engine, and the message lists the summaries                                     | `CalibrationProblem::with_replicate_settings` in `crates/commol-calibration/src/calibration_problem.rs`; `SimulationEngine::is_stochastic` |
| A deterministic engine does not use `replicates` and `replicate_summary`                                                                                                                                               | The same                                                                                                                                   |
| A stochastic engine needs a loss: with `observation_models`, `Calibrator` raises a `ValueError`                                                                                                                        | `CalibrationProblem::new`; `Discrepancy::set_summary`                                                                                      |
| The summaries and the CRPS are computed in `LossConfig`, and the observation weights apply to every option                                                                                                             | `LossConfig::replicate_loss` in `crates/commol-calibration/src/types.rs`                                                                   |
| The median and `Quantile(q)` are the one quantile of commol, the one of `weighted_quantiles` and `SimulationReplicates.quantiles` (NumPy's `method="hazen"`): `Quantile(0.25)` of the replicates 1, 2, 3, 4, 5 is 1.75 | `ReplicateSummary::summarize`; `statistics::quantiles` in `crates/commol-calibration/src/statistics.rs`                                    |
| A constraint at positions is checked on every replicate                                                                                                                                                                | `CalibrationProblem::evaluate`                                                                                                             |

With one replicate the CRPS is the absolute error. The [predictive](https://munqu.github.io/commol/latest/guide/uncertainty/#the-predictive) of a sample runs every replicate of each draw.

## Results

`Calibrator(simulation, problem)` checks the problem against the model, and `run()` returns a `CalibrationResult`:

| `CalibrationResult` field | Meaning                                                                                                                                                                                                                                                                                                                    |
| ------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `best_parameters`         | `dict[str, float]`: the best value of every unknown, in the order of `problem.parameters`                                                                                                                                                                                                                                  |
| `final_loss`              | The loss at `best_parameters`; with observation models, the negative log-likelihood                                                                                                                                                                                                                                        |
| `iterations`              | The optimizer iterations performed                                                                                                                                                                                                                                                                                         |
| `converged`               | `True` only when the optimizer met its convergence test (a stop rule for a particle swarm, or the test of Nelder-Mead for a swarm with a polish); a run that used all `max_iterations` is `False`. See [Optimizers](https://munqu.github.io/commol/latest/guide/calibration-optimizers/#converged-and-termination_reason). |
| `termination_reason`      | Why it stopped                                                                                                                                                                                                                                                                                                             |
| `starts`, `failed`        | Every start that finished, and each start that failed with its reason. See [Several starts](https://munqu.github.io/commol/latest/guide/calibration-optimizers/#several-starts).                                                                                                                                           |
| `seed`                    | The seed of the calibration's random numbers (`Calibrator.seed`). See [Reproducibility](https://munqu.github.io/commol/latest/guide/calibration-optimizers/#reproducibility).                                                                                                                                              |

```python
print(result.converged, result.termination_reason)
print(f"loss = {result.final_loss:.3g} after {result.iterations} iterations")
```

The root `commol` exports `CalibrationResult` and the class of each of its fields, such as `StartSummary`, so a typed function names them with no import from a private module:

```python
from commol import CalibrationResult, StartSummary


def converged_starts(result: CalibrationResult) -> list[StartSummary]:
    """The starts whose optimizer met its convergence test."""
    return [start for start in result.starts if start.converged]


print(len(converged_starts(result)), "of", len(result.starts), "starts converged")
```

Every class that a public member returns has one public path ([API Reference](https://munqu.github.io/commol/latest/api/index.md)): `BootstrapResult`, the result of a bootstrap, is in `commol.resampling`.

| `Calibrator` member                                     | What it does                                                                                                                                                                                      |
| ------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `run(starts=1)`                                         | Runs the optimizer from `starts` start points and returns the best `CalibrationResult`. See [Several starts](https://munqu.github.io/commol/latest/guide/calibration-optimizers/#several-starts). |
| `run_with_history()`                                    | Returns a `CalibrationHistory`: the result and every evaluation of a feasible point.                                                                                                              |
| `uncertainty(method)`                                   | Runs an uncertainty method. See [Uncertainty](https://munqu.github.io/commol/latest/guide/uncertainty/#the-entry-point).                                                                          |
| `identifiability(method)`                               | Runs an identifiability method. See [Identifiability](https://munqu.github.io/commol/latest/guide/uncertainty/identifiability/index.md).                                                          |
| `seed`                                                  | The seed of the calibration's random numbers: `problem.seed`, or a seed drawn once and logged.                                                                                                    |
| `num_observations`, `num_parameters`, `parameter_names` | Facts about the problem.                                                                                                                                                                          |

## Writing the result back

`Model.apply_calibration_parameters(result, problem)` writes every calibrated value into the model, routed by its `parameter_type`:

| `parameter_type`      | Written to                                                                           |
| --------------------- | ------------------------------------------------------------------------------------ |
| `"parameter"`         | The model parameter with that id                                                     |
| `"initial_condition"` | The initial conditions, so the model rebuilds exactly the state the optimizer scored |
| `"factor"`, `"noise"` | Nothing: they describe the observations, not the model                               |

It accepts a `CalibrationResult` or a plain `{id: value}` mapping, such as one of `sample.draws()`; a `ParameterSample` has no single set of values and raises `TypeError`. It computes the new definition first, so a rejected value leaves the model unchanged. To set values by hand, use `Model.update_parameters({...})`.

## Saving a result

A long calibration and its analysis can run in two processes. Every result writes itself to a JSON file with `to_json(file_path, indent=2)`, and its class reads the file back with `from_json(file_path)`, as `Model` does. The result read back equals the result written, and the methods that take a result accept it, such as `StartsIdentifiability(result=...)` and `Collinearity(at=...)`.

```python
from commol import CalibrationResult

result.to_json("fit.json")

# Later, in another process:
fit = CalibrationResult.from_json("fit.json")
print(fit == result)  # True
```

| Rule                     | What it means                                                                                                                                                                                                                                                                                                     |
| ------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| One class reads the file | `from_json` returns its own class: `BootstrapResult.from_json` (from `commol.resampling`) reads a bootstrap. A file whose fields do not fit the class raises `pydantic.ValidationError`, which names each field that does not fit. The file holds no name of its class, so a class with the same fields reads it. |
| Every field is written   | Nulls too, as UTF-8; a number that is not finite is the text `"Infinity"`, `"-Infinity"` or `"NaN"`, and long numeric arrays are on one line.                                                                                                                                                                     |
| One release              | A file is read by the release of commol that wrote it, as a model file is.                                                                                                                                                                                                                                        |

The result of a run and of replicates (`SimulationResults`, `SimulationReplicates`) has no file of its own: save the model and its seed, and run it again.

## Checklist

- [ ] Every unknown is `None` in the model and has a `CalibrationParameter`.
- [ ] Every observation names an output of the model (`Simulation.simulation_outputs`).
- [ ] The bounds are realistic, and the result is not stuck at a bound.
- [ ] `result.converged` is `True`, or you know why not.
- [ ] You simulate the calibrated model (`apply_calibration_parameters`, then `run`).

## Next steps

| To learn                                | Read                                                                                                                  |
| --------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| Fitting initial conditions              | [Calibrating Initial Conditions](https://munqu.github.io/commol/latest/guide/calibration-initial-conditions/index.md) |
| Fitting several or partial observations | [Observations](https://munqu.github.io/commol/latest/guide/calibration-observations/index.md)                         |
| Tuning the optimizer                    | [Optimizers](https://munqu.github.io/commol/latest/guide/calibration-optimizers/index.md)                             |
| Uncertainty                             | [Uncertainty](https://munqu.github.io/commol/latest/guide/uncertainty/index.md)                                       |
