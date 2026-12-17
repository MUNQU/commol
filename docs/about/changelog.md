# Changelog

[Back to Home](../index.md)

All notable changes to Commol will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `scale="log"` of `CalibrationParameter`: an optimizer searches the
  parameter in `ln θ`, between the logarithms of its bounds, which must be
  positive and finite. A particle swarm draws and moves its particles, and
  Nelder-Mead its simplex, in `ln θ`; the starts of `run(starts=n)` fill the
  Latin hypercube in `ln θ`, and a start without `initial_guess` is the
  geometric mean of the bounds. Results stay in the values of the parameter.
  The default, `"linear"`, searches as before. See
  [The scale of a parameter](../guide/calibration-optimizers.md#the-scale-of-a-parameter).

- `observed_keywords={...}` of `plot.series`, `plot.cumulative` and
  `plot.observations` (of `SimulationResults`, `SimulationReplicates` and
  `Predictive`) and of `plot_compared`, with both kinds of panels: passed to
  `Axes.scatter` of the observed points, each in place of the default of its
  name (red, `s=30`, `alpha=0.7`, above the model), such as `{"s": 18}`. The
  label of the points stays that of commol: `label` raises `ValueError`, as
  does `observed_keywords` on a figure with no observed points.
  `band_keywords={...}` now also styles the band of the model in
  `plot.series` of replicates and of a predictive, in `plot.cumulative` of a
  predictive and in `plot_compared(panels="series")`, with or without
  `window`, where each band keeps the color of its key; the prediction
  intervals keep their style. Without them, the figures draw as before. See
  [Plotting](../guide/simulations.md#plotting).
- `window_style="points"` of `plot.observations` (of `SimulationResults`,
  `SimulationReplicates` and `Predictive`) and of
  `plot_compared(panels="observations")`: a value with a window is a point at
  `at`, the end of its window, which the legend shows for the model, and the
  band of replicates or of a predictive is one area filled through the values
  at their `at`. The default, `"steps"`, draws as before. With `"points"`, the
  other keyword arguments style the points. `band_keywords={...}`, for
  replicates, a predictive and `plot_compared(panels="observations")`, styles
  the band in either style. See
  [A panel per observed series](../guide/simulations.md#a-panel-per-observed-series).
- `commol.plotting.SeriesSum(label, series)`: an entry of `series` of
  `plot.series`, `plot.cumulative` and `plot_compared` that draws the sum of
  several output names, bin or accumulator ids on one panel, under its own
  label. Replicates and draws are summed first, so the band of the sum is the
  band of the sums of each replicate or draw, with the weights of the draws;
  with `window`, the line is the gain of the sum over each window. The panel
  draws the observations of its label. See
  [A panel of a sum](../guide/simulations.md#a-panel-of-a-sum).
- `commol.plotting.plot_forest({quantity: {row: estimate}}, reference=...,
  highlight=...)`: a forest plot, one panel per quantity and one row per
  result or method, with the central value as a point and its interval as a
  line, an optional dashed rule (such as 0) and one row in color. An estimate
  is a `ParameterSummary` (`ParameterSample.summary`), a `ScenarioSummary`
  (`Scenarios.summary`, `Scenarios.compare`), the mapping of
  `member_statistics` or of a block of a report, or a tuple `(centre, lower,
  upper)`, drawn as given. See
  [Compare intervals in a forest plot](../guide/simulations.md#compare-intervals-in-a-forest-plot).
- `ObservedDataPoint(background=...)`: a known number, 0 or more and 0 by
  default, added to the prediction of the observation after its scale and its
  factor, in the units of `value`: a calibrated factor does not multiply it,
  and a count model reads a mean above 0 where the model gives 0. An
  observation with `parts=K` has `background / K` in each part. The loss, the
  likelihood, the predictive, the scores, the figures, the `observed` block of
  a report (`backgrounds`) and a `PredictionSpec(background=...)` of a
  prediction profile read it; a cumulative figure takes it from each observed
  value. See
  [Known backgrounds](../guide/calibration-observations.md#known-backgrounds).
- `commol.dependence`: whether the values of each series are independent,
  and how strongly they depend. `series_dependence(values, observations,
  max_lag, replicates, confidence_level, seed)` reads any values, one per
  observation; `residual_dependence(predictive, observations, noise,
  max_lag, randomizations, reference, confidence_level)` reads the quantile
  residuals (`DistributionNoise()`) or the additive residuals (`NoNoise()`)
  of a predictive. Each series, read on the grid of its smallest spacing
  with each lag over its pairs, has its autocorrelations, the robust
  portmanteau `Q̃` of Dalla, Giraitis and Phillips (2022) with its p-value,
  and the integrated autocorrelation time `τ` by Geyer's initial monotone
  sequence with its band; the series together have their correlations and
  the factor by which the dependence multiplies the information. The
  required `max_lag`, a whole number of at least 1, is the largest lag of the
  autocorrelations and of `Q̃`, in steps of the grid of each series. The
  required `reference` is `AtParameters(replicates)`, for held-out data, or
  `Refitted(replicates, starts=1)`, which refits data drawn at the fit and
  holds for the data of the fit. `Q̃` sums only the lags of 4 pairs or
  more: `few_pairs` gives the others with their pairs, and a series with
  no lag left has no `Q̃`, with its `portmanteau_reason`. The result is
  `SeriesDependence`. See [Dependence](../guide/uncertainty/dependence.md).

- `commol.scores.quantile_residuals(predictive, observations, DistributionNoise())`:
  the randomized quantile residuals of Dunn and Smyth (1996), `Φ⁻¹` of the
  PIT of the mixture of the observation models over the draws, read from the
  nearer tail, so a value far in the upper tail has a finite residual. They
  are standard normal for data the predictive did not see; another noise
  raises a `TypeError`. The engine gives both tails of every observation
  model, sums of parts included, from special functions now in
  `commol-statistics`. See
  [Quantile residuals](../guide/uncertainty/index.md#quantile-residuals).

- `ObservedDataPoint(parts=K)`: a value that is the sum of `K` independent
  observations over equal parts of its window, such as a weekly total of
  daily counts; `parts=1` by default, and more than 1 needs a `window`. The
  prediction is the sum of the means of the parts, and the observation model
  of the series reads the sum: `PoissonObservations` as `Poisson(M)`,
  `NormalObservations` as `N(M, K · sd²)`, and
  `NegativeBinomialObservations(sum="exact" | "moments")` as the exact
  convolution of the parts or the negative binomial of its mean and
  variance. A negative binomial series with parts needs `sum`, and one
  without parts refuses it; the other models refuse parts. `"exact"` costs about
  `K · y` operations at a total `y`, about 1 ms at a total of 10⁵ in seven
  parts, and computes at most 1 000 000 counts: a total at that count, or a
  tail or an information with no negligible term below it, as at a large
  `overdispersion`, raises a `RuntimeError` that names the observation, its
  total, the mean of the total, `φ` and the counts, and points to
  `sum="moments"`; it never switches on its own. The draws of
  `DistributionNoise()` and `ParametricBootstrap`, the log score, the
  gradients and the expected information read the sum as its model does. See
  [Parts of a window](../guide/calibration-observations.md#parts-of-a-window)
  and [Sums of parts](../guide/uncertainty/observation-models.md#sums-of-parts).

- `Aggregate.scored_amounts`, a `dict[str, ScoredAmount]`: the scored
  amounts that `Model.apply_calibration_parameters` writes for the
  compartments that the bins and the fractions build only to their last
  bits, each with the amount they `built` and the amount the calibration
  `scored`, at most 64 units in the last place apart. The build applies a
  scored amount last, while its compartment still builds `built`, has no
  `compartment_amounts` entry and is not of a bin left `None`, and ignores it
  otherwise, so an edit of the model takes effect, whatever its path.
  `compartment_amounts` holds only what the user declares, a value a
  calibration sets for an exact compartment among them, which an update of
  its bin keeps as before. `describe()` says in one line how many
  compartments start from a scored amount. A file with a non-empty
  `scored_amounts` needs this release or later; a model with none writes no
  field. See
  [Writing back](../guide/calibration-initial-conditions.md#writing-back).

- Ctrl-C stops a method that logs its steps: it starts no new step, waits
  for the steps already running, and raises `KeyboardInterrupt`, whatever
  the level of the logger. See
  [Stop a long method](../getting-started/quickstart.md#stop-a-long-method).
- More long methods log their steps at `INFO`, on the logger of their
  module: each block of a block jackknife (`commol.resampling`); each fit
  of jackknife+, EnbPI and rolling conformal (`commol.conformal`); each
  generation of a Gibbs posterior, a Bayesian posterior and ABC-SMC, with
  its level, and each replicate and round of a calibrated `η`
  (`commol.smc`); and the model runs of ABC rejection (`commol.smc`), a
  Laplace mixture (`commol.local`), each sensitivity method
  (`commol.sensitivity`) and a predictive, at each 1 % of the runs. See
  [Log messages](../getting-started/quickstart.md#log-messages).
- `ObservedDataPoint(outputs=[...], coefficients=[...])`: one known
  coefficient per output, so the observation predicts the weighted sum
  `Σ coefficient · output`, then times its scale and its factor. A count
  model reads that sum as one count. Each coefficient is finite and 0 or
  more, and one is above 0; `coefficients` with `output` is refused. The
  loss, the likelihood, the predictive, the figures, the `observed` block of
  a report (`coefficients`), the noise floor of a profile and the dense design
  of finite differences read them. See
  [Weighted sums](../guide/calibration-observations.md#weighted-sums).
- A method that runs for long logs each step it finishes, at `INFO`, on the
  logger of its module: each start of `Calibrator.run` (`commol`), each
  replicate of a bootstrap (`commol.resampling`), and each stage and side of
  a profile (`commol.profiles`), with the count done over the total, such as
  `Replicate 12 finished (37/100): loss 1.280412e3, converged`. The starts
  of a replicate log at `DEBUG`. An identifiability method logs its start
  and its end with its duration (`commol.identifiability`). A handler that
  raises an `Exception` loses its record, never the result. See
  [Log messages](../getting-started/quickstart.md#log-messages).
- Every result writes itself to a JSON file with `to_json(file_path,
  indent=2)`, and its class reads it back with `from_json(file_path)`, as
  `Model` does: `CalibrationResult.from_json("fit.json")` returns a
  `CalibrationResult` equal to the result written. A result read back feeds
  the methods that take a result, such as `StartsIdentifiability(result=...)`
  and `Collinearity(at=...)`, and its sample draws the same members. A file
  whose fields do not fit the class raises `pydantic.ValidationError`; the
  file holds no name of its class, so a class with the same fields reads it.
  `SampleMethod` refuses a setting that is not finite, which JSON cannot
  hold. See
  [Saving a result](../guide/calibration.md#saving-a-result).
- `ParticleSwarmConfig(polish=NelderMeadConfig(...))`: each start runs the
  swarm, then Nelder-Mead from the best point of the swarm of that start.
  The start ends at the point, the loss and the convergence of Nelder-Mead,
  `iterations` counts both stages and `termination_reason` is that of
  Nelder-Mead. Every fit of the problem polishes: the starts of
  `Calibrator.run`, which `StartsIdentifiability` reads, the refits of an
  uncertainty method and the subproblems of a profile. The `verbose` of the
  polish writes the table of Nelder-Mead. See
  [Optimizers](../guide/calibration-optimizers.md#polish-with-nelder-mead).
- `ObservedDataPoint(scale=...)`: a known positive number, 1 by default, that
  multiplies the prediction of the observation, with its factor. A count
  model reads the mean `scale · model`, so a count observed on a known share
  of the model output stays whole. The loss, the likelihood, the
  predictive, the scores, the figures, the `observed` block of a report
  (`scales`) and a `PredictionSpec(scale=...)` of a prediction profile read
  it. See
  [Observations](../guide/calibration-observations.md#known-shares-scales).
- `ModelBuilder.add_matrix(id, stratification, values, unit, description)`
  adds a matrix between the categories of a stratification, and a
  transition rate reads it with `matrix_sum(M, e)`: in a compartment of
  category `i`, `Σ_j M[i, j] · e_j`, with each bin of `e` read as its amount
  in category `j` and `total` as the total of `j`. Every engine runs it. A rate
  or a formula parameter reads the entries as `M_<i>_<j>` and the spectral
  radius of the matrix as `M_radius`. The unit check, the equations and
  `Model.describe` read the matrix. See
  [Matrix sums](../guide/mathematical-expressions.md#matrix-sums).
- `ModelBuilder.add_matrix(row_scales=..., column_scales=...)`: a constant or
  a parameter to calibrate multiplies the row or the column of a category, so
  the model reads `diag(a) · values · diag(b)`. A calibration constraint reads
  `M_<i>_<j>` and `M_radius` of the scaled matrix at the values of each point,
  so a bound such as `2 - k * M_radius` is one constraint; a rate reads them at
  the values of its run. See
  [Constraints](../guide/calibration-constraints.md#a-bound-on-a-matrix).
- `GibbsResult` and `ConformalResult` give `block_length`, as the
  bootstraps, the jackknife and the sandwich do: the length a method ran
  with. `GibbsResult` gives it for
  `InformationMatchingEta` and `BootstrapCoverageEta`, and `None` for a
  number `η`; `ConformalResult` for `JackknifePlus` and `EnbPI`, and `None`
  for the variants without blocks. See
  [Sequential Monte Carlo](../guide/uncertainty/smc.md#what-means) and
  [Conformal Prediction Intervals](../guide/uncertainty/conformal.md#results-plots-and-reports).
- `GibbsResult.degrees_of_freedom`: the degrees of freedom `ν` that
  `InformationMatchingEta` reads from its blocks, `None` for a number `η` and
  for `BootstrapCoverageEta`. Below 10, a note in `diagnostics.notes`, also
  logged as a warning, gives `ν` and the coverage to expect of 90 %
  intervals. In Rust, `InformationCalibration::few_coverage`,
  `smc::FEW_DEGREES_OF_FREEDOM`, `smc::FEW_COVERAGE_LEVEL` and
  `special::student_t_two_sided_tail` are new. See
  [Sequential Monte Carlo](../guide/uncertainty/smc.md#what-means).
- `ProfileIdentifiability(result=profiles)` in `commol.identifiability`: the
  identifiability report of the verdicts of a `ProfileResult`, run through
  `Calibrator.identifiability` as every identifiability method. It runs no
  model, and it refuses the profiles of another problem with a `ValueError`
  that names the parameters of both. See
  [Profile Likelihood](../guide/uncertainty/profiles.md#verdicts-and-the-identifiability-report).
- The fractions of a stratification can differ by the category of a
  stratification declared before it:
  `stratification_fractions={"type": {"by": "group", "g1": {"t1": 0.25,
  "t2": 0.75}, "g2": {"t1": 0.5, "t2": 0.5}}}`. The stratifications stay
  apart, so a rate reads `A_g1` and a condition names `g1`. The engine checks
  that `by` is declared before, that every compartment of the stratification
  has a category of it, and each split, with a message that names the
  stratification and the category. See
  [Building Models](../guide/building-models.md#fractions-that-differ-by-category).
- `StratificationCondition(categories=[...])`: a condition of a stratification
  or of a stratified rate matches any category of a set, such as
  `StratificationCondition(stratification="group", categories=["g3", "g4"])`.
  A stratification then splits only some categories of an earlier one, and
  one stratification keeps the categories that a matrix couples, so
  `matrix_sum`, `M_radius` and a split by category work in a model where only
  some groups have a later stratification. A set counts as one condition when
  the most specific stratified rate wins. The engine refuses a condition with
  both `category` and `categories`, an empty set, a category twice, a category
  its stratification does not have, or `to` with a set.
  `Aggregate.subgroup_total` reads the categories of one stratification as a
  set, and the description writes `where group in {g3, g4}`. See
  [Building Models](../guide/building-models.md#a-condition-on-a-set-of-categories).

### Changed

- **Breaking:** `SandwichResult.degrees_of_freedom` is a field, a
  `dict[str, float]` of the degrees of freedom of each parameter, where it was
  a method that gave `blocks − 1` for all of them, and
  `LocalResult.degrees_of_freedom()` is gone. Each parameter reads its own
  from the share of its Gauss–Newton curvature that each block holds (Bell and
  McCaffrey 2002): `blocks − 1` when every block holds the same share, fewer
  when few blocks read it. The draws of a sandwich are a grouped t whose
  margin for each parameter is the t of its degrees of freedom, the same
  draws as before when they are all equal. Read
  `result.degrees_of_freedom["name"]` in place of
  `result.degrees_of_freedom()`. See
  [Sandwich](../guide/uncertainty/local.md#sandwich).

- `commol.scores.pit(predictive, observations, DistributionNoise())` reads the
  distribution functions of the observation models: each value is
  `F(y⁻) + v · p(y)` of the mixture over the draws, exact for any sample, also
  a sample of one point such as `Calibrator.point_sample(fit)`, and `F(y)`
  whatever the seed for a model with no atoms. Before, it was the PIT of
  draws of the noise, a Monte Carlo estimate of the same value. With
  `NoNoise()` and `ResidualNoise(...)` the values do not change, up to
  rounding.

- The incomplete gamma and beta functions read Stirling's series from a
  shape of 10, so the distribution functions, quantiles and draws by
  inversion of `Gamma` and `Beta` priors, the p-values of PRCC and the
  Student t quantiles of local bands change in their last digits, more
  accurate than before.

- A multinomial draw gives the last category with a positive share the units
  left, with no draw, when the shares sum to 1 within rounding: in a bin split
  by `rounding="random"`, the last compartment, and in `StochasticSteps`, the
  last flow out of a compartment whose proportional rates sum to 1 within
  rounding. Before, that category drew a uniform or not by the last bit of the
  shares, so two shares one bit apart, such as an amount written back by
  `Model.apply_calibration_parameters`, gave another run of the same seed. The
  distribution of the draws is the same, but a seeded run of
  `StochasticEvents` or `StochasticSteps` with `rounding="random"`, or of
  `StochasticSteps` with such rates, can change from this version. See
  [Whole units](../guide/stochastic.md#whole-units).
- `InitialCompartment`, the entry of `Aggregate.initial_state`, has a fifth
  field, `scored`: whether a scored amount (`scored_amounts`) set the amount
  of the compartment. Code that unpacks an entry into four names, such as
  `name, bin, categories, amount = entry`, now raises `ValueError`; read the
  fields by name. See
  [Writing back](../guide/calibration-initial-conditions.md#writing-back).
- The engine checks that a calibration problem leaves no value missing when
  the problem is built, as it does for a `SensitivityAnalysis`: it writes each
  value at the point of its bounds nearest 0, with the
  `initial_condition_remainder`, and refuses a parameter or an initial amount
  that the model leaves `None` and the problem does not set. The `Calibrator`
  checks no value of its own: it builds the problem, then checks the unit of
  the remainder (`ModelStructure.check_calibration_values`). A problem with
  one fault gets the message it got before. A problem with several can report
  another one first: the unit of the remainder is now checked after every
  check of the engine, and the values after the settings of the optimizer and
  the loss, so a remainder in the wrong unit and an unknown observed output
  report the output. The warning on constraint positions beyond the
  observations is no longer logged when the problem does not build. In Rust,
  `CalibrationProblem::new` takes the remainder after the parameters, in
  place of `with_initial_condition_remainder`, and `check_model_values` and
  its binding `commol_rs.calibration.check_model_values` are removed, so
  every caller of `new` gets the check. See
  [A run needs every value](../codebase/decisions/model-structure.md#a-run-needs-every-value).
- On `StochasticEvents` and `StochasticSteps` with a `rounding`, a bin whose
  amount is not whole now builds, where `build` raised `ValueError`. Each run
  starts it at its nearest whole number, a half up whatever its split, so a
  bin below half a unit starts empty. With no rounding, such an amount is
  refused as before, with the message that names the two roundings. See
  [Whole units](../guide/stochastic.md#whole-units).
- **Breaking:** a problem with a `loss_function` refuses an observation with
  `trials` or with `parts` above 1, fields of an observation model that a loss
  does not read, with a message that names the observation and the field and
  says that it needs `observation_models`. Before, a loss ignored `trials`.
  Drop `trials` from the observations of a loss, or fit them with a
  `BinomialObservations()` model. See
  [Noise parameters](../guide/uncertainty/observation-models.md#noise-parameters).
- **Breaking:** `SampleIdentifiability` judges what a sample learned against
  its reference, and takes two more required settings,
  `contraction_threshold` and `bound_share`, and the optional
  `log_parameters`. A parameter whose contraction is below
  `contraction_threshold` is now `poorly_determined`, with the reason
  "Sample: contraction 0.03, below 0.5."; a mode now counts only when its dip
  is deeper than three standard errors of a kernel density reflected at the
  bounds, after equal draws are merged, so a flat marginal no longer shows
  noise modes. Verdicts change: a sample of its reference was
  `poorly_determined` by its false modes and is now so by its contraction,
  and a sample whose marginals all contract less than the threshold is no
  longer `determined`. `SampleSection` adds `contraction_threshold`,
  `bound_share`, `log_parameters`, `effective_size`, `mass_below`,
  `mass_above`, `at_bound` (the sides whose bound, not the data, sets the
  marginal, which do not set the verdict), `overlap`, `bins`, `directions`
  (each a `Direction`, with its data `DirectionData`), `hidden_ridges`,
  `draws_per_parameter` and `warnings`, and `SampleSectionData` the same
  keys in the same order; every measure of the shape of a parameter of
  `log_parameters` (its contraction, correlations, modes, density at a bound
  and directions) reads `ln θ`. A
  `SampleIdentifiability` or a report written before this change does not
  read back: give the two thresholds. In Rust, `sample_identifiability`
  takes the settings and a seed, and `identifiability::Reference` is
  removed; `identifiability::Direction`, `distribution::BoundSide`,
  `ParameterSample::distinct`, `Distribution::log_variance`,
  `Distribution::smoothed_at_bound` and `Stream::SampleDirections` are
  new. See [A sample](../guide/uncertainty/identifiability.md#a-sample).
- **Breaking:** `SampleSection.correlation`, and its key in
  `SampleSectionData`, hold `None` with a parameter whose weighted variance
  is 0: one constant in every draw, or any of a sample of one distinct draw.
  Before, they held `NaN` or rounding noise. Check an entry for `None` before
  you compute with it. In Rust, `SampleIdentifiability::correlation` is
  `Vec<Vec<Option<f64>>>`. See
  [A sample](../guide/uncertainty/identifiability.md#a-sample).
- **Breaking:** a build logs one `INFO` record, with the number of bins,
  parameters, transitions and outputs; the records of each bin,
  accumulator, stratification, matrix, parameter and transition of a
  `ModelBuilder` are at `DEBUG`. Set the logger `commol` to `DEBUG` to read
  them.
- **Breaking:** with a `sample`, each entry of a report
  (`Model.applied_parameters`, `ModelStructure.report_sections`) holds its
  `EntrySpread` under the key `spread`, not `interval`. A report saved as JSON
  before this change has the key `interval`: read `spread`.
- **Breaking:** the engine holds the one rule of a fit of a problem: a
  `CalibrationResult` that lacks a parameter of the problem or has one the
  problem does not have is refused, with the message `The fit is not a fit
  of this problem: it lacks ["k1"] and has ["k2"], which the problem does not
  have`. `Calibrator.point_sample`, `ResidualNoise(fit=...)` and
  `Collinearity(at=result)` refuse such a fit, and `StartsIdentifiability`
  refuses such a start (`A start is not a start of this problem: ...`).
  Before, all of them except `point_sample` accepted an extra parameter.
- **Breaking:** the engine holds every rule of a calibration problem and of
  an uncertainty method, and Python holds no copy: each class sends its JSON
  to the engine when it is built and raises the message of the engine. A
  problem or a method written as JSON meets the same rules. Several messages
  change: two parameters with one id say `Two parameters have the id 'k'`,
  a loss with observation models says `not both`, a problem with neither
  says `There is no default`, and a list of names in a message is written
  as Rust writes it, `["k1"]`. See
  [Calibration](../guide/calibration.md#unknowns).
- **Breaking:** a `CalibrationParameter` with a NaN bound, `max_bound` not
  above `min_bound`, or an `initial_guess` that is not finite or outside its
  bounds is refused by the engine too, so a problem in JSON can no longer
  calibrate a parameter of zero width. An infinite bound stays valid for a
  prior; every run of an optimizer refuses it with a message that names the
  parameter (before, a swarm panicked and Nelder-Mead named no parameter),
  and so do `StructuralRank` and `SampleIdentifiability(reference="bounds")`,
  which gave a contraction of 1 and the verdict `determined`. See
  [Infinite bounds](../guide/calibration.md#infinite-bounds).
- **Breaking:** an `InputSpace` with neither distributions nor a sample is
  refused when `SensitivityAnalysis` reads it; before, the engine drew each
  input uniform on its bounds. One with both is refused; before, the engine
  ignored the distributions. The check of the names and the bounds of a
  sample moves from `InputSpace.from_sample` to `SensitivityAnalysis`, and a
  `Uniform()` on an infinite bound is refused by `InputSpace.uniform_on_bounds`.
  See [Input spaces](../guide/uncertainty/sensitivity.md).
- **Breaking:** the engine writes the default label of a quantity of
  interest: a very small or very large position has an exponent with no
  sign or zero, `1e-7` and `2.5e16`, not `1e-07` and `2.5e+16`. Two
  quantities with one label are refused with a message that names the
  label.
- `score="spread"` without a sample is refused when a `SplitConformal` or an
  `AdaptiveConformal` runs, before it fits, not when it is built.

- **Breaking:** a split by category names exactly the categories of `by` that
  the compartments of its stratification have. A `type` on `g2` only, split by
  `group`, gives the split of `g2` alone, and a split of `g1`, which no
  compartment reads, is refused with a message that names `type` and `g1`.
  Migration: remove the split of each category that the conditions of the
  stratification leave out.
- **Breaking:** the engine checks the stratification each condition names,
  and its category, from `check_model`. The condition of a stratification
  names one declared before it, and the condition of a stratified rate one of
  the process. A model in JSON whose condition names another stratification
  built and expanded nothing for it; it is now refused, with a message that
  names the stratification. `ModelBuilder.add_stratification` refused it
  already. A condition of a stratification on a category its stratification
  does not have, such as `StratificationCondition(stratification="group",
  category="g9")`, built and expanded nothing; it is now refused, with a
  message that names the stratification and the category. The
  unknown stratification or category of a stratified rate gets the message of
  the engine, `Transition 'ab', stratified rate 0: the condition on 'group'
  names 'g9', which is not a category of 'group' (["g1", "g2"])`. Migration:
  name in each condition a stratification declared before it and one of its
  categories.
- **Breaking:** the engine refuses a condition of a stratification that gives
  neither `category` nor `categories`, with the message `Stratification
  'type': the condition on 'group' gives neither a category nor a set of
  categories; give one of them`. A model in JSON with such a condition built
  and split every compartment. The condition of a stratified rate that only
  sets `to` is unchanged. `ModelBuilder.add_stratification` no longer checks
  its conditions: a condition that names a stratification not declared before
  it, or that gives no category, raises `ValueError` at `build`, with the
  message of the engine, and no longer at the call. Migration: catch the error
  of a condition at `build`.
- **Breaking:** the engine holds every rule of a model that Python checked
  alone, from `check_model`, so a model in JSON (`Model.from_json`,
  `commol_rs.engine.Engine`) meets them too. It refuses two bins,
  accumulators, stratifications, transitions or parameters with one id
  (`Two bins share the id 'A'; give each bin its own id`); a stratification
  with no category or a category twice (`Stratification 'g' names the
  category 'g1' twice; name each category once`); a process without a bin or
  a transition (`The process has no transition; an aggregate model needs at
  least one transition`); `bin_amounts` that miss a bin or name one the
  process does not have (`Missing ids: ["B"], Extra ids: ["Z"]`); and a
  stratified rate with no condition or two conditions on one stratification
  (`Transition 'ab', stratified rate 0: two conditions name 'g'; give one
  condition per stratification`). A model in JSON with a repeated bin or
  transition, a repeated category, no transition, a missing bin amount (read
  as `0`), an unknown bin amount (ignored) or such a stratified rate built;
  it is now refused. Accumulator ids were not checked anywhere. The message
  of a transition that is not between bins or between the categories of one
  stratification names the ids that break the rule: `Transition 't2' mixes
  bins (["A"]) and categories (["g1"]); a transition moves between bins or
  between the categories of one stratification`. `ModelBuilder` no longer
  checks an id when it is added, and `Stratification` and `StratifiedRate`
  no longer check their categories and conditions when they are made: each
  of these errors is a `ValueError` at `build`, with the message of the
  engine. Migration: catch these errors at `build`, and read the new
  messages.
- **Breaking:** a model in which two things build one name is now refused
  at `build`, even when nothing reads that name. A name is a bin or an
  accumulator, a prefix of its categories, one of its outputs, a bin total, a
  partial bin total or a subgroup total. These models built before: two bins
  of one name (a bin `A_g1` next to the compartment `A_g1` of a bin `A`
  stratified by `group = [g1, g2]`); a bin and a partial total of another (a
  bin `A_t1` next to `A` stratified by `group` and `type = [t1, t2]`); a bin
  and an accumulator (both `A`), or an accumulator and a subgroup total; and
  one bin from two lists of categories (`A_a_b` for `group = [a, a_b]` and
  `type = [b, c]`, or two compartments `A_a_b` when `type = [b]` applies only
  in `a`). An initial condition or a remainder
  `A_g1` set the compartment of `A`, not the bin `A_g1`; a rate that read
  `A_t1` summed both totals; and the outputs of an accumulator `A` replaced
  those of the bin `A` in the results; all with no error. The message gives
  each clash once, at its shortest name, with what it names and the ids to
  rename: `'A_g1' names the compartment of bin 'A' in 'group:g1' and the bin
  'A_g1'. Rename bin 'A', bin 'A_g1' or category 'group:g1', so that each has
  a name of its own.` A bin that a subgroup total names, such as a bin
  `total_y` with a category `y`, was refused already; it gets this message in
  place of `Names built from a bin are also subgroup totals`. A category id
  that two stratifications share still builds; a rate that reads a name it
  gives two meanings is refused (see the entry of such a rate). Migration:
  rename a bin, an accumulator or a category so that each name names one
  thing. See
  [Names the engine sets](../guide/building-models.md#names-the-engine-sets).
- **Breaking:** a rate, a stratified rate or a formula parameter that reads
  a name to which a category id that two stratifications share gives two
  meanings is now refused at `build`. With `group = [a, b]` and
  `type = [a, c]`, `total_a` is the total of `group:a` and that of `type:a`,
  and `A_a` is the compartments of `A` in `group:a` and those in `type:a`.
  Such a rate read the sum of both meanings, with no error, so a compartment
  in both, such as `A_a_a`, counted twice: with a bin `A` of 1000 split in
  halves, `total_a` and `A_a` read 1000, while the initial condition `A_a`
  covers 500. The message names each formula and both meanings, and gives
  each meaning as a sum of names of one meaning when one is:
  `A rate or a formula parameter reads a name to which a category id that
  two stratifications share gives two meanings or more: transition 't_ab'
  reads 'total_a'. 'total_a' names the subgroup total of 'group:a' and the
  subgroup total of 'type:a'. Rename category 'group:a' or category
  'type:a', so that each has a name of its own. To keep the ids, read a
  meaning as a sum of names of one meaning: 'group:a' is 'total_a_a +
  total_a_c'; 'type:a' is 'total_a_a + total_b_a'.` Two kinds of rates that
  ran right are refused too. With two stratifications of disjoint conditions
  that share an id, such as `type = [x, y]` only in `group:a` and
  `kind = [x, z]` only in `group:b`, `total_x` summed each compartment once;
  read it as `total_a_x + total_b_x`, the two sums that the message gives.
  When `type = [a, c]` splits only `group:b`, `A_a` is the compartment of `A` in
  `group:a` and the partial total of `type:a`; a rate that read it read the
  compartment, which no other name is, so the message says that only a
  rename reads it: rename `a` in `group` or in `type`. The valid names that
  the message of an unknown subgroup total lists leave out the names of two
  meanings. A model whose formulas read no such name builds and runs as
  before. Migration: read the meaning you want as the sum of names of one
  meaning that the message gives, or rename a category. See
  [Names the engine sets](../guide/building-models.md#names-the-engine-sets).
- **Breaking:** an initial-condition id that is a compartment, a bin or a
  bin prefix and also a category, bare or qualified, is refused wherever the
  engine resolves it, as when the `Calibrator` is created. With a bin `A`
  and `group = [A, g2]`, the id `A` set the bin with no error, and a
  qualified id such as `group:g1` set the category when a bin had that id.
  The message names both, the other id that sets the category, when there
  is one, and what to rename: `Initial-condition id 'A' names the bin 'A' and
  the category 'group:A'. Write 'group:A' for the category. A bin has no
  other id: rename bin 'A' or category 'group:A', so that each has an id of
  its own.` The model still builds, and a remainder `A` is still the bin. An
  id that holds `:` and is no category is now a bin or a bin prefix, so a bin
  `x:y` of a stratified model, or the prefix `A_0:4` of `age = [0:4, 5:9]`,
  can be calibrated, as the remainder already took it; it was an unknown id.
  Migration: write the other id of the category, or rename the bin or the
  category to calibrate the bin. See
  [What an id can name](../guide/calibration-initial-conditions.md#what-an-id-can-name).
- **Breaking:** `Model.applied_parameters(values, problem, ...)` takes the
  problem the values came from, as `apply_calibration_parameters` does; it
  was optional. The problem declares the type of each value, which an id
  does not say, and the report marks a row `calibrated` only through it. A
  value that the problem does not declare is refused, as
  `apply_calibration_parameters` refuses it, now with the message `Values
  with no declared parameter type: ['k9']. Declared calibration parameters:
  ['k1']`; `apply_calibration_parameters` refuses it with the same message,
  which began `Cannot apply values with no declared parameter type`. A
  structure of a new kind takes the problem and the values in
  `ModelStructure.report_sections(model, problem, values,
  parameter_statistics)`, in place of the set of calibrated ids. Migration:
  `model.applied_parameters(result, problem)`. See
  [The applied parameters of a model](../guide/reports.md#the-applied-parameters-of-a-model).
- **Breaking:** a run refuses a parameter or a bin amount without a value
  with the message of the engine, which names each of them: `The model
  cannot run: the parameters ["k1"] and the amounts of the bins ["B"] have no
  value. Give them a value, or calibrate them and write the calibrated values
  back` (`ValueError` from `Simulation.run`, `run_at` and the replicates; the
  old message was `Cannot run Simulation: ...`). Every engine checks it
  before it runs, and a rate that reads a parameter without a value names it
  (`the parameter 'k1' has no value`), not an index. A bin amount without a
  value no longer runs as `0`. A bin left `None` needs a value in each of its
  compartments: a calibration of `B_g1` alone leaves `B_g2` without one
  (`the amounts of the compartments ["B_g2"]`), and the split of a category
  (`g1`, `group:g1`) shares out what the bin holds, so it gives none. An
  override (`compartment_amounts`) gives its compartment a value, also on a
  bin left `None`: with `{"A": None, "B": 1000}` and `{"A_g1": 500}`, a run
  names only `the amounts of the compartments ["A_g2"]`, and a remainder `A`
  keeps the 500 as an amount the model states. A value or a remainder that
  also sets a compartment without a value, such as `A` or the remainder `A`
  there, splits by the fractions, 250 to each half; a value of `A` gave
  `A_g2` 0 and counted it as stated. A
  `Calibrator`, and every uncertainty method that builds the problem, raises
  this `ValueError` when it is built if a value that the calibration does not
  set has none, even when no rate reads it; it was a failed start of the
  optimizer, or a run at `0`. An `initial_condition_remainder` no longer
  gives `0` to a bin left `None` either: it takes what the initial-condition
  values leave of the amounts the model states for them and for it, so the
  engine refuses it when the model states none of them. With
  `{"A": None, "B": 1000}`, only `k` calibrated and the remainder `A`, every
  run of 0.10.2 started from `{A: 0, B: 1000}`; the same holds for a category
  split alone, or for values of bins left `None` alone. A `Calibrator` and a
  `SensitivityAnalysis` raise it when they are built, and
  `Model.apply_calibration_parameters` when it writes back an initial
  condition:
  `Initial-condition remainder 'A' would give a value no one gave: it takes
  what the initial-condition values leave of the amounts the model states for
  them and for it, and the amounts of the bins ["A"] have no value. Give one
  of them an amount, or add an initial-condition value of a bin that has one`.
  A remainder that overlaps a value says `overlaps the initial-condition value
  'A_g1'`, not `the calibrated initial condition`. Migration: give every
  parameter and bin amount a value, or calibrate it; for a remainder of a bin
  left `None`, calibrate the amount of a bin that has one (`B` above), give
  the bin of the remainder an amount, or calibrate that bin with no remainder.
  See [The remainder](../guide/calibration-initial-conditions.md#the-remainder).
- A qualified category id matches whole ids: `a:b:c` names the category
  `b:c` of `a` or the category `c` of `a:b`, whichever the model declares, so
  a stratification or a category whose id holds `:` resolves. The engine split
  the id at the first `:` and `Aggregate` at the last.
- A split of no category in `stratification_fractions` (`{"g": {}}`) no
  longer fails on its sum: `build` gives the message of the engine, such as
  `Stratification 'g' has no category; give it at least one`.
- An ambiguous category of the initial conditions (`update_stratification_fractions`,
  `subgroup_total`, `get_category_fraction`) gets the message of the engine,
  the one a calibrated initial condition gets: `Category 'c1' is ambiguous:
  it is declared by stratifications ["group", "level"]. Qualify it as
  'group:c1' or 'level:c1'.` A qualified category that no compartment has
  gets `Invalid bin, compartment or category 'group:g9' for initial
  condition calibration`, with the compartments. A calibrated value of a type
  the kind of the model does not take gets the message of the engine, `A test
  model takes no values of type initial_condition; 'k' is one`.
- The engine checks that the fractions name every stratification and each of
  its categories, from `check_model`; the messages list the ids as the engine
  writes them, `Missing ids: ["g"], Extra ids: []`, and the message of the
  categories reads `The fractions of stratification 'g' must name exactly its
  categories. Missing categories: ["g2"], Extra categories: ["g3"].`
- **Breaking:** `Calibrator.delta_band(result, positions, confidence_level)`
  is `LocalResult.delta_band(calibrator, positions, confidence_level)`, a
  method of the result of `Laplace` and of `Sandwich`. `DeltaBand`
  is documented with `commol.local`. Migration:
  `calibrator.delta_band(laplace, [10, 20], 0.9)` is
  `laplace.delta_band(calibrator, [10, 20], 0.9)`. See
  [Local Approximations](../guide/uncertainty/local.md).
- **Breaking:** `ProfileResult.identifiability()` is removed. Migration:
  `profiles.identifiability()` is
  `calibrator.identifiability(ProfileIdentifiability(result=profiles))`.

- **Breaking:** each public name outside the main flow lives in the module of
  its page of the guide, and the root `commol` holds only the main flow:
  build (`ModelBuilder`, `Model`, `StratificationCondition`, `StratifiedRate`,
  `SeriesValue`, `AxisUnits`, `AxisPattern`), the structures (`Aggregate`,
  `Complete`, `Groups`), simulate (`Simulation`, `InfeasibleStateError`),
  calibrate (`Calibrator`, `CalibrationProblem`, `CalibrationParameter`,
  `CalibrationConstraint`, `ObservedDataPoint`, `NelderMeadConfig`,
  `ParticleSwarmConfig`, `Quantile`), `build_info` and the results of these
  steps. The modules are `commol.engines`, `commol.description`,
  `commol.plotting`, `commol.parallelism`,
  `commol.distributions`, `commol.quantities`, `commol.observations`,
  `commol.uncertainty`, `commol.scores`, `commol.resampling`,
  `commol.profiles`, `commol.local`, `commol.smc`, `commol.conformal`,
  `commol.identifiability` and `commol.sensitivity`; the
  [API Reference](../api/index.md) lists the names of each. The packages
  `commol.api`, `commol.context` and `commol.utils` and the module
  `commol.constants` are removed: the code is in the package of its module,
  and the code of the root in private packages. Migration: `from commol
  import BayesianBootstrap, Predictive` is `from commol.resampling import
  BayesianBootstrap` and `from commol.uncertainty import Predictive`;
  `commol.threads(2)` is `commol.parallelism.threads(2)`.
- **Breaking:** each module logs as `commol.<module>`, such as
  `commol.resampling`, and the main flow as `commol`; the loggers of the old
  paths, such as `commol.api.calibrator`, are gone. Migration: a handler or a
  level on `commol` still reaches every message; read one module with
  `logging.getLogger("commol.resampling")`.
- **Breaking:** a pickle of an object of commol 0.10 does not load: the path
  of each class changed. Migration: save a model with `Model.to_json` and a
  result with its `to_json`, which do not depend on the path.
- **Breaking:** `ParticleSwarmConfig` is one class with plain fields, and
  its chained methods `.inertia`, `.acceleration`, `.velocity`, `.mutation`,
  `.improvement_stop` and `.radius_stop` and their `*_config` properties are
  removed, with the `PSO*` classes of `commol.context.calibration` and the
  `PSO*` enumerations of `commol.context.constants`. Each strategy is a name
  (`inertia`, `acceleration`, `mutation`, `initialization`), and its numbers
  are fields: `inertia_factor`, `inertia_min`, `inertia_max`, `cognitive`,
  `social`, `cognitive_initial`, `cognitive_final`, `social_initial`,
  `social_final`, `mutation_scale`, `mutation_probability`,
  `mutation_application`, `velocity_clamp_factor`,
  `velocity_mutation_threshold`, `improvement_window`, `improvement_tol_abs`,
  `improvement_tol_rel` and `radius_tol`. A number set without its strategy
  raises `ValueError`. Migration: `ParticleSwarmConfig().inertia("chaotic",
  w_min=0.4, w_max=0.9).improvement_stop(window=30, tol_abs=1e-12,
  tol_rel=1e-9)` is `ParticleSwarmConfig(inertia="chaotic", inertia_min=0.4,
  inertia_max=0.9, improvement_window=30, improvement_tol_abs=1e-12,
  improvement_tol_rel=1e-9)`; `c1_*` is `cognitive_*`, `c2_*` is `social_*`,
  `.velocity(clamp_factor=…, mutation_threshold=…)` is
  `velocity_clamp_factor=…, velocity_mutation_threshold=…` and
  `.radius_stop(tol)` is `radius_tol=tol`. See
  [Particle swarm](../guide/calibration-optimizers.md#particle-swarm).
- **Breaking:** the members that converted an object to the engine are
  removed: `Calibrator.rust_problem` and `rust_optimizer`, `rust_predictive`,
  `rust_observation_draws` and `rust_log_score` of `Calibrator` and
  `SensitivityAnalysis`, `SensitivityAnalysis.rust_analysis`,
  `rust_parameters` and `rust_prior` of the distributions, `Priors.rust_priors`,
  `InputSpace.rust_distributions`, `rust_json` of the quantities and
  `ParameterSample.rust_sample`; the predictive members of a source are
  private. Migration: build a predictive with `Predictive` and score it
  with `commol.scores`, as before; the engine reads each object from the
  JSON of its `model_dump()`.
- **Breaking:** the tag of `Complete` and `Groups` in the JSON of a model is
  `kind`, in place of `type`. Migration: in a saved model, rename the key
  `"type"` of each `neighbors` entry to `"kind"`.
- **Breaking:** `Model.describe()` gives a graph of the strata, between the
  graph of the bins and the graph of the compartments, when the model moves
  amounts between categories, so `ModelDescription.graphs()` gives three
  graphs for such a model. A move between categories, also one by a stratified
  rate whose condition has `to`, is an edge between categories, not an edge
  from a bin to itself. The graphs of the bins and of the strata hold one edge
  per pair of nodes, labelled with the formula of its one rate or with the
  parameters that its rates read, and one node `none` for the inflows and one
  for the outflows; the label no longer starts with the id of the transition.
  The Markdown rendering draws both graphs. See [The state
  graphs](../guide/describing-models.md#the-state-graphs).
- Each data object reaches the engine as the JSON of its `model_dump()`: the
  model, the calibration problem and each inference method, whole. A setting
  that the engine rejects raises `ValueError` with the path of its field
  before the message of the engine
  (`optimization_config.inertia_factor: inertia_factor is a number greater
  than 0, got -1`). `NelderMeadConfig`, `ParticleSwarmConfig`, the four
  bootstraps and the observation noises have a field `kind` with a default,
  the tag of their union. The engine fits the problem for each method that
  needs a fit, and calibrates `η` and the threshold of a profile. The results
  are the same for the same settings and seed.
- An unknown name of an engine, a model kind, the levels of
  `commol.set_threads`, or the `score` or `by` of a conformal method gives
  the message of the reader of the engine, which lists the valid names, such
  as ``unknown variant `Stochastic`, expected one of `DifferenceEquations`,
  … `` or ``score: unknown variant `other`, expected one of `absolute`,
  `normalized`, `spread` ``. A conformal method without `score` or `by`
  gives ``missing field `score` ``.
- The JSON of every result (`to_json`) is standard JSON: a number
  that is not finite is the text `"Infinity"`, `"-Infinity"` or `"NaN"`, as
  at the port of the engine. Before, `ParameterSample`, `SMCResult`,
  `JackknifeResult`, `ConformalResult`, `PredictionIntervals` and
  `SeriesIntervals` wrote the bare `Infinity` and `NaN`, which a standard JSON reader rejects, and the other results wrote
  `null`, which did not load back. A result reads its JSON back equal, a NaN
  included, and a result that 0.10 saved with bare `Infinity` or `NaN` still
  loads.
- A method that fits the problem before it runs (the bootstraps, the
  jackknife, the local approximations, the conformal methods, the profiles,
  and the Gibbs posterior with a calibration of `η`) no longer logs `Starting calibration …` at info
  level, since the engine runs that fit. A start of the fit that fails is
  still logged as a warning, and `Calibrator.run` still logs its start.
- A formula has at most 100 000 nodes (numbers, variables, operators and
  calls), next to its limit of 100 levels of nesting: a longer one raises
  `ValueError` when its object is built, before it compiles. A message of
  the parser or of the compiler quotes the formula cut after its first 80
  characters. See
  [Limits of the parser](../guide/mathematical-expressions.md#limits-of-the-parser).
- A rate gives the same description with or without spaces: the description
  and its LaTeX are written from the tree that the parser of the engine
  reads, so `k1*A*B/total` and `k1 * A * B / total` give one description. A
  formula shows one space around each operator, only the parentheses that
  its grouping needs, `^` for a power and each number as its value (`1e-5`
  shows as `1e-05`, `2.0` as `2`). In LaTeX, a power raises its exponent
  (`A^{2}`), `%` is `\bmod` and a comparison has its symbol (`\leq`). See
  [The equations](../guide/describing-models.md#the-equations).
- The unit check reads the tree of the engine: it reads `!` in a condition
  and a variable named like a word of Python, such as `lambda`, and a formula
  outside the language gives the message of the parser.
- **Breaking:** `AxisUnits.rate_from_mean_span` takes a required keyword
  `keep`, with no default: `"survival"` gives the rate of today, which keeps
  the exponential survival at every step (`1 - exp(-1/n)` on a per-step
  engine), and `"mean"` gives `1/n`, whose mean residence is `n` steps on a
  per-step engine. A continuous engine gives `1/n` with both. With
  `keep="mean"`, a per-step engine rejects a span shorter than one step with
  `ValueError`. Migration: add `keep="survival"` to keep each rate as it is.
  Another value of `keep` raises `ValueError` with the message of the
  engine, ``unknown variant `median`, expected `survival` or `mean` ``.
  See [Units of the axis](../guide/core-concepts.md#units-of-the-axis).
- **Breaking:** the public modules export only the names a user writes, in
  a call or in an annotation. Every class that a public member returns, and
  the class of each field of one, has one public path, so a typed function
  names it, as in `def fit(...) -> CalibrationResult`: a result of the main
  flow is in the root (`SimulationResults`, `SimulationReplicates`,
  `ReplicateRuns`, `CalibrationResult`, `StartSummary`, `CalibrationHistory`,
  `CalibrationEvaluation`, `Process` and its parts, `BuildInfo` and the types
  of the reports, such as `EntrySpread`, the spread of an entry over a
  sample), and the others are in the module of their page, such as
  `commol.resampling.BootstrapResult` and
  `commol.description.ModelDescription` with the blocks of a description. A
  result is the return of its member, not a class to build. The root also
  exports `UnitConsistencyError`, which `Model.check_unit_consistency`
  raises, and holds 53 names, down from 147. The names that no module
  exports are the bases `ModelStructure`, `InferenceMethod`,
  `UncertaintyMethod`, `IdentifiabilityMethod` and `SensitivityMethod`, the
  union `ObservationModel`, and the functions `sample`, `windowed_totals` and
  `ci_percentiles`; `ModelStructure.of_kind` is private. Migration: `from
  commol import BootstrapResult` is `from commol.resampling import
  BootstrapResult`, and `from commol import ModelDescription` is `from
  commol.description import ModelDescription`; remove the import of a base,
  the union or a function. See [API Reference](../api/index.md).
- **Breaking:** a condition is a `StratificationCondition` and a stratified
  rate is a `StratifiedRate`, which the package root exports;
  `ModelBuilder.add_stratification`, `ModelBuilder.add_transition` and
  `AxisPattern` take them, not dicts, and `ConditionDict` and
  `StratifiedRateDict` are removed. A `StratifiedRate` checks its rate with
  the parser of the engine when it is built, with `$compartment` set to the
  name of a compartment, and keeps a number as its string. Migration:
  `{"stratification": "group", "category": "g1"}` is
  `StratificationCondition(stratification="group", category="g1")`, and
  `{"conditions": [...], "rate": "k1"}` is
  `StratifiedRate(conditions=[...], rate="k1")`. See
  [Stratified rates](../guide/transitions.md#stratified-rates).
- **Breaking:** a choice among names is a string of a `Literal`, not an enum
  or an alias: `CalibrationParameter.parameter_type` is one of
  `"parameter"`, `"initial_condition"`, `"factor"` and `"noise"`,
  `CalibrationProblem.loss_function` one of `"sse"`, `"rmse"` and `"mae"`, and
  the `mode` of `AxisPattern.combine` one of `"sum"`, `"max"` and `"min"`.
  `commol.context.constants` (`CalibrationParameterType`, `LossFunction`,
  `OptimizationAlgorithm`), `CombineMode` and `AxisPattern.SUM`, `MAX` and
  `MIN` are removed, with the aliases of strings of the signatures, such as
  `DescriptionFormat` and `Pooling`. Another value raises the `ValidationError`
  of pydantic, or `ValueError` for `combine`, which lists the values.
  Migration: write the string, such as `mode="max"` for
  `mode=AxisPattern.MAX`.
- **Breaking:** `SimulationResults.sample(ids, at)` and
  `SimulationResults.windowed_totals(ids, window, at=None)` read the bins,
  the accumulators and the outputs of a run; `Simulation.sample` and
  `Simulation.windowed_totals` are removed. Results without a model read
  output names. Migration: `simulation.windowed_totals(results, ["cum"], 7)`
  is `results.windowed_totals(["cum"], 7)`. See
  [Windowed totals](../guide/simulations.md#windowed-totals).
- **Breaking:** the pydantic validators of the public classes are private:
  each name starts with `_`, such as `CalibrationProblem._validate_loss_or_models`.
- **Breaking:** `StructuralRank` gives no structural verdict when the
  tolerance of the ODE solver, not the structure, may set the rank. With
  `DifferentialEquations`, a point whose rank is below the number of
  parameters is evaluated again at `rtol / 100` and `atol / 100` (no lower
  than 1e-14); a parameter whose verdict changes there, or that is not
  identifiable when a point cannot run there, has the verdict `None`, with a
  reason that names `ODESolver.rtol` and `ODESolver.atol`. Before, the rank
  lost to the tolerance read as `non_identifiable` or `in_combination`. A
  parameter that no observation reads stays `non_identifiable` when every
  point runs at the tighter tolerances. `StructuralVerdict.verdict` and the
  values of `StructuralSection.verdicts` can be `None`, and `merge` keeps the
  verdicts of the other reports; `PointRank` holds the `accuracy` of its runs
  and the `tighter` rank; `StructuralSection` holds the `accuracy`, the
  `tighter` accuracy, the generic rank there (`tighter_generic_rank`) and the
  points that could not run there (`unchecked`). In Rust,
  `SimulationEngine::accuracy` returns an `Accuracy` in place of
  `output_accuracy` and `output_absolute_accuracy`. Migration: read a `None`
  verdict as no verdict, and tighten `ODESolver.rtol` and `ODESolver.atol`
  until the rank stops changing. See
  [When the solver tolerance sets the rank](../guide/uncertainty/identifiability.md#when-the-solver-tolerance-sets-the-rank).
- **Breaking:** `StructuralRank` and `Collinearity` leave out the noise
  parameters of the observation models (`parameter_type="noise"`), which no
  prediction reads. Before, the zero sensitivities of a noise parameter
  lowered the generic rank, made it `non_identifiable`, and made every other
  parameter `poorly_determined`, collinear with it; a `merge` then read
  `conflicting`. Now the rank counts only the other parameters, a noise
  parameter has the structural verdict `None` with a reason, collinearity
  gives it no practical verdict, and no parameter is collinear with it.
  `StructuralSection.projections` and `verdicts`, and
  `CollinearitySection.sensitivity` and `pair_gamma`, have no entry for a
  noise parameter; both sections name it in the new field `left_out`, with
  the reason, and `IdentifiabilityReport.report()` gives `left_out` after
  `skipped`. `Collinearity(max_subset_size=...)` is at most the number of
  parameters that are not noise parameters, `Collinearity` needs at least 2
  of them, and a problem whose calibrated parameters are all noise
  parameters is a `ValueError` for both methods.
  Migration: read the verdict of a noise parameter from
  `StartsIdentifiability`, `SampleIdentifiability` or the profiles; read
  `left_out` for the parameters a section leaves out; lower a
  `max_subset_size` above the number of the other parameters. See
  [Noise parameters](../guide/uncertainty/identifiability.md#noise-parameters).

### Removed

- **Breaking:** `Model.get_uncalibrated_parameters`,
  `Aggregate.uncalibrated_values` (and `ModelStructure.uncalibrated_values`),
  `Aggregate.get_uncalibrated_bins` and `Aggregate.get_categories_with_fractions`
  are removed: no part of commol reads them, and the engine names every
  value a run lacks. Migration: read `parameter.value is None` and
  `structure.bin_amounts`, or run the model and read the message.
- **Breaking:** the quantities of interest lose the methods that copied
  rules of the engine: `ValueAt.default_label()` and that of the other
  quantities, `Level.text`, `Increments.text`, `Increments.check_ends()` and
  `output_name`. `labels()` and `axes()` give what the engine names.
- **Breaking:** `commol.utils.security` is removed, with `SecurityConfig`,
  `SecurityError`, `validate_expression_security` and the `config=` argument
  of `AxisPattern.combine` and `AxisPattern.from_formula`. The parser of the
  engine is the only check of a formula: a rate, a formula parameter, a
  calibration constraint or an axis pattern that it rejects raises
  `ValueError` with its message, and no setting changes its limits. Remove
  the `config=` argument, and catch `ValueError` instead of `SecurityError`.
  A formula of the language that the old text guards rejected is now valid:
  a name with letters outside ASCII (`α * β`), a name such as `__import__`,
  `os` or `my_key`, a number such as `1e400`, `nan` as the name of a
  variable, and a formula of more than 1000 nodes, 10 000 characters or 10
  levels of nesting, within the limits of the parser. The
  build still rejects a variable that the model does not define. See
  [Limits of the parser](../guide/mathematical-expressions.md#limits-of-the-parser).
- **Breaking:** `block_length="auto"` is removed from every method that reads
  blocks (`BayesianBootstrap`, `ResidualBootstrap`, `WildBootstrap`,
  `BlockJackknife`, `Sandwich`, `InformationMatchingEta`,
  `BootstrapCoverageEta`, `JackknifePlus`, `EnbPI`): `block_length` is a whole
  number of at least 1, and `"auto"` raises `pydantic.ValidationError`, a
  `ValueError`, that names it, as any text that is not a whole number does.
  The field `block_length_estimates` is removed from `ResamplingDiagnostics`
  and `SandwichResult`; `block_length` stays. The removal changes no
  result of a given number. `"auto"` took the largest of the lengths its rule
  gave the series, whatever the use. Migration: read
  `residual_dependence` of the fit, choose the length, and compare the result
  at several lengths, as
  [Choose the length](../guide/uncertainty/resampling.md#choose-the-length)
  shows; to repeat a result, give the `block_length` it reports. A method saved
  with `"auto"` or a result saved with `block_length_estimates` no longer
  loads: set the number, and delete the field. In Rust, `BlockScheme::new`
  takes the place of `BlockScheme::resolve` and `BlockScheme::at_fit`;
  `sandwich_approximation` and `information_matching_eta` take a `usize`;
  `BayesianBootstrap::new` takes the problem and the fit, and refuses a fit
  with no run, as `ReplicateRunner::new` (the runner of `block_jackknife`,
  `jackknife_plus` and `enbpi`) and `bootstrap_coverage_eta` do;
  `automatic_length`, `automatic_block_length`,
  `AutomaticLength`, `BlockDrawing`, `Estimates`, `BlockScheme::estimates`,
  `blocks_at`, `Curvature::predictions` and the field `estimates` of
  `SandwichRun` are removed.

### Fixed

- A prediction, a scaled derivative or the estimated error of a scaled
  derivative that is not finite at a point, such as a difference of finite
  runs that overflows, raises a `RuntimeError` from `StructuralRank` and
  `Collinearity` that names the point, the observation and, for a derivative
  or an error, the parameter; so does a norm of the errors, the threshold of
  the rank, above the largest number. Before, `StructuralRank` gave a rank of
  0 and the verdict `non_identifiable` with one parameter, and a
  `PanicException` of the SVD (`Singular value was NaN`) with two;
  `Collinearity` gave every pair an infinite index, so each of its parameters
  was `poorly_determined`. At the tighter accuracy of an ODE solver, such a
  point is left in `unchecked`, as a run that fails there; `unchecked` now
  reads "a point could not be evaluated". Finite sensitivities whose squares
  are above the largest number, from about `10¹⁵⁴`, keep their rank and
  indices: the norms of the errors and of the columns no longer overflow,
  which gave a rank of 0 and infinite indices, and the scale of an observed
  series of values above about `10¹⁵⁴` is no longer infinite, which made
  every scaled entry of its rows 0. The scaled derivatives read `J · (θ̃/s)`,
  so a finite result is no longer refused, or 0, when `J · θ̃` alone leaves
  the range. Norms and scales of ordinary size keep their bits. See
  [Limits](../guide/uncertainty/identifiability.md#limits). In Rust,
  `SensitivitySource` has the required method `observed_data`, the
  observations it differentiates, which names the observation of an entry,
  and `commol_statistics::linear_algebra::norm` is new.
- `LocalResult.delta_band` reads a standard deviation below the largest
  number as finite: it reads `√(g Σ gᵀ)` in powers of two of the units of
  each parameter. Before, the variance overflowed, from a standard deviation
  of about `10¹⁵⁴` or a derivative whose square is above the largest number,
  and the band was `[-inf, inf]`. An end beyond the largest number is
  infinite. An output, or its derivative on either scale, that is not finite
  at a position raises a `RuntimeError` that names the output, the position
  and the parameter, and a covariance that is not finite, as one read back
  from JSON, a `ValueError`; before, the band was `[-inf, inf]`, NaN or of
  width 0 with no message. See
  [Laplace approximation and the delta method](../guide/uncertainty/local.md#laplace-approximation-and-the-delta-method).
- `SampleIdentifiability` gives each correlation in [-1, 1], the same, to
  rounding, in any units of the parameters: it divides a covariance by the
  product of the two standard deviations, and clamps the rounding past ±1.
  Before, it divided by `√(Var_j · Var_k)`, a product that overflowed or
  underflowed when the variances did not. A perfect ridge with values of
  1e80 had a correlation of 0 and both parameters read `determined`; with
  values of 1e-85, or in draws of log weight about −380, the correlation was
  ±inf. In one example, a parameter at 0.1 in 50 draws and at 0.25 in one
  more, its diagonal left 1 when that draw had a log weight below about −347
  (0.965 at −364), was `inf` from about −365 to −737, and its correlation
  with another parameter was `NaN` from about −734; it now reads 1 and a
  correlation in [-1, 1]. A parameter whose weighted variance overflows,
  with draws that spread by more than about 1e154, raises a `ValueError`.
  See [A sample](../guide/uncertainty/identifiability.md#a-sample).
- A note of the curvature reads the scale of an entry as `√H_jj · √H_kk`.
  Before, `√(H_jj · H_kk)` overflowed for a diagonal above about 1.3e154 in
  the units of its step, which the Hessian of one model reaches with
  observations of about 1e75 times their sd: an error of that diagonal above
  1 % gave no note. Below about 2e-162 the product underflowed to 0, and any
  error gave a note of more than 100%. See
  [The curvature and the unbounded scale](../guide/uncertainty/local.md#the-curvature-and-the-unbounded-scale).
- `ParameterSample.covariance()` is symmetric, and 0 for a parameter of one
  value whatever the weights; `ParameterSample.correlation()` is symmetric,
  in [-1, 1], with 1 on the diagonal of a parameter that spreads and NaN for
  one that does not or whose variance overflows. Before, rounding gave
  correlations such as `-1.0000000000000004` on one side of the diagonal and
  `-1.0000000000000002` on the other, diagonals of `0.9999999999999998` or
  `1.0000000000000002`, and a parameter of one value whose weighted mean
  rounds (0.1 in 10 equal draws) had a variance of about 2e-33, a diagonal
  of 1 and correlations of about 1e-15 in place of NaN. The weighted
  covariance centres each series by its value at the draw of largest weight
  before its mean, as `SampleIdentifiability` does, and the two correlations
  are one function. Two methods that read it change with it. A conformal
  method with `score="spread"` whose predictions at a point are all equal,
  such as a fixed initial state at 0, raises the `ValueError` of a spread
  that is not positive; before, in many samples such a point got a spread of
  rounding, of order 1e-16 to 1e-14 of the value. An SMC method whose
  particles hold one value of a parameter raises the `RuntimeError` of
  particles with no spread; before, they often moved by steps of rounding
  and stayed in place. The partial rank correlations of `PRCC` change in
  their last digits. See
  [The parameter sample](../guide/uncertainty/index.md#the-parameter-sample).
- `series_dependence` and `residual_dependence` read a series of one value
  as constant whatever the value: each series is centred by one of its
  values before its mean. Before, a mean that rounds (0.1 in 10 values) left
  deviations of about 1e-17, which the standardization took to the size of
  the others: the series had autocorrelations of 1.0 and a `tau` of 19 in
  place of the `tau_reason` "its values are constant". The correlation of
  two series is None where one of them holds one value over the positions
  they share; before, it was about 1e-17. See
  [The statistics of a series](../guide/uncertainty/dependence.md#the-statistics-of-a-series).
- The curvature of an observation with a normal or Student t model whose `sd`
  or `scale` is above about `1.3e154` or below `1e-154`, or with a log-normal
  model whose mean, or mean times `sigma`, is, is the one at a scale of 1:
  each model reads its scores and its information in a unit of each argument,
  the power of two at its scale. Multiplying the value, the `scale` and the
  `sd` of an observation by one number leaves what it adds to `Laplace`,
  `Sandwich`, `LaplaceMixture` and `InformationMatchingEta` unchanged with
  `curvature="gauss_newton"`, from `1e-300` to `1e300`, and within the
  rounding of the differences with `curvature="hessian"`. At an `sd` and a
  `scale` of `1e170`, `1/sd²` was 0 with no message, and the observation
  added nothing to the Gauss–Newton curvature: with 400 from it and 20400
  from the other observations, the information of their parameter was 20400.
  At `1e-170` a normal model raised a `RuntimeError` of a mean on the edge of
  its observation model, which it does not have; a Student t model raised a
  `ValueError` of a score that is not finite at both ends. The steps of
  `curvature="hessian"` read the same information. The evaluation floor of a
  profile reads the error of a run on the same scale: at an `sd` of `1e-170`
  it was infinite, and a profile read `structurally_non_identifiable` where
  it reads `practically_non_identifiable` at a scale of 1. In Rust,
  `Noise::scaled_scores`, `scaled_information`, `scaled_sum_scores` and
  `scaled_sum_information` take the place of `Noise::scores`, `information`,
  `sum_scores` and `sum_information`, in the units of `Noise::units` and
  `Noise::sum_units`, and `TermDerivatives` carries them in its field
  `units`. See [The curvature and the unbounded
  scale](../guide/uncertainty/local.md#the-curvature-and-the-unbounded-scale)
  (#543).
- With `normalize_observations=True`, a series whose values are above about
  `1.3e154` or below the machine epsilon, `2.2e-16`, is divided by its own
  root mean square, and its curvature in `Sandwich` and the profiles is the
  one at a scale of 1: the root mean square reads its squares in the unit of
  the largest value, and the mean of each observation of a loss is read in
  the unit of the scale of its series. Its normalization was 0 above
  `1.3e154`, where the squares overflow, and 1 below the machine epsilon, so
  at `1e170` the fit of `loss_function="sse"` stayed at its initial guess and
  its `Sandwich` raised a `ValueError` of a curvature that is not positive
  definite, and at `1e-170` the fit stayed there too. `loss_function="rmse"`
  reads its squares in the unit of its largest residual too, so it has a
  derivative wherever a weighted residual is not 0: at residuals of `1e-170`
  it raised a `ValueError` of no derivative at a perfect fit, and at `1e170`
  its fit stayed at its initial guess. Without a normalization, residuals of
  `1e-170` still end a fit of Nelder–Mead at its first point, where
  `Sandwich` reads its curvature: the spread of its simplex values is below
  any `sd_tolerance`. `StructuralRank`, `Collinearity`, the conformal
  `score="normalized"` and `SeriesDistance` read the same scale of a series:
  it was 1 below the machine epsilon and infinite above `1.3e154`, so a
  parameter that only such a series reads was not identifiable, its
  conformal band was far too wide, and ABC ignored the series. In Rust,
  `LossConfig::aggregate` is the one function of a loss: `LossConfig::term`
  and `LossConfig::finish` are removed, and `Squares` gives the squares in
  their unit (#543).
- With a number for its `overdispersion`, a negative binomial observation of
  one part no longer sums the information of `φ` over its counts in the
  curvature of `Laplace`, `Sandwich`, `LaplaceMixture`,
  `InformationMatchingEta` and the floors of a profile: a time that grows
  with the mean, 10 s for 20 counts of mean `10⁷`, and now 0.001 s. A sum of
  parts, whose total has a `φ` that moves with its means, and a fitted `φ`
  still pay it, see #525 (#543).
- The finite differences give a derivative of 0, with the rounding of its
  runs as its error, to an output that equals its value at the point in both
  runs of one side of a central difference: the output is flat there. A
  count of 0 whose mean is held at 0 on one side of the fit, and rises within
  `2h` on the other, made every local approximation and
  `InformationMatchingEta` fail with a curvature that is not finite, from the
  half slope of the other side. With an onset at `a`, `x = max(0, t − a)³`,
  a Poisson count of 0 at `t = 1` and `a = 1 + h/2`, the derivative at 1 was
  `-8.3e-11`. The structural rank and the collinearity read the same
  derivatives. The `RuntimeError` of a curvature that is not finite now names
  the observation, the parameter and the derivative of the mean on the edge,
  and says that the model gives means beyond the edge next to the fit or that
  the mean is not differentiable there. See [The curvature and the unbounded
  scale](../guide/uncertainty/local.md#the-curvature-and-the-unbounded-scale)
  (#616).
- `Laplace`, `Sandwich` and `LaplaceMixture` note each bound less than 3 sd
  from the fit, on the scale of the parameters, with the sd of the
  distribution that is drawn: the sandwich reads its own covariance, and its
  Student t as the normal of the same mass past the bound. The note names
  the parameter, the bound and the distance in sd, and is logged as a
  warning; the note of the mixture says that its importance weights correct
  the skew as far as `k_hat` says. The draws of `Laplace` and `Sandwich`,
  mapped back from the unbounded scale, are skewed there: with a fit of sd
  0.2 at 10 and a bound at `10 · (1 + 1e-3)`, the 90 % interval of the draws
  of `Laplace` ran from `3e-11` to `10.01`, with no note. A fit is refused only on its bound, as before.
  `InformationMatchingEta` reads its curvature on the scale of the
  parameters, so it gives `η` for a fit on its bound too, where it raised a
  `ValueError`; the scores of a fit that a bound cuts do not sum to 0, so `η`
  comes out too small there. See [The curvature and the unbounded
  scale](../guide/uncertainty/local.md#the-curvature-and-the-unbounded-scale).

- `Sandwich` reads its factor and its degrees of freedom from the curvature
  of each block, so a block with no curvature, such as a window of
  observations that carry no information, counts for nothing, and a parameter
  read in few blocks gets wide enough intervals. Before, a block of
  observations with no information counted as one that reads the
  parameters: two blocks with curvature and two without, for two parameters,
  gave a correlation of `−0.9999994`, and a parameter read in 2 of 8 blocks
  had intervals of 90 % that covered about 61 %, as every parameter read a t
  of `blocks − 1`. A sandwich with no more blocks
  with curvature than parameters (a block that holds more than `10⁻¹⁰` of the
  curvature), with blocks that each hold all the curvature of a parameter, or
  with block scores of rank below the parameters, which gave draws of
  correlation 1, is refused with a message that suggests another block
  length. The rank holds for a fit an optimizer returns: each block's scores
  are read after one step to the zero of their sum, so the covariance does
  not follow the error of the fit. `LocalResult.delta_band` of a sandwich
  gives each output at each position the degrees of freedom of its own
  direction. See
  [Sandwich](../guide/uncertainty/local.md#sandwich).

- `curvature="hessian"` gives the covariance of a parameter whose curvature is
  so large that its steps moved the objective above the largest number: for a
  parameter in `[0, 100]` read by an observation of scale `1e156`, a variance
  of `4.0e-318`, as Gauss–Newton gives, where it raised a `RuntimeError` of an
  infeasible point whose objective is not a finite number. Its step is the
  shorter of `δ^{1/4} · dθ/du` (`δ^{1/4} · max(|θ|, 1)` without bounds) and the
  one that keeps the objective a number by the Gauss–Newton curvature. For a
  step of `δ^{1/4}` on the unbounded scale, the step is shorter only where the
  curvature there is within a factor of about 15 of the one at which the
  objective overflowed, from about `4e314` with an accuracy `δ` of machine
  precision and lower for a coarser engine (`6e309` at `δ = 1e-6`); the larger
  step of a parameter without bounds and `|θ|` above 1 is shorter from a
  smaller curvature. A Hessian there can change. When the shorter step is
  within the rounding of the parameter or of the predictions of the model at
  the fit, the `RuntimeError` names the parameter and says that its curvature
  is too large for the Hessian, and which rounding hides the step. See [The
  curvature and the unbounded
  scale](../guide/uncertainty/local.md#the-curvature-and-the-unbounded-scale).
- The robust portmanteau `Q̃` of `series_dependence`, and of
  `residual_dependence` with `AtParameters` and `NoNoise()`, holds its level
  at every `max_lag`. Its p-value is `(1 + #{Q_b ≥ Q}) / (replicates + 1)`
  over `replicates` permutations of the values of each series over its
  positions, the exact law of `Q̃` for independent values of one law. A
  replicate within a relative `10⁻¹⁰` of `Q` counts as reaching it. This tie
  also changes the p-values of the information factor, of `Refitted` and of
  `DistributionNoise()`. The sets of signs all +1 or all −1 give the observed
  statistic up to rounding, and they now count as reaching it. At 5 %,
  independent normal and `t₃` values of 6 to 100 positions, with or without
  gaps, reject in 4.2 to 6.0 %, and skewed values in 4.4 to 5.4 %. Before,
  `Q̃` was read against `χ²`, which rejected 0.2 % of series of 5 values, 2 %
  of 8, 7.5 % of 35 at `max_lag=17`, 11 % of skewed values at 100 positions
  and 11 % of values 0 or 1. The p-value now depends on `replicates` and
  `seed`, and fewer than 19 replicates never reject at 5 %. A spread that
  grows 30 times along a series still rejects up to 10.4 % below 20 values,
  and more with gaps or skewed values. The guide gives the cases in [The law
  of `Q̃`](../guide/uncertainty/dependence.md#the-law-of-q). In Rust, the
  stream `Stream::DependencePermutations` draws the permutations, and each
  series draws from a generator of its own label
  (`commol_random::label_seed`). So the p-value of a series does not change
  when other series join the call or change order.
- `robust_portmanteau` divides the values of a series by the largest of them
  before it reads their products. `Q̃` does not change with the scale, and
  values above about `10⁷⁷` or below about `10⁻⁸¹` read the `Q̃` of any
  other scale. Before, their products passed the largest number, which made
  `Q̃` and its p-value NaN, or fell to 0, which left `Q̃` with no lag. A
  statistic that is NaN has no p-value.
- A profile with a side that ends at `max_steps` gives a verdict only when
  no longer side can change it: the other side ends at a bound or at an
  unreachable prediction, and the points already show that the profile is
  not flat, as when a side rises above the tolerance. That verdict is
  `practically_non_identifiable`. `["crossed", "max_steps"]`,
  `["max_steps", "max_steps"]` and a profile flat so far give no verdict
  (`None`). Before, any side at `max_steps` gave
  `practically_non_identifiable`, which the identifiability report read as
  `poorly_determined`, so the limit of the computation set the verdict: the
  quick path of the guide gave it with `max_steps` from 1 to 5, and
  `identifiable` with 100. Resets of the other parameters that would prove
  `non_identifiable` give no verdict with a side at `max_steps`
  (`ProfileStructure.undetermined` is `"max_steps"`). With a stochastic
  engine, a flat profile with a side at `max_steps` and a side at a bound
  still reads `practically_non_identifiable`, but its
  `ProfileStructure.undetermined` is now `"stochastic"`, not `"not_flat"`,
  and a note says that a stochastic engine gives no structural verdict.
  `Profile.undetermined` says
  why a profile has no verdict: `"below_tolerance"` or `"max_steps"`. A note
  names each side that ends at `max_steps`, with a verdict or without one.
  `PracticalVerdict.verdict` may be `None`: `ProfileIdentifiability` gives
  it, with the reason, to a profile with no verdict, which had no entry
  before, and `merge` adds its reasons and leaves the verdicts of the other
  reports. In Rust, `ProfileTracer::verdict` and `ProfileTracer::verdict_with`
  return the verdict or its reason, a `NoVerdict`, `Profile::reading` gives
  the same for the shape, `Undetermined::MaxSteps` is new, and
  `Structure::non_identifiable` is gone.
  See
  [Verdicts](../guide/uncertainty/profiles.md#verdicts-and-the-identifiability-report).
- A `DifferentialEquations` or `StochasticEvents` model that reads `step`
  changes its rates at every integer step, also when an impulse, a value that
  a rate compares `t` with or a point of a series is within a relative `1e-9`
  of that step, on either side of it. Before, such a position just below an
  integer, such as `t >= 0.3 / 0.1` (2.9999999999999996) for step 3, took the
  place of the integer, and the rate of the step before acted on the whole
  step, with no message: a rate of step 3 never acted. Now the points that the
  engine calls one position are one stop, and an integer holds the points next
  to it. A position next to an integer goes to that integer before any other
  stop. A run that ends next to a stop ends at the stop, and the next run
  goes on from there, also after `set_seed` or `set_parameter`, so a run split
  at any position stops where the whole run does. `current_position` is still
  the position that the run asked for. The rates before a stop see `t` below
  its earliest point, and an impulse acts once, also when it is the same
  position as two points that are not. In `StochasticEvents`, a row at a
  position next to an impulse now shows the state after the impulse, as in
  `DifferentialEquations`. A model that reads `step` refuses a position at
  `5e8` or past it, where that tolerance is half a step, with a `ValueError`
  wherever the engine receives the position: a run, an observation of a
  calibration or a predictive. In Rust, `CompiledModel::breakpoints` gives the
  stops of a run (`Breakpoints`, `Stop`), the impulse methods take the
  impulses that act, and `CompiledModel::impulse_positions` is removed, since
  the stops hold the impulses. See [Time inside a
  step](../guide/simulations.md#time-inside-a-step).
- Every method that refits around a fit refuses a fit that is not feasible,
  with a `ValueError` that says why: `BayesianBootstrap`, `ResidualBootstrap`,
  `WildBootstrap`, `BlockJackknife`, `RollingConformal`, `JackknifePlus`,
  `EnbPI`, and `residual_dependence` with `Refitted` and `NoNoise()`. A fit is
  not feasible when it violates a constraint, which the message names by its
  `id`, when a predicted mean lies outside the means its observation model
  allows, or when its loss or likelihood is not a finite number. Before, when
  no point of the bounds met the constraints, the fit ended on the penalty
  with `converged=True`, and every refit started and ended there: the
  bootstraps gave an interval of width 0 and the jackknife a standard error of
  0, with no message. Before its refits, `RollingConformal` refuses a fit with
  no run. When the run leaves the values its model allows, the error is a
  `ValueError`. Before, a refit raised `InfeasibleStateError` ("Parameter set
  0 is not feasible: ..."), so code that catches `InfeasibleStateError` no
  longer catches it. `Refitted` with `DistributionNoise` already refused such
  a draw, and now says why as the other methods do, in place of "The fit has
  no likelihood". `ResidualNoise`, `SplitConformal` and `AdaptiveConformal`
  read the residuals of the fit and do not refit, so they still take it. The
  message of an infeasible point says in words what is not feasible, as does
  the error of a sensitivity at such a point. Before, it gave the Rust value,
  such as `Infeasible point: Constraint { amount: 0.5 }`, and a sensitivity
  gave words of its own. In Rust, `ReplicateRunner::new` refuses such a fit,
  `Violation::Constraint` has the `ids` of the violated constraints, and
  `check_rolling_settings` checks the settings of `rolling_conformal` before
  its runner exists. See
  [How replicates run](../guide/uncertainty/resampling.md#how-replicates-run).

- `InformationMatchingEta` gives the same `η`, degrees of freedom and note in
  any unit of a parameter, and `Laplace`, `Sandwich` and `LaplaceMixture` the
  covariance of that unit, with either curvature: the curvature is kept in
  units of its parameters, and `curvature="hessian"` takes its differences in
  the unit of its step, a power of two, at the same points. Before, the range
  of a number stopped them. With `weak_parameter_calibrator` of the tests,
  whose data read `k2` through a factor `scale`, `InformationMatchingEta`
  raised a `RuntimeError` of a singular curvature from a scale of `2e-159`;
  `η` is now the same down to at least `1e-310`. There the covariance of
  `Laplace` held `inf` from `2e-159` to `1e-166`, and `Laplace` raised a
  `ValueError` of a curvature that is not positive definite from `1e-167`.
  With its `own_bin`, where `k2` feeds a bin of its own, the variance of `k2`
  from `Sandwich` was `1.2e-7` off its closed form at `1e-81` and 0.24 % off at
  `1e-82`, `Sandwich` raised a `ValueError` of a covariance that is not
  positive definite from `1e-83`, and `InformationMatchingEta` the
  `RuntimeError` from `2e-157`; the variance is now within `1e-9` of its
  closed form, and `η` the same, down to `1e-308`. `Sandwich` reads a squared
  error whose squared scores overflow, where it gave an infinite variance (an
  `"sse"` loss on data at a scale of `1e78` and above). `Laplace` and
  `LaplaceMixture` give covariances that they refused: for a parameter in
  `[0, 100]` read by an observation of scale `1e152`, a variance of
  `4.0e-310`, where both raised a `ValueError`; in `[0, 1]` at `1e155`,
  `4.0e-312`, where they raised a `RuntimeError` that a derivative may be too
  large for its square. A variance below the smallest number raises a
  `RuntimeError` that names the parameter whose curvature is too large for its
  covariance to be a number, where `Sandwich` raised a `ValueError` of a
  covariance that is not positive definite. A variance above the largest number
  raises that `ValueError` from `Laplace`, where its covariance held `inf`, and
  `LaplaceMixture` notes the end that has it. `InformationMatchingEta` raises a
  `RuntimeError` when the scores are too small against the curvature for `η`
  to be a number, as for the sum of squares of a line through data of size
  `1e-156`, where it gave `inf`, which `GibbsPosterior` refused with a
  `ValueError`, or said that the scores were all 0. The notes of a curvature
  give the share of the error only, as "The curvature of ('c', 'c') has an
  estimated error of 42.5% of the scale of its row and column", or "more than
  100%".
  Before, they gave the entry and its error on the unbounded scale and a share
  of up to about 150 digits, or "inf%". In Rust, `Curvature::matrix`,
  `gradients` and `block_matrix` are `scaled_matrix`, `scaled_gradients` and
  `scaled_block_matrix`, in the units of `Curvature::scales`;
  `local::block_scores` is `scaled_block_scores`; `local::block_meat` is
  removed; `Curvature::names` is new; and `Transform::derivatives` is finite
  and not 0 for any width of the bounds that is a number. See
  [The curvature and the unbounded scale](../guide/uncertainty/local.md#the-curvature-and-the-unbounded-scale).

- `Laplace`, `Sandwich` and `InformationMatchingEta` refuse a curvature that
  the data do not determine by one rule, that of the collinearity index, and
  with one `ValueError`, and `LaplaceMixture` gives no component for such an
  end: the curvature scaled to a diagonal of 1 has a smallest eigenvalue of at
  most `p·ε` times the largest, for `p` parameters. A diagonal entry that is
  only the rounding of its sum is 0, so a parameter that the parts of a window
  read and their total does not is refused too. Before, the sign of a rounding
  decided. With two parameters that the model reads only through their product
  (`A → B` at `k1 · k2 · A`, 20 and 200 positions, 20 draws of the noise),
  `Laplace` gave standard deviations of about `1e5` to `1e6` for 7 or 8 of 20,
  and `Sandwich` for 2 to 4, or a `ValueError` of their covariance;
  `LaplaceMixture` raised a `RuntimeError` that every importance weight is 0
  for 7 or 8; and `InformationMatchingEta` a `ValueError` that blamed the
  blocks or a `RuntimeError` of a sampler whose moves accept nothing. The rule
  sees such a product only with derivatives exact enough: the error of finite
  differences, as with an ODE or a long series, can still hide it.
  `InformationMatchingEta` raised a `RuntimeError` for a parameter that the
  data do not read. `Sandwich` gives the covariance of two parameters that the
  data tell apart by little, where it raised a `ValueError` of a covariance
  that is not positive definite. `LaplaceMixture` marks its sample unreliable
  for any end that gives no component and fits at least as well as its worst
  component, not only one on a bound, and its note says so. In Rust,
  `Curvature::inverse`, `local::InverseCurvature`,
  `commol_statistics::linear_algebra::singular` and `symmetric_inverse` and
  `commol_statistics::numeric::CompensatedSum` are new, and
  `information_matching_eta` returns `MethodError::Invalid` for a singular
  curvature. See
  [The curvature and the unbounded scale](../guide/uncertainty/local.md#the-curvature-and-the-unbounded-scale).

- A `"pulse"` series acts on step 0 with a point at `-0.0`, in every engine,
  as `"step_function"` and `"linear"` do. Before, the point was accepted and
  never read, so the pulse at step 0 did nothing, with no message. In Rust,
  a `StochasticEvents` whose seed or parameter is set at a stop at `-0.0`
  acts the pulse of step 0, which it missed. See
  [Series parameters](../guide/building-models.md#series-parameters).

- `SampleIdentifiability` calls no parameter `determined` when the effective
  size of the distinct draws is below `p + 1` for `p` parameters, worth
  fewer equal draws than a covariance of the parameters needs: each
  verdict is `poorly_determined` with the reason "Sample: effective size
  1, below p + 1 = 3 for 2 parameters.", and the warnings of the section
  say it.
  Before, a sample whose weight sat on one draw had a contraction near 1
  and every parameter read `determined`. Between `p + 1` and `30·p` the
  warnings name the effective size, since the count of hidden ridges
  over-counts there. In Rust, `SampleIdentifiability::size`,
  `identifiability::SampleSize` and `FEW_DRAWS_PER_PARAMETER` are new. See
  [Limits of a sample](../guide/uncertainty/identifiability.md#limits-of-a-sample).

- `SampleIdentifiability` calls no parameter `determined` that is constant in
  every draw of a sample of more than one distinct draw: its verdict is
  `poorly_determined` with the reason "Sample: constant in every draw.", and
  the warnings of the section name it. Before, its contraction of 1 read
  `determined`, and its correlations were `NaN`, or `±1` between two constants
  under weights whose mean rounds; they are now `None`. In Rust,
  `SampleVerdict::constant` is new. See
  [Limits of a sample](../guide/uncertainty/identifiability.md#limits-of-a-sample).

- An observation at `at=-0.0` beside an observation or a constraint at
  `0.0` is one position. Before, every method that builds blocks (the
  bootstraps, the block jackknife, `ResidualNoise` and the others) raised
  `PanicException: every position is listed`, and a constraint at `0.0`
  beside an observation at `-0.0` made `Calibrator` raise
  `PanicException: the schedule holds every constraint position`. The
  dense design of `StructuralRank` read an observation at `-0.0` as a
  second position 0, which changed its singular values.

- The PIT and the quantile residuals of a total far above its mean under
  `NegativeBinomialObservations(sum="exact")` put it in its upper tail.
  Before, at about 15 times the mean for a mean of 100 and
  `overdispersion` 0, and closer for a larger mean, `P(Y < y)` read about
  0 and `P(Y > y)` about 1: an extreme upper outlier had a PIT of about 0
  and a quantile residual at the lower end. Just before that point the tails
  lost a part of the mass. `P(Y < y)`, `p(y)` and `P(Y > y)` now sum to 1.

- `NegativeBinomialObservations(sum="exact")` reads an `overdispersion`
  between 0 and about `1e-60` as the limit it is near. Before, the log
  density of a total above 1 was `−∞` there, its scores were NaN, and its
  tails and its information were wrong.

- An observation of value 0 at a predicted mean of exactly 0 of a
  `PoissonObservations`, `NegativeBinomialObservations` or
  `BinomialObservations` (and a binomial count of all its trials at a mean
  of all of them), such as a series that stays 0 until a process starts,
  has the limit of its score there. These observations add nothing to the
  log-likelihood. When other series observe their positions,
  `InformationMatchingEta` and the meat of `Sandwich` give the same result
  with and without these counts. At positions of their own they count in the
  windows of the blocks. The floors of a `ProfileLikelihood` stay
  finite with them. Before, their score was NaN, information matching
  failed with a message that the scores were all 0, and the evaluation
  floor of a profile was NaN.

- A score that is not finite at the fit, such as that of a count above 0 at a
  mean of 0, raises a `ValueError` from the local methods, the sandwich and
  information matching. The error names the observation and says whether
  the fit is outside the support of its observation model. Before, it
  reached them as a NaN.

- A prediction or a derivative that is not finite at the fit, such as a
  difference of finite runs that overflows, raises a `RuntimeError` from
  `Laplace`, `Sandwich` and `InformationMatchingEta`, and a derivative also
  from `LaplaceMixture`, at an end inside the support. The error names the
  observation and, for a derivative, the parameter. Before, the error gave
  another cause. It was a `RuntimeError` of a mean on the edge of its
  observation model, or a `ValueError`: with observation models, of a value
  with no probability at the fit or a score that is not finite; with
  `loss_function="rmse"`, of a curvature that is not positive definite; from
  `InformationMatchingEta`, of scores that are all 0. Or there was no error: a
  term with no curvature (an `sd` whose square overflows, a weight of 0 in
  Rust) gave `Sandwich` an infinite covariance and, in Rust, a source of
  derivatives whose prediction is not finite gave a loss a finite curvature,
  with any weight, and gradients that are not finite. `loss_function="mae"`
  keeps its `ValueError`, that it has no curvature. A `Laplace` or a
  `LaplaceMixture` whose matrix was right is refused too: one with
  `curvature="hessian"` or, in Rust, one with the entry in a term of weight 0.
  The error of a curvature that is not finite with finite derivatives says
  that a mean sits on the edge of the means its observation model allows. In
  Rust,
  `Curvature::gauss_newton` and `Curvature::hessian` return
  `MethodError::Failed`, also where they returned `MethodError::Invalid` at a
  prediction or a derivative that is not finite, and
  `Discrepancy::check_curvature` is new.

- The curvature of a `NegativeBinomialObservations` of `overdispersion` 0,
  which the Laplace approximation, the sandwich and the noise floor of a
  profile read, is the limit of the Poisson, `μ²/2` for `φ`. Before, it ran
  with no end.

- A series with two observations at one position, such as an increment
  over 2 steps and a total over 40 steps that both end at 40, is refused by
  the methods that read one residual per position of a series, with a
  message that names the series and the position: `ResidualNoise`,
  `ResidualBootstrap`, and `RollingConformal`, which counts a horizon in
  observations. Before, the residual noise and the residual bootstrap gave
  both observations the residual of one of them, with no message. A
  calibration, the likelihood, the scores, and the Bayesian and wild
  bootstraps, the block jackknife, the sandwich and the other conformal
  methods read each observation with its own residual, and accept such a
  series. Give one of the two
  observations a label of its own for the methods that refuse it. See
  [One position, two observations](../guide/calibration-observations.md#one-position-two-observations).
- `InformationMatchingEta` gave an `η` far too large, so a posterior far
  too narrow, with few blocks per parameter: with 10 parameters, 35
  positions, noise of sd 1 and `loss_function="sse"`, `block_length=3` gave
  `η = 8.0` and `block_length=1` gave `0.77` where `1/(2σ²) = 0.5`, since
  `tr(J I⁻¹ J) / tr(J)` inverts the estimate of `I`. It now gives
  `η = p / tr(J⁻¹ I)`, which reads `I` only through a trace: 0.51, 0.47 and,
  with 5 blocks of 7, 0.52. It takes two blocks or more, also fewer than the
  parameters, where a `ValueError` asked for more blocks than parameters,
  and raises a `ValueError` when every block score is 0 because the scores
  of each parameter fall inside one block.
  See [What `η` means](../guide/uncertainty/smc.md#what-means).
- `InformationMatchingEta` gave an `η` too large, so a posterior too
  narrow, when the blocks share the curvature unevenly or read few degrees
  of freedom: with noise of sd 1 and `loss_function="sse"`, the median `η`
  over data sets was 2.2 times `1/(2σ²)` for one constant flow at 24
  positions with `block_length=12`, and 3.7 times for a line at 24
  positions with `block_length=8`. It now corrects the trace by the share
  of the curvature in each block, `p / (p − Σ_b tr((J⁻¹ J_b)²))` in place
  of `G/(G − 1)`, and `η` by `median(χ²_ν)/ν` for the degrees of freedom
  `ν` of the blocks: medians of 1.00 and 1.02 times. With many degrees of
  freedom `η` changes less: `block_length=1` of one constant at `n`
  positions gives `median(χ²_{n−1}) / (2 Σ r²)` where it gave
  `(n − 1) / (2 Σ r²)`, 0.98 times as large at `n = 30`, and of a line at
  24 positions a median `η` 0.91 times as large, which was 1.11 times its
  value. See [What `η` means](../guide/uncertainty/smc.md#what-means).
- A calibrated value of a bin, and the initial-condition remainder, split by
  the proportions of amounts below the smallest normal `float`, about
  `2.2e-308`, which hold fewer digits the smaller they are: with
  `B = 1e-310` split `0.3, 0.7`, `B = 1.5` gave
  `B_x = 0.44999999999997775`, so `Model.apply_calibration_parameters` wrote
  both compartments as overrides, and after `update_bin_amounts({"B": 20})`
  `B` still started from 1.5. Where such amounts hold the split of the
  fractions up to their rounding, a value now splits by the fractions, so
  the write-back writes the bin and its split with no override. Amounts
  further from the fractions, such as an override, keep their proportions.
  See [What an id can name](../guide/calibration-initial-conditions.md#what-an-id-can-name).
- After a calibrated category, the initial-condition remainder split
  compartments that start at 0, as those of a bin left `None`, by the
  fractions the model declares, not by the calibrated category: with `A`
  left `None`, `group` split `0.4, 0.6` and `g1 = 0.3` calibrated, the
  remainder `A` split `0.4, 0.6`, so the write-back, which writes
  `g1 = 0.3`, overrode both compartments of `A`. It now splits by the
  fractions with each calibrated category in place of its declared split.
  See [The remainder](../guide/calibration-initial-conditions.md#the-remainder).
- `Model.apply_calibration_parameters` wrote a calibrated amount that is not
  whole, such as `B = 11.85`, onto a model of `StochasticEvents` or
  `StochasticSteps` with a `rounding`, and the model then did not build: the
  amount of a bin had to be whole even with a rounding. The model now builds
  and holds the amount the optimizer found, and a run of it rounds that amount
  as the calibration did: from 12 units. See
  [Whole units](../guide/stochastic.md#whole-units).
- A matrix sum could read a name to which a category id that two
  stratifications share gives two meanings, and count a compartment twice:
  with `group = [g1, g2]` and a `type = [g1, t2]` that splits only `g1`,
  `matrix_sum(M, B / total)` read `B` in `g1` as `B_g1` and the total of
  `g1` as `total_g1`, which also summed `type:g1`, so `B_g1_g1` and
  `A_g1_g1` counted twice. It now reads the sum of the compartments of `g1`.
  See [Matrix sums](../guide/mathematical-expressions.md#matrix-sums).
- A model that `Model.apply_calibration_parameters` wrote back could start
  from other amounts than the calibration scored, in their last bits, and
  then run otherwise. On `StochasticEvents` and `StochasticSteps`, the
  rounding can turn on the last bit: with `"random"` in a bin of several
  compartments, and with `"largest_remainder"` when two remainders tie, such
  as `B = 12` split `0.7, 0.2, 0.1`, a replicate started, for the seed of the
  calibration, from other units, so its loss could differ from
  `result.final_loss`. On `DifferenceEquations` and `DifferentialEquations`,
  a rate that steps on a start value ran otherwise: with
  `if(B_g1 >= 1.05, 0.2, 0.01)` and `B = 1.5` split `0.7, 0.2, 0.1`, the
  calibration scored `B_g2 = 1.30` at 5 and the written model gave 1.11. The
  write-back rebuilt the scored amounts within a relative `1e-9`. It now
  writes each compartment that the bins and the splits do not rebuild bit
  for bit, also one that differs only in its sign, as `-0.0` from `0.0`: as
  a scored amount (`scored_amounts`) when they build it to its last bits,
  and as a `compartment_amounts` override otherwise, such as a value of an
  exact compartment or a compartment the user overrides. So the written
  model, also after `to_json` and `from_json`, starts from the scored state
  and gives the scored outputs, on every engine. A write-back first drops the
  overrides of the compartments its values and its remainder set, also those
  the user declared, and the scored amounts of an earlier one, and it no
  longer leaves last-bit overrides that a later `update_bin_amounts` keeps
  ([#483](https://github.com/MUNQU/commol/issues/483)). See
  [Writing back](../guide/calibration-initial-conditions.md#writing-back).
- The engine read about one number of 17 significant digits in 10, such as a
  value a calibration found, one unit in the last place off from the number
  the model holds. It now reads every number bit for bit. A run of a model
  that holds such a number can change in its last bits, and a seeded run of
  a stochastic engine with `"random"` whose amounts or splits hold such a
  number can follow another path.
- A calibrated initial condition on `StochasticEvents` or `StochasticSteps`
  with no `rounding` built when its bounds were whole, such as `[0, 50]`, and
  then every start failed, because the optimizer writes values that are not
  whole. A `Calibrator` or a `SensitivityAnalysis` that varies an initial
  condition on these engines now refuses it when it is built, whatever its
  bounds, with a message that names the initial condition and the two
  roundings. `Model.apply_calibration_parameters` writes known values as
  before, each checked when it is written. A `SensitivityAnalysis` of
  `InputSpace.from_sample` checks every draw when it is built, not the point
  of the bounds nearest 0: a sample of whole draws with bounds such as
  `[0.5, 50]` now builds, and a draw that is not whole is refused there, with
  the set of the draw, not at the run. See
  [Whole units](../guide/stochastic.md#whole-units).
- `Collinearity` at a point where a parameter with an infinite bound is 0
  scaled its column by an infinite width: an infinite sensitivity and an
  index below 1, with no error. The magnitude of the parameter there is now
  1, as the step of finite differences takes it.
- A `SampleIdentifiability(reference="prior")` without priors, or
  `reference="bounds"` with priors, written as JSON measured the sample
  against the bounds with no error; the engine now refuses it.
- An empty list of settings is refused with a message that names the
  field: the `at` of a constraint (before, the constraint was never
  evaluated), the `origins` of a `RollingConformal` (before, `Every origin
  failed: 0 of 0`), the `positions` of a conformal method, the `stream` of an
  `AdaptiveConformal`, the `parameters` of a `ProfileLikelihood` and the
  `specs` of a `PredictionProfile` (before, an empty result). A parameter
  profiled twice, or two predictions with one label, are refused; before,
  one profile overwrote the other.
- The positions of a quantity of interest in JSON must ascend, each once;
  before, the engine read unsorted positions in their given order, and the
  first position of a peak depended on it.

- A figure of a run, or of its replicates, logs one warning for each factor of
  its observations that `calibration_result` does not have, and counts the
  factor as 1. Before, it logged the warning once for each observation and
  each replicate. The cumulative figure of a `Predictive` raises the
  `ValueError` of its other figures for a factor that the problem does not
  have; before, it drew the observation as if the factor were 1.
- A calibrated amount of a bin whose amount is `None`, or of a remainder whose
  compartments start at `0`, split evenly among its compartments. It now
  splits by the stratification fractions, as the amount of the model does,
  also within a prefix whose own fraction is 0.
- A number that is not finite in a model or in the settings of an engine
  reached the engine as `null`. An infinite tolerance of `ODESolver` raised
  a message about the type of the setting, and an infinite parameter value
  failed when the model ran, with a message about a parameter index. Such a
  number now reaches the engine as its text, as every setting does:
  `ODESolver(atol=float("inf"))` raises `atol is a finite number greater
  than 0, got inf`, and the infinite parameter value is rejected when the
  engine is built, with the name of the parameter.
- The flow of a proportional rate is the whole rate times its source, in the
  description and in the unit check: a rate `k1 + k2` from `B` is
  `(k1 + k2) * B`; before, both read `k1 + k2 * B`, and the unit check of
  such a model failed. In LaTeX, a division followed by a product is a
  fraction times the product: the flow of a proportional rate `a / b` from
  `B` is `\frac{a}{b} \cdot B`, no longer `\frac{a}{b \cdot B}`.
- A particle swarm whose bounds are finite but too far apart, such as
  `(-1e308, 1e308)`, raised a `PanicException` when it drew its first
  particles. It now raises a `RuntimeError`, `Optimization failed: ...
  the bounds are too far apart. ...`, the error of the argmin fork, which
  checks its own bounds. A bound that is not finite still raises the
  message that names the parameter.
- The radius rule of a particle swarm (`radius_tol`) stopped a run at its
  first iteration, as converged, when the size of the box of its bounds
  overflowed, such as for `±1e200` in two parameters. The argmin fork now
  scales the box and the radius before it compares them.
- The error of a failed optimizer run shows the whole chain of the error of
  the argmin fork. Before, a constrained particle swarm (a profile of a
  prediction) showed only `` `AugmentedLagrangian`: the inner solver failed in
  outer iteration 0 ``, without the reason of the swarm.
- On a Linux whose SELinux forbids an executable heap (the default of Fedora
  and RHEL), no formula compiled on the main thread: `add_transition` raised
  a `ValidationError`, `Invalid expression: ... unable to make memory
  readable+executable`. The
  JIT now maps the memory of compiled code instead of taking it from the
  heap.
- `Model.applied_parameters` read what a value set from its id: with a
  parameter `g1` and a category `g1`, a calibrated parameter marked the
  split `g1` calibrated and gave it its spread, and a calibrated split
  marked the parameter. It also left uncalibrated the overrides that the
  write-back pins for a prefix such as `A_g1`, the amounts of the remainder
  and the complement of a calibrated split. The engine now resolves the
  values of the problem: a bin is calibrated when the values and the
  remainder set every compartment of it, an override when they write its
  compartment, and each category of the stratification of a calibrated
  split. A sample gives its spread only to the row a value names. See
  [The applied parameters of a model](../guide/reports.md#the-applied-parameters-of-a-model).

### Documentation

- [Development workflow](../development/workflow.md#7-merging): the merge
  step gives `gh pr merge <number>`, which adds a pull request to the merge
  queue once its required checks pass, with the setting "Allow auto-merge" of
  the repository on.
- [Design principles](../codebase/design-principles.md): the structure,
  the rules of each unit and of the interface, and the proof that every part
  of the code follows. «Before you change code» of `AGENTS.md` links them.
  `tests/suite/test_architecture.py` fails when a crate of `crates/`
  depends on PyO3 or on the bridge.
- A numbered list of the documentation keeps its first number, and a line
  inside a paragraph that starts with a number and a period, such as `512.`,
  stays in its paragraph: the site reads lists with `sane_lists`.

## [0.10.2] - 2026-10-24

This release makes the engine the one source of every rule: the range of
each setting, the values of a model, the windows, the checks of a model and
a calibration, and the language of formulas, which commol now reads with a
parser of its own. A value that was valid stays valid, and an invalid one
still raises `ValueError` when its object is built, but the messages are
the engine's. Read the changes before you upgrade: seeded results change
value, as every draw comes from one seed scheme in which neighbouring seeds
share no replicate; a chain of powers groups from the right, so
`2 ** 3 ** 2` is 512; `BootstrapCoverageEta` gives a slightly different η;
a stratification fraction outside 0 to 1 is rejected; and two results are
equal when their values, a NaN included, and their positions, seed and
model are equal, so a run is no longer equal to a plain `dict`. See
[Building models](../guide/building-models.md) and
[Uncertainty](../guide/uncertainty/index.md).

### Changed

- The engine holds the range rule of every setting: a count, a share, a
  length, a scale, a tolerance, a bound of an optimizer, an observation, an
  observation model, an axis pattern, a distribution, a quantity of interest
  and the setting of an uncertainty, identifiability or sensitivity method.
  A value outside its range still raises `ValueError` when the object is
  built, and the same values are valid; the message is the engine's, and
  names the setting and its range: `replicates is a whole number of at least
  1, got 0`, `sd is a finite number greater than 0, got 0`. A count gives
  one message for every value outside its range, a negative one included,
  also when a binding is called with no Python object in between, and for
  `Simulation.replicates` (`count is a whole number of at least 1, got 0`)
  and `Calibrator.run` (`starts is a whole number of at least 1, got 0`).
  A seed outside its range gives `seed is a whole number from 0 to
  18446744073709551615, got -1` in every function that takes one:
  `Simulation.run`, `Simulation.run_at`, `Simulation.replicates`,
  `CalibrationProblem`, `SensitivityAnalysis` and each binding.
- The engine holds the rule of every value of a model and of every window.
  An initial amount, an impulse and the points of a series fail when their
  object (`Aggregate`, `Transition`, `SeriesValue`) is built or an amount is
  updated, as before, and the same values are valid; the message is the one
  the model compiler gives, which names the bin, the compartment or the
  transition: `Bin 'B': initial amount is a finite number of at least 0, got
  -1`, `Transition 't': impulse period is a finite number greater than 0, got
  0`, `a series has one point per position, got two at 2`. The windows of
  `windowed_totals`, of reports, of figures and of `AxisUnits.window_start`,
  `window_end`, `window_index` and `window_ends` come from the engine, with
  its messages (`window is a finite number greater than 0, got 0`, `index is
  a whole number of at least 0, got -1`), and an observation or a quantity
  whose window starts before 0 gives `the window 4 that ends at 3 starts
  before 0; an end is at least its window`. A `tick_every` of a figure that
  is not a finite number greater than 0 raises `ValueError`.
- A calibration, a sensitivity analysis or any other method that sets a
  model parameter raises `ValueError` when it is built if the parameter is
  a formula or a series parameter. The engine computes such a parameter at
  each step, so a value set on it was lost and the method fitted nothing.
  The message is the engine's, for this case and for a parameter the model
  does not have: `Parameter 'k9' is not in the model; the parameters that
  can be set are k1, k2`. Python keeps no copy of this check.
- The four engines of the aggregate kind name themselves in their messages
  by the name of the engine: a position an engine does not report at gives
  `The DifferenceEquations engine reports only at integer steps; 2.5 is not
  one`, and an impulse or a series point between two steps names `the
  DifferenceEquations engine` or `the StochasticSteps engine`.
- `Predictive.at_observations` and every method that reads a predictive at
  other observations raise `ValueError` for a position the engine rejects,
  with the message of the engine, as a calibration does. The bands, the
  automatic block lengths and their estimates keep their values: one Rust
  function of each computes them for every method.
- The engine decides the practical verdicts of `Collinearity` and
  `SampleIdentifiability` and the two notes of a profile on its refits, and
  results read a position with the rule of an observation: the verdicts,
  reasons, notes and values stay. `windowed_totals` reads each window as a
  calibration reads a windowed observation, and it gives floats. A figure asked for a series that is neither an
  output nor a bin or accumulator raises `KeyError` with the message of
  `Simulation.outputs_for`, and a sum of outputs that the results do not hold
  gives one message, `Missing output series in results`, in a simulation, a
  report and a figure.
- The engine checks a model, a calibration and the engine settings, and
  Python repeats none of its checks, so each mistake gets the message of the
  engine. A parameter named after an engine variable, a bin, a compartment
  or a subgroup total names each conflict and asks to rename the parameter.
  An observation of an output the model does not have names the output, the
  observation and the outputs: `Invalid observed output name 'X' for
  observation 'series1' (available: A, B, C)`. A factor with a bound of 0 or
  below fails with `Factor parameter 'f' must have positive bounds (got
  min=0, max=2)`. `Collinearity` checks `max_subset_size` when it runs, with
  `max_subset_size must be from 2 to the number of parameters (3), got 9`.
  The needs of a stochastic engine (`replicates`, `seed` and
  `replicate_summary` of a calibration; `replicates` and `seed` of a
  sensitivity analysis) keep their messages, which the engine now gives.
- `ODESolver` and `StochasticEventsSettings` take their defaults from the
  engine and check themselves with the engine when they are built:
  `StochasticEventsSettings(epsilon=1.5)` gives `epsilon is strictly between
  0 and 1, got 1.5`. Every other setting strictly between 0 and 1
  (`target_cess`, `stay_probability`, `min_acceptance`, the `quantile` of
  `ABCRejection`, `correlation_threshold`) gives `<name> is strictly between
  0 and 1, got <value>`, `Quantile(1.5)` gives `A quantile level is between 0
  and 1, got 1.5`, and a Sobol analysis of the Rust API with fewer than 2
  draws says `draws`, the name of the setting.
- A negative count that reaches the engine, such as `Simulation.run(-1)`, the
  `replicates` of a `SensitivityAnalysis` or the `max_subset_size` of
  `Collinearity`, raises `ValueError` that names the setting,
  `num_steps is a whole number from 0, got -1`, in place of an
  `OverflowError` with no name. Every count of the bindings reads this way.
- The engine draws a seed that its user does not set, in one place, and the
  result gives the seed it ran with, as before: `results.seed`,
  `SimulationReplicates.seed`, `Calibrator.seed` and
  `SensitivityAnalysis.seed`. A calibrator with no seed logs the seed it drew
  when it is built, not when it first runs.
- Ruff checks that every signature of the package has annotations and that
  none is `typing.Any`; the raw input of a validator is a `JsonValue`. A
  keyword that
  `Quantile`, `Groups`, `Level` or `Increments` does not take raises
  `TypeError` that names it, such as `Quantile(0.5, unknown=1)`, in place of
  the `ValidationError` `Extra inputs are not permitted`. A `ParameterSample`
  whose `names`, `bounds` or `values` are not valid gets the pydantic message
  of that field before the engine checks the log weights.
- A calibration and every fit of a replicate of a bootstrap, the jackknife,
  a profile threshold or a conformal method run their starts with one rule:
  the engine chooses the best start, the first of lowest loss, and the seed
  gives the Latin hypercube and the seed of each start from two streams of
  its own. So a calibration with a seed, its structural rank and its fits of
  replicates give other values than in 0.10.1; a run stays reproducible
  from its seed on one version. When every start fails, the message lists
  the reason of each start, also in the message of a replicate that fails.
- A particle swarm draws its numbers with the generator of commol from the
  seed of its start, which a calibration always gives: a verbose calibration
  with a swarm is the calibration without `verbose`, and
  `Calibrator.run_with_history` is start 0 of `Calibrator.run`.
- The summaries of `PropagationResult`, of the scenarios and of
  `member_statistics`, the effective size of a propagation and the densities
  of observation models and priors keep their values: one Rust function
  computes each, and Python calls the summary as
  `commol_rs.inference.weighted_summary`. The error of a `Laplace` fit on its
  bound points to `ProfileLikelihood` and cites no issue.
- `BootstrapCoverageEta` takes `η` with the one quantile of commol, the one
  of `weighted_quantiles`, on the logs of the thresholds, so `η` changes
  once. It needs at least `1/(2(1 − c))` replicates times parameters, where
  it needed `1/(1 − c) − 1`.

### Fixed

- A fraction of a stratification outside 0 to 1 raises `ValueError` when its
  `Aggregate` is built, with the message of the engine: `Stratification 'g',
  category 'g1': fraction is a number from 0 to 1, got 1.5`. Before, only the
  sum was checked, so fractions such as `{"g1": 1.5, "g2": -0.5}` built a
  model whose compartment started at a negative amount. The sum of the
  fractions of a stratification, 1 within 1e-6, is checked at the same time
  (`Stratification 'g': the fractions of its categories sum to 1 within 1e-6,
  got 0.9`), where it was checked by `build`, and
  `update_stratification_fractions` and the model compiler give the same
  messages.
- Two results of commol with the same values are equal, also when they hold
  a NaN: a NaN equals a NaN, whatever the objects that hold it. Before, `==`
  compared the identity of the items of a list first, so two runs with one
  seed gave results that were not equal when one held a NaN, such as a PRCC
  coefficient of an input that the other inputs explain entirely. A frozen
  result has a hash that agrees with `==`, also when it holds a list, a dict
  or a NaN. `ParameterSample` compares as every other result. A result no
  longer compares its private attributes
  ([Uncertainty](../guide/uncertainty/index.md#comparing-results)).
- `==` of `SimulationResults` and `SimulationReplicates` now also compares
  their positions, seed and model, and a NaN equals a NaN. Before, it read
  only the values, so two runs at other positions or with other seeds and
  the same values were equal, and two runs with one seed that held a NaN
  were not. A plain `dict` or `list` with the same values is no longer equal
  to a result: compare `dict(results)` to read the values only
  ([Running Simulations](../guide/simulations.md#results)).
- A profile reads a parameter with one finite bound, such as `[0, +∞)`, on
  its bound within `1e-8` of `max(1, |bound|)`, the rule of `Laplace`.
  Before, every value of such a parameter was on its bound, so a profile
  never saw the ridge leave the box through it, and the structure of a flat
  profile gave `undetermined="on_bound"` with that parameter in place of a
  reading.

- A window whose start rounds to just below 0, such as a window of
  `1000 + 1e-7` that ends at 1000, starts at 0 in an observation, a
  calibration and a quantity, as `windowed_totals` reads it. Before, a
  calibration rejected it while the same window that ends at 2000 was
  accepted. One rule of the engine gives the start of a window.
- Two neighbouring seeds share no replicate: before, replicate `i + 1` of
  `simulation.replicates(n, seed=42)` was replicate `i` of `seed=43`, and so
  were the starts and the swarms of a calibration with neighbouring seeds.
  Two methods that take one seed no longer draw from one sequence either:
  every random method draws from a stream of its own of the seed, and with
  one seed, replicate `i + 1` of a bootstrap no longer has the generator of
  particle `i` of an SMC sampler, nor the draws of `Laplace` the design of a
  sensitivity analysis. Every method draws with the samplers of the one
  generator of commol. So with one seed, the draws of the random methods and
  the replicates of a stochastic engine differ from 0.10.1; a run stays
  reproducible from its seed on one version.
- One check of the engine defines the language of formulas, the one
  [Mathematical expressions](../guide/mathematical-expressions.md)
  documents, for rates, formula parameters, calibration constraints and the
  unit check. A formula outside it fails when it is added, with a message
  that names the formula and its first part outside the language. Before,
  `k1 * (step > 30)` was accepted as a formula parameter, and `step > 1` as
  a rate became a parameter named `step > 1` that failed only when the model
  ran. A formula that calls a function the guide does not list, such as
  `erf`, `fma` or `trunc`, fails as a rate always did; a formula parameter
  accepted it before.
- A rate or a formula parameter that reads a variable the model does not
  define fails when the model is built. Before, only a transition rate was
  checked, and a formula parameter failed when the model ran. A category id
  is not a variable: before, a rate that read one passed the build and
  failed when the model ran.
- An error of a rate when the model runs names its transition, not the
  indices of its compartments.
- `SecurityConfig.max_complexity_score` limits the number of nodes of the
  tree of a formula (numbers, variables, operators and calls), as the guide
  documents. Before, it limited nothing.
- The unit check reads `^` as a power, as the engine does, and `cbrt` takes
  the cube root of a unit.
- A formula with a long chain of terms, such as a sum of 20 000 terms, no
  longer stops the Python process with a segmentation fault. The engine reads
  formulas with a parser of its own: a sum or a product of any length is one
  level, and a formula that nests deeper than 100 levels of parentheses,
  calls, signs and powers fails with a message that names the limit. Before,
  the parse used one step of the stack for each term, and the process
  crashed near 20 000 terms, or near 2 000 on a thread of the parallel work.
- A chain of powers groups from the right, as in Python: `2 ** 3 ** 2` is
  512. Before, it was 64, `(2 ** 3) ** 2`.

- `ParticleSwarmConfig.inertia("constant")` and
  `.acceleration("constant")` take the weight and the coefficients of
  canonical particle swarm, `1/(2 ln 2)` and `0.5 + ln 2`, which a swarm with
  no inertia or acceleration strategy uses. Before, their defaults were the
  rounded `0.721` and `1.193`, so a swarm that named the constant strategy
  moved a little differently from one that did not.
- Three messages of a calibration with observation models no longer hold a
  run of spaces in the middle of a sentence.

## [0.10.1] - 2026-10-23

This release ships the fixes of the audit at 0.9.0 that change no API. In the
`StochasticEvents` engine, a parameter or a seed changed between two runs acts
from the position where the first run stopped. The documentation reads as one
account of the library and names no application field, and commol no longer
installs `cffi`. CI runs with read rights and pinned tools, and the test suite
checks its own layout. Nothing breaks: code that runs on 0.10.0 runs on
0.10.1. See [Stochastic engines](../guide/stochastic.md) and the
[Quickstart](../getting-started/quickstart.md).

### Removed

- `cffi` is no longer a dependency of commol: no code of commol uses it, so
  `pip install commol` no longer installs it. Code that imports `cffi`
  installs it itself.

### Fixed

- In the `StochasticEvents` engine, a parameter or a seed changed between
  two runs acts from the position where the first run stopped. The pending
  wait is drawn again from there, and a pending leap keeps only its events up
  to there, by binomial thinning. Before, the new rate acted back from the
  last event, and copies of one state with new seeds shared their next event.
  In Python this changes only `simulation.engine.set_seed` between two calls
  of `simulation.engine.step()`; `Simulation.run`, replicates and calibration
  reset the engine after the seed, so their results do not change.

- The documentation and the docstrings name no application field, as
  [Conventions](../codebase/conventions.md) asks: the dispersion of
  `NegativeBinomialObservations` is "the dispersion `k` (`size` in R)", and
  bins of different units are "a count and a concentration". A test checks
  the words of the user pages and of the source of `commol`.

### Documentation

- The documentation reads as one account of the library: the home page, the
  quickstart and the examples show one process run by several engines, then
  calibration, uncertainty, the comparison of runs and parallel work, and the
  guide follows that order. Each rule lives in one page and the others link
  to it; a test checks that every page is in the navigation and that no text
  repeats across pages. The API reference names every name of
  `commol.__all__` and the module of each name that the root does not export.
  The maintainer pages name the paths, symbols and tests of the code, and the
  design note of per-compartment initial conditions is part of
  [Initial conditions](../codebase/decisions/initial-conditions.md).

## [0.10.0] - 2026-10-23

This release makes equivalent things the same across commol, after an audit
of the code, the repository and the documentation at 0.9.0. A setting that
means the same thing has one name, every method takes its seed from its
source and fits from its starts, equivalent results hold their failed fits in
one place, equivalent methods raise one error type, a replicate summary takes
the one quantile of commol, and commol adds no log handler. Before you
upgrade, read each **Breaking** entry: most code changes only the names of
settings and the type of an exception. See
[Uncertainty](../guide/uncertainty/index.md) and
[Log messages](../getting-started/quickstart.md#log-messages).

### Added

- `Laplace`, `Sandwich`, `InformationMatchingEta` and `BootstrapCoverageEta`
  take `starts`, at least 1 with the default 1: their fit is the best of
  `starts` starts, `Calibrator.run(starts)`, as in every bootstrap, jackknife,
  conformal method and profile. Code that does not pass it runs as before.
  See [Local Approximations](../guide/uncertainty/local.md#laplace-approximation-and-the-delta-method)
  and [What `η` means](../guide/uncertainty/smc.md#what-means).

### Changed

- **Breaking:** every uncertainty and identifiability method takes its random
  numbers from the seed of its source, `Calibrator.seed` (`problem.seed`) or
  `SensitivityAnalysis.seed`, and has no seed of its own. Remove `seed=` from
  `StructuralRank` and from `scores.pit`, and set `problem.seed` (or the seed
  of the analysis) to choose the random numbers. The PIT randomizes ties from
  a stream of the seed of its draws, so its values at tied draws change for
  the same seed. See [Scores](../guide/uncertainty/index.md#scores).
- `LaplaceMixture.starts` defaults to 1.

- **Breaking:** every uncertainty, identifiability and sensitivity method
  raises one exception for one kind of error: `ValueError` when a setting, an
  input, the data or the model does not fit the method, and `RuntimeError`
  when a computation that could start fails (an engine run, an optimizer,
  every replicate, a sampler that stops before its target). An input error of
  an SMC method, a bootstrap, the jackknife or a profile that raised
  `RuntimeError`, such as a loss of 0 at the fit or a fit outside the
  support for `BootstrapCoverageEta`, now raises `ValueError`. Catch `ValueError` for these errors where your code caught
  `RuntimeError`. See [Design decisions](../codebase/decisions/uncertainty.md#methods-raise-one-error-type).

- **Breaking:** a setting that means the same thing has one name in every
  method. The level of an interval is `confidence_level`, a count is a plain
  plural noun, and the rule that combines the replicates of a ratio is
  `replicate_rule`. An old name raises a `ValidationError` that names it as
  not permitted. Rename each old name in your code:

  | Where | Before | Now |
  |---|---|---|
  | `SplitConformal`, `RollingConformal`, `JackknifePlus`, `EnbPI`, `AdaptiveConformal` | `level=` | `confidence_level=` |
  | `ConformalResult.intervals` (`PredictionIntervals`), and its report block | `.level`, `"level"` | `.confidence_level`, `"confidence_level"` |
  | `Threshold`, `Threshold.chi_square`, `Threshold.beale`, `Threshold.bootstrap_calibrated` | `level` | `confidence_level` |
  | `ProfileSection` (`IdentifiabilityReport.profile`) | `.level` | `.confidence_level` |
  | `ParticleSwarmConfig` | `num_particles=` | `particles=` |
  | `Sobol` | `base_draws=`, `bootstrap=` | `draws=`, `replicates=` |
  | `Ratio` | `replicates=` | `replicate_rule=` |
  | `Simulation.replicates`, `ReplicateRuns` | `n` | `count` |

  See [A setting has one name and one check](../codebase/decisions/results.md#a-setting-has-one-name-and-one-check).

- One check, in Rust, rejects a confidence level that is not strictly between
  0 and 1, with one message in every method:
  `confidence_level is strictly between 0 and 1, got 1.5; use 0.95 for a 95%
  interval`. Every other setting strictly between 0 and 1 (`target_cess`,
  `stay_probability`, `min_acceptance`, the `quantile` of `ABCRejection`,
  `correlation_threshold`) says `<name> is strictly between 0 and 1, got
  <value>`.

- **Breaking:** a calibration with `replicate_summary=Quantile(q)` compares
  the observations with the one quantile of commol, the one of
  `weighted_quantiles`, `SimulationReplicates.quantiles` and every interval
  (NumPy's `method="hazen"` with equal weights), instead of NumPy's default
  `linear` quantile. `Quantile(0.25)` of the replicates 1, 2, 3, 4, 5 is now
  1.75, not 2.0. So for `q` other than 0.5 the loss and the fitted values
  change slightly; `"median"` and `Quantile(0.5)` do not change. Your code
  does not change; run again a calibration with `Quantile(q)` whose result
  you stored. See
  [One confidence-interval convention](../codebase/decisions/results.md#one-confidence-interval-convention).

- **Breaking:** results that hold the same thing hold it in the same place,
  under the same name. Every result of a method that fits several times lists
  each fit that failed in `failed`, `"<Start|Replicate|Block|Origin> <index>
  failed: <reason>"`, logged as a warning, and counts the fits kept although
  their optimizer did not converge in `not_converged`. Change your code:

  | Before | Now |
  |---|---|
  | `CalibrationResult.failed_runs` | `CalibrationResult.failed` |
  | `BootstrapResult.diagnostics.failed`, `.diagnostics.not_converged` | `BootstrapResult.failed`, `.not_converged` |
  | `JackknifeResult.diagnostics.failed`, `.diagnostics.not_converged` | `JackknifeResult.failed`, `.not_converged`; an entry names the block by its index from 0, `"Block 2 failed: …"`, not by its span |
  | `ProfileResult.failed_replicates` | `ProfileResult.failed`, and the new `ProfileResult.not_converged` |
  | The failed refits of `RollingConformal`, `JackknifePlus` and `EnbPI`, only logged as `"Refit i failed: …"` | `ConformalResult.failed` and `ConformalResult.not_converged` |
  | The failed replicates of `BootstrapCoverageEta` in `GibbsResult.diagnostics.notes` | `GibbsResult.failed` |
  | `ProfileResult.report()` | `ProfileResult.identifiability()`; its `report()` gives the data |
  | `sample.effective_size()` | `sample.effective_size`, a property, as on every other object |

  When a method has fewer successful fits than it needs, its `RuntimeError`
  says how many of how many fitted, how many it needs, and the first
  reasons, and names the unit: `"Only 1 of 5 blocks fitted, and the method
  needs 2; …"`. It says `"Every origin failed: …"` (or replicate, block) only
  when none fitted. The jackknife and jackknife+ no longer say that every
  replicate failed when one fit succeeded. See
  [Resampling](../guide/uncertainty/resampling.md#the-result).

### Removed

- **Breaking:** `commol.add_stderr_logger` is removed: commol configures no
  logging, and adds only a `NullHandler` to the logger `commol`. Call
  `logging.basicConfig(level=logging.INFO)` instead, or add a handler of your
  own to `logging.getLogger("commol")`. See
  [Log messages](../getting-started/quickstart.md#log-messages).

### Fixed

- `IdentifiabilityReport.report()` gives the `profile` section, the
  evidence of each profile likelihood; before, the report data had no such
  section.

## [0.9.0] - 2026-10-22

This release gives control over the work of a calibration and over what a
result records. `commol.threads(n, levels)` sets how many threads the parallel
methods use and which levels run in parallel, a particle swarm can stop when
it has converged, a polynomial chaos takes a truncated basis for many inputs,
and `Ratio` gives a sensitivity analysis the ratio of two quantities. A
calibration result records its seed, and `commol.build_info()` names the
version and the commit of the package. Before you upgrade, read the
**Breaking** entry: `CalibrationResult` requires `seed`. See
[Parallelism](../guide/parallelism.md) and
[Sensitivity Analysis](../guide/uncertainty/sensitivity.md).

### Added

- `PolynomialChaos(q_norm=..., max_interaction=...)`: a truncated basis for
  many inputs. `max_interaction` keeps the terms of at most that many inputs,
  and `q_norm`, in `(0, 1]`, the terms whose degrees have
  `Σ α_i^q ≤ degree^q`; the defaults keep the total-degree basis. 20 inputs
  at degree 4 with `max_interaction=2` have 1,221 terms instead of 10,626,
  and the number is known before any run. `ChaosResult` records both. See
  [Bases for many inputs](../guide/uncertainty/sensitivity.md#bases-for-many-inputs).

- `ParticleSwarmConfig.improvement_stop(window=..., tol_abs=..., tol_rel=...)`
  and `ParticleSwarmConfig.radius_stop(tol)`: a particle swarm stops when its
  best loss improved by at most `tol_abs + tol_rel·|best loss|` over the last
  `window` iterations, or when every particle is within `tol` of the best
  position, as a fraction of the size of the search box. Both are off by
  default and have no default values. A run that stops by a rule reports
  `converged=True`, so a profile that holds a prediction with a swarm also
  converges. See
  [Stop rules](../guide/calibration-optimizers.md#stop-rules).

- `commol.set_threads(n)`, the context manager `commol.threads(n, levels)`,
  `commol.get_threads()` and `commol.get_levels()` choose the number of
  threads of every parallel method and the levels that run in parallel. The
  setting holds per Python thread (`contextvars`); without it, commol uses
  one thread per core. A particle swarm scores the particles of each
  iteration in parallel, in the order of the particles, with
  `levels="all"`, the default; `levels="outer"` keeps them in order. A seed
  gives the same result, history included, with any number of threads and
  either level. See [Threads and Parallelism](../guide/parallelism.md).

- A calibration result records the seed it used, `CalibrationResult.seed`
  (`Calibrator.seed`: `problem.seed`, or the seed the calibrator drew), and
  the sample of every uncertainty method and of `Calibrator.point_sample`
  names it in `method.settings["seed"]`. Set as `problem.seed`, it repeats
  the run, also from a result read back from JSON. See
  [Reproducibility](../guide/calibration-optimizers.md#reproducibility).

- `commol.__version__` gives the installed version, and `commol.build_info()`
  gives a `BuildInfo` with the version and the full commit the extension was
  built from (`None` when the source has no git metadata, such as a source
  distribution). A build that is not a release, such as an install from a
  git commit, names its commit as a PEP 440 local version:
  `0.1.0+g<first 7 characters of the commit>`. See
  [Check the installation](../getting-started/installation.md#check-the-installation).

- `Ratio(numerator, denominator, replicates)` is a quantity of interest: one
  `ValueAt`, `Gain` or `Peak` over another, in each run, so PRCC, Morris,
  Sobol and a polynomial chaos read a ratio whose denominator depends on the
  inputs. `replicates` is required: with a stochastic engine, a point of a
  design holds the mean of the ratios (`"within"`), the mean of the ratios
  of the replicates with a positive denominator (`"within_positive"`) or the
  ratio of the means (`"pooled"`). A denominator of 0 makes the ratio of a
  run NaN, and every method follows the NaN rule. See
  [A ratio of two quantities](../guide/uncertainty/sensitivity.md#a-ratio-of-two-quantities).

### Changed

- The tolerance of a profile under a particle swarm with the improvement stop
  rule is the improvement the rule allows at the fit,
  `tol_abs + tol_rel·|objective at the fit|`; without that rule it stays
  `1e-6·max(1, |objective at the fit|)`. See
  [Verdicts](../guide/uncertainty/profiles.md#verdicts-and-the-identifiability-report).

- The parallel methods run in a thread pool of commol, not in the global pool
  of `rayon`: the environment variable `RAYON_NUM_THREADS` no longer limits
  them; use `commol.set_threads`. A particle swarm, which scored its particles
  one after the other, now scores them in parallel by default.

- **Breaking:** `CalibrationResult` requires `seed`; a result saved by an
  earlier version, or built by hand, needs one to load.

### Fixed

- A particle swarm without `problem.seed` takes the seed the calibrator
  draws and logs, so that seed repeats it; before, it drew one of its own
  that no result or log kept.

- A profile that holds a prediction with a particle swarm scores its
  particles in parallel only when the levels of `commol.threads` are
  `"all"`, and stops with the error of the first failing particle, as every
  other swarm does; before, it scored them in parallel at any level and
  reported the error of any failing particle.

## [0.8.0] - 2026-10-22

This release compares runs. `Scenarios` runs every draw of a sample under
several sets of parameter values and compares them in pairs, a quantity of
interest reads a series and reduces it (the peak of the gains over windows,
for example), and `results.quantities` reads the quantities of one run.
Figures are methods of the results they draw: `plot.series`,
`plot.observations` and `plot_compared`, which draws several runs or samples
on the same panels. Before you upgrade, read the **Breaking** entries:
`SimulationPlotter` and seaborn are removed and matplotlib is the optional
extra `commol[plot]`, the quantities take a `series`, and the runs of the
draws of a stochastic sample follow one tree of seeds, so their numbers change.
See [Sensitivity Analysis](../guide/uncertainty/sensitivity.md) and
[Simulations](../guide/simulations.md).

### Added

- `Scenarios(source, sample, scenarios, positions)` runs every draw of a
  sample under each scenario, a set of parameter values that override those
  of the model, and is a mapping from the name of a scenario to its
  `Predictive`. Every scenario runs with the seed of the source, so run `k`
  of each scenario is the same draw with the same seed (common random
  numbers). `compare(name, baseline, quantities, confidence_level)` takes
  the difference of each quantity of interest within each run and reduces
  the differences with the weights of the runs; `summary` reduces one
  scenario. Both give a `ScenarioSummary` per label, with no interval when
  there is one run. `Predictive.quantities(quantities)` gives the quantities
  of every draw, `Calibrator.point_sample(result)` the point estimate of a fit
  as a sample of one draw, and `Calibrator.with_model` and
  `SensitivityAnalysis.with_model` the same source on another model with the
  same seed. See [Scenarios](../guide/uncertainty/index.md#scenarios).

- `plot.observations(observed_data, …)` of `SimulationResults`,
  `SimulationReplicates` and `Predictive` draws one panel per observed series
  (one `label`), with the model read through the observation operator of each
  observation: the sum of its `outputs`, its `window` and its factor. A
  series that sums some outputs, such as `B_g2 + B_g3`, gets its own panel. A
  value with a window is a step over its window, and the band of replicates
  or of a predictive (`at_observations(…, NoNoise())`) a rectangle over it;
  its legend says that it is a band of the model, not a prediction interval.
  See [Plotting](../guide/simulations.md#a-panel-per-observed-series).

- `SimulationResults.quantities(quantities)` reduces one run to its
  quantities of interest, as `dict[str, float]`, and
  `SimulationReplicates.quantities(quantities)` gives one such dict per
  replicate, with the Rust code of `Propagation`. `quantity_schedule` gives
  the positions to run at; a run that lacks one raises `ValueError` that lists
  each missing position with its quantity. The guide shows how to take a ratio
  of two quantities row by row. See
  [The quantities of one run](../guide/uncertainty/sensitivity.md#the-quantities-of-one-run).

- `plot_compared({label: result}, …)` draws several runs, replicates or
  predictives of the same model on the same panels: one line per result,
  labelled with its key and in the same color in every panel, the band of
  each set of replicates and of each predictive, and the observations once.
  `window=` draws the gain of each series over each window. A result without
  the outputs of the first raises `ValueError` that names its key. See
  [Plotting](../guide/simulations.md#compare-results-on-the-same-panels).

- Every figure takes `axes=`, the `Figure` of an earlier figure of commol, and
  draws each series on the panel of that series: each panel has the id of its
  series as the label of its `Axes`. A series with no panel raises
  `ValueError` that names it. See
  [Plotting](../guide/simulations.md#several-results-on-one-figure).

- A quantity of interest reads a series and reduces it. The series is a name
  or a list of names, their `Level`, or `Increments(outputs, window)`: the
  gain of their sum over each window that ends at a position. So
  `Peak(series=Increments("acc", window=7), positions=ends)` is the largest
  gain of `acc` over a window of 7, and `PeakPosition` with the same arguments
  the end of that window, with no class of their own. `commol` exports `Level`
  and `Increments`. See
  [Quantities of interest](../guide/uncertainty/sensitivity.md#quantities-of-interest).

- `PropagationResult.where(mask)` keeps the runs where `mask` is true and
  renormalises their weights to sum to 1, and
  `PropagationResult.effective_size` gives Kish's effective size of the
  weights. A filter conditions the result on the condition of the mask.

- `plot_compared(…, panels="observations")` draws one panel per observed
  series (one `label` of `observed_data`), with each result read through the
  observation operator of each observation, as `plot.observations` reads one
  result: the steps, markers and band of each result in the color of its key,
  and the observations once. The default, `panels="series"`, draws one panel
  per series. See
  [Plotting](../guide/simulations.md#compare-results-on-the-same-panels).

### Changed

- **Breaking:** each figure is a method of the results it draws, and
  `SimulationPlotter` is removed. Each figure returns the matplotlib `Figure`.
  A predictive gives its own figures, so no `Simulation` is built only to draw
  it. See [Plotting](../guide/simulations.md#plotting).

  | Before | Now |
  |---|---|
  | `SimulationPlotter(simulation, results).plot_series(…)`, `.plot_cumulative(…)` | `results.plot.series(…)`, `results.plot.cumulative(…)` |
  | `SimulationPlotter(simulation, replicates, confidence_level=c).plot_series(…)` | `replicates.plot.series(…, confidence_level=c)` |
  | `SimulationPlotter(simulation, run, confidence_level=c).plot_series(calibration_result=predictive, …)`, and `plot_cumulative` | `predictive.plot.series(…, confidence_level=c)`, `predictive.plot.cumulative(…)` |
  | `SimulationPlotter.plot_prcc(result)`, `plot_morris`, `plot_sobol`, `plot_profiles` | `result.plot()` of `PRCCResult`, `MorrisResult`, `SobolResult`, `ChaosResult` and `ProfileResult` |

- **Breaking:** matplotlib draws the figures, and is the optional extra
  `commol[plot]` (`pip install 'commol[plot]'`); seaborn is no longer a
  dependency, and `import commol` loads no plotting library. Without
  matplotlib, a figure raises `ImportError` with the install line. The other
  keyword arguments of a figure go to `Axes.plot`, not to `seaborn.lineplot`.

- **Breaking:** `PlotConfig.style` takes a matplotlib style or a list of
  styles, and `PlotConfig` has no `palette` and no `context`. The style sheets
  of matplotlib give the former values: `style="whitegrid", context="talk",
  palette="colorblind"` is `style=["seaborn-v0_8-whitegrid",
  "seaborn-v0_8-talk", "seaborn-v0_8-colorblind"]`. The presets
  (`presentation`, `publication`, `notebook`) use these sheets.

- **Breaking:** `ValueAt`, `Peak`, `PeakPosition` and `Trajectory` take
  `series` in place of `outputs`: `ValueAt(outputs="B", at=10)` is
  `ValueAt(series="B", at=10)`. `Gain(outputs, start, end)` keeps `outputs`,
  and the outputs of a quantity read back as a list. The quantities live in
  `commol.context.inference.quantities`, and cross to Rust as the JSON of
  their classes.

- Every reduction across runs raises `ValueError` on a quantity that is NaN:
  `PropagationResult.summary()`, `member_statistics`, `weighted_quantiles`, and
  Morris, Sobol and the polynomial chaos before they estimate, as PRCC did.
  The message of a method names the quantity, the points where it is NaN, and
  the point, inputs, replicate and seed of the first such run.
  `PropagationResult.values` keeps the NaN of each run.

- **Breaking:** the runs of the draws of a sample follow one tree of seeds.
  Draw `j` of a stochastic `Predictive`, `Propagation`, `at_observations` or
  score takes a seed of its own, and its replicate `i` takes the seed that
  replicate `i` of `Simulation.replicates(n, seed=…)` takes from it. Before,
  the seed of a replicate depended on the number of replicates. So the
  numbers of these methods with a stochastic engine change from 0.7.0. The
  runs of a draw no longer change with the number of replicates or of
  draws, and `Predictive.draw_seeds` and `PropagationResult.draw_seeds` give
  the seed of each draw: `Simulation.replicates(n, seed=draw_seeds[j])` of
  the model at the values of draw `j` gives its runs. See
  [The predictive](../guide/uncertainty/index.md#the-predictive).

### Fixed

- A NaN in the values a `Peak` or a `PeakPosition` reads makes it NaN. The
  peak skipped the NaN, and the position of the peak was the first position
  when the value there was NaN.

- A weighted quantile of values with a NaN raises `ValueError`, where it
  sorted the NaN by its sign bit and gave a wrong number.

## [0.7.0] - 2026-10-22

This release reads a run through the classes of commol. The axis of a model
gives the window grid (`AxisUnits.window_end` and the other methods) and, from
a calendar origin, the date of each position. `Simulation.sample`,
`total_series` and `windowed_totals` read bins, accumulators and output names,
and each report is a method of the object it describes. Before you upgrade,
read the two **Breaking** entries: the module functions of the window grid
and the report functions are removed, and the table under Changed gives the
method that replaces each one. See [Reports](../guide/reports.md) and
[Simulations](../guide/simulations.md).

### Added

- `commol.sample(series, positions, at)` reads a series at given positions,
  and `Simulation.sample(results, ids, at)` reads bins and accumulators by id
  at given positions, next to `Simulation.windowed_totals`: for example, the
  amount in a bin at the end of each window. An id stands for all its outputs,
  summed; an output name stands for itself.

- An axis of time can start at a calendar date: `ModelBuilder(origin=...)`
  takes a `date` or a `datetime` with no time zone, and `Model.axis_units()`
  gives `position_of`, `moment_of`, `day_ends` and `week_ends` (weeks that
  start on a weekday of the caller). `SimulationPlotter.plot_series` labels the
  ticks of such a model with dates when it has no `position_label`. An origin
  needs a step unit of time of a whole number of days or a whole fraction of a
  day: `month` and `year` raise `ValueError`.

- `Simulation.total_series` and `Simulation.windowed_totals` take output names
  as well as bin and accumulator ids. An output name stands for itself, so
  `simulation.windowed_totals(results, ["moved_g2", "moved_g3"], 2)` sums two
  strata of the accumulator `moved`; a bin or accumulator id still stands for
  all its outputs. An id that is neither raises `KeyError` with the bins,
  accumulators and outputs of the model.

- The window grid on the axis: `AxisUnits.window_start(index, span, unit)`,
  `window_end(index, span, unit)`, `window_index(at, span, unit)` and
  `window_ends(span, unit, end)`, for a window of a span in a unit, such as
  one week. The width must be a whole number of steps.

- `SimulationResults.model` and `SimulationReplicates.model`: the results of
  `Simulation.run`, `run_at` and `replicates` hold a reference to their
  `Model`, and the runs of `Predictive.runs()` the model of its source. A
  report reads the outputs of each bin and accumulator from it; results with
  their model still pickle. See [Reports](../guide/reports.md).

### Changed

- **Breaking:** the module functions `window_start`, `window_end`,
  `window_index` and `window_ends` are removed from `commol`. Use the methods
  of `AxisUnits` (`Model.axis_units()`), with the width as a span and a unit:
  `window_end(2, 168)` on an axis of hours is
  `units.window_end(2, 1, "week")`, and a width of 7 steps is `(7, "day")`,
  or `(7, "step")` when the model declares no step unit.

- **Breaking:** each report is a method of the object whose data it
  describes, and `commol` exports no report function. The private functions of
  `api/reporting.py` build the blocks, with the same keys in the same order.
  See [Reports](../guide/reports.md).

  | Before | Now |
  |---|---|
  | `simulation_report(simulation, results, at, window, num_windows, …)` | `results.report(positions, window, windows, …)` |
  | `simulation_report(…, ensemble_runs=replicates, confidence_level=c)` | `replicates.report(c, positions, window, windows, …)` |
  | `simulation_report(…, ensemble_runs=predictive, confidence_level=c)` | `predictive.report(c, positions, window, windows, …)`, with no run of a point estimate |
  | `applied_parameters_report(model, result, problem, …)` | `model.applied_parameters(result, problem, …)` |
  | `identifiability_report(report)` | `report.report()` |
  | `commol.api.reporting.observed_report`, `series_report`, `accumulators_report` | The blocks `observed`, `series` and `accumulators` of a report |

## [0.6.1] - 2026-10-22

This release fixes bugs of 0.6.0 and changes no API. A series point or an
impulse that the engine cannot run now fails at `ModelBuilder.build` and
`Model.update_parameters`, not at `Simulation`. Errors of a `Predictive` draw
say what was not feasible. A PRCC analysis with a NaN value raises a
`ValueError` and no longer runs forever. The quantities of a sensitivity
analysis read a gain at its start and give different labels to close
positions. A windowed series is plotted at the position of each observation,
and a figure no longer changes the global style of matplotlib.

### Fixed

- The default label of a quantity of interest wrote each position with 6
  significant digits, so two positions close together gave one label and the
  analysis raised `ValueError`: `Trajectory(outputs="A", positions=[1000000,
  1000001])` gave `"A at 1e+06"` twice. The label now writes each position in
  full (`"A at 1000000"`, `"A at 1000001"`).
- `ModelBuilder.build` and `Model.update_parameters` accepted a series point
  or an impulse position that the engine cannot run, such as a point or an
  `impulse_at` of 1.5 under `DifferenceEquations` or `StochasticSteps`, or a
  `"pulse"` point at 1.5 under any engine; the error came only at
  `Simulation(model)`, as `RuntimeError`. Both now raise `ValueError` with the
  message of the engine, and a rejected update leaves the model unchanged.
- The `InfeasibleStateError` of a draw of a `Predictive` said only
  `InfeasibleRun`. It now gives the message of the run after the index of the
  parameter set: the compartment, the step and the flows, as
  `Simulation.run` reports them.
- The `InfeasibleStateError` of a draw of a `Predictive` whose initial
  amounts leave the remainder below zero said only
  `InfeasibleStart { excess: ... }`. It now gives the message a calibration
  gives for the same values after the index of the parameter set: what the
  amounts exceed, the remainder and by how much.
- A `Gain(start, end)` quantity read its start at `end - (end - start)`,
  which can round away from `start`: `Gain(start=0.1, end=0.4)` read it at
  `0.09999999999999998`, so on the `DifferentialEquations` engine the gain
  did not start where `ValueAt(0.1)` reads. A gain now reads its start at
  exactly `start`.
- `SimulationPlotter.plot_series` read the model of a windowed series with
  the first window it found, at the window ends of a grid from 0, so with
  observations at 7.5 and 17.5 no model value sat on an observation and the
  windows of the other observations were ignored. When the observations of a
  series have a window, or differ in outputs or factor, the model line, the
  band of the replicates and the band of a `Predictive` now read each
  observation through its own operator at its own position, as the loss
  reads it. Observations with several factors no longer leave the line
  unscaled or raise `ValueError` with a `Predictive`.
- A figure of `SimulationPlotter` with a `PlotConfig` `style`, `palette` or
  `context` changed the global style of matplotlib, so every figure drawn with
  matplotlib after it had the style of commol. The style now applies to the
  figure of that plot only, and `matplotlib.rcParams` is as it was before the
  call.
- `PRCC` never returned when a quantity was NaN at a draw. It now raises
  `ValueError` that gives the index of the quantity and the draws where it
  is NaN, before it ranks any value.

## [0.6.0] - 2026-10-22

This release adds the first uncertainty methods with a stated model of the
data: observation models and their likelihood, the Bayesian posterior and the
Gibbs posterior by sequential Monte Carlo, approximate Bayesian computation,
priors, local approximations (Laplace, the sandwich and the Laplace mixture),
conformal intervals, the profile likelihood and sensitivity analysis with no
data. Before you upgrade, read the **Breaking** entries: an `Aggregate` states
the initial amount of each bin in the unit of that bin, a
`CalibrationProblem` needs a `loss_function`, a `Predictive` takes a
`Calibrator`, and public class names write every letter of an acronym in
capitals. See [Uncertainty](../guide/uncertainty/index.md).

### Added

- Local approximations through `Calibrator.uncertainty`, on the unbounded
  scale of the parameters, with a fit on a bound refused: `Laplace(draws)`,
  the normal `N(θ̂, H⁻¹)` of the observation models, and
  `Calibrator.delta_band(result, positions, level)`, the band of the outputs
  by the delta method; `Sandwich(block_length, draws)`, the covariance
  `H⁻¹ B H⁻¹` with the scores summed over blocks (CR1) and a Student t with
  `G − 1` degrees of freedom, which needs no noise model and refuses
  `loss_function="mae"` and too few blocks; `LaplaceMixture(starts, draws,
  target)`, a Laplace approximation at each optimum of a multi-start fit as
  the proposal of Pareto-smoothed importance sampling of a
  `LikelihoodTarget(priors)` or `GibbsTarget(priors, eta)`, which reports
  `k_hat` and marks a sample with `k_hat > 0.7` as unreliable. `curvature`
  is `"gauss_newton"` (the expected Fisher information of each observation
  model, by default) or `"hessian"`. See
  [Local Approximations](../guide/uncertainty/local.md).

- `GibbsPosterior`: the Gibbs posterior `prior(θ) · exp(−η · loss(θ))` of the
  problem's loss, sampled by sequential Monte Carlo from the priors to the
  posterior; it returns a `GibbsResult` with the `η` it ran with. `eta` is
  required: a number above 0, `InformationMatchingEta(block_length)` (the
  curvature of the sum of squares or of observation models against the
  variance of the scores of its terms summed over blocks, with a
  deterministic engine) or `BootstrapCoverageEta(replicates, block_length,
  confidence_level)` (any loss), joined in the union `Eta`. See
  [Sequential Monte Carlo](../guide/uncertainty/smc.md#gibbs-posterior).
- `ABCSMC` and `ABCRejection`: approximate Bayesian computation on a required
  distance, `LossDistance()` or `SeriesDistance(metric)`. With a stochastic
  engine each distance reads one fresh replicate of its particle, so the
  problem's `replicates` and `replicate_summary` do not apply, and the result
  says so. See [ABC](../guide/uncertainty/smc.md#abc).
- `SMCResult`: the sample, the level of each step, the log evidence, the
  value each particle keeps and the diagnostics of each step (`SMCDiagnostics`:
  effective size, resampling, acceptance rate and move count).
- Priors: `Uniform()`, `LogUniform()`, `Beta(a, b)`, `Normal(mean, sd)`,
  `LogNormal(mu, sigma)` and `Gamma(shape, rate)`, each truncated to the
  bounds of its parameter, and `Priors` (a mapping of parameter to
  distribution, or `Priors.uniform_on_bounds()`). Every sampling method takes
  `priors` with no default, and a prior whose bounds do not fit raises a
  `ValueError` that names the distributions that fit them. Their draws are
  the same on every platform. See [Priors](../guide/uncertainty/smc.md#priors).
- `SampleIdentifiability(reference="prior", priors=...)`: the contraction of
  each parameter against its prior. See
  [Identifiability](../guide/uncertainty/identifiability.md#a-sample).
- Conformal prediction intervals through `Calibrator.uncertainty`: intervals
  for observations with a coverage guarantee that needs no noise model, no
  prior and no correct model. `SplitConformal` scores held-out observations;
  `RollingConformal` gives intervals ahead of the data, one quantile per
  horizon (the `k`-th observation after an origin); `JackknifePlus` refits once
  per block left out, with the CV+ bound for blocks of more than one
  observation; `EnbPI` draws its own replicates of blocks for series with
  dependent errors; `AdaptiveConformal` walks a stream of new observations
  with a working level that moves with each miss. Each takes a required
  `score` (`"absolute"`, `"normalized"` or `"spread"`), `by` (`"series"` or
  `"all"`) and `level`, and returns a `ConformalResult` (`PredictionIntervals`,
  the scores and the guarantee). See
  [Conformal Prediction Intervals](../guide/uncertainty/conformal.md).
- `SimulationPlotter.plot_series(prediction_intervals=...)` draws the band of
  conformal intervals, and `simulation_report(..., prediction_intervals=...)`
  reports them.
- Observation models: `CalibrationProblem(observation_models={series: model})`
  takes one model per series label, `NormalObservations(sd)`,
  `LogNormalObservations(sigma, center)` (`center="mean"` or `"median"`, no
  default), `StudentTObservations(df, scale)`, `PoissonObservations()`,
  `NegativeBinomialObservations(overdispersion)` (variance `μ + φμ²`) or
  `BinomialObservations(trials)` (or the new `ObservedDataPoint.trials` of each
  observation), and the problem fits by maximum likelihood. A noise argument
  is a number or a calibration parameter of the new type `"noise"`, which never
  reaches the engine. Observed values outside a model's support raise a
  `ValueError` that names the observation. A stochastic engine and
  `normalize_observations` need a loss. See
  [Observation Models](../guide/uncertainty/observation-models.md).
- `BayesianPosterior`: the posterior of the observation models and its log
  evidence, on the sequential Monte Carlo sampler. `GibbsPosterior` on
  observation models is the fractional posterior `prior · L^η`.
- `DistributionNoise()`: prediction intervals that draw from the observation
  models; `commol.scores.log_score`, the log density of held-out observations
  under the predictive, which needs `DistributionNoise()`.
- `ParametricBootstrap(replicates)`: fits to data sets drawn from the
  observation models at the fit. `ResamplingDiagnostics.block_length` is `None`
  for it.
- A model can hold bins of different units, such as a count and a
  concentration: each bin starts at an amount in its own unit, a model whose
  bins all start at `0` builds and runs, and the
  `Calibrator` rejects an initial-condition remainder whose unit is not the
  unit of a calibrated amount. See
  [Bins of different units](../guide/building-models.md#bins-of-different-units).

- Sensitivity analysis with no data: `SensitivityAnalysis(simulation,
  inputs, replicates=None, seed=None).run(method)`, the third entry point of
  the registry, with methods that subclass `SensitivityMethod[R]`. What varies
  is an `InputSpace` of calibration parameters (model parameters or initial
  conditions): independent distributions (`InputSpace.independent`,
  `InputSpace.uniform_on_bounds`) or a weighted sample
  (`InputSpace.from_sample`). Each run is reduced in Rust to quantities of
  interest: `ValueAt`, `Gain` (as an observation with a window), `Peak`,
  `PeakPosition` and `Trajectory`. With a stochastic engine `replicates` and
  `seed` are required; a point of a design holds the mean of its replicates
  on common seeds, and a propagation keeps every replicate. See
  [Sensitivity Analysis](../guide/uncertainty/sensitivity.md).
- `Propagation`: the draws of the inputs and the quantities of each run
  (`PropagationResult`, with `summary(confidence_level)`); its sample gives
  the bands of a `Predictive`, which runs the same replicates.
- `PRCC`: partial rank correlation coefficients and their p-values
  (`PRCCResult`), weighted for a sample, with Kish's effective size in the
  test.
- `Morris`: elementary effects, `mu`, `mu_star` and `sigma` (`MorrisResult`),
  on levels at the centres of strata of equal probability.
- `Sobol`: first-order and total indices on the design of Saltelli, with
  bootstrap intervals (`SobolResult`).
- `PolynomialChaos`: a Legendre expansion of `F(x)`, its leave-one-out error,
  its Sobol indices and `predict` as a surrogate (`ChaosResult`); the number
  of terms is checked before any run.
- `SimulationPlotter.plot_prcc`, `plot_morris` and `plot_sobol`.
- `ProfileLikelihood(parameters, threshold, max_steps)`: the profile of each
  parameter, refitted with the problem's own optimizer at values that step
  away from the fit by the adaptive step of Raue et al. (2009), its pointwise
  interval and its verdict (`identifiable`, `practically_non_identifiable`,
  `structurally_non_identifiable`), in a `ProfileResult`;
  `ProfileResult.report()` gives the verdicts as an `IdentifiabilityReport`
  with a `profile` section. A profile is read by resetting the other
  parameters to their fitted values (`ProfileResult.structure`), against the
  floor of two evaluations (`ProfileResult.evaluation_floor`): it gives the
  structural verdict `in_combination` or `non_identifiable`, and names the
  parameters that compensate it. A crossing made by the bound of another
  parameter counts as an open side (`Profile.box_crossings`), and
  `Profile.refit_error` measures the error of a refit at the fit. See
  [Profile Likelihood](../guide/uncertainty/profiles.md).
- `PredictionProfile(specs, threshold)`: the interval of each prediction
  (`PredictionSpec`), held at each value as an equality constraint by an
  augmented Lagrangian. See
  [Prediction profiles](../guide/uncertainty/profiles.md#prediction-profiles).
- `Threshold.chi_square(level)` (observation models),
  `Threshold.beale(level)` (a sum of squares of independent Gaussian errors)
  and `Threshold.bootstrap_calibrated(bootstrap, level)` (any loss, calibrated
  by the replicates of a bootstrap).
- `SimulationPlotter.plot_profiles`.

### Changed

- Nelder-Mead with an infinite bound fails with the message `Nelder-Mead
  needs finite bounds`, instead of a rate that is not a number. The sine
  transform of the bounds and the root finder of the quantiles come from the
  argmin fork; calibrations, profiles, quantiles and draws give the same
  results.
- **Breaking:** `InformationMatchingEta(block_length)` takes a
  required `block_length`, an `int` or `"auto"`: the variance of the scores
  is summed over blocks of positions, as the meat of `Sandwich`, so it holds
  under dependence; `block_length=1` gives the independent version. It also
  takes a problem with observation models, where a correct model gives
  `η ≈ 1`.
- **Breaking:** `Predictive(source, sample, positions)` takes a `Calibrator`
  or a `SensitivityAnalysis` (any `PredictiveSource`), and its attribute
  `calibrator` is now `source`. `Predictive.at_observations` of an analysis
  takes only `NoNoise()`, and `scores.log_score` refuses its predictive.
- With a stochastic engine, every replicate of every draw of a `Predictive`,
  of `Predictive.at_observations` and of `scores.log_score` has a seed of its
  own, derived from the calibrator's seed; before, every draw ran the same
  replicates of the problem, so a predictive with few replicates showed the
  same few noise paths for every draw. The bands and scores of a stochastic
  predictive change; a seed still repeats them.
- **Breaking:** `ModelStructure.check_calibration_values(model, engine,
  parameters, remainder)` takes the values and the remainder instead of a
  calibration problem; a model kind that implements it changes its
  signature.
- A prior whose family does not fit its bounds is named "The distribution
  ... of" in its message, instead of "The prior ... of".
- The starts of `Calibrator.run(starts=n)` come from the Latin hypercube of
  `commol-random`; a seed gives the same starts as before.
- **Breaking:** an `Aggregate` states the initial amount of each bin in the
  unit of the bin, not fractions of one total. A structure that states
  `total`, `bin_fractions` or `compartment_fractions` is rejected with the
  fields to use.

  | Before | Now |
  |---|---|
  | `Aggregate(total=1000, bin_fractions={"S": 0.99, "I": 0.01})` | `Aggregate(bin_amounts={"S": 990, "I": 10})` |
  | `compartment_fractions={"I_g1": 0.005}` (of the total) | `compartment_amounts={"I_g1": 5}` (in the unit of its bin) |
  | `model.structure.total` | No declared total: `sum(model.structure.bin_amounts.values())` for bins of one unit |
  | `update_bin_fractions({...})`, which kept the sum at 1 | `update_bin_amounts({...})`; the other bins keep their amounts |
  | `update_compartment_fractions(process, {...})` | `update_compartment_amounts(process, {...})` |
  | `stratification_fractions` | Unchanged: the split of the amount of every bin a stratification applies to |

- **Breaking:** a calibrated initial condition of a bin, a bin prefix or a
  compartment is an amount in the unit of its bin, not a fraction of the
  total; its bounds are amounts too. A category value is still a split. The
  remainder takes the sum of the amounts the model states less every other
  compartment, so a bin that no value covers keeps its amount; with a bin left
  `None`, the remainder holds the sum (`{"S": 1000, "I": None}`). Without a
  remainder no initial state is infeasible. A remainder below zero is measured
  as a share of the amounts the values set. The write-back updates the amount
  of a bin only when the values and the remainder set every compartment of it.
- **Breaking:** `applied_parameters_report` gives an aggregate model the
  sections `initial_amounts` (`amount`, `unit`, `calibrated`) and
  `category_splits` (`group`, a list of categories, `fraction`, `calibrated`)
  in place of `initial_conditions`, with no `total` row. A category split is
  reported as the fraction of its group, with no rescaling of its interval.
- **Breaking:** a stochastic engine needs a whole amount in each bin, not a
  whole total, and `largest_remainder` and `random` round within each bin, so
  a unit never moves to another bin.
- **Breaking:** the description of an aggregate model shows the bin amounts and
  their units, and the initial state with the unit of each compartment.
- **Breaking (Rust):** `InitialConditions` has `bin_amounts` and
  `compartment_amounts` in place of `total`, `bin_fractions` and
  `compartment_fractions`; `CompartmentalEngine::total` is the sum of the
  amounts the model states; `check_model_values` returns the plan it resolves,
  and `InitialConditionPlan::coverage` gives the compartments each value sets.
- **Breaking:** `CalibrationProblem.loss_function` has no default: a problem needs
  `loss_function` or `observation_models`, exactly one, and raises a
  `ValueError` with both or neither. Write `loss_function="sse"` where a
  problem relied on the default.
- **Breaking:** public class names write every letter of an acronym in
  capitals, as PEP 8 asks: `OdeSolver` is `ODESolver`. `EnbPI` keeps the
  spelling of its authors. See
  [Conventions](../codebase/conventions.md#python).

### Fixed

- A `DifferentialEquations` run with `method="tsit45"` whose solution blows
  up returned NaN with no error. A step that leaves the state not finite now
  raises `RuntimeError` that names the last position the solver reached,
  with either method.
- The finite-difference step of a parameter with an infinite bound was
  infinite, so its sensitivities, identifiability and curvature failed: the
  width of its bounds now counts as 1 in the step.
- The quantile of a distribution hundreds of orders of magnitude below 1,
  such as `Beta(0.01, 1)` at `1e-3`, was far from it, so a prior or a draw
  of such a shape was wrong: when its Newton and halving steps run out, the
  quantile now bisects the floating-point numbers between the two ends.
- A particle swarm whose first particle had a NaN cost kept no best particle
  and returned its start point: a NaN cost now counts as the worst.
- A transition whose rate holds `$compartment` dropped `per_compartment`,
  `accumulators` and the `absolute` of its stratified rates: each transition it
  expands to now keeps them, so with `per_compartment=True` `$compartment`
  reads the compartment that flows, and its accumulators count the flow.
- A `Calibrator` on a `Simulation` that had run shared a calibrated bin, bin
  prefix or remainder across its compartments in the proportions of the last
  state of the run, so its fit, its uncertainty and its `Predictive` started
  from a wrong split: they now share it in the proportions of the initial
  state.
- `Model.update_parameters` wrote each value with no check, so a list of
  points for a series parameter left a model that `Simulation` could not
  read, with an error that named no parameter. It now takes a list of points
  for a series parameter and keeps its mode, or a `SeriesValue` (now in
  `commol`) with a new mode, and it runs the checks of a new model: a value
  it cannot take raises `ValueError` at the call, with the id of the
  parameter, and leaves the model unchanged.
- A `Predictive` at positions out of order failed inside a draw with a
  `RuntimeError` that named a parameter set: it now raises `ValueError`
  before any draw runs, with the first pair out of order, as it does for a
  position the engine rejects.

## [0.5.0] - 2026-10-19

This release replaces the ensemble calibration with uncertainty methods that
have a stated meaning. `Calibrator.uncertainty` resamples the data (bootstraps
and the jackknife) and returns a `ParameterSample`; a `Predictive` runs its
draws, and `commol.scores` scores its bands. `Calibrator.identifiability` tells
which parameters the model and the data determine, and `Calibrator.run(starts=n)`
fits from several start points. Before you upgrade, read the **Breaking**
entries: the ensemble calibration is removed (use `BayesianBootstrap` in its
place), and every interval uses one quantile, so the intervals of
`member_statistics` and `SimulationReplicates.quantiles` move slightly. See
[Uncertainty](../guide/uncertainty/index.md) and
[Resampling](../guide/uncertainty/resampling.md).

### Added

- `Calibrator.run(starts=n)` runs the optimizer from `n` start points in
  parallel and returns the best: the initial guess, then rows of a Latin
  hypercube over the bounds drawn from the problem's `seed`.
  `CalibrationResult.starts` lists every start (`StartSummary`: start, end,
  loss, converged); distinct ends with equal losses show that the data do not
  identify the parameters. See
  [Several starts](../guide/calibration-optimizers.md#several-starts).
- `CalibrationResult.failed_runs`: why each failed start failed, also logged as
  a warning.
- `ParameterSample`: weighted draws of the parameters of a problem, with their
  invariants checked at construction and weighted statistics computed in Rust
  (`mean`, `covariance`, `correlation`, `quantiles`, `interval`,
  `effective_size`, `draws`, `resample`, `summary`). It saves to JSON and loads
  back equal.
- `Predictive(calibrator, sample, positions)`: the run of every draw, in
  parallel, its band (`band`, `series_band`) and every draw's value of a set
  of observations through the observation operator of the loss, with an
  observation noise that has no default (`at_observations(observed_data,
  noise)`: `NoNoise()` for a band of the model, `ResidualNoise(...)` for a
  prediction interval). `SimulationPlotter` and `simulation_report` take a
  predictive.
- `commol.scores`: empirical coverage, interval score, weighted interval score,
  the CRPS of a weighted sample and PIT values of a predictive, per
  observation and per series. Each takes the observation noise, so a band of
  the model is never scored as a prediction interval by accident.
- `Calibrator.uncertainty(method)`: one entry point for every uncertainty
  method. A method's configuration subclasses `UncertaintyMethod[R]` and
  registers its runner; the result type follows the configuration's type.
- `Calibrator.identifiability(method)`: which parameters the model and the
  data determine, and which combinations they determine in their place.
  `StructuralRank` (the rank of the sensitivities at random points, on the
  design of the observations or a dense one), `Collinearity` (Brun's indices
  at a fit or over a sample), `SampleIdentifiability` (contraction,
  correlations and modes of a sample) and `StartsIdentifiability` (starts of
  equal loss that end apart). Each returns an `IdentifiabilityReport` with a
  structural and a practical verdict per parameter; `merge` joins reports and
  `identifiability_report` gives one as plain data. See
  [Identifiability](../guide/uncertainty/identifiability.md).
- `InferenceMethod[R]`, the common base of `UncertaintyMethod[R]` and
  `IdentifiabilityMethod[R]`; each entry point refuses the other kind with a
  `TypeError`.
- `weighted_quantiles`, and a `weights` argument for `member_statistics`.
- `CalibrationHistory` and `CalibrationEvaluation`, returned by
  `Calibrator.run_with_history()`.
- The crate `commol-inference`: the parameter sample, the one quantile, the
  predictive and the scores. See [Uncertainty](../guide/uncertainty/index.md).
- Resampling methods with no noise model, through `Calibrator.uncertainty`:
  `BayesianBootstrap`, `ResidualBootstrap` and `WildBootstrap` return a
  `BootstrapResult` (the fit, one draw per replicate, diagnostics, and the
  Monte Carlo error of each interval bound, `interval_error`);
  `BlockJackknife` returns a `JackknifeResult` (estimate, bias, standard
  error, pseudo-values and the influence of each block). Blocks of consecutive
  positions span every series; `block_length` is an integer or `"auto"`
  (Politis and White). See [Resampling](../guide/uncertainty/resampling.md).
- `ResidualNoise`: observation noise made of blocks of residuals of a fit,
  which gives a prediction interval with no noise model; `NoNoise` gives a
  band of the model.
- `CalibrationProblem::with_data` (Rust): a copy of a problem with other
  observed values and weights.

### Changed

- The `latest` version of the documentation site is the documentation of the
  last release, published from its tag; the `dev` version follows `main`.
- **Breaking:** every interval uses one quantile: the weighted inverse of the
  empirical distribution between the midpoints of the cumulative weights,
  NumPy's `method="hazen"` with equal weights. `member_statistics` and
  `SimulationReplicates.quantiles` used NumPy's `linear`; their intervals move
  slightly.
- **Breaking:** `CalibrationResult.best_parameters` keeps the order of
  `CalibrationProblem.parameters`.
- **Breaking:** `Calibrator.run_with_history()` returns a `CalibrationHistory`
  instead of the extension's object.
- **Breaking:** `applied_parameters_report(..., sample=, confidence_level=)`
  reads the statistics of a `ParameterSample`; `parameter_statistics` is gone.
- **Breaking (Rust):** `CalibrationProblem` is split into layers
  (`ForwardModel`, `ObservationOperator`, `Feasibility`, `Discrepancy`,
  `OptimizationObjective`); `optimize` takes the problem by reference, and the
  optimizer configurations have no `verbose` field. `CalibrationEvaluation` has
  no `predictions`.
- A verbose optimizer writes its table to Python's `sys.stdout` only, and needs
  one start; the library never writes to the standard error.
- A rate, a formula parameter or a constraint that the expression compiler
  cannot compile, such as `typeof(k)`, is rejected when the model or the
  calibration problem is built, with the reason; it no longer fails when it is
  evaluated.
- The functions `erf`, `erfc`, `tgamma`, `lgamma`, `j0`, `j1`, `y0`, `y1`,
  `fdim` and `remainder` of a rate come from the `libm` crate, so they give the
  same values on every platform; the other functions still come from the
  system's math library.
- `AxisPattern` is abstract: `AxisPattern()` raises `TypeError`. Build a
  pattern with one of its class methods.
- Error messages that list ids (the stratifications of a transition, the
  missing and extra keys of the fractions of an `Aggregate`) list them in
  sorted order.

### Fixed

- Several starts of Nelder-Mead began at the same point: each start now comes
  from the run seed.
- A parameter value could land on another parameter when results were read by
  name from an unordered mapping.
- A failed run of a multi-start optimization was written to the standard error
  and dropped; it is now part of the result.
- An error of the model at a vertex of the initial Nelder-Mead simplex made
  the optimizer panic; it now stops the calibration with its message (the
  argmin fork returns the error).
- A `to` condition on a transition without a source was ignored by its flow
  but applied by its accumulators; `build` now rejects it, and a `category`
  condition chooses the compartment the flow enters.
- `Model.from_json` read a file in the encoding of the system; it now reads
  UTF-8, the encoding of JSON.
- `Model.check_unit_consistency` checked every flow of a category transition
  in the unit of the first bin of the model; each flow is now checked in the
  unit of its own bin. In a model of bins of different units, a rate that
  reads `total`, a subgroup total, a category or `neighbors` fails the check:
  these add amounts of different units.
- The LaTeX description wrote a part of a rate in parentheses, such as
  `(I / N)` or the argument of `sin(t / T)`, as upright text, and wrote a
  unit inside the name of another variable (`A_{g1(\text{item})}`); only units
  are text now, each after its variable. The expanded form merges `k * p` and `k * (1 - p)` also when a
  third term shares another factor, and a merged term keeps the place of its
  first term.
- `ModelBuilder` and `Simulation` logged to the root logger of the
  application; they log to the `commol` logger, as the rest of the library
  does, so `add_stderr_logger` shows their messages.
- `AxisPattern.combine(mode="max")` raised "Unknown combine mode": a mode may
  be given by its value.
- A quantile level outside `[0, 1]`, or NaN, gave the smallest or the largest
  value; `ParameterSample.quantiles` and `weighted_quantiles` now raise
  `ValueError`.
- `AxisPattern.from_formula` and `AxisPattern.combine` with a `config` that
  allows formulas longer than the default rejected them anyway; the
  configuration now applies.
- A rate of `StochasticSteps` that is not a number raised
  `InfeasibleStateError` and said that a rate cannot be negative; it now raises
  `RuntimeError`, as `StochasticEvents` does, and says that the rate is not a
  number.
- A rate that is not a number gave amounts that are not numbers in
  `DifferenceEquations` and `DifferentialEquations`, and a calibration only
  penalized the run; the run now stops with `RuntimeError` that names the flow
  and the position, as in the stochastic engines.
- A rate that read an id with digits, such as `e1`, `E2` or `c1star`, was
  rejected as a malformed number; and the exponent of a number such as `1e1`
  was read as the undefined variable `e1`. An identifier now starts only after
  a character that is not a letter, a digit or `_`, so the digits of an id
  belong to its name and an exponent belongs to its number.

### Removed

- `commol.api.model_loader.ModelLoader`: a copy of `Model.from_json` that no
  page documented and nothing called.
- **Breaking:** the ensemble calibration: `Calibrator.run_probabilistic`,
  `ProbabilisticCalibrator`, `CalibrationProblem.probabilistic_config`,
  `ProbabilisticCalibrationConfig`, `ProbabilisticCalibrationResult`,
  `EnsembleSolution`, `EnsembleSelectionSummary`, `ParameterSetStatistics` and
  their settings classes. Its intervals had no statistical meaning: its members
  were points the optimizer visited, and the selection maximized the coverage
  of the data it was fitted to. The closest replacement with no noise model is
  `Calibrator.uncertainty(BayesianBootstrap(replicates=..., block_length=...))`:
  the same parallel fits, each on randomly weighted data, with a stated
  meaning.
- The dependency on `scikit-learn`.

## [0.4.0] - 2026-10-16

### Added

- `Model.describe(layout="default")` returns a `ModelDescription`: the model
  as data, sections of tables, equations, state graphs and text, for every
  kind of model. `render(format)` gives text, Markdown (with the state graph
  as a Mermaid diagram), a LaTeX document, JSON or Graphviz DOT, and
  `save(path)` writes it in the format of the suffix (`.txt`, `.md`, `.tex`,
  `.json`, `.dot`). In a notebook it shows as Markdown. See
  [Describing a Model](../guide/describing-models.md).
- `layout="odd"`: the description follows the ODD protocol for describing
  individual- and agent-based models (Grimm et al. 2006, 2010, 2020), and
  marks what commol cannot fill "To be written by the modeller.".
- `EngineType.dynamics_form` and `EngineType.schedule`: how an engine advances
  (`difference_equation`, `differential_equation`, `stochastic_events`,
  `rules`), as a description shows it.
- The process of a model apart from its structure: `Model.process`
  (`Process`: bins, accumulators, stratifications, transitions) is written
  once, and `Model.structure` lays it out. `Aggregate` is the structure of
  amounts per compartment, the kind `aggregate`.
- `neighbors_<bin>` and `neighbors` in a transition rate: the amount of a bin
  among the neighbors of a unit and their total. A rate that reads them and no
  compartment is proportional. `Aggregate(neighbors=Complete())` makes every
  unit a neighbor of every other; `Groups(stratification, weights)` makes units
  neighbors by the categories of a stratification. A rate that reads them
  needs `neighbors`, with no default.
- Variants of a structure: a subclass with the same kind, fields and engines,
  saved with its `variant` and loaded back as its own class.
- Seeds and replicates for stochastic engines: `Simulation.run(…, seed=)` and
  `run_at(…, seed=)` (`SimulationResults.seed` keeps the seed, drawn when none
  is given), `Simulation.replicates(n, seed=)` with `run` and `run_at` that
  return `SimulationReplicates` (runs in parallel, one seed each; `mean`,
  `quantiles`, `member_statistics`), `Simulation.is_stochastic`, and
  `EngineType.is_stochastic`. `SimulationPlotter` draws the mean and a band of
  replicates, and `simulation_report` takes them as `ensemble_runs`.
- `CalibrationProblem(replicates=…, replicate_summary=…)` calibrates a
  stochastic engine with common random numbers: `"mean"`, `"median"`,
  `Quantile(q)` or `"crps"` (the continuous ranked probability score). A
  stochastic engine needs them and a `seed`; there is no default summary.
- The crate `commol-random`: a portable generator (`Xoshiro256PlusPlus`), the
  derivation of replicate seeds, samplers and a sum tree of rates, for every
  stochastic engine.
- Two stochastic engines of an aggregate model, in the crate
  `commol-stochastic`, that run the process of any model as whole units moved
  at random, with no change to it: `"StochasticEvents"` (continuous time:
  Gillespie's direct method, exact also when a rate reads `t`, or
  `method="tau_leaping"`) and `"StochasticSteps"` (the chain binomial, with
  per-step probabilities). Their settings are `StochasticEventsSettings` and
  `StochasticStepsSettings`. A total must be whole, and initial amounts that
  are not whole need `rounding="largest_remainder"` or `"random"`, with no
  default. A per-step probability outside `[0, 1]`, or probabilities out of
  one compartment that sum to more than 1, raise `InfeasibleStateError`. See
  [Stochastic Simulation](../guide/stochastic.md).
- The `dynamics` section of a stochastic model is an event table: each flow,
  the change of one event and its propensity or its draw; the `schedule`
  section lists the settings of the engine.

### Changed

- **Breaking:** a model is built from a process and a structure.
  `ModelBuilder` writes the process, and `build(structure, engine,
  settings=None)` joins it with a structure; the model is a `Model` of the
  class of the structure.

  | Before | Now |
  |---|---|
  | `builder.set_initial_conditions(total=…, bin_fractions=[{"bin": "A", "fraction": 0.9}, …], stratification_fractions=[…], compartment_fractions=[…])` then `builder.build(engine=…)` | `builder.build(Aggregate(total=…, bin_fractions={"A": 0.9, …}, stratification_fractions={"group": {"g1": 0.5, …}}, compartment_fractions={"A_g1": 0.0}), engine=…)` |
  | `CompartmentalStructure`, `Model[CompartmentalStructure]` | `Aggregate`, `Model[Aggregate]` |
  | `model.structure.bins`, `stratifications`, `transitions`, `accumulators` | `model.process.bins`, … |
  | `model.structure.initial_conditions.total`, `bin_fractions`, … | `model.structure.total`, `bin_fractions`, … (mappings by id) |
  | `model.structure.initial_state()`, `subgroup_total(…)`, `get_conditioning_categories(…)`, `update_compartment_fractions(…)` | The same methods, with the process first: `model.structure.initial_state(model.process)`, … |
  | `model.structure.update_initial_conditions(…)` | `model.structure.update_bin_fractions(…)` |
  | `model.structure.outputs_by_source()`, `series_label(id)` | `outputs_by_source(model)`, `series_label(model, id)` |
  | `CompartmentFraction`, `BinFraction`, `StratificationFraction(s)` | Mappings in `Aggregate` |
  | `CompartmentalEngineType` | `EngineName` |

- **Breaking:** the model file has `process` and `structure`, the structure has
  `kind: "aggregate"` and `variant`, and the fractions are objects keyed by
  id. A file of 0.3 does not load; rebuild the model and save it again.
- **Breaking:** an engine names a method, not a kind: `EngineType.kinds`
  replaces `EngineType.kind`, and the error of an engine that does not run a
  kind lists the engines of that kind.
- **Breaking:** `neighbors` and the names that start with `neighbors_` are
  reserved: no parameter, bin or accumulator may take them.
- `EngineType.equation_lhs` comes from the form of the dynamics of the engine
  (`DynamicsForm` in Rust), and returns `None` for an engine without
  equations.
- Python names follow PEP 8: ruff checks them (`N` rules).

### Fixed

- The unit check reads the flows the engine plans, so a proportional rate is
  checked as its flow, the rate times its source: `k2` in `1/day` from a bin in
  `item` passes as `item/day` instead of failing as `1/day`.

### Removed

- **Breaking:** `Model.print_equations`, `ModelStructure.print_equations` and
  `PrintEquationsOutputFormat`. `model.describe().render("text")` shows the
  same compact and expanded forms, and `render("latex")` writes them in LaTeX;
  a description with some units missing shows none instead of raising.

## [0.3.0] - 2026-10-15

### Added

- An ODE engine: a model built with `engine="DifferentialEquations"` runs in
  continuous time, `dX/dt = Σ flows`, integrated by `diffsol`
  (`commol-differential`). It has the same flows,
  outputs, accumulators, calibration, ensembles, reports and plots as a
  difference model. On `[n, n + 1)` a rate sees `step = n` and the continuous
  `t`. The engine restarts its integration at each integer when a rate reads
  `step`, and where `t` reaches a value a rate compares it with
  (`t >= t_on`), so the solver cannot step over a jump.
- `OdeSolver` (`method` `"tsit45"` or `"bdf"`, `rtol`, `atol`), the settings
  of the `DifferentialEquations` engine, stored in the model as
  `Model.engine.settings` and set with
  `build(engine="DifferentialEquations", settings=...)`.
- One list of engines in the Rust engine (`EngineType`): each entry names the
  model kind it runs, validates its settings, and says the form of its
  equations and what a rate means (`per_step` or `continuous`). Python asks it
  through `commol_rs.engine.EngineType` instead of branching on engine names.
- `Simulation.run_at(at)`: the outputs at the given sorted positions. A
  differential model takes any position, such as `0.5`.
- `SimulationResults`: what `Simulation.run` and `run_at` return. A `dict`
  from output name to values, as before, with the positions in `positions`
  and the rows in `rows()`.
- The window grid as module functions: `window_start`, `window_end`,
  `window_index` and `window_ends`, beside `windowed_totals`.
- A public Pydantic class rejects an unknown field and names it
  (`extra="forbid"` on every class of `commol.__all__`), so a misspelt or an
  old name is an error instead of being dropped.
- Impulses: `add_transition(..., impulse_at=[...])` or
  `impulse_every=(period, offset)` moves the rate (a fraction or an amount) at
  once at those steps, in both engines, before the flows of the step.
  `print_equations` lists impulses apart.
- `ModelBuilder(..., step_unit=...)` (`Model.step_unit`): the unit of one step
  for the unit check, of any single dimension: the axis is the independent
  variable of the model, which need not be time (for example `"meter"`).
  Without it, the step unit is `step`, the default increment of any axis.
- `AxisUnits(step_unit, engine)` and `Model.axis_units()`: `steps(value, unit)`
  converts a value in any unit of the step dimension to steps on `pint`
  (`3 day` with a step of `hour` is `72.0`; `2 km` with a step of `m` is
  `2000.0`), and raises, naming both units, for a unit of another dimension.
  `rate_from_mean_span(span, unit)` and `rate_from_probability(probability,
  period, unit)` ask the engine what a rate means: the per-step rate for
  `DifferenceEquations` (`1 - exp(-1/n)`, `1 - (1 - p)^(1/n)`) and the
  continuous rate for `DifferentialEquations` (`1/n`, `-ln(1 - p)/n`).
- `EngineType.rate_from_mean_span` and `rate_from_probability` in the engine's
  list (`RateMeaning` in Rust), which hold those formulas.
- The unit check reads `if(condition, a, b)`: both branches share a unit.
- One interface for every kind of model: `ModelStructure`, an abstract base
  class that the structure of each kind inherits. `Simulation`, `Calibrator`,
  `ProbabilisticCalibrator`, the reports and `SimulationPlotter` use only it,
  so another kind (for example an agent network) is a new subclass with its
  engines in the engine's list. `CompartmentalStructure` is the structure of a
  compartmental model. A subclass that misses a method cannot be made, and the
  error names the method.
- An engine runs one model kind, and a model whose engine runs another kind is
  rejected when it is made, with an error that names the engine and both kinds.
- Each kind declares the values calibration may set besides `parameter` and
  `factor` (`ModelStructure.calibration_value_types`); a compartmental model
  accepts `initial_condition`. A type the kind does not accept raises an error
  that names the kind.

### Changed

- **Breaking:** a `DifferenceEquations` step that leaves a compartment below
  zero (by more than `10⁻¹²` of the total) raises `InfeasibleStateError`, a
  `ValueError`. The message names the compartment, the step, its amount before
  the step and the flows out of it. Before, the run went on with negative
  amounts. A calibration gives such a run a penalty and goes on; any other
  error of a run still stops it. See
  [Amounts below zero](../guide/transitions.md#amounts-below-zero).
- **Breaking (Rust):** `SimulationEngine::run_at_positions_into_buffer`,
  `run_at`, `run` and `step` return `SimulationError` (`Infeasible` or
  `Failed`) instead of `String`.
- A position on the axis is a `float` everywhere, and the engine alone decides
  which positions its model type accepts: a difference model integer steps, a
  differential model any non-negative position. Its error names the
  observation, constraint, impulse transition or series parameter that holds
  a rejected position. The engine trait runs only at positions
  (`run_at_positions_into_buffer`); `run(n)` returns the grid it ran on.
- The engine of a model and its settings are one field,
  `Model.engine = {type, settings}` (`ModelEngine`), which replaces
  `Model.dynamics.typology`. The
  builder takes the engine where it builds, so one builder builds the model
  for each engine with its own settings. Settings of one engine given to
  another raise an error from the engine that names both. A model file
  saved before has `dynamics.typology` and does not load: move it to
  `"engine": {"type": …, "settings": null}`.

  | Before | Now |
  |---|---|
  | `builder.build(typology="DifferenceEquations")` | `builder.build(engine="DifferenceEquations")` |
  | `model.dynamics.typology` | `model.engine.type` |
  | `commol_rs.difference.DifferenceEquations(model)`, `commol_rs.differential.DifferentialEquations(model)` | `commol_rs.engine.Engine(model)`, the engine the model names |
- A model is a header, an engine and a `structure`: `Model.structure`, tagged
  in JSON by `kind`, replaces `Model.population` and `Model.dynamics`, and the
  transitions are held once. `Model` is generic in its structure class:
  `ModelBuilder.build` returns `Model[CompartmentalStructure]`, and
  `Model.from_json` reads the class from the `kind`. The methods that only a
  compartmental model has moved to its structure. A model file saved before
  has `population` and `dynamics` and does not load: move the fields of
  `population` and `dynamics.transitions` into
  `"structure": {"kind": "compartmental", …}`.

  | Before | Now |
  |---|---|
  | `model.population.bins`, `.accumulators`, `.stratifications`, `.initial_conditions` | `model.structure.bins`, … |
  | `model.dynamics.transitions` (and `model.population.transitions`) | `model.structure.transitions` |
  | `model.initial_state()` | `model.structure.initial_state()` |
  | `model.update_initial_conditions(…)`, `update_stratification_fractions(…)`, `update_compartment_fractions(…)` | `model.structure.update_initial_conditions(…)`, … |
  | `model.subgroup_population(…)`, `model.get_conditioning_categories(…)` | `model.structure.subgroup_total(…)`, `model.structure.get_conditioning_categories(…)` |
  | `model.get_outputs_by_source()` | `model.structure.outputs_by_source()` |
  | `model.get_uncalibrated_initial_conditions()` | `model.structure.uncalibrated_values()` |
  | `commol.context.dynamics` (`Transition`, `StratifiedRate`) | `commol.context.transition` |
  | `commol.context.engine.EngineType` | `CompartmentalEngineType`; `ModelEngine.type` is a `str` that the engine's list checks |
  | `commol_rs.core.Model(population=…, dynamics=…)` | `commol_rs.core.Model(structure=commol_rs.core.CompartmentalStructure(…))` |
  | `commol_rs.model.initial_state(model)`, `expanded_outputs`, `transition_flows` | they take a `commol_rs.core.CompartmentalStructure` |
  | `commol_rs.calibration.check_initial_conditions` | `check_model_values` |
  | `commol_rs.calibration.calibrate(…, initial_population_size, …)` and the other calibration functions | no `initial_population_size`: the engine knows it |

- `applied_parameters_report` returns `parameters` and the sections of the
  kind of the model; a compartmental model adds `initial_conditions`, with the
  same keys as before.
- The Rust engine trait (`SimulationEngine`) is the same for every model
  kind: `compartments`, `state` (was `population`), `set_initial_condition` and
  `output_labels` moved to `CompartmentalEngine` (`commol-model`), and the
  engine resolves and writes the values of its kind (`plan_values`,
  `apply_values`). The initial-condition plan moved from `commol-calibration`
  to `commol-model`. The crates are not published.
- Names of positions, lengths and counts, and names with more than one
  meaning. No old name is kept; an old keyword raises an error that names it.

  | Before | Now |
  |---|---|
  | `ObservedDataPoint(step=…)` | `ObservedDataPoint(at=…)` |
  | `ObservedDataPoint(window_steps=…)` | `ObservedDataPoint(window=…)` |
  | `ObservedDataPoint(compartment="B")` | `ObservedDataPoint(output="B")` |
  | `ObservedDataPoint(compartment="label", compartments=[…])` | `ObservedDataPoint(label="label", outputs=[…])` |
  | `ObservedDataPoint(scale_id=…)` | `ObservedDataPoint(factor_id=…)` |
  | `CalibrationParameter(parameter_type="scale")`, `CalibrationParameterType.SCALE` | `"factor"`, `CalibrationParameterType.FACTOR` |
  | `CalibrationConstraint(time_steps=…)` | `CalibrationConstraint(at=…)` |
  | `NelderMeadConfig(initial_step=…)` | `NelderMeadConfig(initial_simplex_size=…)` |
  | `Simulation.run_at(steps)` | `Simulation.run_at(at)` |
  | `Simulation.windowed_totals(results, source_ids, window_steps, at_steps)` | `Simulation.windowed_totals(results, ids, window, at)` |
  | `Simulation.total_series(results, source_ids)`, `group_outputs(source_ids)`, `outputs_for(source_id)` | `ids`, `id` |
  | `windowed_totals(series, window_steps, at_steps)` | `windowed_totals(series, positions, window, at)` |
  | `window_end_steps(window_steps, num_steps)` | `window_ends(window, end)` |
  | `TimeScale.window_start`, `window_end`, `window_index` | `commol.window_start`, `window_end`, `window_index` |
  | `simulation_report(…, steps, window_steps, …)`, `series_report`, `accumulators_report`, `observed_report` | `at`, `window` |
  | `SimulationPlotter.plot_series(step_to_label=…)` | `position_label=…`, which takes a `float` |
  | `TimePattern` (`commol.api.time_patterns`) | `AxisPattern` (`commol.api.patterns`) |
  | `TimePattern.window(start, end, amount)` | `AxisPattern.interval(start, end, value)` |
  | `TimeSeriesValue`, "time-series parameter" | `SeriesValue`, "series parameter" |
  | `EnsembleSolution.windowed_prediction_steps` | `windowed_prediction_positions` |
  | `engine.current_step()` | `engine.current_position()` |
  | `simulation.run(n, output_format="list_of_lists")` | `simulation.run(n).rows()` |

- Reports, windows, plots and ensemble statistics read a value at a position
  of the results, not at a list index, so a differential model windows and
  reports at non-integer positions once its results hold them. The report key
  `scale_id` is `factor_id`, and `compartments` is `outputs`.
- `EnsembleSolution` has `prediction_positions`; its prediction series hold the
  unit grid and every observation position and window start.
- Series parameters take `(position, value)` points with `float` positions.
  `"linear"` interpolates in `t` and `"step_function"` holds from any
  position; a differential engine restarts its integration at their points,
  so a `"linear"` series is a ramp, not a staircase. `"pulse"` keeps integer
  positions. A difference model gives the same results and rejects a point
  between integers.
- `AxisPattern.interval` and `linear_ramp` read `t` and take `float` bounds. A
  difference model gives the same results; in a differential model an
  interval opens at any position and a ramp is continuous.
- A pattern parameter that the builder generates is named `_series_<n>`
  (was `_ts_<n>`).
- The model compiler moved from `commol-difference` to the new crate
  `commol-model`, which both engines use; `commol_rs.difference` no longer has
  `initial_state`, `expanded_outputs`, `transition_flows` and `check_names`,
  which are in `commol_rs.model`. No public Python name changes.
- `SimulationPlotter.plot_series` and `plot_cumulative` take `series` instead
  of `bins`. An entry is an output name or a bin or accumulator id; an id plots
  the sum of its outputs, so a bin of a stratified model can be plotted. There
  is no `bins` alias: rename the argument.
- Every loss uses the observation weights the same way: `"sse"` is
  `Σ w·r²`, `"rmse"` is `√(Σ w·r² / Σ w)` and `"mae"` is `Σ w·|r| / Σ w`.
  Before, `"sse"` squared the weight and `"rmse"` and `"mae"` ignored it. With
  every weight at 1 nothing changes. The ensemble central loss follows the same
  rule.
- `Simulation.run` starts from the initial state at every call, so two calls
  give the same result. Before, a second `run` continued the first one. To
  continue a run, call `simulation.engine.step()`.
- `Model.check_unit_consistency` infers one step unit from the parameter
  units (`day`, `week`, `step`, …; `step` when there is none) and requires
  every flow to be exactly `<bin unit>/<step unit>`. A model in `"1/step"` now
  passes. Rates in two units of time, such as `"1/day"` and `"1/week"`, are an
  error that names each parameter, because the engine converts nothing. Before,
  the check accepted any convertible unit and defaulted to `day`.

- Nelder-Mead searches inside the bounds: it optimizes an unbounded
  coordinate and scores `x = lo + (hi − lo)·(sin u + 1)/2`. Its first simplex
  is set by `NelderMeadConfig.initial_simplex_size` (a fraction of each bound width,
  default 0.1), which replaces `simplex_perturbation`; there is no alias. Every
  Nelder-Mead result can change.

- The library names what the compartments hold without assuming individuals:
  the **state** (the amount of every compartment), the **amount** (the value
  of one compartment), the **total** (their sum, which the initial fractions
  are taken of) and a **subgroup total** (the sum of the compartments with some
  categories). The total is a `float`, finite and greater than 0, so a model of
  a mass or a concentration can be stated; before, it was an `int`. The rate
  variable `N` is `total` and `N_<cat>…` is `total_<cat>…`, so `N` is a free id
  (a bin may be named `N`). `AxisPattern` takes a `value`. No old name is
  kept: a model file with `population_size` does not load, and the error names
  the field; rename it to `total`, and `N` to `total` in every rate, formula
  and constraint.

  | Before | Now |
  |---|---|
  | `set_initial_conditions(population_size=…)`, `InitialConditions.population_size: int`, JSON key `population_size` | `set_initial_conditions(total=…)`, `InitialConditions.total: float`, JSON key `total` |
  | Rate, formula and constraint variables `N`, `N_<cat>…` (`N_g1`, `N_g1_t1`) | `total`, `total_<cat>…` (`total_g1`, `total_g1_t1`) |
  | `RESERVED_VARIABLE_NAMES = ("N", …)` | `("total", "step", "t", "pi", "e")` |
  | `InitialConditions.subgroup_population(…)`, `CompartmentalStructure.subgroup_population(…)` | `subgroup_total(…)` |
  | `InitialCompartment.population` | `InitialCompartment.amount` |
  | `applied_parameters_report`: row `"N"`, group `"population"` | row `"total"`, group `"total"` |
  | `AxisPattern.pulse(at, amount)`, `pulses(at, amount)`, `periodic(period, amount, offset)`, `interval(start, end, amount)` | `value` instead of `amount` |
  | `get_predefined_variable_units(stratifications, bin_unit)` | `get_predefined_variable_units(subgroup_totals, bin_unit)`, with the names the engine gives |
  | `commol_rs.engine.Engine.population` | `Engine.state` |
  | `commol_rs.core.InitialConditions(population_size=…)` | `InitialConditions(total=…)` |
  | `commol_rs.calibration.calibrated_initial_population` | `calibrated_initial_state` |
  | — | `commol_rs.model.subgroup_total_names(structure)` |
  | Rust: `CompartmentalEngine::population`, `population_size`; `DifferenceEquations::population`, `DifferentialEquations::population` | `state`, `total` |

- The library and its documentation assume no application and no axis: text
  says "along the axis" or "position", not "over time", and examples use
  abstract names. A rate that names no compartment is **proportional** (was
  "per-capita"), because a source can hold a mass or a concentration. The
  errors of a constraint at positions say "Constraint '…' evaluation failed at
  position …" and "Position … not found …" (were "Time-dependent constraint"
  and "Time step").

  | Before | Now |
  |---|---|
  | `AxisPattern.seasonal(amplitude, period, phase, baseline)` | `AxisPattern.sinusoid(amplitude, period, phase, baseline)` |
  | `TransitionFlow.per_capita_of` (`commol.context._model.engine_state`) | `TransitionFlow.proportional_to` |
  | Guide anchor `#absolute-and-per-capita-rates` | `#absolute-and-proportional-rates` |
  | Guide anchor `#time-dependent-rates` | `#rates-that-change-along-the-axis` |

- The unit check no longer infers the step unit from the parameter units: it
  is the declared `step_unit` or else `step`. A model with rates in `1/day`
  and no `step_unit` fails the check, and the message says to declare it:
  add `step_unit="day"` to `ModelBuilder`.
- A unit means what `pint` defines. The list of time aliases (`decade`,
  `quarter`, `semester`, `mo`, `wk`, …) is gone: `pint` reads `quarter` as a
  mass and `decade` as a number, so `1/quarter` was a mass without error. A
  name that `pint` does not define is a unit of its own dimension.
- In the unit check, `t` has the step unit (it is a position on the axis), and
  a number written beside it in a sum, a difference or a comparison is read in
  that unit. `step` stays dimensionless. A rate such as `sin(2 * pi * t / 365)`
  now fails the check; write `sin(2 * pi * t / period)` with `period` in the
  step unit.
- Guides and docstrings say what a rate means for each engine
  ([What a rate means](../guide/core-concepts.md#what-a-rate-means)) instead
  of "every flow applies once per step".

### Removed

- `TimeScale` (`commol.api.time_scale`). Its rate conversions gave per-step
  rates only, which a differential model reads as too small.

  | Before | Now |
  |---|---|
  | `TimeScale(step_seconds=3600)`, `TimeScale.from_step_unit("hour")` | `AxisUnits(step_unit="hour")`, or `model.axis_units()` |
  | `steps_from_seconds/minutes/hours/days/weeks(x)` | `steps(x, "second")`, `steps(x, "minute")`, … |
  | `steps_per_hour`, `steps_per_day`, `steps_per_week` | `steps(1, "hour")`, `steps(1, "day")`, `steps(1, "week")` |
  | `rate_from_mean_duration(seconds)` | `rate_from_mean_span(span, unit)`, which asks the engine |
  | `rate_from_probability(p, period_steps)` | `rate_from_probability(p, period, unit)`, which asks the engine |
  | `window_start`, `window_end`, `window_index` | `commol.window_start`, `window_end`, `window_index` |

  `steps` returns a `float` and does not raise for a fraction of a step; the
  engine rejects a position it does not accept where the position is used.

- Transition conditions: `Transition.condition`, the `condition` argument of
  `ModelBuilder.add_transition`, `ModelBuilder.create_condition`, the
  `Condition` and `Rule` types, and the `LogicOperators` and
  `VariablePrefixes` enums, in Python and in Rust. The engine never evaluated
  them, so a condition that was never true still moved population. Write the
  condition in the rate (`"if(step > 30, k, 0)"`), or use an `AxisPattern` or
  a stratified rate. A model file with a `condition` key raises an error that
  names it.
- `Simulation.run(..., output_format=...)` and `run_at(..., output_format=...)`:
  both return `SimulationResults`; use `rows()` for one row per position.
- `commol_core::integer_steps`, `SimulationEngine::run_into_buffer` and
  `run_at_steps_into_buffer`; the Python checks that repeated the engine's
  rules on positions (`check_steps_for_typology`, the impulse check of
  `Dynamics`, the order check of `Simulation.run_at`).
- The `"weighted_sse"` loss and `LossConfig.weighted_sse()`. Use `"sse"`,
  which uses the weights.
- `commol.constants.ModelTypes`. The names of the compartmental engines are
  the `Literal` `commol.context.engine.CompartmentalEngineType`.
- `Population` and `Dynamics`, in Python (`commol.context.population`,
  `commol.context.dynamics`) and in Rust, and their PyO3 classes; the
  structure of a model is `CompartmentalStructure`.
- `Model.get_uncalibrated_initial_conditions`, `Model.initial_state`, and the
  other methods of a compartmental model on `Model`: they are on
  `model.structure` (see Changed).

### Fixed

- Examples 6 to 9 of the guide (`examples.md`) no longer go below zero.
  Example 6 writes the rate it describes, `k2_max * B * max(0, 1 - C /
  capacity)`; Examples 7, 8 and 9 set `per_compartment=True` on `flow_AB`, so
  each compartment of `A` loses an amount computed from its own amount.
- A differential model: on a piece of integration that ends where a rate
  jumps (a value `t` is compared with, a series point), the right-hand side
  sees `t` below the end. Before, the last solver step of the piece already
  saw the rate after the jump, so a rate of 0.5 that starts at 2.5 moved
  `3·10⁻⁸` of the state before 2.5.

- `CalibrationResult.converged` is `True` only when the optimizer met its
  convergence test or `target_cost`. Before, every finished run reported
  `True`, also one that stopped at `max_iterations`.
- Nelder-Mead from a start value of 0 builds a real simplex, and no longer
  stops at a bound where the clamped loss is flat. Before, the simplex was
  degenerate at 0, and could collapse on a bound and report `converged=True`.
- The verbose Nelder-Mead run uses the configured simplex. Before, it always
  used a 10% perturbation.
- `Model.check_unit_consistency` names every bin without a unit. Before, it
  failed with "'None' is not defined in the unit registry".
- A `Simulation` follows its model: `run` and `engine` rebuild the engine when
  the model changed after the `Simulation` was created, for example with
  `update_parameters` or `apply_calibration_parameters`. Before, it used the
  old values, or failed with "Parameter index … not found" for a parameter
  that was `None`.
- `pi` and `e` work in every transition rate, such as `"pi * k * A"`. Before,
  outside a function argument, the simulation failed with "Variable 'pi' not
  found".
- `%` (remainder) works as the only operator of a rate, as in `"step % 7"`.
  Before, the rate was read as a parameter name.
- A `total_…` variable that names no subgroup total, such as `total_t1_g1`
  when `group` is declared before `type`, is a build error that lists the valid
  names. Before, a formula parameter or the engine gave it the value 0.
- A bin or an accumulator id cannot be `total`, `step`, `t`, `pi` or `e`, and
  a bin cannot expand into a name that is also a `total_<categories>` subgroup
  total. Before, the engine variable hid such a bin, and the two sums shared
  one value.
- A parameter id cannot be `total`, `step`, `t`, `pi`, `e`, an expanded
  compartment or a subgroup total. Before, only bin ids were rejected, and
  the parameter and the engine variable shared one value.
- `ModelBuilder.reset` removes the accumulators, and `ModelBuilder.clone`
  copies them and the `bin_unit`. Before, `reset` kept the accumulators and a
  clone lost them.
- An `initial_condition` id is resolved by the engine when the `Calibrator`
  or the `ProbabilisticCalibrator` is created. A category of a non-binary
  stratification now gives "needs a binary stratification" instead of "not
  found", and bin prefixes (`"B_g1"`) and qualified categories (`"group:g1"`)
  are accepted, as documented. Before, both were rejected as "not found".

### Documentation

- The guide is rewritten and split into pages with one job each (building
  models, transitions, expressions, time patterns, units, simulations, and six
  calibration pages). Every example runs in CI, and every claim was checked
  against the engine. Behaviors that were described wrongly are now documented
  as they are, among them: a violated constraint replaces the loss with a
  penalty.
- The API reference documents every public name, and `Model`, plotting and
  reports have their own pages.
- The site publishes `llms.txt` and `llms-full.txt` for AI agents, and marks
  the pages of the `dev` version.
- `README.md` presents Commol as a library for declarative dynamical
  modelling: the idea behind it, what it can model and its limits, an example
  that derives, calibrates and simulates a model, and links to the guides. The
  citation title is "Commol: High-Performance Declarative Dynamical Modelling
  in Python".
- The package metadata on PyPI has the same description, and keywords and
  classifiers (Python versions, audience, topic, development status).

## [0.2.0] - 2026-10-12

### Added

- Per-compartment initial conditions: `InitialConditions.compartment_fractions`
  (Python and Rust) accepts overrides keyed by expanded compartment name,
  expressed as fractions of the total population and applied after the uniform
  expansion. Includes `ModelBuilder.set_initial_conditions(compartment_fractions=...)`,
  `Model.update_compartment_fractions`, and `Model.initial_state()`, which
  returns each expanded compartment with its bin, categories and initial
  population as the engine builds it. The Rust engine is the single source of
  truth for the expansion and validates the overrides (unknown or repeated
  name, fraction outside `0.0..=1.0`, total above `population_size`).
- Rust `commol_difference::initial_state` and
  `commol_calibration::calibrated_initial_population`, exposed to Python. The
  calibration objective, the calibrated predictions and the model write-back
  share one implementation of how calibration values reach the engine.

### Changed

- **Breaking:** calibrated initial conditions no longer auto-calculate the
  last population-fraction value as the remainder of the population. The new
  `CalibrationProblem.initial_condition_remainder` names the compartment or bin
  that absorbs the difference; it is not calibrated and keeps its own split.
  Without it, values are applied as given and only an initial population above
  `population_size` is penalized. A single exact compartment, such as a
  composite state, can now be calibrated on its own.
- **Breaking:** calibrated initial conditions are applied in fixed layers —
  bins, category splits, exact compartments, remainder — instead of in
  parameter order.
- **Breaking:** a stratification category may be named with a qualified id
  (`sex:female`). A bare name that more than one stratification declares is
  rejected as ambiguous, in calibration and in
  `update_stratification_fractions`, and the report qualifies its rows.
  Category pairs come from the engine's compartment labels instead of parsing
  compartment names.
- **Breaking:** `get_category_fraction`, `subgroup_population` and
  `get_conditioning_categories` resolve category ids like calibration: a
  qualified id (`sex:female`) selects its stratification and a bare name that
  more than one stratification declares raises instead of silently using the
  first one. `get_conditioning_categories` returns qualified ids for shared
  names.
- Bin and bin-prefix initial-condition ids, and the remainder, resolve from the
  engine's compartment labels instead of name prefixes, so a bin `A` no longer
  covers the compartments of a bin `A_x`.
- The Rust engine expands bins and accumulators in one function; the equation
  printer and unit checker use it (`expanded_outputs`) instead of their own
  Python expansion. The Rust `ModelTypes` gains `DifferentialEquations`, so any
  model definition can be expanded; the difference engine rejects it.
- **Breaking:** `update_bin_fractions` / `update_initial_conditions` apply the
  same rule as construction: the bin fractions must sum to 1.0 after the
  update.
- **Breaking (Rust):** `SimulationEngine` requires `compartment_labels()`.
  `CalibrationProblem::fix_auto_calculated_parameters` and
  `get_parameter_fix_info` are removed; `applied_parameter_values` returns the
  clamped values the objective scored, which is what results now report.

- **Breaking:** transitions are planned by the Rust engine from compartment
  labels (bin and categories) instead of compartment names, in one planner
  shared by the simulation and `print_equations`. The printed equations are
  therefore the simulated ones: a per-capita rate is shown multiplied by its
  source (`gamma * I`), a transition without flows shows `(no flows)`, and the
  compact form lists the flows of each transition.
- **Breaking:** building a model rejects a stratified rate whose `category`
  conditions match no source compartment (use `to` to route into a
  stratification the source does not carry), a transition with several
  sources and a per-capita rate, a category transition without exactly one
  source and one target, and a flow that ends in categories no compartment has.
  These used to be skipped without notice.
- Constraint aggregates (a bin or bin prefix in a constraint expression) are
  built from output labels, so a bin `A` no longer sums the outputs of a bin
  `A_x`.

### Fixed

- A transition between bins no longer moves bins whose id starts with the
  source bin id: `A -> B` moved `AB -> BB` as well.
- Transitions between the categories of a stratification (`young -> old`) are
  now simulated; the engine used to ignore them while `print_equations` showed
  them.
- A transition with several sources or targets (`A + B -> 2 C`) now applies its
  flow to every source and target, as documented; the engine used to move only
  the first source to the first target.

- The applied-parameters report now shows the effective head count for bin,
  stratification-category, and subgroup rows — the uniform expansion plus the
  declared `compartment_fractions` overrides — and reports each `fraction` as
  that head count over the declared `population_size`, so every row shares one
  denominator with `N`. An aggregate row written back as overrides no longer reports the stale
  pre-calibration value as `calibrated`, and a bin left uncalibrated keeps its
  `null` marker even when overrides touch some of its compartments.
- A conditional-stratification category is calibrated as a fraction of its
  conditioning subgroup but reported as a fraction of the whole population, so
  the report rescales its `interval` by the subgroup's share of the population;
  the interval now brackets the reported `fraction`.
- `apply_calibration_parameters` writes initial-condition values back so the
  model rebuilds the initial population the engine scored for them. Bin and
  category values update the fractions they declare, as the engine applied them;
  every compartment those fractions do not reproduce is pinned as a
  per-compartment override. The call computes the result before it changes the
  model, so a rejected value leaves the model unchanged.
- `population_size` must be greater than zero, reported as a domain `ValueError`
  rather than a later `ZeroDivisionError`. `update_bin_fractions` re-applies the
  sum-to-1/conservation rule.
- Calibrating a bare category name that two stratifications declare no longer
  builds an initial population larger than `population_size`: the engine used
  to split the overlapping pairs of both stratifications from one snapshot.
- The PyO3 `InitialConditions` binding exposes `population_size`, `bin_fractions`,
  `stratification_fractions` and `compartment_fractions` with getters, and the
  `_commol_rs` stub declares only those real attributes (correcting the
  `bin_fractions` field name).
- An initial-condition override that names an unknown compartment raises a
  `ValueError` when the model is built or updated, and a `RuntimeError` from the
  `DifferenceEquations` engine constructor.
- The greedy ensemble search of probabilistic calibration takes its random
  starts from the shuffled part of the sample (argmin fork). The starts were
  biased towards low indices, so the same seed can now select a different
  ensemble.

### Dependencies

- cranelift 0.126, rand 0.10 (with the argmin fork migrated to it),
  thiserror 2, evalexpr 13 and pyo3 0.29.

## [0.1.0] to [0.1.3] - 2026

See the [GitHub Releases](https://github.com/MUNQU/commol/releases) page for
the details of these versions.

### Added

- GitHub Actions CI/CD pipelines for code quality, building, and PyPI releases
- MkDocs Material documentation site
- Comprehensive development workflow documentation
- Contributing guidelines and release process documentation

## [0.0.1] - 2025

### Added

- Initial release of Commol
- ModelBuilder fluent API for constructing compartment models
- Support for difference equations models
- Compartment states (bins) and stratifications
- Mathematical expression support in transition rates
- Rust-powered simulation engine
- Python API with Pydantic validation
- Basic compartment model support (difference equations)
- Initial conditions and parameter management
- Simulation runner with multiple output formats

### Security

- Expression validation to prevent code injection
- Input sanitization for mathematical formulas

---

## Version History

- **Unreleased** - Current development version
- **0.10.2** - The engine as the one source of rules: settings, model values, windows and formulas; one seed scheme; results equal by value
- **0.10.1** - Fixes of the audit: stochastic changes from the position, one account in the documentation, read-only CI and pinned tools
- **0.10.0** - One way for equivalent things: setting names, seeds and starts, result shapes, error types, the quantile and logging
- **0.9.0** - Control over the work and the record: threads and levels, swarm stop rules, truncated chaos bases, ratios, seeds and build info
- **0.8.0** - Comparing runs: scenarios, quantities of a series, figures as methods and runs on the same panels
- **0.7.0** - Reading a run through objects: the window grid and dates on the axis, series by output name and reports as methods
- **0.6.1** - Fixes of 0.6.0: checks at build, messages of infeasible draws, PRCC with NaN, quantity labels and starts, plots
- **0.6.0** - Uncertainty methods with a model of the data: likelihood, posteriors, local approximations, conformal intervals, profiles and sensitivity analysis
- **0.5.0** - Uncertainty by resampling the data, identifiability of parameters and the removal of the ensemble calibration
- **0.4.0** - One process under several structures and engines, stochastic engines and model descriptions
- **0.3.0** - ODE engine, positions on the axis and one interface for every model kind
- **0.2.0** - Per-compartment initial conditions and engine-planned transitions
- **0.1.0 to 0.1.3** - First 0.1 versions
- **0.0.1** - Initial release with core functionality

For detailed information about each release, see the [GitHub Releases](https://github.com/MUNQU/commol/releases) page.
