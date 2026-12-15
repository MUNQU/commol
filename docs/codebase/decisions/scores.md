# Scores and distribution functions

[Back to Design decisions](../design-decisions.md)

Where the scores, the Fisher information and the distribution functions of
the observation models live, and what they give at the ends of a support. The
methods that read them are on [Local approximations](local-approximations.md),
and the curvature that reads the scores and the information is on
[Curvature](curvature.md).

## Scores and information live in commol-calibration

`Discrepancy::term_derivatives` (`crates/commol-calibration/src/discrepancy.rs`)
gives each observation's gradient and expected curvature over its arguments:
`−2 w n² r` and `2 w n²` for the sum of squares, the same times
`c = 1 / (2 √(W · S))` for the root mean squared error (its derivative per
unit of `S`), `−w` times `Noise::scaled_scores` and `w` times
`Noise::scaled_information` for an observation model, in a unit of each
argument ([below](#scores-and-information-are-in-a-unit-of-each-argument)).
A term of several parts reads the density of its reading
(`scaled_sum_scores` and `scaled_sum_information` of `likelihood/sums.rs`): its
scores over the mean of each part, which the curvature chains with the block
of the parts, and its expected information; for `"exact"` both come from the
recursion and from its derivative in `φ`, the information summed over the
counts from 0 until the terms above the mean are negligible, with the recursion tilted towards `M` plus 10 standard deviations. The information of the moments
under `"exact"` is off by up to −15 %/+27 % and gives `η` of 0.90–0.96 for a
correct model. The mean absolute error is refused: its sandwich
needs a density of the residuals at 0 and a bandwidth. The sandwich,
information matching and later gradient methods read them.

A count at an end of the means of its model has the limit of its score,
the one-sided derivative of its log density (0 there): `−1` for a count of 0
at a mean of 0 (Poisson, negative binomial with a `φ` score of 0, binomial),
`1` for a binomial count of `n` at a mean of `n`; a sum of parts of mean 0
reads the same through its total or the exact recursion. Its information
stays infinite for the mean. When the model holds the mean there (a series
that stays 0 for a while), its Jacobian is 0, so the term adds nothing to the
gradients, the curvature (`add_term`) or the floors of a profile (a part with
no prediction error is skipped). The sandwich and information matching then
give the same result with and without it at positions other series share; at
a position of its own it counts in the windows of the blocks
([why](dependence.md#the-user-gives-the-length-of-a-block)). The same holds of
a value of 0 at that mean under a normal or Student t model with numbers for
its scale and degrees of freedom; with a fitted one its score in that
parameter is not 0, and the results change with it.
`Likelihood::term_derivatives` refuses a score that is not finite, as it
refuses a mean outside its model, naming the observation
(`MethodError::Invalid`): no probability at the fit, outside the support, or
an overflow next to the edge. No reader of the terms sums a NaN.

| Alternative | Why not |
|---|---|
| Derivatives in each method | Every method would repeat the models and their noise arguments. |
| A kernel density for the absolute error | It hides a bandwidth choice; the bootstrap needs none. |
| Drop the observations at the end of their means before the scores | The density and the information already read them; a second rule would let the readers disagree. |
| Skip a Jacobian row of 0 in the gradient of a term | The score stays NaN, apart from its density, and an infinite score of a value with no probability would pass unreported. |
| Refuse a score that is not finite in each reader of the gradients | One rule in several methods, and the floors of a profile read the derivatives without a curvature. |

**Guards:** `crates/commol-calibration/src/likelihood/density.rs::the_poisson_score_of_a_count_of_zero_at_a_mean_of_zero_is_its_limit`, `crates/commol-calibration/src/likelihood/density.rs::the_negative_binomial_scores_of_a_count_of_zero_at_a_mean_of_zero_are_their_limits`, `crates/commol-calibration/src/likelihood/density.rs::the_binomial_scores_at_the_ends_of_its_trials_are_their_limits`,
`crates/commol-calibration/tests/test_likelihood.rs::sums_of_parts_of_mean_zero_have_the_limit_of_their_scores`, `crates/commol-calibration/tests/test_likelihood.rs::terms_name_a_score_that_is_not_finite`,
`crates/commol-inference/tests/test_local.rs::a_count_of_zero_at_a_mean_of_zero_adds_no_score`, `crates/commol-inference/tests/test_local.rs::a_count_with_no_probability_at_its_mean_has_no_curvature`,
`tests/uncertainty/test_information_matching.py::TestInformationMatching::test_a_fitted_scale_reads_the_observations_of_mean_and_value_zero`,
`tests/uncertainty/test_smc.py::test_the_blocks_ignore_observations_that_carry_no_information_at_shared_positions`, `tests/uncertainty/test_profiles.py::test_a_count_of_zero_at_a_mean_of_zero_keeps_the_floors`,
`crates/commol-calibration/tests/test_likelihood.rs::scores_equal_the_differences_of_the_terms`,
`crates/commol-inference/tests/test_local.rs::the_gradient_of_a_sum_is_that_of_its_density`,
`crates/commol-inference/tests/test_local.rs::the_information_of_a_sum_is_that_of_its_density`,
`tests/uncertainty/test_information_matching.py::TestInformationMatching::test_a_correct_model_with_sums_gives_one`.

## Scores and information are in a unit of each argument

`Noise::units` (`likelihood/density.rs`) gives each argument of a model a
unit, a power of two `q = 2^k` kept as its exponent, and
`Noise::scaled_scores` and `Noise::scaled_information` are in those units: `q`
times a score, `q_a q_b` times an information, as `scaled` names the values in
units of the curvature. `unit_ratios` is the one place that says which scale
each argument has, and takes the power of two at or below it (`unit_of`, which
reads the exponent of a product from those of its factors): `σ` for both
arguments of a normal, `s` for the mean and the scale of a Student t (its `ν`
has 1), `μσ` for the mean of a log-normal and `σ` for its `sigma`. A count
model has units of 1: a count has no scale, and its information leaves the
range of a number only where no count is fitted, for a negative binomial of a
mean above about `1.3e154/√φ`, or at a subnormal mean, next to the edge where
it is infinite. In its units the information of a scale `s` is a number times
`(q/s)²`, with `q/s` in `(½, 1]`, and a score reads the standardized value `z`
times `q/s`; the information `q_σ² (1 + 2/σ²)` of the `sigma` of a log-normal
of a `Mean` center is infinite from `σ = 2⁵¹²`, where its location
`log μ − σ²/2` already is. Multiplying the value, the mean and the scale of an
observation by a power of two moves its units and leaves its numbers, bit for
bit, but for the scores of a log-normal, which read the logarithms of the
value and of the mean. `1/σ²` is 0 from `σ ≈ 1.3e154`, where `σ²` overflows,
and infinite below about `7.5e-155`, which the curvature would read as a mean
on the edge of its model; in units the curvature of the same observation is
the same from `1e-300` to `1e300`.

A sum of parts takes the units of the model of its total, each mean the unit
of `M` (`Noise::sum_units`, `Reading::total`): each derivative of its Jacobian
is between two arguments of one unit, so it is the same in them. The exact
recursion has units of 1. The mean of a loss takes the unit of the scale `1/n`
of its series (`unit_of_normalization` in `discrepancy.rs`), 1 without a
normalization. `TermDerivatives::units` carries them, the exponent 0 for an
observation of weight 0 of observation models. Each reader puts what it multiplies in the unit of the argument:
the curvature each row of the Jacobian, in one `ldexp` with the unit of the
parameter ([Curvature](curvature.md#the-curvature-is-kept-in-units-of-its-parameters)),
and `rounding_of_runs` each rounding of a mean; the floors of a profile each
error of a run (`floors` in `profiles/tracer.rs`).

A term whose noise arguments are all numbers reads the derivatives of its
means only, and 0 at the others, which no parameter moves (`noise_arguments`
of `scaled_scores` and `scaled_information`): the information of the `φ` of a
negative binomial sums over its counts to past its mean, a time that grows
with the mean, 10 s for the curvature of 20 counts of mean `10⁷`. A sum read
through its total still reads the noise arguments of the total, which move
with the means of its parts, and pays that time (#525).

| Alternative | Why not |
|---|---|
| `(1/σ)²` in place of `1/(σ·σ)` | `1/σ` is `1e-170` at `σ = 1e170`, and its square is still 0. |
| One unit per term | The `ν` of a Student t has no scale: in the unit of `s`, its information overflows with `s²`. |
| The information in units and the scores in units of 1 | The score `z/σ` leaves the range before `z` does, and the readers would multiply two kinds of units. |
| The units chosen by the curvature, after the sum | The information is already 0 or infinite when it reaches the sum. |
| The scale itself as the unit | A division by it rounds; a power of two moves the exponent only. |
| A unit for a count model, as `√μ` | No count that is fitted leaves the range of a number, and the infinite information of a mean of 0 marks the edge of its model. |
| The names `scores` and `information` for values in units | A caller of the values in units of 1 would compile and read other numbers. |
| The functions in units of 1 next to those in units | Each formula twice, and those in units of 1 have no caller. |
| A unit of 1 for a loss | `2 w n²` is 0 or infinite for a series above about `1e154` or below `1e-154`, which [`series_rms`](calibration.md#one-meaning-of-an-observation-weight) gives a scale. |
| A row in the unit of its argument, then in that of its parameter | The row of a mean in the unit `2⁻³⁰` can be above the largest number, `7·2¹⁰³⁰`, before the unit of its parameter brings it back. |
| A mask of the noise arguments that are parameters, in place of one flag | Only the `φ` of a negative binomial costs a sum, and its model has one noise argument. |
| The information of `φ` cached, or computed when read | The means change at each call, so a cache never holds them; computed when read, it puts closures in plain data. |

**Guards:** `crates/commol-calibration/tests/test_likelihood.rs::a_scale_moves_the_units_and_leaves_the_scores_and_the_information`,
`crates/commol-calibration/tests/test_likelihood.rs::fisher_information_of_continuous_models_is_the_variance_of_their_scores`,
`crates/commol-calibration/tests/test_likelihood.rs::without_its_noise_arguments_a_term_reads_the_derivatives_of_its_means_only`,
`crates/commol-calibration/tests/test_likelihood.rs::a_term_reads_its_noise_arguments_when_a_parameter_sets_one`,
`crates/commol-calibration/src/discrepancy.rs::the_mean_of_a_loss_is_in_the_unit_of_the_scale_of_its_series`,
`crates/commol-inference/tests/test_local.rs::a_covariance_does_not_depend_on_the_unit_of_the_observations`,
`crates/commol-inference/tests/test_local.rs::a_normalized_loss_has_the_covariance_of_any_unit_of_its_observations`,
`crates/commol-inference/tests/test_local.rs::a_unit_holds_a_derivative_whose_product_with_the_root_of_its_information_overflows`,
`crates/commol-inference/tests/test_local.rs::a_hessian_reads_no_step_within_the_rounding_of_its_parameter_or_its_runs`,
`crates/commol-inference/tests/test_local.rs::the_information_of_a_sum_is_that_of_its_density`,
`crates/commol-inference/tests/test_profile_structure.rs::the_floors_of_a_normal_model_do_not_depend_on_the_unit_of_its_observations`,
`crates/commol-inference/tests/test_profile_structure.rs::the_floors_of_a_root_mean_squared_error_are_in_the_unit_of_its_observations`,
`tests/uncertainty/test_observation_scales.py::test_the_information_of_a_large_standard_deviation_does_not_underflow`,
`tests/uncertainty/test_observation_scales.py::test_the_information_of_a_small_standard_deviation_does_not_overflow`,
`tests/uncertainty/test_observation_scales.py::test_a_normalized_loss_reads_each_series_in_its_own_scale`,
`tests/uncertainty/test_profiles.py::test_a_small_standard_deviation_keeps_the_floors`.

## Distribution functions live in commol-calibration

`Noise::tails` (`likelihood/density.rs`) gives `P(Y < y)`, `p(y)` and
`P(Y > y)` of every model, `Noise::sum_tails` (`likelihood/sums.rs`) those of
a sum of parts by its reading (the cumulative sums of the recursion for
`"exact"`), and `Likelihood::tails` those of each observation, at the nearest
mean its model allows. Both tails come back, each accurate in its own tail:
`Φ(8.3)` is 1 in `f64`, so a quantile residual read from `F` alone would be
infinite in the upper tail. The special functions live whole in
`crates/commol-statistics/src/special.rs`, one copy for the distributions of
the priors and for the models: the factor of the incomplete gamma and beta
reads Stirling's series from a shape of 10, the incomplete beta takes `x` and
`1 − x`, and `p(y)` of a count model is that factor, so a tail of a count of
`10⁴` keeps 10 digits. The series and continued fraction of the incomplete
gamma take up to `16 √a` terms, so a Poisson of mean `10⁸` keeps them too. A
negative binomial of `φ ≤ 1e-8` has the tails of the Poisson. Two limits
remain, from the conditioning of the continued fraction of the beta at a
large shape: a negative binomial of size `1/φ` keeps about `10⁻¹⁷/φ`, and a
Student t about `10⁻¹⁶ ν`, as its log density. An `"exact"` sum reads
`P(Y > y)` as a complement down to 0.01, and sums the counts above `y`
beyond that, `O(n²)` in the last count. The predictive mixes the tails of its draws (`ObservationBounds`,
`crates/commol-inference/src/scores.rs`), the one primitive of the PIT, the
quantile residuals and every later reader.

| Alternative | Why not |
|---|---|
| A distribution function next to `draw_observation` in commol-inference | The calibration crate could not read it for the sums of parts. |
| `F` alone | Its upper tail rounds to 1, and a residual there is infinite. |
| The PIT from the draws of the noise | It carries the Monte Carlo error of the draws, and a sample of one point gives 0 or 1. |

**Guards:** `crates/commol-calibration/tests/test_likelihood.rs::the_tails_of_each_model_match_reference_values`,
`crates/commol-calibration/tests/test_likelihood.rs::the_tails_at_the_edges_of_each_model`,
`crates/commol-calibration/tests/test_parts.rs::the_tails_of_a_sum`,
`crates/commol-inference/tests/test_predictive.rs::quantile_residuals_of_unseen_data_are_standard_normal`.
