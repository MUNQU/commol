# Identifiability from a sample

[Back to Design decisions](../design-decisions.md)

How `SampleIdentifiability` judges what a sample learned about each
parameter: its reference, its estimators and their numbers. The verdicts of
a report are on [Identifiability](identifiability.md#two-verdicts-per-parameter).

## A sample is judged against its reference

`sample_identifiability` (`crates/commol-inference/src/identifiability/sample.rs`)
reads the distinct draws of a sample, each with the summed weight of its
copies (`ParameterSample::distinct`), and measures each parameter against its
reference: the uniform distribution on the bounds, or its prior
(`Distribution`). The contraction, `1 − Var / Var_ref`, reads the variance
of the weighted draws, `Σ wᵢ (xᵢ − x̄)²` with no correction for the size:
a sample and its distinct draws give the same, and no sample on the bounds
spreads more than the widest distribution on them. The contraction enters
the verdict. The shape measures
read `θ`, or `ln θ` for `log_parameters`; the masses at each side and the
overlap read the distribution function of the reference.

- **The effective size.** Kish's size is the number of equally weighted
  draws the weights are worth (the size whose mean has the same variance),
  and a covariance of `p` parameters from `m` equal draws is singular when
  `m ≤ p`. Below `p + 1` (`SampleSize::TooFew`) the sample is worth fewer
  draws than the least covariance estimate of its parameters needs: a
  sample whose weight sits on one draw has a variance near 0 and a
  contraction near 1, which the weights make and the data did not earn.
  Every verdict is then poorly determined, and the section warns. The
  floor reads the equivalent equal draws, not the weighted covariance
  itself, which has full rank for 500 distinct rows with 0.999 of the
  weight on one. It is set by `p` alone, as the least size at which the
  estimator exists, so it is a constant of the estimator like
  `STANDARD_ERRORS`, not a setting; a Kish size within `10⁻⁹` of a floor,
  as of equal weights, is at it. Below `FEW_DRAWS_PER_PARAMETER · p` (30·p,
  `SampleSize::Few`) the verdicts hold and the section names the effective
  size, since the count of hidden ridges over-counts there.
- **A constant parameter** (`SampleVerdict::constant`): each weighted squared
  deviation on its scale is 0 (a deviation below about 1e-161, or a draw of
  negligible weight) over more than one distinct draw. The sample did not
  explore it, so it is poorly determined, with correlations of None.
- **Centring.** Each column is centred by its value in the draw of largest
  weight (the last of those that tie) and then by the weighted mean of what
  is left (`statistics::centred`, which the covariance of `commol-statistics`
  and the centring of a series for its dependence, `dependence::centered`,
  share). A column of one value has a variance of exactly 0, and an outlier
  of negligible weight takes no digit from the others.
- **Correlations** (`statistics::correlation` of `commol-statistics`, which
  `ParameterSample::correlation` reads too): each covariance divided by the
  product of the two standard deviations. That product lies between the two
  variances, so it neither overflows nor underflows when they do not, and
  the correlation is the same, to rounding, in any units where the draws
  spread by about 1e-154 to 1e154. A parameter that spreads has 1 on its
  diagonal, and rounding past ±1 is clamped to [-1, 1]. A variance below
  the smallest normal number (2.2e-308), as from a draw of log weight below
  about −700 or a spread below about 1e-154, has fewer digits, and so has
  its correlation. A variance that overflows, from a spread above about
  1e154, is refused (`MethodError::Invalid`).
- **Modes.** A weighted Gaussian kernel density with Silverman's bandwidth
  `h`, reflected at each finite bound, on a grid over the draws ± 3`h` cut
  at the bounds, of step at most `h/4` (`sample/marginal.rs`); the grid
  keeps only the points a kernel reaches, and one point of density 0 in
  each gap, so the step holds on a range of any width. The standard error
  at `x` is `√(Σ wᵢ² (Σ K_h(x − cᵢ))²)`, the inner sum over the kernels of
  draw `i` and its reflections `cᵢ`: one draw of a large weight is one draw,
  not a mode. With equal weights it is `√(f R(K) / (n h))`, times
  `√(1 + e^{−d²/h²})` at a distance `d` from a reflected bound. The lower peak of the
  shallowest dip goes while `f(peak) − f(valley) − 3·hypot(se_peak,
  se_valley)` is not positive; the ends of the grid are candidates.
- **A bound that sets a side** (`at_bound`): the density at the bound is not
  more than three standard errors below its highest point up to the nearest
  mode, and exceeds the reference smoothed by the same reflected kernel
  (`Distribution::smoothed_at_bound`) by more than three standard errors.
  It is a cause apart: commol cannot tell a natural bound from a chosen one.
- **Directions.** The eigenvectors of `D⁻¹ Σ D⁻¹`, `D` the standard
  deviations of the reference on the scale of each parameter
  (`Distribution::log_variance` for `ln θ`), so they do not depend on units.
  The count of hidden ridges reads the determined parameters only, with the
  contraction of each direction corrected by a Bayesian bootstrap of the
  weights, `2ĉ − mean ĉ*`, from `Stream::SampleDirections` of the seed of the
  problem; it is a warning of the section, not a verdict.

The numbers of the estimators are constants of the code, not settings, as
the step of a finite difference: three standard errors
(`STANDARD_ERRORS`), Rice's `⌈2 n_eff^{1/3}⌉` bins of the overlap,
`BOOTSTRAP_REPLICATES` (100) replicates of the count, a kernel cut at eight
bandwidths (`KERNEL_REACH`), 64 Gauss–Legendre nodes for each quadrature
over the quantile (below `10⁻²⁸⁰`, where the quantile of a small shape
underflows, `ln Q` follows the power law of the distribution function near
0). Three standard errors hold per dip, not jointly: a flat marginal shows a
false second mode in about 0.5 % of samples of 2000 draws and 2 % of 20 000
(1000 seeds each), and in under 1 % of
the marginals of the guard over four references and three sizes.

| Alternative | Why not |
|---|---|
| A mode above a tenth of the highest density, or a wider bandwidth | The noise bumps of a flat marginal are as high as the highest, and more smoothing erases real modes. |
| Hartigan's dip test | No count nor place of modes, blind to a pile at a bound, no weighted version. |
| The density on the scale of the distribution function of the reference | It reads the ratio of the sample to a non-uniform prior: `N(1, 0.5²)` under `N(0, 1)` gets a mode at 1.33. |
| Merging equal values of one marginal | An atom of 30 % at a bound drops the size to 11 and hides a mode. |
| A bound flagged by the mass beyond the quantile `ε` of the reference | It depends on `ε` and on the width of the range, and flags narrow modes near a bound as `n` grows. |
| `at_bound` in the verdict | A value at a natural bound, such as a rate of 0, is determined. |
| One scale for the whole sample | A dispersion with a lower bound of 0 and a draw there would forbid the log scale for all. |
| Directions as a cause of each parameter | It needs a threshold of loading. |
| No correction of the eigenvalues | Ten determined parameters show a false direction below the threshold in 90 % of samples of 300 draws. |
| A threshold of Marchenko–Pastur | It hides real directions: a direction of 0.45 is found in 2 % of samples. |
| A direction as a `Combination` | A combination is a product of powers that the rank of the sensitivities determines exactly; a direction has a contraction and mixes natural and log scales. |
| The thresholds of the estimators as settings | No user can choose them better than the estimator. |
| A relative tolerance, or equality of the values, as the test of a constant column | No data judge a tolerance: a narrow posterior is what a sample that determines a parameter looks like. Distinct values whose variance underflows to 0 keep a correlation of `0/0`. |
| The covariance over `√(Var_j · Var_k)` | The product of two variances overflows or underflows when they do not: it gives a ridge in units of 1e80 a correlation of 0, and one in units of 1e-85, or in draws of log weight −380, a correlation of ±inf. |
| The standard deviations scaled by a power of 2 before the division | It saves one or two units in the last place (an error of at most 1.9 against 3.1) for a step per column; the clamp already keeps each entry in [-1, 1], and a threshold meets that digit only at an exact tie. |
| Columns scaled before the products, to keep every digit of a variance below 2.2e-308, or to read one above the largest number | A variance below 2.2e-308 comes from draws of a weight below about 1e-300 or of a spread below about 1e-154; one above the largest number from a spread above about 1e154, where the variance of bounds that hold the draws overflows too. The contraction, the directions and the test of a constant column read the same covariance, with the same digits. |
| A correlation of None for a variance that overflows | The parameter would read neither constant nor correlated: a ridge in units of 1e160 would read `determined`. |
| The covariance of `commol_statistics` | Its divisor `1 − Σ wᵢ²` corrects for reliability weights: a sample and its distinct draws would differ, and a sample on the bounds could spread more than the widest distribution on them. |
| The rank of the weighted covariance as the floor | 500 distinct rows with 0.999 of the weight on one have full rank and a contraction near 1. |
| A setting for the floor of the effective size | Below `p + 1` equivalent draws no covariance estimate exists to judge, and above it `contraction_threshold` and the warning at `30·p` already judge; a lower floor admits verdicts from one draw. |
| Only a warning below the floor, with the verdicts as they are | The verdict is the field a user reads; a contraction near 1 from one draw reads `determined`. |

**Guards:** `crates/commol-inference/tests/test_identifiability.rs`
(`a_sample_of_its_reference_is_poorly_determined_by_its_contraction`,
`a_flat_or_smooth_marginal_has_one_mode`, `real_modes_are_kept`,
`a_bound_that_sets_a_side`, `an_infinite_side_has_mass_and_no_bound`,
`the_overlap_of_a_sample_with_its_reference`,
`log_parameters_set_the_scale_of_every_shape_measure`,
`directions_and_their_contraction`, `the_count_of_hidden_ridges`,
`the_directions_do_not_depend_on_units`,
`the_correlation_does_not_depend_on_units`,
`a_sample_of_too_few_effective_draws_has_no_determined_parameter`,
`a_parameter_constant_in_every_draw_is_poorly_determined`,
`unequal_weights_leave_the_variance_of_a_constant_parameter_at_zero`,
`a_constant_parameter_of_few_distinct_draws_is_constant`,
`a_parameter_that_varies_in_one_draw_is_not_constant`,
`an_outlier_of_negligible_weight_keeps_a_ridge`,
`a_sample_of_one_distinct_draw_is_too_few_and_not_constant`),
`tests/uncertainty/test_identifiability_sample.py`,
`crates/commol-statistics/src/statistics.rs::a_series_of_one_value_has_a_covariance_of_zero`,
`crates/commol-statistics/src/statistics.rs::the_covariance_is_the_same_in_either_order`,
`crates/commol-statistics/src/statistics.rs::an_outlier_overflows_no_term_of_the_covariance`,
`crates/commol-statistics/src/statistics.rs::a_correlation_is_within_one_and_the_same_in_any_units`,
`crates/commol-statistics/src/dependence.rs::a_series_of_one_value_centers_to_zero`,
`tests/uncertainty/test_dependence.py::test_a_series_of_one_value_is_constant_whatever_its_mean`,
`tests/uncertainty/test_sample.py::test_the_correlation_of_a_constant_is_nan`.
