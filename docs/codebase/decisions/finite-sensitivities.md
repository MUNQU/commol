# Finite sensitivities

[Back to Design decisions](../design-decisions.md)

What the readers of a `SensitivitySource`
([one port](identifiability.md#sensitivities-come-from-one-port)) do with a
prediction, a derivative or an estimated error that is not finite, and how
they keep finite sensitivities of any size finite. The curvature has its rule
in
[Curvature](curvature.md#the-curvature-refuses-a-prediction-or-a-derivative-that-is-not-finite).

## Every reader of sensitivities refuses one that is not finite

The entries of a source can overflow (a difference of finite runs, or the
scaling `θ̃_j / s_i` of a finite derivative). The structural rank, the
collinearity and the delta band refuse the first one before they read any,
with a `MethodError::Failed` in the words of the curvature
(`NotFinite::message`, with the `Reading` of each reader):

| Reader | Refuses | Names |
|---|---|---|
| `structural_rank`, `collinearity` (`check_finite` of `identifiability/mod.rs`) | A prediction or a scaled derivative of each point (`Sensitivities::first_not_finite`, the rule of the curvature), then the estimated error of a scaled derivative of an observation (`Sensitivities::first_error_not_finite`); the rank also a norm of the errors, its threshold, above the largest number | The point, the observation, its part and, for a scaled derivative or an error, the parameter |
| `delta_band` (`local/band.rs`) | An output or its derivative at a position, then its derivative on the unbounded scale `J · dθ/du`, which the band reads | The output, the position and the parameter |

The band refuses a covariance that is not finite as `MethodError::Invalid`:
a result read back from JSON can hold a NaN. The source names the
observations it differentiates (`SensitivitySource::observed_data`, one per
row of its Jacobian), as the dense design and the band have their own; a row
it does not name is named by its number. An entry the method does not read,
a prediction or a part, is refused as well, as the curvature does. The
curvature reads the errors of the parts and does not check them. At the
tighter accuracy of
[a rank lost to the accuracy](identifiability.md#a-rank-lost-to-the-accuracy-gives-no-verdict),
such a point is left in `unchecked`, as a run that fails there.

A refused point fails the whole analysis. Its cost: a point where only the
derivatives overflow fails it, while one just past it, where a run
overflows, is skipped as infeasible.

| Alternative | Why not |
|---|---|
| Skip the point, as an infeasible one | A run that is not finite is infeasible and skipped (`Violation::NonFinite`, `SensitivityError::InfeasiblePoint`); a difference of finite runs that overflows is another matter. The steps are proportional to the parameter, so the runs at `θ ± 2h` overflow before their quotient does: an overflow with finite runs comes from the scaling `θ̃/s`, a matter of units. A collinearity at a fit has one point, and skipping it would report every point infeasible (a `ValueError`). |
| Check the derivatives before the scaling | A finite derivative over a small scale overflows too, and the rank reads the scaled ones; a source that scales in its own way (`scaled_jacobian`) would need a second path. |
| Check in `FiniteDifferences` | Another source, a public trait, could bring them back. |
| Refuse at the tighter accuracy | A run that fails there leaves the point unchecked; an entry that is not finite there is one more way to fail. |
| Name the row by its index, with no `observed_data` | The user writes observations by their label and position, and a row of the dense design or of a band is no observation of the problem. |
| The positions in `Sensitivities`, beside its `labels` | It breaks the public struct as much as a method breaks the trait, and copies the rows at every point and every `columns` call. |
| Check the errors of the parts in the curvature too | It changes what the curvature refuses; that is a decision of its own. |
| A band of `[-inf, inf]` at such an entry | No message says which output, position or parameter. |

**Guards:** `crates/commol-inference/tests/test_identifiability.rs`
(`a_jacobian_that_is_not_finite_stops_the_structural_rank_and_the_collinearity`,
`a_difference_of_finite_runs_that_overflows_stops_the_structural_rank_and_the_collinearity`,
`a_finite_derivative_whose_scaled_value_overflows_is_refused`,
`an_error_that_is_not_finite_stops_the_structural_rank_and_the_collinearity`,
`errors_whose_norm_is_above_the_largest_number_stop_the_structural_rank`,
`a_prediction_that_is_not_finite_stops_the_structural_rank_and_the_collinearity`,
`one_point_that_is_not_finite_among_finite_ones_stops_the_analysis`,
`an_entry_of_the_dense_design_names_its_series_and_position`,
`a_point_not_finite_at_the_tighter_accuracy_leaves_the_rank_unchecked`),
`crates/commol-inference/src/sensitivity/mod.rs::a_row_that_the_source_does_not_name_is_named_by_its_number`,
`crates/commol-inference/tests/test_local.rs`
(`a_band_refuses_a_derivative_on_the_unbounded_scale_that_is_not_finite`,
`a_band_refuses_a_covariance_that_is_not_finite`),
`tests/uncertainty/test_identifiability.py::test_a_jacobian_that_is_not_finite_is_refused`,
`tests/uncertainty/test_delta_band.py::test_a_band_is_finite_where_its_derivatives_are`.

## Finite sensitivities of any size give finite results

A square of an entry above about `10¹⁵⁴` overflows. The scale of a series
(`series_rms`) reads its squares in the unit of its largest value
([Calibration](calibration.md#one-meaning-of-an-observation-weight)), so it is
finite, and sums in the range of the squares keep their bits. The
scaled sensitivities are `J · (θ̃/s)`: the quotient first, so that neither a
product nor a quotient leaves the range when the result does not. The norms
of the structural rank (of the errors, its threshold) and of the collinearity
(of each column, for the index and `δ_msqr`) are
`commol_statistics::linear_algebra::norm`: the norm of `nalgebra`, bit for
bit, for a largest value within `PLAIN_EXPONENTS`, and otherwise the values
divided by the power of two of the largest before they are squared. The
singular values of `nalgebra` do not overflow.

The delta band reads `√(g Σ gᵀ)` in the units of each parameter
(`standard_deviation`, the pattern of the units of the curvature and of
`in_units`): with `k_j` half the exponent of `Σ_jj`, `u_j = g_j · 2^k_j` and
`Σ'_jk = Σ_jk · 2^−(k_j + k_k)`, whose diagonal is between 1/2 and 2, read
by exponents and divided by the power of two of the largest `u_j`. A
parameter with `g_j = 0` or `Σ_jj = 0` adds nothing. The deviation is
finite when it is below the largest number: a derivative of `8·10³⁰⁶` and a
deviation of `6·10³⁰⁴` have a variance of about `10⁶⁰⁹`. An end of the band,
the prediction plus or minus the quantile times the deviation, beyond the
largest number is infinite, and not refused.

| Alternative | Why not |
|---|---|
| The `norm` of `nalgebra` | Errors of about `10²⁹⁶`, from a derivative of `4·10³⁰⁶`, made the threshold infinite and the rank 0; columns of `10²⁰⁰` gave an infinite index. |
| A norm divided by its largest value | The quotients round: the last bits of ordinary norms change in about 38 % of vectors, and with them thresholds and indices. |
| A plain `series_rms` | Values of `10²⁰⁰` gave a scale of `inf`, and every scaled entry of the row 0. |
| `(J · θ̃) / s` | `J = 10³⁰⁰`, `θ̃ = 10¹⁰`, `s = 10²⁰` overflowed, and `10⁻²⁰⁰ · 10⁻²⁰⁰ / 10⁻³⁰⁰` underflowed to 0. |
| The variance and its square root | The band is `[-inf, inf]` with finite derivatives from a deviation of about `10¹⁵⁴`. |
| One power of two for all of `g` and of `Σ` | A variance `10³⁰⁸` below the largest product underflows, to a band of width 0: `Σ = diag(10¹⁰⁰, 10⁻³⁰⁰)` at a gradient of `10³⁰⁰` in the second gave 0, not `2.5·10¹⁵⁰`. |
| `g` and `Σ` divided by `√Σ_jj` itself | Each quotient rounds; powers of two scale exactly. |

**Guards:** `crates/commol-inference/tests/test_identifiability.rs`
(`a_finite_jacobian_of_any_size_keeps_its_rank_and_its_indices`,
`a_series_whose_squares_overflow_keeps_its_scale`),
`crates/commol-statistics/src/linear_algebra.rs::the_norm_of_values_of_any_size_is_finite`,
`crates/commol-calibration/src/discrepancy.rs::the_rms_of_values_whose_squares_overflow_is_finite`,
`crates/commol-inference/src/sensitivity/mod.rs::scaling_reads_the_quotient_of_the_magnitude_and_the_scale_first`,
`crates/commol-inference/src/local/band.rs`
(`a_covariance_of_rows_far_apart_in_scale_keeps_its_small_variance`,
`a_deviation_above_the_largest_number_is_infinite`),
`crates/commol-inference/tests/test_local.rs`
(`a_band_is_finite_where_its_derivatives_and_its_deviation_are`,
`a_band_reads_the_variance_of_each_parameter_in_its_own_units`),
`tests/uncertainty/test_delta_band.py::test_a_band_is_finite_where_its_derivatives_are`.
