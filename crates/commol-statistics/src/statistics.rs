//! Weighted statistics of a sample: the one quantile convention of commol,
//! and the weighted mean, covariance, correlation, summary and effective
//! size.
//!
//! # The quantile
//!
//! The quantile at level `p` is the inverse of the weighted empirical
//! distribution, interpolated linearly between the midpoints of the
//! cumulative weights. Sort the values with positive weight; member `i` sits
//! at `pᵢ = Cᵢ₋₁ + wᵢ/2`, where `Cᵢ` is the cumulative weight (the weights
//! sum to 1). Below the first midpoint the quantile is the smallest value,
//! above the last one the largest. With equal weights `pᵢ = (i − ½)/n`,
//! which is NumPy's `method="hazen"`.

/// Weights that sum to 1 from log weights of any scale.
///
/// # Panics
///
/// Panics when a log weight is NaN or `+∞`, or every log weight is `−∞`.
pub fn normalized_weights(log_weights: &[f64]) -> Vec<f64> {
    let max = log_weights
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(max.is_finite(), "the log weights need one finite value");
    let weights: Vec<f64> = log_weights.iter().map(|&w| (w - max).exp()).collect();
    let total: f64 = weights.iter().sum();
    weights.into_iter().map(|w| w / total).collect()
}

/// Weights that sum to 1: each of `weights` divided by their sum.
///
/// # Errors
///
/// Returns a message when a weight is negative or not finite, or none is
/// positive.
pub fn normalize(weights: &[f64]) -> Result<Vec<f64>, String> {
    if let Some(weight) = weights.iter().find(|w| !(w.is_finite() && **w >= 0.0)) {
        return Err(format!(
            "A weight is a finite number of at least 0, got {weight}"
        ));
    }
    let total: f64 = weights.iter().sum();
    if total <= 0.0 {
        return Err("No weight is positive: a summary needs a run of positive weight".to_string());
    }
    Ok(weights.iter().map(|w| w / total).collect())
}

/// Check that every quantile level is in `[0, 1]`.
///
/// # Errors
///
/// Returns a message with the first level outside `[0, 1]`, NaN included.
pub fn check_levels(levels: &[f64]) -> Result<(), String> {
    match levels.iter().find(|level| !(0.0..=1.0).contains(*level)) {
        Some(level) => Err(format!("A quantile level is between 0 and 1, got {level}")),
        None => Ok(()),
    }
}

/// Values that are NaN where a reduction across them needs a number at
/// each.
#[derive(Debug, Clone, PartialEq)]
pub struct NotANumber {
    /// Index of each value that is NaN.
    pub points: Vec<usize>,
}

impl std::fmt::Display for NotANumber {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "The values at {:?} are NaN, and a quantile needs a number at each",
            self.points
        )
    }
}

impl std::error::Error for NotANumber {}

impl From<NotANumber> for String {
    fn from(error: NotANumber) -> Self {
        error.to_string()
    }
}

/// The weighted quantiles of `values` at each of `levels`, in `[0, 1]`
/// ([`check_levels`]).
///
/// # Errors
///
/// [`NotANumber`] with every value that is NaN, whatever its weight: a
/// quantile sorted by the sign bit of a NaN is no quantile.
///
/// # Panics
///
/// Panics when `values` and `weights` differ in length, or no weight is
/// positive.
pub fn quantiles(values: &[f64], weights: &[f64], levels: &[f64]) -> Result<Vec<f64>, NotANumber> {
    assert_eq!(values.len(), weights.len(), "one weight per value");
    let points: Vec<usize> = (0..values.len()).filter(|&i| values[i].is_nan()).collect();
    if !points.is_empty() {
        return Err(NotANumber { points });
    }
    let mut members: Vec<(f64, f64)> = values
        .iter()
        .zip(weights)
        .filter(|(_, w)| **w > 0.0)
        .map(|(&v, &w)| (v, w))
        .collect();
    assert!(!members.is_empty(), "a quantile needs a positive weight");
    members.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = members.iter().map(|(_, w)| w).sum();
    let mut cumulative = 0.0;
    let midpoints: Vec<f64> = members
        .iter()
        .map(|(_, w)| {
            let midpoint = (cumulative + w / 2.0) / total;
            cumulative += w;
            midpoint
        })
        .collect();
    Ok(levels
        .iter()
        .map(|&level| {
            let after = midpoints.partition_point(|&p| p < level);
            if after == 0 {
                members[0].0
            } else if after == members.len() {
                members[members.len() - 1].0
            } else {
                let (p0, p1) = (midpoints[after - 1], midpoints[after]);
                let (v0, v1) = (members[after - 1].0, members[after].0);
                if v0 == v1 {
                    // Also when both are infinite, where the difference is NaN.
                    v0
                } else {
                    v0 + (level - p0) / (p1 - p0) * (v1 - v0)
                }
            }
        })
        .collect())
}

/// The two quantiles of a central interval of `confidence_level`:
/// `(1 − c)/2` and `(1 + c)/2`.
///
/// The caller checks the level first (`commol_core::CONFIDENCE_LEVEL`):
/// `confidence_level` is strictly between 0 and 1.
pub fn interval_levels(confidence_level: f64) -> [f64; 2] {
    debug_assert!(
        confidence_level > 0.0 && confidence_level < 1.0,
        "the caller checks the confidence level, got {confidence_level}"
    );
    [
        (1.0 - confidence_level) / 2.0,
        (1.0 + confidence_level) / 2.0,
    ]
}

/// The weighted mean of `values`.
pub fn mean(values: &[f64], weights: &[f64]) -> f64 {
    let total: f64 = weights.iter().sum();
    values.iter().zip(weights).map(|(v, w)| v * w).sum::<f64>() / total
}

/// The weighted summary of one column of values: the reduction of every
/// band and of every summary of runs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Summary {
    /// The weighted mean.
    pub mean: f64,
    /// The weighted median.
    pub median: f64,
    /// The lower end of the central interval, the quantile `(1 − c)/2`.
    pub lower: f64,
    /// The upper end of the central interval, the quantile `(1 + c)/2`.
    pub upper: f64,
    /// The smallest value of positive weight.
    pub minimum: f64,
    /// The largest value of positive weight.
    pub maximum: f64,
}

/// The weighted summary of `values`, with the ends `[lower, upper]` of the
/// central interval from [`interval_levels`].
///
/// # Errors
///
/// [`NotANumber`] with every value that is NaN ([`quantiles`]).
///
/// # Panics
///
/// Panics when `values` and `weights` differ in length, or no weight is
/// positive.
pub fn summary(
    values: &[f64],
    weights: &[f64],
    [lower, upper]: [f64; 2],
) -> Result<Summary, NotANumber> {
    let q = quantiles(values, weights, &[0.0, lower, 0.5, upper, 1.0])?;
    Ok(Summary {
        mean: mean(values, weights),
        median: q[2],
        lower: q[1],
        upper: q[3],
        minimum: q[0],
        maximum: q[4],
    })
}

/// The deviations of `values` from their weighted mean, exactly 0 for a
/// series of one value whatever its weights. The series is centred by its
/// value at the member of largest weight (the last of those that tie) and
/// then by the weighted mean of what is left. That member is one the mean
/// reads, so an outlier of negligible weight takes no digit from the others.
///
/// # Panics
///
/// Panics when `values` and `weights` differ in length.
pub fn centred(values: &[f64], weights: &[f64]) -> Vec<f64> {
    assert_eq!(
        values.len(),
        weights.len(),
        "a series has one weight per member"
    );
    let pivot = weights
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0.0, |(i, _)| values[i]);
    let shifted: Vec<f64> = values.iter().map(|v| v - pivot).collect();
    let centre = mean(&shifted, weights);
    shifted.iter().map(|v| v - centre).collect()
}

/// The weighted covariance of two series, with the correction of
/// reliability weights: `Σ wᵢ(xᵢ − x̄)(yᵢ − ȳ) / (1 − Σ wᵢ²)` for weights
/// that sum to 1. With equal weights it is the sample covariance (divisor
/// `n − 1`). It is NaN for a sample of one effective member.
///
/// Each series is centred by [`centred`], so a series of one value has a
/// covariance of exactly 0 whatever its weights. Each weight multiplies the
/// product of the two deviations, which is exact for small integers such as
/// ranks; when that product overflows, it multiplies the deviation of larger
/// magnitude first and then the other. A term overflows only when its value
/// does, and the covariance is the same, bit for bit, for `x` and `y` in
/// either order.
///
/// # Panics
///
/// Panics when a series and `weights` differ in length.
pub fn covariance(x: &[f64], y: &[f64], weights: &[f64]) -> f64 {
    centred_covariance(&centred(x, weights), &centred(y, weights), weights)
}

/// The weighted covariance matrix of `columns` ([`covariance`]), with each
/// column centred once.
///
/// # Panics
///
/// Panics when a column and `weights` differ in length.
pub fn covariance_matrix(columns: &[Vec<f64>], weights: &[f64]) -> Vec<Vec<f64>> {
    let centred: Vec<Vec<f64>> = columns.iter().map(|c| centred(c, weights)).collect();
    centred
        .iter()
        .map(|a| {
            centred
                .iter()
                .map(|b| centred_covariance(a, b, weights))
                .collect()
        })
        .collect()
}

/// The [`covariance`] of two series already [`centred`].
fn centred_covariance(a: &[f64], b: &[f64], weights: &[f64]) -> f64 {
    let total: f64 = weights.iter().sum();
    let sum_squares: f64 = weights.iter().map(|w| (w / total).powi(2)).sum();
    let product: f64 = a
        .iter()
        .zip(b)
        .zip(weights)
        .map(|((&a, &b), w)| {
            let share = w / total;
            let both = a * b;
            if both.is_finite() {
                share * both
            } else {
                let (small, large) = if a.abs() <= b.abs() { (a, b) } else { (b, a) };
                (share * large) * small
            }
        })
        .sum();
    let correction = 1.0 - sum_squares;
    if correction > 0.0 {
        product / correction
    } else {
        f64::NAN
    }
}

/// The correlation matrix of the symmetric `covariance`, None with a column
/// whose variance is not a positive finite number (0, infinite or NaN), and
/// 1 on the diagonal of the others. An entry divides the covariance by the
/// product of the two standard deviations, which lies between the two
/// variances: it neither overflows nor underflows when they do not, so the
/// matrix is the same, to rounding, in any units of each column. Rounding
/// can take that ratio past ±1: by a few units in the last place, or by more
/// when a variance is below the smallest normal number (2.2e-308) and has
/// fewer digits. Each entry is clamped to [-1, 1].
pub fn correlation(covariance: &[Vec<f64>]) -> Vec<Vec<Option<f64>>> {
    let deviations: Vec<Option<f64>> = (0..covariance.len())
        .map(|j| Some(covariance[j][j].sqrt()).filter(|d| d.is_finite() && *d > 0.0))
        .collect();
    covariance
        .iter()
        .enumerate()
        .map(|(j, row)| {
            row.iter()
                .enumerate()
                .map(|(k, &entry)| {
                    let (dj, dk) = (deviations[j]?, deviations[k]?);
                    Some(if j == k {
                        1.0
                    } else {
                        (entry / (dj * dk)).clamp(-1.0, 1.0)
                    })
                })
                .collect()
        })
        .collect()
}

/// Kish's effective sample size: `(Σ wᵢ)² / Σ wᵢ²`.
pub fn effective_size(weights: &[f64]) -> f64 {
    let total: f64 = weights.iter().sum();
    let squares: f64 = weights.iter().map(|w| w * w).sum();
    total * total / squares
}

/// The Monte Carlo error of the quantile at `level` of equally weighted
/// draws: an order-statistic interval `[x₍ₗ₎, x₍ᵤ₎]` that holds the quantile
/// of the distribution the draws come from with about 95 % probability.
///
/// The ranks are `n p ∓ 1.96 √(n p (1 − p))`, rounded outward and kept
/// between 1 and `n`, by the normal approximation of the binomial count of
/// draws below the quantile.
///
/// # Panics
///
/// Panics when `values` is empty or `level` is not in `[0, 1]`.
pub fn quantile_error(values: &[f64], level: f64) -> (f64, f64) {
    assert!(!values.is_empty(), "a quantile needs a value");
    assert!((0.0..=1.0).contains(&level), "a level is in [0, 1]");
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len() as f64;
    let centre = n * level;
    let half = 1.959_963_984_540_054 * (n * level * (1.0 - level)).sqrt();
    let rank = |r: f64| (r.clamp(1.0, n) as usize) - 1;
    (
        sorted[rank((centre - half).floor())],
        sorted[rank((centre + half).ceil())],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_normalize_to_one_when_one_is_positive() {
        assert_eq!(normalize(&[1.0, 3.0, 0.0]), Ok(vec![0.25, 0.75, 0.0]));
        assert_eq!(
            normalize(&[0.0, 0.0]),
            Err("No weight is positive: a summary needs a run of positive weight".to_string())
        );
        assert_eq!(
            normalize(&[1.0, -1.0]),
            Err("A weight is a finite number of at least 0, got -1".to_string())
        );
    }

    #[test]
    fn the_covariance_of_one_effective_member_is_not_a_number() {
        assert!(covariance(&[1.0, 5.0], &[2.0, 7.0], &[1.0, 0.0]).is_nan());
    }

    /// `n` values on a ridge, `0.5 + 0.1 sin(3i)`, and their image `1 − x`.
    fn ridge(n: usize) -> (Vec<f64>, Vec<f64>) {
        let x: Vec<f64> = (0..n).map(|i| 0.5 + 0.1 * (3.0 * i as f64).sin()).collect();
        let y = x.iter().map(|v| 1.0 - v).collect();
        (x, y)
    }

    #[test]
    fn a_series_of_one_value_has_a_covariance_of_zero() {
        // 0.1 and 0.05 are values whose weighted mean rounds; one member has
        // a negligible weight.
        let (x, _) = ridge(50);
        let equal = vec![0.02; 50];
        let mut unequal: Vec<f64> = (0..50).map(|i| 1.0 + i as f64).collect();
        unequal[7] = 1e-300;
        for weights in [&equal, &unequal] {
            for value in [0.1, 0.05] {
                let constant = vec![value; 50];
                assert_eq!(covariance(&constant, &constant, weights), 0.0);
                assert_eq!(covariance(&constant, &x, weights), 0.0);
            }
        }
    }

    #[test]
    fn the_covariance_is_the_same_in_either_order() {
        for n in [10, 50, 100] {
            let (x, y) = ridge(n);
            let weights = vec![1.0 / n as f64; n];
            assert_eq!(covariance(&x, &y, &weights), covariance(&y, &x, &weights));
            let matrix = covariance_matrix(&[x.clone(), y.clone()], &weights);
            assert_eq!(matrix[0][1], covariance(&x, &y, &weights));
            assert_eq!(matrix[1][0], matrix[0][1]);
        }
    }

    #[test]
    fn an_outlier_overflows_no_term_of_the_covariance() {
        // One of 1000 members at 2e154, whose square overflows: its variance
        // is 2e154² / 1000. With a weight of 0 it changes nothing.
        let mut outlier = vec![0.0; 1000];
        outlier[999] = 2e154;
        let variance = covariance(&outlier, &outlier, &[0.001; 1000]);
        assert!((variance / 4e305 - 1.0).abs() < 1e-12, "{variance}");

        let (x, _) = ridge(50);
        let mut weights = vec![0.02; 50];
        let with = [x.clone(), vec![2e154]].concat();
        weights.push(0.0);
        assert_eq!(
            covariance(&with, &with, &weights),
            covariance(&x, &x, &weights[..50])
        );
    }

    #[test]
    fn a_correlation_is_within_one_and_the_same_in_any_units() {
        // A column, its copy and its image on a ridge, whose correlations of
        // ±1 the rounding passes, and a column of no spread; then variances
        // that are not finite. The product of two variances underflows at
        // 1e-85 and overflows at 1e80.
        let (x, y) = ridge(50);
        let weights = vec![0.02; 50];
        let at = |scale: f64| {
            let columns: Vec<Vec<f64>> = [&x, &x, &y, &vec![0.5; 50]]
                .iter()
                .map(|column| column.iter().map(|v| scale * v).collect())
                .collect();
            let matrix: Vec<Vec<f64>> = columns
                .iter()
                .map(|a| columns.iter().map(|b| covariance(a, b, &weights)).collect())
                .collect();
            correlation(&matrix)
        };
        let first = at(1.0);

        for scale in [1.0, 1e-85, 1e80] {
            let found = at(scale);
            for j in 0..3 {
                assert_eq!(found[j][j], Some(1.0), "{scale}");
                for k in 0..3 {
                    let (r, expected) = (found[j][k].unwrap(), first[j][k].unwrap());
                    assert!(r.abs() <= 1.0 && close(r, expected), "{scale}: {r}");
                    assert_eq!(found[k][j], found[j][k]);
                }
                assert_eq!((found[3][j], found[j][3]), (None, None));
            }
            assert!(close(found[0][2].unwrap(), -1.0));
            assert_eq!(found[3][3], None);
        }
        for variance in [f64::NAN, f64::INFINITY] {
            let undefined = correlation(&[vec![variance, 0.0], vec![0.0, 1.0]]);
            assert_eq!(undefined, [[None, None], [None, Some(1.0)]]);
        }
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    #[test]
    fn the_error_of_a_median_brackets_it_by_its_order_statistics() {
        let values: Vec<f64> = (1..=100).map(f64::from).collect();
        // 50 ∓ 1.96 · 5 = 40.2 and 59.8, rounded outward.
        assert_eq!(quantile_error(&values, 0.5), (40.0, 60.0));
        assert_eq!(quantile_error(&values, 0.0), (1.0, 1.0));
    }

    #[test]
    fn a_quantile_level_is_between_zero_and_one() {
        assert_eq!(check_levels(&[0.0, 0.5, 1.0]), Ok(()));
        for level in [-0.1, 1.5, f64::NAN] {
            assert_eq!(
                check_levels(&[0.5, level]),
                Err(format!("A quantile level is between 0 and 1, got {level}"))
            );
        }
    }

    #[test]
    fn equal_weights_give_the_hazen_quantile() {
        // NumPy: percentile([1, 2, 4, 8], [10, 50, 80], method="hazen").
        let values = [4.0, 1.0, 8.0, 2.0];
        let q = quantiles(&values, &[0.25; 4], &[0.1, 0.5, 0.8]).unwrap();
        assert!(close(q[0], 1.0), "{q:?}");
        assert!(close(q[1], 3.0), "{q:?}");
        assert!(close(q[2], 6.8), "{q:?}");
    }

    #[test]
    fn a_weighted_median_interpolates_between_midpoints() {
        // Midpoints 1/8 and 5/8: the median is 3/4 of the way to 1.
        let q = quantiles(&[0.0, 1.0], &[0.25, 0.75], &[0.5]).unwrap();
        assert!(close(q[0], 0.75), "{q:?}");
    }

    #[test]
    fn a_weight_of_zero_removes_a_member() {
        let with_zero = quantiles(&[1.0, 100.0, 3.0], &[0.5, 0.0, 0.5], &[0.2, 0.5, 0.8]).unwrap();
        let without = quantiles(&[1.0, 3.0], &[0.5, 0.5], &[0.2, 0.5, 0.8]).unwrap();
        assert_eq!(with_zero, without);
    }

    #[test]
    fn the_scale_of_the_weights_does_not_matter() {
        let a = quantiles(&[1.0, 2.0, 5.0], &[1.0, 2.0, 1.0], &[0.3, 0.6]).unwrap();
        let b = quantiles(&[1.0, 2.0, 5.0], &[0.25, 0.5, 0.25], &[0.3, 0.6]).unwrap();
        assert!(close(a[0], b[0]) && close(a[1], b[1]));
    }

    #[test]
    fn equal_weights_give_the_sample_covariance() {
        let x = [1.0, 2.0, 4.0];
        let y = [2.0, 1.0, 0.0];
        // Means 7/3 and 1; Σ(x − x̄)(y − ȳ) = −3, over n − 1 = 2.
        assert!(close(covariance(&x, &y, &[1.0 / 3.0; 3]), -1.5));
    }

    #[test]
    fn the_covariance_does_not_depend_on_the_scale_of_the_weights() {
        let x = [1.0, 2.0, 4.0];
        let y = [2.0, 1.0, 0.0];
        assert!(close(covariance(&x, &y, &[3.0; 3]), -1.5));
    }

    #[test]
    fn kish_size_counts_equal_weights_and_shrinks_with_unequal_ones() {
        assert!(close(effective_size(&[0.25; 4]), 4.0));
        assert!(close(effective_size(&[2.0; 4]), 4.0));
        assert!(close(effective_size(&[0.5, 0.25, 0.25]), 1.0 / 0.375));
    }

    #[test]
    fn a_central_interval_splits_the_rest_of_its_level_in_two() {
        assert_eq!(interval_levels(0.5), [0.25, 0.75]);
        assert!(close(interval_levels(0.9)[0], 0.05));
        assert!(close(interval_levels(0.9)[1], 0.95));
    }

    #[test]
    fn a_summary_reads_its_extremes_over_positive_weights() {
        let values = [5.0, 1.0, 100.0, 3.0];
        let weights = [1.0, 1.0, 0.0, 2.0];
        let summary = summary(&values, &weights, [0.25, 0.75]).unwrap();
        let q = quantiles(&values, &weights, &[0.5, 0.25, 0.75]).unwrap();
        assert_eq!((summary.minimum, summary.maximum), (1.0, 5.0));
        assert_eq!(
            [summary.median, summary.lower, summary.upper],
            [q[0], q[1], q[2]]
        );
        assert!(close(summary.mean, 3.0));
    }

    #[test]
    fn log_weights_of_any_scale_normalize_to_one() {
        let weights = normalized_weights(&[1000.0, 1000.0 + 2f64.ln()]);
        assert!(close(weights[0], 1.0 / 3.0) && close(weights[1], 2.0 / 3.0));
    }
}
