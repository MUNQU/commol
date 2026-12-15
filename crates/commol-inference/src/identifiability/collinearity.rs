//! Collinearity analysis after Brun et al. (2001).
//!
//! From the scaled sensitivities `S`: the sensitivity measure of parameter
//! `j` is `δ_msqr_j = ‖S_·j‖ / √n`, and the collinearity index of a subset `K`
//! of parameters is `γ_K = 1 / √λ_min(S̃_Kᵀ S̃_K)`, where `S̃` has the columns
//! of `S` scaled to unit length. `γ_K = 1` when the columns are orthogonal,
//! and grows without bound as they approach linear dependence: a change of
//! one parameter of `K` is then undone by changes of the others. The subsets
//! whose index is below a threshold are the parameters that can be fitted
//! together.
//!
//! Over several points (the draws of a sample), each index is computed at
//! each point and summarized by its weighted median.
//!
//! The columns are those of the parameters that are not noise parameters: a
//! noise parameter of an observation model changes the likelihood and never
//! a prediction, so its zero column would make every subset that holds it
//! collinear.
//!
//! A parameter is poorly determined when no observation is sensitive to it
//! (its sensitivity measure is 0), or when a pair that holds it has an index
//! at or above the threshold; otherwise it is determined.

use commol_statistics::linear_algebra::{norm, singular};
use commol_statistics::statistics::quantiles;
use rayon::prelude::*;

use super::{PracticalVerdict, check_finite, differentiated_columns, skippable};
use crate::error::MethodError;
use crate::sensitivity::{Matrix, SensitivitySource};

/// The size up to which every subset is evaluated; a greedy search goes
/// above it.
const EXHAUSTIVE: usize = 6;

/// A subset of parameters and its collinearity index.
#[derive(Debug, Clone, PartialEq)]
pub struct Subset {
    /// The parameter indices in the problem, ascending.
    pub parameters: Vec<usize>,
    /// The weighted median of its index over the points.
    pub gamma: f64,
    /// The share of the weight of the points where its index is below the
    /// threshold.
    pub share_below: f64,
}

/// The verdict of one parameter and its causes.
#[derive(Debug, Clone, PartialEq)]
pub struct CollinearityVerdict {
    /// Poorly determined when it is insensitive or collinear with another
    /// parameter.
    pub verdict: PracticalVerdict,
    /// No observation is sensitive to it: its sensitivity measure is 0.
    pub insensitive: bool,
    /// The other parameters, by index in the problem, ascending, whose pair
    /// with it has an index at or above the threshold.
    pub collinear_with: Vec<usize>,
}

/// The result of [`collinearity`].
#[derive(Debug, Clone, PartialEq)]
pub struct Collinearity {
    /// The parameters differentiated, by index in the problem: every
    /// parameter that is not a noise parameter. `sensitivity`, `pair_gamma`
    /// and `verdicts` hold one entry per parameter differentiated, in this
    /// order; the others are left out.
    pub parameters: Vec<usize>,
    /// The weighted median of `δ_msqr` of each parameter differentiated.
    pub sensitivity: Vec<f64>,
    /// The weighted median of `γ` of each pair of parameters differentiated,
    /// `[j][k]`; 1 on the diagonal.
    pub pair_gamma: Vec<Vec<f64>>,
    /// The subset of lowest index of each size from 2 to the largest
    /// evaluated, by size.
    pub best_by_size: Vec<Subset>,
    /// The largest subsets whose index is below the threshold; single
    /// parameters when no pair is.
    pub admissible: Vec<Subset>,
    /// The verdict of each parameter differentiated.
    pub verdicts: Vec<CollinearityVerdict>,
    /// How many points were used.
    pub points: usize,
    /// Why each infeasible point was skipped.
    pub skipped: Vec<String>,
}

/// The collinearity index of the columns `subset` of the scaled
/// sensitivities `scaled`: infinite when a column is zero or the columns are
/// linearly dependent within rounding.
pub fn collinearity_index(scaled: &Matrix, subset: &[usize]) -> f64 {
    let rows = scaled.nrows();
    let mut normalized = Matrix::zeros(rows, subset.len());
    for (c, &j) in subset.iter().enumerate() {
        let column = scaled.column(j);
        let length = norm(column.as_slice());
        if length == 0.0 {
            return f64::INFINITY;
        }
        normalized.set_column(c, &(column / length));
    }
    index_of_normalized(&normalized)
}

fn index_of_normalized(normalized: &Matrix) -> f64 {
    let gram = normalized.transpose() * normalized;
    let eigenvalues = gram.symmetric_eigenvalues();
    if singular(&eigenvalues) {
        f64::INFINITY
    } else {
        1.0 / eigenvalues.min().sqrt()
    }
}

/// Brun's indices of `source` at `points`, with weights `weights`, for
/// subsets up to `max_subset_size` parameters, against `threshold`, over the
/// parameters that are not noise parameters.
///
/// # Errors
///
/// [`MethodError::Invalid`] when there is no point, the weights do not match
/// the points, `threshold` is outside its range
/// ([`crate::ranges::THRESHOLD`]), fewer than 2 parameters are not noise
/// parameters, or
/// `max_subset_size` is outside its range
/// ([`crate::ranges::MAX_SUBSET_SIZE`]) or above the number of parameters
/// that are not noise parameters; [`MethodError::NoFeasiblePoint`] when every
/// point is infeasible; [`MethodError::Sensitivity`] when the sensitivities
/// fail for another reason; [`MethodError::Failed`] when a prediction, a
/// scaled derivative or its estimated error at a point is not finite, also
/// one the indices do not read.
pub fn collinearity<S: SensitivitySource>(
    source: &S,
    points: &[Vec<f64>],
    weights: &[f64],
    max_subset_size: usize,
    threshold: f64,
) -> Result<Collinearity, MethodError> {
    crate::ranges::THRESHOLD
        .check(threshold)
        .map_err(MethodError::Invalid)?;
    if points.is_empty() || points.len() != weights.len() {
        return Err(MethodError::Invalid(format!(
            "Collinearity needs one weight per point, got {} points and {} weights",
            points.len(),
            weights.len()
        )));
    }
    let parameters = source.parameters();
    let differentiated = differentiated_columns(parameters, "Collinearity")?;
    let count = differentiated.len();
    if count < 2 {
        return Err(MethodError::Invalid(format!(
            "Collinearity needs at least 2 parameters that are not noise parameters, got {count}"
        )));
    }
    crate::ranges::MAX_SUBSET_SIZE
        .at_most(count)
        .check(max_subset_size)
        .map_err(|message| {
            MethodError::Invalid(if count < parameters.len() {
                format!(
                    "{message}: {count} of the {} parameters are not noise parameters",
                    parameters.len()
                )
            } else {
                message
            })
        })?;
    let mut columns: Vec<Matrix> = Vec::new();
    let mut used_weights = Vec::new();
    let mut sensitivity_draws: Vec<Vec<f64>> = vec![Vec::new(); count];
    let mut skipped = Vec::new();
    for (values, &weight) in points.iter().zip(weights) {
        let scaled = match source.scaled_jacobian(values, &differentiated) {
            Ok(sensitivities) => {
                check_finite(source, &sensitivities, values, &differentiated)?;
                sensitivities.jacobian
            }
            Err(error) if skippable(&error) => {
                skipped.push(error.to_string());
                continue;
            }
            Err(error) => return Err(MethodError::Sensitivity(error)),
        };
        let rows = scaled.nrows() as f64;
        for (j, draws) in sensitivity_draws.iter_mut().enumerate() {
            draws.push(norm(scaled.column(j).as_slice()) / rows.sqrt());
        }
        columns.push(scaled);
        used_weights.push(weight);
    }
    if columns.is_empty() {
        return Err(MethodError::NoFeasiblePoint {
            points: points.len(),
            reasons: skipped,
        });
    }
    let total: f64 = used_weights.iter().sum();
    let used_weights: Vec<f64> = used_weights.iter().map(|w| w / total).collect();
    let median = |values: &[f64]| {
        quantiles(values, &used_weights, &[0.5])
            .expect("the norms of a finite Jacobian are numbers")[0]
    };
    let subset = |parameters: Vec<usize>| {
        let gammas: Vec<f64> = columns
            .iter()
            .map(|scaled| collinearity_index(scaled, &parameters))
            .collect();
        let share_below = gammas
            .iter()
            .zip(&used_weights)
            .filter(|(gamma, _)| **gamma < threshold)
            .map(|(_, w)| w)
            .sum();
        Subset {
            gamma: median(&gammas),
            share_below,
            parameters,
        }
    };

    let sensitivity: Vec<f64> = sensitivity_draws
        .iter()
        .map(|draws| median(draws))
        .collect();
    let mut pair_gamma = vec![vec![1.0; count]; count];
    let mut best_by_size: Vec<Subset> = Vec::new();
    let mut admissible: Vec<Subset> = (0..count)
        .map(|j| subset(vec![j]))
        .filter(|single| single.gamma < threshold)
        .collect();
    for size in 2..=max_subset_size.min(EXHAUSTIVE) {
        let evaluated: Vec<Subset> = combinations(count, size)
            .into_par_iter()
            .map(subset)
            .collect();
        if size == 2 {
            for pair in &evaluated {
                let (a, b) = (pair.parameters[0], pair.parameters[1]);
                pair_gamma[a][b] = pair.gamma;
                pair_gamma[b][a] = pair.gamma;
            }
        }
        let below: Vec<Subset> = evaluated
            .iter()
            .filter(|s| s.gamma < threshold)
            .cloned()
            .collect();
        if !below.is_empty() {
            admissible = below;
        }
        best_by_size.extend(lowest(evaluated));
    }
    while best_by_size
        .last()
        .is_some_and(|best| best.parameters.len() < max_subset_size)
    {
        let previous = best_by_size
            .last()
            .expect("checked above")
            .parameters
            .clone();
        let next = (0..count)
            .filter(|j| !previous.contains(j))
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|j| {
                let mut parameters = previous.clone();
                parameters.push(j);
                parameters.sort_unstable();
                subset(parameters)
            })
            .collect::<Vec<_>>();
        let Some(best) = lowest(next) else { break };
        if best.gamma < threshold {
            admissible = vec![best.clone()];
        }
        best_by_size.push(best);
    }
    let in_problem = |subsets: Vec<Subset>| -> Vec<Subset> {
        subsets
            .into_iter()
            .map(|subset| Subset {
                parameters: subset
                    .parameters
                    .iter()
                    .map(|&j| differentiated[j])
                    .collect(),
                ..subset
            })
            .collect()
    };
    let best_by_size = in_problem(best_by_size);
    let admissible = in_problem(admissible);
    let verdicts = verdicts(&sensitivity, &pair_gamma, threshold)
        .into_iter()
        .map(|verdict| CollinearityVerdict {
            collinear_with: verdict
                .collinear_with
                .iter()
                .map(|&k| differentiated[k])
                .collect(),
            ..verdict
        })
        .collect();
    Ok(Collinearity {
        parameters: differentiated,
        sensitivity,
        pair_gamma,
        best_by_size,
        admissible,
        verdicts,
        points: columns.len(),
        skipped,
    })
}

/// The verdict of each parameter from its sensitivity measure and the
/// indices of its pairs.
fn verdicts(
    sensitivity: &[f64],
    pair_gamma: &[Vec<f64>],
    threshold: f64,
) -> Vec<CollinearityVerdict> {
    sensitivity
        .iter()
        .zip(pair_gamma)
        .enumerate()
        .map(|(j, (&measure, row))| {
            let insensitive = measure == 0.0;
            let collinear_with: Vec<usize> = row
                .iter()
                .enumerate()
                .filter(|&(k, &gamma)| k != j && gamma >= threshold)
                .map(|(k, _)| k)
                .collect();
            CollinearityVerdict {
                verdict: PracticalVerdict::of(insensitive || !collinear_with.is_empty()),
                insensitive,
                collinear_with,
            }
        })
        .collect()
}

/// The subset of lowest index, the first on a tie.
fn lowest(subsets: Vec<Subset>) -> Option<Subset> {
    subsets
        .into_iter()
        .reduce(|best, s| if s.gamma < best.gamma { s } else { best })
}

/// Every subset of `size` of `0..count`, in lexicographic order.
fn combinations(count: usize, size: usize) -> Vec<Vec<usize>> {
    let mut all = Vec::new();
    debug_assert!(size <= count, "the caller checks the size of a subset");
    let mut current: Vec<usize> = (0..size).collect();
    loop {
        all.push(current.clone());
        let Some(i) = (0..size).rev().find(|&i| current[i] < count - size + i) else {
            return all;
        };
        current[i] += 1;
        for k in i + 1..size {
            current[k] = current[k - 1] + 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_subset_of_a_size_is_listed_once() {
        assert_eq!(
            combinations(4, 2),
            [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]
        );
        assert_eq!(combinations(3, 3), [[0, 1, 2]]);
    }
}
