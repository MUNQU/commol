//! The delta method: the band of every output that a local approximation
//! gives by linearizing the model at the fit, with no run of its draws.
//!
//! With `J_u = J_θ · D` the Jacobian of an output at a position on the
//! unbounded scale, its variance is `J_u Σ J_uᵀ`; the band is the prediction
//! at the fit plus and minus the quantile of a normal, or of a Student t, times
//! its standard deviation. The Student t of a sandwich has the degrees of
//! freedom of the direction `J_u` in the blocks of the sandwich
//! ([`BlockShares::degrees_of_freedom`]), so each output at each position has
//! its own. It has the layout of every band ([`Band`]): the prediction at the
//! fit is the mean and the median, as the normal and the Student t are
//! symmetric.

use commol_calibration::{CalibrationProblem, ObservedDataPoint};
use commol_core::{CONFIDENCE_LEVEL, SimulationEngine};
use commol_statistics::statistics::interval_levels;

use super::approximation::{CurvatureKind, curvature_at};
use super::shares::BlockShares;
use crate::error::MethodError;
use crate::predictive::Band;
use crate::resampling::BlockScheme;
use crate::sensitivity::{
    DERIVATIVE, Entry, FiniteDifferences, Matrix, NotFinite, Noun, Reading, SensitivityError,
    SensitivitySource,
};
use crate::transform::Transform;
use commol_statistics::special::{normal_quantile, student_t_quantile};

/// The linearized band of every output at some positions.
#[derive(Debug, Clone, PartialEq)]
pub struct DeltaBand {
    /// The output names, one per column of each table of the band.
    pub outputs: Vec<String>,
    /// The band, `[position][output]`: the prediction at the fit as the mean
    /// and the median, and the ends of the central interval.
    pub band: Band,
}

/// The band of `confidence_level` of every output of `problem` at
/// `positions`, linearized at `fit`, the value of each parameter by name,
/// for a normal of `covariance` on the unbounded scale, or, with the
/// `block_length` of a sandwich, a Student t whose degrees of freedom each
/// output at each position reads from the Gauss–Newton curvature of the blocks
/// at `fit` ([`BlockShares::degrees_of_freedom`]). The rows and the columns of
/// `covariance` are the parameters `names`, which are those of the problem, in
/// its order. The standard deviation is finite when it is below the largest
/// number; an end of the band beyond the largest number is infinite, and not
/// refused.
///
/// # Errors
///
/// [`MethodError::Invalid`] when `names` are not the parameters of the
/// problem, the fit has no value of one, the covariance has not one row and
/// one column per parameter, the confidence level is not strictly between 0
/// and 1, a position is one the engine rejects, or the engine is
/// stochastic, or the covariance is not finite; [`MethodError::Failed`] when
/// the derivatives fail or an output at a position, or its derivative on the
/// scale of the parameter or on the unbounded scale, is not finite; with a
/// `block_length`, as [`curvature_at`], [`BlockScheme::new`] and
/// [`BlockShares::new`].
pub fn delta_band<E>(
    problem: &CalibrationProblem<E>,
    names: &[String],
    fit: &[(String, f64)],
    covariance: &[Vec<f64>],
    block_length: Option<usize>,
    positions: &[f64],
    confidence_level: f64,
) -> Result<DeltaBand, MethodError>
where
    E: SimulationEngine + Send + Sync,
{
    let parameters = problem.parameter_names();
    if names != parameters.as_slice() {
        return Err(MethodError::Invalid(format!(
            "The result has the parameters {names:?}; the problem has {parameters:?}"
        )));
    }
    let fit = parameters
        .iter()
        .map(|name| {
            fit.iter()
                .find(|(given, _)| given == name)
                .map(|(_, value)| *value)
                .ok_or_else(|| MethodError::Invalid(format!("The fit has no value of '{name}'")))
        })
        .collect::<Result<Vec<f64>, _>>()?;
    let p = parameters.len();
    if covariance.len() != p || covariance.iter().any(|row| row.len() != p) {
        return Err(MethodError::Invalid(format!(
            "The covariance needs {p} rows of {p} values, one per parameter"
        )));
    }
    let covariance = Matrix::from_fn(p, p, |j, k| covariance[j][k]);
    if let Some((j, k)) = (0..p)
        .flat_map(|j| (0..p).map(move |k| (j, k)))
        .find(|&(j, k)| !covariance[(j, k)].is_finite())
    {
        return Err(MethodError::Invalid(format!(
            "The covariance has the entry {} for ('{}', '{}'): a band needs a finite \
             covariance",
            covariance[(j, k)],
            parameters[j],
            parameters[k]
        )));
    }
    let fit = fit.as_slice();
    CONFIDENCE_LEVEL
        .check(confidence_level)
        .map_err(MethodError::Invalid)?;
    let upper_level = interval_levels(confidence_level)[1];
    let outputs = problem.forward().base_engine().output_names();
    let observations: Vec<ObservedDataPoint> = outputs
        .iter()
        .flat_map(|output| {
            positions
                .iter()
                .map(move |&at| ObservedDataPoint::new(at, output.clone(), 0.0))
        })
        .collect();
    // A position the engine rejects is the caller's.
    let source =
        FiniteDifferences::of_observations(problem, observations).map_err(|error| match error {
            SensitivityError::Failed(message) => MethodError::Invalid(message),
            error => MethodError::Sensitivity(error),
        })?;
    let sensitivities = source.jacobian(fit).map_err(MethodError::Sensitivity)?;
    let refuse = |entry: NotFinite, derivative: Noun| {
        let reading = Reading {
            source: "the band at the fit",
            row: "output",
            derivative,
        };
        MethodError::Failed(
            entry.message(&reading, source.observed_data(), |j| parameters[j].as_str()),
        )
    };
    if let Some(entry) = sensitivities.first_not_finite() {
        return Err(refuse(entry, DERIVATIVE));
    }
    let derivatives = Transform::new(&problem.parameter_bounds()).derivatives(fit);
    let rows = sensitivities.jacobian.nrows();
    let gradients = Matrix::from_fn(rows, p, |row, j| {
        sensitivities.jacobian[(row, j)] * derivatives[j]
    });
    if let Some((row, j)) = (0..rows)
        .flat_map(|row| (0..p).map(move |j| (row, j)))
        .find(|&(row, j)| !gradients[(row, j)].is_finite())
    {
        let entry = NotFinite {
            observation: row,
            part: None,
            entry: Entry::Derivative(j),
            value: gradients[(row, j)],
        };
        return Err(refuse(entry, UNBOUNDED_DERIVATIVE));
    }
    let spread = match block_length {
        Some(length) => {
            let curvature = curvature_at(problem, fit, CurvatureKind::GaussNewton)?;
            let blocks = BlockScheme::new(problem.observed_data(), length)?;
            let shares = BlockShares::new(&curvature, &blocks)?;
            Some((curvature.scales().to_vec(), shares))
        }
        None => None,
    };
    let normal = normal_quantile(upper_level);
    let table = vec![vec![0.0; outputs.len()]; positions.len()];
    let mut band = Band {
        mean: table.clone(),
        median: table.clone(),
        lower: table.clone(),
        upper: table,
    };
    for o in 0..outputs.len() {
        for t in 0..positions.len() {
            let row = o * positions.len() + t;
            let gradient: Vec<f64> = (0..p).map(|j| gradients[(row, j)]).collect();
            let quantile = match &spread {
                Some((scales, shares)) => student_t_quantile(
                    upper_level,
                    shares.degrees_of_freedom(&in_units(&gradient, scales)),
                ),
                None => normal,
            };
            let half = quantile * standard_deviation(&gradient, &covariance);
            let prediction = sensitivities.predictions[row];
            band.mean[t][o] = prediction;
            band.median[t][o] = prediction;
            band.lower[t][o] = prediction - half;
            band.upper[t][o] = prediction + half;
        }
    }
    Ok(DeltaBand { outputs, band })
}

/// A derivative on the unbounded scale, `J · dθ/du`.
const UNBOUNDED_DERIVATIVE: Noun = Noun {
    singular: "derivative on the unbounded scale",
    plural: "derivatives on the unbounded scale",
};

/// The standard deviation `√(g Σ gᵀ)` of the finite gradient `gradient` for
/// the finite covariance `covariance`, in the units of each parameter: with
/// `k_j` half the exponent of `Σ_jj`, rounded down, `u_j = g_j · 2^k_j` and
/// `Σ'_jk = Σ_jk · 2^−(k_j + k_k)`, whose diagonal is between 1/2 and 2,
/// read by exponents and divided by the power of two of the largest `u_j`, so
/// that no product leaves the range of a number and none underflows against
/// the largest. A parameter of `g_j = 0` or `Σ_jj = 0` adds nothing. It is
/// infinite only when the deviation is above the largest number.
fn standard_deviation(gradient: &[f64], covariance: &Matrix) -> f64 {
    let kept: Vec<usize> = (0..gradient.len())
        .filter(|&j| gradient[j] != 0.0 && covariance[(j, j)] != 0.0)
        .collect();
    let halves: Vec<i32> = kept
        .iter()
        .map(|&j| libm::frexp(covariance[(j, j)]).1.div_euclid(2))
        .collect();
    let units: Vec<(f64, i32)> = kept
        .iter()
        .zip(&halves)
        .map(|(&j, &half)| {
            let (fraction, exponent) = libm::frexp(gradient[j]);
            (fraction, exponent + half)
        })
        .collect();
    let Some(largest) = units.iter().map(|&(_, exponent)| exponent).max() else {
        return 0.0;
    };
    let scaled: Vec<f64> = units
        .iter()
        .map(|&(fraction, exponent)| libm::ldexp(fraction, exponent - largest))
        .collect();
    let mut variance = 0.0;
    for (a, &j) in kept.iter().enumerate() {
        for (b, &k) in kept.iter().enumerate() {
            let entry = libm::ldexp(covariance[(j, k)], -halves[a] - halves[b]);
            variance += scaled[a] * entry * scaled[b];
        }
    }
    assert!(
        !variance.is_nan(),
        "a variance of a finite gradient and covariance is a number"
    );
    // Rounding can leave a variance of a direction of no variance below 0.
    libm::ldexp(variance.max(0.0).sqrt(), largest)
}

/// The direction of the gradient `gradient` on the unbounded scale in the
/// units of a curvature of `scales`, `g_j / s_j`, times a power of two that
/// brings its largest entry to between 1/2 and 1, read by exponents so that no
/// quotient leaves the range of a number: the degrees of freedom of a
/// direction do not depend on its size.
fn in_units(gradient: &[f64], scales: &[f64]) -> Vec<f64> {
    let parts: Vec<(f64, i32)> = gradient
        .iter()
        .zip(scales)
        .map(|(&entry, &scale)| {
            let (entry, entry_exponent) = libm::frexp(entry);
            let (scale, scale_exponent) = libm::frexp(scale);
            let (fraction, exponent) = libm::frexp(entry / scale);
            (fraction, exponent + entry_exponent - scale_exponent)
        })
        .collect();
    let largest = parts
        .iter()
        .filter(|(fraction, _)| *fraction != 0.0)
        .map(|&(_, exponent)| exponent)
        .max()
        .unwrap_or(0);
    parts
        .into_iter()
        .map(|(fraction, exponent)| libm::ldexp(fraction, exponent - largest))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_covariance_of_rows_far_apart_in_scale_keeps_its_small_variance() {
        // g = (0, 10¹⁵⁰) and Σ = diag(10³⁰⁰, 10⁻³⁰): the deviation is
        // 10¹⁵⁰ · 10⁻¹⁵, far below the scale of Σ.
        let covariance = Matrix::from_row_slice(2, 2, &[1e300, 0.0, 0.0, 1e-30]);

        let deviation = standard_deviation(&[0.0, 1e150], &covariance);

        assert!((deviation / 1e135 - 1.0).abs() < 1e-12, "{deviation}");
    }

    #[test]
    fn a_deviation_of_no_direction_is_zero() {
        let covariance = Matrix::from_row_slice(2, 2, &[0.0, 0.0, 0.0, 1.0]);

        assert_eq!(standard_deviation(&[1.0, 0.0], &covariance), 0.0);
    }

    #[test]
    fn a_deviation_above_the_largest_number_is_infinite() {
        let covariance = Matrix::from_element(1, 1, 1e300);

        assert_eq!(standard_deviation(&[1e300], &covariance), f64::INFINITY);
    }
}
