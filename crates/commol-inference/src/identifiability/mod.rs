//! Which parameters the model and the data determine.
//!
//! | Module | Answers |
//! |---|---|
//! | [`structural`] | The numerical rank of the scaled sensitivities at random points, and the combinations a rank deficit leaves |
//! | [`collinearity`](mod@collinearity) | Brun's sensitivity measures and collinearity indices |
//! | [`sample`] | What a parameter sample learned against its reference: contraction, correlations, modes, masses at each side, bounds that set a side, overlap and directions |
//! | [`starts`] | The parameters that differ between starts of equal loss |
//!
//! Every analysis reads derivatives only through a
//! [`SensitivitySource`].

pub mod collinearity;
pub mod sample;
pub mod starts;
pub mod structural;

pub use collinearity::{
    Collinearity, CollinearityVerdict, Subset, collinearity, collinearity_index,
};
pub use sample::{
    Direction, FEW_DRAWS_PER_PARAMETER, SampleIdentifiability, SampleSize, SampleVerdict,
    sample_identifiability,
};
pub use starts::{StartsIdentifiability, starts_identifiability};
pub use structural::{
    Combination, PointRank, StructuralAnalysis, StructuralVerdict, Tightening, TighterRank,
    structural_rank,
};

use commol_calibration::{CalibrationParameter, CalibrationParameterType};

use crate::error::MethodError;
use crate::sensitivity::{
    Reading, SCALED_DERIVATIVE, Sensitivities, SensitivityError, SensitivitySource,
};

/// What the data say about a parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PracticalVerdict {
    /// The data determine it.
    Determined,
    /// The data leave it poorly determined.
    PoorlyDetermined,
}

impl PracticalVerdict {
    /// The verdict `PoorlyDetermined` when `poorly` holds, else `Determined`.
    fn of(poorly: bool) -> Self {
        if poorly {
            Self::PoorlyDetermined
        } else {
            Self::Determined
        }
    }

    /// The name of the verdict: `"determined"` or `"poorly_determined"`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Determined => "determined",
            Self::PoorlyDetermined => "poorly_determined",
        }
    }
}

/// Whether a failure of the sensitivities is a point to skip.
fn skippable(error: &SensitivityError) -> bool {
    matches!(
        error,
        SensitivityError::Infeasible { .. } | SensitivityError::InfeasiblePoint(_)
    )
}

/// The parameters a method that differentiates the predictions reads, by
/// index: every parameter that is not a noise parameter. A noise parameter of
/// an observation model changes the likelihood and never a prediction, so
/// its column of the sensitivities is zero.
///
/// # Errors
///
/// [`MethodError::Invalid`] when every parameter is a noise parameter.
fn differentiated_columns(
    parameters: &[CalibrationParameter],
    method: &str,
) -> Result<Vec<usize>, MethodError> {
    let differentiated: Vec<usize> = parameters
        .iter()
        .enumerate()
        .filter(|(_, parameter)| parameter.parameter_type != CalibrationParameterType::Noise)
        .map(|(j, _)| j)
        .collect();
    if differentiated.is_empty() {
        return Err(MethodError::Invalid(format!(
            "{method} has no parameter to differentiate: every calibrated parameter is a \
             noise parameter of an observation model, which no prediction reads"
        )));
    }
    Ok(differentiated)
}

/// Refuse a prediction, a derivative or an estimated error of the scaled
/// sensitivities `sensitivities` of `source` at `values`, of the parameters
/// `columns`, that is not finite ([`Sensitivities::first_not_finite`], then
/// [`Sensitivities::first_error_not_finite`]), whether the method reads it or
/// not: a rank, an index or a verdict from it would read an overflow as a
/// property of the model.
///
/// # Errors
///
/// [`MethodError::Failed`] that names the point, the observation, its part
/// and, for a derivative or an error, the parameter.
fn check_finite<S: SensitivitySource>(
    source: &S,
    sensitivities: &Sensitivities,
    values: &[f64],
    columns: &[usize],
) -> Result<(), MethodError> {
    let Some(entry) = sensitivities
        .first_not_finite()
        .or_else(|| sensitivities.first_error_not_finite())
    else {
        return Ok(());
    };
    let parameters = source.parameters();
    let at = format!("the runs at {}", point(parameters, values));
    let reading = Reading {
        source: &at,
        row: "observation",
        derivative: SCALED_DERIVATIVE,
    };
    Err(MethodError::Failed(entry.message(
        &reading,
        source.observed_data(),
        |j| parameters[columns[j]].id.as_str(),
    )))
}

/// The point of `values`: `the point (k1 = 0.5, k2 = 3)`.
fn point(parameters: &[CalibrationParameter], values: &[f64]) -> String {
    let named: Vec<String> = parameters
        .iter()
        .zip(values)
        .map(|(parameter, value)| format!("{} = {value}", parameter.id))
        .collect();
    format!("the point ({})", named.join(", "))
}
