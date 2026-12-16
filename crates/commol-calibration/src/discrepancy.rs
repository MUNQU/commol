//! The discrepancy: how far predicted observations are from the observed
//! ones.
//!
//! It is a loss of the residuals or the negative log-likelihood of
//! observation models, one or the other. It holds the observed values, their
//! weights, the per-series normalization of a loss, and the summary of the
//! replicates of a stochastic engine. It never runs an engine.

use crate::feasibility::EvaluationError;
use crate::likelihood::{Likelihood, ObservationModel, TermDerivatives, unnamed_noise};
use crate::series::SeriesIndex;
use crate::types::{
    CalibrationParameter, CalibrationParameterType, LossConfig, ObservedDataPoint,
    ReplicateSummary, Squares,
};

/// Why the mean absolute error has no curvature, and what to use instead.
const NO_CURVATURE_OF_MAE: &str = "loss_function=\"mae\" has no curvature: the sandwich of the \
    absolute error needs a density of the residuals at 0 and a bandwidth. Use a bootstrap \
    (BayesianBootstrap, ResidualBootstrap or WildBootstrap)";

/// What a problem compares predictions with data by: a loss, or one
/// observation model per series label.
#[derive(Debug, Clone, PartialEq)]
pub enum DiscrepancyConfig {
    /// A loss of the residuals.
    Loss(LossConfig),
    /// The negative log-likelihood of an observation model per series.
    Likelihood(Vec<(String, ObservationModel)>),
}

impl From<LossConfig> for DiscrepancyConfig {
    fn from(loss: LossConfig) -> Self {
        Self::Loss(loss)
    }
}

/// Why a discrepancy has no derivatives of its terms at a point.
#[derive(Debug, Clone, PartialEq)]
pub enum TermError {
    /// The discrepancy has no curvature there, in words.
    NoCurvature(String),
    /// The mean of this observation lies outside its observation model.
    MeanOutside(usize),
    /// The value of this observation has no probability at its mean, so its
    /// score is not finite: the point is outside the support of its model.
    NoProbability(usize),
    /// The score of this observation is not finite at a mean next to the
    /// edge of the means its model allows, where its value keeps a
    /// probability.
    ScoreAtEdge(usize),
    /// The model of an observation could not be read there; the message
    /// says why, as an exact sum that does not end
    /// ([`crate::UnendedSum`]).
    Failed(String),
}

/// Why a problem has no derivatives of its terms at a point, in words, by
/// the kind of a method error: the input does not fit, or the computation
/// failed ([`crate::CalibrationProblem::term_derivatives`]).
#[derive(Debug, Clone, PartialEq)]
pub enum DerivativesError {
    /// The discrepancy has no derivatives there: a loss with no curvature,
    /// a mean outside its observation model, or a score that is not finite.
    Invalid(String),
    /// The model of an observation could not be read there.
    Failed(String),
}

impl std::fmt::Display for DerivativesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(message) | Self::Failed(message) => f.write_str(message),
        }
    }
}

/// The measure of a discrepancy.
#[derive(Debug, Clone)]
enum Measure {
    Loss(LossConfig),
    Likelihood(Likelihood),
}

/// The loss, or the negative log-likelihood, of predicted observations
/// against the observed ones.
#[derive(Debug, Clone)]
pub struct Discrepancy {
    measure: Measure,
    observed: Vec<f64>,
    weights: Vec<f64>,
    labels: Vec<String>,
    normalized: bool,
    normalization: Vec<f64>,
    summary: Option<ReplicateSummary>,
}

impl Discrepancy {
    /// The discrepancy of `observed_data` under `config`, whose observation
    /// models name `parameters`, with no normalization and one run per
    /// evaluation.
    ///
    /// # Errors
    ///
    /// Returns a message when the observation models do not fit the
    /// observations or the parameters ([`Likelihood::new`]), or a loss comes
    /// with a noise parameter.
    pub fn new(
        config: DiscrepancyConfig,
        observed_data: &[ObservedDataPoint],
        parameters: &[CalibrationParameter],
    ) -> Result<Self, String> {
        let measure = match config {
            DiscrepancyConfig::Loss(loss) => {
                if let Some(noise) = parameters
                    .iter()
                    .find(|p| p.parameter_type == CalibrationParameterType::Noise)
                {
                    return Err(unnamed_noise(&noise.id));
                }
                Measure::Loss(loss)
            }
            DiscrepancyConfig::Likelihood(models) => {
                Measure::Likelihood(Likelihood::new(&models, observed_data, parameters)?)
            }
        };
        Ok(Self::of_measure(measure, observed_data))
    }

    fn of_measure(measure: Measure, observed_data: &[ObservedDataPoint]) -> Self {
        Self {
            measure,
            observed: observed_data.iter().map(|obs| obs.value).collect(),
            weights: observed_data.iter().map(|obs| obs.weight).collect(),
            labels: observed_data.iter().map(|obs| obs.label.clone()).collect(),
            normalized: false,
            normalization: vec![1.0; observed_data.len()],
            summary: None,
        }
    }

    /// The discrepancy of other observed values and weights, built as this
    /// one was built: the same loss or models, normalization setting and
    /// summary. The normalization factors come from the new values.
    ///
    /// # Errors
    ///
    /// Returns a message that names the observation when a new value lies
    /// outside the support of its observation model.
    pub(crate) fn with_data(&self, observed_data: &[ObservedDataPoint]) -> Result<Self, String> {
        let measure = match &self.measure {
            Measure::Loss(loss) => Measure::Loss(*loss),
            Measure::Likelihood(likelihood) => {
                Measure::Likelihood(likelihood.with_data(observed_data)?)
            }
        };
        let mut discrepancy = Self::of_measure(measure, observed_data);
        discrepancy.normalized = self.normalized;
        if self.normalized {
            discrepancy.normalization =
                observation_normalization(&discrepancy.labels, &discrepancy.observed);
        }
        discrepancy.summary = self.summary;
        Ok(discrepancy)
    }

    /// Enable or disable per-series normalization
    /// ([`observation_normalization`]).
    ///
    /// # Errors
    ///
    /// Returns a message when it is enabled with observation models, which
    /// set the scale of each series themselves.
    pub(crate) fn set_normalization(&mut self, enabled: bool) -> Result<(), String> {
        check_normalization(enabled, self.likelihood().is_some())?;
        self.normalized = enabled;
        self.normalization = if enabled {
            observation_normalization(&self.labels, &self.observed)
        } else {
            vec![1.0; self.observed.len()]
        };
        Ok(())
    }

    /// Compare the observations with this summary of the replicates; `None`
    /// compares them with the one run of a deterministic engine.
    ///
    /// # Errors
    ///
    /// Returns a message when a summary comes with observation models: a
    /// stochastic engine needs a loss.
    pub(crate) fn set_summary(&mut self, summary: Option<ReplicateSummary>) -> Result<(), String> {
        if summary.is_some() && self.likelihood().is_some() {
            return Err(
                "A stochastic engine needs a loss: the likelihood of a summary of its \
                 replicates ignores the noise of the process, so observation models \
                 need a deterministic engine"
                    .to_string(),
            );
        }
        self.summary = summary;
        Ok(())
    }

    /// The summary of the replicates that a loss compares with the
    /// observations; `None` for the one run of a deterministic engine.
    pub fn summary(&self) -> Option<ReplicateSummary> {
        self.summary
    }

    /// The factor each residual is multiplied by: `1 / rms` of its series
    /// when normalization is enabled, otherwise 1.
    pub fn normalization(&self) -> &[f64] {
        &self.normalization
    }

    /// The loss, or `None` for observation models.
    pub fn loss(&self) -> Option<LossConfig> {
        match &self.measure {
            Measure::Loss(loss) => Some(*loss),
            Measure::Likelihood(_) => None,
        }
    }

    /// The likelihood of the observation models, or `None` for a loss.
    pub fn likelihood(&self) -> Option<&Likelihood> {
        match &self.measure {
            Measure::Loss(_) => None,
            Measure::Likelihood(likelihood) => Some(likelihood),
        }
    }

    /// The observed values, one per observation.
    pub fn observed(&self) -> &[f64] {
        &self.observed
    }

    /// The weight of each observation.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The discrepancy of the predictions of one run, one value per
    /// observation, and of the means of their parts, observation after
    /// observation ([`crate::Workspace::parts`]), at the parameter `values`,
    /// whatever the summary of the replicates: the loss of the predictions
    /// with the weights and the normalization, or the negative
    /// log-likelihood of the parts.
    ///
    /// # Errors
    ///
    /// As [`crate::Likelihood::pointwise`]: [`crate::Violation::MeanOutsideModel`]
    /// when the mean of a part lies outside the means its observation model
    /// allows, a failure when an exact sum does not end.
    pub fn of_run(
        &self,
        values: &[f64],
        predictions: &[f64],
        parts: &[f64],
    ) -> Result<f64, EvaluationError> {
        match &self.measure {
            Measure::Loss(loss) => Ok(loss.aggregate(self.residuals(predictions))),
            Measure::Likelihood(likelihood) => likelihood
                .log_likelihood(values, parts)
                .map(|log_likelihood| -log_likelihood),
        }
    }

    /// The discrepancy of `predictions`, which hold one value per
    /// observation and replicate, replicate after replicate, and of the
    /// means of their `parts`, at the parameter `values`. The predictions
    /// are reordered.
    ///
    /// # Errors
    ///
    /// As [`Self::of_run`].
    pub fn of(
        &self,
        values: &[f64],
        predictions: &mut [f64],
        parts: &[f64],
    ) -> Result<f64, EvaluationError> {
        let n = self.observed.len();
        match (self.summary, &self.measure) {
            (Some(summary), Measure::Loss(loss)) => {
                let replicates = predictions.len() / n.max(1);
                let mut per_observation: Vec<Vec<f64>> = (0..n)
                    .map(|i| (0..replicates).map(|r| predictions[r * n + i]).collect())
                    .collect();
                Ok(loss.replicate_loss(
                    summary,
                    self.observed
                        .iter()
                        .zip(per_observation.iter_mut())
                        .zip(&self.weights)
                        .zip(&self.normalization)
                        .map(|(((&observed, values), &weight), &normalization)| {
                            (observed, values.as_mut_slice(), weight, normalization)
                        }),
                ))
            }
            _ => self.of_run(values, predictions, parts),
        }
    }

    /// Refuse a discrepancy with no curvature at any predictions: the mean
    /// absolute error.
    ///
    /// # Errors
    ///
    /// The message that says what to use instead.
    pub fn check_curvature(&self) -> Result<(), String> {
        match self.loss() {
            Some(LossConfig::MeanAbsoluteError) => Err(NO_CURVATURE_OF_MAE.to_string()),
            _ => Ok(()),
        }
    }

    /// The derivatives of each observation's term of the discrepancy of one
    /// run, at the parameter `values`, the means `predictions` and the means
    /// of their `parts`, with respect to its arguments ([`TermDerivatives`]):
    /// a loss reads the predictions, observation models the parts.
    ///
    /// | Discrepancy | Gradient | Curvature |
    /// |---|---|---|
    /// | `SumSquaredError` | `−2 w n² r` | `2 w n²` |
    /// | `RootMeanSquaredError` | `−2 w n² r · c` | `2 w n² · c`, `c = 1 / (2 √(W · S))` |
    /// | Observation models | `−w` times the scores ([`crate::Noise::scaled_sum_scores`]) | `w` times the Fisher information ([`crate::Noise::scaled_sum_information`]) |
    ///
    /// The mean of a loss is in the unit of the scale `1/n` of its series
    /// (`unit_of_normalization`), 1 without a normalization, and an
    /// observation model in those of [`crate::Noise::sum_units`]
    /// ([`TermDerivatives::units`]): `n²` is above the largest number or
    /// below the smallest for a series whose values are below about `1e-154`
    /// or above `1e154`, and `n q` is in `(½, 1]`.
    ///
    /// `r = y − μ` is the residual, `n` the normalization of the observation,
    /// `S = Σ w (n r)²` and
    /// `W = Σ w`: the root mean squared error `√(S / W)` changes by `c` per
    /// unit of `S`, so its terms are those of the sum of squares times `c`.
    /// `S` is read in the unit of the largest residual ([`Squares`]).
    ///
    /// # Errors
    ///
    /// [`TermError::NoCurvature`] for the mean absolute error, and for the
    /// root mean squared error of a perfect fit; for observation models, as
    /// [`Likelihood::term_derivatives`].
    pub fn term_derivatives(
        &self,
        values: &[f64],
        predictions: &[f64],
        parts: &[f64],
    ) -> Result<Vec<TermDerivatives>, TermError> {
        let loss = match &self.measure {
            Measure::Likelihood(likelihood) => {
                return likelihood.term_derivatives(values, parts);
            }
            Measure::Loss(loss) => *loss,
        };
        let scale = match loss {
            LossConfig::SumSquaredError => 1.0,
            LossConfig::RootMeanSquaredError => {
                let squares = Squares::of(self.residuals(predictions));
                if squares.sum <= 0.0 || squares.weights <= 0.0 {
                    return Err(TermError::NoCurvature(
                        "loss_function=\"rmse\" has no derivative at a perfect fit, where \
                         every residual is 0"
                            .to_string(),
                    ));
                }
                // `1/(2√(W S))`, with `S = 4^k` times the sum in its unit.
                libm::ldexp(0.5 / (squares.weights * squares.sum).sqrt(), -squares.unit)
            }
            LossConfig::MeanAbsoluteError => {
                return Err(TermError::NoCurvature(NO_CURVATURE_OF_MAE.to_string()));
            }
        };
        Ok(self
            .observed
            .iter()
            .zip(predictions)
            .zip(&self.weights)
            .zip(&self.normalization)
            .map(|(((&y, &mean), &weight), &normalization)| {
                // `2 w n²` times `q²`, and the residual `n r` times `n q`.
                let (unit, ratio) = unit_of_normalization(normalization);
                let factor = 2.0 * weight * ratio * scale;
                TermDerivatives {
                    parts: 1,
                    parameters: Vec::new(),
                    units: vec![unit],
                    gradient: vec![-factor * ((y - mean) * normalization)],
                    curvature: vec![factor * ratio],
                }
            })
            .collect())
    }

    /// The normalized residuals `n r` of the predictions of one run, with
    /// their weights.
    fn residuals<'a>(&'a self, predictions: &'a [f64]) -> impl Iterator<Item = (f64, f64)> + 'a {
        self.observed
            .iter()
            .zip(predictions)
            .zip(&self.weights)
            .zip(&self.normalization)
            .map(|(((y, mean), &weight), n)| ((y - mean) * n, weight))
    }

    /// The base of the penalty of an infeasible point, at least `1e10`: for
    /// a loss, `1000 · n · max_obs²`; for observation models, `1000 · Σ wᵢ tᵢ`,
    /// with `tᵢ` the cost of observation `i` at the narrowest noise the bounds
    /// allow and a mean `max(max_obs, 1)` from it.
    pub fn penalty_base(&self) -> f64 {
        let largest = self.observed.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let scale = match &self.measure {
            Measure::Loss(_) => largest * largest * self.observed.len() as f64,
            Measure::Likelihood(likelihood) => likelihood.far_cost(largest.max(1.0)),
        };
        (scale * 1000.0).max(1e10)
    }
}

/// The unit of the mean of an observation of a loss whose normalization is
/// `n`: the exponent `k` of the power of two `q = 2^k` at or below the scale
/// `1/n` of its series, and `n q`, in `(½, 1]`. 1 without a normalization.
fn unit_of_normalization(n: f64) -> (i32, f64) {
    // `n = fraction · 2^exponent`, with `fraction` in `[½, 1)`.
    let (fraction, exponent) = libm::frexp(n);
    let unit = if fraction == 0.5 {
        1 - exponent
    } else {
        -exponent
    };
    (unit, libm::ldexp(n, unit))
}

/// The normalization factor of each observation: `1 / rms` of the observed
/// values of its series (its label), or 1 for a series whose root mean square
/// is 0 or subnormal ([`series_rms`]).
pub fn observation_normalization(labels: &[String], observed: &[f64]) -> Vec<f64> {
    series_rms(labels, observed)
        .into_iter()
        .map(|rms| 1.0 / rms)
        .collect()
}

/// The scale of each value: the root mean square of the values of its series
/// (its label), or 1 for a series whose root mean square is 0 or subnormal,
/// below `f64::MIN_POSITIVE`, whose inverse can overflow. The squares are
/// read in the unit of the largest value ([`Squares`]), so the scale of a
/// series of values above `1e154` or below `1e-154` is its own: it is the
/// same, in a unit times that unit, whatever the unit of the values.
pub fn series_rms(labels: &[String], values: &[f64]) -> Vec<f64> {
    let index = SeriesIndex::of_labels(labels);
    let scales: Vec<f64> = index
        .indices()
        .iter()
        .map(|members| {
            let rms = Squares::of(members.iter().map(|&i| (values[i], 1.0))).root_mean();
            if rms >= f64::MIN_POSITIVE { rms } else { 1.0 }
        })
        .collect();
    index
        .series_of()
        .iter()
        .map(|&series| scales[series])
        .collect()
}

/// Check that a problem normalizes its observations only with a loss: with
/// observation models, their noise sets the scale of each series.
///
/// # Errors
///
/// Returns a message that names the fix when `enabled` comes with
/// observation models.
pub(crate) fn check_normalization(enabled: bool, observation_models: bool) -> Result<(), String> {
    if enabled && observation_models {
        return Err(
            "normalize_observations needs a loss_function: the observation models set the \
             scale of each series with their noise"
                .to_string(),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn observed() -> Vec<ObservedDataPoint> {
        vec![
            ObservedDataPoint::new(1.0, "A".to_string(), 3.0),
            ObservedDataPoint::new(2.0, "A".to_string(), 4.0),
            ObservedDataPoint::new(1.0, "B".to_string(), 0.0),
        ]
    }

    fn sse() -> Discrepancy {
        Discrepancy::new(LossConfig::SumSquaredError.into(), &observed(), &[]).unwrap()
    }

    #[test]
    fn each_series_is_scaled_by_the_inverse_of_its_rms() {
        let mut discrepancy = sse();
        discrepancy.set_normalization(true).unwrap();
        let rms = (12.5_f64).sqrt();
        assert_eq!(discrepancy.normalization(), [1.0 / rms, 1.0 / rms, 1.0]);
    }

    #[test]
    fn the_rms_of_values_whose_squares_overflow_is_finite() {
        let labels = ["A".to_string(), "A".to_string(), "B".to_string()];

        let rms = series_rms(&labels, &[3e200, -4e200, 2.0]);

        // √((9 + 16)/2) · 10²⁰⁰, and the series B keeps its plain value.
        let expected = 12.5_f64.sqrt() * 1e200;
        assert!((rms[0] / expected - 1.0).abs() < 1e-15, "{rms:?}");
        assert_eq!(rms[1], rms[0]);
        assert_eq!(rms[2], 2.0);
    }

    #[test]
    fn a_series_has_its_own_scale_in_any_unit() {
        // In a unit of 2^±600 the squares of A are beyond the range of a
        // number, and its scale is 2^±600 times, bit for bit. B, below the
        // machine epsilon, has its own scale too; a series of zeros or of
        // subnormal numbers has 1, and its inverse is a number.
        let labels: Vec<String> = ["A", "A", "B", "B", "C", "D"].map(String::from).to_vec();
        let rms = 12.5_f64.sqrt();
        for k in [-600, 0, 600] {
            let unit = 2f64.powi(k);
            let values = [3.0 * unit, 4.0 * unit, 1e-20, -1e-20, 0.0, 1e-310];
            assert_eq!(
                series_rms(&labels, &values),
                [rms * unit, rms * unit, 1e-20, 1e-20, 1.0, 1.0]
            );
        }
    }

    #[test]
    fn the_mean_of_a_loss_is_in_the_unit_of_the_scale_of_its_series() {
        // 1/n is 2^k at the powers of two, and between 2^k and 2^(k+1)
        // otherwise; no normalization has a unit of 1.
        assert_eq!(unit_of_normalization(1.0), (0, 1.0));
        assert_eq!(unit_of_normalization(0.25), (2, 1.0));
        assert_eq!(unit_of_normalization(1.0 / 3.0), (1, 2.0 / 3.0));
        assert_eq!(
            unit_of_normalization(2f64.powi(-600) / 3.0),
            (601, 2.0 / 3.0)
        );
    }

    #[test]
    fn other_data_get_the_normalization_of_their_own_values() {
        let mut discrepancy = sse();
        discrepancy.set_normalization(true).unwrap();
        let mut other = observed();
        other[0].value = 6.0;
        other[1].value = 8.0;
        let rms = (50.0_f64).sqrt();
        assert_eq!(
            discrepancy.with_data(&other).unwrap().normalization(),
            [1.0 / rms, 1.0 / rms, 1.0]
        );
    }

    #[test]
    fn replicates_are_summarized_before_the_loss() {
        let mut discrepancy = sse();
        discrepancy
            .set_summary(Some(ReplicateSummary::Mean))
            .unwrap();
        // Two replicates: means 3, 5 and 1 against 3, 4 and 0.
        let mut predictions = [2.0, 4.0, 0.0, 4.0, 6.0, 2.0];
        assert_eq!(discrepancy.of(&[], &mut predictions, &[]), Ok(2.0));
    }
}
