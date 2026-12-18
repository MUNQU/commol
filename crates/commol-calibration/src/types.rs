//! Type definitions for calibration

use serde::{Deserialize, Serialize};

use commol_statistics::statistics;

/// Type of value being calibrated, named as the Python API names it:
/// `"parameter"`, `"initial_condition"`, `"factor"` or `"noise"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CalibrationParameterType {
    /// Model parameter (e.g., k1, k2)
    Parameter,
    /// A value of the state the model starts from. The engine of the model
    /// kind resolves its id; a compartmental engine takes a bin, a
    /// compartment or a category.
    InitialCondition,
    /// Factor that multiplies the model output of an observation before
    /// comparison
    Factor,
    /// A parameter of an observation model, such as the standard deviation
    /// of a normal model. It never reaches the engine.
    Noise,
}

/// The scale an optimizer searches a parameter in, named as the Python API
/// names it: `"linear"` (default) or `"log"`.
///
/// On `"log"` an optimizer searches `ln θ` between the logarithms of the
/// bounds, so that every order of magnitude of a parameter whose bounds span
/// several gets the same share of the search: a particle swarm draws its
/// particles and Nelder-Mead moves its simplex in `ln θ`, and the starts of a
/// multi-start optimization fill the hypercube in `ln θ`. The fit, its
/// history and every result stay in the values of the parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParameterScale {
    /// The values of the parameter
    #[default]
    Linear,
    /// The logarithm of the values; both bounds must be positive and finite
    Log,
}

/// Represents an observed data point to fit against. The Python API writes
/// it as an [`Observation`](crate::settings::Observation).
#[derive(Debug, Clone, PartialEq)]
pub struct ObservedDataPoint {
    /// Position of the observation on the axis. The engine decides which
    /// positions its model type accepts.
    pub at: f64,

    /// Name of the observed series: the output itself, or the name of an
    /// aggregate of several outputs. Messages and the per-series
    /// normalization use it.
    pub label: String,

    /// Outputs summed before comparison; at least one.
    pub outputs: Vec<String>,

    /// The known coefficient of each output in the sum, in the order of
    /// `outputs`: the share of the output that the observation sees.
    /// `None` is 1 for each output.
    pub coefficients: Option<Vec<f64>>,

    /// Observed value of the summed outputs
    pub value: f64,

    /// Weight for this observation (default 1.0)
    /// Higher weights give more importance to this data point in the loss function
    pub weight: f64,

    /// Optional factor parameter ID that multiplies the model output before
    /// comparison. Useful when observed data is in different units or there
    /// is an unknown proportionality constant.
    pub factor_id: Option<String>,

    /// Known positive number that multiplies the prediction, with the
    /// factor if there is one: the known share of the model output that the
    /// observation sees (default 1.0).
    pub scale: f64,

    /// Known number added to the prediction after the scale and the factor,
    /// in the units of `value`: the amount that the observation reads and the
    /// model does not give (default 0.0).
    pub background: f64,

    /// Optional window length for cumulative-output observations.
    /// When set, the predicted value is `output(at) - output(at - window)`.
    pub window: Option<f64>,

    /// The count of equal parts of the window: the observed value is the sum
    /// of one independent observation per part, each scattered by the
    /// observation model of its series around the mean of its part
    /// ([`Self::part_boundaries`]). 1, the default, reads the window whole;
    /// more than 1 needs a window ([`crate::ranges::PARTS`]).
    pub parts: usize,

    /// The trials of a binomial observation model that takes them from each
    /// observation; `None` for every other observation.
    pub trials: Option<u64>,
}

impl ObservedDataPoint {
    /// Create an observation of one output with default weight of 1.0
    pub fn new(at: f64, output: String, value: f64) -> Self {
        Self {
            at,
            label: output.clone(),
            outputs: vec![output],
            coefficients: None,
            value,
            weight: 1.0,
            factor_id: None,
            scale: 1.0,
            background: 0.0,
            window: None,
            parts: 1,
            trials: None,
        }
    }

    /// Create an observation of the sum of several outputs, named `label`
    pub fn of_sum(at: f64, label: String, outputs: Vec<String>, value: f64) -> Self {
        Self {
            label,
            outputs,
            ..Self::new(at, String::new(), value)
        }
    }

    /// Create an observation of one output with a factor parameter
    pub fn with_factor(at: f64, output: String, value: f64, factor_id: String) -> Self {
        Self {
            factor_id: Some(factor_id),
            ..Self::new(at, output, value)
        }
    }

    /// Create a windowed observation of a cumulative output.
    pub fn with_window(at: f64, output: String, value: f64, window: f64) -> Self {
        Self {
            window: Some(window),
            ..Self::new(at, output, value)
        }
    }

    /// The start of the window of the observation
    /// ([`window_start`](crate::observation::window_start)), or `None`
    /// without a window.
    pub fn window_start(&self) -> Option<f64> {
        self.window
            .map(|window| crate::observation::window_start(self.at, window))
    }

    /// The boundaries of the parts of a window that starts at `start` and
    /// ends at `at`: `b₀ = start`, `b_K = at` and
    /// `b_k = start + k · (at − start) / K` between them, `K` the
    /// [`Self::parts`]. Part `k` covers `(b_{k−1}, b_k]`, so it starts where
    /// part `k − 1` ends.
    pub fn part_boundaries(&self, start: f64) -> Vec<f64> {
        let parts = self.parts.max(1);
        let length = self.at - start;
        (0..=parts)
            .map(|k| match k {
                0 => start,
                k if k == parts => self.at,
                // A count of parts is far below 2^53.
                k => start + k as f64 * length / parts as f64,
            })
            .collect()
    }

    /// The background of the mean of each part: an equal share of
    /// [`Self::background`], so the prediction of the observation, the sum of
    /// the means of its parts, has it once.
    pub fn part_background(&self) -> f64 {
        // A count of parts is far below 2^53.
        self.background / self.parts.max(1) as f64
    }

    /// The coefficient of each output in the sum: `coefficients`, or 1 for
    /// each output.
    pub fn output_coefficients(&self) -> Vec<f64> {
        self.coefficients
            .clone()
            .unwrap_or_else(|| vec![1.0; self.outputs.len()])
    }

    /// Check that an observation of more than one part has a window: the
    /// parts split it.
    ///
    /// # Errors
    ///
    /// Returns a message that names the observation and the rule.
    pub fn check_parts(&self) -> Result<(), String> {
        if self.parts > 1 && self.window.is_none() {
            return Err(format!(
                "Observation '{}' at {} has parts={} and no window; parts split the window \
                 of an observation, so more than one part needs a window",
                self.label, self.at, self.parts
            ));
        }
        Ok(())
    }

    /// Check the coefficients of the outputs: one per output, each a finite
    /// number 0 or more, and at least one above 0. An observation without
    /// coefficients passes.
    ///
    /// # Errors
    ///
    /// Returns a message that names the label of the observation and the
    /// rule, or the coefficient, that it breaks.
    pub fn check_coefficients(&self) -> Result<(), String> {
        let Some(coefficients) = &self.coefficients else {
            return Ok(());
        };
        let label = &self.label;
        if coefficients.len() != self.outputs.len() {
            return Err(format!(
                "Observation '{label}' has {} coefficients for {} outputs; give one \
                 coefficient per output.",
                coefficients.len(),
                self.outputs.len()
            ));
        }
        for (output, &coefficient) in self.outputs.iter().zip(coefficients) {
            if !(coefficient.is_finite() && coefficient >= 0.0) {
                return Err(format!(
                    "Observation '{label}' has the coefficient {coefficient} for output \
                     '{output}'; a coefficient is a finite number, 0 or more."
                ));
            }
        }
        if coefficients.iter().all(|&coefficient| coefficient == 0.0) {
            return Err(format!(
                "Observation '{label}' has every coefficient 0; at least one coefficient \
                 must be above 0."
            ));
        }
        Ok(())
    }

    /// Check the position, the value, the weight, the scale, the background,
    /// the window, the parts and the trials of the observation with their
    /// rules ([`crate::ranges`]), as the observation of the Python API is
    /// checked when it is built.
    ///
    /// # Errors
    ///
    /// Returns the message of the first rule that a setting breaks.
    pub fn check_ranges(&self) -> Result<(), String> {
        use crate::ranges::{AT, BACKGROUND, PARTS, SCALE, TRIALS, VALUE, WEIGHT, WINDOW};
        AT.check(self.at)?;
        VALUE.check(self.value)?;
        WEIGHT.check(self.weight)?;
        SCALE.check(self.scale)?;
        BACKGROUND.check(self.background)?;
        self.window.map_or(Ok(()), |window| WINDOW.check(window))?;
        PARTS.check(self.parts)?;
        self.trials.map_or(Ok(()), |trials| TRIALS.check(trials))
    }
}

/// Parameter to be calibrated with its bounds, as the Python API writes it.
///
/// A reader checks it ([`Self::check`]): its bounds are numbers in
/// increasing order, and its initial guess is a finite number inside them.
/// A bound may be infinite, for a prior on a half-line; an optimizer that
/// needs finite bounds refuses it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct CalibrationParameter {
    /// Parameter identifier (parameter ID for parameters, bin ID for initial conditions)
    pub id: String,

    /// Type of value being calibrated
    pub parameter_type: CalibrationParameterType,

    /// Minimum allowed value
    pub min_bound: f64,

    /// Maximum allowed value
    pub max_bound: f64,

    /// Optional initial guess (if None, will use midpoint of bounds, the
    /// geometric mean on the log scale)
    pub initial_guess: Option<f64>,

    /// The scale an optimizer searches it in ([`ParameterScale`])
    pub scale: ParameterScale,
}

impl CalibrationParameter {
    /// Create a new calibration parameter (defaults to Parameter type)
    pub fn new(id: String, min_bound: f64, max_bound: f64) -> Self {
        Self {
            id,
            parameter_type: CalibrationParameterType::Parameter,
            min_bound,
            max_bound,
            initial_guess: None,
            scale: ParameterScale::Linear,
        }
    }

    /// Create a new calibration parameter with initial guess
    pub fn with_initial_guess(
        id: String,
        min_bound: f64,
        max_bound: f64,
        initial_guess: f64,
    ) -> Self {
        Self {
            id,
            parameter_type: CalibrationParameterType::Parameter,
            min_bound,
            max_bound,
            initial_guess: Some(initial_guess),
            scale: ParameterScale::Linear,
        }
    }

    /// Create a new calibration parameter with explicit type
    pub fn with_type(
        id: String,
        parameter_type: CalibrationParameterType,
        min_bound: f64,
        max_bound: f64,
    ) -> Self {
        Self {
            id,
            parameter_type,
            min_bound,
            max_bound,
            initial_guess: None,
            scale: ParameterScale::Linear,
        }
    }

    /// Create a new calibration parameter with type and initial guess
    pub fn with_type_and_guess(
        id: String,
        parameter_type: CalibrationParameterType,
        min_bound: f64,
        max_bound: f64,
        initial_guess: f64,
    ) -> Self {
        Self {
            id,
            parameter_type,
            min_bound,
            max_bound,
            initial_guess: Some(initial_guess),
            scale: ParameterScale::Linear,
        }
    }

    /// The same parameter searched on `scale`.
    pub fn with_scale(mut self, scale: ParameterScale) -> Self {
        self.scale = scale;
        self
    }

    /// Get the initial value, or the middle of the bounds on its scale if not
    /// specified: the midpoint, or the geometric mean on the log scale
    pub fn initial_value(&self) -> f64 {
        self.initial_guess.unwrap_or_else(|| match self.scale {
            ParameterScale::Linear => (self.min_bound + self.max_bound) / 2.0,
            ParameterScale::Log => self.at_fraction(0.5),
        })
    }

    /// The value at `fraction` of the way from `min_bound` to `max_bound` on
    /// the scale of the parameter: `min + fraction (max − min)`, or
    /// `min (max / min)^fraction` on the log scale.
    pub fn at_fraction(&self, fraction: f64) -> f64 {
        let (min, max) = (self.min_bound, self.max_bound);
        match self.scale {
            ParameterScale::Linear => min + fraction * (max - min),
            ParameterScale::Log => (min.ln() + fraction * (max.ln() - min.ln())).exp(),
        }
    }

    /// The width of the bounds as a scale: the width, or 1 when a bound is
    /// infinite, for a prior on a half-line. A step of finite differences
    /// and the magnitude of a parameter at 0 read it.
    pub fn width_scale(&self) -> f64 {
        let width = self.max_bound - self.min_bound;
        if width.is_finite() { width } else { 1.0 }
    }

    /// Check that the bounds are numbers, `min_bound` below `max_bound`, and
    /// that the initial guess, if any, is a finite number inside them.
    ///
    /// # Errors
    ///
    /// Returns a message that names the parameter and the rule it breaks.
    pub fn check(&self) -> Result<(), String> {
        let (id, min, max) = (&self.id, self.min_bound, self.max_bound);
        if min.is_nan() || max.is_nan() {
            return Err(format!(
                "The bounds of parameter '{id}' must be numbers, got min_bound {min} and \
                 max_bound {max}"
            ));
        }
        if max <= min {
            return Err(format!(
                "max_bound ({max}) must be greater than min_bound ({min}) for parameter \
                 '{id}'"
            ));
        }
        if self.scale == ParameterScale::Log && !(min > 0.0 && max.is_finite()) {
            return Err(format!(
                "A parameter on the log scale needs positive, finite bounds: parameter \
                 '{id}' has the bounds [{min}, {max}]"
            ));
        }
        match self.initial_guess {
            Some(guess) if !(guess.is_finite() && min <= guess && guess <= max) => Err(format!(
                "initial_guess ({guess}) must be a finite number between min_bound \
                     ({min}) and max_bound ({max}) for parameter '{id}'"
            )),
            _ => Ok(()),
        }
    }
}

/// The first name of `bounds`, pairs of a name and its bounds, with a bound
/// that is not finite, and its bounds: the one search of every caller that
/// needs a finite box.
pub fn first_infinite_bound<'a>(
    bounds: impl IntoIterator<Item = (&'a str, (f64, f64))>,
) -> Option<(&'a str, (f64, f64))> {
    bounds
        .into_iter()
        .find(|(_, (min, max))| !(min.is_finite() && max.is_finite()))
}

commol_core::checked!(
    CalibrationParameter,
    "CalibrationParameter",
    [],
    check = CalibrationParameter::check
);

/// Check each parameter ([`CalibrationParameter::check`]) and that no two
/// share an id.
///
/// # Errors
///
/// Returns the message of the first parameter that breaks its rules, or a
/// message that names the id two parameters share.
pub fn check_parameters(parameters: &[CalibrationParameter]) -> Result<(), String> {
    for (index, parameter) in parameters.iter().enumerate() {
        parameter.check()?;
        if parameters[..index].iter().any(|p| p.id == parameter.id) {
            return Err(format!(
                "Two parameters have the id '{}': give each parameter an id of its own",
                parameter.id
            ));
        }
    }
    Ok(())
}

/// Configuration for loss function calculation.
///
/// Every loss uses the observation weight `w` the same way. With a residual
/// `r = (observed - predicted) × normalization`:
///
/// | Loss | Value |
/// |---|---|
/// | `SumSquaredError` | `Σ w·r²` |
/// | `RootMeanSquaredError` | `√(Σ w·r² / Σ w)` |
/// | `MeanAbsoluteError` | `Σ w·\|r\| / Σ w` |
///
/// With every weight at 1 they are the usual unweighted losses.
///
/// The Python API names them `"sse"`, `"rmse"` and `"mae"`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub enum LossConfig {
    /// Weighted sum of squared errors: `Σ w·r²`.
    #[default]
    #[serde(rename = "sse")]
    SumSquaredError,

    /// Weighted root mean squared error: `√(Σ w·r² / Σ w)`.
    #[serde(rename = "rmse")]
    RootMeanSquaredError,

    /// Weighted mean absolute error: `Σ w·|r| / Σ w`.
    #[serde(rename = "mae")]
    MeanAbsoluteError,
}

impl LossConfig {
    /// Loss of `(residual, weight)` pairs, the one place that computes a
    /// loss. A mean loss whose weights sum to 0 is 0. The root mean squared
    /// error reads its squares in the unit of its largest residual
    /// ([`Squares`]), so it is a number wherever its residuals are; a sum of
    /// squares is the sum itself, above the largest number from residuals of
    /// about `1.3e154`.
    pub fn aggregate(self, residuals: impl IntoIterator<Item = (f64, f64)>) -> f64 {
        match self {
            LossConfig::SumSquaredError => {
                residuals.into_iter().fold(0.0, |sum, (residual, weight)| {
                    sum + weight * residual * residual
                })
            }
            LossConfig::RootMeanSquaredError => Squares::of(residuals).root_mean(),
            LossConfig::MeanAbsoluteError => {
                let (sum, weight_sum) = residuals.into_iter().fold(
                    (0.0, 0.0),
                    |(sum, weight_sum), (residual, weight)| {
                        (sum + weight * residual.abs(), weight_sum + weight)
                    },
                );
                if weight_sum > 0.0 {
                    sum / weight_sum
                } else {
                    0.0
                }
            }
        }
    }
}

/// The weighted squares `Σ w r²` of `(residual, weight)` pairs in the unit
/// `4^k` of the power of two `2^k` above the largest residual of a weight
/// other than 0, and `Σ w`: a sum of squares that is a number where `Σ w r²`
/// is above the largest number or below the smallest. In the range of the
/// squares it is `Σ w r² / 4^k`, bit for bit: a power of two moves the
/// exponent only.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Squares {
    /// `Σ w (r / 2^k)²`.
    pub sum: f64,
    /// The exponent `k`, 0 when every residual of a weight other than 0 is 0.
    pub unit: i32,
    /// `Σ w`.
    pub weights: f64,
}

impl Squares {
    /// The squares of `residuals`, `(residual, weight)` pairs, each residual
    /// read in the unit of the largest of a weight other than 0.
    pub fn of(residuals: impl IntoIterator<Item = (f64, f64)>) -> Self {
        let residuals: Vec<(f64, f64)> = residuals.into_iter().collect();
        let unit = residuals
            .iter()
            .filter(|&&(residual, weight)| residual != 0.0 && weight != 0.0)
            .map(|&(residual, _)| libm::frexp(residual).1)
            .max()
            .unwrap_or(0);
        let (sum, weights) =
            residuals
                .iter()
                .fold((0.0, 0.0), |(sum, weights), &(residual, weight)| {
                    // A residual of weight 0 adds 0, or NaN when it is not a
                    // number, as in the plain formula, in any unit.
                    let residual = if weight == 0.0 {
                        residual
                    } else {
                        libm::ldexp(residual, -unit)
                    };
                    (sum + weight * residual * residual, weights + weight)
                });
        Self { sum, unit, weights }
    }

    /// `√(Σ w r² / Σ w)`, or 0 when the weights sum to 0.
    pub fn root_mean(self) -> f64 {
        if self.weights > 0.0 {
            libm::ldexp((self.sum / self.weights).sqrt(), self.unit)
        } else {
            0.0
        }
    }
}

impl LossConfig {
    /// Loss of observations against the replicates of a stochastic engine.
    ///
    /// Each item is `(observed, predictions, weight, normalization)`, with one
    /// prediction per replicate. With [`ReplicateSummary::Crps`] the loss is
    /// the weighted mean of the continuous ranked probability scores,
    /// `Σ w·crps / Σ w`, whatever the configured loss; with any other summary
    /// it is this loss of the residuals `(observed - summary) × normalization`.
    /// The predictions are reordered.
    pub fn replicate_loss<'a>(
        self,
        summary: ReplicateSummary,
        observations: impl IntoIterator<Item = (f64, &'a mut [f64], f64, f64)>,
    ) -> f64 {
        match summary {
            ReplicateSummary::Crps => {
                let (sum, weight_sum) = observations.into_iter().fold(
                    (0.0, 0.0),
                    |(sum, weight_sum), (observed, predictions, weight, normalization)| {
                        let score = crps(predictions, observed) * normalization;
                        (sum + weight * score, weight_sum + weight)
                    },
                );
                if weight_sum > 0.0 {
                    sum / weight_sum
                } else {
                    0.0
                }
            }
            summary => self.aggregate(observations.into_iter().map(
                |(observed, predictions, weight, normalization)| {
                    (
                        (observed - summary.summarize(predictions)) * normalization,
                        weight,
                    )
                },
            )),
        }
    }
}

/// What the observations are compared with when each evaluation runs several
/// replicates of a stochastic engine. The user chooses it; there is no
/// default.
///
/// The Python API writes it as a name, `"mean"`, `"median"` or `"crps"`, or
/// as the object of a quantile, `{"level": 0.9}`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ReplicateSummary {
    /// The mean of the replicates.
    Mean,
    /// The median of the replicates: [`Self::Quantile`] at 0.5.
    Median,
    /// A quantile of the replicates at a level in `[0, 1]`: the one quantile
    /// of commol ([`statistics::quantiles`] with equal weights, NumPy's
    /// `method="hazen"`).
    Quantile(f64),
    /// The empirical distribution of the replicates, scored by the
    /// continuous ranked probability score ([`crps`]).
    Crps,
}

impl ReplicateSummary {
    /// The summary of a name: `"mean"`, `"median"`, `"crps"`, or
    /// `"quantile"` with its `level`.
    ///
    /// # Errors
    ///
    /// Returns a message that lists the names when `name` is none of them, a
    /// quantile has no level, or another summary has one.
    pub fn from_name(name: &str, level: Option<f64>) -> Result<Self, String> {
        match (name, level) {
            ("mean", None) => Ok(Self::Mean),
            ("median", None) => Ok(Self::Median),
            ("crps", None) => Ok(Self::Crps),
            ("quantile", Some(level)) => Ok(Self::Quantile(level)),
            _ => Err(format!(
                "Unknown replicate summary '{name}' with quantile {level:?}; the summaries are \
                 'mean', 'median', 'crps' and 'quantile' with a level"
            )),
        }
    }

    /// The summary of a set of replicate values. It is NaN when a value is
    /// NaN.
    ///
    /// # Panics
    ///
    /// Panics on [`Self::Crps`], which scores a distribution instead of
    /// summarizing it, and when `values` is empty.
    pub fn summarize(self, values: &[f64]) -> f64 {
        assert!(!values.is_empty(), "a summary of no replicates");
        match self {
            Self::Mean => values.iter().sum::<f64>() / values.len() as f64,
            Self::Median => quantile(values, 0.5),
            Self::Quantile(level) => quantile(values, level),
            Self::Crps => panic!("the CRPS scores a distribution; use `crps`"),
        }
    }
}

/// The object of a quantile summary, as the Python class `Quantile` writes
/// it.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct QuantileLevel {
    level: f64,
}

impl Serialize for ReplicateSummary {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Mean => serializer.serialize_str("mean"),
            Self::Median => serializer.serialize_str("median"),
            Self::Crps => serializer.serialize_str("crps"),
            Self::Quantile(level) => QuantileLevel { level: *level }.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for ReplicateSummary {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use commol_core::json::{self, Value};
        use serde::de::Error;
        match Value::deserialize(deserializer)? {
            Value::String(name) => Self::from_name(&name, None).map_err(D::Error::custom),
            value @ Value::Map(_) => {
                json::from_value::<QuantileLevel, D::Error>(value).map(|q| Self::Quantile(q.level))
            }
            _ => Err(D::Error::custom(
                "a replicate summary is 'mean', 'median', 'crps' or a quantile with a level",
            )),
        }
    }
}

/// The quantile `level` of equally weighted `values`, NaN when a value is
/// NaN.
fn quantile(values: &[f64], level: f64) -> f64 {
    let weights = vec![1.0; values.len()];
    statistics::quantiles(values, &weights, &[level]).map_or(f64::NAN, |q| q[0])
}

/// The continuous ranked probability score of the empirical distribution of
/// `predictions` at `observed`: `E|X - y| - ½ E|X - X'|`, with `X` and `X'`
/// drawn from the predictions. A proper scoring rule; with one prediction it
/// is the absolute error. The predictions are sorted.
pub fn crps(predictions: &mut [f64], observed: f64) -> f64 {
    predictions.sort_by(f64::total_cmp);
    let weight = 1.0 / predictions.len().max(1) as f64;
    sorted_crps(predictions.iter().map(|&value| (value, weight)), observed)
}

/// The continuous ranked probability score of a weighted sample at
/// `observed`: `Σ wᵢ|xᵢ - y| - ½ Σᵢⱼ wᵢwⱼ|xᵢ - xⱼ|`. The weights sum to 1;
/// with equal weights it is [`crps`].
///
/// # Panics
///
/// Panics when `values` and `weights` differ in length.
pub fn weighted_crps(values: &[f64], weights: &[f64], observed: f64) -> f64 {
    assert_eq!(values.len(), weights.len(), "one weight per value");
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    sorted_crps(order.into_iter().map(|i| (values[i], weights[i])), observed)
}

/// The CRPS of `(value, weight)` pairs sorted by value, whose weights sum
/// to 1. For sorted values, `Σᵢⱼ wᵢwⱼ|xᵢ - xⱼ| = 2 Σᵢ wᵢxᵢ (Cᵢ₋₁ - (1 - Cᵢ))`
/// with `Cᵢ` the cumulative weight.
fn sorted_crps(pairs: impl Iterator<Item = (f64, f64)>, observed: f64) -> f64 {
    let mut to_observed = 0.0;
    let mut pairs_sum = 0.0;
    let mut below = 0.0;
    let mut total = 0.0;
    let collected: Vec<(f64, f64)> = pairs.collect();
    for &(_, weight) in &collected {
        total += weight;
    }
    for (value, weight) in collected {
        to_observed += weight * (value - observed).abs();
        let above = total - below - weight;
        pairs_sum += 2.0 * weight * value * (below - above);
        below += weight;
    }
    to_observed - 0.5 * pairs_sum
}

/// The replicates of each evaluation of a stochastic engine: common random
/// numbers, so the loss is a deterministic function of the parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct Replicates {
    /// The seed of each replicate, the same at every evaluation.
    pub seeds: Vec<u64>,
    /// What the observations are compared with.
    pub summary: ReplicateSummary,
}

impl Replicates {
    /// `count` replicates seeded from `seed`
    /// ([`commol_random::replicate_seed`]).
    ///
    /// # Errors
    ///
    /// Returns the message of [`crate::ranges::REPLICATES`] when `count` is
    /// 0, or the message of [`statistics::check_levels`] when a quantile
    /// level is outside `[0, 1]`.
    pub fn new(count: usize, seed: u64, summary: ReplicateSummary) -> Result<Self, String> {
        crate::ranges::REPLICATES.check(count)?;
        if let ReplicateSummary::Quantile(level) = summary {
            statistics::check_levels(&[level])?;
        }
        Ok(Self {
            seeds: (0..count as u64)
                .map(|index| commol_random::replicate_seed(seed, index))
                .collect(),
            summary,
        })
    }
}

/// A constraint on calibration parameters and/or compartment values defined as a mathematical expression
///
/// Constraints are mathematical expressions that must evaluate to >= 0 for the
/// constraint to be satisfied. When the expression evaluates to < 0, the constraint
/// is violated and a penalty is applied.
///
/// # Constraint Types
///
/// **Parameter-only constraints** (`at: None`):
/// - Evaluated once before simulation starts
/// - Can reference calibration parameter IDs and the entries `<M>_<i>_<j>`
///   and spectral radius `<M>_radius` of a matrix between categories, scaled
///   by the values of the point ([`crate::Feasibility::new`])
/// - Use for relationships between parameters
///
/// **Constraints at positions** (`at: Some(vec)`):
/// - Evaluated at the given positions during simulation
/// - Can reference the parameter IDs and matrix variables, as a constraint
///   without positions, and the outputs at those positions (compartment
///   names, accumulators, the total of a bin)
/// - Use for constraining compartment values or dynamic relationships
///
/// # Examples
///
/// ## Parameter-only constraints:
/// ```rust
/// use commol_calibration::CalibrationConstraint;
///
/// // k1/k2 must be <= 5
/// let ratio = CalibrationConstraint::new("ratio_bound".to_string(), "5.0 - k1/k2".to_string());
///
/// // k1 must be >= k2
/// let ordering = CalibrationConstraint::new("ordering".to_string(), "k1 - k2".to_string());
///
/// // Sum of parameters <= 1.0
/// let sum = CalibrationConstraint::new(
///     "sum_bound".to_string(),
///     "1.0 - (k1 + k2 + k3)".to_string(),
/// );
/// assert!([ratio, ordering, sum].iter().all(|constraint| constraint.at.is_none()));
/// ```
///
/// ## Constraints at positions (output values):
/// ```rust
/// use commol_calibration::CalibrationConstraint;
///
/// // B must stay <= 500 at specific positions
/// let max_b = CalibrationConstraint::new("max_b".to_string(), "500.0 - B".to_string())
///     .with_positions(vec![10.0, 20.0, 30.0, 40.0]);
///
/// // The total must stay <= 1000
/// let total = CalibrationConstraint::new(
///     "total_bound".to_string(),
///     "1000.0 - (A + B + C)".to_string(),
/// )
/// .with_positions(vec![0.0, 5.0, 10.0, 15.0, 20.0]);
///
/// // Ratio of compartments with parameter reference
/// let ratio = CalibrationConstraint::new("ratio_bound".to_string(), "k1 - B/A".to_string())
///     .with_positions(vec![10.0, 20.0, 30.0]);
/// assert_eq!(max_b.at.as_deref(), Some(&[10.0, 20.0, 30.0, 40.0][..]));
/// assert!([total, ratio].iter().all(|constraint| constraint.at.is_some()));
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct CalibrationConstraint {
    /// Unique identifier for this constraint
    pub id: String,

    /// Mathematical expression that must evaluate >= 0 for constraint satisfaction
    ///
    /// The expression can reference calibration parameters by their IDs and
    /// the variables of a matrix between categories (`<M>_<i>_<j>`,
    /// `<M>_radius`) at the values of the point. When `at` is specified, the
    /// expression can also reference output values (A, B, C, etc.) at those
    /// positions.
    ///
    /// Examples:
    /// - "5.0 - k1/k2" → k1/k2 must be <= 5
    /// - "k1 - k2" → k1 >= k2
    /// - "1.0 - (param1 + param2)" → param1 + param2 <= 1.0
    /// - "2 - k * M_radius" → k times the spectral radius of `M` <= 2
    /// - "500.0 - B" (with `at`) → B <= 500 at those positions
    pub expression: String,

    /// What the constraint states, for a reader; the engine does not read
    /// it.
    #[serde(default)]
    pub description: Option<String>,

    /// Penalty weight multiplier (default 1.0)
    ///
    /// Higher values make this constraint more important relative to others.
    /// The violation of this constraint is `weight × (−value)` when its
    /// expression evaluates to `value < 0`.
    pub weight: f64,

    /// Optional positions on the axis at which to evaluate this constraint
    ///
    /// - If None: Constraint is evaluated once before simulation using parameter values only
    /// - If Some(vec): Constraint is evaluated at each position during simulation,
    ///   and can reference both parameters and output values
    pub at: Option<Vec<f64>>,
}

commol_core::checked!(
    CalibrationConstraint,
    "CalibrationConstraint",
    [
        commol_core::Rule::Real(crate::ranges::WEIGHT),
        commol_core::Rule::Real(crate::ranges::AT)
    ],
    check = CalibrationConstraint::check
);

impl CalibrationConstraint {
    /// Create a new calibration constraint
    pub fn new(id: String, expression: String) -> Self {
        Self {
            id,
            expression,
            description: None,
            weight: 1.0,
            at: None,
        }
    }

    /// Set the weight
    pub fn with_weight(mut self, weight: f64) -> Self {
        self.weight = weight;
        self
    }

    /// Set the positions at which the constraint is evaluated
    pub fn with_positions(mut self, at: Vec<f64>) -> Self {
        self.at = Some(at);
        self
    }

    /// Check that `at`, when given, holds a position: a constraint with no
    /// position would never be evaluated.
    ///
    /// # Errors
    ///
    /// Returns a message that names the constraint.
    pub fn check(&self) -> Result<(), String> {
        match &self.at {
            Some(at) if at.is_empty() => Err(format!(
                "Constraint '{}' has an empty 'at': give the positions to evaluate it at, or \
                 leave 'at' out for a constraint on the parameters only",
                self.id
            )),
            _ => Ok(()),
        }
    }

    /// Check the weight and each position of the constraint with their rules
    /// ([`crate::ranges`]), as the constraint of the Python API is checked
    /// when it is built.
    ///
    /// # Errors
    ///
    /// Returns the message of the first rule that a setting breaks.
    pub fn check_ranges(&self) -> Result<(), String> {
        use crate::ranges::{AT, WEIGHT};
        WEIGHT.check(self.weight)?;
        self.at
            .iter()
            .flatten()
            .try_for_each(|&position| AT.check(position))
    }
}

/// Result from a calibration run
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationResult {
    /// Best parameter values found
    pub best_parameters: Vec<f64>,

    /// Parameter names (in same order as best_parameters)
    pub parameter_names: Vec<String>,

    /// Final loss value achieved
    pub final_loss: f64,

    /// Number of iterations performed
    pub iterations: usize,

    /// Whether the optimization converged
    pub converged: bool,

    /// Termination reason
    pub termination_reason: String,
}

/// A single evaluation of a feasible point during an optimization
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationEvaluation {
    /// Parameter values the objective scored, in problem order
    pub parameters: Vec<f64>,

    /// Loss value for this parameter set
    pub loss: f64,
}

/// Result of an optimization with every evaluation of a feasible point
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationResultWithHistory {
    /// The result of the optimization
    pub result: CalibrationResult,

    /// Every evaluation of a feasible point, in the order they were made
    pub evaluations: Vec<CalibrationEvaluation>,
}

#[cfg(test)]
mod loss_tests {
    use super::{LossConfig, Squares};

    // Residuals 3 and -1 with weights 2 and 0.5.
    const WEIGHTED: [(f64, f64); 2] = [(3.0, 2.0), (-1.0, 0.5)];
    const UNWEIGHTED: [(f64, f64); 2] = [(3.0, 1.0), (-1.0, 1.0)];

    #[test]
    fn sse_multiplies_each_squared_residual_by_its_weight() {
        let loss = LossConfig::SumSquaredError.aggregate(WEIGHTED);
        assert!((loss - (2.0 * 9.0 + 0.5 * 1.0)).abs() < 1e-12);
    }

    #[test]
    fn rmse_is_the_weighted_root_mean_square() {
        let loss = LossConfig::RootMeanSquaredError.aggregate(WEIGHTED);
        assert!((loss - (18.5_f64 / 2.5).sqrt()).abs() < 1e-12);
    }

    #[test]
    fn mae_is_the_weighted_mean_absolute_residual() {
        let loss = LossConfig::MeanAbsoluteError.aggregate(WEIGHTED);
        assert!((loss - (2.0 * 3.0 + 0.5 * 1.0) / 2.5).abs() < 1e-12);
    }

    #[test]
    fn unit_weights_give_the_unweighted_losses() {
        assert!((LossConfig::SumSquaredError.aggregate(UNWEIGHTED) - 10.0).abs() < 1e-12);
        assert!(
            (LossConfig::RootMeanSquaredError.aggregate(UNWEIGHTED) - 5.0_f64.sqrt()).abs() < 1e-12
        );
        assert!((LossConfig::MeanAbsoluteError.aggregate(UNWEIGHTED) - 2.0).abs() < 1e-12);
    }

    #[test]
    fn mean_losses_of_zero_total_weight_are_zero() {
        assert_eq!(
            LossConfig::RootMeanSquaredError.aggregate([(3.0, 0.0)]),
            0.0
        );
        assert_eq!(LossConfig::MeanAbsoluteError.aggregate([]), 0.0);
    }

    #[test]
    fn rmse_reads_its_squares_in_the_unit_of_its_largest_residual() {
        // In the range of the squares it is the plain formula, bit for bit;
        // residuals of 2^±600, whose squares are beyond the range of a
        // number, have it 2^±600 times. Residuals of 0 have none.
        let rmse = LossConfig::RootMeanSquaredError.aggregate(WEIGHTED);
        assert_eq!(rmse, (18.5_f64 / 2.5).sqrt());
        for k in [-600, 600] {
            let unit = 2f64.powi(k);
            let scaled = WEIGHTED.map(|(residual, weight)| (residual * unit, weight));
            assert_eq!(
                LossConfig::RootMeanSquaredError.aggregate(scaled),
                rmse * unit
            );
        }
        assert_eq!(
            LossConfig::RootMeanSquaredError.aggregate([(0.0, 1.0)]),
            0.0
        );
    }

    #[test]
    fn a_residual_of_weight_0_sets_no_unit_of_the_squares() {
        // Read in the unit of 1e200, the squares of 0.5 would be 0; a
        // residual that is not a number is still one, as in the plain formula.
        let rmse = LossConfig::RootMeanSquaredError;
        assert_eq!(rmse.aggregate([(0.5, 1.0), (1e200, 0.0), (-0.5, 1.0)]), 0.5);
        assert!(rmse.aggregate([(0.5, 1.0), (f64::NAN, 0.0)]).is_nan());
        assert_eq!(Squares::of([(1e200, 0.0)]).unit, 0);
    }
}

#[cfg(test)]
mod replicate_tests {
    use super::{LossConfig, ReplicateSummary, Replicates, crps, weighted_crps};

    #[test]
    fn the_crps_of_one_replicate_is_the_absolute_error() {
        assert_eq!(crps(&mut [7.0], 4.5), 2.5);
        assert_eq!(crps(&mut [-1.0], 2.0), 3.0);
    }

    #[test]
    fn the_crps_of_a_known_ensemble_is_its_closed_form() {
        let values: [f64; 4] = [1.0, 4.0, 2.0, 8.0];
        let observed: f64 = 3.0;
        let n = values.len() as f64;
        let to_observed: f64 = values.iter().map(|x| (x - observed).abs()).sum::<f64>() / n;
        let between: f64 = values
            .iter()
            .flat_map(|x| values.iter().map(move |y| (x - y).abs()))
            .sum::<f64>()
            / (n * n);
        let expected = to_observed - 0.5 * between;

        let mut predictions = values;
        assert!((crps(&mut predictions, observed) - expected).abs() < 1e-12);
        assert!((expected - 0.8125).abs() < 1e-12);
    }

    #[test]
    fn the_weighted_crps_of_equal_weights_is_the_crps() {
        let values = [1.0, 4.0, 2.0, 8.0];
        assert!((weighted_crps(&values, &[0.25; 4], 3.0) - 0.8125).abs() < 1e-12);
        // A member of twice the weight counts as two equal members.
        let doubled = weighted_crps(&[1.0, 4.0], &[2.0 / 3.0, 1.0 / 3.0], 3.0);
        assert!((doubled - crps(&mut [1.0, 1.0, 4.0], 3.0)).abs() < 1e-12);
    }

    #[test]
    #[should_panic(expected = "the CRPS scores a distribution")]
    fn the_crps_is_not_a_summary() {
        ReplicateSummary::Crps.summarize(&[1.0, 2.0]);
    }

    #[test]
    fn summaries_reduce_the_replicates() {
        let values = [5.0, 1.0, 3.0, 2.0, 4.0];
        assert_eq!(ReplicateSummary::Mean.summarize(&values), 3.0);
        assert_eq!(ReplicateSummary::Median.summarize(&values), 3.0);
        assert_eq!(ReplicateSummary::Quantile(0.25).summarize(&values), 1.75);
        assert_eq!(ReplicateSummary::Quantile(0.1).summarize(&values), 1.0);
        assert_eq!(ReplicateSummary::Quantile(1.0).summarize(&values), 5.0);
    }

    #[test]
    fn a_replicate_that_is_not_a_number_gives_no_summary() {
        let values = [1.0, f64::NAN, 3.0];
        for summary in [
            ReplicateSummary::Mean,
            ReplicateSummary::Median,
            ReplicateSummary::Quantile(0.9),
        ] {
            assert!(summary.summarize(&values).is_nan(), "{summary:?}");
        }
    }

    #[test]
    fn a_replicate_loss_compares_the_summary_with_each_observation() {
        let mut first = [1.0, 3.0];
        let mut second = [10.0, 14.0];
        let loss = LossConfig::SumSquaredError.replicate_loss(
            ReplicateSummary::Mean,
            [
                (4.0, first.as_mut_slice(), 2.0, 3.0),
                (12.0, second.as_mut_slice(), 1.0, 1.0),
            ],
        );
        // Means 2 and 12: residuals 2 × 3 and 0, weighted 2 and 1.
        assert_eq!(loss, 72.0);
    }

    #[test]
    fn the_crps_loss_is_the_weighted_mean_score() {
        let mut first = [7.0];
        let mut second = [1.0, 4.0, 2.0, 8.0];
        let loss = LossConfig::SumSquaredError.replicate_loss(
            ReplicateSummary::Crps,
            [
                (4.5, first.as_mut_slice(), 1.0, 1.0),
                (3.0, second.as_mut_slice(), 3.0, 2.0),
            ],
        );
        assert!((loss - (2.5 + 3.0 * 2.0 * 0.8125) / 4.0).abs() < 1e-12);
        let mut only = [2.0];
        let unweighted = LossConfig::SumSquaredError.replicate_loss(
            ReplicateSummary::Crps,
            [(1.0, only.as_mut_slice(), 0.0, 1.0)],
        );
        assert_eq!(unweighted, 0.0);
    }

    #[test]
    fn a_summary_is_named_and_only_a_quantile_has_a_level() {
        assert_eq!(
            ReplicateSummary::from_name("quantile", Some(0.9)),
            Ok(ReplicateSummary::Quantile(0.9))
        );
        assert_eq!(
            ReplicateSummary::from_name("crps", None),
            Ok(ReplicateSummary::Crps)
        );
        for (name, level) in [("mean", Some(0.5)), ("quantile", None), ("mode", None)] {
            assert!(
                ReplicateSummary::from_name(name, level)
                    .unwrap_err()
                    .starts_with(&format!("Unknown replicate summary '{name}'")),
                "{name}"
            );
        }
    }

    #[test]
    fn replicates_take_fixed_seeds_and_reject_bad_input() {
        let replicates = Replicates::new(3, 9, ReplicateSummary::Median).unwrap();
        assert_eq!(replicates.seeds.len(), 3);
        assert_eq!(
            replicates.seeds,
            Replicates::new(3, 9, ReplicateSummary::Mean).unwrap().seeds
        );
        assert_eq!(replicates.seeds[1], commol_random::replicate_seed(9, 1));
        assert!(Replicates::new(0, 9, ReplicateSummary::Mean).is_err());
        assert!(Replicates::new(2, 9, ReplicateSummary::Quantile(1.5)).is_err());
    }
}
