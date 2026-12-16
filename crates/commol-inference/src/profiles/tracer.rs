//! The profile tracer: one quantity held at values that step away from the
//! fit in both directions, the others fitted again at each value.
//!
//! The step is the adaptive step of Raue et al. (2009): it doubles while the
//! profile rises by less than half the target rise `q · T` (`q = 0.1`, `T`
//! the threshold) and halves when a step rises by more than twice it. Each
//! point starts from a secant prediction of every parameter, extrapolated
//! from the two points before it (from the point before at the first step),
//! as the profile likelihood of Data2Dynamics does; a point of a prediction
//! profile also extrapolates the multiplier of its augmented Lagrangian, and
//! starts from the initial penalty of Algencan. The tracer knows no
//! optimizer and no threshold rule: a subproblem
//! ([`commol_calibration::Subproblem`]) runs the problem's optimizer, and the
//! caller gives the threshold.

use commol_calibration::{
    CalibrationProblem, ConstraintSettings, LossConfig, ObservedDataPoint, OptimizationConfig,
    OptimizationObjective, Subproblem, SubproblemResult, Workspace, optimize_subproblem, predict,
};
use commol_core::{Accuracy, NoSteps, STOPPED, SimulationEngine, Steps};
use commol_random::replicate_seed;
use rayon::prelude::*;

use crate::error::MethodError;
use crate::profiles::verdict::ProfileVerdict;
use crate::transform::on_bound;
use commol_random::Stream;

/// The share of the threshold a step aims to rise by.
const RISE_FRACTION: f64 = 0.1;
/// The first step, as a share of the scale of the quantity.
const INITIAL_STEP: f64 = 1e-2;
/// The smallest step, as a share of the scale of the quantity.
const SMALLEST_STEP: f64 = 1e-8;
/// The largest step of a parameter, as a share of the width of its bounds.
const LARGEST_STEP: f64 = 0.25;
/// The tolerance of a held prediction, as a share of the step.
const CONSTRAINT_TOLERANCE: f64 = 1e-4;
/// How many times a side may miss a held prediction and halve its step;
/// the next miss ends it.
const RETRIES: usize = 4;
/// The outer iterations of a held prediction: the penalty grows tenfold in
/// each one that does not halve the violation, so a prediction still missed
/// after them is out of reach.
const OUTER_ITERATIONS: u64 = 20;

/// What a profile holds fixed.
#[derive(Debug, Clone)]
pub enum ProfiledQuantity {
    /// The parameter at this index of the problem.
    Parameter(usize),
    /// The prediction of this observation, read as an observation is (its
    /// outputs summed, its window, its factor, its background); its value is
    /// not read.
    Prediction(ObservedDataPoint),
}

/// Why one side of a profile ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfileEnd {
    /// The profile rose past the threshold.
    Crossed,
    /// The parameter reached its bound below the threshold.
    Bound,
    /// The side took `max_steps` points below the threshold.
    MaxSteps,
    /// No values within the bounds give the prediction: the constraint
    /// could not be met.
    Unreachable,
}

/// One point of a profile.
#[derive(Debug, Clone, PartialEq)]
pub struct ProfilePoint {
    /// The value the quantity is held at.
    pub value: f64,
    /// The profile statistic: the objective of the refit less that of the
    /// fit.
    pub statistic: f64,
    /// Every parameter of the refit, in problem order.
    pub parameters: Vec<f64>,
    /// The multiplier of a held prediction: minus the slope of the profile.
    pub multiplier: Option<f64>,
    /// Whether the refit converged.
    pub converged: bool,
    /// The first free parameter, by index, that sits on a bound here that
    /// it is not on at the fit ([`on_bound`]): the ridge of the profile has left the
    /// box of the parameters, and the bound, not the data, shapes the rise.
    pub on_bound: Option<usize>,
}

/// The profile of one quantity.
#[derive(Debug, Clone, PartialEq)]
pub struct Profile {
    /// The value of the quantity at the fit.
    pub center: f64,
    /// The threshold of the statistic.
    pub threshold: f64,
    /// The points, by increasing value; the fit is one of them, with
    /// statistic 0.
    pub points: Vec<ProfilePoint>,
    /// Why the side below and the side above the fit end.
    pub ends: [ProfileEnd; 2],
    /// Where the statistic crosses the threshold below and above the fit;
    /// `None` on a side that does not cross. The quadratic through the last
    /// three points of a side gives the crossing, and the line through the
    /// last two when it has no root between them.
    pub interval: [Option<f64>; 2],
    /// The evaluations of the objective, rejected steps included.
    pub evaluations: usize,
    /// For each side that crosses the threshold, the free parameter, by
    /// index, on a bound at the crossing point that it is not on over the
    /// whole side from the fit: the box, not the data, makes the crossing,
    /// and the side counts as open. A parameter that stays on its bound
    /// from the fit to the crossing is not seen.
    pub box_crossings: [Option<usize>; 2],
    /// The error of a refit at the fit ([`ProfileTracer::refit_error`]),
    /// for a profile of a parameter; `None` for a prediction, or when the
    /// profile has no neighbour of the fit or a refit fails.
    pub refit_error: Option<f64>,
}

impl Profile {
    /// The interval of the quantity: where the statistic crosses the
    /// threshold below and above the fit.
    pub fn interval(&self) -> [Option<f64>; 2] {
        self.interval
    }
}

/// How one side of a profile ended: its number of points and why it ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SideEnd {
    /// The number of points of the side.
    pub points: usize,
    /// Why the side ends.
    pub end: ProfileEnd,
}

/// An event of the sides of the profiles ([`ProfileTracer::trace_all`]).
#[derive(Debug, Clone, Copy)]
pub enum SideEvent<'a> {
    /// The sides begin: `total` of them, two per quantity.
    Began {
        /// The number of sides.
        total: usize,
    },
    /// Side `side` of quantity `quantity` finished with `outcome`.
    Finished {
        /// The index of the quantity, in the order of the quantities.
        quantity: usize,
        /// 0 below the fit, 1 above it.
        side: usize,
        /// How the side ended, or why it failed.
        outcome: Result<SideEnd, &'a MethodError>,
    },
}

/// The receiver of the events of the sides.
pub type SideSteps<'s> = dyn for<'e> Steps<SideEvent<'e>> + 's;

/// One side of a profile, outward from the fit.
struct Side {
    points: Vec<ProfilePoint>,
    end: ProfileEnd,
    evaluations: usize,
}

/// Traces the profiles of a problem from a fit.
pub struct ProfileTracer<'a, E: SimulationEngine> {
    pub(crate) problem: &'a CalibrationProblem<E>,
    config: &'a OptimizationConfig,
    pub(crate) fit: Vec<f64>,
    pub(crate) fit_loss: f64,
    seed: u64,
    noise_floor: f64,
    evaluation_floor: Option<f64>,
    pub(crate) stochastic: bool,
}

impl<'a, E> ProfileTracer<'a, E>
where
    E: SimulationEngine + Send + Sync,
{
    /// A tracer of `problem` from the parameter values `fit`, whose
    /// subproblems run the optimizer of `config`. A particle swarm takes the
    /// seed of point `k` of side `d` of quantity `i` from
    /// `replicate_seed(replicate_seed(Stream::ProfileRefits.replicate(seed, i), d), k)`.
    ///
    /// # Errors
    ///
    /// [`MethodError::Invalid`] when `fit` has the wrong length or is not
    /// feasible; [`MethodError::Failed`] when the objective at the fit
    /// fails.
    pub fn new(
        problem: &'a CalibrationProblem<E>,
        config: &'a OptimizationConfig,
        fit: &[f64],
        seed: u64,
    ) -> Result<Self, MethodError> {
        if fit.len() != problem.num_parameters() {
            return Err(MethodError::Invalid(format!(
                "The fit has {} values for {} parameters",
                fit.len(),
                problem.num_parameters()
            )));
        }
        let fit = problem.applied_parameter_values(fit);
        let score = OptimizationObjective::new(problem)
            .score(&fit)
            .map_err(|error| MethodError::Failed(error.to_string()))?;
        if !score.feasible {
            return Err(MethodError::Invalid(
                "The fit a profile starts from is not feasible".to_string(),
            ));
        }
        let stochastic = problem.forward().replicates().is_some();
        let floors = if stochastic {
            None
        } else {
            floors(problem, &fit)
        };
        Ok(Self {
            noise_floor: floors.map_or(0.0, |(first, _)| first),
            evaluation_floor: floors.map(|(_, floor)| floor),
            problem,
            config,
            fit,
            fit_loss: score.cost,
            seed,
            stochastic,
        })
    }

    /// The objective at the fit: the discrepancy, a loss or `−log L`.
    pub fn fit_loss(&self) -> f64 {
        self.fit_loss
    }

    /// The tolerance of the optimizer, `τ`: the `sd_tolerance` of
    /// Nelder-Mead, an absolute amount, since argmin stops when the sample
    /// standard deviation of the costs of the simplex falls below it. For a
    /// particle swarm with the improvement stop rule, the improvement the
    /// rule allows at the objective at the fit, `tol_abs + tol_rel · |f̂|`,
    /// since the swarm stops when its best cost improves by less. A swarm
    /// without that rule has no tolerance on the cost; its tolerance is
    /// `1e-6 · max(1, |f̂|)`. A swarm with a polish ends with Nelder-Mead,
    /// so its tolerance is the `sd_tolerance` of the polish.
    pub fn optimizer_tolerance(&self) -> f64 {
        match self.config {
            OptimizationConfig::NelderMead(config) => config.sd_tolerance,
            OptimizationConfig::ParticleSwarm(config) => {
                match (&config.polish, config.improvement_stop) {
                    (Some(polish), _) => polish.sd_tolerance,
                    (None, Some(stop)) => stop.tolerance(self.fit_loss),
                    (None, None) => 1e-6 * self.fit_loss.abs().max(1.0),
                }
            }
        }
    }

    /// The noise floor `ν₁`: the error of one evaluation of the objective
    /// at the fit, from the accuracy of a run, to first order:
    /// `Σᵢ |∂ℓᵢ/∂mᵢ| · eᵢ`, with `ℓᵢ` the term of observation `i`
    /// ([`CalibrationProblem::term_derivatives`]), `mᵢ` its prediction (the
    /// mean of each part, for an observation of several parts, summed over
    /// them) and `eᵢ = rtol · |mᵢ − bᵢ| + k · atol` the error of a run on it,
    /// for an observation that sums `k` outputs, `bᵢ` its background (the
    /// share of the part); `rtol` is the relative and `atol` the absolute
    /// [`SimulationEngine::accuracy`] of the engine. They are the tolerances
    /// of each step of a solver, so `ν₁` is an estimate, not a bound. 0 when
    /// it cannot be computed: a loss with no term derivatives, or a problem
    /// of replicates.
    pub fn noise_floor(&self) -> f64 {
        self.noise_floor
    }

    /// The floor of a comparison of two evaluations of the objective:
    /// `2 · (ν₁ + ν₂) + 2 · γₙ · Σᵢ |ℓᵢ|`, with `ν₁` the
    /// [`Self::noise_floor`], `ν₂ = Σᵢ ½ · |ℓᵢ''| · eᵢ²` from the expected
    /// curvature of each term (`TermDerivatives::curvature`, an estimate for
    /// a model that is not normal), and `γₙ = n·u / (1 − n·u)` the bound of
    /// the rounding of a sum of `n` terms, `u` the unit roundoff, on the
    /// terms `ℓᵢ` with the constants of `−log L`. `None` when it cannot be
    /// computed, as for a loss with no term derivatives (the mean absolute
    /// error, the root mean squared error of a perfect fit) or a problem of
    /// replicates.
    pub fn evaluation_floor(&self) -> Option<f64> {
        self.evaluation_floor
    }

    /// The numerical tolerance of a profile value, `ε = max(τ, ν)`
    /// ([`Self::optimizer_tolerance`], [`Self::noise_floor`]): a statistic
    /// within it is flat, and a rise within it is no rise.
    pub fn tolerance(&self) -> f64 {
        self.optimizer_tolerance().max(self.noise_floor)
    }

    /// The verdict of `profile` at the tolerance [`Self::tolerance`]
    /// ([`Profile::reading`]), or why it gives none. With a stochastic
    /// engine, a flat profile reads `practically_non_identifiable` and never
    /// `structurally_non_identifiable`: a run of replicates is not a smooth
    /// function of the parameters. So a side at `max_steps` beside a side
    /// that ends at a bound or an unreachable prediction reads
    /// `practically_non_identifiable` there, whatever a longer side shows.
    pub fn verdict(
        &self,
        profile: &Profile,
    ) -> Result<ProfileVerdict, crate::profiles::verdict::NoVerdict> {
        use crate::profiles::verdict::NoVerdict;
        let open = profile
            .effective_ends()
            .iter()
            .any(|end| matches!(end, ProfileEnd::Bound | ProfileEnd::Unreachable));
        match profile.reading(self.tolerance()) {
            Ok(ProfileVerdict::StructurallyNonIdentifiable) if self.stochastic => {
                Ok(ProfileVerdict::PracticallyNonIdentifiable)
            }
            Err(NoVerdict::MaxSteps) if self.stochastic && open => {
                Ok(ProfileVerdict::PracticallyNonIdentifiable)
            }
            reading => reading,
        }
    }

    /// The verdict of `profile` read with its resets
    /// ([`Self::read_structure`]), or why it gives none:
    /// `structurally_non_identifiable` when the resets prove the parameter
    /// non-identifiable, no verdict when they would but a side ends at
    /// `max_steps`, [`Self::verdict`] otherwise.
    pub fn verdict_with(
        &self,
        profile: &Profile,
        structure: Option<&crate::profiles::resets::Structure>,
    ) -> Result<ProfileVerdict, crate::profiles::verdict::NoVerdict> {
        use crate::profiles::resets::{StructuralReading, Undetermined};
        use crate::profiles::verdict::NoVerdict;
        match structure.map(|structure| structure.verdict) {
            Some(Ok(StructuralReading::NonIdentifiable)) => {
                Ok(ProfileVerdict::StructurallyNonIdentifiable)
            }
            Some(Err(Undetermined::MaxSteps)) => Err(NoVerdict::MaxSteps),
            _ => self.verdict(profile),
        }
    }

    /// The error of a refit at the fit, `|δ|`: the parameter at `index`
    /// held at its fitted value and the others fitted again from the
    /// nearest point of each side of `profile`, the largest
    /// `|refit − objective at the fit|`. A diagnostic of the optimizer: a
    /// value above [`Self::tolerance`] says that refits are less accurate
    /// than the tolerance. `None` when the profile has no neighbour or a
    /// refit fails.
    pub fn refit_error(&self, index: usize, profile: &Profile) -> Option<f64> {
        let center = self.fit[index];
        let subproblem = Subproblem::fix_parameter(self.problem, index, center).ok()?;
        let sides = profile.sides();
        let mut largest: Option<f64> = None;
        for neighbour in sides.iter().filter_map(|side| side.first()) {
            let mut start = neighbour.parameters.clone();
            start[index] = center;
            let refit = optimize_subproblem(&subproblem, self.config, &start, self.seed).ok()?;
            let error = (refit.fit.final_loss - self.fit_loss).abs();
            largest = Some(largest.map_or(error, |kept: f64| kept.max(error)));
        }
        largest
    }

    /// The value of `quantity` at the fit.
    ///
    /// # Errors
    ///
    /// [`MethodError::Invalid`] when the index is not a parameter of the
    /// problem, or the prediction is not valid for it.
    pub fn center(&self, quantity: &ProfiledQuantity) -> Result<f64, MethodError> {
        match quantity {
            ProfiledQuantity::Parameter(index) => self.fit.get(*index).copied().ok_or_else(|| {
                MethodError::Invalid(format!(
                    "Parameter {index} does not exist; the problem has {}",
                    self.problem.num_parameters()
                ))
            }),
            ProfiledQuantity::Prediction(spec) => {
                predict(self.problem, spec, &self.fit).map_err(MethodError::Invalid)
            }
        }
    }

    /// The profile of `quantity` up to `threshold` on the statistic, with at
    /// most `max_steps` points on each side; a profile of a parameter holds
    /// the error of a refit at the fit ([`Profile::refit_error`]).
    ///
    /// # Errors
    ///
    /// As [`Self::center`], and [`MethodError::Failed`] when a subproblem
    /// fails for a reason no point avoids.
    pub fn trace(
        &self,
        quantity: &ProfiledQuantity,
        threshold: f64,
        max_steps: usize,
    ) -> Result<Profile, MethodError> {
        self.trace_all(
            std::slice::from_ref(quantity),
            &[threshold],
            max_steps,
            &NoSteps,
        )
        .pop()
        .expect("one profile per quantity")
    }

    /// The profile of each of `quantities` up to its threshold, every side
    /// of every quantity in parallel; each is a result as of [`Self::trace`].
    /// It sends one [`SideEvent::Began`] to `steps`, then one
    /// [`SideEvent::Finished`] per side, from the thread that walked it, as
    /// soon as it ends; a side of a quantity with no center fails at once.
    ///
    /// # Panics
    ///
    /// Panics when `thresholds` does not hold one threshold per quantity.
    pub fn trace_all(
        &self,
        quantities: &[ProfiledQuantity],
        thresholds: &[f64],
        max_steps: usize,
        steps: &SideSteps<'_>,
    ) -> Vec<Result<Profile, MethodError>> {
        assert_eq!(
            quantities.len(),
            thresholds.len(),
            "one threshold per quantity"
        );
        let centers: Vec<Result<f64, MethodError>> =
            quantities.iter().map(|q| self.center(q)).collect();
        steps.send(SideEvent::Began {
            total: 2 * quantities.len(),
        });
        let sides: Vec<Result<Side, MethodError>> = (0..2 * quantities.len())
            .into_par_iter()
            .map(|task| {
                let index = task / 2;
                let side = if steps.stopped() {
                    Err(MethodError::Failed(STOPPED.to_string()))
                } else {
                    centers[index].clone().and_then(|center| {
                        self.walk(
                            &quantities[index],
                            index as u64,
                            task % 2,
                            center,
                            thresholds[index],
                            max_steps,
                        )
                    })
                };
                steps.send(SideEvent::Finished {
                    quantity: index,
                    side: task % 2,
                    outcome: side.as_ref().map(|side| SideEnd {
                        points: side.points.len(),
                        end: side.end,
                    }),
                });
                side
            })
            .collect();
        let mut sides = sides.into_iter();
        let joined: Vec<(Option<usize>, Result<Profile, MethodError>)> = centers
            .into_iter()
            .zip(thresholds)
            .enumerate()
            .map(|(index, (center, &threshold))| {
                let below = sides.next().expect("two sides per quantity");
                let above = sides.next().expect("two sides per quantity");
                let held = match &quantities[index] {
                    ProfiledQuantity::Parameter(j) => Some(*j),
                    ProfiledQuantity::Prediction(_) => None,
                };
                let profile = center
                    .and_then(|center| Ok(self.join(held, center, threshold, below?, above?)));
                (held, profile)
            })
            .collect();
        joined
            .into_par_iter()
            .map(|(held, profile)| {
                let mut profile = profile?;
                if let Some(index) = held {
                    profile.refit_error = self.refit_error(index, &profile);
                }
                Ok(profile)
            })
            .collect()
    }

    /// The point of the fit, and both sides, as one profile.
    fn join(
        &self,
        held: Option<usize>,
        center: f64,
        threshold: f64,
        below: Side,
        above: Side,
    ) -> Profile {
        let fit = ProfilePoint {
            value: center,
            statistic: 0.0,
            parameters: self.fit.clone(),
            multiplier: None,
            converged: true,
            on_bound: None,
        };
        let interval = [&below, &above].map(|side| {
            (side.end == ProfileEnd::Crossed).then(|| crossing(&fit, &side.points, threshold))
        });
        let ends = [below.end, above.end];
        let box_crossings = [&below, &above].map(|side| {
            (side.end == ProfileEnd::Crossed)
                .then(|| self.box_crossing(held, &fit, &side.points))
                .flatten()
        });
        let evaluations = below.evaluations + above.evaluations;
        let mut points: Vec<ProfilePoint> = below.points.into_iter().rev().collect();
        points.push(fit);
        points.extend(above.points);
        Profile {
            center,
            threshold,
            points,
            ends,
            interval,
            evaluations,
            box_crossings,
            refit_error: None,
        }
    }

    /// Walk one side of `quantity` from `center`: below it for `side` 0,
    /// above it for 1.
    fn walk(
        &self,
        quantity: &ProfiledQuantity,
        stream: u64,
        side: usize,
        center: f64,
        threshold: f64,
        max_steps: usize,
    ) -> Result<Side, MethodError> {
        let direction = if side == 0 { -1.0 } else { 1.0 };
        let (scale, limit, largest) = match quantity {
            ProfiledQuantity::Parameter(index) => {
                let (lo, hi) = self.problem.parameter_bounds()[*index];
                let width = hi - lo;
                (width, if side == 0 { lo } else { hi }, LARGEST_STEP * width)
            }
            ProfiledQuantity::Prediction(spec) => {
                // The background is known, so a step is a share of what the
                // model gives.
                let given = (center - spec.background).abs();
                let scale = if given == 0.0 { 1.0 } else { given };
                (scale, direction * f64::INFINITY, f64::INFINITY)
            }
        };
        let control = threshold.max(self.tolerance());
        let smallest = SMALLEST_STEP * scale;
        let mut step = INITIAL_STEP * scale;
        let mut previous: Option<ProfilePoint> = None;
        let mut current = ProfilePoint {
            value: center,
            statistic: 0.0,
            parameters: self.fit.clone(),
            multiplier: matches!(quantity, ProfiledQuantity::Prediction(_)).then_some(0.0),
            converged: true,
            on_bound: None,
        };
        let mut points = Vec::new();
        let mut evaluations = 0;
        let mut attempt = 0;
        let mut misses = 0;
        let stream_seed = replicate_seed(
            Stream::ProfileRefits.replicate(self.seed, stream),
            side as u64,
        );
        let end = loop {
            if points.len() >= max_steps {
                break ProfileEnd::MaxSteps;
            }
            let mut value = current.value + direction * step;
            let at_limit = direction * (value - limit) >= 0.0;
            if at_limit {
                value = limit;
            }
            if value == current.value {
                break ProfileEnd::Bound;
            }
            let start = self.secant(quantity, previous.as_ref(), &current, value);
            let seed = replicate_seed(stream_seed, attempt);
            attempt += 1;
            let result = match quantity {
                ProfiledQuantity::Parameter(index) => {
                    let subproblem = Subproblem::fix_parameter(self.problem, *index, value)
                        .map_err(MethodError::Invalid)?;
                    optimize_subproblem(&subproblem, self.config, &start.parameters, seed)
                        .map_err(MethodError::Failed)?
                }
                ProfiledQuantity::Prediction(spec) => {
                    let settings = ConstraintSettings {
                        tolerance: CONSTRAINT_TOLERANCE * step,
                        max_outer_iterations: OUTER_ITERATIONS,
                        multiplier: start.multiplier,
                        penalty: None,
                    };
                    let subproblem = Subproblem::fix_prediction(self.problem, spec, value)
                        .and_then(|subproblem| subproblem.with_settings(settings))
                        .map_err(MethodError::Invalid)?;
                    optimize_subproblem(&subproblem, self.config, &start.parameters, seed)
                        .map_err(MethodError::Failed)?
                }
            };
            evaluations += result.evaluations;
            if !held(&result, value, step) {
                misses += 1;
                if misses > RETRIES || step <= smallest {
                    break ProfileEnd::Unreachable;
                }
                step = (step / 2.0).max(smallest);
                continue;
            }
            let statistic = result.fit.final_loss - self.fit_loss;
            let rise = statistic - current.statistic;
            if rise > 2.0 * RISE_FRACTION * control && step > smallest {
                step = (step / 2.0).max(smallest);
                continue;
            }
            let point = ProfilePoint {
                value,
                statistic,
                multiplier: result.multiplier,
                converged: result.fit.converged,
                on_bound: self.on_bound(quantity, &result.fit.best_parameters),
                parameters: result.fit.best_parameters,
            };
            points.push(point.clone());
            previous = Some(std::mem::replace(&mut current, point));
            if statistic > threshold {
                break ProfileEnd::Crossed;
            }
            if at_limit {
                break ProfileEnd::Bound;
            }
            if rise < RISE_FRACTION * control / 2.0 {
                step = (2.0 * step).min(largest);
            }
        };
        Ok(Side {
            points,
            end,
            evaluations,
        })
    }

    /// The first free parameter of `parameters` on a bound ([`on_bound`])
    /// that the fit is not on; the held parameter of a parameter profile is
    /// not free.
    fn on_bound(&self, quantity: &ProfiledQuantity, parameters: &[f64]) -> Option<usize> {
        let held = match quantity {
            ProfiledQuantity::Parameter(index) => Some(*index),
            ProfiledQuantity::Prediction(_) => None,
        };
        let bounds = self.problem.parameter_bounds();
        (0..parameters.len()).find(|&i| {
            let now = on_bound(parameters[i], bounds[i]);
            Some(i) != held && now.is_some() && now != on_bound(self.fit[i], bounds[i])
        })
    }

    /// The free parameter that makes a side cross the threshold by reaching
    /// a bound: on a bound at the crossing point (the last of `side`, which
    /// runs outward from `fit`), and off that bound at the fit or at some
    /// point between.
    fn box_crossing(
        &self,
        held: Option<usize>,
        fit: &ProfilePoint,
        side: &[ProfilePoint],
    ) -> Option<usize> {
        let (crossing, before) = side.split_last()?;
        let bounds = self.problem.parameter_bounds();
        (0..crossing.parameters.len()).find(|&i| {
            let bound = on_bound(crossing.parameters[i], bounds[i]);
            Some(i) != held
                && bound.is_some()
                && std::iter::once(fit)
                    .chain(before)
                    .any(|point| on_bound(point.parameters[i], bounds[i]) != bound)
        })
    }

    /// The start of the point at `value`: every parameter and the multiplier
    /// extrapolated along the line through the two points before, or those
    /// of the point before at the first step; parameters clamped to their
    /// bounds, and a held parameter at `value`.
    fn secant(
        &self,
        quantity: &ProfiledQuantity,
        previous: Option<&ProfilePoint>,
        current: &ProfilePoint,
        value: f64,
    ) -> ProfilePoint {
        let ratio = previous.map_or(0.0, |p| (value - current.value) / (current.value - p.value));
        let extrapolate = |now: f64, before: Option<f64>| match before {
            Some(before) => now + (now - before) * ratio,
            None => now,
        };
        let parameters: Vec<f64> = current
            .parameters
            .iter()
            .enumerate()
            .map(|(i, &now)| extrapolate(now, previous.map(|p| p.parameters[i])))
            .collect();
        let mut parameters = self.problem.applied_parameter_values(&parameters);
        if let ProfiledQuantity::Parameter(index) = quantity {
            parameters[*index] = value;
        }
        ProfilePoint {
            value,
            statistic: 0.0,
            parameters,
            multiplier: current
                .multiplier
                .map(|now| extrapolate(now, previous.and_then(|p| p.multiplier))),
            converged: false,
            on_bound: None,
        }
    }
}

/// The error of the mean `mean` of a part of `obs` from a run whose outputs
/// have the accuracy `relative` and `absolute`: the relative error of what
/// the run gives, the mean less its background, which is exact, and the
/// absolute error of each output times its coefficient.
fn prediction_error(obs: &ObservedDataPoint, mean: f64, relative: f64, absolute: f64) -> f64 {
    relative * (mean - obs.part_background()).abs()
        + obs.output_coefficients().iter().sum::<f64>() * absolute
}

/// The noise floor `ν₁` and the evaluation floor of the objective at `fit`
/// ([`ProfileTracer::noise_floor`], [`ProfileTracer::evaluation_floor`]);
/// `None` when the term derivatives cannot be computed.
fn floors<E: SimulationEngine>(problem: &CalibrationProblem<E>, fit: &[f64]) -> Option<(f64, f64)> {
    let mut workspace = Workspace::default();
    let predictions = problem
        .forward()
        .run_observed(fit, &mut workspace)
        .ok()?
        .to_vec();
    let parts = workspace.parts.clone();
    let terms = problem.term_derivatives(fit, &predictions, &parts).ok()?;
    let engine = problem.forward().base_engine();
    let Accuracy { relative, absolute } = engine.accuracy();
    // The error of the mean of each part, observation after observation, in
    // the unit of the mean, as the derivatives of its term are
    // (`TermDerivatives::units`): the square of an error in the units of a
    // large scale can be above the largest number.
    let mut means = parts.iter();
    let errors: Vec<Vec<f64>> = problem
        .observed_data()
        .iter()
        .zip(&terms)
        .map(|(obs, term)| {
            means
                .by_ref()
                .take(term.parts)
                .zip(&term.units)
                .map(|(&mean, &unit)| {
                    libm::ldexp(prediction_error(obs, mean, relative, absolute), -unit)
                })
                .collect()
        })
        .collect();
    let first: f64 = terms
        .iter()
        .zip(&errors)
        .flat_map(|(term, errors)| {
            errors
                .iter()
                .enumerate()
                .map(|(t, error)| term.gradient[t].abs() * error)
        })
        .sum();
    let second: f64 = terms
        .iter()
        .zip(&errors)
        .flat_map(|(term, errors)| {
            let size = term.gradient.len();
            // A part of exact mean has no error to curve: its information
            // can be infinite (a mean of 0 of a count model).
            errors
                .iter()
                .enumerate()
                .filter(|(_, error)| **error != 0.0)
                .map(move |(t, error)| 0.5 * term.curvature[t * size + t].abs() * error * error)
        })
        .sum();
    let n = predictions.len() as f64;
    let unit = f64::EPSILON / 2.0;
    let gamma = n * unit / (1.0 - n * unit);
    let magnitude = term_magnitude(problem, fit, &predictions, &mut workspace)?;
    Some((first, 2.0 * (first + second) + 2.0 * gamma * magnitude))
}

/// `Σᵢ |ℓᵢ|`, the terms of the objective at `fit`: the weighted log
/// densities with their constants for observation models; for a loss, the
/// weighted squares `S`, times the derivative `1/(2√(W S))` of the root for
/// the root mean squared error, which is half of it: the loss of the run
/// ([`commol_calibration::Discrepancy::of_run`]), whatever the unit of its
/// residuals. `None` when
/// the log densities cannot be computed. Only [`floors`] calls it, after the
/// term derivatives, which the mean absolute error has not.
fn term_magnitude<E: SimulationEngine>(
    problem: &CalibrationProblem<E>,
    fit: &[f64],
    predictions: &[f64],
    workspace: &mut Workspace,
) -> Option<f64> {
    let discrepancy = problem.discrepancy();
    if discrepancy.likelihood().is_some() {
        let terms = problem.pointwise_log_likelihood(fit, workspace).ok()?;
        return Some(terms.iter().map(|term| term.abs()).sum());
    }
    let loss = discrepancy.of_run(fit, predictions, &[]).ok()?;
    match discrepancy.loss()? {
        LossConfig::SumSquaredError => Some(loss),
        LossConfig::RootMeanSquaredError => Some(0.5 * loss),
        // coverage: invariant, floors returns first, as this loss has no term derivatives
        LossConfig::MeanAbsoluteError => {
            unreachable!("the mean absolute error has no term derivatives")
        }
    }
}

/// Whether a refit holds its quantity: always for a parameter; for a
/// prediction, when it is within a thousandth of the step of its value.
fn held(result: &SubproblemResult, value: f64, step: f64) -> bool {
    match result.multiplier {
        None => true,
        Some(_) => result
            .prediction
            .is_some_and(|g| (g - value).abs() <= 10.0 * CONSTRAINT_TOLERANCE * step),
    }
}

/// Where a side crosses `threshold`: the root, between its last two points,
/// of the quadratic through its last three (the fit counts as the first),
/// or of the line through its last two.
fn crossing(fit: &ProfilePoint, side: &[ProfilePoint], threshold: f64) -> f64 {
    let mut outward: Vec<&ProfilePoint> = vec![fit];
    outward.extend(side);
    let n = outward.len();
    let (inside, outside) = (outward[n - 2], outward[n - 1]);
    let line = || {
        inside.value
            + (threshold - inside.statistic) * (outside.value - inside.value)
                / (outside.statistic - inside.statistic)
    };
    if n < 3 {
        return line();
    }
    let first = outward[n - 3];
    quadratic_root(
        [first.value, inside.value, outside.value],
        [first.statistic, inside.statistic, outside.statistic],
        threshold,
    )
    .unwrap_or_else(line)
}

/// The root of `q(x) = level` between `x[1]` and `x[2]`, where `q` is the
/// quadratic through the three points; `None` when it has none there.
fn quadratic_root(x: [f64; 3], y: [f64; 3], level: f64) -> Option<f64> {
    let d1 = (y[1] - y[0]) / (x[1] - x[0]);
    let d2 = ((y[2] - y[1]) / (x[2] - x[1]) - d1) / (x[2] - x[0]);
    // q(x) = y0 + d1 (x − x0) + d2 (x − x0)(x − x1) = a x² + b x + c.
    let a = d2;
    let b = d1 - d2 * (x[0] + x[1]);
    let c = y[0] - d1 * x[0] + d2 * x[0] * x[1] - level;
    let (lo, hi) = (x[1].min(x[2]), x[1].max(x[2]));
    let inside = |root: f64| (lo..=hi).contains(&root).then_some(root);
    if a.abs() <= f64::EPSILON * (b.abs() + c.abs()) {
        return if b == 0.0 { None } else { inside(-c / b) };
    }
    let discriminant = b * b - 4.0 * a * c;
    if discriminant < 0.0 {
        return None;
    }
    let root = discriminant.sqrt();
    // The stable pair of roots.
    let q = -0.5 * (b + b.signum() * root);
    let roots = [q / a, if q == 0.0 { f64::NAN } else { c / q }];
    roots.into_iter().find_map(inside)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_absolute_error_of_a_prediction_counts_each_output_by_its_coefficient() {
        let mut obs = ObservedDataPoint::of_sum(
            1.0,
            "seen".to_string(),
            vec!["A".to_string(), "B".to_string()],
            0.0,
        );
        // A plain sum counts one absolute error per output.
        assert_eq!(prediction_error(&obs, -10.0, 0.1, 0.5), 2.0);

        obs.coefficients = Some(vec![1.0, 0.6]);

        // 0.1 · 10 + (1 + 0.6) · 0.5.
        assert!((prediction_error(&obs, -10.0, 0.1, 0.5) - 1.8).abs() < 1e-12);
    }

    #[test]
    fn a_background_has_no_error() {
        let plain = ObservedDataPoint::with_window(6.0, "A".to_string(), 0.0, 6.0);
        let with = ObservedDataPoint {
            background: 6.0,
            parts: 3,
            ..plain.clone()
        };

        // Each part has 2 of the background, so a part of mean 12 reads 10 of
        // the run: 0.1 · 10 + 0.5.
        assert_eq!(prediction_error(&plain, 10.0, 0.1, 0.5), 1.5);
        assert_eq!(prediction_error(&with, 12.0, 0.1, 0.5), 1.5);
        // Where an exact run gives 0, the mean is the background, exact.
        assert_eq!(prediction_error(&with, 2.0, 0.1, 0.0), 0.0);
    }

    #[test]
    fn the_root_of_a_quadratic_is_found_between_its_last_two_points() {
        // y = (x − 1)², crossing 4 at x = 3 (and at −1, outside).
        let root = quadratic_root([1.0, 2.0, 3.5], [0.0, 1.0, 6.25], 4.0).unwrap();
        assert!((root - 3.0).abs() < 1e-12, "{root}");
        // The same profile walked downwards crosses at −1.
        let root = quadratic_root([1.0, 0.0, -1.5], [0.0, 1.0, 6.25], 4.0).unwrap();
        assert!((root + 1.0).abs() < 1e-12, "{root}");
        // A line has its one root.
        let root = quadratic_root([0.0, 1.0, 2.0], [0.0, 1.0, 2.0], 1.5).unwrap();
        assert!((root - 1.5).abs() < 1e-12, "{root}");
        // No root between the last two points, or none at all.
        assert_eq!(quadratic_root([0.0, 1.0, 2.0], [0.0, 1.0, 2.0], 3.0), None);
        assert_eq!(quadratic_root([0.0, 1.0, 2.0], [5.0, 6.0, 9.0], 1.0), None);
        assert_eq!(quadratic_root([0.0, 1.0, 2.0], [5.0, 5.0, 5.0], 3.0), None);
    }
}
