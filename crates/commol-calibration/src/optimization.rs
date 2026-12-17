//! Optimizers of a calibration problem: Nelder-Mead and particle swarm.
//!
//! Each optimizer minimizes the [`OptimizationObjective`] of a problem from a
//! start point. A particle swarm draws every random number from a
//! [`Generator`] of the seed its caller gives. Nothing here writes to
//! standard output or standard error: a caller that wants progress passes an
//! observer ([`crate::optimize_starts_with_observer`]).

use argmin::core::observers::{Observe, ObserverMode};
use argmin::core::{
    BoundedProblem, CostFunction, Error, Executor, IterState, Operator, PopulationState, SendAlias,
    SineTransform, State, SyncAlias, TerminationReason, TerminationStatus,
};
use std::borrow::Borrow;

use argmin::solver::augmentedlagrangian::{AugmentedLagrangian, AugmentedLagrangianState};
use argmin::solver::neldermead::NelderMead;
use argmin::solver::particleswarm::{
    InitializationStrategy as ArgminInitializationStrategy,
    MutationApplication as ArgminMutationApplication, MutationStrategy as ArgminMutationStrategy,
    Particle, ParticleSwarm,
};
use commol_core::SimulationEngine;
use commol_random::{Generator, replicate_seed};

use crate::calibration_problem::CalibrationProblem;
use crate::objective::{OptimizationObjective, Recorded};
use crate::ranges;
use crate::starts::start_seed;
use crate::subproblem::{
    ConstraintSettings, Fixed, FixedParameter, PredictionCost, Subproblem, SubproblemResult,
};
use crate::types::{
    CalibrationEvaluation, CalibrationResult, CalibrationResultWithHistory, ParameterScale,
};

/// Configuration for Nelder-Mead optimization
#[derive(Debug, Clone)]
pub struct NelderMeadConfig {
    /// Maximum number of iterations
    pub max_iterations: u64,

    /// The run stops when the sample standard deviation of the costs of the
    /// simplex falls below it. Must be non-negative; defaults to 1e-6.
    pub sd_tolerance: f64,

    /// Size of the initial simplex, as a fraction of each parameter's bound
    /// width. Each vertex moves one parameter by this fraction from the start
    /// value (towards the farther bound when the step would leave the bounds).
    /// Must be in (0, 1]; defaults to 0.1.
    pub initial_simplex_size: f64,

    /// Reflection parameter (alpha)
    /// Must be > 0, defaults to 1.0
    pub alpha: Option<f64>,

    /// Expansion parameter (gamma)
    /// Must be > 1, defaults to 2.0
    pub gamma: Option<f64>,

    /// Contraction parameter (rho)
    /// Must be in (0, 0.5], defaults to 0.5
    pub rho: Option<f64>,

    /// Shrinking parameter (sigma)
    /// Must be in (0, 1], defaults to 0.5
    pub sigma: Option<f64>,
}

impl NelderMeadConfig {
    /// Check each setting with its rule ([`crate::ranges`]).
    ///
    /// # Errors
    ///
    /// Returns the message of the rule of the first setting outside its
    /// range.
    pub fn check_ranges(&self) -> Result<(), String> {
        ranges::MAX_ITERATIONS.check(self.max_iterations)?;
        ranges::SD_TOLERANCE.check(self.sd_tolerance)?;
        ranges::INITIAL_SIMPLEX_SIZE.check(self.initial_simplex_size)?;
        [
            (ranges::ALPHA, self.alpha),
            (ranges::GAMMA, self.gamma),
            (ranges::RHO, self.rho),
            (ranges::SIGMA, self.sigma),
        ]
        .into_iter()
        .filter_map(|(rule, value)| value.map(|value| (rule, value)))
        .try_for_each(|(rule, value)| rule.check(value))
    }
}

impl Default for NelderMeadConfig {
    fn default() -> Self {
        Self {
            max_iterations: 1000,
            sd_tolerance: 1e-6,
            initial_simplex_size: 0.1,
            alpha: None, // Use argmin's default: 1.0
            gamma: None, // Use argmin's default: 2.0
            rho: None,   // Use argmin's default: 0.5
            sigma: None, // Use argmin's default: 0.5
        }
    }
}

/// Inertia weight strategy for PSO
#[derive(Debug, Clone)]
pub enum InertiaWeightStrategy {
    /// Constant inertia weight ([`Self::DEFAULT_FACTOR`] when no strategy
    /// is set)
    Constant(f64),
    /// Chaotic inertia weight using logistic map
    Chaotic {
        /// Lowest inertia weight.
        w_min: f64,
        /// Highest inertia weight; greater than `w_min`.
        w_max: f64,
    },
}

impl InertiaWeightStrategy {
    /// The constant weight of canonical PSO, `1/(2 ln 2) ≈ 0.72135`: the
    /// weight of a swarm with no inertia strategy (argmin's default).
    pub const DEFAULT_FACTOR: f64 = 1.0 / (2.0 * std::f64::consts::LN_2);
}

/// Acceleration coefficient strategy for PSO
#[derive(Debug, Clone)]
pub enum AccelerationStrategy {
    /// Constant coefficients ([`Self::DEFAULT_COEFFICIENT`] for both when
    /// no strategy is set)
    Constant {
        /// Pull towards each particle's best position (c1).
        cognitive: f64,
        /// Pull towards the swarm's best position (c2).
        social: f64,
    },
    /// Time-Varying Acceleration Coefficients (TVAC)
    TimeVarying {
        /// Cognitive coefficient at the first iteration.
        c1_initial: f64,
        /// Cognitive coefficient at the last iteration.
        c1_final: f64,
        /// Social coefficient at the first iteration.
        c2_initial: f64,
        /// Social coefficient at the last iteration.
        c2_final: f64,
    },
}

impl AccelerationStrategy {
    /// The cognitive and the social coefficient of canonical PSO,
    /// `0.5 + ln 2 ≈ 1.19315`: the coefficients of a swarm with no
    /// acceleration strategy (argmin's default).
    pub const DEFAULT_COEFFICIENT: f64 = 0.5 + std::f64::consts::LN_2;
}

/// Particle initialization strategy
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InitializationStrategy {
    /// Standard uniform random initialization (default)
    UniformRandom,
    /// Latin Hypercube Sampling - ensures uniform distribution across search space
    LatinHypercube,
    /// Opposition-Based Learning - generates both random and opposite positions, selects best
    OppositionBased,
}

/// Mutation strategy for avoiding local optima
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MutationStrategy {
    /// No mutation (default)
    None,
    /// Gaussian mutation with specified standard deviation
    Gaussian(f64),
    /// Cauchy mutation with specified scale parameter
    Cauchy(f64),
}

/// Determines which particles to apply mutation to
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MutationApplication {
    /// No mutation application (default)
    None,
    /// Apply mutation only to the global best particle (most efficient)
    GlobalBestOnly,
    /// Apply mutation to all particles (maximum diversity)
    AllParticles,
    /// Apply mutation only to particles with below-average fitness (balanced approach)
    BelowAverage,
}

/// Configuration for Particle Swarm Optimization
#[derive(Debug, Clone)]
pub struct ParticleSwarmConfig {
    /// Number of particles in the swarm
    pub particles: usize,

    /// Maximum number of iterations
    pub max_iterations: u64,

    /// Target cost (convergence criterion)
    /// Optimization stops when cost reaches this value
    pub target_cost: Option<f64>,

    /// Inertia weight strategy (constant or chaotic)
    /// `None` is [`InertiaWeightStrategy::DEFAULT_FACTOR`], constant.
    pub inertia_strategy: Option<InertiaWeightStrategy>,

    /// Acceleration coefficient strategy (constant or time-varying)
    /// `None` is [`AccelerationStrategy::DEFAULT_COEFFICIENT`] for both,
    /// constant.
    pub acceleration_strategy: Option<AccelerationStrategy>,

    /// Particle initialization strategy
    /// Defaults to UniformRandom
    pub initialization_strategy: InitializationStrategy,

    /// Velocity clamping factor (as fraction of search space range, None = disabled)
    /// Typical values: 0.1 to 0.2
    pub velocity_clamp_factor: Option<f64>,

    /// Threshold below which velocity is considered near-zero and should be reinitialized
    /// None = disabled. Typical values: 0.001 to 0.01
    pub velocity_mutation_threshold: Option<f64>,

    /// Mutation strategy to help escape local optima
    pub mutation_strategy: MutationStrategy,

    /// Mutation probability (applied per iteration, 0.0 to 1.0)
    pub mutation_probability: f64,

    /// Which particles to apply mutation to
    pub mutation_application: MutationApplication,

    /// Stop when the best cost stops improving (None = disabled)
    pub improvement_stop: Option<ImprovementStop>,

    /// Stop when the swarm has gathered around the best position: the
    /// largest distance of a particle from the best position, divided by the
    /// size of the search box, is at most this tolerance (None = disabled).
    /// Must be non-negative.
    pub radius_stop: Option<f64>,

    /// Nelder-Mead from the best point of the swarm, when set: the run ends
    /// with the point, the loss and the convergence of Nelder-Mead, and its
    /// iterations count both stages (None = the swarm alone).
    pub polish: Option<Box<NelderMeadConfig>>,
}

/// The improvement stop rule of a swarm: the run stops when the best cost
/// improved by at most `tol_abs + tol_rel · |best cost|` over the last
/// `window` iterations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImprovementStop {
    /// Iterations over which the improvement is measured; greater than 0.
    pub window: u64,
    /// Absolute tolerance on the improvement; non-negative.
    pub tol_abs: f64,
    /// Tolerance on the improvement relative to the best cost; non-negative.
    pub tol_rel: f64,
}

impl ImprovementStop {
    /// The improvement the rule allows at a best cost of `cost`:
    /// `tol_abs + tol_rel · |cost|`.
    pub fn tolerance(&self, cost: f64) -> f64 {
        self.tol_abs + self.tol_rel * cost.abs()
    }
}

impl ParticleSwarmConfig {
    /// Check each setting with its rule ([`crate::ranges`]).
    ///
    /// # Errors
    ///
    /// Returns the message of the rule of the first setting outside its
    /// range.
    pub fn check_ranges(&self) -> Result<(), String> {
        ranges::PARTICLES.check(self.particles)?;
        ranges::MAX_ITERATIONS.check(self.max_iterations)?;
        let mut reals = Vec::new();
        match self.inertia_strategy {
            Some(InertiaWeightStrategy::Constant(factor)) => {
                reals.push((ranges::INERTIA_FACTOR, factor))
            }
            Some(InertiaWeightStrategy::Chaotic { w_min, w_max }) => {
                reals.extend([(ranges::INERTIA_MIN, w_min), (ranges::INERTIA_MAX, w_max)]);
            }
            None => {}
        }
        match self.acceleration_strategy {
            Some(AccelerationStrategy::Constant { cognitive, social }) => {
                reals.extend([(ranges::COGNITIVE, cognitive), (ranges::SOCIAL, social)]);
            }
            Some(AccelerationStrategy::TimeVarying {
                c1_initial,
                c1_final,
                c2_initial,
                c2_final,
            }) => reals.extend([
                (ranges::COGNITIVE_INITIAL, c1_initial),
                (ranges::COGNITIVE_FINAL, c1_final),
                (ranges::SOCIAL_INITIAL, c2_initial),
                (ranges::SOCIAL_FINAL, c2_final),
            ]),
            None => {}
        }
        if let MutationStrategy::Gaussian(scale) | MutationStrategy::Cauchy(scale) =
            self.mutation_strategy
        {
            reals.push((ranges::MUTATION_SCALE, scale));
        }
        reals.push((ranges::MUTATION_PROBABILITY, self.mutation_probability));
        reals.extend(
            [
                (ranges::VELOCITY_CLAMP_FACTOR, self.velocity_clamp_factor),
                (
                    ranges::VELOCITY_MUTATION_THRESHOLD,
                    self.velocity_mutation_threshold,
                ),
                (ranges::RADIUS_TOL, self.radius_stop),
            ]
            .into_iter()
            .filter_map(|(rule, value)| value.map(|value| (rule, value))),
        );
        if let Some(polish) = &self.polish {
            polish.check_ranges()?;
        }
        if let Some(stop) = self.improvement_stop {
            ranges::IMPROVEMENT_WINDOW.check(stop.window)?;
            reals.extend([
                (ranges::IMPROVEMENT_TOL_ABS, stop.tol_abs),
                (ranges::IMPROVEMENT_TOL_REL, stop.tol_rel),
            ]);
        }
        reals
            .into_iter()
            .try_for_each(|(rule, value)| rule.check(value))
    }
}

impl Default for ParticleSwarmConfig {
    fn default() -> Self {
        Self {
            particles: 20,
            max_iterations: 1000,
            target_cost: None,
            inertia_strategy: None,      // Use argmin's default
            acceleration_strategy: None, // Use argmin's default
            initialization_strategy: InitializationStrategy::UniformRandom,
            velocity_clamp_factor: None,
            velocity_mutation_threshold: None,
            mutation_strategy: MutationStrategy::None,
            mutation_probability: 0.0,
            mutation_application: MutationApplication::None,
            improvement_stop: None,
            radius_stop: None,
            polish: None,
        }
    }
}

/// Algorithm-specific optimization configuration
#[derive(Debug, Clone)]
pub enum OptimizationConfig {
    /// Nelder-Mead simplex method (gradient-free)
    /// Good for: 2-10 parameters, non-smooth objectives
    /// Most reliable for compartment models
    NelderMead(NelderMeadConfig),

    /// Particle Swarm Optimization (gradient-free, global search)
    /// Good for: Multiple local minima, parallelizable
    /// Use when you suspect multiple local optima
    ParticleSwarm(ParticleSwarmConfig),
}

/// Minimize the objective of `problem` from its initial guess: start 0 of
/// the multi-start optimization seeded with `seed`
/// ([`crate::optimize_starts`]).
///
/// # Errors
///
/// Returns a message when the configuration is not valid, or the engine or
/// a constraint cannot be evaluated.
pub fn optimize<E: SimulationEngine + Sync>(
    problem: &CalibrationProblem<E>,
    config: &OptimizationConfig,
    seed: u64,
) -> Result<CalibrationResult, String> {
    optimize_from(
        problem,
        config,
        &problem.initial_parameters(),
        start_seed(seed, 0),
    )
}

/// Minimize the objective of `problem` from `start`.
///
/// Nelder-Mead builds its simplex around `start`. A particle swarm draws its
/// population over the bounds with the generator of `seed`.
///
/// # Errors
///
/// As [`optimize`].
pub fn optimize_from<E: SimulationEngine + Sync>(
    problem: &CalibrationProblem<E>,
    config: &OptimizationConfig,
    start: &[f64],
    seed: u64,
) -> Result<CalibrationResult, String> {
    let objective = OptimizationObjective::new(problem);
    run(
        &SearchSpace::of(problem),
        objective,
        config,
        start,
        seed,
        None::<NoObserver>,
    )
    .map(|(result, _)| result)
}

/// Minimize the objective of `problem` from its initial guess, as
/// [`optimize`] does with `seed`, and keep every evaluation of a feasible
/// point.
///
/// # Errors
///
/// As [`optimize`].
pub fn optimize_with_history<E: SimulationEngine + Sync>(
    problem: &CalibrationProblem<E>,
    config: &OptimizationConfig,
    seed: u64,
) -> Result<CalibrationResultWithHistory, String> {
    let recorded = Recorded::new(problem);
    let start = problem.initial_parameters();
    let (result, recorded) = run(
        &SearchSpace::of(problem),
        recorded,
        config,
        &start,
        start_seed(seed, 0),
        None::<NoObserver>,
    )?;
    let evaluations: Vec<CalibrationEvaluation> =
        recorded.map(Recorded::into_evaluations).unwrap_or_default();
    Ok(CalibrationResultWithHistory {
        result,
        evaluations,
    })
}

/// What an optimizer searches: the bounds and the name of each free value.
///
/// It is the problem's parameters, or those a subproblem leaves free
/// ([`crate::Subproblem`]).
#[derive(Debug, Clone)]
pub(crate) struct SearchSpace {
    pub(crate) bounds: Vec<(f64, f64)>,
    pub(crate) names: Vec<String>,
    /// Whether each value is searched on the log scale
    /// ([`ParameterScale::Log`]); empty when every one is linear.
    pub(crate) log: Vec<bool>,
}

impl SearchSpace {
    /// Every parameter of `problem`.
    pub(crate) fn of<E: SimulationEngine>(problem: &CalibrationProblem<E>) -> Self {
        Self {
            bounds: problem.parameter_bounds(),
            names: problem.parameter_names(),
            log: problem
                .parameters()
                .iter()
                .map(|p| p.scale == ParameterScale::Log)
                .collect(),
        }
    }

    /// Whether every value is searched on its own scale.
    fn is_linear(&self) -> bool {
        !self.log.iter().any(|&log| log)
    }

    /// The space an optimizer searches: the logarithm of the bounds of each
    /// value on the log scale, the bounds of the others.
    ///
    /// # Errors
    ///
    /// Returns a message that names the first value on the log scale whose
    /// bounds are not positive and finite.
    fn searched(&self) -> Result<Self, String> {
        let bounds = self
            .bounds
            .iter()
            .zip(&self.names)
            .zip(self.log_flags())
            .map(|((&(lo, hi), name), log)| {
                if !log {
                    Ok((lo, hi))
                } else if lo > 0.0 && hi.is_finite() {
                    Ok((lo.ln(), hi.ln()))
                } else {
                    Err(format!(
                        "A parameter on the log scale needs positive, finite bounds: \
                         parameter '{name}' has the bounds [{lo}, {hi}]"
                    ))
                }
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            bounds,
            names: self.names.clone(),
            log: Vec::new(),
        })
    }

    /// Whether each value is on the log scale, one flag per value.
    fn log_flags(&self) -> impl Iterator<Item = bool> + '_ {
        (0..self.bounds.len()).map(|i| self.log.get(i).copied().unwrap_or(false))
    }

    /// `values`, clamped to the bounds, in the space an optimizer searches.
    fn to_searched(&self, values: &[f64]) -> Vec<f64> {
        self.clamp(values)
            .into_iter()
            .zip(self.log_flags())
            .map(|(value, log)| if log { value.ln() } else { value })
            .collect()
    }

    /// The values of a point of the space an optimizer searches.
    fn to_values(log: &[bool], searched: &[f64]) -> Vec<f64> {
        searched
            .iter()
            .enumerate()
            .map(|(i, &z)| {
                if log.get(i).copied().unwrap_or(false) {
                    z.exp()
                } else {
                    z
                }
            })
            .collect()
    }

    /// Check that every bound is finite, as every optimizer needs: a swarm
    /// draws its particles inside the bounds, and Nelder-Mead searches
    /// through their sine transform. A bound may be infinite for a prior of
    /// a sampler, which never fits.
    ///
    /// # Errors
    ///
    /// Returns a message that names the first parameter with an infinite
    /// bound.
    pub(crate) fn check_finite(&self) -> Result<(), String> {
        match crate::types::first_infinite_bound(
            self.names
                .iter()
                .map(String::as_str)
                .zip(self.bounds.iter().copied()),
        ) {
            Some((name, (lo, hi))) => Err(format!(
                "An optimizer searches inside the bounds, so they must be finite: parameter \
                 '{name}' has the bounds [{lo}, {hi}]. Give it finite bounds to fit it; an \
                 infinite bound serves only the prior of a sampler"
            )),
            None => Ok(()),
        }
    }

    /// Each value of `values` clamped to its bounds.
    pub(crate) fn clamp(&self, values: &[f64]) -> Vec<f64> {
        values
            .iter()
            .zip(&self.bounds)
            .map(|(value, (lo, hi))| value.clamp(*lo, *hi))
            .collect()
    }

    /// The sine transform of the bounds, which Nelder-Mead searches through;
    /// the bounds must be finite ([`Self::check_finite`]).
    fn transform(&self) -> Result<SineTransform<f64>, String> {
        self.check_finite()?;
        SineTransform::new(self.bounds.clone())
            .map_err(|e| format!("Nelder-Mead needs finite bounds: {e}"))
    }

    pub(crate) fn check_start(&self, start: &[f64]) -> Result<(), String> {
        if start.len() == self.bounds.len() {
            Ok(())
        } else {
            Err(format!(
                "Expected {} start values, got {}",
                self.bounds.len(),
                start.len()
            ))
        }
    }
}

/// Fit the values `subproblem` leaves free with the optimizer of `config`,
/// from `start`, which holds every parameter of the problem.
///
/// A held parameter is left out of the values the optimizer searches, and
/// its value replaces the one in `start`. A held prediction is an equality
/// constraint `g(θ) = c`, met by the augmented Lagrangian of the argmin
/// fork: each outer iteration runs the optimizer of `config` on
/// `f(θ) + λ (g(θ) − c) + (μ/2)(g(θ) − c)²`, Nelder-Mead from the point of
/// the iteration before, then updates `λ` and `μ` by the rule of Algencan.
/// The augmented Lagrangian stops only when an inner run converged, so a
/// particle swarm without a stop rule, which runs to its `max_iterations`
/// in each outer iteration, stops at the outer limit of the settings.
///
/// A particle swarm takes `seed`; outer iteration `k` of a held prediction
/// takes `replicate_seed(seed, k)`. A swarm with a polish then runs the
/// augmented Lagrangian again with Nelder-Mead as its inner solver, from the
/// end of the swarm and from its multiplier and its penalty, so a held
/// parameter and a held prediction both end with Nelder-Mead.
///
/// # Errors
///
/// As [`optimize`], and a message when `start` has the wrong length.
pub fn optimize_subproblem<E: SimulationEngine + Sync>(
    subproblem: &Subproblem<'_, E>,
    config: &OptimizationConfig,
    start: &[f64],
    seed: u64,
) -> Result<SubproblemResult, String> {
    let problem = subproblem.problem;
    SearchSpace::of(problem).check_start(start)?;
    match &subproblem.fixed {
        Fixed::Parameter { index, value } => {
            let cost = FixedParameter {
                objective: OptimizationObjective::new(problem),
                index: *index,
                value: *value,
                evaluations: std::sync::atomic::AtomicUsize::new(0),
            };
            let mut space = SearchSpace::of(problem);
            space.bounds.remove(*index);
            space.names.remove(*index);
            if !space.log.is_empty() {
                space.log.remove(*index);
            }
            let mut free = start.to_vec();
            free.remove(*index);
            let (mut fit, cost) = if space.bounds.is_empty() {
                let loss = cost.cost(&free).map_err(|e| e.to_string())?;
                let fit = CalibrationResult {
                    best_parameters: Vec::new(),
                    parameter_names: Vec::new(),
                    final_loss: loss,
                    iterations: 0,
                    converged: true,
                    termination_reason: "No free parameter".to_string(),
                };
                (fit, Some(cost))
            } else {
                run(&space, cost, config, &free, seed, None::<NoObserver>)?
            };
            let cost = cost.ok_or("Optimization failed: the solver kept the cost function")?;
            fit.best_parameters = cost.full(&fit.best_parameters);
            fit.parameter_names = problem.parameter_names();
            Ok(SubproblemResult {
                fit,
                prediction: None,
                multiplier: None,
                penalty: None,
                evaluations: cost.evaluations.into_inner(),
            })
        }
        Fixed::Prediction(held) => {
            let space = SearchSpace::of(problem);
            let mut run = run_constrained(
                &space,
                PredictionCost::new(held),
                config,
                start,
                seed,
                &held.settings,
            )?;
            if let OptimizationConfig::ParticleSwarm(ParticleSwarmConfig {
                polish: Some(polish),
                ..
            }) = config
            {
                let settings = ConstraintSettings {
                    multiplier: Some(run.multiplier),
                    penalty: Some(run.penalty),
                    ..held.settings.clone()
                };
                let swarm = run.fit;
                let end = run_constrained(
                    &space,
                    run.cost,
                    &OptimizationConfig::NelderMead((**polish).clone()),
                    &swarm.best_parameters,
                    seed,
                    &settings,
                )?;
                run = ConstrainedRun {
                    fit: polished(&swarm, end.fit),
                    ..end
                };
            }
            let (_, prediction) = run
                .cost
                .evaluate(&run.fit.best_parameters)
                .map_err(|e| e.to_string())?;
            Ok(SubproblemResult {
                fit: run.fit,
                prediction,
                multiplier: Some(run.multiplier),
                penalty: Some(run.penalty),
                evaluations: run.cost.evaluations.into_inner(),
            })
        }
    }
}

/// The end of a constrained run.
struct ConstrainedRun<C> {
    fit: CalibrationResult,
    multiplier: f64,
    penalty: f64,
    cost: C,
}

/// The state of an augmented Lagrangian run with one constraint.
type LagrangianState = AugmentedLagrangianState<Vec<f64>, Vec<f64>, f64>;

/// The augmented Lagrangian of `settings` on `cost` and its constraint, over
/// `space` from `start`, with the optimizer of `config` as its inner solver.
fn run_constrained<C>(
    space: &SearchSpace,
    cost: C,
    config: &OptimizationConfig,
    start: &[f64],
    seed: u64,
    settings: &ConstraintSettings,
) -> Result<ConstrainedRun<C>, String>
where
    C: CostFunction<Param = Vec<f64>, Output = f64>
        + Operator<Param = Vec<f64>, Output = Vec<f64>>
        + Sync,
{
    if space.is_linear() {
        return run_constrained_searched(space, cost, config, start, seed, settings);
    }
    let searched = space.searched()?;
    let scaled = LogScaled::new(cost, space.log.clone());
    let run = run_constrained_searched(
        &searched,
        scaled,
        config,
        &space.to_searched(start),
        seed,
        settings,
    )?;
    Ok(ConstrainedRun {
        fit: CalibrationResult {
            best_parameters: SearchSpace::to_values(&space.log, &run.fit.best_parameters),
            ..run.fit
        },
        multiplier: run.multiplier,
        penalty: run.penalty,
        cost: run.cost.into_inner(),
    })
}

/// [`run_constrained`] on the space an optimizer searches, every value on
/// its own scale.
fn run_constrained_searched<C>(
    space: &SearchSpace,
    cost: C,
    config: &OptimizationConfig,
    start: &[f64],
    seed: u64,
    settings: &ConstraintSettings,
) -> Result<ConstrainedRun<C>, String>
where
    C: CostFunction<Param = Vec<f64>, Output = f64>
        + Operator<Param = Vec<f64>, Output = Vec<f64>>
        + Sync,
{
    let outer = |state: LagrangianState, param: Vec<f64>| {
        state
            .param(param)
            .max_iters(settings.max_outer_iterations)
            .counting(true)
    };
    let (best, state, cost) = match config {
        OptimizationConfig::NelderMead(nm_config) => {
            let transform = space.transform()?;
            build_nelder_mead_solver(&transform, start, nm_config)?;
            let factory = |u: &Vec<f64>| {
                let solver = build_nelder_mead_solver(&transform, &transform.to_x(u), nm_config)
                    .map_err(Error::msg)?;
                Ok((
                    solver,
                    NelderMeadState::new().max_iters(nm_config.max_iterations),
                ))
            };
            let bounded = BoundedProblem::new(cost, transform.clone());
            let u0 = transform.to_u(start);
            let mut result = Executor::new(bounded, lagrangian(factory, settings)?)
                .configure(|state| outer(state, u0))
                .run()
                .map_err(|e| format!("Optimization failed: {e:#}"))?;
            let best = transform.to_x(result.state.get_best_param().ok_or(NO_POINT)?);
            let cost = result.problem.take_problem().ok_or(NO_COST)?.into_inner();
            (best, result.state, cost)
        }
        OptimizationConfig::ParticleSwarm(ps_config) => {
            space.check_finite()?;
            let outer_iteration = std::cell::Cell::new(0u64);
            let factory = |_: &Vec<f64>| {
                let k = outer_iteration.get();
                outer_iteration.set(k + 1);
                let solver =
                    build_particle_swarm_solver(&space.bounds, ps_config, replicate_seed(seed, k))
                        .map_err(Error::msg)?;
                Ok((solver, swarm_state(ParticleSwarmState::new(), ps_config)))
            };
            let mut result = Executor::new(cost, lagrangian(factory, settings)?)
                .configure(|state| outer(state, space.clamp(start)))
                .run()
                .map_err(|e| format!("Optimization failed: {e:#}"))?;
            let best = space.clamp(result.state.get_best_param().ok_or(NO_POINT)?);
            let cost = result.problem.take_problem().ok_or(NO_COST)?;
            (best, result.state, cost)
        }
    };
    let fit = CalibrationResult {
        best_parameters: best,
        parameter_names: space.names.clone(),
        final_loss: state.get_best_cost(),
        iterations: state.get_inner_iters_total() as usize,
        converged: converged(state.get_termination_status()),
        termination_reason: format!("{:?}", state.get_termination_status()),
    };
    Ok(ConstrainedRun {
        fit,
        multiplier: state
            .get_multipliers()
            .and_then(|multipliers| multipliers.first().copied())
            .unwrap_or(0.0),
        penalty: state.get_penalty(),
        cost,
    })
}

/// The augmented Lagrangian of `settings` around the inner solver that
/// `factory` builds.
fn lagrangian<B>(
    factory: B,
    settings: &ConstraintSettings,
) -> Result<AugmentedLagrangian<B, Vec<f64>, f64>, String> {
    let mut solver = AugmentedLagrangian::new(factory)
        .with_tolerance(settings.tolerance)
        .map_err(|e| format!("Invalid constraint tolerance: {e}"))?;
    if let Some(multiplier) = settings.multiplier {
        solver = solver.with_multipliers(vec![multiplier]);
    }
    if let Some(penalty) = settings.penalty {
        solver = solver
            .with_penalty(penalty)
            .map_err(|e| format!("Invalid constraint penalty: {e}"))?;
    }
    Ok(solver)
}

const NO_POINT: &str = "Optimization failed: the solver returned no point";
const NO_COST: &str = "Optimization failed: the solver kept the cost function";

/// Run the optimizer of `config` on `cost` over `space` from `start`, a
/// particle swarm with the generator of `seed`, and return the result and
/// the cost function.
///
/// A swarm with a polish then runs Nelder-Mead on the same cost from the
/// best point of the swarm ([`polished`]); each stage has its own copy of
/// the observer.
pub(crate) fn run<C, O>(
    space: &SearchSpace,
    cost: C,
    config: &OptimizationConfig,
    start: &[f64],
    seed: u64,
    observer: Option<O>,
) -> Result<(CalibrationResult, Option<C>), String>
where
    C: CostFunction<Param = Vec<f64>, Output = f64> + Sync,
    O: Observe<NelderMeadState> + Observe<ParticleSwarmState> + Clone + 'static,
{
    space.check_start(start)?;
    if space.is_linear() {
        return run_searched(space, cost, config, start, seed, observer);
    }
    let searched = space.searched()?;
    let scaled = LogScaled::new(cost, space.log.clone());
    let (mut fit, scaled) = run_searched(
        &searched,
        scaled,
        config,
        &space.to_searched(start),
        seed,
        observer,
    )?;
    fit.best_parameters = SearchSpace::to_values(&space.log, &fit.best_parameters);
    Ok((fit, scaled.map(LogScaled::into_inner)))
}

/// [`run`] on the space an optimizer searches, every value on its own
/// scale. An observer sees the points of that space.
fn run_searched<C, O>(
    space: &SearchSpace,
    cost: C,
    config: &OptimizationConfig,
    start: &[f64],
    seed: u64,
    observer: Option<O>,
) -> Result<(CalibrationResult, Option<C>), String>
where
    C: CostFunction<Param = Vec<f64>, Output = f64> + Sync,
    O: Observe<NelderMeadState> + Observe<ParticleSwarmState> + Clone + 'static,
{
    match config {
        OptimizationConfig::NelderMead(nm_config) => {
            optimize_nelder_mead(space, cost, start, nm_config, observer)
        }
        OptimizationConfig::ParticleSwarm(ps_config) => {
            let Some(polish) = &ps_config.polish else {
                return optimize_particle_swarm(space, cost, ps_config, seed, observer);
            };
            let polish_observer = observer.clone();
            let (swarm, cost) = optimize_particle_swarm(space, cost, ps_config, seed, observer)?;
            let cost = cost.ok_or(NO_COST)?;
            let (end, cost) =
                optimize_nelder_mead(space, cost, &swarm.best_parameters, polish, polish_observer)?;
            Ok((polished(&swarm, end), cost))
        }
    }
}

/// The result of a swarm polished by Nelder-Mead: the point, the loss, the
/// convergence and the reason of `polish`, and the iterations of both
/// stages.
fn polished(swarm: &CalibrationResult, polish: CalibrationResult) -> CalibrationResult {
    CalibrationResult {
        iterations: swarm.iterations + polish.iterations,
        ..polish
    }
}

/// State of a Nelder-Mead run.
pub type NelderMeadState = IterState<Vec<f64>, (), (), (), (), f64>;

/// State of a Particle Swarm run.
pub type ParticleSwarmState = PopulationState<Particle<Vec<f64>, f64>, f64>;

/// An observer that observes nothing, for runs without one.
#[derive(Clone)]
pub struct NoObserver;

/// A cost of the values of the parameters, evaluated at the points of the
/// space an optimizer searches: each value on the log scale is the
/// exponential of its coordinate. The points of a bulk evaluation stay
/// together, so they run in parallel as the inner cost runs them.
struct LogScaled<C> {
    cost: C,
    log: Vec<bool>,
}

impl<C> LogScaled<C> {
    fn new(cost: C, log: Vec<bool>) -> Self {
        Self { cost, log }
    }

    fn into_inner(self) -> C {
        self.cost
    }

    fn values(&self, searched: &[f64]) -> Vec<f64> {
        SearchSpace::to_values(&self.log, searched)
    }
}

impl<C: CostFunction<Param = Vec<f64>, Output = f64> + SyncAlias> CostFunction for LogScaled<C> {
    type Param = Vec<f64>;
    type Output = f64;

    fn cost(&self, searched: &Self::Param) -> Result<Self::Output, Error> {
        self.cost.cost(&self.values(searched))
    }

    fn bulk_cost<P>(&self, params: &[P]) -> Result<Vec<Self::Output>, Error>
    where
        P: Borrow<Self::Param> + SyncAlias,
        Self::Output: SendAlias,
        Self: SyncAlias,
    {
        let values: Vec<Vec<f64>> = params.iter().map(|p| self.values(p.borrow())).collect();
        self.cost.bulk_cost(&values)
    }

    fn parallelize(&self) -> bool {
        self.cost.parallelize()
    }
}

impl<C: Operator<Param = Vec<f64>, Output = Vec<f64>>> Operator for LogScaled<C> {
    type Param = Vec<f64>;
    type Output = Vec<f64>;

    fn apply(&self, searched: &Self::Param) -> Result<Self::Output, Error> {
        self.cost.apply(&self.values(searched))
    }
}

impl<I> Observe<I> for NoObserver {}

/// Whether a run converged: the solver met its convergence criterion (the
/// `sd_tolerance` of Nelder-Mead, a stop rule of a particle swarm) or the
/// target cost. A run that stops at `max_iterations` did not converge.
pub fn converged(status: &TerminationStatus) -> bool {
    matches!(
        status,
        TerminationStatus::Terminated(
            TerminationReason::SolverConverged | TerminationReason::TargetCostReached
        )
    )
}

/// Build Nelder-Mead solver from configuration, with its simplex in `u`
fn build_nelder_mead_solver(
    transform: &SineTransform<f64>,
    initial_params: &[f64],
    config: &NelderMeadConfig,
) -> Result<NelderMead<Vec<f64>, f64>, String> {
    config.check_ranges()?;
    let vertices = transform.initial_simplex(initial_params, config.initial_simplex_size);

    // Build solver with configuration
    let mut solver = NelderMead::new(vertices)
        .with_sd_tolerance(config.sd_tolerance)
        .map_err(|e| format!("Failed to set sd_tolerance: {}", e))?;

    // Apply optional parameters if provided
    if let Some(alpha) = config.alpha {
        solver = solver
            .with_alpha(alpha)
            .map_err(|e| format!("Failed to set alpha: {}", e))?;
    }

    if let Some(gamma) = config.gamma {
        solver = solver
            .with_gamma(gamma)
            .map_err(|e| format!("Failed to set gamma: {}", e))?;
    }

    if let Some(rho) = config.rho {
        solver = solver
            .with_rho(rho)
            .map_err(|e| format!("Failed to set rho: {}", e))?;
    }

    if let Some(sigma) = config.sigma {
        solver = solver
            .with_sigma(sigma)
            .map_err(|e| format!("Failed to set sigma: {}", e))?;
    }

    Ok(solver)
}

/// Nelder-Mead on `cost` from `start`, with its simplex in `u`.
fn optimize_nelder_mead<C, O>(
    space: &SearchSpace,
    cost: C,
    start: &[f64],
    config: &NelderMeadConfig,
    observer: Option<O>,
) -> Result<(CalibrationResult, Option<C>), String>
where
    C: CostFunction<Param = Vec<f64>, Output = f64>,
    O: Observe<NelderMeadState> + 'static,
{
    let transform = space.transform()?;
    let solver = build_nelder_mead_solver(&transform, start, config)?;
    let bounded = BoundedProblem::new(cost, transform.clone());
    let mut executor = Executor::new(bounded, solver)
        .configure(|state| state.max_iters(config.max_iterations).counting(true))
        .timer(true);
    if let Some(observer) = observer {
        executor = executor.add_observer(observer, ObserverMode::Always);
    }
    let mut result = executor
        .run()
        .map_err(|e| format!("Optimization failed: {e:#}"))?;

    let state = &result.state;
    let best = state
        .best_param
        .as_ref()
        .map(|u| transform.to_x(u))
        .unwrap_or_else(|| space.clamp(start));
    let calibration = CalibrationResult {
        best_parameters: best,
        parameter_names: space.names.clone(),
        final_loss: state.best_cost,
        iterations: state.iter as usize,
        converged: converged(&state.termination_status),
        termination_reason: format!("{:?}", state.termination_status),
    };
    let cost = result
        .problem
        .take_problem()
        .map(BoundedProblem::into_inner);
    Ok((calibration, cost))
}

/// Particle swarm on `cost`, its population drawn over the bounds with the
/// generator of `seed`.
fn optimize_particle_swarm<C, O>(
    space: &SearchSpace,
    cost: C,
    config: &ParticleSwarmConfig,
    seed: u64,
    observer: Option<O>,
) -> Result<(CalibrationResult, Option<C>), String>
where
    C: CostFunction<Param = Vec<f64>, Output = f64> + Sync,
    O: Observe<ParticleSwarmState> + 'static,
{
    space.check_finite()?;
    let solver = build_particle_swarm_solver(&space.bounds, config, seed)?;
    let mut executor = Executor::new(cost, solver)
        .configure(|state| swarm_state(state, config))
        .timer(true);
    if let Some(observer) = observer {
        executor = executor.add_observer(observer, ObserverMode::Always);
    }
    let mut result = executor
        .run()
        .map_err(|e| format!("Optimization failed: {e:#}"))?;

    let state = &result.state;
    let best = state
        .best_individual
        .as_ref()
        .expect("the swarm keeps a best particle, a NaN cost counting as the worst");
    let calibration = CalibrationResult {
        // The values the objective scored, clamped to their bounds.
        best_parameters: space.clamp(&best.position),
        parameter_names: space.names.clone(),
        final_loss: best.cost,
        iterations: state.iter as usize,
        converged: converged(&state.termination_status),
        termination_reason: format!("{:?}", state.termination_status),
    };
    Ok((calibration, result.problem.take_problem()))
}

/// The limits of a swarm run: `max_iterations`, and `target_cost` when set.
pub(crate) fn swarm_state(
    state: ParticleSwarmState,
    config: &ParticleSwarmConfig,
) -> ParticleSwarmState {
    let mut state = state.max_iters(config.max_iterations).counting(true);
    if let Some(target) = config.target_cost {
        state = state.target_cost(target);
    }
    state
}

/// The swarm of `config` over `bounds`, its random numbers from the
/// generator of `seed`.
pub(crate) fn build_particle_swarm_solver(
    bounds: &[(f64, f64)],
    config: &ParticleSwarmConfig,
    seed: u64,
) -> Result<ParticleSwarm<Vec<f64>, f64, Generator>, String> {
    config.check_ranges()?;
    let lower_bound: Vec<f64> = bounds.iter().map(|(min, _)| *min).collect();
    let upper_bound: Vec<f64> = bounds.iter().map(|(_, max)| *max).collect();
    let mut solver = ParticleSwarm::new((lower_bound, upper_bound), config.particles)
        .with_rng_generator(Generator::from_seed(seed));

    // Apply inertia strategy if provided
    solver = match &config.inertia_strategy {
        Some(InertiaWeightStrategy::Constant(w)) => solver
            .with_inertia_factor(*w)
            .map_err(|e| format!("Failed to set inertia_factor: {}", e))?,
        Some(InertiaWeightStrategy::Chaotic { w_min, w_max }) => solver
            .with_chaotic_inertia(*w_min, *w_max)
            .map_err(|e| format!("Failed to set chaotic_inertia: {}", e))?,
        None => solver, // Use argmin's default
    };

    // Apply acceleration strategy if provided
    solver = match &config.acceleration_strategy {
        Some(AccelerationStrategy::Constant { cognitive, social }) => {
            solver = solver
                .with_cognitive_factor(*cognitive)
                .map_err(|e| format!("Failed to set cognitive_factor: {}", e))?;
            solver
                .with_social_factor(*social)
                .map_err(|e| format!("Failed to set social_factor: {}", e))?
        }
        Some(AccelerationStrategy::TimeVarying {
            c1_initial,
            c1_final,
            c2_initial,
            c2_final,
        }) => solver
            .with_tvac(
                *c1_initial,
                *c1_final,
                *c2_initial,
                *c2_final,
                config.max_iterations as usize,
            )
            .map_err(|e| format!("Failed to set TVAC: {}", e))?,
        None => solver, // Use argmin's default
    };

    // Apply initialization strategy
    let argmin_init_strategy = match config.initialization_strategy {
        InitializationStrategy::UniformRandom => ArgminInitializationStrategy::UniformRandom,
        InitializationStrategy::LatinHypercube => ArgminInitializationStrategy::LatinHypercube,
        InitializationStrategy::OppositionBased => ArgminInitializationStrategy::OppositionBased,
    };
    solver = solver.with_initialization_strategy(argmin_init_strategy);

    // Apply velocity clamping if enabled
    if let Some(clamp_factor) = config.velocity_clamp_factor {
        solver = solver
            .with_velocity_clamping(clamp_factor)
            .map_err(|e| format!("Failed to set velocity_clamping: {}", e))?;
    }

    // Apply velocity mutation if enabled
    if let Some(threshold) = config.velocity_mutation_threshold {
        solver = solver
            .with_velocity_mutation(threshold)
            .map_err(|e| format!("Failed to set velocity_mutation: {}", e))?;
    }

    // Apply mutation if a strategy and the particles it acts on are set
    let mutation_strategy = match config.mutation_strategy {
        MutationStrategy::None => None,
        MutationStrategy::Gaussian(std_dev) => Some(ArgminMutationStrategy::Gaussian(std_dev)),
        MutationStrategy::Cauchy(scale) => Some(ArgminMutationStrategy::Cauchy(scale)),
    };
    let mutation_application = match config.mutation_application {
        MutationApplication::None => None,
        MutationApplication::GlobalBestOnly => Some(ArgminMutationApplication::GlobalBestOnly),
        MutationApplication::AllParticles => Some(ArgminMutationApplication::AllParticles),
        MutationApplication::BelowAverage => Some(ArgminMutationApplication::BelowAverage),
    };
    if let (Some(strategy), Some(application)) = (mutation_strategy, mutation_application) {
        solver = solver
            .with_mutation(strategy, config.mutation_probability, application)
            .map_err(|e| format!("Failed to set mutation: {}", e))?;
    }

    if let Some(stop) = config.improvement_stop {
        solver = solver
            .with_improvement_stop(stop.window, stop.tol_abs, stop.tol_rel)
            .map_err(|e| format!("Failed to set improvement_stop: {e}"))?;
    }
    if let Some(tol) = config.radius_stop {
        solver = solver
            .with_radius_stop(tol)
            .map_err(|e| format!("Failed to set radius_stop: {e}"))?;
    }

    Ok(solver)
}

#[cfg(test)]
mod tests {
    use super::*;
    use commol_core::{Levels, Parallelism};

    #[test]
    fn the_default_strategies_are_the_defaults_of_argmin() {
        use argmin::solver::particleswarm::{
            AccelerationCoefficientStrategy, InertiaWeightStrategy as ArgminInertia,
        };

        assert_eq!(
            ArgminInertia::<f64>::default(),
            ArgminInertia::Constant(InertiaWeightStrategy::DEFAULT_FACTOR)
        );
        assert_eq!(
            AccelerationCoefficientStrategy::<f64>::default(),
            AccelerationCoefficientStrategy::Constant {
                cognitive: AccelerationStrategy::DEFAULT_COEFFICIENT,
                social: AccelerationStrategy::DEFAULT_COEFFICIENT,
            }
        );
    }

    /// `(x − 0.7)²`, NaN below 0.5.
    struct HalfNan;

    impl CostFunction for HalfNan {
        type Param = Vec<f64>;
        type Output = f64;

        fn cost(&self, x: &Self::Param) -> Result<Self::Output, Error> {
            Ok(if x[0] < 0.5 {
                f64::NAN
            } else {
                (x[0] - 0.7).powi(2)
            })
        }
    }

    /// A → B at rate `k1`, B → C at rate `k2`, from A = 1000, with B and C
    /// observed at the run of `k1 = 0.3`, `k2 = 0.1`.
    fn two_rates() -> CalibrationProblem<commol_difference::DifferenceEquations> {
        let json = r#"{"name":"m","parameters":[{"id":"k1","value":0.3},{"id":"k2","value":0.1}],
            "engine":{"type":"DifferenceEquations"},
            "process":{"bins":[{"id":"A","name":"A"},{"id":"B","name":"B"},{"id":"C","name":"C"}],
            "accumulators":[],"stratifications":[],
            "transitions":[{"id":"ab","source":["A"],"target":["B"],"rate":"k1",
            "stratified_rates":null,"per_compartment":null},
            {"id":"bc","source":["B"],"target":["C"],"rate":"k2",
            "stratified_rates":null,"per_compartment":null}]},
            "structure":{"kind":"aggregate","bin_amounts":{"A":1000.0,"B":0.0,"C":0.0}}}"#;
        let model: commol_core::Model = serde_json::from_str(json).expect("valid model JSON");
        let engine = commol_difference::DifferenceEquations::try_from_model(&model).unwrap();
        let mut truth = engine.clone();
        let rows = truth.run_at(&[2.0, 4.0, 6.0, 8.0]).unwrap();
        let observed = rows
            .iter()
            .zip([2.0, 4.0, 6.0, 8.0])
            .flat_map(|(row, at)| {
                [
                    crate::ObservedDataPoint::new(at, "B".to_string(), row[1]),
                    crate::ObservedDataPoint::new(at, "C".to_string(), row[2]),
                ]
            })
            .collect();
        CalibrationProblem::new(
            engine,
            observed,
            vec![
                crate::CalibrationParameter::new("k1".to_string(), 0.0, 1.0),
                crate::CalibrationParameter::new("k2".to_string(), 0.0, 1.0),
            ],
            None,
            vec![],
            crate::LossConfig::SumSquaredError,
        )
        .unwrap()
    }

    /// A swarm of 12 particles, 15 iterations, with mutation.
    fn swarm() -> OptimizationConfig {
        OptimizationConfig::ParticleSwarm(ParticleSwarmConfig {
            particles: 12,
            max_iterations: 15,
            mutation_strategy: MutationStrategy::Gaussian(0.1),
            mutation_probability: 0.5,
            mutation_application: MutationApplication::BelowAverage,
            ..ParticleSwarmConfig::default()
        })
    }

    #[test]
    fn a_swarm_gives_the_same_result_with_parallel_particles() {
        let problem = two_rates();
        let config = swarm();
        let run = |threads: i64, levels: Levels| {
            Parallelism::new(threads, levels)
                .unwrap()
                .install(|| optimize_with_history(&problem, &config, 4).unwrap())
                .unwrap()
        };
        let sequential = run(4, Levels::Outer);
        assert!(
            sequential.result.final_loss < 1e3,
            "{:?}",
            sequential.result
        );
        assert!(sequential.evaluations.len() > 12 * 15);
        // `Debug` writes each float so that it reads back to the same bits.
        let bits = |value: &dyn std::fmt::Debug| format!("{value:?}");
        for (threads, levels) in [(4, Levels::All), (1, Levels::All), (3, Levels::All)] {
            let parallel = run(threads, levels);
            assert_eq!(bits(&parallel.result), bits(&sequential.result));
            assert_eq!(bits(&parallel.evaluations), bits(&sequential.evaluations));
        }
        let plain = optimize(&problem, &config, 4).unwrap();
        assert_eq!(bits(&plain), bits(&sequential.result));
    }

    #[test]
    fn a_swarm_on_a_subproblem_gives_one_fit_whatever_the_threads() {
        let problem = two_rates();
        let config = OptimizationConfig::ParticleSwarm(ParticleSwarmConfig {
            particles: 8,
            max_iterations: 6,
            ..ParticleSwarmConfig::default()
        });
        let held = crate::ObservedDataPoint::new(8.0, "C".to_string(), 0.0);
        let run = |threads: i64, levels: Levels| {
            Parallelism::new(threads, levels)
                .unwrap()
                .install(|| {
                    let parameter = Subproblem::fix_parameter(&problem, 0, 0.3).unwrap();
                    let prediction = Subproblem::fix_prediction(&problem, &held, 200.0)
                        .unwrap()
                        .with_settings(ConstraintSettings {
                            max_outer_iterations: 3,
                            ..ConstraintSettings::for_value(200.0)
                        })
                        .unwrap();
                    [parameter, prediction].map(|subproblem| {
                        let fit =
                            optimize_subproblem(&subproblem, &config, &[0.5, 0.5], 5).unwrap();
                        format!("{fit:?}")
                    })
                })
                .unwrap()
        };
        let sequential = run(1, Levels::Outer);
        assert!(sequential[1].contains("prediction: Some"), "{sequential:?}");
        for (threads, levels) in [(4, Levels::All), (3, Levels::Outer), (2, Levels::All)] {
            assert_eq!(run(threads, levels), sequential);
        }
    }

    /// `(x − 0.7)²`, which keeps the names of the threads that score it.
    /// When the inner levels run in parallel, a score waits until a second
    /// thread scores too: the other particles wait in the queue of the
    /// waiting thread, so another thread of the pool steals one, whatever
    /// the load of the machine. The wait gives up after 10 seconds. Every
    /// line of the wait runs whatever the order of the threads, so the
    /// coverage of a run does not depend on it.
    #[derive(Default)]
    struct Threads {
        names: std::sync::Mutex<std::collections::HashSet<String>>,
        scored: std::sync::Condvar,
    }

    impl CostFunction for Threads {
        type Param = Vec<f64>;
        type Output = f64;

        fn cost(&self, x: &Self::Param) -> Result<Self::Output, Error> {
            let name = std::thread::current().name().unwrap_or("").to_string();
            let mut names = self.names.lock().unwrap();
            names.insert(name);
            self.scored.notify_all();
            if commol_core::inner_levels_in_parallel() {
                let wait = std::time::Duration::from_secs(10);
                drop(
                    self.scored
                        .wait_timeout_while(names, wait, |names| names.len() < 2),
                );
            }
            Ok((x[0] - 0.7).powi(2))
        }

        fn parallelize(&self) -> bool {
            commol_core::inner_levels_in_parallel()
        }
    }

    #[test]
    fn the_particles_run_in_parallel_only_when_every_level_does() {
        let space = SearchSpace {
            bounds: vec![(0.0, 1.0)],
            names: vec!["x".to_string()],
            log: Vec::new(),
        };
        let config = ParticleSwarmConfig {
            particles: 16,
            max_iterations: 5,
            ..ParticleSwarmConfig::default()
        };
        let threads = |levels| {
            Parallelism::new(4, levels)
                .unwrap()
                .install(|| {
                    let (_, cost) = optimize_particle_swarm(
                        &space,
                        Threads::default(),
                        &config,
                        1,
                        None::<NoObserver>,
                    )
                    .unwrap();
                    cost.unwrap().names.into_inner().unwrap().len()
                })
                .unwrap()
        };
        assert!(threads(Levels::All) > 1);
        assert_eq!(threads(Levels::Outer), 1);
    }

    #[test]
    fn the_error_of_a_swarm_is_its_first_failing_particle() {
        // The objective rejects a point of the wrong length with a message
        // that names the length, so each failing particle has its own error.
        let problem = two_rates();
        let points: Vec<Vec<f64>> = (0..64)
            .map(|index| match index {
                40 => vec![0.1; 3],
                41.. => vec![0.1; 1 + index % 7 + 3],
                _ => vec![0.3, 0.1],
            })
            .collect();
        let free: Vec<Vec<f64>> = points.iter().map(|point| point[1..].to_vec()).collect();
        let expected = "Expected 2 parameters, got 3";
        let parallelism = Parallelism::new(4, Levels::All).unwrap();
        for _ in 0..10 {
            let errors = parallelism
                .install(|| {
                    let objective = OptimizationObjective::new(&problem);
                    let recorded = Recorded::new(&problem);
                    let fixed = FixedParameter {
                        objective: OptimizationObjective::new(&problem),
                        index: 0,
                        value: 0.3,
                        evaluations: std::sync::atomic::AtomicUsize::new(0),
                    };
                    [
                        objective.bulk_cost(&points).unwrap_err().to_string(),
                        recorded.bulk_cost(&points).unwrap_err().to_string(),
                        fixed.bulk_cost(&free).unwrap_err().to_string(),
                    ]
                })
                .unwrap();
            assert_eq!(errors, [expected; 3]);
        }
    }

    #[test]
    fn the_objectives_of_a_swarm_parallelize_at_the_level_of_their_pool() {
        let problem = two_rates();
        for levels in [Levels::All, Levels::Outer] {
            let parallelize = Parallelism::new(2, levels)
                .unwrap()
                .install(|| {
                    let fixed = FixedParameter {
                        objective: OptimizationObjective::new(&problem),
                        index: 0,
                        value: 0.3,
                        evaluations: std::sync::atomic::AtomicUsize::new(0),
                    };
                    [
                        OptimizationObjective::new(&problem).parallelize(),
                        Recorded::new(&problem).parallelize(),
                        fixed.parallelize(),
                    ]
                })
                .unwrap();
            assert_eq!(parallelize, [levels == Levels::All; 3]);
        }
    }

    #[test]
    fn a_swarm_on_a_held_prediction_follows_the_levels() {
        let problem = two_rates();
        let spec = crate::ObservedDataPoint::new(8.0, "C".to_string(), 0.0);
        let (observing, operator) = problem.observing(&[spec]).unwrap();
        let settings = ConstraintSettings {
            max_outer_iterations: 4,
            ..ConstraintSettings::for_value(200.0)
        };
        let held = &crate::subproblem::HeldPrediction {
            observing,
            operator,
            value: 200.0,
            settings,
        };
        let config = OptimizationConfig::ParticleSwarm(ParticleSwarmConfig {
            particles: 32,
            max_iterations: 10,
            ..ParticleSwarmConfig::default()
        });
        for levels in [Levels::All, Levels::Outer] {
            let (parallelize, threads) = Parallelism::new(4, levels)
                .unwrap()
                .install(|| {
                    let parallelize = CostFunction::parallelize(&PredictionCost::new(held));
                    let run = run_constrained(
                        &SearchSpace::of(&problem),
                        PredictionCost::new(held),
                        &config,
                        &[0.5, 0.5],
                        5,
                        &held.settings,
                    )
                    .unwrap();
                    // Each thread that scored a particle keeps its last point.
                    let threads = run.cost.last_points().len();
                    (parallelize, threads)
                })
                .unwrap();
            assert_eq!(parallelize, levels == Levels::All);
            if levels == Levels::Outer {
                assert_eq!(threads, 1);
            }
        }
    }

    #[test]
    fn a_constrained_run_refuses_an_infinite_bound_with_either_optimizer() {
        let problem = two_rates();
        let spec = crate::ObservedDataPoint::new(8.0, "C".to_string(), 0.0);
        let (observing, operator) = problem.observing(&[spec]).unwrap();
        let held = &crate::subproblem::HeldPrediction {
            observing,
            operator,
            value: 200.0,
            settings: ConstraintSettings::for_value(200.0),
        };
        let mut space = SearchSpace::of(&problem);
        space.bounds[1].1 = f64::INFINITY;
        let swarm = OptimizationConfig::ParticleSwarm(ParticleSwarmConfig::default());
        let simplex = OptimizationConfig::NelderMead(NelderMeadConfig::default());
        for config in [swarm, simplex] {
            let error = run_constrained(
                &space,
                PredictionCost::new(held),
                &config,
                &[0.5, 0.5],
                5,
                &held.settings,
            )
            .err()
            .expect("an infinite bound");
            assert!(
                error.starts_with("An optimizer searches inside the bounds"),
                "{error}"
            );
        }
    }

    #[test]
    fn a_swarm_with_nan_costs_finds_the_minimum_where_the_cost_is_a_number() {
        let space = SearchSpace {
            bounds: vec![(0.0, 1.0)],
            names: vec!["x".to_string()],
            log: Vec::new(),
        };
        let config = ParticleSwarmConfig {
            max_iterations: 200,
            ..ParticleSwarmConfig::default()
        };
        // A seed whose first particle falls where the cost is NaN.
        let (fit, _) =
            optimize_particle_swarm(&space, HalfNan, &config, 0, None::<NoObserver>).unwrap();
        assert!((fit.best_parameters[0] - 0.7).abs() < 1e-3);
        assert!(fit.final_loss < 1e-6);
    }

    /// `(x − 0.7)²`.
    struct Bowl;

    impl CostFunction for Bowl {
        type Param = Vec<f64>;
        type Output = f64;

        fn cost(&self, x: &Self::Param) -> Result<Self::Output, Error> {
            Ok((x[0] - 0.7).powi(2))
        }
    }

    #[test]
    fn a_swarm_gathered_around_its_best_stops_by_the_radius_rule() {
        let space = SearchSpace {
            bounds: vec![(0.0, 1.0)],
            names: vec!["x".to_string()],
            log: Vec::new(),
        };
        let config = ParticleSwarmConfig {
            max_iterations: 1000,
            radius_stop: Some(1e-6),
            ..ParticleSwarmConfig::default()
        };
        let (fit, _) =
            optimize_particle_swarm(&space, Bowl, &config, 2, None::<NoObserver>).unwrap();
        assert!(fit.converged, "{fit:?}");
        assert!(fit.iterations < 1000, "{}", fit.iterations);
        assert!((fit.best_parameters[0] - 0.7).abs() < 1e-5, "{fit:?}");
    }

    #[test]
    fn the_radius_rule_does_not_stop_a_swarm_in_a_box_whose_size_overflows() {
        // The L2 norm of this box overflows. The rule scales the box and the radius before
        // it compares them.
        let space = SearchSpace {
            bounds: vec![(-1e200, 1e200), (-1e200, 1e200)],
            names: vec!["x".to_string(), "y".to_string()],
            log: Vec::new(),
        };
        let config = ParticleSwarmConfig {
            max_iterations: 5,
            radius_stop: Some(1e-3),
            ..ParticleSwarmConfig::default()
        };
        let (fit, _) =
            optimize_particle_swarm(&space, Bowl, &config, 2, None::<NoObserver>).unwrap();
        assert!(!fit.converged, "{fit:?}");
        assert_eq!(fit.iterations, 5);
    }

    #[test]
    fn a_stop_rule_out_of_its_range_names_itself() {
        let bounds = [(0.0, 1.0)];
        let build = |improvement_stop, radius_stop| {
            build_particle_swarm_solver(
                &bounds,
                &ParticleSwarmConfig {
                    improvement_stop,
                    radius_stop,
                    ..ParticleSwarmConfig::default()
                },
                0,
            )
            .err()
            .unwrap()
        };
        let improvement = |window, tol_abs, tol_rel| {
            Some(ImprovementStop {
                window,
                tol_abs,
                tol_rel,
            })
        };
        assert_eq!(
            build(improvement(0, 0.0, 0.0), None),
            "improvement_window is a whole number of at least 1, got 0"
        );
        assert_eq!(
            build(improvement(5, -1.0, 0.0), None),
            "improvement_tol_abs is a number of at least 0, got -1"
        );
        assert_eq!(
            build(None, Some(f64::NAN)),
            "radius_tol is a number of at least 0, got NaN"
        );
    }

    #[test]
    fn only_convergence_and_target_cost_count_as_converged() {
        let status = TerminationStatus::Terminated;
        assert!(converged(&status(TerminationReason::SolverConverged)));
        assert!(converged(&status(TerminationReason::TargetCostReached)));
        assert!(!converged(&status(TerminationReason::MaxItersReached)));
        assert!(!converged(&status(TerminationReason::Timeout)));
        assert!(!converged(&TerminationStatus::NotTerminated));
    }

    #[test]
    fn the_initial_simplex_size_is_a_fraction_of_the_width() {
        let transform = SineTransform::new(vec![(0.0, 1.0)]).unwrap();
        let solver = |size| {
            let config = NelderMeadConfig {
                initial_simplex_size: size,
                ..NelderMeadConfig::default()
            };
            build_nelder_mead_solver(&transform, &[0.5], &config)
        };
        assert!(solver(1.0).is_ok());
        for size in [0.0, 1.5] {
            let error = solver(size).err().expect("an invalid size");
            assert_eq!(
                error,
                format!(
                    "initial_simplex_size is a number greater than 0 and at most 1, got {size}"
                )
            );
        }
    }

    #[test]
    fn a_particle_swarm_refuses_an_infinite_bound() {
        let space = SearchSpace {
            bounds: vec![(0.0, 1.0), (f64::NEG_INFINITY, 1.0)],
            names: vec!["x".to_string(), "y".to_string()],
            log: Vec::new(),
        };
        let config = ParticleSwarmConfig::default();
        let error = optimize_particle_swarm(&space, Bowl, &config, 1, None::<NoObserver>)
            .err()
            .expect("an infinite bound");
        assert_eq!(
            error,
            "An optimizer searches inside the bounds, so they must be finite: parameter 'y' \
             has the bounds [-inf, 1]. Give it finite bounds to fit it; an infinite bound \
             serves only the prior of a sampler"
        );
    }

    #[test]
    fn a_particle_swarm_refuses_finite_bounds_too_far_apart_to_draw_between() {
        let space = SearchSpace {
            bounds: vec![(-1e308, 1e308)],
            names: vec!["x".to_string()],
            log: Vec::new(),
        };
        let config = ParticleSwarmConfig::default();
        let error = optimize_particle_swarm(&space, Bowl, &config, 1, None::<NoObserver>)
            .err()
            .expect("bounds too far apart");
        assert!(
            error.starts_with("Optimization failed: ")
                && error.contains("the bounds are too far apart"),
            "{error}"
        );
    }

    #[test]
    fn a_constrained_swarm_names_the_reason_of_bounds_too_far_apart() {
        let problem = two_rates();
        let spec = crate::ObservedDataPoint::new(8.0, "C".to_string(), 0.0);
        let (observing, operator) = problem.observing(&[spec]).unwrap();
        let held = &crate::subproblem::HeldPrediction {
            observing,
            operator,
            value: 200.0,
            settings: ConstraintSettings::for_value(200.0),
        };
        let mut space = SearchSpace::of(&problem);
        space.bounds[1] = (-1e308, 1e308);
        let swarm = OptimizationConfig::ParticleSwarm(ParticleSwarmConfig::default());
        let error = run_constrained(
            &space,
            PredictionCost::new(held),
            &swarm,
            &[0.5, 0.5],
            5,
            &held.settings,
        )
        .err()
        .expect("bounds too far apart");
        assert!(
            error.starts_with("Optimization failed: ")
                && error.contains("the bounds are too far apart"),
            "{error}"
        );
    }

    #[test]
    fn nelder_mead_refuses_an_infinite_bound() {
        let space = SearchSpace {
            bounds: vec![(0.0, f64::INFINITY)],
            names: vec!["x".to_string()],
            log: Vec::new(),
        };
        let config = NelderMeadConfig::default();
        let error = optimize_nelder_mead(&space, HalfNan, &[1.0], &config, None::<NoObserver>)
            .err()
            .expect("an infinite bound");
        assert!(
            error.starts_with("An optimizer searches inside the bounds")
                && error.contains("parameter 'x' has the bounds [0, inf]"),
            "{error}"
        );
    }

    /// A valley at `x = 1e-4` in a box that spans six orders of magnitude,
    /// and at `y = 0.3` on a linear one.
    struct LogValley;

    impl CostFunction for LogValley {
        type Param = Vec<f64>;
        type Output = f64;

        fn cost(&self, p: &Self::Param) -> Result<Self::Output, Error> {
            Ok((p[0].ln() - 1e-4_f64.ln()).powi(2) + (p[1] - 0.3).powi(2))
        }
    }

    fn log_space() -> SearchSpace {
        SearchSpace {
            bounds: vec![(1e-6, 1.0), (0.0, 1.0)],
            names: vec!["x".to_string(), "y".to_string()],
            log: vec![true, false],
        }
    }

    #[test]
    fn a_polished_swarm_on_the_log_scale_gives_the_values_of_the_parameters() {
        let config = OptimizationConfig::ParticleSwarm(ParticleSwarmConfig {
            max_iterations: 100,
            polish: Some(Box::new(NelderMeadConfig::default())),
            ..ParticleSwarmConfig::default()
        });
        let (fit, _) = run(
            &log_space(),
            LogValley,
            &config,
            &[0.5, 0.5],
            3,
            None::<NoObserver>,
        )
        .unwrap();
        let x = fit.best_parameters[0];
        assert!((x.ln() - 1e-4_f64.ln()).abs() < 1e-3, "{fit:?}");
        assert!((fit.best_parameters[1] - 0.3).abs() < 1e-3, "{fit:?}");
    }

    #[test]
    fn nelder_mead_on_the_log_scale_starts_from_the_values_it_is_given() {
        let config = OptimizationConfig::NelderMead(NelderMeadConfig::default());
        let (fit, _) = run(
            &log_space(),
            LogValley,
            &config,
            &[0.01, 0.5],
            3,
            None::<NoObserver>,
        )
        .unwrap();
        assert!(
            (fit.best_parameters[0].ln() - 1e-4_f64.ln()).abs() < 1e-3,
            "{fit:?}"
        );
        assert!(fit.best_parameters[0] > 1e-6 && fit.best_parameters[0] < 1.0);
    }

    #[test]
    fn the_log_scale_refuses_a_bound_that_is_not_positive() {
        let space = SearchSpace {
            bounds: vec![(0.0, 1.0)],
            names: vec!["x".to_string()],
            log: vec![true],
        };
        let config = OptimizationConfig::NelderMead(NelderMeadConfig::default());
        let Err(error) = run(&space, Bowl, &config, &[0.5], 3, None::<NoObserver>) else {
            // coverage: the failure of a test, a bound of 0 taken on the log scale
            panic!("the log scale took a bound of 0");
        };
        assert!(
            error.contains("log scale") && error.contains("'x'"),
            "{error}"
        );
    }

    #[test]
    fn the_space_of_the_log_scale_is_the_logarithm_of_the_values() {
        let space = log_space();
        let searched = space.searched().unwrap();
        assert_eq!(searched.bounds, vec![(1e-6_f64.ln(), 0.0), (0.0, 1.0)]);
        let point = space.to_searched(&[1e-3, 0.4]);
        assert_eq!(point, vec![1e-3_f64.ln(), 0.4]);
        let back = SearchSpace::to_values(&space.log, &point);
        assert!((back[0] - 1e-3).abs() < 1e-15 && back[1] == 0.4);
    }

    /// [`LogValley`] with the constraint `y = 0.6`, as `g(θ) − c`.
    impl Operator for LogValley {
        type Param = Vec<f64>;
        type Output = Vec<f64>;

        fn apply(&self, p: &Self::Param) -> Result<Self::Output, Error> {
            Ok(vec![p[1] - 0.6])
        }
    }

    #[test]
    fn a_constrained_run_on_the_log_scale_gives_the_values_of_the_parameters() {
        let simplex = OptimizationConfig::NelderMead(NelderMeadConfig::default());
        // A swarm scores in bulk, which asks the cost whether to parallelize.
        let swarm = OptimizationConfig::ParticleSwarm(ParticleSwarmConfig {
            max_iterations: 1000,
            ..ParticleSwarmConfig::default()
        });
        let settings = ConstraintSettings::for_value(0.6);
        for config in [simplex, swarm] {
            let run = run_constrained(&log_space(), LogValley, &config, &[0.01, 0.5], 3, &settings)
                .unwrap();
            let fit = run.fit;
            assert!(
                (fit.best_parameters[0].ln() - 1e-4_f64.ln()).abs() < 1e-3,
                "{fit:?}"
            );
            assert!((fit.best_parameters[1] - 0.6).abs() < 1e-6, "{fit:?}");
        }
    }

    /// A model whose every run fails: in its cost when `cost` is true, else
    /// in its constraint.
    struct Failing {
        cost: bool,
    }

    impl CostFunction for Failing {
        type Param = Vec<f64>;
        type Output = f64;

        fn cost(&self, _: &Self::Param) -> Result<Self::Output, Error> {
            if self.cost {
                return Err(Error::msg("the model failed"));
            }
            Ok(0.0)
        }
    }

    impl Operator for Failing {
        type Param = Vec<f64>;
        type Output = Vec<f64>;

        fn apply(&self, _: &Self::Param) -> Result<Self::Output, Error> {
            Err(Error::msg("the constraint failed"))
        }
    }

    #[test]
    fn an_error_of_the_model_on_the_log_scale_is_the_error_of_the_run() {
        let config = OptimizationConfig::NelderMead(NelderMeadConfig::default());
        let start = [0.01, 0.5];
        let failing = Failing { cost: true };
        let Err(error) = run(
            &log_space(),
            failing,
            &config,
            &start,
            3,
            None::<NoObserver>,
        ) else {
            // coverage: the failure of a test, a fit from a cost that fails
            panic!("a run whose cost fails gave a fit");
        };
        assert!(error.contains("the model failed"), "{error}");
        let settings = ConstraintSettings::for_value(0.6);
        let failing = Failing { cost: false };
        let Err(error) = run_constrained(&log_space(), failing, &config, &start, 3, &settings)
        else {
            // coverage: the failure of a test, a fit from a constraint that fails
            panic!("a constrained run whose constraint fails gave a fit");
        };
        assert!(error.contains("the constraint failed"), "{error}");
    }
}
