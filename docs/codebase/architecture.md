# Architecture

[Back to Codebase Guide](index.md)

This page shows how the code of Commol is put together, in three
diagrams. It is for a person who wants the big picture before reading files.
For the rules behind the picture, read the [Mental model](mental-model.md); to
find the file that owns a behavior, read the [Repository map](repository-map.md).

## The big picture

Commol has two halves. **Python** is the front: the user writes the model
there, and sees the results there. **Rust** is the back: it turns the model
into numbers.

```mermaid
flowchart TB
    U([User script])
    API["Python: the root commol<br/>ModelBuilder, Simulation, Calibrator"]
    CTX["Python: _model/ and the page modules<br/>Model, problem, methods: validated data"]
    BR["Bridge: py-commol/src<br/>PyO3 module commol_rs"]
    RS["Rust: crates/<br/>compiler, engines, calibration, inference"]
    U --> API
    API --> CTX
    CTX -->|model, problem and methods as JSON| BR
    BR --> RS
    RS -.->|results| API
```

| Half | Folder | Job |
|---|---|---|
| Python | `py-commol/commol/` | The public API as validated data: the root `commol` (the main flow, with its code in private packages such as `_model/` and `_simulation/`) and one module per page of the guide (`resampling/`, `plotting/`, …). |
| Bridge | `py-commol/src/` | Exposes the Rust functions to Python (PyO3), and runs their parallel work in the thread pool of `commol.parallelism.threads` (`parallel`). |
| Rust | `crates/` | Every rule about how a model becomes numbers, how it is calibrated, and how the uncertainty of a calibration is measured. |

**Golden rule:** Python never computes how a model expands or runs. It asks
Rust.

## Inside Rust

One compiler reads the model. Each engine runs the compiled model with its own
method and gives one series per output. Calibration runs an engine many times
and compares the series with the observations. Inference reads the
calibration problem to measure uncertainty. The arrows show this flow, from
top to bottom. The dashed boxes are shared: the base that every box uses, and
the statistics that the base, the compiler, calibration and inference use.

```mermaid
flowchart TB
    J[/model as JSON/]
    M["Model compiler<br/>compartments, initial state,<br/>flows, rates"]
    E1["Difference<br/>one step at a time"]
    E2["Differential<br/>ODE solver"]
    E3["Stochastic<br/>random events"]
    O[/one series per output/]
    C["Calibration<br/>the problem in layers, optimizers"]
    I["Inference<br/>parameter sample, predictive, scores,<br/>resampling, conformal, sensitivities, identifiability,<br/>priors, sequential Monte Carlo, global sensitivity"]
    F["Base: commol-core, commol-random<br/>used by every box"]
    G["Statistics: commol-statistics<br/>used by the base, the compiler, calibration and inference"]
    J --> M
    M --> E1 & E2 & E3
    E1 & E2 & E3 --> O
    O --> C
    C --> I
    I ~~~ F
    I ~~~ G
    classDef base stroke-dasharray: 5 5
    class F,G base
```

| Box | Crate | Job |
|---|---|---|
| Model compiler | `commol-model` | Expands the model into compartments, builds the initial state, plans the flows and compiles the rates. |
| Difference | `commol-difference` | Adds the change of each step: `X += derivatives`. |
| Differential | `commol-differential` | Integrates the ODEs with `diffsol`. |
| Stochastic | `commol-stochastic` | Moves whole units at random: events in continuous time, or a chain binomial draw per step. |
| Calibration | `commol-calibration` | The calibration problem in layers (forward model, observation operator, feasibility, discrepancy: a loss or the likelihood of observation models, optimization objective), and the optimizers that find the values that make an engine match observations, from one or several starts, or with one parameter or prediction held fixed (`Subproblem`). |
| Statistics | `commol-statistics` | One copy of each numerical helper (`log Σ exp`, `x ln y`, the special functions of the gamma family, the normal distribution function and its quantile, the incomplete gamma and beta functions), of the log densities of the normal, the log-normal and the Student t, of the weighted statistics: the one quantile of commol, the weighted summary of a column, the covariance, the correlation of a covariance matrix and the effective size, the estimators of the dependence of a series (the autocovariance with gaps, the robust portmanteau and the integrated time of Geyer), the spectral radius of a matrix, the inverse of a symmetric positive definite matrix with the rule of a singular one, and the compensated sum. It depends on no crate of commol. |
| Inference | `commol-inference` | What every uncertainty method returns or reads: the weighted parameter sample, the predictive of a sample, its observation noise and its scores; the resampling methods, which fit copies of the problem with other data (`CalibrationProblem::with_data`); the conformal prediction intervals; the port of sensitivities and the identifiability analyses; the distributions and priors, and the sequential Monte Carlo sampler with its targets (Gibbs posterior, ABC, the posterior of observation models); the noise, the parametric bootstrap, the log score, the exact PIT and the quantile residuals of observation models; the dependence of the values and residuals of each series against its references; the input spaces, designs, quantities of interest and estimators of global sensitivity, which run on a forward model with no observations; the profile likelihood of parameters and predictions and its thresholds. It depends on calibration, never the reverse. |

Every box uses `commol-core` (shared types, rate formulas, the
`SimulationEngine` trait, the port `Steps` of the steps of a long method).
The stochastic engines and calibration also use `commol-random` (random numbers), and so does inference. Calibration and
inference also use `commol-statistics`, whose quantile the summary of the
replicates and every method of inference take; `commol-core` uses its
spectral radius for the matrices of a process (`ScaledMatrix::variables`),
which the model compiler and the calibration constraints read. Calibration works
through the `SimulationEngine` trait, so it does not depend on a specific
engine; inference reaches an engine only through the forward model of a
calibration problem.

## Inside Python

The packages of `py-commol/commol/` form one order, from the root at the top
to the extension at the bottom, and every import points down
([The layers of the package](decisions/python-models.md#the-layers-of-the-package)).

```mermaid
flowchart TB
    ROOT["commol (the root)"]
    MET["method families<br/>scores, dependence, resampling, profiles, local, smc,<br/>conformal, identifiability, sensitivity"]
    CAL["_calibration<br/>Calibrator, InferenceMethod, CalibrationPort"]
    UNC["uncertainty<br/>ParameterSample, Predictive"]
    SIM["_simulation<br/>Simulation, results, reports, panels"]
    PLT["plotting<br/>panel and chart types, drawing"]
    MOD["_model<br/>Model, structures"]
    SET["settings and values<br/>_problem, observations, _fit, quantities,<br/>distributions, engines, parallelism"]
    BASE["base<br/>_statistics, _data, _build, commol_rs"]
    ROOT --> MET --> CAL --> UNC --> SIM --> PLT --> MOD --> SET --> BASE
```

## The path of a simulation and a calibration

```mermaid
flowchart TB
    A[ModelBuilder] -->|build| B[Model]
    B --> S[Simulation]
    S -->|model as JSON, once| K[Rust: compile the model]
    K --> R[Rust: run the engine]
    R --> SR[SimulationResults]
    K --> CAL[Calibrator]
    CAL -->|problem, once| P[Rust: calibration problem]
    P --> L[Rust: optimizer loop, one or more starts]
    L --> CR[CalibrationResult]
    CR -.->|apply_calibration_parameters| B
    P --> U[Rust: uncertainty method]
    U --> PS[ParameterSample]
    PS --> PR[Predictive: bands, scores]
```

1. `ModelBuilder` (`_model/builder.py`) collects the model, and `build`
   returns a validated `Model` (`_model/model.py`).
2. `Simulation` (`_simulation/simulation.py`) sends the model to Rust once, through
   `build_engine` (`_model/engine_state.py`). Rust compiles it.
3. Each `run` calls the Rust engine and returns `SimulationResults`
   (`_simulation/results.py`).
4. `Calibrator` (`_calibration/calibrator.py`) takes the compiled engine of a
   `Simulation` and builds the calibration problem in Rust once
   (`commol_rs.inference.CalibrationProblem`, `py-commol/src/inference.rs`).
   `run(starts=n)` runs the optimizer loop in Rust from each start, the
   starts and the particles of a swarm in parallel in the pool of
   `commol.parallelism.threads`, and returns the best `CalibrationResult`.
5. `apply_calibration_parameters` writes the result back into the `Model`.
6. `Calibrator.uncertainty(method)` runs a method on the same problem. A method
   with draws returns a result that holds a `ParameterSample`; a `Predictive`
   (`uncertainty/predictive.py`) runs its draws, and `commol.scores` checks
   them against observations.

## Checklist

- [ ] Find the half of your change in [the big picture](#the-big-picture).
- [ ] If Python needs a rule of the model, add a binding to the bridge; do not
      write the rule in Python.
- [ ] If a crate is added or removed, update [Inside Rust](#inside-rust).
      `tests/docs/test_reference.py` fails when a crate under `crates/` is
      not named on this page.

## Navigation

Previous: [Mental model](mental-model.md) | Next: [Repository map](repository-map.md)
