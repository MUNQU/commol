# Commol — Agent Guide

Commol is a compartment-modeling library: a Python API (`py-commol/commol/`)
on top of Rust engines (`crates/`): a model compiler (`commol-model`), a
difference engine and an ODE engine on `diffsol`, two stochastic engines of
whole units (`commol-stochastic`), random numbers (`commol-random`), numerical
helpers and weighted statistics (`commol-statistics`), the calibration problem
and its optimizers (`commol-calibration`), the uncertainty methods with their
parameter sample, predictive and scores (`commol-inference`), joined by PyO3
bindings (`py-commol/src/`). This file is an index. The details live in
`docs/`, and the code is the final authority.

**Golden rule: the Rust engine is the single source of truth**
([Mental model](docs/codebase/mental-model.md#the-golden-rule)).

**Documentation is mandatory.** A change, yours too, is done only when it meets
the [documentation definition of done](docs/codebase/conventions.md#documentation-definition-of-done).

## Before you change code

1. Read [Mental model](docs/codebase/mental-model.md) (5 minutes) and look at
   the diagrams of [Architecture](docs/codebase/architecture.md).
2. Find the owner of the behavior in [Repository map](docs/codebase/repository-map.md).
3. Read the [Design principles](docs/codebase/design-principles.md) and only the page of your area in [Design decisions](docs/codebase/design-decisions.md).
4. Follow the checklist for your change in the [Maintainer playbook](docs/codebase/maintainer-playbook.md).
5. Update the documentation as the [definition of done](docs/codebase/conventions.md#documentation-definition-of-done) requires.

## Commands

<!-- --8<-- [start:commands] -->
Run them from `py-commol/` with the virtual environment `py-commol/.venv`.

| Task | Command |
|---|---|
| Install dependencies | `uv sync --extra dev --extra docs` (the uv of `required-version` in `pyproject.toml`; another uv refuses to run) |
| Build the extension | `source .venv/bin/activate && maturin develop --release --features test-kind` (the tests need the test model kind; a release never has it) |
| Python tests | `pytest` |
| Documentation checks (examples, API coverage) | `pytest -m docs` |
| Coverage studies of the uncertainty methods (slow; CI runs them when what they run changes, and before a release) | `pytest -m coverage_study` |
| Python lint, types and dead code | `ruff check . ../.github/scripts && ruff format --check . ../.github/scripts && ty check commol && vulture commol .vulture_allowlist.py --min-confidence 80` |
| Rust tests (from the root) | `cargo test -p commol-core -p commol-model -p commol-difference -p commol-differential -p commol-calibration -p commol-inference -p commol-random -p commol-statistics -p commol-stochastic -p commol && cargo test -p commol --features test-kind` |
| Test coverage, as CI measures it | `pytest --cov=commol --cov-fail-under=100`; from the root, with `py-commol/.venv` active (the script runs `maturin` and `pytest`), `.github/scripts/rust_coverage.sh --summary-only` (the Rust tests and `pytest` on an instrumented extension, failing on a line that no test runs and that has no `// coverage: <reason>`; needs `cargo-llvm-cov` and the `llvm-tools-preview` component). Policy: `docs/codebase/coverage.md` |
| Rust lint (from the root) | `cargo fmt --all -- --check && cargo clippy --workspace --all-targets --all-features -- -D warnings` |
| Documentation (from the root) | `mkdocs build --strict` |
| Rust docs (from the root) | `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p commol-core -p commol-model -p commol-difference -p commol-differential -p commol-calibration -p commol-inference -p commol-random -p commol-statistics -p commol-stochastic` |

Rebuild the extension after every Rust change and every `uv sync`, before you
run `pytest`; uv never builds it (`package = false`).
`cargo build --workspace` does not link the PyO3 crate outside `maturin`; use
`clippy` and the per-crate tests instead.
<!-- --8<-- [end:commands] -->

## Rules

| Area | Rule |
|---|---|
| Commits | `type(scope): description`: scope required, one short phrase, no period, no body, no co-author or AI attribution lines. |
| Local files | Never stage or commit `CLAUDE.md` or `AGENT.md`; they are local context files. |
| Branches | One branch, `main` (trunk-based). Work on a short branch from `main`; a PR to `main` goes through the merge queue and is squash-merged. A release is a tag on `main`; a branch `release/X.Y` is cut from its tag only to fix an old version. See [Development workflow](docs/development/workflow.md). |
| Rust toolchain | `rust-toolchain.toml` pins the one Rust version of local builds, hooks and CI. Never use a floating `stable` in a workflow; Dependabot proposes each newer stable release in its own PR: [The Rust toolchain](docs/development/workflow.md#the-rust-toolchain). |
| Tests | Run the Rust and the Python suites before you call a change done. Put a Python test in the package of its guide page, build models with `tests/support/`, and check a result: [Tests](docs/codebase/tests.md). |
| Comments | Describe the code as it is, never how it came to be. See [Conventions](docs/codebase/conventions.md). |
| Docs | **Mandatory.** Every change ships with its documentation, in the agreed format and quality: the [documentation definition of done](docs/codebase/conventions.md#documentation-definition-of-done). |
| Planning | Work is a GitHub issue written from `.github/ISSUE_TEMPLATE/`: a proposal (label `proposal`) holds the requirements with their tests, the decisions and the tasks; its blockers and milestone set the order and the release, and the [project](https://github.com/orgs/MUNQU/projects/1) shows its status. Two proposals run in parallel when no link joins them and neither changes what the other touches (`.github/scripts/parallel.py`). The next one is `.github/scripts/next.sh`; start it with `.github/scripts/start.sh <number> <type>/<name>`, never by hand. A bug gets the milestone of the nearest release it fits when it is opened; at the close of a release, every issue still open in its milestone moves to another, with a comment that says why. Each milestone has an audit (label `audit`, template `audit.md`), which checks what it implements against its articles, closes last and never moves to another milestone; a proposal that adds a method first gives its verdict of use. A change updates every open issue it affects (body and a comment; `python .github/scripts/affected.py --closes <number>` lists them), and work it leaves undone goes to an open issue, never only to a comment of the closed one. A pull request says `Closes #N`. See [Planning](docs/development/workflow.md#planning). |
| Releases | Follow [Release process](docs/development/release.md): a release issue (label `release`) holds the checklist, and the notes come from the changelog (`.github/scripts/release_notes.py`). A published PyPI version is final. |

## If you need to…

<!-- --8<-- [start:tasks] -->
| Task | Start with | Then check |
|---|---|---|
| Change how a model expands into compartments | `crates/commol-model/src/builder.rs` (`expand`) | `layout.rs`, `py-commol/commol/_model/engine_state.py` |
| Change how transitions become flows | `crates/commol-model/src/flows.rs` | `helpers.rs`, `system.rs` (`flow_rates`, `flow_changes`, `derivatives`), `_model/equations.py` (`DynamicsDescription`) |
| Change the difference step, or the ODE engine and its solver settings | `crates/commol-difference/src/simulation.rs`; `crates/commol-differential/src/solve.rs` | `crates/commol-core/src/simulation_engine.rs`, `crates/commol-differential/src/lib.rs`, `crates/commol-core/src/types/engine.rs` (`OdeSolver`), `py-commol/commol/engines/engine.py` |
| Add a model type (engine) | `crates/commol-core/src/types/engine.rs` (`EngineType`) | `py-commol/src/engine.rs` (`Engine`), `py-commol/commol/engines/engine.py`, the checklist "Model type (engine)" in `docs/codebase/maintainer-playbook.md` |
| Add a model kind | `py-commol/commol/_model/structure.py` (`ModelStructure`) | `crates/commol-core/src/types/structure.rs`, `crates/commol-core/src/types/engine.rs` (`ModelKind`), `py-commol/src/engine.rs`, the checklist "Model kind" in `docs/codebase/maintainer-playbook.md` |
| Change how a rate reads the neighbors of a unit, or a matrix between categories (`matrix_sum`, `<M>_radius`) | `crates/commol-model/src/flows.rs` (`resolve_neighbors`); `crates/commol-model/src/matrices.rs` (`MatrixSums`, `matrix_variables`, `check_matrices`) | `crates/commol-core/src/types/aggregate.rs` (`Neighbors`), `builder.rs` (`check_model`), `py-commol/commol/_model/neighbors.py`; for a matrix `crates/commol-core/src/types/process.rs` (`CategoryMatrix`), `jit/ast.rs` (`Expr::MatrixSum`), `crates/commol-statistics/src/linear_algebra.rs` (`spectral_radius`), `py-commol/commol/_model/matrix.py`, `_model/builder.py` (`add_matrix`), `_model/formula_tree.py`, `_model/unit_checks.py`, `_model/equations.py` |
| Change impulses | `crates/commol-model/src/system.rs` (`apply_impulses`) | `crates/commol-stochastic/src/units.rs` (`apply_impulses`), every engine of the aggregate kind, `crates/commol-model/src/rules.rs` (`check_impulse`), `py-commol/commol/_model/transition.py` |
| Change which positions a model type accepts, or how results, windows and reports read them | `crates/commol-core/src/types/engine.rs` (`EngineType::check_position`); `py-commol/commol/_simulation/results.py` | `crates/commol-core/src/position.rs` (`same_position`, `STEP_POSITION_LIMIT`), `crates/commol-model/src/stops.rs` (`Breakpoints`, `Stop`), `crates/commol-calibration/src/observation.rs` (`index_at`, `window_increments`, the grid of windows), each engine's `check_position`, `crates/commol-calibration/src/calibration_problem.rs` (`check_positions`), `_simulation/windows.py`, `_simulation/reports.py`, `_simulation/panels.py`, `uncertainty/panels.py`, `uncertainty/predictive.py` |
| Change axis units, the calendar of an axis or axis patterns | `py-commol/commol/_model/axis_units.py`; `py-commol/commol/_model/patterns.py` | `crates/commol-calibration/src/observation.rs` (the grid of windows), `_model/units.py`, `crates/commol-core/src/types/engine.rs` (`RateMeaning`), `docs/guide/units-and-equations.md`, `docs/guide/axis-patterns.md` |
| Change a figure | `py-commol/commol/plotting/` (`plotting/panels.py` and `charts.py`, the data types; `figures.py`, the drawing) | the panels or charts of the result (`_simulation/plots.py` and `_simulation/panels.py`; `uncertainty/plots.py` and `uncertainty/panels.py`; `sensitivity/plots.py`; `profiles/plots.py`), `plotting/compared.py` (`plot_compared`), `plotting/forest.py` (`plot_forest`), `docs/guide/simulations.md` (Plotting), `docs/codebase/decisions/figures.md` |
| Add a function, a variable or an operator to rate expressions, or change their grammar | `crates/commol-core/src/math_expression/` (`language.rs`: `FUNCTIONS`, `check`; `jit/parser.rs`: `parse_expression`, `MAX_NESTING`, `MAX_NODES`) | `jit/ast.rs` (`Expr`), `jit/codegen.rs`, `tree.rs` (the tree as JSON), `py-commol/commol/_model/formula_tree.py` (the tree in Python, `OPERATORS`), `py-commol/commol/_model/unit_checks.py` (`_FUNCTION_UNITS`, `_OPERATIONS`), `_model/equations.py` (`_LatexWriter`), `docs/guide/mathematical-expressions.md` |
| Change initial conditions | `py-commol/commol/_model/initial_conditions.py` | `crates/commol-model/src/builder.rs` (`initial_state`, `check_stratification_fractions`), `crates/commol-core/src/types/aggregate.rs` (`StratificationFractions`), `crates/commol-model/src/rules.rs` (the rule of an amount or a fraction), `py-commol/commol/_model/aggregate.py`, `docs/guide/building-models.md` |
| Change a stochastic engine (events, chain binomial, whole units), seeds or samplers | `crates/commol-stochastic/src/` (`events.rs`, `steps.rs`, `units.rs`); `crates/commol-random/` (`streams.rs`: the seed streams of every method that draws from a seed) | `crates/commol-core/src/types/engine.rs` (`StochasticEventsSettings`, `Rounding`, `is_stochastic`), `crates/commol-model/src/system.rs` (`flow_changes`, `breakpoints`), `crates/commol-core/src/simulation_engine.rs` (`set_seed`, `run_replicates`), `py-commol/commol/engines/engine.py`, `py-commol/commol/_simulation/simulation.py` (`replicates`), `docs/guide/stochastic.md` |
| Change calibration | `crates/commol-calibration/src/calibration_problem.rs` and its layers (`forward.rs`, `observation.rs`, `feasibility.rs`, `discrepancy.rs`, `objective.rs`); `crates/commol-calibration/src/starts.rs` | `values.rs`, `crates/commol-model/src/initial_conditions.rs`, `crates/commol-calibration/src/settings.rs` (the problem as Python writes it), `py-commol/commol/_calibration/calibrator.py`, `py-commol/src/inference.rs` (`CalibrationProblem`) |
| Add or change an observation model or the likelihood | `crates/commol-calibration/src/likelihood/` (`likelihood/mod.rs`, `density.rs`, `sums.rs`: densities, tails, scores, information) | `crates/commol-inference/src/predictive.rs` (`draw_observation`, `draw_sum`), `crates/commol-statistics/src/special.rs`, `py-commol/commol/observations/models.py`, `docs/guide/uncertainty/observation-models.md` |
| Add an uncertainty method | `crates/commol-inference/` (its settings in `settings/`) | `py-commol/src/` (`inference.rs` or the module of its family), the module of its family (`py-commol/commol/resampling/`, …: its methods, its results and their runners; the method names its runner in `_runner`), `_calibration/method.py`, the checklist "Uncertainty method" in `docs/codebase/maintainer-playbook.md` |
| Change a profile, its thresholds or a subproblem that holds a quantity | `crates/commol-inference/src/profiles/` (`tracer.rs`, `threshold.rs`, `verdict.rs`, `resets.rs`), `crates/commol-calibration/src/subproblem.rs` | `crates/commol-calibration/src/optimization.rs` (`optimize_subproblem`), `py-commol/src/profiles.rs`, `py-commol/commol/profiles/methods.py`, `profiles/runners.py`, `docs/guide/uncertainty/profiles.md` |
| Change sensitivities or identifiability | `crates/commol-inference/src/sensitivity/`, `crates/commol-inference/src/identifiability/` | `crates/commol-core/src/simulation_engine.rs` (`accuracy`, `at_accuracy`), `crates/commol-statistics/src/linear_algebra.rs` (`singular`), `py-commol/src/identifiability.rs`, `py-commol/commol/identifiability/methods.py`, `identifiability/runners.py`, `docs/guide/uncertainty/identifiability.md` |
| Change a bootstrap, the jackknife, blocks or residual noise | `crates/commol-inference/src/resampling/` | `crates/commol-calibration/src/calibration_problem.rs` (`with_data`), `py-commol/src/inference.rs` (`bootstrap`, `jackknife`), `py-commol/commol/resampling/methods.py`, `resampling/runners.py`, `docs/guide/uncertainty/resampling.md` |
| Change a sequential Monte Carlo method (the sampler, a target, a move kernel) or a prior | `crates/commol-inference/src/smc/` (`sampler.rs`, `gibbs.rs`, `abc.rs`, `kernel.rs`); `distribution.rs`, `priors.rs`, `transform.rs` | `py-commol/src/smc.rs`, `py-commol/commol/smc/methods.py`, `distributions/distributions.py`, `smc/runners.py`, `docs/guide/uncertainty/smc.md` |
| Change a conformal method, its scores or its quantile | `crates/commol-inference/src/conformal/` | `py-commol/src/conformal.rs`, `py-commol/commol/conformal/methods.py`, `conformal/runners.py`, `docs/guide/uncertainty/conformal.md` |
| Change a sensitivity method, a design or a quantity of interest | `crates/commol-inference/src/global_sensitivity/`; `design.rs`, `crates/commol-inference/src/quantity.rs`, `batch.rs` | `crates/commol-calibration/src/forward.rs` (`unobserved`), `py-commol/src/sensitivity.rs`, `py-commol/src/quantity.rs`, `py-commol/commol/quantities/quantities.py`, `sensitivity/methods.py`, `sensitivity/analysis.py`, `sensitivity/runners.py`, `_simulation/results.py` (`quantities`), `docs/guide/uncertainty/sensitivity.md` |
| Change a local approximation (the curvature, Laplace, the sandwich, the Laplace mixture) or PSIS | `crates/commol-inference/src/local/`; `psis.rs`, `importance.rs` | `crates/commol-calibration/src/likelihood/density.rs` (`scaled_information`, `scaled_scores`, `units`), `discrepancy.rs` (`term_derivatives`), `crates/commol-statistics/src/linear_algebra.rs` (`symmetric_inverse`, `singular`), `py-commol/src/local.rs`, `py-commol/commol/local/methods.py`, `local/runners.py`, `docs/guide/uncertainty/local.md` |
| Change the parameter sample, the predictive, the scenarios, the scores, the dependence analyses or the quantile | `crates/commol-inference/src/sample.rs`, `predictive.rs`, `scores.rs`, `dependence/`; `crates/commol-statistics/src/statistics.rs` (the one quantile, also of the replicates of a calibration), `commol-statistics/src/dependence.rs` (the estimators of dependence) | `py-commol/commol/uncertainty/sample.py`, `uncertainty/predictive.py`, `uncertainty/scenarios.py`, `scores/rules.py`, `py-commol/commol/dependence/`, `docs/guide/uncertainty/index.md`, `uncertainty/dependence.md` |
| Change the Python API | the package of its module: `py-commol/commol/<module>/`, or a private package of the root (`_model/`, `_simulation/`, `_calibration/`, …) | `py-commol/tests/suite/public_surface.py`, `docs/api/`, the guide page of that feature |
| Expose a Rust function to Python | `py-commol/src/`; `py-commol/src/engine.rs` for a function that takes an engine; `parallel` (`py-commol/src/parallelism.rs`) to run parallel work; a data object as JSON, read with `read` of `py-commol/src/json.rs` and sent with `engine_json` (`py-commol/commol/_data/engine_json.py`) | `py-commol/commol/commol_rs/_commol_rs.pyi`, `py-commol/commol/_model/engine_state.py` (the only Python caller of the engine queries) |
| Change the threads of parallel work | `crates/commol-core/src/parallelism.rs` (`Parallelism`) | `py-commol/src/parallelism.rs` (`parallel`), `py-commol/commol/parallelism/threads.py` (`commol.parallelism.threads`), `docs/guide/parallelism.md` |
| Change the version or the commit a build reports | `py-commol/build.rs`, `py-commol/src/build_info.rs` | `py-commol/commol/_build/info.py`, `.github/actions/set-version`, `docs/development/release.md` |
| Change how a model is described | `py-commol/commol/description/blocks.py` (blocks), `_model/describe.py` (layouts) | `ModelStructure.describe`, `_model/aggregate_description.py`, `description/render.py` (renderers), `docs/guide/describing-models.md` |
| Change reports | the block of the object, in its package: `py-commol/commol/_simulation/reports.py` (a run, an ensemble), `_model/applied_parameters.py` (`Model.applied_parameters`), `identifiability/report.py` (`IdentifiabilityReport.report`) | the methods that call them (`_simulation/results.py`: `SimulationResults.report`, `SimulationReplicates.report`; `uncertainty/predictive.py`: `Predictive.report`; `_model/model.py`: `Model.applied_parameters`; `identifiability/results.py`: `IdentifiabilityReport.report`), `ModelStructure.report_sections`, `_model/report.py`, `docs/codebase/decisions/results.md` (Reports) |
<!-- --8<-- [end:tasks] -->

## Documentation map

| You are… | Read |
|---|---|
| Using commol | `docs/getting-started/`, `docs/guide/`, `docs/api/` |
| Changing commol | `docs/codebase/` (start at [the index](docs/codebase/index.md)) |
| Releasing or merging | `docs/development/` |
