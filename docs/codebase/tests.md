# Tests

[Back to Codebase Guide](index.md)

Where a Python test goes, how it builds its model, what it must check, and
how long it may take. The Python tests live in `py-commol/tests/`; the Rust
tests are `#[cfg(test)]` modules and the `tests/` folder of each crate.

## Layout: one package per guide page

A test goes in the package of the guide page that documents the behavior it
checks, so "where is the test of X" has the same answer as "where is the guide
of X". A pure-Python helper (`_model/axis_units.py`,
`uncertainty/intervals.py`) goes in the package of its feature. The exceptions are
`reference_models/`, which checks published models across features (see
[Reference models](#reference-models)), and `model_kinds/`, which runs a model
kind that is not aggregate through every generic layer.

| Package | Tests of | Guide page |
|---|---|---|
| `building/` | The builder, parameters, stratifications, reserved names, save and load | [Building Models](../guide/building-models.md) |
| `transitions/` | Flows, `$compartment`, stratified rates, impulses | [Transitions](../guide/transitions.md) |
| `rates/` | Formulas, functions, variables, the rules and limits of a formula, the tree of a formula that Python reads from the engine | [Mathematical Expressions](../guide/mathematical-expressions.md) |
| `axis_patterns/` | `AxisPattern` formulas, runs and schedules | [Axis Patterns](../guide/axis-patterns.md) |
| `initial_conditions/` | Bin, stratification and compartment fractions; the initial state | [Building Models](../guide/building-models.md#the-structure-aggregate) |
| `simulation/` | Runs, `run_at`, results and their positions, differential models, outputs, the window grid and windowed totals, `AxisUnits` | [Running Simulations](../guide/simulations.md) |
| `stochastic/` | The stochastic engines of an aggregate model through the layers: their means against the deterministic engines, whole units, calibration with replicates (the closed forms are in `crates/commol-stochastic/tests/oracles.rs`) | [Stochastic Simulation](../guide/stochastic.md) |
| `units/` | Unit checks of an equation (`test_unit_checks.py`), of the operators and the functions of the language (`test_expression_units.py`) and of a model (`test_model_units.py`); the step unit, the unit of the axis and a position in a rate (`test_time_units.py`); the dates of an axis with an origin (`test_calendar_axis.py`) | [Units](../guide/units-and-equations.md) |
| `description/` | `Model.describe`, its sections and blocks, the renderers and their snapshots (`description/snapshots/`), the equations of the dynamics (`equation_forms` in `support/description.py`) | [Describing a Model](../guide/describing-models.md) |
| `calibration/` | One file per calibration page: `test_problem.py`, `test_optimizers.py`, `test_starts.py`, `test_constraints.py`, `test_observations.py`, `test_initial_conditions.py`, `test_write_back.py`; the polish of a swarm with Nelder-Mead (`test_polish.py`); a run below zero, which the calibration avoids (`test_infeasible_runs.py`); and the path of a setting that the engine rejects (`test_settings.py`) | [Model Calibration](../guide/calibration.md) and its sub-pages |
| `uncertainty/` | The parameter sample, the one quantile, the predictive, the scores, the entry points `Calibrator.uncertainty` and `SensitivityAnalysis.run`, the range rule of every setting (`test_ranges.py`) and of every count and every seed a binding or an entry point takes (`test_counts.py`), and the coverage harness (`test_coverage.py`, marker `coverage_study`) | [Uncertainty](../guide/uncertainty/index.md) |
| `parallelism/` | The setting of the threads and its levels, the threads that each parallel method runs on, a swarm in parallel, and one result for one seed whatever the threads and the level (`test_threads.py`). A new parallel method adds a case to `METHODS` | [Threads and Parallelism](../guide/parallelism.md) |
| `reporting/` | Reports, and the JSON file of a result: every result reads back equal and feeds the methods (`test_result_json.py`) | [Reports](../guide/reports.md), [Saving a result](../guide/calibration.md#saving-a-result) |
| `plotting/` | The figures of results (`plot` of `SimulationResults`, `SimulationReplicates`, `Predictive` and of the results of sensitivity methods and profiles), their panels (`plotting/panels.py`, `_simulation/panels.py`) and their style: what every figure does (`test_figures.py`), the figures of a run (`test_run_figures.py`), the bands of a predictive and of replicates (`test_band_figures.py`), the panels of observed series (`test_observed_series.py`) and their `window_style` and `band_keywords` (`test_window_style.py`), the style of the observed points and of the band in every figure, `observed_keywords` and `band_keywords` (`test_figure_keywords.py`), the panels of a sum of series (`test_summed_series.py`), `plot_compared` (`test_compared.py`) and `plot_forest` with the interval mark of a chart (`test_forest.py`) | [Running Simulations](../guide/simulations.md#plotting) |
| `docs/` | The documentation examples and the API coverage (marker `docs`) | — |
| `reference_models/` | Published models against their stated results, one module per model family | — (across features) |
| `model_kinds/` | The test model kind (`support/kinds.py`) through a simulation, a calibration, a report and a plot; the check that an engine runs its kind; the variants of a structure (`UnstratifiedVariant`). It needs the extension built with `--features test-kind`. | — (across features; [Design decisions](decisions/model-kinds.md#one-interface-for-every-model-kind)) |
| `suite/` | The rules of this page that a program can check, for the Python tests (`test_rules.py`) and for the Rust tests (`test_rust_rules.py`), the rules of what the engine holds: the names and ranges of the settings, the windows and the stub of the extension (`test_engine_rules.py`), the layers: no crate of `crates/` depends on PyO3 or on the bridge, each class of the bridge is a handle or a result, no module of commol converts to Rust, no binding reads a value of an enum from its name and the public surface: the exports of each module are the names of `public_surface.py`, each public name has one module, the packages are the public modules and private packages, every class that a public member returns is exported (`private_outputs`), in the module of the package that defines it (`test_a_result_is_in_the_module_of_its_page`), a user can pass every class that a public signature takes (`private_inputs`), a choice among names is a `Literal`, no validator is public, no base is public unless a member returns it, and the dependencies point one way, by the layers of `LAYERS` (`test_architecture.py`), the methods: each method names its runner, each runner sends its method whole and calls the bridge at most once, and no method excludes a field (`test_methods.py`), the names a user writes and the results that public objects return (`public_surface.py`), the two shapes of a value: the engine reads back the `model_dump()` of each data class whose JSON it reads (`test_bridge.py`), the plugin that records how long each test takes (`durations.py`), the settings of commol that the rules read: their names and the range constraints of the pydantic models (`settings.py`), the checks of the package as a whole: its version (`test_version.py`) and its logging, in a fresh interpreter (`test_logging.py`), the checks of CI: its rights, its pinned tools, the workspace of the crates and the commands the documentation shows (`test_workflows.py`), and the checks of the scripts of `.github/scripts/`: the next issues and what can run in parallel (`test_planning.py`), the precedence levels (`test_levels.py`), the links of the releases (`test_releases.py`), the REST calls (`test_github.py`), the affected issues (`test_affected.py`), the release notes (`test_release_notes.py`) and the Rust lines no test runs (`test_rust_uncovered.py`). No test calls GitHub: each one patches the REST calls (`support/planning.py`) | — |
| `support/` | No tests: the code the tests share, with a valid object of each data class whose JSON the engine reads (`support/data_objects.py`), a result of each subclass of `ResultModel` on the public surface, from a small run (`support/results.py`: `EXAMPLES_OF_RESULTS`), and the walk of the public surface: the members of each exported name, the types their signatures name, quoted or not, the results they return, and the checks of the inputs and the outputs, `private_inputs` and `private_outputs` (`support/surface.py`). `support/plotted.py` reads figures and imports matplotlib, so `tests/support` does not import it: a module of `plotting/` imports it by name | — |

A module of `tests/` has at most 600 lines. When it grows past that, split it
by topic inside its package. `tests/suite/test_rules.py` checks the limit, that
each package has a row in this table, and that the row of `suite/` names each
of its modules.

## Models: use the factories

- Build models with the factories of `tests/support/models.py`:
  `abc_builder` (A → B → C), `abcd_builder` (A → B → C → D) and
  `a_to_b_builder`, and the special models
  `override_builder`, `shared_category_builder`,
  `conditional_pathway_builder`, `mixed_units_builder` (A and B in `item`,
  C in `mg/l`) and `fan_builder` (constant flows from A to `B0`, `B1`, …). A factory returns a `FactoryBuilder`: a
  `ModelBuilder` of the process and the `Aggregate` that lays it out
  (`builder.structure`, which `set_structure` replaces). A keyword overrides
  one part of the default model, so a test names only what it changes. `build` builds for difference
  equations; `build_ode` builds for differential equations, with the tight
  solver settings `TIGHT` by default; `build_stochastic` builds for a
  stochastic engine (`STOCHASTIC_ENGINES`, and `MEAN_FIELD`, the deterministic
  engine of each); `run` builds and simulates.
- Build a model by hand only when one test needs it and no factory keyword
  expresses it. A model that a second file needs goes to `support/`.
- Test models use abstract names, as examples do: bins `A`, `B`, `C`,
  parameters `k1`, `k2`, categories `g1`, `t1`. Only `tests/reference_models/`
  and the support code that only it uses (`support/oracles.py`,
  `support/flows.py`) keep the names of their published source.
- Fixtures that more than one module uses:
  - `tests/conftest.py`: `abc_model` and `abc_simulation`, the default model
    of `abc_builder` and its simulation; `close_figures`, which runs for every
    test and closes the figures it drew, and imports no plotting library when
    it drew none.
  - `tests/calibration/conftest.py`: `truth`, `abc_builder` at the values to
    recover, and `truth_run`, 100 steps of it.
  - `tests/uncertainty/conftest.py`: `calibrator`, which fits `k1` and `k2` of
    `abc_builder` to `truth_run_50`, 50 steps at the values to recover;
    `simulation`, the default model of `abc_builder`, for the sensitivity
    methods.
  - `tests/plotting/conftest.py`: `run`, 100 steps of the default model of
    `abc_builder`; `prcc_result`, `morris_result`, `sobol_result` and
    `profile_result`, the results that the figures draw.

  A fixture name has one meaning in the whole suite: no two conftest files
  define a fixture of one name, and `tests/suite/test_rules.py` checks it. A
  fixture is function-scoped unless its cost is measured; a wider scope never
  holds an object a test can change. A class-scoped fixture is never an
  instance method (removed in pytest 10).

## Every test checks a result

A test compares a result with an oracle:

| Oracle | Example |
|---|---|
| A value computed by hand in the test | `reference_run` (`tests/support/reference.py`) evaluates the flows in plain Python, as the engine does: every flow from the state at the start of the step, no clamping. `tests/rates/test_formulas.py` compares whole trajectories with it. |
| An analytic value | An outflow rate `d` on every bin gives `total(t) = total(0) (1 - d)^t` (`tests/transitions/test_compartment_placeholder.py`). |
| An invariant | A total that the model keeps (`assert_total_conserved`); two paths that must agree, such as a bin id and the explicit sum of its compartments. |
| What a stated result predicts about a run | `tests/support/oracles.py`, for the reference models: `final_size` solves the final size relation, `assert_threshold` checks that a model grows at a reproduction number of `1.05` and decays at `0.95`, `settled` reads a limit once doubling the horizon no longer moves it. |

"It runs" is not a result. A test whose only check is that no exception
occurs is allowed only when the exception is its subject, such as a validator
that accepts a valid input; it calls `assert_accepted(check, *args)`
(`tests/support/assertions.py`), which fails with the message of the
rejection.

A test checks the behavior of commol. It does not check:

- the behavior of Python, pydantic, NumPy or another library, such as a
  `str` path that `pathlib` accepts, or an unknown keyword that Python rejects;
- a default of a pydantic model or of a binding;
- an attribute read back as the test set it;
- the absence of an API that was removed: that is history, not behavior.

`tests/suite/test_rules.py` and `tests/suite/test_rust_rules.py` check the part
of this that a program can read: every Python test has an `assert`, a
`pytest.raises`, `pytest.warns` or `pytest.fail`, a call of
`np.testing.assert_*`, or a call of a helper of `tests/` that has one; every Rust test has an `assert*!`, `panic!` or
`unreachable!`, calls a function of its crate that has one, is
`#[should_panic]`, or returns a `Result`. Review checks the rest.

A Rust test that must run on the main thread is a file of `tests/` with its
own `main`, declared as a `[[test]]` with `harness = false` in the manifest
of its crate: `crates/commol-core/tests/jit_memory.rs`, declared in
`crates/commol-core/Cargo.toml`. Its
`main` checks a result as a `#[test]` does. Under the harness of libtest, a
`main` never runs and the target passes with 0 tests, so
`test_rust_rules.py` checks that every file of `tests/` that defines `main`
is declared so.

## Duplicates

Two tests do not check the same behavior with the same inputs. Candidates
come from the coverage of each test:

```bash
COVERAGE_CORE=ctrace pytest --cov=commol --cov-context=test --cov-report=
```

The `sysmon` core, the default of coverage on Python 3.14, records a line only
for the first test that runs it, so it gives most tests no context. Two tests of one module whose covered lines are equal,
or one inside the other, are a candidate. Coverage does not decide: two tests
can run the same lines and check different results. Read both, and keep one
only when the other checks nothing that it does not: the same output for the
same input, or a weaker check of the same output (`"+" in formula` against
the exact formula).

## Tolerances

- `assert_close(actual, expected, rel=…, abs=…)` (`tests/support/assertions.py`)
  needs a stated tolerance, and reports the key and the index of the first
  difference.
- `ENGINE_REL = 1e-9` compares the engine with a hand computation of the same
  arithmetic: only the order of the floating-point operations differs.
- `ODE_REL = 1e-6` compares a differential model with a closed form, a final
  size or an equilibrium. `flow_model` solves with `FINE` (`TIGHT` with
  `atol = 1e-12`), so the error of a value near zero stays below its own size.
- `pytest.approx` with its default (relative `1e-6`) suits a single value
  computed by hand.
- An optimizer result states the tolerance its convergence allows, for example
  `abs=1e-5` for Nelder-Mead on noise-free data.
- `np.testing.assert_allclose` skips masked values. Read the points of a
  matplotlib collection as floats (`np.asarray(offsets, dtype=float)`, as
  `scatter` in `tests/support/plotted.py` does), so a point at `None`
  is NaN and fails.

## Reference models

`tests/reference_models/` shows that commol can state published models and
computes their stated results. A module holds one model family and is named
after the published model (`test_pulse_vaccination.py`); a test checks one stated
result (`test_the_fixed_point_starts_the_periodic_orbit`).

- **Attribution.** The module docstring has a `References` section in the NumPy
  format with the original papers of the model and of its parameter values
  (authors, year, title, journal, DOI). A value or a result taken from a paper
  cites it in a comment next to the value. A model with no primary source is
  not added.
- **Independent oracle.** The expected value comes from the stated result,
  computed with `math` or `numpy`: a closed form, a root of the final size
  relation, a spectral radius. A test never compares commol with commol. A
  quantity that commol does not output, such as a reproduction number, is
  checked through what it predicts about a run (`tests/support/oracles.py`).
- **Equations.** To check that a model has the stated equations, `increments`
  reads its right-hand side at one state: a difference-equation step adds the
  flows of the state it starts from, and both engines compile the same flows.
- **Tolerances.** `ENGINE_REL` for a discrete model, `ODE_REL` for a
  differential one; an asymptotic result is read with `settled`, and the test
  states its horizon.
- **Gaps.** A model that commol cannot state, or computes wrong, gets a test
  marked as [Skips, expected failures and ignored tests](#skips-expected-failures-and-ignored-tests)
  says, with the open issue of the finding.

To add a test, write the model with `Flow` and `flow_model` (`tests/support/flows.py`)
from the initial value of each bin, compute the stated result in the test,
and cite the papers.

## Skips, expected failures and ignored tests

- An `xfail` is `strict=True` and its reason starts with the open issue that
  fixes it (`reason="#196: …"`): the fix makes the test pass, and the strict
  marker then fails the run until the fix removes it.
- A test that skips when an optional dependency is missing runs in at least
  one CI job: the `dev` extra installs `pydot`, and Python Coverage and the
  job Test of Build on Ubuntu install `latexmk`.
- A Rust `#[ignore]` gives a reason with the `cargo test` command that runs it,
  such as the benchmarks of `crates/commol-differential/src/tests.rs`. A
  benchmark also asserts that the methods it times give the same result.

`tests/suite/test_rules.py` checks the `xfail` markers, and
`tests/suite/test_rust_rules.py` the reasons of `#[ignore]`.

## Time budget

A test takes at most 1 s, setup and teardown included, in the job Test of
Build on Ubuntu, which runs every test without coverage. Coverage slows a test
that runs much Python up to ten times, so the run under coverage (Python
Coverage) skips the check, and so does a run off Linux. A test over 0.5 s stays only if it checks what no faster test checks,
with the smallest inputs that still check it: a shorter horizon, fewer steps,
fewer replicates. `tests/suite/durations.py` records the time of each test,
and `test_slow_tests_are_listed` runs last and fails on a test over the budget
that the table below does not list.

The coverage studies (`coverage_study`) are the one exception. A study counts
how often an interval covers the truth over hundreds of synthetic data sets;
fewer data sets widen its tolerance until it checks nothing, so it cannot
shrink to the budget. They do not run less often than the code they check:
Build runs them for every pull request that changes what they run,
and the release runs them before it publishes ([CI pipelines](../development/workflow.md#continuous-integration-pipelines)).
`test_every_coverage_study_runs_in_a_group_of_the_workflow` checks that
`coverage.yaml` runs each of them, and
`test_the_studies_run_for_a_change_of_any_crate_they_use` that a change of
`commol-inference`, of a crate it depends on or of the engines of their models
(difference and stochastic) runs them.

The check reads the wall time of the run, so a machine that runs other work
at the same time can exceed the budget. `pytest --durations=20` shows the
slowest tests; Python Coverage prints them, slowed by coverage. A row names
a test, or one case of a parametrized test with its parameter in brackets.

| Test | Why it takes longer |
|---|---|
| `tests/description/test_rendering.py::TestLatex::test_the_latex_document_compiles` | It compiles the LaTeX description with `latexmk`; the first TeX run of the job loads its formats. No other test checks that the document compiles. |
| `tests/plotting/test_panels.py::test_the_panels_of_a_run_need_no_matplotlib` | It starts a new Python process that imports commol and computes the panels of a run; only a new process shows that the panels import no matplotlib, because the other tests of the session import it first. |
| `tests/docs/test_examples.py::test_page_examples_run[docs/guide/simulations.md]` | It runs every example of the page, which draws and saves four figures with matplotlib, one label per plotted position; the figures are what the page documents. |
| `tests/docs/test_examples.py::test_page_examples_run[docs/guide/examples.md]` | It runs the ten examples of the page, from a first run to a fit with a bootstrap, its predictive and two scenarios, and draws and saves their figures with matplotlib; the page shows the whole workflow, and its replicates and bootstrap are already small. |

## Navigation

Previous: [Design principles](design-principles.md) | Next: [Coverage and mutation testing](coverage.md)
