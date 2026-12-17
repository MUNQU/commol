//! Closed-form checks of the differential engine.

use std::time::Instant;

use commol_core::{Accuracy, Model, SimulationEngine};
use commol_difference::DifferenceEquations;

use super::DifferentialEquations;

/// A model with one compartment per bin, built from JSON.
///
/// `bins` holds `(id, initial amount)`, `parameters` `(id, JSON value)`,
/// `transitions` the JSON objects of the transitions.
fn model(
    engine_type: &str,
    bins: &[(&str, f64)],
    parameters: &[(&str, &str)],
    accumulators: &[&str],
    transitions: &[String],
    settings: &str,
) -> Model {
    let bin_json: Vec<String> = bins
        .iter()
        .map(|(id, _)| format!(r#"{{"id":"{id}","name":"{id}"}}"#))
        .collect();
    let amounts: Vec<String> = bins
        .iter()
        .map(|(id, amount)| format!(r#""{id}":{amount:?}"#))
        .collect();
    let parameter_json: Vec<String> = parameters
        .iter()
        .map(|(id, value)| format!(r#"{{"id":"{id}","value":{value}}}"#))
        .collect();
    let accumulator_json: Vec<String> = accumulators
        .iter()
        .map(|id| format!(r#"{{"id":"{id}","name":"{id}"}}"#))
        .collect();
    let json = format!(
        r#"{{"name":"m","parameters":[{}],
        "engine":{{"type":"{engine_type}"{settings}}},
        "process":{{"bins":[{}],"accumulators":[{}],
        "stratifications":[],"transitions":[{}]}},
        "structure":{{"kind":"aggregate","bin_amounts":{{{}}}}}}}"#,
        parameter_json.join(","),
        bin_json.join(","),
        accumulator_json.join(","),
        transitions.join(","),
        amounts.join(","),
    );
    serde_json::from_str(&json).expect("valid model JSON")
}

fn transition(id: &str, source: &[&str], target: &[&str], rate: &str, extra: &str) -> String {
    let quote = |ids: &[&str]| {
        ids.iter()
            .map(|id| format!(r#""{id}""#))
            .collect::<Vec<_>>()
            .join(",")
    };
    format!(
        r#"{{"id":"{id}","source":[{}],"target":[{}],"rate":"{rate}",
        "stratified_rates":null,"per_compartment":null{extra}}}"#,
        quote(source),
        quote(target)
    )
}

const TIGHT: &str = r#","settings":{"method":"tsit45","rtol":1e-10,"atol":1e-8}"#;
const TIGHT_BDF: &str = r#","settings":{"method":"bdf","rtol":1e-10,"atol":1e-8}"#;

fn engine(model: &Model) -> DifferentialEquations {
    DifferentialEquations::try_from_model(model).expect("the model compiles")
}

fn assert_close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    let error = (actual - expected).abs();
    assert!(
        error <= tolerance * expected.abs().max(1.0),
        "{what}: got {actual}, expected {expected}, error {error}"
    );
}

fn decay_model(settings: &str) -> Model {
    model(
        "DifferentialEquations",
        &[("A", 1000.0), ("B", 0.0)],
        &[("k", "0.3")],
        &["moved"],
        &[transition(
            "decay",
            &["A"],
            &["B"],
            "k",
            r#","accumulators":["moved"]"#,
        )],
        settings,
    )
}

#[test]
fn exponential_decay_matches_the_closed_form_with_both_methods() {
    for settings in [TIGHT, TIGHT_BDF] {
        let rows = engine(&decay_model(settings)).run(10).unwrap().rows;
        for (t, row) in rows.iter().enumerate() {
            let expected = 1000.0 * (-0.3 * t as f64).exp();
            assert_close(row[0], expected, 1e-7, &format!("A({t}) {settings}"));
            assert_close(row[0] + row[1], 1000.0, 1e-9, "conservation");
        }
    }
}

#[test]
fn an_accumulator_is_the_integral_of_its_flows() {
    let rows = engine(&decay_model(TIGHT)).run(10).unwrap().rows;
    for (t, row) in rows.iter().enumerate() {
        let expected = 1000.0 * (1.0 - (-0.3 * t as f64).exp());
        assert_close(row[2], expected, 1e-7, &format!("moved({t})"));
    }
}

#[test]
fn outputs_at_any_positions_come_from_the_dense_output() {
    let positions = [0.0, 0.5, 2.25, 3.5];
    let rows = engine(&decay_model(TIGHT)).run_at(&positions).unwrap();
    for (position, row) in positions.iter().zip(&rows) {
        let expected = 1000.0 * (-0.3 * position).exp();
        assert_close(row[0], expected, 1e-7, &format!("A({position})"));
    }
    // A window over [0.5, 3.5] is the integral of the flow.
    let window = rows[3][2] - rows[1][2];
    let expected = 1000.0 * ((-0.3_f64 * 0.5).exp() - (-0.3_f64 * 3.5).exp());
    assert_close(window, expected, 1e-7, "window [0.5, 3.5]");
}

#[test]
fn positions_must_be_sorted_and_not_in_the_past() {
    let mut engine = engine(&decay_model(TIGHT));
    let error = engine.run_at(&[1.0, 0.5]).unwrap_err().to_string();
    assert!(error.contains("sorted"), "{error}");
    let error = engine.run_at(&[-1.0]).unwrap_err().to_string();
    assert!(error.contains("-1 is not one"), "{error}");
    engine.run_at(&[2.0]).unwrap();
    let error = engine.run_at(&[1.0]).unwrap_err().to_string();
    assert!(error.contains("before the current position"), "{error}");
}

#[test]
fn logistic_growth_matches_the_closed_form() {
    let model = model(
        "DifferentialEquations",
        &[("X", 10.0)],
        &[("r", "0.5"), ("K", "1000.0")],
        &[],
        &[transition("growth", &[], &["X"], "r * X * (1 - X / K)", "")],
        TIGHT,
    );
    let rows = engine(&model).run(20).unwrap().rows;
    for (t, row) in rows.iter().enumerate() {
        let expected = 1000.0 / (1.0 + 99.0 * (-0.5 * t as f64).exp());
        assert_close(row[0], expected, 1e-7, &format!("X({t})"));
    }
}

#[test]
fn a_linear_two_by_two_system_matches_the_closed_form() {
    let model = model(
        "DifferentialEquations",
        &[("A", 800.0), ("B", 200.0)],
        &[("a", "0.4"), ("b", "0.1")],
        &[],
        &[
            transition("ab", &["A"], &["B"], "a", ""),
            transition("ba", &["B"], &["A"], "b", ""),
        ],
        TIGHT,
    );
    let rows = engine(&model).run(15).unwrap().rows;
    let equilibrium = 1000.0 * 0.1 / 0.5;
    for (t, row) in rows.iter().enumerate() {
        let expected = equilibrium + (800.0 - equilibrium) * (-0.5 * t as f64).exp();
        assert_close(row[0], expected, 1e-7, &format!("A({t})"));
    }
}

fn abc_model(settings: &str) -> Model {
    model(
        "DifferentialEquations",
        &[("A", 990.0), ("B", 10.0), ("C", 0.0)],
        &[("k1", "0.3"), ("k2", "0.1")],
        &[],
        &[
            transition("ab", &["A"], &["B"], "k1 * A * B / total", ""),
            transition("bc", &["B"], &["C"], "k2", ""),
        ],
        settings,
    )
}

#[test]
fn abc_keeps_its_first_integral() {
    // ln(A(t) / A(0)) = -(k1 / k2) C(t) / total holds at every t.
    let rows = engine(&abc_model(TIGHT)).run(300).unwrap().rows;
    for row in rows.iter().step_by(25) {
        let residual = (row[0] / 990.0).ln() + 3.0 * row[2] / 1000.0;
        assert!(residual.abs() < 1e-7, "first-integral residual {residual}");
    }
    let last = rows.last().unwrap();
    assert!(last[1] < 1e-3, "B has drained: B = {}", last[1]);
}

#[test]
fn ab_cycle_reaches_its_equilibrium() {
    let model = model(
        "DifferentialEquations",
        &[("A", 990.0), ("B", 10.0)],
        &[("k1", "0.4"), ("k2", "0.1")],
        &[],
        &[
            transition("ab", &["A"], &["B"], "k1 * A * B / total", ""),
            transition("ba", &["B"], &["A"], "k2", ""),
        ],
        TIGHT,
    );
    let rows = engine(&model).run(400).unwrap().rows;
    assert_close(rows[400][1], 1000.0 * (1.0 - 0.1 / 0.4), 1e-7, "B*");
}

fn stiff_model(settings: &str) -> Model {
    // Rates 1e3 and 1e-2: a stiffness ratio of 1e5.
    model(
        "DifferentialEquations",
        &[("A", 1000.0), ("B", 0.0), ("C", 0.0)],
        &[("fast", "1000.0"), ("slow", "0.01")],
        &[],
        &[
            transition("ab", &["A"], &["B"], "fast", ""),
            transition("bc", &["B"], &["C"], "slow", ""),
        ],
        settings,
    )
}

#[test]
fn bdf_solves_a_stiff_model_within_the_tolerance() {
    let model = stiff_model(r#","settings":{"method":"bdf","rtol":1e-8,"atol":1e-8}"#);
    let started = Instant::now();
    let rows = engine(&model).run(100).unwrap().rows;
    let elapsed = started.elapsed();
    let (k1, k2) = (1000.0_f64, 0.01_f64);
    for (t, row) in rows.iter().enumerate().skip(1) {
        let t = t as f64;
        let b = 1000.0 * k1 / (k2 - k1) * ((-k1 * t).exp() - (-k2 * t).exp());
        assert_close(row[1], b, 1e-6, &format!("B({t})"));
    }
    eprintln!("stiff bdf, 100 units of the axis: {elapsed:?}");
}

/// A proportional rate `p` on step 2 only, as a pulse series.
fn pulse_model(engine_type: &str) -> Model {
    model(
        engine_type,
        &[("A", 1000.0), ("B", 0.0)],
        &[("p", r#"{"data":[[2,0.2]],"mode":"pulse"}"#)],
        &[],
        &[transition("pulse", &["A"], &["B"], "p", "")],
        if engine_type == "DifferentialEquations" {
            TIGHT
        } else {
            ""
        },
    )
}

#[test]
fn a_pulse_rate_is_a_constant_rate_on_its_unit_interval() {
    let rows = engine(&pulse_model("DifferentialEquations"))
        .run(4)
        .unwrap()
        .rows;
    assert_close(rows[2][0], 1000.0, 1e-12, "A before the pulse");
    let moved = rows[2][0] - rows[3][0];
    assert_close(moved, 1000.0 * (1.0 - (-0.2_f64).exp()), 1e-8, "ODE pulse");
    assert_close(rows[4][0], rows[3][0], 1e-12, "A after the pulse");

    // The difference engine moves `p` times the source in one step.
    let mut difference = DifferenceEquations::try_from_model(&pulse_model("DifferenceEquations"))
        .expect("the model compiles");
    let rows = difference.run(4).unwrap().rows;
    assert_close(rows[2][0] - rows[3][0], 200.0, 1e-12, "difference pulse");
}

/// One proportional transition A → B with `rate`.
fn rate_model(rate: &str) -> Model {
    model(
        "DifferentialEquations",
        &[("A", 1000.0), ("B", 0.0)],
        &[("k", "0.1")],
        &[],
        &[transition("move", &["A"], &["B"], rate, "")],
        TIGHT,
    )
}

/// A → B at the proportional rate `k`, a series parameter.
fn series_model(engine_type: &str, series: &str) -> Model {
    model(
        engine_type,
        &[("A", 1000.0), ("B", 0.0)],
        &[("k", series)],
        &[],
        &[transition("move", &["A"], &["B"], "k", "")],
        if engine_type == "DifferentialEquations" {
            TIGHT
        } else {
            ""
        },
    )
}

#[test]
fn a_linear_series_matches_the_integral_of_its_interpolant() {
    // k(t) = t / 10 on [0, 10], so A(t) = 1000 exp(−t² / 20) there.
    let linear = r#"{"data":[[0.0,0.0],[10.0,1.0]],"mode":"linear"}"#;
    let positions = [0.0, 2.5, 5.0, 7.25, 10.0];
    let rows = engine(&series_model("DifferentialEquations", linear))
        .run_at(&positions)
        .unwrap();
    for (t, row) in positions.iter().zip(&rows) {
        let expected = 1000.0 * (-t * t / 20.0).exp();
        assert_close(row[0], expected, 1e-7, &format!("A({t})"));
    }
}

#[test]
fn a_step_function_series_holds_from_a_position_between_steps() {
    // k = 0.5 on [2.5, 4) only: A keeps exp(−0.75) of its start.
    let held = r#"{"data":[[2.5,0.5],[4.0,0.0]],"mode":"step_function"}"#;
    let rows = engine(&series_model("DifferentialEquations", held))
        .run_at(&[2.5, 4.0, 10.0])
        .unwrap();
    assert_close(rows[0][0], 1000.0, 1e-12, "A before the window");
    let after = 1000.0 * (-0.75_f64).exp();
    assert_close(rows[1][0], after, 1e-7, "A at the end of the window");
    assert_close(rows[2][0], after, 1e-7, "A after the window");
}

#[test]
fn a_difference_engine_names_a_series_point_between_steps() {
    let held = r#"{"data":[[2.5,0.5]],"mode":"step_function"}"#;
    let error = DifferenceEquations::try_from_model(&series_model("DifferenceEquations", held))
        .err()
        .expect("2.5 is rejected");
    assert!(
        error.contains("Series parameter 'k' has a point at 2.5"),
        "{error}"
    );
}

#[test]
fn a_difference_engine_reads_a_linear_series_at_its_steps() {
    // k(n) = n / 10, so one step moves k(n) A(n).
    let linear = r#"{"data":[[0.0,0.0],[10.0,1.0]],"mode":"linear"}"#;
    let mut difference =
        DifferenceEquations::try_from_model(&series_model("DifferenceEquations", linear)).unwrap();
    let rows = difference.run(4).unwrap().rows;
    let mut a = 1000.0;
    for (n, row) in rows.iter().enumerate() {
        assert_close(row[0], a, 1e-12, &format!("A({n})"));
        a -= n as f64 / 10.0 * a;
    }
}

#[test]
fn a_rate_reads_the_step_of_its_unit_interval() {
    // On [n, n + 1) the rate is k (n + 1), so A(n) = 1000 exp(−k n (n + 1) / 2).
    let rows = engine(&rate_model("k * (step + 1)")).run(5).unwrap().rows;
    for (n, row) in rows.iter().enumerate() {
        let n = n as f64;
        let expected = 1000.0 * (-0.1 * n * (n + 1.0) / 2.0).exp();
        assert_close(row[0], expected, 1e-7, &format!("A({n})"));
    }
}

/// Positions on either side of 3 that `same_position` calls 3: the float
/// just below it (`0.3 / 0.1`), the float just above it, and 1e-9 from it.
fn next_to_three() -> [f64; 4] {
    [0.3 / 0.1, 3.0 - 1e-9, 3.0_f64.next_up(), 3.0 + 1e-9]
}

#[test]
fn test_a_threshold_just_below_a_step_keeps_the_step() {
    // The rate 0.5 of step 3 acts on [3, 4) on either side of the threshold;
    // its term of 1e-12 moves about 1e-9.
    for on in next_to_three() {
        let rate = format!("if(step == 3, 0.5, 0) + if(t >= {on:?}, 1e-12, 0)");
        let rows = engine(&rate_model(&rate)).run(5).unwrap().rows;
        let moved = 1000.0 * (1.0 - (-0.5_f64).exp());
        assert_close(rows[4][1], moved, 1e-7, &format!("B(4) with t >= {on:?}"));
    }
}

#[test]
fn a_rate_before_a_stop_sees_t_below_its_earliest_point() {
    // The threshold is in the stop 3, and the rate of the piece before it
    // sees `t` below the threshold, so it is 0 up to 3.
    for on in [0.3 / 0.1, 3.0 - 2e-9] {
        let rate = format!("if(t >= {on:?}, 1, 0) + 0 * step");
        let rows = engine(&rate_model(&rate)).run_at(&[2.5, 3.0, 3.5]).unwrap();
        assert_eq!(rows[1][1], 0.0, "B(3) with t >= {on:?}");
        let moved = 1000.0 * (1.0 - (-0.5_f64).exp());
        assert_close(rows[2][1], moved, 1e-7, &format!("B(3.5) with t >= {on:?}"));
    }
}

#[test]
fn a_run_split_next_to_a_stop_far_out_is_the_run_split_at_the_stop() {
    // At 1e6 the tolerance of a position is 1e-3, so `n + 1 - 5e-4` is the
    // stop `n + 1`: the first run ends there and the second resumes from it.
    let n = 1e6;
    let model = rate_model(&format!("if(t >= {:?}, 0.5, 0)", n + 1.0));
    let split = |at: f64| {
        let mut engine = engine(&model);
        let first = engine.run_at(&[at]).unwrap();
        (first, engine.run_at(&[n + 2.0]).unwrap())
    };
    let at_the_stop = split(n + 1.0);
    assert_eq!(split(n + 1.0 - 5e-4), at_the_stop);
    // A new run starts a new solver, so the run that is not split is the
    // same within the tolerance of the solver, not to the bit.
    let whole = engine(&model).run_at(&[n + 2.0]).unwrap();
    let moved = 1000.0 * (1.0 - (-0.5_f64).exp());
    assert_close(whole[0][1], moved, 1e-7, "B(n + 2), not split");
    assert_close(at_the_stop.1[0][1], moved, 1e-7, "B(n + 2), split");
}

#[test]
fn a_position_the_same_as_the_end_of_the_last_run_shows_the_state_there() {
    // 3 - 1e-10 and 3 + 1e-10 are the position 3 where the first run ended.
    let mut engine = engine(&rate_model("k * step"));
    let at_three = engine.run_at(&[3.0]).unwrap().remove(0);
    let rows = engine.run_at(&[3.0 - 1e-10, 3.0 + 1e-10]).unwrap();
    assert_eq!(rows, [at_three.clone(), at_three]);
}

/// A → B with no flow, a rate with the thresholds 2.5 and `second`, and an
/// impulse that moves half of A at `impulse`.
fn chain_model(second: f64, impulse: f64) -> Model {
    let rate = format!("k * if(t >= 2.5, 1, 0) + k * if(t >= {second:?}, 1, 0)");
    let at = format!(r#","impulse_at":[{impulse:?}]"#);
    model(
        "DifferentialEquations",
        &[("A", 1000.0), ("B", 0.0)],
        &[("k", "0.0")],
        &[],
        &[
            transition("move", &["A"], &["B"], &rate, ""),
            transition("half", &["A"], &["B"], "0.5", &at),
        ],
        TIGHT,
    )
}

#[test]
fn an_impulse_in_a_chain_of_points_acts_once() {
    // 2.5 and 2.500000004 are not the same position, and the impulse is the
    // same position as both: it is in the stop 2.5 alone.
    let rows = engine(&chain_model(2.500000004, 2.500000002))
        .run_at(&[4.0])
        .unwrap();
    assert_eq!(rows[0], [500.0, 500.0]);
}

#[test]
fn a_row_at_an_impulse_next_to_a_stop_shows_the_state_after_it() {
    // The stop 2.5 holds 2.500000002, which is the same position as the
    // impulse. The impulse is a stop of its own, where its row is.
    for impulse in [2.500000004, 2.5000000035] {
        let rows = engine(&chain_model(2.500000002, impulse))
            .run_at(&[impulse, 4.0])
            .unwrap();
        assert_eq!(rows[0], [500.0, 500.0], "{impulse:?}");
    }
}

#[test]
fn a_row_next_to_a_step_and_another_stop_shows_the_state_after_the_impulse_of_the_step() {
    // 2.9999999985 is the same position as the stop 2.999999996 and as the
    // step 3, where the impulse acts. Its row is at the step.
    let next = 2.999_999_998_5;
    let built = model(
        "DifferentialEquations",
        &[("A", 1000.0), ("B", 0.0)],
        &[("k", "0.0")],
        &[],
        &[
            transition(
                "move",
                &["A"],
                &["B"],
                "k * if(t >= 2.999999996, 1, 0) + k * step",
                "",
            ),
            transition("half", &["A"], &["B"], "0.5", r#","impulse_at":[3]"#),
        ],
        TIGHT,
    );
    let whole = engine(&built).run_at(&[next, 4.0]).unwrap();
    assert_eq!(whole[0], [500.0, 500.0]);
    let mut split = engine(&built);
    assert_eq!(split.run_at(&[next]).unwrap(), whole[..1]);
    assert_eq!(split.run_at(&[4.0]).unwrap(), whole[1..]);
}

#[test]
fn a_run_from_a_point_reports_a_position_next_to_it_as_the_whole_run_does() {
    // The first run ends at the point 2.5, of a threshold or of a series. The
    // second asks for a position next to it, which the whole run reports at
    // 2.5. No impulse and no step make the start a stop.
    let next = 2.5 + 1e-9;
    let held = r#"{"data":[[2.5,0.5]],"mode":"step_function"}"#;
    for built in [
        rate_model("0.3 + k * if(t >= 2.5, 1, 0)"),
        series_model("DifferentialEquations", held),
    ] {
        let whole = engine(&built).run_at(&[2.5, next]).unwrap();
        assert_eq!(whole[0], whole[1]);
        let mut split = engine(&built);
        assert_eq!(split.run_at(&[2.5]).unwrap(), whole[..1]);
        assert_eq!(split.run_at(&[next]).unwrap(), whole[1..]);
    }
}

#[test]
fn two_runs_that_end_next_to_each_other_and_to_an_impulse_are_the_whole_run() {
    // The first run ends at 3.5 - 5e-9, which no stop holds. The second asks
    // for 3.5 - 2.5e-9, the same position as that end and as the impulse:
    // it ends at the impulse, as the whole run does.
    let (first, second) = (3.5 - 5e-9, 3.5 - 2.5e-9);
    for rate in ["k", "k * step"] {
        let built = model(
            "DifferentialEquations",
            &[("A", 1000.0), ("B", 0.0)],
            &[("k", "0.0")],
            &[],
            &[
                transition("move", &["A"], &["B"], rate, ""),
                transition("half", &["A"], &["B"], "0.5", r#","impulse_at":[3.5]"#),
            ],
            TIGHT,
        );
        let whole = engine(&built).run_at(&[first, second, 5.0]).unwrap();
        assert_eq!(whole[1], [500.0, 500.0], "{rate}");
        let mut split = engine(&built);
        assert_eq!(split.run_at(&[first]).unwrap(), whole[..1], "{rate}");
        assert_eq!(split.run_at(&[second]).unwrap(), whole[1..2], "{rate}");
        assert_eq!(split.run_at(&[5.0]).unwrap(), whole[2..], "{rate}");
    }
}

#[test]
fn a_model_that_reads_the_step_runs_below_5e8() {
    // From 5e8 the tolerance of a position is half a step. The engine
    // refuses the position where it receives it, before a run.
    let mut steps = engine(&rate_model("k * step"));
    let error = steps.run_at(&[5e8]).unwrap_err().to_string();
    let rule = "a model that reads `step` runs only below position 5e8";
    let start = format!("The DifferentialEquations engine cannot run to 500000000: {rule}");
    assert!(error.starts_with(&start), "{error}");
    assert!(error.contains("origin of the axis"), "{error}");
    assert_eq!(
        steps.check_position(6e8).unwrap_err(),
        error.replace("500000000", "600000000")
    );
    assert!(steps.check_position(5e8 - 1.0).is_ok());
    let rows = engine(&rate_model("if(t >= 6e8, k, 0)"))
        .run_at(&[6e8])
        .unwrap();
    assert_eq!(rows[0], [1000.0, 0.0]);
}

#[test]
fn a_run_of_more_than_5000_solver_steps_has_no_step_limit() {
    // A rate that reads `step` cuts the run at every integer, so the pieces
    // of 6000 units take more than the 5000 steps that diffsol allows by
    // default.
    let rows = engine(&rate_model("if(step >= 0, k, 0)"))
        .run(6000)
        .unwrap()
        .rows;
    for t in [1, 10, 100] {
        let expected = 1000.0 * (-0.1 * t as f64).exp();
        assert_close(rows[t][0], expected, 1e-7, &format!("A({t})"));
    }
    assert_close(rows[6000][0] + rows[6000][1], 1000.0, 1e-9, "conservation");
}

#[test]
fn a_rate_that_switches_on_the_step_acts_only_on_its_window() {
    let rows = engine(&rate_model("if(step >= 2, if(step < 4, 0.5, 0), 0)"))
        .run(6)
        .unwrap()
        .rows;
    assert_close(rows[2][0], 1000.0, 1e-12, "A before the window");
    assert_close(
        rows[4][0],
        1000.0 * (-1.0_f64).exp(),
        1e-7,
        "A after two units",
    );
    assert_close(rows[6][0], rows[4][0], 1e-12, "A after the window");
}

#[test]
fn a_formula_parameter_that_reads_the_step_restarts_the_integration() {
    let model = model(
        "DifferentialEquations",
        &[("A", 1000.0), ("B", 0.0)],
        &[("k", "0.1"), ("r", r#""k * (step + 1)""#)],
        &[],
        &[transition("move", &["A"], &["B"], "r", "")],
        TIGHT,
    );
    let rows = engine(&model).run(3).unwrap().rows;
    assert_close(rows[3][0], 1000.0 * (-0.6_f64).exp(), 1e-7, "A(3)");
}

#[test]
fn a_rate_that_switches_on_t_acts_only_on_its_window() {
    // The rate is 0.5 on [12.5, 14) only: A keeps exp(−0.75) of its start.
    // Before the window the rate is 0, so without a restart at 12.5 the
    // solver grows its step and can step over the window.
    let rows = engine(&rate_model("if(t >= 12.5, if(t < 14, 0.5, 0), 0)"))
        .run(40)
        .unwrap()
        .rows;
    assert_close(rows[12][0], 1000.0, 1e-12, "A before the window");
    let after = 1000.0 * (-0.75_f64).exp();
    assert_close(rows[14][0], after, 1e-7, "A at the end of the window");
    assert_close(rows[40][0], after, 1e-7, "A after the window");
}

#[test]
fn a_time_threshold_reads_the_current_parameter_values() {
    let model = model(
        "DifferentialEquations",
        &[("A", 1000.0), ("B", 0.0)],
        &[("k", "0.1"), ("t_on", "10.0")],
        &[],
        &[transition(
            "move",
            &["A"],
            &["B"],
            "if(t >= t_on, if(t < t_on + 1.5, k, 0), 0)",
            "",
        )],
        TIGHT,
    );
    let mut engine = engine(&model);
    engine.set_parameter("t_on", 15.5).unwrap();
    let rows = engine.run(40).unwrap().rows;
    assert_close(rows[15][0], 1000.0, 1e-12, "A before t_on");
    assert_close(rows[40][0], 1000.0 * (-0.15_f64).exp(), 1e-7, "A(40)");
}

fn impulse_model(engine_type: &str, extra: &str) -> Model {
    model(
        engine_type,
        &[("A", 1000.0), ("B", 0.0)],
        &[("p", "0.25")],
        &["jumped"],
        &[transition(
            "jump",
            &["A"],
            &["B"],
            "p",
            &format!(r#","accumulators":["jumped"]{extra}"#),
        )],
        if engine_type == "DifferentialEquations" {
            TIGHT
        } else {
            ""
        },
    )
}

#[test]
fn an_impulse_moves_its_fraction_at_once_in_both_engines() {
    let impulse = r#","impulse_at":[1.0, 3.0]"#;
    let ode = engine(&impulse_model("DifferentialEquations", impulse))
        .run(4)
        .unwrap()
        .rows;
    let mut difference =
        DifferenceEquations::try_from_model(&impulse_model("DifferenceEquations", impulse))
            .unwrap();
    let diff = difference.run(4).unwrap().rows;
    let expected_a = [1000.0, 750.0, 750.0, 562.5, 562.5];
    for rows in [&ode, &diff] {
        for (t, &a) in expected_a.iter().enumerate() {
            assert_close(rows[t][0], a, 1e-12, &format!("A({t})"));
            assert_close(rows[t][2], 1000.0 - a, 1e-12, &format!("jumped({t})"));
        }
    }
}

#[test]
fn an_ode_impulse_may_act_between_integers() {
    let rows = engine(&impulse_model(
        "DifferentialEquations",
        r#","impulse_at":[0.5]"#,
    ))
    .run_at(&[0.25, 0.5, 0.75])
    .unwrap();
    assert_close(rows[0][0], 1000.0, 1e-12, "before");
    assert_close(rows[1][0], 750.0, 1e-12, "at the impulse: after the jump");
    assert_close(rows[2][0], 750.0, 1e-12, "after");
}

#[test]
fn a_difference_impulse_must_act_at_integers() {
    let error = DifferenceEquations::try_from_model(&impulse_model(
        "DifferenceEquations",
        r#","impulse_every":[1.5, 0.0]"#,
    ))
    .err()
    .expect("1.5 is not an integer step");
    assert!(error.contains("'jump'") && error.contains("1.5"), "{error}");
}

#[test]
fn periodic_impulses_reach_the_periodic_orbit() {
    // A' = k1 K - k1 A between jumps, A -> (1 - p) A at t = k T.
    let (k1, k, p, period) = (0.02_f64, 1000.0_f64, 0.3_f64, 5.0_f64);
    let model = model(
        "DifferentialEquations",
        &[("A", 1000.0), ("B", 0.0)],
        &[("k1", "0.02"), ("K", "1000.0"), ("p", "0.3")],
        &[],
        &[
            transition("inflow", &[], &["A"], "k1 * K", ""),
            transition("outflow", &["A"], &[], "k1", ""),
            transition(
                "jump",
                &["A"],
                &["B"],
                "p",
                r#","impulse_every":[5.0, 5.0]"#,
            ),
        ],
        TIGHT,
    );
    let positions: Vec<f64> = (1..=200).map(|j| j as f64 * period).collect();
    let rows = engine(&model).run_at(&positions).unwrap();
    let decay = (-k1 * period).exp();
    let before_jump = k * (1.0 - decay) / (1.0 - (1.0 - p) * decay);
    let after_jump = (1.0 - p) * before_jump;
    assert_close(rows.last().unwrap()[0], after_jump, 1e-7, "A+*");
}

#[test]
fn the_engine_rejects_a_difference_model_and_bad_tolerances() {
    let error = DifferentialEquations::try_from_model(&impulse_model("DifferenceEquations", ""))
        .err()
        .unwrap();
    assert!(error.contains("DifferenceEquations"), "{error}");
    let compiled = commol_model::CompiledModel::try_from_model(&decay_model(TIGHT)).unwrap();
    let settings = commol_core::OdeSolver {
        rtol: 0.0,
        ..commol_core::OdeSolver::default()
    };
    let error = DifferentialEquations::from_compiled(compiled, settings)
        .err()
        .unwrap();
    assert!(error.contains("rtol"), "{error}");
}

#[test]
fn a_missing_parameter_is_an_error_not_a_nan() {
    let model = model(
        "DifferentialEquations",
        &[("A", 1000.0), ("B", 0.0)],
        &[("missing", "null")],
        &[],
        &[transition("ab", &["A"], &["B"], "missing * A", "")],
        "",
    );
    let error = engine(&model).run(2).unwrap_err().to_string();
    assert!(
        error.starts_with("The model cannot run: the parameters [\"missing\"] have no value"),
        "{error}"
    );
}

#[test]
fn reset_and_calibration_parameters_rerun_the_model() {
    let mut engine = engine(&decay_model(TIGHT));
    let first = engine.run(5).unwrap().rows;
    engine.reset();
    engine.set_parameter("k", 0.6).unwrap();
    let second = engine.run(5).unwrap().rows;
    assert_close(
        second[5][0],
        1000.0 * (-3.0_f64).exp(),
        1e-7,
        "A(5), k = 0.6",
    );
    assert!(first[5][0] > second[5][0]);
    let mut buffer = Vec::new();
    engine.reset();
    engine
        .run_at_positions_into_buffer(&[0.0, 2.5], &mut buffer)
        .unwrap();
    assert_close(buffer[1][0], 1000.0 * (-1.5_f64).exp(), 1e-7, "A(2.5)");
}

#[test]
fn a_large_stiff_model_uses_the_sparse_path() {
    // A chain of `n` compartments, each emptying into the next.
    let n = super::SPARSE_THRESHOLD + 10;
    let ids: Vec<String> = (0..n).map(|i| format!("X{i}")).collect();
    let mut bins: Vec<(&str, f64)> = ids.iter().map(|id| (id.as_str(), 0.0)).collect();
    bins[0].1 = 1000.0;
    let transitions: Vec<String> = (0..n - 1)
        .map(|i| transition(&format!("t{i}"), &[&ids[i]], &[&ids[i + 1]], "k", ""))
        .collect();
    let model = model(
        "DifferentialEquations",
        &bins,
        &[("k", "100.0")],
        &[],
        &transitions,
        r#","settings":{"method":"bdf","rtol":1e-6,"atol":1e-6}"#,
    );
    let rows = engine(&model).run(5).unwrap().rows;
    let total: f64 = rows[5].iter().sum();
    assert_close(total, 1000.0, 1e-8, "conservation");
    assert_close(rows[5][0], 1000.0 * (-500.0_f64).exp(), 1e-6, "X0(5)");
}

/// A stiff chain of `n` compartments, rates alternating 100 and 0.01: its
/// Jacobian has two diagonals.
fn stiff_chain(n: usize) -> Model {
    let ids: Vec<String> = (0..n).map(|i| format!("X{i}")).collect();
    let mut bins: Vec<(&str, f64)> = ids.iter().map(|id| (id.as_str(), 0.0)).collect();
    bins[0].1 = 1000.0;
    let transitions: Vec<String> = (0..n - 1)
        .map(|i| {
            let rate = if i % 2 == 0 { "fast" } else { "slow" };
            transition(&format!("t{i}"), &[&ids[i]], &[&ids[i + 1]], rate, "")
        })
        .collect();
    model(
        "DifferentialEquations",
        &bins,
        &[("fast", "100.0"), ("slow", "0.01")],
        &[],
        &transitions,
        r#","settings":{"method":"bdf","rtol":1e-6,"atol":1e-6}"#,
    )
}

/// A, B, C stratified into `groups` categories; A → B at `k1 * B / total` reads
/// the bin total `B`, so every A row of the Jacobian reads every B
/// compartment.
fn coupled_groups(groups: usize, method: &str) -> Model {
    let categories: Vec<String> = (0..groups).map(|g| format!(r#""g{g}""#)).collect();
    let fractions: Vec<String> = (0..groups)
        .map(|g| format!(r#""g{g}":{}"#, 1.0 / groups as f64))
        .collect();
    let json = format!(
        r#"{{"name":"m",
        "parameters":[{{"id":"k1","value":0.3}},{{"id":"k2","value":0.1}}],
        "engine":{{"type":"DifferentialEquations",
        "settings":{{"method":"{method}","rtol":1e-6,"atol":1e-6}}}},
        "process":{{"bins":[{{"id":"A","name":"A"}},{{"id":"B","name":"B"}},
        {{"id":"C","name":"C"}}],"accumulators":[],
        "stratifications":[{{"id":"group","categories":[{}]}}],"transitions":[{},{}]}},
        "structure":{{"kind":"aggregate",
        "bin_amounts":{{"A":9900.0,"B":100.0,"C":0.0}},
        "stratification_fractions":{{"group":{{{}}}}}}}}}"#,
        categories.join(","),
        transition("ab", &["A"], &["B"], "k1 * B / total", ""),
        transition("bc", &["B"], &["C"], "k2", ""),
        fractions.join(","),
    );
    serde_json::from_str(&json).expect("valid model JSON")
}

/// Fastest of `repeats` runs of `run`, in milliseconds.
fn best_ms(repeats: usize, mut run: impl FnMut()) -> f64 {
    (0..repeats)
        .map(|_| {
            let started = Instant::now();
            run();
            started.elapsed().as_secs_f64() * 1e3
        })
        .fold(f64::INFINITY, f64::min)
}

/// The best time of three `bdf` runs of `steps` steps, and the state they end in.
fn bdf_ms(model: &Model, sparse: bool, steps: u32) -> (f64, Vec<f64>) {
    let engine = engine(model);
    let positions: Vec<f64> = (0..=steps).map(f64::from).collect();
    let mut last = Vec::new();
    let ms = best_ms(3, || {
        let mut engine = engine.clone();
        let mut state = engine.state.clone();
        let mut rows = vec![Vec::new(); positions.len() - 1];
        super::solve::integrate_with(
            &mut engine.model,
            &engine.settings,
            sparse,
            0.0,
            &mut state,
            &positions[1..],
            &mut rows,
        )
        .unwrap();
        last = state;
    });
    (ms, last)
}

/// The best time of a dense and a sparse `bdf` run of `model`, after checking
/// that both end in the same state.
fn dense_and_sparse_ms(model: &Model) -> (f64, f64) {
    let (dense_ms, dense) = bdf_ms(model, false, 50);
    let (sparse_ms, sparse) = bdf_ms(model, true, 50);
    for (sparse, dense) in sparse.iter().zip(&dense) {
        assert_close(*sparse, *dense, 1e-6, "sparse against dense bdf");
    }
    (dense_ms, sparse_ms)
}

/// Dense against sparse `bdf`, and the cost against the difference engine.
#[test]
#[ignore = "benchmark: run on demand with cargo test --release -p commol-differential -- --ignored --nocapture benchmark"]
fn benchmark_dense_against_sparse_bdf() {
    println!("| model | states | dense bdf (ms) | sparse bdf (ms) |");
    println!("|---|---|---|---|");
    for n in [16, 32, 64, 128, 256, 512] {
        let (dense, sparse) = dense_and_sparse_ms(&stiff_chain(n));
        println!("| stiff chain | {n} | {dense:.2} | {sparse:.2} |");
    }
    for groups in [8, 16, 32, 64, 128] {
        let (dense, sparse) = dense_and_sparse_ms(&coupled_groups(groups, "bdf"));
        println!(
            "| coupled groups | {} | {dense:.2} | {sparse:.2} |",
            3 * groups
        );
    }

    println!();
    println!("| model | states | difference (ms) | tsit45 (ms) | bdf (ms) |");
    println!("|---|---|---|---|---|");
    for groups in [1, 10, 100] {
        let mut difference_model = coupled_groups(groups, "bdf");
        difference_model.engine =
            commol_core::ModelEngine::new(commol_core::EngineType::DifferenceEquations);
        let difference = DifferenceEquations::try_from_model(&difference_model).unwrap();
        let tsit45 = engine(&coupled_groups(groups, "tsit45"));
        let bdf = engine(&coupled_groups(groups, "bdf"));
        println!(
            "| coupled groups, 100 steps | {} | {:.3} | {:.3} | {:.3} |",
            3 * groups,
            best_ms(5, || {
                difference.clone().run(100).unwrap();
            }),
            best_ms(5, || {
                tsit45.clone().run(100).unwrap();
            }),
            best_ms(5, || {
                bdf.clone().run(100).unwrap();
            }),
        );
    }
}

/// `run(n)` against `run_at` on the same full grid, and `run_at` on every
/// 50th position, for a difference model of 150 states: `run(n)` builds its
/// grid in Rust and runs at positions, so the two full-grid runs cost the same
/// (axis-positions D2).
#[test]
#[ignore = "benchmark: run on demand with cargo test --release -p commol-differential -- --ignored --nocapture benchmark"]
fn benchmark_run_against_run_at() {
    let mut model = coupled_groups(50, "bdf");
    model.engine = commol_core::ModelEngine::new(commol_core::EngineType::DifferenceEquations);
    let difference = DifferenceEquations::try_from_model(&model).unwrap();
    println!("| steps | run(n) (ms) | run_at, full grid (ms) | run_at, every 50 (ms) |");
    println!("|---|---|---|---|");
    for n in [100_u32, 2000] {
        let grid: Vec<f64> = (0..=n).map(f64::from).collect();
        let sparse: Vec<f64> = (0..=n).step_by(50).map(f64::from).collect();
        assert_eq!(
            difference.clone().run(n).unwrap().rows,
            difference.clone().run_at(&grid).unwrap(),
            "run(n) and run_at on its grid report the same rows"
        );
        println!(
            "| {n} | {:.3} | {:.3} | {:.3} |",
            best_ms(40, || {
                difference.clone().run(n).unwrap();
            }),
            best_ms(40, || {
                difference.clone().run_at(&grid).unwrap();
            }),
            best_ms(40, || {
                difference.clone().run_at(&sparse).unwrap();
            }),
        );
    }
}

#[test]
fn the_engine_writes_initial_conditions_and_its_state_excludes_accumulators() {
    use commol_core::{ModelValue, ModelValueType};

    let mut engine = engine(&decay_model(TIGHT));
    assert_eq!(engine.output_names(), ["A", "B", "moved"]);
    assert_eq!(engine.state_outputs(), 2);

    let plan = engine
        .plan_values(
            &[ModelValue {
                value_type: ModelValueType::InitialCondition,
                id: "A".to_string(),
            }],
            Some("B"),
        )
        .unwrap();
    assert_eq!(engine.apply_values(&plan, &[400.0]).unwrap(), 0.0);
    engine.reset();

    assert_eq!(engine.state(), vec![400.0, 600.0]);
}

#[test]
fn a_run_continues_where_the_last_one_stopped_and_reports_at_its_start() {
    let mut once = engine(&decay_model(TIGHT));
    let mut parts = engine(&decay_model(TIGHT));

    let at_once = once.run_at(&[0.0, 1.0, 2.0]).unwrap();
    let start = parts.run_at(&[0.0]).unwrap();
    let first = parts.run_at(&[1.0]).unwrap();
    let second = parts.run_at(&[2.0]).unwrap();

    assert_eq!(start[0], [1000.0, 0.0, 0.0]);
    assert_eq!(at_once[0], start[0]);
    for (a, b) in at_once[2].iter().zip(&second[0]) {
        assert_close(*a, *b, 1e-9, "continued run");
    }
    assert!(first[0][0] < 1000.0);
    // A run at no position reports nothing and stays where it is.
    assert_eq!(parts.run_at(&[]).unwrap(), Vec::<Vec<f64>>::new());
    assert_eq!(parts.current_position(), 2.0);
}

#[test]
fn a_new_initial_amount_before_the_run_starts_from_it() {
    use commol_model::CompartmentalEngine;
    let mut differential = engine(&decay_model(TIGHT));
    let mut difference = DifferenceEquations::try_from_model(&model(
        "DifferenceEquations",
        &[("A", 1000.0), ("B", 0.0)],
        &[("k", "0.3")],
        &[],
        &[transition("decay", &["A"], &["B"], "k", "")],
        "",
    ))
    .unwrap();
    differential.run_at(&[0.0]).unwrap();
    difference.run_at(&[0.0]).unwrap();

    differential.set_initial_condition(0, 500.0).unwrap();
    difference.set_initial_condition(0, 500.0).unwrap();

    assert_eq!(differential.run_at(&[0.0]).unwrap()[0][0], 500.0);
    assert_eq!(difference.run_at(&[0.0]).unwrap()[0][0], 500.0);
}

#[test]
fn an_engine_solves_only_a_model_of_its_own_type() {
    let error = DifferenceEquations::try_from_model(&decay_model(TIGHT))
        .err()
        .unwrap();

    assert_eq!(
        error,
        "The DifferenceEquations engine cannot run a DifferentialEquations model"
    );
}

#[test]
fn a_rate_that_cannot_be_evaluated_stops_the_solver() {
    let model = model(
        "DifferentialEquations",
        &[("A", 1000.0), ("B", 0.0)],
        &[("k", "0.3")],
        &[],
        &[transition("ab", &["A"], &["B"], "k * sqrt(0.5 - t)", "")],
        TIGHT,
    );

    let error = engine(&model).run_at(&[1.0]).unwrap_err().to_string();

    assert!(error.contains("is not a number"), "{error}");
}

#[test]
fn a_rate_that_is_not_a_number_at_the_start_stops_the_run() {
    let model = model(
        "DifferentialEquations",
        &[("A", 1000.0), ("B", 0.0)],
        &[("k", "0.3")],
        &[],
        &[transition("ab", &["A"], &["B"], "k * sqrt(-1 - t)", "")],
        TIGHT,
    );

    let error = engine(&model).run(2).unwrap_err().to_string();

    assert!(error.contains("is not a number"), "{error}");
}

#[test]
fn a_solution_that_blows_up_stops_the_solver_where_it_fails() {
    for settings in [TIGHT, TIGHT_BDF] {
        // X' = X², from X = 1: X = 1 / (1 − t) has no value at t = 1.
        let model = model(
            "DifferentialEquations",
            &[("X", 1.0)],
            &[],
            &[],
            &[transition("growth", &[], &["X"], "X * X", "")],
            settings,
        );

        let error = engine(&model).run_at(&[0.5, 2.0]).unwrap_err().to_string();

        let (position, _) = error
            .strip_prefix("The ODE solver failed after t = ")
            .and_then(|rest| rest.split_once(':'))
            .unwrap_or_else(|| panic!("{settings}: not the message of a failed step: {error}"));
        let failed_after: f64 = position.parse().unwrap();
        // The numerical solution may pass t = 1 by its error before it fails.
        assert!((failed_after - 1.0).abs() < 1e-3, "{settings}: {error}");
    }
}

#[test]
fn an_engine_at_another_accuracy_integrates_with_those_tolerances() {
    let mut loose = engine(&decay_model(
        r#","settings":{"method":"tsit45","rtol":1e-3,"atol":1e-3}"#,
    ));
    loose.set_parameter("k", 0.6).unwrap();
    let accuracy = Accuracy {
        relative: 1e-10,
        absolute: 1e-8,
    };
    let mut tight = loose.at_accuracy(accuracy).unwrap();

    assert_eq!(tight.accuracy(), accuracy);
    assert_eq!(
        tight.accuracy_settings().map(|settings| settings.relative),
        Some("ODESolver.rtol")
    );
    // The parameter stays; the error falls with the tolerances.
    let expected = 1000.0 * (-3.0_f64).exp();
    let loose_error = (loose.run(5).unwrap().rows[5][0] - expected).abs();
    let tight_error = (tight.run(5).unwrap().rows[5][0] - expected).abs();
    assert!(tight_error < 1e-6, "{tight_error}");
    assert!(loose_error > 1e-5, "{loose_error}");
}
