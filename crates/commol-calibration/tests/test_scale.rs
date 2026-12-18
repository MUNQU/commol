//! The scale an optimizer searches a parameter in.

use commol_calibration::{CalibrationParameter, ParameterScale, start_points};

fn probability() -> CalibrationParameter {
    CalibrationParameter::new("p".to_string(), 1e-5, 1.0).with_scale(ParameterScale::Log)
}

#[test]
fn a_parameter_is_linear_unless_it_says_otherwise() {
    assert_eq!(
        CalibrationParameter::new("p".to_string(), 0.0, 1.0).scale,
        ParameterScale::Linear
    );
}

#[test]
fn the_initial_value_on_the_log_scale_is_the_geometric_mean_of_the_bounds() {
    let value = probability().initial_value();
    assert!((value - 1e-5_f64.sqrt()).abs() < 1e-12, "{value}");
    let linear = CalibrationParameter::new("p".to_string(), 1e-5, 1.0);
    assert_eq!(linear.initial_value(), (1e-5 + 1.0) / 2.0);
}

#[test]
fn a_fraction_of_the_bounds_on_the_log_scale_is_a_fraction_of_the_orders_of_magnitude() {
    let p = probability();
    assert!((p.at_fraction(0.0) - 1e-5).abs() < 1e-18);
    assert!((p.at_fraction(0.2) - 1e-4).abs() < 1e-15);
    assert!((p.at_fraction(1.0) - 1.0).abs() < 1e-12);
}

#[test]
fn the_log_scale_needs_positive_finite_bounds() {
    for (min, max) in [(0.0, 1.0), (-1.0, 1.0), (1e-3, f64::INFINITY)] {
        let error = CalibrationParameter::new("p".to_string(), min, max)
            .with_scale(ParameterScale::Log)
            .check()
            .unwrap_err();
        assert!(
            error.contains("log scale") && error.contains("'p'"),
            "{error}"
        );
    }
    assert!(probability().check().is_ok());
}

#[test]
fn the_starts_fill_the_orders_of_magnitude_of_a_parameter_on_the_log_scale() {
    let points = start_points(&[probability()], 11, 7);
    // Ten strata of half an order of magnitude each: one start in each.
    let mut strata: Vec<usize> = points[1..]
        .iter()
        .map(|p| ((p[0].log10() + 5.0) / 0.5).floor() as usize)
        .collect();
    strata.sort_unstable();
    assert_eq!(strata, (0..10).collect::<Vec<_>>());
}

#[test]
fn the_json_of_the_python_api_gives_the_scale_by_its_name() {
    let read = |scale: &str| {
        commol_core::json::read::<CalibrationParameter>(&format!(
            r#"{{"id": "p", "parameter_type": "parameter", "min_bound": 1e-5,
                "max_bound": 1.0, "initial_guess": null{scale}}}"#
        ))
    };
    assert!(read("").unwrap_err().to_string().contains("scale"));
    assert_eq!(
        read(r#", "scale": "linear""#).unwrap().scale,
        ParameterScale::Linear
    );
    assert_eq!(
        read(r#", "scale": "log""#).unwrap().scale,
        ParameterScale::Log
    );
    assert!(read(r#", "scale": "logarithmic""#).is_err());
}

#[test]
fn the_json_of_a_parameter_on_the_log_scale_with_a_zero_bound_is_refused() {
    let error = commol_core::json::read::<CalibrationParameter>(
        r#"{"id": "p", "parameter_type": "parameter", "min_bound": 0.0,
            "max_bound": 1.0, "initial_guess": null, "scale": "log"}"#,
    )
    .unwrap_err();
    assert!(error.to_string().contains("log scale"), "{error}");
}
